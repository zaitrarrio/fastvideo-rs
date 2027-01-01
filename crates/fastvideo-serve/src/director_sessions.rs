//! `/fv/v1/director/sessions`: director sessions driven over HTTP, with no
//! WebRTC peer (docs/adr/0026-headless-director-story-writer.md,
//! docs/serve/director-sessions.md). The video goes to the session's stream
//! output; the control messages are the director's own (`configure`,
//! `prompt`, `stop`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use fastvideo_fal::director::{DirectorService, Headless};
use fastvideo_protocol::{ApiError, ErrorKind, ProtocolId};
use fastvideo_serve_kit::ServeCtx;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::streams::err_reply;

/// How long `POST` waits for `configured`. A long premise is digested first
/// (up to the upsampler's timeout): the caller then polls.
const CONFIGURE_WAIT: Duration = Duration::from_secs(5);
/// How long a message waits for the session's answer.
const ANSWER_WAIT: Duration = Duration::from_secs(2);
/// An ended session stays readable this long.
const KEEP_ENDED: Duration = Duration::from_secs(600);
/// A request may carry images as data URIs.
const BODY_MAX: usize = 32 << 20;

struct Sessions {
    director: Arc<DirectorService>,
    open: Mutex<HashMap<String, Arc<Headless>>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateBody {
    model: String,
    /// Seconds of video, within `[director] max_session_seconds`.
    #[serde(default)]
    max_seconds: Option<u64>,
    /// The stream output (docs/serve/stream-outputs.md); Cloudflare Stream
    /// when absent.
    #[serde(default)]
    output: Option<Value>,
    /// The fields of the director's `configure` message.
    #[serde(default)]
    configure: Map<String, Value>,
}

#[derive(Deserialize)]
struct ViewQuery {
    /// Also answer the session's messages after this sequence number.
    after: Option<u64>,
}

impl Sessions {
    fn lock(&self) -> MutexGuard<'_, HashMap<String, Arc<Headless>>> {
        self.open.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn get(&self, id: &str) -> Result<Arc<Headless>, ApiError> {
        self.lock()
            .get(id)
            .cloned()
            .ok_or_else(|| ApiError::new(ErrorKind::NotFound, format!("no director session {id}")))
    }

    async fn create(self: &Arc<Self>, ctx: &ServeCtx, body: Value) -> Result<Value, ApiError> {
        let b: CreateBody =
            serde_json::from_value(body).map_err(|e| ApiError::invalid(e.to_string()))?;
        if b.max_seconds == Some(0) {
            return Err(ApiError::invalid_param("max_seconds", "at least 1 second"));
        }
        let mut configure = b.configure;
        configure.insert("type".into(), "configure".into());
        if let Some(o) = b.output {
            configure.insert("x_fv_output".into(), o);
        }
        // Nobody is connected: without an output there is nothing to see.
        if configure.get("x_fv_output").is_none_or(Value::is_null) {
            configure.insert("x_fv_output".into(), json!({"kind": "cloudflare"}));
        }
        let h = self
            .director
            .create_headless(ctx, &b.model, b.max_seconds)
            .await?;
        self.lock().insert(h.id().to_owned(), h.clone());
        self.forget_after_end(h.clone());
        if let Err(e) = h.send(Value::Object(configure), CONFIGURE_WAIT).await {
            // A refused configure is a refused request: free the machine.
            self.lock().remove(h.id());
            h.stop().await;
            return Err(e);
        }
        Ok(h.view())
    }

    fn forget_after_end(self: &Arc<Self>, h: Arc<Headless>) {
        let st = self.clone();
        tokio::spawn(async move {
            // An error is the session's task gone: ended as well.
            let _ = h.handle.closed().wait_for(|c| *c).await;
            tokio::time::sleep(KEEP_ENDED).await;
            st.lock().remove(h.id());
        });
    }

    fn view(&self, id: &str, after: Option<u64>) -> Result<Value, ApiError> {
        let h = self.get(id)?;
        h.handle.beat();
        let mut v = h.view();
        if let Some(n) = after {
            v["messages"] = h.mailbox().after(n).into();
        }
        Ok(v)
    }

    async fn message(&self, id: &str, body: Value) -> Result<Value, ApiError> {
        let h = self.get(id)?;
        let answer = h.send(body, ANSWER_WAIT).await?;
        Ok(json!({"id": h.id(), "answer": answer, "session": h.view()}))
    }

    async fn stop(&self, id: &str) -> Result<Value, ApiError> {
        let h = self.get(id)?;
        h.stop().await;
        Ok(h.view())
    }
}

fn reply(status: StatusCode, r: Result<Value, ApiError>) -> Response {
    match r {
        Ok(v) => (status, Json(v)).into_response(),
        Err(e) => err_reply(&e),
    }
}

/// The answer to a request without the native API's key.
fn refused(ctx: &ServeCtx, headers: &HeaderMap) -> Option<Response> {
    ctx.auth()
        .authenticate(ProtocolId::Native, headers)
        .err()
        .map(|e| err_reply(&e))
}

type St = State<ServeCtx>;

pub fn routes(director: Arc<DirectorService>) -> Router<ServeCtx> {
    let st = Arc::new(Sessions {
        director,
        open: Mutex::default(),
    });
    let (s1, s2, s3, s4, s5) = (st.clone(), st.clone(), st.clone(), st.clone(), st);
    Router::new()
        .route(
            "/fv/v1/director/sessions",
            get(move |State(ctx): St, headers: HeaderMap| async move {
                if let Some(r) = refused(&ctx, &headers) {
                    return r;
                }
                let data: Vec<Value> = s1.lock().values().map(|h| h.view()).collect();
                Json(json!({"object": "list", "data": data})).into_response()
            })
            .post(
                move |State(ctx): St, headers: HeaderMap, Json(body): Json<Value>| async move {
                    if let Some(r) = refused(&ctx, &headers) {
                        return r;
                    }
                    reply(StatusCode::CREATED, s2.create(&ctx, body).await)
                },
            ),
        )
        .route(
            "/fv/v1/director/sessions/{id}",
            get(
                move |State(ctx): St,
                      headers: HeaderMap,
                      Path(id): Path<String>,
                      Query(q): Query<ViewQuery>| async move {
                    if let Some(r) = refused(&ctx, &headers) {
                        return r;
                    }
                    reply(StatusCode::OK, s3.view(&id, q.after))
                },
            )
            .delete(
                move |State(ctx): St, headers: HeaderMap, Path(id): Path<String>| async move {
                    if let Some(r) = refused(&ctx, &headers) {
                        return r;
                    }
                    reply(StatusCode::OK, s4.stop(&id).await)
                },
            ),
        )
        .route(
            "/fv/v1/director/sessions/{id}/messages",
            post(
                move |State(ctx): St,
                      headers: HeaderMap,
                      Path(id): Path<String>,
                      Json(body): Json<Value>| async move {
                    if let Some(r) = refused(&ctx, &headers) {
                        return r;
                    }
                    reply(StatusCode::OK, s5.message(&id, body).await)
                },
            ),
        )
        .layer(DefaultBodyLimit::max(BODY_MAX))
}
