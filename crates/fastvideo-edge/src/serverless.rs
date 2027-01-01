/*! Native job routing to fv-control-owned serverless endpoints. No RunPod
credentials or lifecycle policy live in the edge. The existing pod-family
dispatcher remains the primary route for ready matching models. */

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const PREFIX: &str = "fvsls_";
const MAX_COMPONENT: usize = 100;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub(crate) struct Target {
    pub id: String,
    pub models: Vec<String>,
    pub mode: String,
    #[serde(default)]
    pub tasks: BTreeMap<String, Vec<String>>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct Catalog {
    pub targets: Vec<Target>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Placement {
    Auto,
    Pod,
    Serverless,
}

impl Placement {
    fn parse(value: Option<&str>) -> Option<Self> {
        match value.unwrap_or("auto") {
            "auto" => Some(Self::Auto),
            "pod" => Some(Self::Pod),
            "serverless" => Some(Self::Serverless),
            _ => None,
        }
    }

    fn use_serverless(self, ready_pod: bool) -> bool {
        match self {
            Self::Auto => !ready_pod,
            Self::Pod => false,
            Self::Serverless => true,
        }
    }
}

fn valid_component(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= MAX_COMPONENT
        && s != "."
        && s != ".."
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
}

impl Catalog {
    fn pick(&self, model: &str) -> Option<&Target> {
        // Only a target explicitly allowed by the controller and with a
        // known waiting-job transport is eligible. Deterministic, no retries.
        self.targets
            .iter()
            .filter(|t| {
                valid_component(&t.id) && t.mode == "queue" && t.models.iter().any(|m| m == model)
            })
            .min_by(|a, b| a.id.cmp(&b.id))
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct JobAddress {
    pub target: String,
    pub job: String,
}

fn hex(s: &str) -> String {
    const HEX: &[u8] = b"0123456789abcdef";
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 15) as usize] as char);
    }
    out
}

fn unhex(s: &str) -> Option<String> {
    if s.is_empty() || s.len() > MAX_COMPONENT * 2 || !s.len().is_multiple_of(2) {
        return None;
    }
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    let nibble = |v: u8| (v as char).to_digit(16).map(|n| n as u8);
    for p in b.as_chunks::<2>().0 {
        out.push((nibble(p[0])? << 4) | nibble(p[1])?);
    }
    let s = String::from_utf8(out).ok()?;
    valid_component(&s).then_some(s)
}

impl JobAddress {
    fn encode(&self) -> Option<String> {
        (valid_component(&self.target) && valid_component(&self.job))
            .then(|| format!("{PREFIX}{}_{}", hex(&self.target), hex(&self.job)))
    }

    fn decode(id: &str) -> Option<Self> {
        let (target, job) = id.strip_prefix(PREFIX)?.split_once('_')?;
        let address = Self {
            target: unhex(target)?,
            job: unhex(job)?,
        };
        // Reject alternate encodings: a job has one canonical public id.
        (address.encode().as_deref() == Some(id)).then_some(address)
    }
}

/// One operator-configured HTTPS origin, not a request-provided URL. The
/// service secret is never forwarded across redirects.
fn control_origin(s: &str) -> Option<&str> {
    let origin = s.trim_end_matches('/');
    let host = origin.strip_prefix("https://")?;
    (!host.is_empty()
        && host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b':'))
        && !host.starts_with('.'))
    .then_some(origin)
}

#[cfg(target_arch = "wasm32")]
pub(crate) mod transport {
    use super::{control_origin, Catalog, JobAddress, Placement, PREFIX};
    use crate::edge::json_err;
    use fastvideo_dispatch_proto::front::{Registry, Verdict};
    use serde_json::{json, Value};
    use wasm_bindgen::JsValue;
    use worker::*;

    const SUBMIT_MAX: usize = 7 << 20;

    struct Control {
        origin: String,
        token: String,
        service: Option<Fetcher>,
    }

    impl Control {
        fn from_env(env: &Env) -> Option<Self> {
            // Same-account workers.dev origins cannot call each other with public fetch.
            // A private service binding overrides the optional external origin.
            let service = env.service("CONTROL").ok();
            let origin = if service.is_some() {
                "https://fv-control.internal".to_owned()
            } else {
                let url = env.var("FV_CONTROL_URL").ok()?.to_string();
                control_origin(&url)?.to_owned()
            };
            let token = env.secret("FV_CONTROL_TOKEN").ok()?.to_string();
            if token.is_empty() {
                return None;
            }
            Some(Self {
                origin,
                token,
                service,
            })
        }

        async fn call(
            &self,
            method: Method,
            path: &str,
            owner: Option<&str>,
            limit: Option<u32>,
            body: Option<Value>,
        ) -> Result<Response> {
            let headers = Headers::new();
            headers.set("authorization", &format!("Bearer {}", self.token))?;
            headers.set("content-type", "application/json")?;
            if let Some(owner) = owner {
                headers.set("x-fv-owner", owner)?;
            }
            if let Some(limit) = limit {
                headers.set("x-fv-max-in-flight", &limit.to_string())?;
            }
            let mut init = RequestInit::new();
            init.with_method(method)
                .with_headers(headers)
                .with_redirect(RequestRedirect::Manual)
                .with_body(body.map(|v| JsValue::from_str(&v.to_string())));
            let req = Request::new_with_init(&format!("{}{path}", self.origin), &init)?;
            if let Some(service) = &self.service {
                service.fetch_request(req).await
            } else {
                Fetch::Request(req).send().await
            }
        }

        async fn catalog(&self) -> Option<Catalog> {
            let mut r = self
                .call(
                    Method::Get,
                    "/internal/v1/serverless/catalog",
                    None,
                    None,
                    None,
                )
                .await
                .ok()?;
            if r.status_code() != 200 {
                return None;
            }
            r.json().await.ok()
        }
    }

    fn owner(v: &Verdict) -> Option<&str> {
        if v.valid && v.scheme.as_deref() == Some("bearer") {
            v.key.as_deref()
        } else {
            None
        }
    }

    fn no_store(mut r: Response) -> Result<Response> {
        r.headers_mut().set("cache-control", "no-store")?;
        Ok(r)
    }

    /// Do not relay arbitrary upstream HTTP bodies or credentials. A failed
    /// submit is never retried or sent to another target, even after a 502.
    fn failure(status: u16, submitting: bool) -> Result<Response> {
        let (status, kind, msg) = match status {
            400 | 413 | 422 => (
                status,
                "invalid_request",
                "fv-control refused this serverless request",
            ),
            404 => (404, "not_found", "serverless job or target not found"),
            409 => (
                409,
                "conflict",
                "serverless request conflicts with endpoint state or limits",
            ),
            429 => (
                429,
                "rate_limited",
                "serverless capacity or owner limit reached",
            ),
            402 => (402, "budget", "fv-control budget guard refused the request"),
            _ if submitting => (
                502,
                "submit_uncertain",
                "serverless submit failed; do not automatically resubmit",
            ),
            _ => (
                502,
                "unavailable",
                "fv-control serverless job service unavailable",
            ),
        };
        no_store(json_err(status, kind, msg)?)
    }

    fn quota_denial(v: &Verdict) -> Option<Result<Response>> {
        v.deny.as_ref().map(|d| {
            let mut r = json_err(429, "rate_limited", &d.message)?;
            if let Some(s) = d.retry_after {
                r.headers_mut().set("retry-after", &s.to_string())?;
            }
            no_store(r)
        })
    }

    /// Preserve the native job shape while assigning a stable edge id. The
    /// controller checks ownership again for every status/cancel lookup.
    async fn rewrite_job(
        mut r: Response,
        target: &str,
        public_id: Option<&str>,
        submitting: bool,
    ) -> Result<Response> {
        let status = r.status_code();
        if !(200..300).contains(&status) {
            return failure(status, submitting);
        }
        let mut value: Value = match r.json().await {
            Ok(v) => v,
            Err(_) => return failure(502, submitting),
        };
        let Some(id) = value.get("id").and_then(Value::as_str) else {
            return failure(502, submitting);
        };
        let address = JobAddress {
            target: target.to_owned(),
            job: id.to_owned(),
        };
        let Some(encoded) = address.encode() else {
            return failure(502, submitting);
        };
        if public_id.is_some_and(|p| p != encoded) {
            return failure(502, submitting);
        }
        value["id"] = json!(encoded);
        value["object"] = json!("fv.job");
        value["execution"] = json!({"provider":"runpod", "mode":"serverless", "target":target});
        no_store(Response::from_json(&value)?.with_status(if submitting { 202 } else { status }))
    }

    /// Called only for native POST /fv/v1/jobs, with the body the existing
    /// router already read. None hands control back to the original pod path.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn maybe_submit(
        env: &Env,
        headers: &Headers,
        raw: &[u8],
        model: Option<&str>,
        registry: &Registry,
        verdict: &Verdict,
        key_in_flight: u32,
    ) -> Result<Option<Response>> {
        let placement = headers.get("x-fv-execution")?;
        let Some(placement) = Placement::parse(placement.as_deref()) else {
            return Ok(Some(json_err(
                400,
                "invalid_request",
                "x-fv-execution must be auto, pod, or serverless",
            )?));
        };
        let ready_pod =
            model.is_some_and(|m| registry.pick(None, "native", Some(m), None).is_some());
        if placement == Placement::Pod && model.is_some() && !ready_pod {
            return Ok(Some(json_err(
                503,
                "loading",
                "no ready pod serves the requested model",
            )?));
        }
        if !placement.use_serverless(ready_pod) {
            return Ok(None);
        }
        let explicit = placement == Placement::Serverless;
        let Some(control) = Control::from_env(env) else {
            return if explicit {
                Ok(Some(json_err(
                    503,
                    "unavailable",
                    "serverless routing is not configured",
                )?))
            } else {
                Ok(None)
            };
        };
        let Some(model) = model else {
            return if explicit {
                Ok(Some(json_err(
                    400,
                    "invalid_request",
                    "serverless submission requires an explicit model",
                )?))
            } else {
                Ok(None)
            };
        };
        // No paid anonymous routing, even in a demo cluster with auth=none.
        let Some(owner) = owner(verdict) else {
            return if explicit {
                Ok(Some(json_err(
                    401,
                    "unauthorized",
                    "a valid Bearer API key is required for serverless generation",
                )?))
            } else {
                Ok(None)
            };
        };
        if let Some(r) = quota_denial(verdict) {
            return r.map(Some);
        }
        let Some(catalog) = control.catalog().await else {
            return if explicit {
                Ok(Some(json_err(
                    503,
                    "unavailable",
                    "fv-control serverless catalog unavailable",
                )?))
            } else {
                Ok(None)
            };
        };
        let Some(target) = catalog.pick(model) else {
            return if explicit {
                Ok(Some(json_err(
                    503,
                    "loading",
                    "no eligible serverless endpoint serves this model",
                )?))
            } else {
                Ok(None)
            };
        };
        if raw.len() > SUBMIT_MAX {
            return Ok(Some(json_err(
                413,
                "payload_too_large",
                "serverless accepts at most 7 MiB JSON; use signed media URLs",
            )?));
        }
        let body: Value = match serde_json::from_slice::<Value>(raw) {
            Ok(v) if v.get("model").and_then(Value::as_str) == Some(model) => v,
            _ => {
                return Ok(Some(json_err(
                    400,
                    "invalid_request",
                    "serverless requires a native JSON request with model",
                )?))
            }
        };
        let limit = if key_in_flight == 0 {
            1 // bounded default even when the pod quota is disabled
        } else {
            key_in_flight.saturating_sub(registry.owners.get(owner).copied().unwrap_or(0))
        };
        if limit == 0 {
            return Ok(Some(json_err(
                429,
                "rate_limited",
                "the key has reached its in-flight limit",
            )?));
        }
        let path = format!("/internal/v1/serverless/{}/jobs", target.id);
        let response = match control
            .call(
                Method::Post,
                &path,
                Some(owner),
                Some(limit.clamp(1, 8)),
                Some(json!({"owner":owner,"request":body})),
            )
            .await
        {
            Ok(r) => r,
            Err(_) => return failure(502, true).map(Some),
        };
        rewrite_job(response, &target.id, None, true)
            .await
            .map(Some)
    }

    /// A reserved native job id belongs only to its controller endpoint,
    /// never a pod or another serverless endpoint. No new render is invoked.
    pub(crate) async fn maybe_job(
        env: &Env,
        method: &Method,
        path: &str,
        verdict: &Verdict,
    ) -> Result<Option<Response>> {
        let Some(rest) = path.strip_prefix("/fv/v1/jobs/") else {
            return Ok(None);
        };
        if !rest.starts_with(PREFIX) {
            return Ok(None);
        }
        let (id, content) = rest
            .strip_suffix("/content")
            .map(|s| (s, true))
            .unwrap_or((rest, false));
        let Some(address) = JobAddress::decode(id) else {
            return Ok(Some(json_err(
                404,
                "not_found",
                "invalid serverless job id",
            )?));
        };
        if !matches!(method, Method::Get | Method::Delete) || (content && *method != Method::Get) {
            return Ok(Some(json_err(
                405,
                "invalid_request",
                "unsupported serverless job operation",
            )?));
        }
        let Some(owner) = owner(verdict) else {
            return Ok(Some(json_err(
                401,
                "unauthorized",
                "a valid Bearer API key is required",
            )?));
        };
        let Some(control) = Control::from_env(env) else {
            return Ok(Some(json_err(
                503,
                "unavailable",
                "serverless routing is not configured",
            )?));
        };
        let path = format!(
            "/internal/v1/serverless/{}/jobs/{}",
            address.target, address.job
        );
        let r = match control
            .call(method.clone(), &path, Some(owner), None, None)
            .await
        {
            Ok(r) => r,
            Err(_) => return failure(502, false).map(Some),
        };
        let mut r = rewrite_job(r, &address.target, Some(id), false).await?;
        if !content || r.status_code() / 100 != 2 {
            return Ok(Some(r));
        }
        let value: Value = r.json().await?;
        if value.get("status").and_then(Value::as_str) != Some("succeeded") {
            return Ok(Some(json_err(
                409,
                "conflict",
                "job has no completed output",
            )?));
        }
        let Some(url) = value.pointer("/output/url").and_then(Value::as_str) else {
            return Ok(Some(json_err(
                409,
                "conflict",
                "job has no downloadable output",
            )?));
        };
        if !url.starts_with("https://") || url.bytes().any(|b| b.is_ascii_control()) {
            return failure(502, false).map(Some);
        }
        let mut redirect = Response::empty()?.with_status(302);
        redirect.headers_mut().set("location", url)?;
        no_store(redirect).map(Some)
    }

    /// Static placement metadata only. We intentionally do not synthesize
    /// full ModelCaps, quality claims or GPU readiness from endpoint specs.
    pub(crate) async fn targets(env: &Env, verdict: &Verdict) -> Value {
        if owner(verdict).is_none() {
            return json!([]);
        }
        let Some(control) = Control::from_env(env) else {
            return json!([]);
        };
        let Some(catalog) = control.catalog().await else {
            return json!([]);
        };
        let targets: Vec<_> = catalog
            .targets
            .into_iter()
            .filter(|t| super::valid_component(&t.id) && t.mode == "queue")
            .collect();
        json!(targets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_placement_and_ready_pod_priority() {
        assert_eq!(Placement::parse(None), Some(Placement::Auto));
        assert!(!Placement::Auto.use_serverless(true));
        assert!(Placement::Auto.use_serverless(false));
        assert!(!Placement::Pod.use_serverless(false));
        assert!(Placement::Serverless.use_serverless(true));
        assert_eq!(Placement::parse(Some("unexpected")), None);
    }

    #[test]
    fn exact_model_allowlist_and_deterministic_pick() {
        let target = |id: &str, mode: &str, model: &str| Target {
            id: id.into(),
            mode: mode.into(),
            models: vec![model.into()],
            tasks: BTreeMap::new(),
        };
        let catalog = Catalog {
            targets: vec![
                target("lb", "lb", "h3"),
                target("z", "queue", "h3"),
                target("a", "queue", "h3"),
                target("../escape", "queue", "h3"),
                target("ltx", "queue", "ltx"),
            ],
        };
        assert_eq!(catalog.pick("h3").unwrap().id, "a");
        assert_eq!(catalog.pick("ltx").unwrap().id, "ltx");
        assert!(catalog.pick("H3").is_none());
        assert!(catalog.pick("unknown").is_none());
    }

    #[test]
    fn owner_checked_opaque_address_is_path_safe_and_round_trips() {
        let addr = JobAddress {
            target: "x._-".into(),
            job: "job-with_._punctuation".into(),
        };
        let id = addr.encode().unwrap();
        assert_eq!(JobAddress::decode(&id), Some(addr));
        assert!(JobAddress::decode("fvsls_2e2e_61").is_none());
        assert!(JobAddress::decode("fvsls_61_2f").is_none());
        assert!(JobAddress::decode("fvsls_61_61_extra").is_none());
        assert!(JobAddress::decode("fvsls_6A_61").is_none());
        assert!(JobAddress::decode("native-job").is_none());
    }

    #[test]
    fn controller_origin_rejects_url_path_and_credentials() {
        assert_eq!(
            control_origin("https://control.example/"),
            Some("https://control.example")
        );
        for url in [
            "http://control.example",
            "https://a@b",
            "https://a/b",
            "https://a?x=1",
            "https://a#x",
            "https://a\\b",
        ] {
            assert!(control_origin(url).is_none());
        }
    }
}
