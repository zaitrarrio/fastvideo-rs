//! Director sessions without a WebRTC peer
//! (docs/adr/0026-headless-director-story-writer.md): media only through the
//! output copy, control through [`Headless`]. Fake engine, fake writer, a
//! fake output that counts what it gets.

#![cfg(feature = "director")]

mod director_common;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use director_common::{fixture, Fixture, Opts};
use fastvideo_fal::director::Headless;
use fastvideo_media::output::{OutputCopy, OutputHook, OutputMedia, OutputOpener, OutputTap};
use fastvideo_protocol::{ApiError, EndReason, ErrorKind, SessionState};
use fastvideo_upsampler::{ChatBackend, ChatRequest, Service, Settings, UpsampleError};
use serde_json::{json, Value};

const T: Duration = Duration::from_secs(20);

#[derive(Default)]
struct Got {
    frames: usize,
    sizes: Vec<(u32, u32)>,
    audio: usize,
    ended: bool,
    media: Option<OutputMedia>,
    /// The copy's event sender, while it runs.
    events: Option<tokio::sync::mpsc::UnboundedSender<Value>>,
}

#[derive(Clone, Default)]
struct Output(Arc<Mutex<Got>>);

impl OutputOpener for Output {
    fn open(&self, request: &Value, media: OutputMedia) -> Result<OutputCopy, ApiError> {
        if request["kind"] != "fake" {
            return Err(ApiError::invalid_param("output.kind", "not a fake"));
        }
        let (tap, mut rx) = OutputTap::channel(256);
        let (tx, events) = tokio::sync::mpsc::unbounded_channel();
        let view = json!({"kind": "fake"});
        {
            let mut g = self.0.lock().unwrap();
            g.media = Some(media);
            g.events = Some(tx.clone());
        }
        let got = self.0.clone();
        tokio::spawn(async move {
            let mut ready = false;
            while let Some(t) = rx.recv().await {
                let mut g = got.lock().unwrap();
                if let Some(f) = &t.frame {
                    g.frames += 1;
                    if g.sizes.last() != Some(&(f.width, f.height)) {
                        g.sizes.push((f.width, f.height));
                    }
                    if !ready {
                        ready = true;
                        let _ = tx.send(json!({"type": "output_ready", "output": {"kind": "fake"}, "playback": {"whep_url": "https://play.example.test/x"}}));
                    }
                }
                g.audio += t.audio.map_or(0, |a| a.len());
            }
            got.lock().unwrap().ended = true;
        });
        Ok(OutputCopy { tap, events, view })
    }
}

/// Beat `n` for call `n`; `CUT` in the direction makes it a scene jump.
struct Writer(Mutex<usize>);

#[async_trait::async_trait]
impl ChatBackend for Writer {
    async fn complete(&self, req: &ChatRequest) -> Result<String, UpsampleError> {
        let n = {
            let mut n = self.0.lock().unwrap();
            *n += 1;
            *n
        };
        let cut = req
            .user
            .rsplit("NEW DIRECTION:")
            .next()
            .unwrap()
            .contains("CUT");
        Ok(json!({
            "beat_summary": format!("beat {n}"), "entity_ids": [], "new_entities": [],
            "opening": "Mid-stride.", "action": format!("Step {n}."), "camera": "", "lighting": "",
            "audio": "wind", "music": "", "dialogue": [], "cut": cut,
        })
        .to_string())
    }
}

async fn setup(o: Opts) -> (Fixture, Output) {
    let out = Output::default();
    let f = fixture(Opts {
        outputs: Some(OutputHook(Arc::new(out.clone()))),
        upsampler: Some(Arc::new(Service::new(
            Arc::new(Writer(Mutex::new(0))),
            Settings {
                model: "fake".into(),
                hedge: false,
                deck_size: 2,
                ..Settings::default()
            },
        ))),
        ..o
    })
    .await;
    (f, out)
}

fn configure(extra: Value) -> Value {
    let mut v = json!({"type": "configure", "prompt": "A lighthouse at dusk", "resolution": "480p",
        "upsample": true, "x_fv_output": {"kind": "fake"}});
    v.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    v
}

async fn until(h: &Headless, seq: u64, want: impl Fn(&Value) -> bool) -> Value {
    h.mailbox()
        .wait(seq, T, want)
        .await
        .unwrap_or_else(|| panic!("not seen in {:?}", h.mailbox().after(0)))
}

async fn closed(h: &Headless) -> EndReason {
    let mut rx = h.handle.closed();
    tokio::time::timeout(T, rx.wait_for(|c| *c))
        .await
        .expect("closes")
        .unwrap();
    match h.handle.state() {
        SessionState::Closed(r) => r,
        s => panic!("{s:?}"),
    }
}

/// LongLive, one rollout: the video reaches the output, the writer's
/// segments are in the view, a direction is applied, `stop` releases all.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_causal_session_streams_to_its_output_only() {
    let (f, out) = setup(Opts::default()).await;
    let h = f
        .svc
        .create_headless(&f.ctx, "longlive", Some(60))
        .await
        .unwrap();
    assert!(h.causal && h.is_open());
    // One session per machine.
    let e = f
        .svc
        .create_headless(&f.ctx, "longlive", None)
        .await
        .err()
        .unwrap();
    assert_eq!(e.kind, ErrorKind::Conflict);

    let a = h.send(configure(json!({})), T).await.unwrap().unwrap();
    assert_eq!(
        (a["type"].as_str(), a["prompt_version"].as_u64()),
        (Some("configured"), Some(1))
    );
    assert_eq!(a["upsample"], true);
    until(&h, 0, |m| m["type"] == "output_ready").await;
    let at = h.mailbox().seq();
    let a = h
        .send(
            json!({"type": "prompt", "prompt": "A storm arrives.", "replan": true}),
            T,
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(a["prompt_version"], 2, "numbered by the server: {a}");
    until(&h, at, |m| {
        m["type"] == "prompt_applied" && m["prompt_version"] == 2
    })
    .await;
    until(&h, at, |m| m["type"] == "chunk" && m["prompt_version"] == 2).await;
    let v = h.view();
    assert_eq!(v["status"]["state"], "streaming", "{v}");
    assert_eq!(v["playback"]["whep_url"], "https://play.example.test/x");
    assert_eq!(
        (v["causal"].as_bool(), v["max_seconds"].as_u64()),
        (Some(true), Some(60))
    );
    assert_eq!(v["prompt_version"], 2);
    let s = v["segments"].as_array().unwrap();
    assert!(s.iter().any(|s| s["direction_id"] == "2"), "{s:?}");
    assert!(
        s[0]["prompt"]
            .as_str()
            .unwrap()
            .starts_with("Mid-stride. Step 1."),
        "{s:?}"
    );

    h.stop().await;
    assert_eq!(closed(&h).await, EndReason::Stopped);
    let v = h.view();
    assert_eq!(
        (
            v["status"]["state"].as_str(),
            v["status"]["end_reason"].as_str()
        ),
        (Some("closed"), Some("stopped"))
    );
    assert_eq!(v["status"]["error"], Value::Null);
    {
        let g = out.0.lock().unwrap();
        assert!(g.frames > 0 && g.sizes == [(832, 480)], "{:?}", g.sizes);
        assert_eq!(
            g.media.as_ref().unwrap().audio_channels,
            None,
            "LongLive makes no sound"
        );
    }
    let e = h
        .send(json!({"type": "prompt", "prompt": "x"}), T)
        .await
        .unwrap_err();
    assert_eq!(e.kind, ErrorKind::Conflict);
    // The machine is free again.
    let h = f
        .svc
        .create_headless(&f.ctx, "longlive", None)
        .await
        .unwrap();
    h.stop().await;
}

/// H3 clips: audio reaches the output; a chunk is anchored on the last
/// frame unless the writer cuts away from it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_clip_session_anchors_chunks_and_honours_a_cut() {
    let (f, out) = setup(Opts {
        buffer_chunks: 2,
        ..Opts::default()
    })
    .await;
    let h = f.svc.create_headless(&f.ctx, "h3-max", None).await.unwrap();
    assert!(!h.causal);
    h.send(configure(json!({})), T).await.unwrap().unwrap();
    let c = until(&h, 0, |m| m["type"] == "chunk" && m["chunk_index"] == 1).await;
    assert_eq!(
        (
            c["trimmed_context_frames"].as_u64(),
            c["hard_cut"].as_bool()
        ),
        (Some(1), Some(false))
    );
    h.send(
        json!({"type": "prompt", "prompt": "CUT to the harbour.", "replan": true}),
        T,
    )
    .await
    .unwrap();
    let c = until(&h, 0, |m| m["type"] == "chunk" && m["prompt_version"] == 2).await;
    assert_eq!(
        (
            c["trimmed_context_frames"].as_u64(),
            c["hard_cut"].as_bool()
        ),
        (Some(0), Some(true)),
        "{c}"
    );
    h.stop().await;
    let g = out.0.lock().unwrap();
    assert_eq!(g.media.as_ref().unwrap().audio_channels, Some(2));
    assert!(g.audio > 0 && g.frames > 0);
}

/// Refusals carry the session's words; what cannot start says why.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn refusals_are_errors_not_messages() {
    let (f, _out) = setup(Opts::default()).await;
    assert_eq!(
        f.svc
            .create_headless(&f.ctx, "nope", None)
            .await
            .err()
            .unwrap()
            .kind,
        ErrorKind::InvalidRequest
    );
    let h = f
        .svc
        .create_headless(&f.ctx, "longlive", None)
        .await
        .unwrap();
    let e = h
        .send(configure(json!({"nonsense": 1})), T)
        .await
        .unwrap_err();
    assert!(e.message.contains("nonsense"), "{e:?}");
    let e = h
        .send(configure(json!({"x_fv_output": {"kind": "other"}})), T)
        .await
        .unwrap_err();
    assert!(e.message.contains("not a fake"), "{e:?}");
    h.send(configure(json!({})), T).await.unwrap().unwrap();
    let e = h.send(json!({"type": "prompt"}), T).await.unwrap_err();
    assert_eq!(e.kind, ErrorKind::InvalidRequest);
    // A refused message costs nothing: the next one is taken.
    let a = h
        .send(json!({"type": "prompt", "prompt": "A storm."}), T)
        .await
        .unwrap()
        .unwrap();
    assert_ne!(a["type"], "prompt_rejected", "{a}");
    h.stop().await;

    let f = fixture(Opts::default()).await;
    let e = f
        .svc
        .create_headless(&f.ctx, "longlive", None)
        .await
        .err()
        .unwrap();
    assert!(e.message.contains("no stream outputs"), "{e:?}");
}

/// Nobody can see a session whose output gave up: it ends, with the reason.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_dead_output_ends_the_session() {
    let (f, out) = setup(Opts::default()).await;
    let h = f
        .svc
        .create_headless(&f.ctx, "longlive", None)
        .await
        .unwrap();
    h.send(configure(json!({})), T).await.unwrap().unwrap();
    until(&h, 0, |m| m["type"] == "output_ready").await;
    let tx = out.0.lock().unwrap().events.clone().unwrap();
    tx.send(json!({"type": "output_error", "message": "the ingest refused us", "fatal": true}))
        .unwrap();
    tx.send(json!({"type": "output_ended", "reason": "error"}))
        .unwrap();
    assert!(
        matches!(closed(&h).await, EndReason::Error(e) if e.message == "the ingest refused us")
    );
    assert_eq!(h.view()["status"]["error"], "the ingest refused us");
}

/// A forgotten session ends; a request keeps it alive.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unattended_session_ends() {
    let (f, _out) = setup(Opts {
        headless_idle: Duration::from_millis(1200),
        ..Opts::default()
    })
    .await;
    let h = f
        .svc
        .create_headless(&f.ctx, "longlive", None)
        .await
        .unwrap();
    h.send(configure(json!({})), T).await.unwrap().unwrap();
    for _ in 0..6 {
        tokio::time::sleep(Duration::from_millis(400)).await;
        assert!(h.handle.beat(), "kept alive by requests");
    }
    assert_eq!(closed(&h).await, EndReason::ClientGone);
    assert_eq!(h.view()["status"]["end_reason"], "idle");
}
