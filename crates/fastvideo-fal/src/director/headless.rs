//! A director session without a WebRTC peer
//! (docs/adr/0026-headless-director-story-writer.md).
//!
//! The session is the same one [`super::session`] runs for a browser: the
//! control state machine, the prompt deck, anchored chunks or one causal
//! rollout. What differs is the client's end. Media goes only to the
//! session's output copy (`x_fv_output`: a WHIP push to Cloudflare Stream,
//! …), so nothing is encoded for a peer; control messages come in through
//! [`Headless::send`] and the session's answers and events collect in a
//! [`Mailbox`] a caller reads over HTTP. That is what a host whose proxy
//! carries HTTP but no UDP can offer (a RunPod pod).
//!
//! With nobody connected, two things end the session that a peer's would
//! not need: its output ending (nobody can see it any more), and
//! [`super::DirectorConfig::headless_idle`] without a request.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use fastvideo_protocol::{ApiError, EndReason, SessionState};
use fastvideo_webrtc::channel::{ChannelMessage, FAL_CONTROL};
use fastvideo_webrtc::host::PeerEvent;
use serde_json::{json, Value};
use tokio::sync::{mpsc, watch};

use super::session::SessionHandle;

/// Messages kept for readers.
const KEEP_MESSAGES: usize = 256;
/// Expanded segments kept in the view.
const KEEP_SEGMENTS: usize = 24;

#[derive(Default)]
struct Inner {
    seq: u64,
    messages: VecDeque<(u64, Value)>,
    configured: Option<Value>,
    applied: Option<u64>,
    segments: VecDeque<Value>,
    chunk: Option<Value>,
    metrics: Option<Value>,
    output: Option<Value>,
    playback: Option<Value>,
    output_ready: bool,
    output_error: Option<String>,
    error: Option<String>,
}

/// What the session said: the last messages by sequence number, and the
/// state they add up to.
pub struct Mailbox {
    inner: Mutex<Inner>,
    seq: watch::Sender<u64>,
}

impl Default for Mailbox {
    fn default() -> Self {
        Self {
            inner: Mutex::default(),
            seq: watch::channel(0).0,
        }
    }
}

impl Mailbox {
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The session's side: one server message.
    pub(super) fn push(&self, v: Value) {
        let seq = {
            let mut g = self.lock();
            let text = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_owned);
            match v["type"].as_str().unwrap_or_default() {
                "configured" => {
                    g.output = v.get("x_fv_output").cloned();
                    g.configured = Some(v.clone());
                }
                "prompt_applied" => g.applied = v["prompt_version"].as_u64(),
                "segment_expanded" => {
                    g.segments.push_back(v.clone());
                    while g.segments.len() > KEEP_SEGMENTS {
                        g.segments.pop_front();
                    }
                }
                "chunk" => g.chunk = Some(v.clone()),
                "session_metrics" => g.metrics = Some(v.clone()),
                "output_ready" => {
                    g.output_ready = true;
                    g.output_error = None;
                    g.output = v.get("output").cloned();
                    g.playback = v.get("playback").cloned();
                }
                "output_error" => g.output_error = text("message"),
                "error" => g.error = text("error"),
                _ => {}
            }
            g.seq += 1;
            let seq = g.seq;
            g.messages.push_back((seq, v));
            while g.messages.len() > KEEP_MESSAGES {
                g.messages.pop_front();
            }
            seq
        };
        self.seq.send_replace(seq);
    }

    /// The last sequence number.
    pub fn seq(&self) -> u64 {
        self.lock().seq
    }

    /// The messages after `seq`, each with its `seq`.
    pub fn after(&self, seq: u64) -> Vec<Value> {
        self.lock()
            .messages
            .iter()
            .filter(|(n, _)| *n > seq)
            .map(|(n, v)| {
                let mut v = v.clone();
                v["seq"] = json!(n);
                v
            })
            .collect()
    }

    /// The first message after `seq` that `want` accepts, waiting for it at
    /// most `timeout`.
    pub async fn wait(
        &self,
        seq: u64,
        timeout: Duration,
        want: impl Fn(&Value) -> bool,
    ) -> Option<Value> {
        let mut rx = self.seq.subscribe();
        tokio::time::timeout(timeout, async {
            loop {
                rx.borrow_and_update();
                if let Some(v) = self.after(seq).into_iter().find(&want) {
                    return Some(v);
                }
                if rx.changed().await.is_err() {
                    return None;
                }
            }
        })
        .await
        .ok()
        .flatten()
    }
}

/// The caller's end of a headless session.
pub struct Headless {
    pub handle: Arc<SessionHandle>,
    pub model: String,
    /// One causal rollout (LongLive, SF-Wan); else anchored clips.
    pub causal: bool,
    pub max_seconds: Option<u64>,
    pub(super) mailbox: Arc<Mailbox>,
    pub(super) tx: mpsc::UnboundedSender<PeerEvent>,
    /// The next `prompt_version`.
    pub(super) version: Mutex<u64>,
}

impl Headless {
    pub fn id(&self) -> &str {
        &self.handle.id
    }

    pub fn is_open(&self) -> bool {
        self.handle.is_open()
    }

    pub fn mailbox(&self) -> &Mailbox {
        &self.mailbox
    }

    fn post(&self, v: &Value) -> Result<(), ApiError> {
        self.handle.beat();
        self.tx
            .send(PeerEvent::Message(ChannelMessage::text(
                FAL_CONTROL,
                v.to_string(),
            )))
            .map_err(|_| ApiError::conflict("the session has ended"))
    }

    /// Sends a client message (`configure`, `prompt`, `stop`, `ping`) and
    /// waits at most `timeout` for the session's answer to it. A versioned
    /// message without a `prompt_version` gets the next one. A refusal is
    /// an [`ApiError`] with the session's words; `Ok(None)`: no answer yet
    /// (it shows in the messages later).
    pub async fn send(&self, mut msg: Value, timeout: Duration) -> Result<Option<Value>, ApiError> {
        let Some(ty) = msg.get("type").and_then(Value::as_str).map(str::to_owned) else {
            return Err(ApiError::invalid_param(
                "type",
                "missing string field `type`",
            ));
        };
        if !self.is_open() {
            return Err(ApiError::conflict("the session has ended"));
        }
        let versioned = matches!(ty.as_str(), "configure" | "prompt");
        let seq = self.mailbox.seq();
        let mut version = None;
        if versioned {
            let mut next = self.version.lock().unwrap_or_else(|e| e.into_inner());
            if msg.get("prompt_version").is_none_or(Value::is_null) {
                // `configure` starts the sequence, also after a refused one.
                msg["prompt_version"] = json!(if ty == "configure" { 1 } else { *next });
            }
            version = msg["prompt_version"].as_u64();
            if let Some(v) = version {
                *next = (*next).max(v.saturating_add(1));
            }
            // Under the lock: versions reach the session in order.
            self.post(&msg)?;
        } else {
            self.post(&msg)?;
        }
        let answer = self
            .mailbox
            .wait(seq, timeout, |m| {
                let mine = m["prompt_version"].as_u64() == version;
                match m["type"].as_str().unwrap_or_default() {
                    "error" => mine || m["prompt_version"].is_null(),
                    "configured" => ty == "configure",
                    "prompt_pending" | "prompt_applied" | "prompt_rejected" => {
                        ty == "prompt" && mine
                    }
                    "pong" => ty == "ping",
                    "stream_exhausted" => ty == "stop",
                    _ => false,
                }
            })
            .await;
        match answer {
            Some(a) if a["type"] == "error" || a["type"] == "prompt_rejected" => {
                let text = a["error"]
                    .as_str()
                    .or_else(|| a["reason"].as_str())
                    .unwrap_or("refused");
                Err(ApiError::invalid(text))
            }
            a => Ok(a),
        }
    }

    /// Ends the session and waits (briefly) until its engine session is
    /// released.
    pub async fn stop(&self) {
        if self.is_open() && self.post(&json!({"type": "stop"})).is_err() {
            self.handle.end();
        }
        let mut closed = self.handle.closed();
        let mut done = async |t: Duration| {
            tokio::time::timeout(t, closed.wait_for(|c| *c))
                .await
                .is_ok()
        };
        if !done(Duration::from_secs(5)).await {
            // A session busy inside one message never reads `stop`.
            self.handle.end();
            done(Duration::from_secs(5)).await;
        }
    }

    /// The session as `/fv/v1/streams` shows a stream (`status`, `output`,
    /// `playback`), plus what the director adds: the settings, the prompt
    /// version on air, the segments as written, the last chunk.
    pub fn view(&self) -> Value {
        let state = self.handle.state();
        let g = self.mailbox.lock();
        let (name, end) = match &state {
            SessionState::Closing => ("closed", None),
            SessionState::Closed(r) => ("closed", Some(r.clone())),
            _ if g.chunk.is_none() && !g.output_ready => ("starting", None),
            _ if !g.output_ready => ("publishing", None),
            _ => ("streaming", None),
        };
        let error = match &end {
            Some(EndReason::Error(e)) => Some(e.message.clone()),
            _ => g.error.clone(),
        };
        let end = end.map(|r| match r {
            EndReason::Stopped => "stopped",
            EndReason::TimedOut => "timed_out",
            EndReason::SessionLimit => "session_limit",
            EndReason::Evicted => "evicted",
            EndReason::Error(_) => "error",
            EndReason::ClientGone => "idle",
        });
        json!({
            "id": self.handle.id,
            "object": "fv.director_session",
            "model": self.model,
            "mode": "director",
            "causal": self.causal,
            "max_seconds": self.max_seconds,
            "status": {
                "state": name,
                "end_reason": end,
                "error": error,
                "output_error": g.output_error,
            },
            "output": g.output,
            "playback": g.playback,
            "configured": g.configured,
            "prompt_version": g.applied,
            "segments": g.segments,
            "chunk": g.chunk,
            "metrics": g.metrics,
            "seq": g.seq,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn the_mailbox_numbers_and_bounds_messages() {
        let m = Mailbox::default();
        for i in 0..(KEEP_MESSAGES + 10) {
            m.push(json!({"type": "pong", "n": i}));
        }
        let last = (KEEP_MESSAGES + 10) as u64;
        assert_eq!(m.seq(), last);
        assert_eq!(m.after(0).len(), KEEP_MESSAGES);
        let two = m.after(last - 2);
        assert_eq!(two.len(), 2);
        assert_eq!(two[1]["seq"], last);
        // `wait` sees what is there, and what comes.
        let at = Duration::from_millis(50);
        assert!(m.wait(last - 1, at, |_| true).await.is_some());
        assert!(m.wait(last, at, |_| true).await.is_none());
        let m = Arc::new(m);
        let m2 = m.clone();
        let t = tokio::spawn(async move {
            m2.wait(last, Duration::from_secs(5), |v| v["type"] == "error")
                .await
        });
        tokio::time::sleep(at).await;
        m.push(json!({"type": "pong"}));
        m.push(json!({"type": "error", "error": "x"}));
        assert_eq!(t.await.unwrap().unwrap()["error"], "x");
    }
}
