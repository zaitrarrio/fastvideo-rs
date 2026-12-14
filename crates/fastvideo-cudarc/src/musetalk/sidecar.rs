//! The lip-sync sidecar for the Wan family: a finished clip plus a speech
//! WAV in, the same clip with the mouth re-rendered and the speech muxed
//! as AAC out. Mirror of `mmaudio::sidecar`, inverse direction.
//!
//! Opt-in: `FASTVIDEO_WAN_LIPSYNC=<speech.wav>` (or `--lipsync <wav>`).
//! Weights: `FASTVIDEO_MUSETALK_WEIGHTS` / `MUSETALK_MODEL_PATH` (default
//! `$FV_WEIGHTS/musetalk-v15`, `/workspace/weights/musetalk-v15`).
//! Face bboxes: `FASTVIDEO_MUSETALK_BBOX` is **required** in v1 (no face
//! detector port yet) — either a path to a JSON file `[[x1,y1,x2,y2],...]`
//! (per output or per source frame) or a single `"x1,y1,x2,y2"` box
//! broadcast to every frame. Missing/invalid is a loud error.
//!
//! Ordering with the MMAudio sidecar: MuseTalk rewrites the video stream
//! and owns the audio track, so it must run first and the two are
//! mutually exclusive in v1 (the caller enforces that; see port doc).

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use super::blend::Bbox;
use super::pipeline::{MuseTalkPipeline, MuseTalkRequest};
use crate::wan::pipeline::{PipelineError, Result};

fn msg(s: impl Into<String>) -> PipelineError {
    PipelineError::Message(s.into())
}

/// Speech WAV path from `FASTVIDEO_WAN_LIPSYNC`, if set and non-empty.
pub fn lipsync_audio() -> Option<PathBuf> {
    fastvideo_models::settings::env_var_os("FASTVIDEO_WAN_LIPSYNC")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
}

/// `FASTVIDEO_WAN_LIPSYNC` set to a speech WAV path turns the sidecar on.
pub fn requested() -> bool {
    lipsync_audio().is_some()
}

pub fn weights_root() -> PathBuf {
    if let Some(p) = fastvideo_models::settings::env_var_os("FASTVIDEO_MUSETALK_WEIGHTS")
        .or_else(|| std::env::var_os("MUSETALK_MODEL_PATH"))
    {
        return PathBuf::from(p);
    }
    let base = std::env::var_os("FV_WEIGHTS")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/workspace/weights"));
    base.join("musetalk-v15")
}

/// One resident pipeline per process (loaded on first use).
pub fn shared() -> Result<&'static Mutex<MuseTalkPipeline>> {
    static PIPE: OnceLock<Mutex<MuseTalkPipeline>> = OnceLock::new();
    if let Some(p) = PIPE.get() {
        return Ok(p);
    }
    let p = MuseTalkPipeline::load(&weights_root())?;
    Ok(PIPE.get_or_init(|| Mutex::new(p)))
}

#[derive(Debug, Clone)]
pub struct SidecarReport {
    /// The mp4, replaced in place (dubbed video + speech AAC).
    pub mp4: PathBuf,
    /// Frames the caller said the clip has (`num_frames` argument).
    pub requested_frames: usize,
    /// Frames actually written (audio-driven; may differ).
    pub frames: usize,
    pub clip_s: f64,
    pub face_s: f64,
    pub audio_s: f64,
    pub unet_s: f64,
    pub blend_s: f64,
    /// Whole sidecar stage (generate + mux + rename).
    pub total_s: f64,
}

impl SidecarReport {
    pub fn lipsync_rtf(&self) -> f64 {
        self.total_s / self.clip_s
    }
}

/// Parse `FASTVIDEO_MUSETALK_BBOX`: a JSON file path
/// (`[[x1,y1,x2,y2],...]`) or one `"x1,y1,x2,y2"` box. Required in v1.
pub fn bboxes_from_env() -> Result<Vec<Bbox>> {
    let raw = fastvideo_models::settings::env_var("FASTVIDEO_MUSETALK_BBOX").unwrap_or_default();
    let raw = raw.trim();
    if raw.is_empty() {
        return Err(msg(
            "MuseTalk: FASTVIDEO_MUSETALK_BBOX is required (v1 has no face detector); \
             set it to a JSON file of [[x1,y1,x2,y2],...] or one \"x1,y1,x2,y2\" box",
        ));
    }
    parse_bboxes(raw)
}

pub(crate) fn parse_bboxes(raw: &str) -> Result<Vec<Bbox>> {
    let path = Path::new(raw);
    if path.is_file() {
        let text = std::fs::read_to_string(path)
            .map_err(|e| msg(format!("MuseTalk: bbox file {}: {e}", path.display())))?;
        let value: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| msg(format!("MuseTalk: bbox JSON {}: {e}", path.display())))?;
        let rows = value
            .as_array()
            .ok_or_else(|| msg("MuseTalk: bbox JSON must be [[x1,y1,x2,y2],...]"))?;
        if rows.is_empty() {
            return Err(msg("MuseTalk: bbox JSON is empty"));
        }
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            let cells = row
                .as_array()
                .filter(|c| c.len() == 4)
                .ok_or_else(|| msg(format!("MuseTalk: bbox row {row} is not [x1,y1,x2,y2]")))?;
            let mut bbox = [0i32; 4];
            for (i, cell) in cells.iter().enumerate() {
                let v = cell
                    .as_f64()
                    .ok_or_else(|| msg(format!("MuseTalk: bbox value {cell} is not a number")))?;
                bbox[i] = v.round() as i32;
            }
            out.push(bbox);
        }
        return Ok(out);
    }
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.len() == 4 {
        let mut bbox = [0i32; 4];
        for (i, part) in parts.iter().enumerate() {
            bbox[i] = part
                .parse::<f64>()
                .map(|v| v.round() as i32)
                .map_err(|_| msg(format!("MuseTalk: bbox component {part:?} is not a number")))?;
        }
        return Ok(vec![bbox]);
    }
    Err(msg(format!(
        "MuseTalk: FASTVIDEO_MUSETALK_BBOX={raw:?} is neither an existing JSON file nor \"x1,y1,x2,y2\""
    )))
}

/// Dub `mp4` with speech `audio`, mux the speech as AAC, replace `mp4`
/// in place. `num_frames`/`fps` describe the caller's clip; the output
/// frame count is audio-driven (upstream), reported in the report.
pub fn run_on_mp4(mp4: &Path, audio: &Path, num_frames: usize, fps: u32) -> Result<SidecarReport> {
    let t_all = Instant::now();
    if !mp4.is_file() {
        return Err(msg(format!("MuseTalk: mp4 {} not found", mp4.display())));
    }
    if !audio.is_file() {
        return Err(msg(format!(
            "MuseTalk: audio {} not found",
            audio.display()
        )));
    }
    if fps == 0 {
        return Err(msg("MuseTalk: fps must be > 0"));
    }
    let req = MuseTalkRequest {
        video: mp4.to_path_buf(),
        audio: audio.to_path_buf(),
        bboxes: bboxes_from_env()?,
        fps,
    };
    let silent = mp4.with_extension("lipsync.mp4");
    let pipe = shared()?.lock().map_err(|_| msg("musetalk lock"))?;
    let output = pipe.generate_impl(&req, &silent, false)?;
    drop(pipe);
    mux(&silent, audio)?;
    std::fs::rename(&silent, mp4).map_err(|e| msg(e.to_string()))?;
    Ok(SidecarReport {
        mp4: mp4.to_path_buf(),
        requested_frames: num_frames,
        frames: output.frames,
        clip_s: output.frames as f64 / f64::from(fps),
        face_s: output.face_s,
        audio_s: output.audio_s,
        unet_s: output.unet_s,
        blend_s: output.blend_s,
        total_s: t_all.elapsed().as_secs_f64(),
    })
}

/// `ffmpeg -i video -i audio -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac
/// -shortest`, replacing `mp4`, then refuse a result without an audio
/// stream (mirror of `mmaudio::sidecar::mux`).
pub fn mux(mp4: &Path, audio: &Path) -> Result<()> {
    let tmp = mp4.with_extension("av.mp4");
    let st = std::process::Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-i"])
        .arg(mp4)
        .arg("-i")
        .arg(audio)
        .args([
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
        ])
        .arg(&tmp)
        .status()
        .map_err(|e| msg(format!("ffmpeg mux: {e}")))?;
    if !st.success() {
        return Err(msg(format!("ffmpeg mux failed: {st}")));
    }
    let probe = std::process::Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "csv=p=0",
        ])
        .arg(&tmp)
        .output()
        .map_err(|e| msg(format!("ffprobe: {e}")))?;
    if !String::from_utf8_lossy(&probe.stdout).contains("audio") {
        return Err(msg(format!("muxed {} has no audio stream", tmp.display())));
    }
    std::fs::rename(&tmp, mp4).map_err(|e| msg(e.to_string()))
}
