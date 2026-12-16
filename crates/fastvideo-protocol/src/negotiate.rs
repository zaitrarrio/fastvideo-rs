//! `negotiate()`: request + caps + staged inputs -> `ResolvedJob` (design §3.2).
//!
//! Rules, applied in this order (the first failure wins):
//!
//! 1. The model resolves through aliases ([`resolve_model`], before
//!    `negotiate`, which receives the chosen caps).
//! 2. `task ∈ caps.tasks`, and the inputs fit the task (I2V: one first frame;
//!    Keyframes: last, or first+last; Ref2V: references only; T2V: none).
//!    Provider-file refs are refused here too.
//! 3. The canvas resolves (H3: `fastvideo_models::h3::config::resolve_canvas_size`
//!    and `check_canvas`; others: its short-edge generalization).
//! 4. The frame count resolves on the grid.
//! 5. The fps is allowed.
//! 6. Reference limits hold.
//! 7. Knobs: any knob the caps do not honour -> `InvalidRequest` naming the
//!    field ("refuse, do not drop").
//! 8. Audio: `Sidecar` requires `via_sidecar`; input audio needs a model path.
//!
//! Engine gaps (design §4.7) answer `Unsupported(GapId)` at the rule that
//! detects them. [`precheck`] runs every rule that does not need staged media,
//! so handlers can refuse before downloading anything.

use std::path::PathBuf;

use fastvideo_models::h3::config as h3;
use serde::{Deserialize, Serialize};

use crate::caps::{CanvasCaps, ModelCaps, Tier};
use crate::error::{ApiError, GapId};
use crate::request::{
    Anchor, AudioOut, AudioRole, CanvasSpec, EditOp, ExtendAt, Family, GenerationRequest, Length,
    MediaKind, MediaRef, ModelId, Ratio, RetakeMode, SamplingOverrides, Snap, Task,
};

/// Media staged by serve-kit ingestion, in request order.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StagedInputs {
    pub keyframes: Vec<(Anchor, StagedMedia)>,
    pub references: Vec<(MediaKind, StagedMedia)>,
    pub audio_in: Option<StagedMedia>,
    /// Retake / extend: the source video.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_in: Option<StagedMedia>,
}

/// One staged input file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StagedMedia {
    pub path: PathBuf,
    pub mime: String,
    pub bytes: u64,
    pub probe: MediaProbe,
}

/// What probing found (image decode / ffprobe). Missing facts are `None`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MediaProbe {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub duration_s: Option<f64>,
    pub fps: Option<f64>,
    pub audio_rate: Option<u32>,
    /// The first video stream's frame count, when the container says
    /// (`nb_frames`, the MP4 sample count).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames: Option<u32>,
}

impl MediaProbe {
    /// `(width, height)` when both are known and non-zero.
    pub fn dims(&self) -> Option<(u32, u32)> {
        match (self.width, self.height) {
            (Some(w), Some(h)) if w > 0 && h > 0 => Some((w, h)),
            _ => None,
        }
    }
}

/// What the output's audio will be.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "plan", rename_all = "snake_case")]
pub enum AudioPlan {
    /// The model's own audio at its native format.
    Native { rate: u32, channels: u8 },
    /// The model makes audio but the output drops it (`AudioOut::Silent`).
    Drop,
    /// MMAudio V2A sidecar.
    Sidecar,
    /// Video-only output.
    None,
}

impl AudioPlan {
    /// Whether the output file carries an audio stream.
    pub fn has_audio(&self) -> bool {
        matches!(self, AudioPlan::Native { .. } | AudioPlan::Sidecar)
    }
}

/// Post-processing applied by `fastvideo-media::mp4::finalize`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PostProcess {
    /// Crop to `(width, height)` (pad-and-crop canvases).
    pub crop: Option<(u32, u32)>,
    /// `-an`.
    pub drop_audio: bool,
}

/// Everything the engine needs; no protocol detail left.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedJob {
    pub model: ModelId,
    pub task: Task,
    pub prompt: String,
    /// Empty = the model's default negative prompt.
    pub negative_prompt: String,
    pub seed: u64,
    /// Generation canvas (before any `post.crop`).
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: u32,
    pub keyframes: Vec<(Anchor, PathBuf)>,
    /// Order preserved exactly as sent.
    pub references: Vec<(MediaKind, PathBuf)>,
    pub audio_in: Option<(AudioRole, PathBuf)>,
    pub audio: AudioPlan,
    pub post: PostProcess,
    /// Only knobs the caps honour; others were already rejected.
    pub sampling: SamplingOverrides,
    /// The model's tier, from [`ModelCaps::tier`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<Tier>,
    /// The resolved internal recipe, from [`ModelCaps::recipe`]; adapters echo
    /// it in response metadata where the wire format allows (design §0.3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<String>,
    /// Retake / extend: the source window the engine edits. `num_frames` is
    /// what the model generates; the output adds the source frames outside
    /// the window ([`ResolvedEdit::output_frames`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit: Option<ResolvedEdit>,
}

/// A negotiated retake or extend, in frames of the source.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedEdit {
    /// The staged source video.
    pub source: PathBuf,
    /// Its frame count (probed).
    pub source_frames: u32,
    /// Its exact frame rate (the model's positions and the window times use
    /// it; the output is written at `ResolvedJob::fps`, its rounding).
    pub source_fps: f64,
    /// Its width and height (probed; the engine resizes and center-crops to
    /// the job's canvas).
    pub source_size: (u32, u32),
    /// Whether it has an audio stream (probed).
    pub source_audio: bool,
    /// The first source frame the model sees.
    pub window_start: u32,
    /// How many source frames it sees (`8k + 1`).
    pub window_frames: u32,
    pub op: ResolvedEditOp,
}

/// The edit, relative to the window.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ResolvedEditOp {
    /// Regenerate `[start_s, end_s)` of the window: video, audio or both
    /// (`RetakePipeline` `regenerate_video` / `regenerate_audio`).
    Retake {
        start_s: f64,
        end_s: f64,
        video: bool,
        audio: bool,
    },
    /// `frames` new frames (a multiple of 8) before or after the window.
    Extend { frames: u32, at: ExtendAt },
}

impl ResolvedEdit {
    /// Source frames before the window, copied to the output ahead of the
    /// generated clip (an extension at the end with less context than the
    /// source).
    pub fn prefix_frames(&self) -> u32 {
        match self.op {
            ResolvedEditOp::Extend {
                at: ExtendAt::End, ..
            } => self.window_start,
            _ => 0,
        }
    }

    /// Source frames after the window, copied to the output after the
    /// generated clip (an extension at the start with less context than the
    /// source).
    pub fn suffix_frames(&self) -> u32 {
        match self.op {
            ResolvedEditOp::Extend {
                at: ExtendAt::Start,
                ..
            } => self
                .source_frames
                .saturating_sub(self.window_start + self.window_frames),
            _ => 0,
        }
    }

    /// The delivered frame count for `generated` generated frames.
    pub fn output_frames(&self, generated: u32) -> u32 {
        self.prefix_frames() + generated + self.suffix_frames()
    }
}

impl ResolvedJob {
    /// The delivered canvas: the crop when there is one, else the generation canvas.
    pub fn output_size(&self) -> (u32, u32) {
        self.post.crop.unwrap_or((self.width, self.height))
    }

    /// The delivered frame count: `num_frames`, plus the source frames an
    /// edit keeps outside its window.
    pub fn output_frames(&self) -> u32 {
        match &self.edit {
            Some(e) => e.output_frames(self.num_frames),
            None => self.num_frames,
        }
    }
    /// The delivered length, `output_frames / fps`.
    pub fn duration_s(&self) -> f64 {
        if self.fps == 0 {
            0.0
        } else {
            self.output_frames() as f64 / self.fps as f64
        }
    }
}

/// A fresh seed in `0..2^32` (JSON-safe for every client), from OS randomness.
pub fn draw_seed() -> u64 {
    let b = uuid::Uuid::new_v4().into_bytes();
    u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Rule 1: resolve the name a client sent to one model's caps. `alias` maps a
/// name to an engine model id (`ServeConfig.aliases`); the result is the model
/// whose id or served name matches the alias target, or the name itself.
/// Unknown -> `InvalidRequest` naming `model`.
pub fn resolve_model<'a>(
    requested: &str,
    alias: impl Fn(&str) -> Option<String>,
    models: impl IntoIterator<Item = &'a ModelCaps>,
) -> Result<&'a ModelCaps, ApiError> {
    let target = alias(requested).unwrap_or_else(|| requested.to_owned());
    let models: Vec<&ModelCaps> = models.into_iter().collect();
    models
        .iter()
        .find(|m| m.id.0 == target)
        .or_else(|| models.iter().find(|m| m.answers_to(&target)))
        .copied()
        .ok_or_else(|| {
            ApiError::invalid_param("model", format!("model `{requested}` is not served here"))
        })
}

/// The served model of `family` at `tier` (design §0.3), for adapters that
/// address models by tier rather than by a configured alias. When several
/// match (e.g. LTX-2.3 and LTX-2.5 both `Max`), the first wins, so aliases
/// should be used to pick a specific version. None -> `InvalidRequest` on
/// `model` naming the tier.
pub fn resolve_tier<'a>(
    family: Family,
    tier: Tier,
    models: impl IntoIterator<Item = &'a ModelCaps>,
) -> Result<&'a ModelCaps, ApiError> {
    let at_tier: Vec<&ModelCaps> = models
        .into_iter()
        .filter(|m| m.family == family && m.tier == Some(tier))
        .collect();
    // A tier's own model serves text-to-video; a task companion (e.g. the
    // H3 Ref2VA DiT) sharing the tier is reached through [`route_task`].
    at_tier
        .iter()
        .find(|m| m.supports(Task::T2V))
        .or_else(|| at_tier.first())
        .copied()
        .ok_or_else(|| {
            ApiError::invalid_param(
                "model",
                format!("no {tier} tier model of family `{family:?}` is served here"),
            )
        })
}

/// Task routing after name resolution: when `caps` does not serve `task`,
/// the first model of the same family *and tier* that does (a task
/// companion, e.g. the H3 Ref2VA DiT beside the base `h3-max` model, which
/// loads a different transformer). Otherwise `caps` itself, so `negotiate`
/// reports the usual unsupported-task error. Untiered models are never
/// rerouted: a client that names a model gets that model.
pub fn route_task<'a>(
    caps: &'a ModelCaps,
    task: Task,
    models: impl IntoIterator<Item = &'a ModelCaps>,
) -> &'a ModelCaps {
    if caps.supports(task) || caps.tier.is_none() {
        return caps;
    }
    models
        .into_iter()
        .find(|m| {
            m.id != caps.id && m.family == caps.family && m.tier == caps.tier && m.supports(task)
        })
        .unwrap_or(caps)
}

/// Pure and deterministic (except that a missing seed is drawn with
/// [`draw_seed`]). Called after media ingestion has staged inputs.
pub fn negotiate(
    req: &GenerationRequest,
    caps: &ModelCaps,
    staged: &StagedInputs,
) -> Result<ResolvedJob, ApiError> {
    negotiate_noted(req, caps, staged).map(|(job, _)| job)
}

/// [`negotiate`], plus the notes worth telling the client about the choices
/// it made (an image-derived canvas, an input aspect clamped to the model's
/// range). Handlers log them and record them on the job.
pub fn negotiate_noted(
    req: &GenerationRequest,
    caps: &ModelCaps,
    staged: &StagedInputs,
) -> Result<(ResolvedJob, Vec<String>), ApiError> {
    check_task(req, caps)?;
    check_staged(req, staged)?;
    let edit = if req.task.edits_video() {
        Some(resolve_edit(req, caps, staged)?)
    } else {
        None
    };
    let (fps, width, height, crop, num_frames, note, frames_note) = match &edit {
        Some(e) => (
            e.fps,
            e.width,
            e.height,
            None,
            e.num_frames,
            e.note.clone(),
            None,
        ),
        None => {
            let fps = requested_fps(req, caps);
            let spec = effective_canvas(req, caps);
            let follow = match spec {
                CanvasSpec::FollowImage { .. } => follow_dims(staged)?,
                CanvasSpec::Oriented { .. } if !staged.keyframes.is_empty() => follow_dims(staged)?,
                _ => None,
            };
            let ((width, height, crop), note) = resolve_canvas_noted(&spec, caps, follow)?;
            let (num_frames, frames_note) = if req.task == Task::A2V {
                (a2v_frames(req, caps, staged, fps)?, None)
            } else {
                resolve_frames_noted(&req.timing.length, fps, caps)?
            };
            check_fps(fps, caps)?;
            (fps, width, height, crop, num_frames, note, frames_note)
        }
    };
    check_h3_geometry(caps, width, height, num_frames)?;
    check_hd_length(
        caps,
        is_hd_canvas(caps, width, height),
        num_frames,
        fps,
        &req.timing.length,
    )?;
    check_refs(req, caps)?;
    check_ref_durations(req.task, caps, staged)?;
    check_knobs(req, caps)?;
    let mut audio = plan_audio(req, caps)?;
    // Audio-to-video carries the driving audio itself (at its own rate; the
    // engine decodes it to stereo).
    if let (Task::A2V, AudioPlan::Native { rate, .. }) = (req.task, &mut audio) {
        if let Some(r) = staged.audio_in.as_ref().and_then(|m| m.probe.audio_rate) {
            *rate = r;
        }
    }

    let keyframes = staged
        .keyframes
        .iter()
        .map(|(a, m)| (*a, m.path.clone()))
        .collect();
    let references = staged
        .references
        .iter()
        .map(|(k, m)| (*k, m.path.clone()))
        .collect();
    let audio_in = match (&req.audio_in, &staged.audio_in) {
        (Some(a), Some(m)) => Some((a.role, m.path.clone())),
        _ => None,
    };
    let job = ResolvedJob {
        model: caps.id.clone(),
        task: req.task,
        prompt: req.prompt.clone(),
        negative_prompt: req.negative_prompt.clone().unwrap_or_default(),
        seed: req.seed.unwrap_or_else(draw_seed),
        width,
        height,
        num_frames,
        fps,
        keyframes,
        references,
        audio_in,
        audio,
        post: PostProcess {
            crop,
            drop_audio: audio == AudioPlan::Drop,
        },
        sampling: req.sampling.clone(),
        tier: caps.tier,
        recipe: caps.recipe.clone(),
        edit: edit.map(|e| e.resolved),
    };
    Ok((job, note.into_iter().chain(frames_note).collect()))
}

/// The canvas spec `negotiate` resolves. An image-conditioned request that
/// sets no size or aspect ([`CanvasSpec::ModelDefault`]) follows its image:
/// image-to-video and keyframes follow the first frame (else the last);
/// H3 reference-to-video follows the first image reference, as fal's and
/// MiniMax's `adaptive` default does. LTX reference-to-video keeps its
/// default canvas: its reference is a composite sheet, not a frame.
pub fn effective_canvas(req: &GenerationRequest, caps: &ModelCaps) -> CanvasSpec {
    if req.canvas != CanvasSpec::ModelDefault {
        return req.canvas.clone();
    }
    let follows = match req.task {
        Task::I2V | Task::Keyframes | Task::A2V => !req.keyframes.is_empty(),
        Task::Ref2V => {
            caps.family == Family::H3 && req.references.iter().any(|r| r.kind == MediaKind::Image)
        }
        // Regen-2K: the output canvas follows the draft's aspect at the
        // 1440 short edge (a portrait draft regenerates portrait).
        Task::Regen => req.references.iter().any(|r| r.kind == MediaKind::Video),
        _ => false,
    };
    match caps.canvas.short_edges.first() {
        Some(&short_edge) if follows => CanvasSpec::FollowImage { short_edge },
        _ => CanvasSpec::ModelDefault,
    }
}

/// Every rule that does not need staged media (for `FollowImage` only the
/// short-edge tier is checked). Call before ingestion to fail fast.
pub fn precheck(req: &GenerationRequest, caps: &ModelCaps) -> Result<(), ApiError> {
    check_task(req, caps)?;
    if req.task.edits_video() {
        // The canvas, length and rate follow the source video.
        check_edit_request(req)?;
        check_knobs(req, caps)?;
        return plan_audio(req, caps).map(|_| ());
    }
    let fps = requested_fps(req, caps);
    let mut hd = false;
    let canvas = match &effective_canvas(req, caps) {
        CanvasSpec::FollowImage { short_edge } => {
            check_tier(*short_edge, caps)?;
            hd = caps.canvas.is_hd(*short_edge);
            None
        }
        other => Some(resolve_canvas(other, caps, None)?),
    };
    if let Some((w, h, _)) = canvas {
        hd = is_hd_canvas(caps, w, h);
    }
    // Audio-to-video takes its length from the staged audio by default.
    let num_frames = if req.task == Task::A2V && req.timing.length == Length::ModelDefault {
        None
    } else {
        Some(resolve_frames(&req.timing.length, fps, caps)?)
    };
    check_fps(fps, caps)?;
    if let (Some((w, h, _)), Some(n)) = (canvas, num_frames) {
        check_h3_geometry(caps, w, h, n)?;
    }
    if let Some(n) = num_frames {
        check_hd_length(caps, hd, n, fps, &req.timing.length)?;
    }
    check_refs(req, caps)?;
    check_knobs(req, caps)?;
    plan_audio(req, caps).map(|_| ())
}

/// Whether a generation canvas is on the opt-in [`CanvasCaps::hd`] tier:
/// above the trained pixel budget of a model that serves the tier.
pub fn is_hd_canvas(caps: &ModelCaps, width: u32, height: u32) -> bool {
    caps.canvas.hd.is_some() && u64::from(width) * u64::from(height) > caps.canvas.max_area
}

/// The longest clip at the opt-in tier (`HdTier::max_frames`): H3 1080P
/// is 5 s unless the `h3_1080p_long` experimental feature is on (10 s).
fn check_hd_length(
    caps: &ModelCaps,
    hd: bool,
    num_frames: u32,
    fps: u32,
    length: &Length,
) -> Result<(), ApiError> {
    let Some(t) = caps.canvas.hd.filter(|_| hd) else {
        return Ok(());
    };
    let Some(max) = t.max_frames else {
        return Ok(());
    };
    if num_frames <= max {
        return Ok(());
    }
    let f = f64::from(fps.max(1));
    let secs = |n: u32| (f64::from(n) / f).floor();
    let param = if matches!(length, Length::Frames { .. }) {
        "num_frames"
    } else {
        "duration"
    };
    let mut msg = format!(
        "{}P clips are limited to {} s (at most {max} frames at {fps} fps) on model `{}`; this request asks for {num_frames} frames ({:.2} s)",
        t.short_edge,
        secs(max),
        caps.id,
        f64::from(num_frames) / f,
    );
    if let Some(long) = t.experimental_max_frames {
        msg += &format!(
            ". Longer {}P clips, up to {} s, are an experimental feature (`{}`) that is off on this server; an admin can enable it under Experimental features in the console",
            t.short_edge,
            secs(long),
            crate::caps::FLAG_H3_1080P_LONG
        );
    }
    Err(ApiError::invalid_param(param, msg))
}

/// H3 only: the final shape check through `fastvideo_models::h3::config::H3Geometry`.
fn check_h3_geometry(
    caps: &ModelCaps,
    width: u32,
    height: u32,
    num_frames: u32,
) -> Result<(), ApiError> {
    if caps.family == Family::H3 {
        h3::H3Geometry::new(height as usize, width as usize, num_frames as usize)
            .map_err(|e| ApiError::invalid(format!("H3 geometry: {e}")))?;
    }
    Ok(())
}

// ---- rule 2: task ------------------------------------------------------------

fn check_task(req: &GenerationRequest, caps: &ModelCaps) -> Result<(), ApiError> {
    let task = req.task;
    if !caps.supports(task) {
        let gap = match (task, caps.family) {
            (t, _) if t.is_edit_endpoint() => Some(GapId::LtxEndpoint),
            (Task::A2V | Task::Retake | Task::Extend, Family::Ltx2) => Some(GapId::LtxEndpoint),
            (Task::Ref2V, Family::H3) => Some(GapId::H3Ref2vaNotLoaded),
            (Task::Keyframes, Family::Ltx2) => Some(GapId::LtxKeyframes),
            (Task::I2V, Family::Ltx2) => Some(GapId::Ltx25I2V),
            _ => None,
        };
        return Err(match gap {
            Some(g) => ApiError::unsupported(g),
            None => ApiError::invalid_param(
                "task",
                format!(
                    "model `{}` does not support task {}",
                    caps.id,
                    task_name(task)
                ),
            ),
        });
    }

    let first = req
        .keyframes
        .iter()
        .filter(|k| k.at == Anchor::First)
        .count();
    let last = req
        .keyframes
        .iter()
        .filter(|k| k.at == Anchor::Last)
        .count();
    let refs = req.references.len();
    let shape_ok = match task {
        Task::T2V => req.keyframes.is_empty() && refs == 0,
        Task::I2V => first == 1 && last == 0 && refs == 0,
        Task::Keyframes => last == 1 && first <= 1 && refs == 0,
        Task::Ref2V => refs > 0 && req.keyframes.is_empty(),
        // A last frame only with a first one (LTX `last_frame_uri`: "Requires
        // `image_uri`").
        Task::A2V => refs == 0 && first <= 1 && last <= 1 && (last == 0 || first == 1),
        Task::Extend | Task::Retake => refs == 0 && req.keyframes.is_empty(),
        // Regen-2K: the draft is the single video reference.
        Task::Regen => {
            refs == 1 && req.references[0].kind == MediaKind::Video && req.keyframes.is_empty()
        }
        Task::V2V => true,
    };
    if !shape_ok {
        let msg = match task {
            Task::T2V => "text-to-video takes no images or references",
            Task::I2V => "image-to-video takes exactly one first-frame image and no references",
            Task::Keyframes => {
                "keyframes take a last frame and at most one first frame, and no references"
            }
            Task::Ref2V => {
                "reference-to-video takes one or more references and no first/last frames"
            }
            Task::A2V => {
                "audio-to-video takes at most one first-frame image (a last frame only with it) and no references"
            }
            Task::Retake | Task::Extend => "retake and extend take a source video and no images or references",
            Task::Regen => {
                "regenerate-2k takes exactly one draft video and no first/last frames or other references"
            }
            _ => "inputs do not match the task",
        };
        return Err(ApiError::invalid_param("task", msg));
    }
    if req
        .media_refs()
        .any(|m| matches!(m, MediaRef::ProviderFile(_)))
    {
        return Err(ApiError::unsupported(GapId::ProviderFiles));
    }
    if req.prompt.trim().is_empty() && matches!(task, Task::T2V | Task::Regen) {
        return Err(ApiError::invalid_param(
            "prompt",
            "prompt must not be empty",
        ));
    }
    if task.edits_video() {
        check_edit_request(req)?;
    } else if req.edit.is_some() {
        return Err(ApiError::invalid_param(
            "video_url",
            "a source video is only taken by retake and extend",
        ));
    }
    if task == Task::A2V {
        if !matches!(&req.audio_in, Some(a) if a.role == AudioRole::Drive) {
            return Err(ApiError::invalid_param(
                "audio_url",
                "audio-to-video needs the driving audio",
            ));
        }
        if req.prompt.trim().is_empty() && req.keyframes.is_empty() {
            return Err(ApiError::invalid_param(
                "prompt",
                "the prompt is required when no image is given",
            ));
        }
    }
    Ok(())
}

fn task_name(t: Task) -> &'static str {
    match t {
        Task::T2V => "t2v",
        Task::I2V => "i2v",
        Task::Keyframes => "keyframes",
        Task::Ref2V => "ref2v",
        Task::A2V => "a2v",
        Task::Extend => "extend",
        Task::Retake => "retake",
        Task::Regen => "regen",
        Task::V2V => "v2v",
    }
}

fn check_staged(req: &GenerationRequest, staged: &StagedInputs) -> Result<(), ApiError> {
    let mismatch = || ApiError::internal("staged inputs do not match the request");
    if staged.keyframes.len() != req.keyframes.len()
        || staged.references.len() != req.references.len()
        || staged.audio_in.is_some() != req.audio_in.is_some()
        || staged.video_in.is_some() != req.edit.is_some()
    {
        return Err(mismatch());
    }
    if req
        .keyframes
        .iter()
        .zip(&staged.keyframes)
        .any(|(k, (a, _))| k.at != *a)
        || req
            .references
            .iter()
            .zip(&staged.references)
            .any(|(r, (k, _))| r.kind != *k)
    {
        return Err(mismatch());
    }
    let kinds = staged
        .keyframes
        .iter()
        .map(|(_, m)| (MediaKind::Image, m, "image_url"))
        .chain(staged.references.iter().map(|(k, m)| (*k, m, "references")))
        .chain(
            staged
                .audio_in
                .iter()
                .map(|m| (MediaKind::Audio, m, "audio_url")),
        )
        .chain(
            staged
                .video_in
                .iter()
                .map(|m| (MediaKind::Video, m, "video_url")),
        );
    for (kind, m, param) in kinds {
        if !mime_fits(kind, &m.mime) {
            return Err(ApiError::unsupported_media(format!(
                "expected {} input, got `{}`",
                kind_name(kind),
                m.mime
            ))
            .with_param(param));
        }
    }
    Ok(())
}

fn kind_name(k: MediaKind) -> &'static str {
    match k {
        MediaKind::Image => "image",
        MediaKind::Video => "video",
        MediaKind::Audio => "audio",
    }
}

/// A mime conflicts only when its top-level type is another media kind.
fn mime_fits(kind: MediaKind, mime: &str) -> bool {
    let top = mime
        .split('/')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match top.as_str() {
        "image" => kind == MediaKind::Image,
        "video" => kind == MediaKind::Video,
        "audio" => kind == MediaKind::Audio,
        _ => true,
    }
}

// ---- rule 3: canvas ------------------------------------------------------------

/// The image `FollowImage` follows: the first keyframe (first-frame anchor
/// preferred), else the first image reference. The staged size is after
/// EXIF orientation (ingestion bakes the rotation into the staged file).
fn follow_dims(staged: &StagedInputs) -> Result<Option<(u32, u32)>, ApiError> {
    let img = staged
        .keyframes
        .iter()
        .find(|(a, _)| *a == Anchor::First)
        .or_else(|| staged.keyframes.first())
        .map(|(_, m)| m)
        .or_else(|| {
            // Reference-to-video: the first image reference, else the first
            // video reference (fal and MiniMax allow video-only references).
            let first = |kind: MediaKind| {
                staged
                    .references
                    .iter()
                    .find(|(k, _)| *k == kind)
                    .map(|(_, m)| m)
            };
            first(MediaKind::Image).or_else(|| first(MediaKind::Video))
        });
    let Some(img) = img else {
        return Err(ApiError::invalid_param(
            "aspect_ratio",
            "an adaptive aspect ratio needs an input image",
        ));
    };
    img.probe.dims().map(Some).ok_or_else(|| {
        ApiError::unsupported_media("could not read the input image size").with_param("image_url")
    })
}

fn check_tier(short_edge: u32, caps: &ModelCaps) -> Result<(), ApiError> {
    if caps.canvas.short_edges.contains(&short_edge) {
        return Ok(());
    }
    let mut tiers = caps.canvas.short_edges.clone();
    tiers.sort_unstable();
    let list = tiers
        .iter()
        .map(|t| format!("{t}p"))
        .collect::<Vec<_>>()
        .join(", ");
    if caps.family == Family::H3 {
        let gap = match short_edge {
            1080 => Some(GapId::H3Refine1080P),
            s if s > 1080 => Some(GapId::H3Resolution2K),
            _ => None,
        };
        if let Some(g) = gap {
            return Err(ApiError::unsupported_msg(
                g,
                format!("{}; model `{}` serves {list}", g.default_message(), caps.id),
            ));
        }
    }
    Err(ApiError::invalid_param(
        "resolution",
        format!(
            "short edge {short_edge} is not supported by model `{}`; supported: {list}",
            caps.id
        ),
    ))
}

/// A resolved canvas: `(width, height, crop)` where `crop` is the delivered
/// size when the generation canvas is padded (`CanvasCaps::pad_and_crop`).
pub type ResolvedCanvas = (u32, u32, Option<(u32, u32)>);

/// Rule 3. `follow` is the input image size for `FollowImage`.
pub fn resolve_canvas(
    spec: &CanvasSpec,
    caps: &ModelCaps,
    follow: Option<(u32, u32)>,
) -> Result<ResolvedCanvas, ApiError> {
    resolve_canvas_noted(spec, caps, follow).map(|(c, _)| c)
}

/// [`resolve_canvas`] with a note on what an image-derived canvas did.
/// An input image outside the model's aspect range is clamped to the
/// nearest end of the range (the pipelines centre-crop the image to the
/// canvas) rather than refused.
pub fn resolve_canvas_noted(
    spec: &CanvasSpec,
    caps: &ModelCaps,
    follow: Option<(u32, u32)>,
) -> Result<(ResolvedCanvas, Option<String>), ApiError> {
    let c = &caps.canvas;
    if let CanvasSpec::FollowImage { short_edge } = spec {
        check_tier(*short_edge, caps)?;
        let (w, h) = follow.ok_or_else(|| {
            ApiError::invalid_param(
                "aspect_ratio",
                "an adaptive aspect ratio needs an input image",
            )
        })?;
        let (lo, hi) = (f64::from(c.aspect.0), f64::from(c.aspect.1));
        let r = f64::from(w) / f64::from(h);
        let clamped = r.clamp(lo, hi);
        let out = follow_canvas(clamped, *short_edge, caps)?;
        let (ow, oh) = out.2.unwrap_or((out.0, out.1));
        let note = if (clamped - r).abs() > 1e-9 {
            format!(
                "canvas: the input image is {w}x{h} (aspect {r:.3}), outside this model's {lo}..{hi} range; \
                 clamped to {clamped:.3}: {ow}x{oh}, the image is centre-cropped"
            )
        } else {
            format!("canvas: {ow}x{oh} follows the input image ({w}x{h})")
        };
        return Ok((out, Some(note)));
    }
    let out = match spec {
        CanvasSpec::Exact { width, height } => exact_canvas(*width, *height, caps),
        CanvasSpec::Oriented { width, height } => {
            let (long, short) = ((*width).max(*height), (*width).min(*height));
            match follow {
                Some((w, h)) if h > w => exact_canvas(short, long, caps),
                _ => exact_canvas(long, short, caps),
            }
        }
        CanvasSpec::Aspect { ratio, short_edge } => {
            check_tier(*short_edge, caps)?;
            if !c.aspect_ok(ratio.w, ratio.h) {
                return Err(ApiError::invalid_param(
                    "aspect_ratio",
                    format!(
                        "aspect ratio {ratio} is outside this model's range {}..{} (width / height)",
                        c.aspect.0, c.aspect.1
                    ),
                ));
            }
            // The canvas the tier promises at this aspect: snapped to the
            // multiple within the range, scaled into the pixel budget.
            follow_canvas(f64::from(ratio.w) / f64::from(ratio.h), *short_edge, caps).map_err(|e| {
                ApiError {
                    param: Some("aspect_ratio".into()),
                    ..e
                }
            })
        }
        CanvasSpec::FollowImage { .. } => unreachable!("handled above"),
        CanvasSpec::ModelDefault => {
            let short = *c.short_edges.first().ok_or_else(|| {
                ApiError::internal(format!("model `{}` declares no canvas tier", caps.id))
            })?;
            aspect_canvas(Ratio::R16_9.w as f64, Ratio::R16_9.h as f64, short, caps)
        }
    }?;
    Ok((out, None))
}

/// The canvas for an image aspect `ratio` (already within the model's range)
/// at `short_edge`: the model's aspect rule, except that a pad-and-crop
/// canvas (LTX) whose padded size would exceed the pixel budget is scaled
/// down to fit instead of refused.
fn follow_canvas(
    ratio: f64,
    short_edge: u32,
    caps: &ModelCaps,
) -> Result<ResolvedCanvas, ApiError> {
    // Regen-2K's canvas is the recipe's own: the draft aspect snapped to
    // its standard family at the 1440 short edge (2560x1440, 1440x2560,
    // 1440x1440), exactly what the pipeline's plan check admits — not the
    // generic area-scaled canvas.
    if h3_regen_caps(caps) {
        let w = (ratio * 10_000.0).round().max(1.0) as usize;
        let (_, out) = fastvideo_models::h3::regen::regen_canvases(w, 10_000)
            .map_err(|e| ApiError::invalid_param("aspect_ratio", e))?;
        return Ok((out.1 as u32, out.0 as u32, None));
    }
    let c = &caps.canvas;
    if !c.pad_and_crop || caps.family == Family::H3 {
        // Snapping an aspect at the end of the range can land just outside
        // it (H3 1080P at 4:1 gives 2880x704): step the aspect inward until
        // the snapped canvas fits the range and the engine's canvas check.
        let mut r = ratio;
        let mut last = None;
        for _ in 0..16 {
            match aspect_canvas(r, 1.0, short_edge, caps) {
                Ok(out) if c.aspect_ok(out.0, out.1) && h3_canvas_ok(caps, out.0, out.1) => {
                    return Ok(out)
                }
                Ok(_) => {}
                Err(e) => last = Some(e),
            }
            r = if r > 1.0 {
                (r * 0.99).max(1.0)
            } else {
                (r / 0.99).min(1.0)
            };
        }
        return Err(last.unwrap_or_else(|| {
            ApiError::invalid_param("image_url", "no canvas fits the input image's aspect")
        }));
    }
    let m = c.multiple.max(1);
    let even = |v: f64| ((v / 2.0).round() as u32).max(1) * 2;
    let s = f64::from(short_edge);
    let (mut w, mut h) = if ratio >= 1.0 {
        (even(s * ratio), short_edge)
    } else {
        (short_edge, even(s / ratio))
    };
    let padded = |w: u32, h: u32| u64::from(w.div_ceil(m) * m) * u64::from(h.div_ceil(m) * m);
    if padded(w, h) > c.max_area {
        let k = (c.max_area as f64 / padded(w, h) as f64).sqrt();
        (w, h) = (even(f64::from(w) * k), even(f64::from(h) * k));
        while padded(w, h) > c.max_area && w > m && h > m {
            // Trim the long side one multiple at a time (keeps the aspect close).
            if w >= h {
                w -= m;
            } else {
                h -= m;
            }
        }
    }
    exact_canvas(w, h, caps).map_err(|e| ApiError {
        param: Some("image_url".into()),
        ..e
    })
}

/// Whether `caps` declares the Regen-2K output budget (2560x1440) as its
/// canvas budget: the one H3 model whose canvases run past both the
/// trained cap and the 1080P tier, admitted for that recipe only.
fn h3_regen_caps(caps: &ModelCaps) -> bool {
    caps.family == Family::H3
        && caps.canvas.max_area == h3::H3_MAX_PIXELS_REGEN_2K as u64
        && caps.canvas.hd.is_none()
}

/// H3 only: the canvas passes the check the engine makes (768x1344, the
/// 1080P tier's budget on a model that serves it, or the Regen-2K budget
/// on the model that declares it).
fn h3_canvas_ok(caps: &ModelCaps, w: u32, h: u32) -> bool {
    if caps.family != Family::H3 {
        return true;
    }
    let (h, w) = (h as usize, w as usize);
    if h3_regen_caps(caps) {
        h3::check_canvas_regen(h, w).is_ok()
    } else if caps.canvas.hd.is_some() {
        h3::check_canvas_1080p(h, w).is_ok()
    } else {
        h3::check_canvas(h, w).is_ok()
    }
}

fn exact_canvas(w: u32, h: u32, caps: &ModelCaps) -> Result<ResolvedCanvas, ApiError> {
    let c = &caps.canvas;
    if w == 0 || h == 0 {
        return Err(ApiError::invalid_param(
            "size",
            "width and height must be positive",
        ));
    }
    if caps.family == Family::H3 {
        return h3_exact_canvas(w, h, caps);
    }
    if !c.aspect_ok(w, h) {
        return Err(ApiError::invalid_param(
            "size",
            format!(
                "{w}x{h} is outside the aspect range {}..{}",
                c.aspect.0, c.aspect.1
            ),
        ));
    }
    let m = c.multiple.max(1);
    let (gw, gh) = if c.pad_and_crop {
        (w.div_ceil(m) * m, h.div_ceil(m) * m)
    } else {
        (w, h)
    };
    if gw % m != 0 || gh % m != 0 {
        return Err(ApiError::invalid_param(
            "size",
            format!("width and height must be multiples of {m}, got {w}x{h}"),
        ));
    }
    if gw as u64 * gh as u64 > c.max_area {
        return Err(ApiError::invalid_param(
            "size",
            format!("{w}x{h} exceeds the model's {} pixel budget", c.max_area),
        ));
    }
    let crop = ((gw, gh) != (w, h)).then_some((w, h));
    Ok((gw, gh, crop))
}

/// An explicit H3 canvas: exactly `check_canvas` (multiples of 32 within
/// 768x1344), or, when the model serves the 1080P tier and the canvas is
/// above the trained budget, `check_canvas_1080p` on the canvas padded up to
/// the multiple, generated padded and centre-cropped back (1920x1080 is
/// generated at 1920x1088).
fn h3_exact_canvas(w: u32, h: u32, caps: &ModelCaps) -> Result<ResolvedCanvas, ApiError> {
    // Regen-2K's declared budget: the 1440-short-edge canvas is exact
    // (no pad-and-crop tier above it).
    if h3_regen_caps(caps) {
        return h3::check_canvas_regen(h as usize, w as usize)
            .map(|()| (w, h, None))
            .map_err(|e| ApiError::invalid_param("size", e));
    }
    let exact = h3::check_canvas(h as usize, w as usize);
    if exact.is_ok() || caps.canvas.hd.is_none() {
        return exact
            .map(|()| (w, h, None))
            .map_err(|e| ApiError::invalid_param("size", e));
    }
    let m = h3::H3_CANVAS_MULTIPLE as u32;
    let (gw, gh) = (w.div_ceil(m) * m, h.div_ceil(m) * m);
    if (gw as usize) * (gh as usize) <= h3::H3_MAX_PIXELS {
        // Within the trained budget: the canvas must be exact, as before.
        return exact
            .map(|()| (w, h, None))
            .map_err(|e| ApiError::invalid_param("size", e));
    }
    if (gw, gh) != (w, h) && (!w.is_multiple_of(2) || !h.is_multiple_of(2)) {
        return Err(ApiError::invalid_param(
            "size",
            format!("a 1080P-tier size off the multiple of {m} is cropped from a padded canvas and needs even sides, got {w}x{h}"),
        ));
    }
    h3::check_canvas_1080p(gh as usize, gw as usize)
        .map_err(|e| ApiError::invalid_param("size", e))?;
    let crop = ((gw, gh) != (w, h)).then_some((w, h));
    Ok((gw, gh, crop))
}

/// The generation canvas of the H3 1080P tier at an aspect ratio: the
/// canvas-for-aspect rule at the 1080 short edge within the tier's
/// 1088x1920 budget (16:9 is 1920x1088, 1:1 1088x1088, 4:3 1440x1088,
/// 21:9 2176x960), with every 1088 side cropped to 1080 on delivery.
pub fn h3_1080p_canvas(caps: &ModelCaps, aw: f64, ah: f64) -> ResolvedCanvas {
    let (w, h) = canvas_for_aspect(&caps.canvas, aw / ah, h3::H3_SHORT_EDGE_1080P as u32);
    let (dh, dw) = h3::delivered_1080p(h as usize, w as usize);
    let crop = ((dw as u32, dh as u32) != (w, h)).then_some((dw as u32, dh as u32));
    (w, h, crop)
}

fn aspect_canvas(
    aw: f64,
    ah: f64,
    short_edge: u32,
    caps: &ModelCaps,
) -> Result<ResolvedCanvas, ApiError> {
    if caps.family == Family::H3 && short_edge as usize == h3::H3_SHORT_EDGE {
        let (h, w) = h3::resolve_canvas_size(aw, ah)
            .map_err(|e| ApiError::invalid_param("aspect_ratio", e))?;
        return Ok((w as u32, h as u32, None));
    }
    if caps.family == Family::H3 && caps.canvas.is_hd(short_edge) {
        let (w, h, crop) = h3_1080p_canvas(caps, aw, ah);
        h3::check_canvas_1080p(h as usize, w as usize)
            .map_err(|e| ApiError::invalid_param("aspect_ratio", e))?;
        return Ok((w, h, crop));
    }
    let c = &caps.canvas;
    if c.pad_and_crop {
        // Exact target (even sides), generated padded up to the multiple.
        let r = aw / ah;
        let s = short_edge as f64;
        let even = |v: f64| ((v / 2.0).round() as u32).max(1) * 2;
        let (w, h) = if r >= 1.0 {
            (even(s * r), short_edge)
        } else {
            (short_edge, even(s / r))
        };
        return exact_canvas(w, h, caps);
    }
    let (w, h) = canvas_for_aspect(c, aw / ah, short_edge);
    Ok((w, h, None))
}

/// The short-edge generalization of `resolve_canvas_size` (`packing.py`):
/// `short_edge` on the short side, capped at `caps.area_at(short_edge)`
/// pixels, each side snapped to the nearest multiple (ties to even).
/// Returns `(width, height)`. Equals `resolve_canvas_size` for the H3 768 tier.
pub fn canvas_for_aspect(c: &CanvasCaps, ratio: f64, short_edge: u32) -> (u32, u32) {
    let s = short_edge as f64;
    let (mut w, mut h) = if ratio >= 1.0 {
        (s * ratio, s)
    } else {
        (s, s / ratio)
    };
    let cap = c.area_at(short_edge) as f64;
    if w * h > cap {
        let k = (cap / (w * h)).sqrt();
        w *= k;
        h *= k;
    }
    let m = c.multiple.max(1) as f64;
    let snap = |v: f64| (((v / m).round_ties_even() * m) as u32).max(m as u32);
    let (sw, sh) = (snap(w), snap(h));
    if (sw as f64) * (sh as f64) <= cap {
        return (sw, sh);
    }
    // Rounding both sides up can overshoot the budget (Wan 480p at 16:9:
    // 842.6x473.9 snaps to 848x480 > 832x480). Round a side down instead:
    // the largest area within the budget, then the closest aspect.
    let floor = |v: f64| (((v / m).floor() * m) as u32).max(m as u32);
    let (fw, fh) = (floor(w), floor(h));
    [(fw, sh), (sw, fh), (fw, fh)]
        .into_iter()
        .filter(|&(a, b)| (a as f64) * (b as f64) <= cap)
        .max_by(|&(a, b), &(x, y)| {
            let (ar, xr) = ((a as u64) * (b as u64), (x as u64) * (y as u64));
            let da = ((a as f64 / b as f64) - ratio).abs();
            let dx = ((x as f64 / y as f64) - ratio).abs();
            ar.cmp(&xr).then(dx.total_cmp(&da))
        })
        .unwrap_or((fw, fh))
}

// ---- rules 4-5: frames and fps ------------------------------------------------

fn requested_fps(req: &GenerationRequest, caps: &ModelCaps) -> u32 {
    req.timing.fps.unwrap_or(caps.fps.default)
}

fn check_fps(fps: u32, caps: &ModelCaps) -> Result<(), ApiError> {
    if caps.fps.allows(fps) {
        return Ok(());
    }
    if caps.family == Family::Ltx2 {
        return Err(ApiError::unsupported_msg(
            GapId::LtxFps,
            format!(
                "fps {fps} is not supported by this server; allowed: {:?}",
                caps.fps.allowed
            ),
        )
        .with_param("fps"));
    }
    Err(ApiError::invalid_param(
        "fps",
        format!(
            "fps {fps} is not supported by model `{}`; allowed: {:?}",
            caps.id, caps.fps.allowed
        ),
    ))
}

/// Resolves a length on `caps.frames` at `fps`.
pub fn resolve_frames(length: &Length, fps: u32, caps: &ModelCaps) -> Result<u32, ApiError> {
    resolve_frames_noted(length, fps, caps).map(|(n, _)| n)
}

/// [`resolve_frames`], with a note when [`Snap::Nearest`] moved the length
/// to the end of the model's range.
pub fn resolve_frames_noted(
    length: &Length,
    fps: u32,
    caps: &ModelCaps,
) -> Result<(u32, Option<String>), ApiError> {
    let g = &caps.frames;
    let nearest = matches!(
        length,
        Length::Seconds {
            snap: Snap::Nearest,
            ..
        } | Length::Frames {
            snap: Snap::Nearest,
            ..
        }
    );
    let n = resolve_frames_inner(length, fps, caps)?;
    if !nearest {
        return Ok((n, None));
    }
    let raw = match *length {
        Length::Seconds { value, .. } => (value * f64::from(fps.max(1)) - 1e-6).ceil() as u32,
        Length::Frames { value, .. } => value,
        _ => return Ok((n, None)),
    };
    let note = (g.next_on_grid(raw) != Some(n)).then(|| {
        let f = f64::from(fps.max(1));
        format!(
            "length: {raw} frames ({:.2} s at {fps} fps) is outside this model's {}..={} frames; generating {n} ({:.2} s)",
            f64::from(raw) / f,
            g.min,
            g.max,
            f64::from(n) / f
        )
    });
    Ok((n, note))
}

fn resolve_frames_inner(length: &Length, fps: u32, caps: &ModelCaps) -> Result<u32, ApiError> {
    let g = &caps.frames;
    let (raw, snap, param) = match *length {
        Length::ModelDefault => return Ok(g.default),
        Length::Auto => {
            return Err(if caps.family == Family::Ltx2 {
                ApiError::unsupported(GapId::LtxAutoDuration)
            } else {
                ApiError::invalid_param("duration", "an explicit duration is required")
            })
        }
        Length::Seconds { value, snap } => {
            if !value.is_finite() || value <= 0.0 || fps == 0 {
                return Err(ApiError::invalid_param(
                    "duration",
                    "duration must be a positive number of seconds",
                ));
            }
            let raw = (value * fps as f64 - 1e-6).ceil();
            if raw > u32::MAX as f64 {
                return Err(ApiError::invalid_param("duration", "duration is too long"));
            }
            (raw as u32, snap, "duration")
        }
        Length::Frames { value, snap } => (value, snap, "num_frames"),
    };
    // H3 4 s (107 frames) is on the grid since E3; APIs that keep
    // FastVideo's 5 s floor (openai-videos) enforce it themselves.
    let range = || {
        let f = fps.max(1) as f64;
        format!(
            "{}..={} frames ({:.3}..={:.3} s at {fps} fps) on the {}k+{} grid",
            g.min,
            g.max,
            g.min as f64 / f,
            g.max as f64 / f,
            g.step,
            g.offset
        )
    };
    match snap {
        Snap::AlignUp => g.align_up(raw).ok_or_else(|| {
            ApiError::invalid_param(param, format!("length must be within {}", range()))
        }),
        Snap::Nearest => Ok(match g.align_up(raw) {
            Some(n) => n,
            None if raw < g.min => g.min,
            // The longest on the grid.
            None => g.max - (g.max.saturating_sub(g.offset)) % g.step.max(1),
        }),
        Snap::Exact if g.contains(raw) => Ok(raw),
        Snap::Exact => {
            let hint = g
                .align_up(raw)
                .map(|n| format!("; nearest valid: {n}"))
                .unwrap_or_default();
            Err(ApiError::invalid_param(
                param,
                format!("{param} {raw} must be one of {}{hint}", range()),
            ))
        }
    }
}

/// Audio-to-video: the shortest and longest driving audio (fal
/// `lightricks/ltx-2.5/audio-to-video`: "Duration must be between 2 and 20
/// seconds"; the LTX API caps the audio at 20 s for 720p/1080p).
pub const A2V_AUDIO_MIN_S: f64 = 2.0;
pub const A2V_AUDIO_MAX_S: f64 = 20.0;
/// Driving-audio sample rates accepted (the encoder resamples to 16 kHz).
pub const A2V_AUDIO_RATES: std::ops::RangeInclusive<u32> = 8_000..=192_000;
/// Container rounding of a probed duration (a 20 s clip probes as 20.02 s).
const A2V_SLACK_S: f64 = 0.05;

/// Rule 4 for audio-to-video: the audio sets the length (the LTX API: "sets
/// the output length"; fal: the video "follows the audio"). By default the
/// longest clip on the model's grid whose duration fits in the audio (the
/// reference cuts the audio to `num_frames / fps` and needs it at least that
/// long); an explicit length must fit in the audio too. The audio must be
/// 2 to 20 s at 8 to 192 kHz.
fn a2v_frames(
    req: &GenerationRequest,
    caps: &ModelCaps,
    staged: &StagedInputs,
    fps: u32,
) -> Result<u32, ApiError> {
    let probe = staged.audio_in.as_ref().map(|m| &m.probe);
    let Some(d) = probe
        .and_then(|p| p.duration_s)
        .filter(|d| d.is_finite() && *d > 0.0)
    else {
        return Err(
            ApiError::unsupported_media("could not read the audio duration")
                .with_param("audio_url"),
        );
    };
    let Some(rate) = probe.and_then(|p| p.audio_rate) else {
        return Err(
            ApiError::unsupported_media("could not read the audio sample rate")
                .with_param("audio_url"),
        );
    };
    if !A2V_AUDIO_RATES.contains(&rate) {
        return Err(ApiError::invalid_param(
            "audio_url",
            format!(
                "the audio's sample rate {rate} Hz is outside {}..={} Hz",
                A2V_AUDIO_RATES.start(),
                A2V_AUDIO_RATES.end()
            ),
        ));
    }
    let max_s = req
        .audio_in
        .as_ref()
        .and_then(|a| a.max_s)
        .map_or(A2V_AUDIO_MAX_S, |m| f64::from(m).min(A2V_AUDIO_MAX_S));
    if d + A2V_SLACK_S < A2V_AUDIO_MIN_S || d > max_s + A2V_SLACK_S {
        return Err(ApiError::invalid_param(
            "audio_url",
            format!("the audio is {d:.2} s; it must be {A2V_AUDIO_MIN_S} to {max_s} s"),
        ));
    }
    let fit = (d * f64::from(fps) + 1e-6).floor().min(f64::from(u32::MAX)) as u32;
    if req.timing.length == Length::ModelDefault {
        return caps.frames.align_down(fit).ok_or_else(|| {
            ApiError::invalid_param(
                "audio_url",
                format!(
                    "the audio is {d:.2} s, shorter than the model's shortest clip ({} frames at {fps} fps)",
                    caps.frames.min
                ),
            )
        });
    }
    let n = resolve_frames(&req.timing.length, fps, caps)?;
    if n > fit {
        return Err(ApiError::invalid_param(
            "duration",
            format!(
                "{n} frames at {fps} fps ({:.2} s) is longer than the {d:.2} s audio",
                f64::from(n) / f64::from(fps.max(1))
            ),
        ));
    }
    Ok(n)
}

// ---- retake / extend ---------------------------------------------------------------

/// The longest clip a retake or extend generates (frames): the LTX API's
/// `context + duration` limit ("505 frames"; fal: "the 505 frame limit").
pub const EDIT_MAX_FRAMES: u32 = 505;
/// The largest generation canvas of a retake or extend (one distilled stage
/// at the source size; a larger source is scaled down, aspect kept).
pub const EDIT_MAX_PIXELS: u64 = 1920 * 1088;
/// Source frame rates an edit takes.
pub const EDIT_FPS: std::ops::RangeInclusive<f64> = 8.0..=60.0;
/// The longest source video (seconds).
pub const EDIT_SOURCE_MAX_S: f64 = 60.0;
/// Retake window and extension lengths (fal and the LTX API: 2 to 20 s).
pub const EDIT_DURATION_MIN_S: f64 = 2.0;
pub const EDIT_DURATION_MAX_S: f64 = 20.0;
/// Extend context (fal `context`, the LTX API: 1 to 20 s).
pub const EXTEND_CONTEXT_MIN_S: f64 = 1.0;
pub const EXTEND_CONTEXT_MAX_S: f64 = 20.0;
/// A new window's audio (retake with `audio_url`) must cover the window up
/// to container rounding.
const EDIT_SLACK_S: f64 = 0.05;

/// What [`resolve_edit`] settles.
struct EditPlan {
    fps: u32,
    width: u32,
    height: u32,
    num_frames: u32,
    note: Option<String>,
    resolved: ResolvedEdit,
}

/// The request-only checks of a retake / extend (before staging): the edit
/// matches the task, its numbers are sane, and nothing sets what the source
/// decides (length, rate, a non-exact canvas).
fn check_edit_request(req: &GenerationRequest) -> Result<(), ApiError> {
    let Some(edit) = &req.edit else {
        return Err(ApiError::invalid_param(
            "video_url",
            "retake and extend need the source video",
        ));
    };
    let finite = |param: &str, v: f64, lo: f64, hi: f64| -> Result<(), ApiError> {
        if v.is_finite() && (lo..=hi).contains(&v) {
            Ok(())
        } else {
            Err(ApiError::invalid_param(
                param,
                format!("{param} must be within {lo} to {hi} seconds"),
            ))
        }
    };
    match (req.task, edit.op) {
        (
            Task::Retake,
            EditOp::Retake {
                start_s,
                duration_s,
                mode,
            },
        ) => {
            finite("start_time", start_s, 0.0, EDIT_SOURCE_MAX_S)?;
            finite(
                "duration",
                duration_s,
                EDIT_DURATION_MIN_S,
                EDIT_DURATION_MAX_S,
            )?;
            if let Some(a) = &req.audio_in {
                if a.role != AudioRole::Dub {
                    return Err(ApiError::invalid_param(
                        "audio_url",
                        "retake takes new audio for its window only",
                    ));
                }
                if mode != RetakeMode::ReplaceVideo {
                    return Err(ApiError::invalid_param(
                        "retake_mode",
                        "new audio for the window needs retake_mode replace_video (the audio is then kept as given)",
                    ));
                }
            }
        }
        (
            Task::Extend,
            EditOp::Extend {
                duration_s,
                context_s,
                ..
            },
        ) => {
            finite(
                "duration",
                duration_s,
                EDIT_DURATION_MIN_S,
                EDIT_DURATION_MAX_S,
            )?;
            if let Some(c) = context_s {
                finite("context", c, EXTEND_CONTEXT_MIN_S, EXTEND_CONTEXT_MAX_S)?;
            }
            if req.audio_in.is_some() {
                return Err(ApiError::invalid_param(
                    "audio_url",
                    "extend takes no input audio",
                ));
            }
        }
        _ => {
            return Err(ApiError::invalid_param(
                "task",
                "the edit does not match the task (retake or extend)",
            ))
        }
    }
    if req.timing.length != Length::ModelDefault {
        return Err(ApiError::invalid_param(
            "duration",
            "the output length follows the source video and the edit; use the edit's duration",
        ));
    }
    if req.timing.fps.is_some() {
        return Err(ApiError::invalid_param(
            "fps",
            "an edit keeps the source video's frame rate; leave fps unset",
        ));
    }
    match req.canvas {
        CanvasSpec::ModelDefault | CanvasSpec::Exact { .. } => Ok(()),
        _ => Err(ApiError::invalid_param(
            "resolution",
            "an edit keeps the source video's aspect; only an exact WIDTHxHEIGHT (at most the source) is taken",
        )),
    }
}

/// Retake / extend (rules 3-5 for an edit): the canvas, the length and the
/// rate follow the staged source video.
///
/// * Canvas: the source snapped down to multiples of 32 (an exact size asks
///   for less, never more), scaled down to [`EDIT_MAX_PIXELS`].
/// * Rate: the source's (8 to 60 fps), rounded for the output container.
/// * Retake: the whole source is the window, its length cut to `8k + 1`
///   frames (at most [`EDIT_MAX_FRAMES`]); the retaken span is clamped to it
///   and must start inside it.
/// * Extend: the new frames are `round(duration · fps)` rounded up to a
///   multiple of 8; the context is the source frames next to them, as many
///   as fit (or `context_s`), `8k + 1`, with the extension within
///   [`EDIT_MAX_FRAMES`]. Source frames outside the context are copied to the
///   output unchanged.
fn resolve_edit(
    req: &GenerationRequest,
    caps: &ModelCaps,
    staged: &StagedInputs,
) -> Result<EditPlan, ApiError> {
    use fastvideo_models::ltx2::edit as e;
    check_edit_request(req)?;
    let edit = req.edit.as_ref().expect("checked");
    let Some(src) = staged.video_in.as_ref() else {
        return Err(ApiError::internal("the source video was not staged"));
    };
    let p = &src.probe;
    let unreadable = |what: &str| {
        ApiError::unsupported_media(format!("could not read the video's {what}"))
            .with_param("video_url")
    };
    let (sw, sh) = p.dims().ok_or_else(|| unreadable("size"))?;
    let fps = p
        .fps
        .filter(|f| f.is_finite() && *f > 0.0)
        .ok_or_else(|| unreadable("frame rate"))?;
    if !EDIT_FPS.contains(&fps) {
        return Err(ApiError::invalid_param(
            "video_url",
            format!(
                "the video is {fps:.2} fps; it must be within {} to {} fps",
                EDIT_FPS.start(),
                EDIT_FPS.end()
            ),
        ));
    }
    let frames = match (p.frames, p.duration_s) {
        (Some(n), _) if n > 0 => n,
        (_, Some(d)) if d.is_finite() && d > 0.0 => (d * fps + 1e-6).floor() as u32,
        _ => return Err(unreadable("length")),
    };
    let secs = f64::from(frames) / fps;
    if secs > EDIT_SOURCE_MAX_S + EDIT_SLACK_S {
        return Err(ApiError::invalid_param(
            "video_url",
            format!("the video is {secs:.2} s; it must be at most {EDIT_SOURCE_MAX_S} s"),
        ));
    }
    let too_short = || {
        ApiError::invalid_param(
            "video_url",
            format!(
                "the video has {frames} frames; it must have at least {} frames",
                e::MIN_FRAMES
            ),
        )
    };
    let _ = caps;
    let max = EDIT_MAX_FRAMES as usize;
    let out_fps = fps.round().max(1.0) as u32;
    let (width, height) = match req.canvas {
        CanvasSpec::Exact { width, height } => {
            if width == 0 || height == 0 {
                return Err(ApiError::invalid_param(
                    "resolution",
                    "the resolution must be positive",
                ));
            }
            e::edit_canvas(width.min(sw), height.min(sh), EDIT_MAX_PIXELS)
        }
        _ => e::edit_canvas(sw, sh, EDIT_MAX_PIXELS),
    };
    let source_audio = p.audio_rate.is_some();
    let base = |window_start: u32, window_frames: u32, op: ResolvedEditOp| ResolvedEdit {
        source: src.path.clone(),
        source_frames: frames,
        source_fps: fps,
        source_size: (sw, sh),
        source_audio,
        window_start,
        window_frames,
        op,
    };
    let mut note = None;
    let (num_frames, resolved) = match edit.op {
        EditOp::Retake {
            start_s,
            duration_s,
            mode,
        } => {
            if frames as usize > max {
                return Err(ApiError::invalid_param(
                    "video_url",
                    format!(
                        "the video has {frames} frames ({secs:.2} s); retake takes at most {max} frames ({:.2} s at {fps:.2} fps)",
                        max as f64 / fps
                    ),
                ));
            }
            let window = e::frames_8k1_floor(frames as usize).ok_or_else(too_short)? as u32;
            let clip_s = f64::from(window) / fps;
            if start_s >= clip_s {
                return Err(ApiError::invalid_param(
                    "start_time",
                    format!("start_time {start_s} s must be less than the video's usable length {clip_s:.3} s ({window} frames)"),
                ));
            }
            let end_s = (start_s + duration_s).min(clip_s);
            if window < frames {
                note = Some(format!(
                    "the video's last {} frame(s) are dropped (the model takes 8k+1 frames)",
                    frames - window
                ));
            }
            let (video, audio) = mode.regenerates();
            if let Some(a) = staged.audio_in.as_ref() {
                let d = a.probe.duration_s.unwrap_or(0.0);
                if d + EDIT_SLACK_S < end_s - start_s {
                    return Err(ApiError::invalid_param(
                        "audio_url",
                        format!(
                            "the new audio is {d:.2} s; it must cover the {:.2} s window",
                            end_s - start_s
                        ),
                    ));
                }
            }
            (
                window,
                base(
                    0,
                    window,
                    ResolvedEditOp::Retake {
                        start_s,
                        end_s,
                        video,
                        audio,
                    },
                ),
            )
        }
        EditOp::Extend {
            duration_s,
            at,
            context_s,
        } => {
            let ext = e::extend_frames(duration_s, fps);
            let room = max.saturating_sub(ext);
            if room < e::MIN_FRAMES {
                return Err(ApiError::invalid_param(
                    "duration",
                    format!(
                        "an extension of {duration_s} s is {ext} frames at {fps:.2} fps; with at least {} frames of context it must be at most {} frames ({:.2} s)",
                        e::MIN_FRAMES,
                        max - e::MIN_FRAMES,
                        (max - e::MIN_FRAMES) as f64 / fps
                    ),
                ));
            }
            let mut ctx = (frames as usize).min(room);
            if let Some(c) = context_s {
                let want =
                    fastvideo_models::ltx2::config::round_half_even(c * fps).max(0.0) as usize;
                ctx = ctx.min(want);
            }
            let Some(window) = e::frames_8k1_floor(ctx) else {
                return Err(if (frames as usize) < e::MIN_FRAMES {
                    too_short()
                } else {
                    ApiError::invalid_param(
                        "context",
                        format!(
                            "the context must be at least {} frames ({:.2} s)",
                            e::MIN_FRAMES,
                            e::MIN_FRAMES as f64 / fps
                        ),
                    )
                });
            };
            let window = window as u32;
            let start = match at {
                ExtendAt::End => frames - window,
                ExtendAt::Start => 0,
            };
            let generated = window + ext as u32;
            (
                generated,
                base(
                    start,
                    window,
                    ResolvedEditOp::Extend {
                        frames: ext as u32,
                        at,
                    },
                ),
            )
        }
    };
    Ok(EditPlan {
        fps: out_fps,
        width,
        height,
        num_frames,
        note,
        resolved,
    })
}

// ---- rules 6-8 -------------------------------------------------------------------

fn check_refs(req: &GenerationRequest, caps: &ModelCaps) -> Result<(), ApiError> {
    let l = &caps.refs;
    let count = |k: MediaKind| req.references.iter().filter(|r| r.kind == k).count() as u32;
    let checks = [
        (count(MediaKind::Image), l.images, "reference images"),
        (count(MediaKind::Video), l.videos, "reference videos"),
        (count(MediaKind::Audio), l.audio, "reference audio clips"),
        (req.references.len() as u32, l.total, "references in total"),
    ];
    for (n, max, what) in checks {
        if n > max {
            return Err(ApiError::invalid_param(
                "references",
                format!("at most {max} {what} are allowed, got {n}"),
            ));
        }
    }
    Ok(())
}

/// H3 Ref2VA clip lengths (MiniMax README, fal `reference-to-video`): each
/// reference video or audio clip 2 to 15 s, and each kind at most 15 s in
/// total. A clip whose length the probe could not read is left to the engine.
/// Regen-2K's draft is not a reference clip: its exact frame count
/// (121/124 at 24 fps) is the pipeline's check, not a duration range.
fn check_ref_durations(
    task: Task,
    caps: &ModelCaps,
    staged: &StagedInputs,
) -> Result<(), ApiError> {
    if task == Task::Regen {
        return Ok(());
    }
    use fastvideo_models::h3::reference::{
        REFERENCE_CLIP_MAX_S, REFERENCE_CLIP_MIN_S, REFERENCE_TOTAL_MAX_S,
    };
    // Container rounding (a 15 s clip probes as 15.02 s).
    const SLACK_S: f64 = 0.05;
    if caps.family != Family::H3 {
        return Ok(());
    }
    for (kind, what) in [(MediaKind::Video, "video"), (MediaKind::Audio, "audio")] {
        let mut total = 0.0;
        for (i, (_, m)) in staged
            .references
            .iter()
            .filter(|(k, _)| *k == kind)
            .enumerate()
        {
            let Some(d) = m.probe.duration_s else {
                continue;
            };
            if d + SLACK_S < REFERENCE_CLIP_MIN_S || d > REFERENCE_CLIP_MAX_S + SLACK_S {
                return Err(ApiError::invalid_param(
                    "references",
                    format!(
                        "reference {what} {} is {d:.2} s; each must be {REFERENCE_CLIP_MIN_S} to {REFERENCE_CLIP_MAX_S} s",
                        i + 1
                    ),
                ));
            }
            total += d;
        }
        if total > REFERENCE_TOTAL_MAX_S + SLACK_S {
            return Err(ApiError::invalid_param(
                "references",
                format!(
                    "reference {what} clips add up to {total:.2} s; at most {REFERENCE_TOTAL_MAX_S} s in total"
                ),
            ));
        }
    }
    Ok(())
}

fn check_knobs(req: &GenerationRequest, caps: &ModelCaps) -> Result<(), ApiError> {
    let k = &caps.knobs;
    let s = &req.sampling;
    let refuse = |param: &str| {
        ApiError::invalid_param(
            param,
            format!("`{param}` is not supported by model `{}`", caps.id),
        )
    };
    if req.seed.is_some() && !k.seed {
        return Err(refuse("seed"));
    }
    if req
        .negative_prompt
        .as_deref()
        .is_some_and(|n| !n.trim().is_empty())
        && !k.negative
    {
        return Err(refuse("negative_prompt"));
    }
    if let Some(steps) = s.steps {
        if !k.steps {
            return Err(if caps.family == Family::H3 {
                ApiError::unsupported(GapId::PerRequestSteps).with_param("num_inference_steps")
            } else {
                refuse("num_inference_steps")
            });
        }
        if steps == 0 {
            return Err(ApiError::invalid_param(
                "num_inference_steps",
                "num_inference_steps must be positive",
            ));
        }
    }
    let finite_nonneg = |v: f32| v.is_finite() && v >= 0.0;
    if let Some(g) = s.guidance {
        if !k.guidance {
            return Err(refuse("guidance_scale"));
        }
        if !finite_nonneg(g) {
            return Err(ApiError::invalid_param(
                "guidance_scale",
                "guidance_scale must be a non-negative number",
            ));
        }
    }
    if let Some(g) = s.guidance_2 {
        if !k.guidance_2 {
            return Err(refuse("guidance_scale_2"));
        }
        if !finite_nonneg(g) {
            return Err(ApiError::invalid_param(
                "guidance_scale_2",
                "guidance_scale_2 must be a non-negative number",
            ));
        }
    }
    if let Some(f) = s.flow_shift {
        if !k.flow_shift {
            return Err(refuse("flow_shift"));
        }
        if !(f.is_finite() && f > 0.0) {
            return Err(ApiError::invalid_param(
                "flow_shift",
                "flow_shift must be positive",
            ));
        }
    }
    if let Some(b) = s.boundary_ratio {
        if !k.guidance_2 {
            return Err(refuse("boundary_ratio"));
        }
        if !(0.0..=1.0).contains(&b) {
            return Err(ApiError::invalid_param(
                "boundary_ratio",
                "boundary_ratio must be within 0..=1",
            ));
        }
    }
    for (param, v, max) in [
        (
            "reference_strength",
            s.reference_strength,
            REFERENCE_STRENGTH_MAX,
        ),
        (
            "reference_lora_strength",
            s.reference_lora_strength,
            REFERENCE_LORA_STRENGTH_MAX,
        ),
    ] {
        let Some(v) = v else { continue };
        if !k.reference_strength {
            return Err(refuse(param));
        }
        if !(v.is_finite() && (0.0..=max).contains(&v)) {
            return Err(ApiError::invalid_param(
                param,
                format!("{param} must be within 0..={max}"),
            ));
        }
    }
    Ok(())
}

/// `SamplingOverrides::reference_strength` ceiling: the reference tokens'
/// denoise mask `1 − s` must stay in `[0, 1]`.
pub const REFERENCE_STRENGTH_MAX: f32 = 1.0;
/// `SamplingOverrides::reference_lora_strength` ceiling (fal's
/// `ingredient_strength` range).
pub const REFERENCE_LORA_STRENGTH_MAX: f32 = 2.0;

fn plan_audio(req: &GenerationRequest, caps: &ModelCaps) -> Result<AudioPlan, ApiError> {
    if let Some(a) = &req.audio_in {
        match a.role {
            AudioRole::TargetSoundtrack => {
                return Err(if caps.family == Family::H3 {
                    ApiError::unsupported(GapId::H3TargetAudio)
                } else {
                    ApiError::invalid_param(
                        "audio_url",
                        format!("model `{}` takes no input audio", caps.id),
                    )
                });
            }
            AudioRole::Drive if req.task != Task::A2V => {
                return Err(ApiError::invalid_param(
                    "audio_url",
                    "driving audio is only valid for audio-to-video",
                ));
            }
            AudioRole::Drive => {}
            AudioRole::Dub if req.task != Task::Retake => {
                return Err(ApiError::invalid_param(
                    "audio_url",
                    "new audio for a window is only valid for retake",
                ));
            }
            AudioRole::Dub => {}
        }
    }
    Ok(match (req.audio_out, &caps.audio) {
        (AudioOut::ModelDefault, Some(a)) if !a.via_sidecar => AudioPlan::Native {
            rate: a.native_rate,
            channels: a.channels,
        },
        (AudioOut::ModelDefault, _) => AudioPlan::None,
        (AudioOut::Silent, Some(a)) if !a.via_sidecar => AudioPlan::Drop,
        (AudioOut::Silent, _) => AudioPlan::None,
        (AudioOut::Sidecar, Some(a)) if a.via_sidecar => AudioPlan::Sidecar,
        (AudioOut::Sidecar, _) => {
            return Err(ApiError::invalid_param(
                "generate_audio",
                format!("model `{}` has no audio sidecar", caps.id),
            ))
        }
    })
}
