//! The engine-side job checks: what each CUDA pipeline refuses before it
//! starts, as plain functions of the recipe and the `ResolvedJob`. The CUDA
//! backend calls them on every job ([`super::h3`], [`super::ltx2`],
//! [`super::wan`]), and the fake backend calls the same ones when it serves
//! the real catalog ([`crate::FakeConfig::validator`]), so a test on the fake
//! engine fails a job exactly where a GPU server would.
//!
//! Built without the `cuda` feature. Device-dependent refusals (the H3
//! 1080P memory check against free GPU memory) are not here.

use fastvideo_models::h3::config::H3Geometry;
use fastvideo_models::wan::WanVideoArchConfig;
use fastvideo_protocol::{ApiError, GapId, MediaKind, ResolvedJob, Task};

use super::caps::{CudaModel, CudaRecipe, H3Recipe, Ltx2Recipe, LtxVersion, WanRecipe};

/// Every check the CUDA backend makes on `job` for a model of `recipe`
/// before generating. `Err` is what the engine fails the job with.
pub fn check_job(recipe: &CudaRecipe, job: &ResolvedJob) -> Result<(), ApiError> {
    match recipe {
        CudaRecipe::H3(r) => h3(r, job).map(|_| ()),
        CudaRecipe::Ltx2(r) => ltx2(r, job),
        CudaRecipe::Wan(r) => wan(r, job),
        CudaRecipe::SfWan(r) => wan(&r.wan, job),
    }
}

impl CudaModel {
    /// [`check_job`] for this model.
    pub fn check_job(&self, job: &ResolvedJob) -> Result<(), ApiError> {
        check_job(&self.recipe, job)
    }
}

/// H3: `H3Request::sized` / `sized_1080p` (the canvas check, 768x1344 or
/// with the 1080P tier 1088x1920, and the 17n+5 grid within 4..15 s), and
/// the transformer the pipeline loaded (`transformer_ref/` serves
/// reference-to-video only). Open-H3-Regenerate-2K (`h3-regen-2k`) serves
/// the regen task only: one draft video, the 1440-short-edge canvas
/// budget, exactly the padded 124 frames.
pub fn h3(r: &H3Recipe, job: &ResolvedJob) -> Result<H3Geometry, ApiError> {
    let (h, w, n) = (
        job.height as usize,
        job.width as usize,
        job.num_frames as usize,
    );
    let regen_recipe = fastvideo_models::h3::regen::is_regen_recipe(&r.recipe);
    if regen_recipe != (job.task == Task::Regen) {
        return Err(ApiError::invalid_param(
            "task",
            if regen_recipe {
                "this H3 model regenerates a draft video only (task regen)"
            } else {
                "task regen is served by the h3-regen-2k model only"
            },
        ));
    }
    if regen_recipe {
        if n != fastvideo_models::h3::regen::DRAFT_PADDED_FRAMES {
            return Err(ApiError::invalid_param(
                "num_frames",
                "regenerate-2k runs exactly 124 frames (121 delivered)",
            ));
        }
        if job.references.len() != 1 || job.references[0].0 != MediaKind::Video {
            return Err(ApiError::invalid_param(
                "references",
                "regenerate-2k takes exactly one draft video",
            ));
        }
        if !job.keyframes.is_empty() || job.audio_in.is_some() || job.edit.is_some() {
            return Err(ApiError::invalid_param(
                "task",
                "regenerate-2k takes no keyframes, input audio or source edit",
            ));
        }
        return H3Geometry::checked_regen(h, w, n)
            .map_err(|e| ApiError::invalid(format!("h3: {e}")));
    }
    let g = if r.hd_1080p {
        H3Geometry::checked_1080p(h, w, n)
    } else {
        H3Geometry::checked(h, w, n)
    }
    .map_err(|e| ApiError::invalid(format!("h3: {e}")))?;
    let refs = job.task == Task::Ref2V || !job.references.is_empty();
    if job.task == Task::Ref2V && job.references.is_empty() {
        return Err(ApiError::invalid_param(
            "references",
            "reference-to-video takes one or more references",
        ));
    }
    if refs != r.ref2va {
        return Err(if refs {
            ApiError::unsupported(GapId::H3Ref2vaNotLoaded)
        } else {
            ApiError::invalid_param("task", "this H3 model serves reference-to-video only")
        });
    }
    Ok(g)
}

/// LTX-2: the task the checkpoint serves (2.3: text-to-video only; the
/// IC-LoRA model: reference-to-video with one reference sheet), then
/// `Ltx2Request::validate`'s geometry (multiples of 64 two-stage, 8k+1).
pub fn ltx2(r: &Ltx2Recipe, job: &ResolvedJob) -> Result<(), ApiError> {
    if r.schedule.is_graph() {
        // The graph variant serves single-stage text-to-video, and a clip
        // from a given first frame (a live stream's next chunk): no last
        // frame, reference, driving audio or edit (those cells are the
        // two-stage variants').
        if !matches!(job.task, Task::T2V | Task::I2V)
            || job
                .keyframes
                .iter()
                .any(|(a, _)| *a != fastvideo_protocol::Anchor::First)
            || !job.references.is_empty()
            || job.audio_in.is_some()
            || job.edit.is_some()
        {
            return Err(ApiError::invalid_param(
                "task",
                "ltx25-distill-graph-nvfp4 serves text-to-video and image-to-video from a first frame only (no last frame, reference, driving audio or edit)",
            ));
        }
        if r.two_stage || r.ic_lora.is_some() || r.a2v != super::caps::LtxA2v::Off {
            return Err(ApiError::internal(
                "ltx2 graph recipe must be single-stage with a2v = off and no ic_lora",
            ));
        }
    }
    ltx2_reference(job, r.ic_lora.is_some())?;
    let drive = matches!(
        job.audio_in,
        Some((fastvideo_protocol::AudioRole::Drive, _))
    );
    let dub = matches!(job.audio_in, Some((fastvideo_protocol::AudioRole::Dub, _)));
    match (job.task, &job.audio_in) {
        (Task::A2V, _) if !drive => {
            return Err(ApiError::invalid_param(
                "audio_url",
                "audio-to-video needs the driving audio",
            ))
        }
        (Task::A2V, _) => {}
        (Task::Retake, Some(_)) if dub => {}
        (_, Some(_)) => {
            return Err(ApiError::invalid_param(
                "audio_url",
                "input audio is only taken by audio-to-video (and a retake's new window audio)",
            ))
        }
        _ => {}
    }
    if job.task.edits_video() {
        if r.version != LtxVersion::V25 || r.ic_lora.is_some() {
            return Err(ApiError::unsupported(GapId::LtxEndpoint));
        }
        return ltx2_edit(job);
    }
    if job.edit.is_some() {
        return Err(ApiError::invalid_param(
            "video_url",
            "a source video is only taken by retake and extend",
        ));
    }
    match job.task {
        Task::Ref2V => {}
        Task::T2V if job.keyframes.is_empty() => {}
        Task::I2V | Task::Keyframes | Task::A2V if r.version == LtxVersion::V25 => {}
        Task::A2V => return Err(ApiError::unsupported(GapId::LtxEndpoint)),
        Task::Keyframes => return Err(ApiError::unsupported(GapId::LtxKeyframes)),
        _ => return Err(ApiError::unsupported(GapId::Ltx25I2V)),
    }
    // Audio-to-video with an image may leave the prompt empty.
    let prompt_optional = drive && !job.keyframes.is_empty();
    if job.fps == 0 || (job.prompt.trim().is_empty() && !prompt_optional) {
        return Err(ApiError::invalid(
            "ltx2: needs a positive frame rate and a non-empty prompt",
        ));
    }
    fastvideo_models::ltx2::config::check_geometry(
        job.height as usize,
        job.width as usize,
        job.num_frames as usize,
        r.two_stage,
    )
    .map_err(ApiError::invalid)
}

/// LTX-2.5 retake / extend (`ltx2::v2v::VideoEdit::validate`): one stage
/// at a multiple of 32 within [`fastvideo_protocol::EDIT_MAX_PIXELS`], the
/// generated clip `8k + 1` frames (the window plus a multiple-of-8
/// extension) within [`fastvideo_protocol::EDIT_MAX_FRAMES`], and a window
/// that fits the source.
pub fn ltx2_edit(job: &ResolvedJob) -> Result<(), ApiError> {
    use fastvideo_protocol::{ResolvedEditOp, EDIT_MAX_FRAMES, EDIT_MAX_PIXELS};
    let Some(e) = &job.edit else {
        return Err(ApiError::invalid_param(
            "video_url",
            "retake and extend need the source video",
        ));
    };
    if !job.keyframes.is_empty() || !job.references.is_empty() {
        return Err(ApiError::invalid_param(
            "task",
            "retake and extend take no images or references",
        ));
    }
    fastvideo_models::ltx2::config::check_geometry(
        job.height as usize,
        job.width as usize,
        job.num_frames as usize,
        false,
    )
    .map_err(ApiError::invalid)?;
    if u64::from(job.width) * u64::from(job.height) > EDIT_MAX_PIXELS {
        return Err(ApiError::invalid(format!(
            "ltx2 edit: {}x{} is over the {EDIT_MAX_PIXELS}-pixel budget of one stage",
            job.width, job.height
        )));
    }
    if job.num_frames > EDIT_MAX_FRAMES {
        return Err(ApiError::invalid(format!(
            "ltx2 edit: {} frames; at most {EDIT_MAX_FRAMES} are generated",
            job.num_frames
        )));
    }
    let window_ok = e.window_frames % 8 == 1
        && e.window_frames >= 9
        && e.window_start + e.window_frames <= e.source_frames
        && e.source_fps.is_finite()
        && e.source_fps > 0.0;
    let extend = match e.op {
        ResolvedEditOp::Retake {
            start_s,
            end_s,
            video,
            audio,
        } => {
            if !(video || audio) || !(start_s >= 0.0 && end_s > start_s) {
                return Err(ApiError::invalid(
                    "ltx2 retake: an empty window or nothing to regenerate",
                ));
            }
            0
        }
        ResolvedEditOp::Extend { frames, .. } => {
            if frames == 0 || frames % 8 != 0 {
                return Err(ApiError::invalid(format!(
                    "ltx2 extend: {frames} new frames is not a positive multiple of 8"
                )));
            }
            frames
        }
    };
    if !window_ok || job.num_frames != e.window_frames + extend {
        return Err(ApiError::invalid(format!(
            "ltx2 edit: window {}+{} of {} source frames, {} generated",
            e.window_start, e.window_frames, e.source_frames, job.num_frames
        )));
    }
    Ok(())
}

/// The LTX reference sheet of a `Ref2V` job: exactly one image reference
/// on a model loaded with the IC-LoRA. `None` for other tasks.
pub fn ltx2_reference(
    job: &ResolvedJob,
    ic_lora: bool,
) -> Result<Option<&std::path::Path>, ApiError> {
    if job.task != Task::Ref2V {
        return Ok(None);
    }
    if !ic_lora {
        return Err(ApiError::invalid_param(
            "task",
            "reference-to-video needs an LTX model loaded with the IC-LoRA",
        ));
    }
    let mut images = job
        .references
        .iter()
        .filter(|(k, _)| *k == MediaKind::Image);
    let (Some((_, path)), None) = (images.next(), images.next()) else {
        return Err(ApiError::invalid_param(
            "references",
            "LTX reference-to-video takes exactly one reference image (the reference sheet)",
        ));
    };
    if job.references.len() != 1 {
        return Err(ApiError::invalid_param(
            "references",
            "LTX reference-to-video takes one reference image and no video or audio",
        ));
    }
    Ok(Some(path.as_path()))
}

/// Wan: image-to-video only on an I2V model with a first frame, a first
/// frame always on a preset whose DiT is conditioned on one, and the
/// preset's exact geometry (`fastvideo_models::wan::config::check_geometry`:
/// the VAE x patch multiple, 4k+1 frames, whole causal blocks).
pub fn wan(r: &WanRecipe, job: &ResolvedJob) -> Result<(), ApiError> {
    let first = job
        .keyframes
        .iter()
        .any(|(a, _)| *a == fastvideo_protocol::Anchor::First);
    if job.task == Task::I2V && (!first || !r.i2v) {
        return Err(ApiError::invalid(
            "wan: image-to-video needs a first-frame image on an I2V model",
        ));
    }
    if !first && WanVideoArchConfig::from_preset(&r.preset).is_i2v() {
        return Err(ApiError::invalid_param(
            "image",
            "wan: this model animates a first frame; send one",
        ));
    }
    fastvideo_models::wan::config::check_geometry(
        &r.preset,
        job.height as usize,
        job.width as usize,
        job.num_frames as usize,
    )
    .map_err(ApiError::invalid)
}

#[cfg(test)]
mod graph_tests {
    use fastvideo_protocol::{Anchor, AudioPlan, PostProcess, SamplingOverrides};

    use super::*;
    use crate::cuda::caps::{catalog, CudaRecipe, WeightLayout, LTX_GRAPH_NVFP4_ID};

    /// The four-step variant takes text, and a given first frame (a live
    /// stream's next chunk); a last frame is the two-stage variants'.
    #[test]
    fn the_graph_variant_continues_from_a_first_frame() {
        let models = catalog(&WeightLayout::default()).unwrap();
        let m = models
            .iter()
            .find(|m| m.id.as_str() == LTX_GRAPH_NVFP4_ID)
            .unwrap();
        assert!(m.caps().tasks.contains(&Task::I2V));
        let CudaRecipe::Ltx2(r) = &m.recipe else {
            panic!("an LTX recipe")
        };
        let job = |task, anchors: &[Anchor]| ResolvedJob {
            model: LTX_GRAPH_NVFP4_ID.into(),
            task,
            prompt: "a cat".into(),
            negative_prompt: String::new(),
            seed: 1,
            width: 832,
            height: 480,
            num_frames: 121,
            fps: 24,
            keyframes: anchors.iter().map(|a| (*a, "f.png".into())).collect(),
            references: vec![],
            audio_in: None,
            audio: AudioPlan::Native {
                rate: 48_000,
                channels: 2,
            },
            post: PostProcess::default(),
            sampling: SamplingOverrides::default(),
            tier: None,
            recipe: None,
            edit: None,
        };
        assert!(ltx2(r, &job(Task::T2V, &[])).is_ok());
        assert!(ltx2(r, &job(Task::I2V, &[Anchor::First])).is_ok());
        assert!(ltx2(r, &job(Task::Keyframes, &[Anchor::First, Anchor::Last])).is_err());
    }
}
