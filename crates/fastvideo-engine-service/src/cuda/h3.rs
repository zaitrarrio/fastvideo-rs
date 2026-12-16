//! H3 / FastH3 / Sol-H3 on `H3Pipeline` (WP-11): load once with the
//! recipe's options and its own technique profile (whatever profile the
//! process installed), and map a `ResolvedJob` to an `H3Request`.
//!
//! `fv-gpucheck h3 gen --h3-recipe <r> [--techniques <profile>] [--dense]`
//! with the same weights, canvas, frames and seed produces the same frames.

use std::path::Path;

use fastvideo_cudarc::h3::pipeline::{H3Pipeline, H3PipelineOptions, H3Request, TextEncoderChoice};
use fastvideo_models::h3::reference::{H3ReferenceSpec, ReferenceKind};
use fastvideo_protocol::{Anchor, ApiError, JobMetrics, MediaKind, ResolvedJob, Task};

use super::caps::{load_profile, H3Recipe};
use super::output::{api_err, bytes_mb, stages};
use fastvideo_cudarc::Hooks;

/// A 1080P-tier job (above the trained 768 x 1344 budget) starts only when
/// the device can hold its working set beside the loaded weights: the
/// measured-rate estimate (`measured_working_bytes`) against the driver's
/// free memory plus what the pool has cached but not in use. Otherwise it is
/// refused before any work, naming the sizes (the long 1080P clips on a card
/// that also keeps the text encoder resident).
fn check_hd_memory(req: &H3Request) -> Result<(), ApiError> {
    use fastvideo_cudarc::rt::device::{free_memory, pool_usage};
    use fastvideo_models::h3::config::H3Geometry;
    let g = H3Geometry::new(req.height, req.width, req.num_frames)
        .map_err(|e| ApiError::invalid(format!("h3: {e}")))?;
    let need = fastvideo_models::h3::memory::measured_working_bytes(&g);
    let Some((free, _)) = free_memory() else {
        return Ok(());
    };
    let cached = pool_usage().map_or(0, |p| p.reserved.saturating_sub(p.used));
    let available = free + cached;
    if need <= available {
        return Ok(());
    }
    let gib = |b: u64| b as f64 / f64::from(1u32 << 30);
    let seconds = req.num_frames as f64 / fastvideo_models::h3::config::H3_FPS as f64;
    // Regen-2K is the same above-trained-budget shape at the 1440 short
    // edge; its refusal names the 2K tier, not 1080P.
    let (gap, tier, advice) = if req.draft_video.is_some() {
        (
            fastvideo_protocol::GapId::H3Resolution2K,
            "Regenerate-2K",
            "This server cannot hold the 2K refine beside the loaded model",
        )
    } else {
        (
            fastvideo_protocol::GapId::H3Refine1080P,
            "1080P",
            "Use a shorter duration or 768P",
        )
    };
    Err(ApiError::unsupported_msg(
        gap,
        format!(
            "{tier} at {}x{} for {seconds:.1} s needs about {:.1} GiB of GPU memory beside the loaded model; {:.1} GiB is free on this server. {advice}",
            req.width,
            req.height,
            gib(need),
            gib(available)
        ),
    ))
}

/// The request an `auto` text encoder is planned for: the recipe's default
/// 16:9 canvas at `short_edge` for 5 s (`None`: the pipeline's 1344x768 5 s).
fn planned_request(short_edge: u32) -> Option<fastvideo_models::h3::config::H3Geometry> {
    use fastvideo_models::h3::config as c;
    let (h, w) = c::resolve_canvas_size_short(16.0, 9.0, short_edge as usize).ok()?;
    c::H3Geometry::new(h, w, c::H3_FASTVIDEO_MIN_DURATION_S * c::H3_FPS).ok()
}

/// One resident H3 pipeline.
pub struct H3Model {
    pipe: H3Pipeline,
    recipe: H3Recipe,
}

impl H3Model {
    /// The pipeline options serving `recipe` loads with (also what
    /// `fv-gpucheck quantize-dit` builds the pre-quantized DiT tree under).
    pub fn pipeline_options(
        recipe: &H3Recipe,
        text_cache: Option<&Path>,
    ) -> Result<H3PipelineOptions, ApiError> {
        Ok(H3PipelineOptions {
            dense: recipe.dense,
            // The AdaLN table is the base DiT's; a Ref2VA DiT builds its own.
            adaln_cache: recipe.adaln_cache.clone().filter(|_| !recipe.ref2va),
            text_root: recipe.text_weights.clone(),
            text_cache: text_cache.map(Path::to_path_buf),
            text_encoder: TextEncoderChoice::parse(&recipe.text_encoder)
                .map_err(ApiError::internal)?,
            // `auto` keeps the encoder resident for the recipe's default
            // canvas at 5 s; the 1080P tier and longer clips release it
            // before their denoise when it does not fit beside them.
            auto_text_encoder_request: planned_request(recipe.short_edge),
            taeh3: recipe.taeh3.clone(),
            recipe: Some(recipe.recipe.clone()),
            ref2va: recipe.ref2va,
            ref_root: recipe.ref_weights.clone(),
            adapter: None,
            adapter_strength: recipe.lora_strength,
            reference_image_resize: Default::default(),
            dit_offload: recipe
                .dit_offload
                .as_deref()
                .map(fastvideo_cudarc::rt::offload::DitOffload::parse)
                .transpose()
                .map_err(ApiError::internal)?,
            i2v_encoder: fastvideo_cudarc::h3::pipeline::I2vEncoderChoice::parse(
                &recipe.i2v_encoder,
            )
            .map_err(ApiError::internal)?,
            // An NVFP4 recipe (`trim-8step-nvfp4`) reads the tree beside
            // `weights` (`fasth3-trim-8step-nvfp4`); every other recipe none.
            nvfp4_dit: None,
            vdn: recipe.vdn_weights.clone(),
            vdn_shared: recipe.vdn_shared.clone(),
            // The process's profile (`fv-gpucheck quantize-dit` builds under
            // it); serving passes the model's own (`load`).
            profile: None,
            schedule: None,
            lora: None,
        })
    }

    pub fn load(
        recipe: &H3Recipe,
        text_cache: Option<&Path>,
        obs: &mut dyn FnMut(&'static str),
    ) -> Result<Self, ApiError> {
        let mut options = Self::pipeline_options(recipe, text_cache)?;
        // The model loads and runs with its own technique profile (none: no
        // profile), not the process's: one process may serve models of
        // several profiles (`[engine] swap`, the family pools). The caller
        // holds the model's settings scope (`CudaBackend::load`), so its
        // load-time settings are its own too.
        let want = recipe
            .profile
            .as_deref()
            .map(load_profile)
            .transpose()
            .map_err(ApiError::internal)?;
        options.profile = Some(want);
        obs("h3_pipeline");
        let pipe = H3Pipeline::load(&recipe.weights, options)
            .map_err(|e| api_err(&format!("h3 load {}", recipe.weights.display()), e))?;
        Ok(Self {
            pipe,
            recipe: recipe.clone(),
        })
    }

    pub fn recipe(&self) -> &H3Recipe {
        &self.recipe
    }

    /// The request `fv-gpucheck h3 gen` would build for this job. `hd_1080p`:
    /// the model serves the native 1080P tier, so canvases up to 1088 x 1920
    /// are admitted (`fv-gpucheck h3 gen --oversize-canvas`).
    pub fn request(job: &ResolvedJob, hd_1080p: bool) -> Result<H3Request, ApiError> {
        let (h, w, n) = (
            job.height as usize,
            job.width as usize,
            job.num_frames as usize,
        );
        let mut req = if job.task == Task::Regen {
            H3Request::sized_regen(job.prompt.clone(), h, w, n, job.seed)
        } else if hd_1080p {
            H3Request::sized_1080p(job.prompt.clone(), h, w, n, job.seed)
        } else {
            H3Request::sized(job.prompt.clone(), h, w, n, job.seed)
        }
        .map_err(|e| ApiError::invalid(format!("h3: {e}")))?;
        // NVENC encodes the MP4 afterwards (design §0.1); the pipeline writes PNGs.
        req.mp4 = false;
        if job.task == Task::Regen {
            // The single video reference is the draft, not a Ref2VA
            // reference: it conditions through `draft_video` only.
            let draft = job
                .references
                .iter()
                .find(|(kind, _)| *kind == MediaKind::Video)
                .map(|(_, path)| path.clone())
                .ok_or_else(|| {
                    ApiError::invalid_param(
                        "references",
                        "regenerate-2k takes exactly one draft video",
                    )
                })?;
            req.draft_video = Some(draft);
            return Ok(req);
        }
        for (anchor, path) in &job.keyframes {
            match anchor {
                Anchor::First => req.first_image = Some(path.clone()),
                Anchor::Last => req.last_image = Some(path.clone()),
            }
        }
        // Ordered Ref2VA references, in the client's order (prompts say
        // "Image 1", "Video 1"; research-minimax-fastvideo.md §3).
        req.references = job
            .references
            .iter()
            .map(|(kind, path)| H3ReferenceSpec {
                path: path.clone(),
                kind: match kind {
                    MediaKind::Image => ReferenceKind::Image,
                    MediaKind::Video => ReferenceKind::Video,
                    MediaKind::Audio => ReferenceKind::Audio,
                },
            })
            .collect();
        if job.task == Task::Ref2V && req.references.is_empty() {
            return Err(ApiError::invalid_param(
                "references",
                "reference-to-video takes one or more references",
            ));
        }
        Ok(req)
    }

    /// Planned denoise steps (progress totals).
    pub(crate) fn planned_steps(&self) -> u32 {
        self.recipe.steps
    }

    pub(crate) fn generate(
        &self,
        job: &ResolvedJob,
        dir: &Path,
        hooks: Hooks<'_>,
    ) -> Result<JobMetrics, ApiError> {
        super::validate::h3(&self.recipe, job)?;
        let req = Self::request(job, self.recipe.hd_1080p)?;
        if req.height * req.width > fastvideo_models::h3::config::H3_MAX_PIXELS {
            check_hd_memory(&req)?;
        }
        // A pipeline serves either `transformer/` or `transformer_ref/`; the
        // caps route each task to the right one, so a mismatch here is a
        // routing bug, not a client error.
        if req.is_ref2va() != self.recipe.ref2va {
            return Err(if req.is_ref2va() {
                ApiError::unsupported(fastvideo_protocol::GapId::H3Ref2vaNotLoaded)
            } else {
                ApiError::invalid_param("task", "this H3 model serves reference-to-video only")
            });
        }
        let out = self
            .pipe
            .generate_with_hooks(&req, dir, hooks)
            .map_err(|e| api_err("h3 generate", e))?;
        let t = &out.timings;
        let peak = out.memory.iter().map(|p| p.peak_used).max();
        Ok(JobMetrics {
            inference_s: Some(t.denoise_s),
            stage_durations: stages(&[
                ("text", t.text_s),
                ("draft", t.draft_s),
                ("refine", t.refine_s),
                ("denoise", t.denoise_s),
                ("audio_decode", t.audio_decode_s),
                ("video_decode", t.video_decode_s),
            ]),
            peak_memory_mb: peak.map(bytes_mb),
            build_rtf: None,
        })
    }
}
