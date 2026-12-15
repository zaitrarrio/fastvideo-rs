//! Kandinsky 6 Lite pi-Flow pipeline scaffold.
//!
//! Host-complete, device-pending: checkpoint validation, request
//! planning and the pi-Flow scheduler are real; the CUDA CrossDiT
//! forward, Qwen2.5-VL last-layer text encode with the K6 template,
//! HunyuanVideo VAE encode (I2VA reference frame), and the
//! Diffusers-layout MMAudio VAE / BigVGAN decode are the GKE-lane
//! pieces named in `generate`'s error and in
//! docs/ports/kandinsky6-integration.md. Nothing here fabricates
//! frames or audio.

use std::path::{Path, PathBuf};

use fastvideo_models::kandinsky6::{
    validate_checkpoint, CheckpointReport, Kandinsky6Preset, Kandinsky6RequestPlan, LatentGeometry,
    PiflowScheduler,
};

use crate::wan::pipeline::{PipelineError, Result};

fn msg(s: impl Into<String>) -> PipelineError {
    PipelineError::Message(s.into())
}

#[derive(Debug, Clone)]
pub struct Kandinsky6Request {
    pub prompt: String,
    pub seed: u64,
    pub height: usize,
    pub width: usize,
    pub num_frames: usize,
    pub frame_rate: f64,
    pub num_steps: usize,
    pub guidance_scale: f64,
    pub preset: Kandinsky6Preset,
    /// Reference image for I2VA; `None` is T2VA.
    pub image_path: Option<PathBuf>,
}

impl Kandinsky6Request {
    pub fn lite_distill_5s(prompt: impl Into<String>, seed: u64) -> Self {
        let plan = Kandinsky6RequestPlan::lite_distill(seed);
        Self {
            prompt: prompt.into(),
            seed,
            height: plan.height,
            width: plan.width,
            num_frames: plan.num_frames,
            frame_rate: plan.frame_rate,
            num_steps: plan.num_steps,
            guidance_scale: plan.guidance_scale,
            preset: plan.preset,
            image_path: None,
        }
    }

    pub fn plan(&self) -> Kandinsky6RequestPlan {
        Kandinsky6RequestPlan {
            preset: self.preset,
            height: self.height,
            width: self.width,
            num_frames: self.num_frames,
            frame_rate: self.frame_rate,
            num_steps: self.num_steps,
            guidance_scale: self.guidance_scale,
            seed: self.seed,
            image_conditioning: self.image_path.is_some(),
        }
    }

    pub fn validate(&self) -> Result<LatentGeometry> {
        self.plan().validate().map_err(msg)
    }
}

pub struct Kandinsky6Pipeline {
    pub root: PathBuf,
    pub preset: Kandinsky6Preset,
    pub report: CheckpointReport,
}

impl Kandinsky6Pipeline {
    /// Open a staged Diffusers bundle: validates every component
    /// config against the Lite distilled port. Weight files may be
    /// absent (config-only staging); `generate` checks completeness.
    pub fn open(root: impl Into<PathBuf>, preset: Kandinsky6Preset) -> Result<Self> {
        let root = root.into();
        let report = validate_checkpoint(&root);
        if !report.configs_ok() {
            return Err(msg(format!(
                "Kandinsky 6 checkpoint at {} does not match the Lite distilled port:\n{}",
                root.display(),
                report.problems.join("\n")
            )));
        }
        Ok(Self {
            root,
            preset,
            report,
        })
    }

    /// A fresh pi-Flow scheduler for `steps` (video and audio each get
    /// their own instance, as upstream deep-copies per modality).
    pub fn schedule(&self, steps: usize) -> Result<PiflowScheduler> {
        let mut sched = PiflowScheduler::new(self.preset.piflow_config()).map_err(msg)?;
        sched.set_timesteps(steps).map_err(msg)?;
        Ok(sched)
    }

    pub fn generate(&self, request: &Kandinsky6Request, _out_dir: &Path) -> Result<()> {
        let geometry = request.validate()?;
        if !self.report.weights_complete() {
            return Err(msg(format!(
                "Kandinsky 6: weights incomplete under {} (missing: {}; size mismatches: {})",
                self.root.display(),
                self.report.missing_weight_files.join(", "),
                self.report.size_mismatches.join(", ")
            )));
        }
        Err(msg(format!(
            "Kandinsky 6 Lite pi-Flow: CUDA generation not yet wired in this lane \
             (geometry validated: {} latent frames {}x{}, audio length {}). \
             Pending device pieces: CrossDiT forward (32 fused blocks, dense attention), \
             Qwen2.5-VL last-layer encode with the K6 template/crop {}, CLIP pooled, \
             HunyuanVideo VAE decode{} and Diffusers-layout MMAudio VAE + BigVGAN decode. \
             Host pi-Flow scheduler, key layout and checkpoint validation are in \
             fastvideo-models::kandinsky6; see docs/ports/kandinsky6-integration.md.",
            geometry.latent_frames,
            geometry.latent_height,
            geometry.latent_width,
            geometry.audio_length,
            fastvideo_models::kandinsky6::plan::QWEN_CROP_START,
            if request.image_path.is_some() {
                ", HunyuanVideo VAE encode for the I2VA reference frame,"
            } else {
                ""
            }
        )))
    }
}

/// Step the video and audio pi-Flow schedulers together over flat
/// channel-last latents — the host denoise update the CUDA pipeline
/// will call per DiT evaluation (and the oracle comparison point
/// against Diffusers `PiflowScheduler.step`).
#[allow(clippy::too_many_arguments)]
pub fn piflow_step_pair(
    video_sched: &mut PiflowScheduler,
    audio_sched: &mut PiflowScheduler,
    video_pred: &[f32],
    video_latents: &[f32],
    video_shape: &[usize],
    audio_pred: &[f32],
    audio_latents: &[f32],
    audio_shape: &[usize],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let video = video_sched
        .step(video_pred, video_latents, video_shape)
        .map_err(msg)?;
    let audio = audio_sched
        .step(audio_pred, audio_latents, audio_shape)
        .map_err(msg)?;
    Ok((video, audio))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_defaults_validate() {
        let req = Kandinsky6Request::lite_distill_5s("a cat", 1024);
        let g = req.validate().unwrap();
        assert_eq!(g.audio_length, 218);
        let mut bad = req.clone();
        bad.guidance_scale = 5.0;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn open_rejects_missing_bundle() {
        let err =
            Kandinsky6Pipeline::open("/nonexistent-kandinsky6", Kandinsky6Preset::LiteDistill5s)
                .err()
                .expect("must fail");
        assert!(err.to_string().contains("does not match"), "{err}");
    }
}
