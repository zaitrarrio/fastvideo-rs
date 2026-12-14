//! `TpuBackend`: FastWan text-to-video on one Google TPU through
//! `fastvideo_tpu::pipeline` (ADR-0025; docs/tpu/README.md "fv-serve").
//!
//! One model, one canvas: the variant's caps are narrowed to what the
//! compiled programs take (T2V, the configured canvas and frame count, the
//! seed knob), and a job asking for anything else is refused with the
//! reason. Every model stays resident; the MP4 is written through ffmpeg
//! (libx264), as the fake engine writes its own.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Instant;

use fastvideo_protocol::{
    ApiError, CanvasCaps, FpsCaps, FrameGrid, JobMetrics, KnobCaps, ModelCaps, ModelId, RgbFrame,
    StreamCaps, Task,
};
use fastvideo_tpu::pipeline::{FastWanSpec, FastWanTpu, Stopped};
use fastvideo_tpu::pjrt::{default_plugin_path, Client, Plugin};

use crate::backend::{
    BlockInput, BlockStats, CausalSpec, ClipOutput, ClipSink, DeviceInfo, EngineBackend, LoadEvent,
    SessionId,
};
use crate::cancel::{OutputMode, StepControl};
use crate::caps::Recipe;
use crate::cuda::CudaModel;

/// What [`TpuBackend::new`] needs.
#[derive(Clone, Debug)]
pub struct TpuConfig {
    /// The served model: a Wan T2V variant of the family manifests
    /// (`fastwan21-1.3b-taehv`), resolved like a CUDA `[[models]]` entry.
    pub model: CudaModel,
    /// `taew2_1.safetensors` (a file or its directory).
    pub taehv: PathBuf,
    /// The PJRT plugin (`None`: `FASTVIDEO_PJRT_PLUGIN`, `TPU_LIBRARY_PATH`,
    /// then the `libtpu` pip package's).
    pub plugin: Option<PathBuf>,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub ffmpeg: PathBuf,
}

/// The pipeline and the client it runs on (the plugin outlives both).
struct Loaded {
    pipeline: FastWanTpu,
    _client: Client,
    _plugin: Plugin,
}

pub struct TpuBackend {
    cfg: TpuConfig,
    caps: ModelCaps,
    device_name: String,
    loaded: Option<Loaded>,
}

impl std::fmt::Debug for TpuBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TpuBackend")
            .field("model", &self.caps.id)
            .field("loaded", &self.loaded.is_some())
            .finish()
    }
}

/// `caps` narrowed to one T2V canvas of `width × height × frames`.
pub fn narrow_caps(mut caps: ModelCaps, width: u32, height: u32, frames: u32) -> ModelCaps {
    caps.tasks = BTreeSet::from([Task::T2V]);
    caps.audio = None;
    let fps = caps.fps.default;
    caps.fps = FpsCaps {
        allowed: vec![fps],
        default: fps,
        container_only: caps.fps.container_only,
    };
    caps.frames = FrameGrid {
        step: 4,
        offset: 1,
        min: frames,
        max: frames,
        default: frames,
    };
    let aspect = width as f32 / height as f32;
    caps.canvas = CanvasCaps {
        multiple: 16,
        max_area: u64::from(width) * u64::from(height),
        aspect: (aspect, aspect),
        short_edges: vec![width.min(height)],
        pad_and_crop: false,
        hd: None,
    };
    caps.knobs = KnobCaps {
        seed: true,
        ..KnobCaps::default()
    };
    caps.refs = Default::default();
    let s = frames as f32 / fps.max(1) as f32;
    caps.stream = Some(StreamCaps::Clip { min_s: s, max_s: s });
    caps.resident = true;
    caps
}

impl TpuBackend {
    pub fn new(cfg: TpuConfig) -> Result<Self, ApiError> {
        if cfg.model.family() != fastvideo_protocol::Family::Wan {
            return Err(ApiError::engine_failed(format!(
                "the TPU engine serves Wan text-to-video only, not `{}`",
                cfg.model.variant
            )));
        }
        let caps = narrow_caps(cfg.model.caps(), cfg.width, cfg.height, cfg.frames);
        Ok(Self {
            cfg,
            caps,
            device_name: "tpu (not loaded)".into(),
            loaded: None,
        })
    }

    fn check_job(&self, job: &fastvideo_protocol::ResolvedJob) -> Result<(), ApiError> {
        let c = &self.cfg;
        if job.task != Task::T2V {
            return Err(ApiError::invalid_param(
                "task",
                "the TPU engine serves text-to-video only",
            ));
        }
        if (job.width, job.height, job.num_frames) != (c.width, c.height, c.frames) {
            return Err(ApiError::invalid_param(
                "size",
                format!(
                    "the TPU engine is compiled for {}x{}x{} frames, not {}x{}x{}",
                    c.width, c.height, c.frames, job.width, job.height, job.num_frames
                ),
            ));
        }
        if !job.keyframes.is_empty() || !job.references.is_empty() || job.edit.is_some() {
            return Err(ApiError::invalid_param(
                "references",
                "the TPU engine takes a prompt only",
            ));
        }
        Ok(())
    }
}

fn tpu_err(e: impl std::fmt::Display) -> ApiError {
    ApiError::engine_failed(format!("tpu: {e}"))
}

impl EngineBackend for TpuBackend {
    fn device(&self) -> DeviceInfo {
        DeviceInfo {
            index: 0,
            name: self.device_name.clone(),
            total_memory_mb: 0,
        }
    }

    fn caps(&self) -> Vec<ModelCaps> {
        vec![self.caps.clone()]
    }

    fn recipe(&self, model: &ModelId) -> Recipe {
        if *model == self.caps.id {
            Recipe {
                name: self.cfg.model.recipe_name.clone(),
                steps: Some(3),
                // The TPU program runs the built-in flash kernel (dense);
                // the CUDA recipe of the same variant runs VSA.
                attention: "dense".into(),
                vae: "tiny".into(),
                summary: "FastWan 1.3B DMD (3 steps), UMT5 and TAEHV on one TPU".into(),
                ..Recipe::default()
            }
        } else {
            Recipe::default()
        }
    }

    fn public_names(&self, model: &ModelId) -> Vec<String> {
        if *model == self.caps.id {
            self.cfg.model.public_names.clone()
        } else {
            Vec::new()
        }
    }

    fn load(&mut self, model: &ModelId, obs: &mut dyn FnMut(LoadEvent)) -> Result<(), ApiError> {
        if *model != self.caps.id {
            return Err(ApiError::engine_failed(format!(
                "the TPU engine serves `{}`, not `{model}`",
                self.caps.id
            )));
        }
        if self.loaded.is_some() {
            return Ok(());
        }
        obs(LoadEvent::Stage("plugin"));
        let path = match &self.cfg.plugin {
            Some(p) => p.clone(),
            None => default_plugin_path().ok_or_else(|| {
                ApiError::engine_failed(
                    "no PJRT plugin: pip install libtpu, or set FASTVIDEO_PJRT_PLUGIN / TPU_LIBRARY_PATH",
                )
            })?,
        };
        let plugin = Plugin::load(&path).map_err(tpu_err)?;
        let client = plugin.client().map_err(tpu_err)?;
        let mut spec = FastWanSpec::fastwan_480p(self.cfg.model.weights(), &self.cfg.taehv);
        (spec.width, spec.height, spec.frames) = (
            self.cfg.width as usize,
            self.cfg.height as usize,
            self.cfg.frames as usize,
        );
        let pipeline =
            FastWanTpu::load(&client, spec, &mut |s| obs(LoadEvent::Stage(s))).map_err(tpu_err)?;
        self.device_name = format!("tpu {}", pipeline.device().kind);
        tracing::info!(
            model = %model,
            device = %self.device_name,
            load_s = pipeline.load_s,
            compile_s = pipeline.compile_s,
            "TPU pipeline loaded"
        );
        self.loaded = Some(Loaded {
            pipeline,
            _client: client,
            _plugin: plugin,
        });
        Ok(())
    }

    fn unload(&mut self, _model: &ModelId) {
        self.loaded = None;
    }

    fn generate(
        &mut self,
        job: &fastvideo_protocol::ResolvedJob,
        out: &mut dyn ClipSink,
        ctl: &StepControl,
    ) -> Result<ClipOutput, ApiError> {
        self.check_job(job)?;
        let l = self
            .loaded
            .as_mut()
            .ok_or_else(|| ApiError::engine_failed(format!("`{}` is not loaded", job.model)))?;
        let t0 = Instant::now();
        let mut stop: Option<ApiError> = None;
        let clip = l
            .pipeline
            .generate(&job.prompt, job.seed, &mut |i, n| {
                if i == 0 {
                    ctl.stage("denoise");
                }
                if i == n {
                    ctl.stage("decode");
                }
                let r = if i == 0 {
                    ctl.check()
                } else {
                    ctl.step(i as u32, n as u32)
                };
                r.map_err(|e| {
                    stop = Some(e);
                    Stopped
                })
            })
            .map_err(tpu_err)?;
        let Some(clip) = clip else {
            return Err(stop.unwrap_or_else(|| ApiError::internal("stopped without a reason")));
        };
        let (w, h) = (clip.width as u32, clip.height as u32);
        let stride = RgbFrame::byte_len(w, h);
        let rgb = bytes::Bytes::from(clip.rgb);
        let frames = (0..clip.frames)
            .map(|i| RgbFrame::new(w, h, rgb.slice(i * stride..(i + 1) * stride), i as u64));
        let mut metrics = JobMetrics::default();
        let tm = &clip.timings;
        metrics
            .stage_durations
            .insert("text_encode".into(), tm.encode_s);
        metrics
            .stage_durations
            .insert("denoise".into(), tm.denoise_s);
        metrics.stage_durations.insert("decode".into(), tm.decode_s);
        metrics.inference_s = Some(tm.denoise_s);
        let mut result = ClipOutput {
            metrics,
            ..ClipOutput::default()
        };
        match &ctl.mode {
            OutputMode::File { dir } => {
                let frames = frames.collect::<Result<Vec<_>, _>>()?;
                result.mp4 = Some(crate::fake::write_mp4(
                    &self.cfg.ffmpeg,
                    dir,
                    job,
                    frames.into_iter(),
                    None,
                )?);
            }
            _ => {
                let frames = frames.collect::<Result<Vec<_>, _>>()?;
                out.frames(&frames);
            }
        }
        let total = t0.elapsed().as_secs_f64();
        if job.duration_s() > 0.0 {
            result.metrics.build_rtf = Some(total / job.duration_s());
        }
        Ok(result)
    }

    fn causal_open(&mut self, _s: SessionId, spec: &CausalSpec) -> Result<(), ApiError> {
        Err(ApiError::invalid_param(
            "model",
            format!("`{}` on the TPU engine is not a causal model", spec.model),
        ))
    }

    fn causal_block(
        &mut self,
        _s: SessionId,
        _input: &BlockInput,
        _out: &mut dyn ClipSink,
        _ctl: &StepControl,
    ) -> Result<BlockStats, ApiError> {
        Err(ApiError::internal("the TPU engine has no causal sessions"))
    }

    fn causal_close(&mut self, _s: SessionId) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wan_caps() -> ModelCaps {
        let cat = crate::cuda::catalog(&crate::cuda::WeightLayout::new("/w")).unwrap();
        let e = crate::cuda::ModelEntryCfg {
            variant: "fastwan21-1.3b-taehv".into(),
            resident: true,
            ..Default::default()
        };
        crate::cuda::model_from_catalog(&cat, &e).unwrap().caps()
    }

    #[test]
    fn caps_narrow_to_one_canvas() {
        let c = narrow_caps(wan_caps(), 832, 480, 81);
        assert_eq!(c.tasks, BTreeSet::from([Task::T2V]));
        assert_eq!((c.frames.min, c.frames.max, c.frames.default), (81, 81, 81));
        assert_eq!(c.canvas.short_edges, vec![480]);
        assert_eq!(c.canvas.max_area, 832 * 480);
        assert!(c.knobs.seed && !c.knobs.steps && !c.knobs.guidance);
        assert!(c.audio.is_none());
    }
}
