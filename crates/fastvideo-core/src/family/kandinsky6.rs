//! Kandinsky 6.0 Lite pi-Flow: the variant table and the run (a
//! research port behind [`VideoFamily`], plan B2). Joint audio-video:
//! T2VA from text, I2VA with a reference image. 10 pi-Flow steps,
//! guidance exactly 1.0. Spec: docs/ports/kandinsky6.md.

use fastvideo_cudarc::hooks::Hooks;

use super::{
    require_cuda, resolve_table, table_variants, AvGenerateOptions, HubVariant, Output, Pipeline,
    Planned, Variant, VideoFamily,
};
use crate::error::{FastVideoError, Result};
use crate::request::Request;
use crate::sampling::WorkloadType;

/// The family name.
pub const NAME: &str = "kandinsky6";

/// The Kandinsky 6.0 family.
pub struct Kandinsky6;

/// Kandinsky 6.0 Hub ids. Lite pi-Flow distilled only in this lane;
/// Pro / base / VSR are follow-on presets. Workloads: `T2AV` is the
/// joint text-to-audio-video mode; image conditioning (I2VA) rides the
/// `I2V` tag until the workload enum grows an I2VA variant
/// (integration item, docs/ports/kandinsky6-integration.md).
pub static VARIANTS: &[HubVariant] = &[HubVariant::new(
    "k6_lite_distill_5s",
    &["kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers"],
    &[WorkloadType::T2AV, WorkloadType::I2V],
    &[
        "kandinsky-6.0-lite-distill",
        "kandinsky6-lite-distill",
        "k6-lite-distill",
    ],
)];

impl VideoFamily for Kandinsky6 {
    fn name(&self) -> &'static str {
        NAME
    }

    fn variants(&self) -> Vec<Variant> {
        table_variants(NAME, VARIANTS)
    }

    fn resolve(&self, model_id: &str) -> Option<Variant> {
        resolve_table(NAME, VARIANTS, model_id)
    }

    fn load(&self, variant: Variant, options: &AvGenerateOptions) -> Result<Box<dyn Pipeline>> {
        Ok(Planned::boxed(variant, options, run))
    }
}

fn run(
    variant: &Variant,
    options: &AvGenerateOptions,
    req: &Request,
    _hooks: Hooks<'_>,
) -> Result<Output> {
    require_cuda(&options.device)?;
    #[cfg(feature = "cuda-cudarc")]
    {
        use super::{collect_png_frames, output_dir, resolve_device, weights_root, DEFAULT_SEED};
        use fastvideo_cudarc::kandinsky6::pipeline::{Kandinsky6Pipeline, Kandinsky6Request};
        use fastvideo_models::kandinsky6::Kandinsky6Preset;

        resolve_device(&options.device)?;
        let weights = weights_root(options)?;
        let output = output_dir(variant, options);
        let preset = match variant.preset {
            "k6_lite_distill_5s" => Kandinsky6Preset::LiteDistill5s,
            other => {
                return Err(FastVideoError::Message(format!(
                    "unknown Kandinsky6 preset {other}"
                )));
            }
        };
        let pipe = Kandinsky6Pipeline::open(&weights, preset)
            .map_err(|e| FastVideoError::Message(e.to_string()))?;
        let mut request = Kandinsky6Request::lite_distill_5s(
            req.prompt.clone(),
            req.seed.unwrap_or(DEFAULT_SEED),
        );
        request.preset = preset;
        if let Some(h) = req.canvas.height {
            request.height = h as usize;
        }
        if let Some(w) = req.canvas.width {
            request.width = w as usize;
        }
        if let Some(f) = req.timing.frames {
            request.num_frames = f as usize;
        }
        if let Some(fps) = req.timing.fps {
            request.frame_rate = fps as f64;
        }
        if let Some(s) = req.sampler.steps {
            request.num_steps = s as usize;
        }
        if let Some(g) = req.sampler.guidance {
            request.guidance_scale = g as f64;
        }
        request.image_path = req.first_image().map(std::path::Path::to_path_buf);
        pipe.generate(&request, &output)
            .map_err(|e| FastVideoError::Message(e.to_string()))?;
        let wav = output.join("audio.wav");
        Ok(Output {
            family: NAME,
            preset: variant.preset,
            frame_paths: collect_png_frames(&output),
            mp4: None,
            wav: wav.is_file().then(|| wav.display().to_string()),
        })
    }
    #[cfg(not(feature = "cuda-cudarc"))]
    {
        let _ = (variant, options, req);
        Err(FastVideoError::Message(
            "rebuild with --features cuda-cudarc to generate Kandinsky 6".into(),
        ))
    }
}
