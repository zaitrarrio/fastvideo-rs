//! MuseTalk v1.5 (audio-driven lip-sync dub): the variant table and the
//! run (a research port behind [`VideoFamily`], mirroring MMAudio).
//!
//! Standalone: `--image <clip.mp4>` is the source video (as MMAudio reads
//! it for V2A), the speech wav comes from `--lipsync <wav>` (the CLI
//! translates it to `FASTVIDEO_WAN_LIPSYNC`, the same env the Wan sidecar
//! reads) or a request audio track, and the face crop boxes from
//! `FASTVIDEO_MUSETALK_BBOX` — v1 has no face detector, the caller
//! supplies final crop boxes, v1.5 extra_margin +10 already included
//! in y2 (docs/ports/musetalk.md).
//! Output is the dubbed mp4. The Wan sidecar (`--lipsync` on a Wan
//! generate) is the primary path; this family entry is list-models plus
//! the standalone dub, exactly MMAudio's shape. Not a served variant:
//! no `families/*.toml` row, no gold file.

use fastvideo_cudarc::hooks::Hooks;

use super::{
    require_cuda, resolve_table, table_variants, AvGenerateOptions, HubVariant, Output, Pipeline,
    Planned, Variant, VideoFamily,
};
use crate::error::{FastVideoError, Result};
use crate::request::Request;
use crate::sampling::WorkloadType;

/// The family name.
pub const NAME: &str = "musetalk";

/// The MuseTalk v1.5 family.
pub struct MuseTalk;

/// MuseTalk Hub ids.
///
/// The v1.5 UNet checkpoint is `TMElyralab/MuseTalk`
/// (`musetalkV15/unet.pth`); the companion weights (SD-VAE, Whisper-tiny,
/// BiSeNet) are separate repos assembled by
/// `scripts/gpu/fetch-musetalk.py` into the `musetalk-v15` tree. Prefer
/// `FASTVIDEO_MUSETALK_WEIGHTS` for a local converted layout.
///
/// Workload: `Control`, not `V2A`. MuseTalk is video + audio -> video
/// (a conditioning-driven edit of an existing clip, like Fun Control /
/// Lucy edit), while `V2A` in this registry means video -> audio
/// (MMAudio, wav out); labelling the dub `v2a` would tell list-models
/// and scope consumers the output is audio. There is no dub/V2V
/// `WorkloadType`; adding one touches `as_str` and every exhaustive
/// match for a label, so v1 reuses `Control` (the mapping's decision).
pub static VARIANTS: &[HubVariant] = &[HubVariant::new(
    "musetalk_v15",
    &["TMElyralab/MuseTalk"],
    &[WorkloadType::Control],
    &["musetalk-v15", "musetalk_v15", "musetalk"],
)];

impl VideoFamily for MuseTalk {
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
        use super::resolve_device;
        use fastvideo_cudarc::musetalk::pipeline::{MuseTalkPipeline, MuseTalkRequest};
        use fastvideo_models::musetalk::MuseTalkPreset;

        resolve_device(&options.device)?;
        let preset = match variant.preset {
            "musetalk_v15" => MuseTalkPreset::V15,
            other => {
                return Err(FastVideoError::Message(format!(
                    "unknown MuseTalk preset {other}"
                )));
            }
        };
        let video = req.first_image().ok_or_else(|| {
            FastVideoError::Message(
                "MuseTalk dub needs the source clip as --image <clip.mp4>".into(),
            )
        })?;
        let audio = req
            .audio()
            .map(|p| p.to_path_buf())
            .or_else(|| {
                fastvideo_models::settings::env_var_os("FASTVIDEO_WAN_LIPSYNC")
                    .map(std::path::PathBuf::from)
            })
            .ok_or_else(|| {
                FastVideoError::Message(
                    "MuseTalk dub needs the speech wav as --lipsync <speech.wav>".into(),
                )
            })?;
        // No detector in v1: without boxes there is no crop, and guessing
        // one silently would produce a wrong dub. Fail loudly, naming
        // the knob (docs/ports/musetalk.md "Face boxes").
        let bbox_spec = fastvideo_models::settings::env_var("FASTVIDEO_MUSETALK_BBOX")
            .map_err(|_| {
                FastVideoError::Message(
                    "MuseTalk v1 has no face detector: set FASTVIDEO_MUSETALK_BBOX to \
                     x1,y1,x2,y2 or a per-frame box file (docs/ports/musetalk.md)"
                        .into(),
                )
            })?;
        let bboxes = fastvideo_models::musetalk::parse_bboxes(&bbox_spec)
            .map_err(FastVideoError::Message)?;
        // `--weights` wins; else the sidecar's root resolution
        // (FASTVIDEO_MUSETALK_WEIGHTS / MUSETALK_MODEL_PATH /
        // $FV_WEIGHTS/musetalk-v15).
        let weights = options
            .weights
            .clone()
            .unwrap_or_else(fastvideo_cudarc::musetalk::sidecar::weights_root);
        let pipe = MuseTalkPipeline::load(&weights)
            .map_err(|e| FastVideoError::Message(e.to_string()))?;
        let request = MuseTalkRequest {
            video: video.to_path_buf(),
            audio,
            bboxes,
            fps: req.timing.fps.unwrap_or(preset.default_fps() as u32),
        };
        let out = pipe
            .generate(&request)
            .map_err(|e| FastVideoError::Message(e.to_string()))?;
        Ok(Output {
            family: NAME,
            preset: variant.preset,
            frame_paths: vec![],
            mp4: Some(out.mp4.display().to_string()),
            wav: None,
        })
    }
    #[cfg(not(feature = "cuda-cudarc"))]
    {
        let _ = (variant, options, req);
        Err(FastVideoError::Message(
            "rebuild with --features cuda-cudarc to generate MuseTalk".into(),
        ))
    }
}
