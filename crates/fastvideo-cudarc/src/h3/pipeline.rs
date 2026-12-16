//! FastH3 text-to-audio+video, end to end: prompt, 8 DMD forwards, both
//! decoders, one mp4 with an audio track.
//!
//! **The loop is not the Wan DMD loop.** One forward serves both modalities,
//! each on its own shifted schedule (video 10, audio 3). The model predicts a
//! data-ward velocity, so `x0 = x + sigma * v` — a plus — and the step is the
//! deterministic blend `x' = r x + (1 - r) x0` with `r = sigma' / sigma`; no
//! noise is re-injected between rungs (`eta = 0`). `sigma` for the `x0`
//! estimate is recovered from the float32 timestep while `r` comes off the
//! sigma grid, as the reference keeps them ([`H3Schedule::step_coeffs`]).
//!
//! **What is resident.** [`H3Pipeline`] loads once and generates many times:
//! the DiT (41 GB as bf16 with the VSA gates, 37 GB dense), the text refiner
//! (1.6 GB), the video VAE (4.9 GB as bf16 linears, plus 2.5 GB of MXFP8
//! copies of its block linears on sm_100+, `FASTVIDEO_H3_VAE_MXFP8`) and the audio VAE (0.3 GB)
//! stay on the device, about 48 GB. A 5 s clip adds ~12 GB of activations
//! (measured peak 53.6 GB with the decoders loaded late), a 15 s clip ~25 GB.
//!
//! On a smaller card ([`H3PipelineOptions::dit_offload`], `auto` when the
//! free memory does not cover [`fastvideo_models::h3::memory::plan`]) the
//! refiner and DiT blocks are **streamed** from pinned host memory through a
//! ring of device slots ([`crate::rt::offload`]) and the video and audio
//! decoders are loaded for the decode only, as the reference's RTX 5090
//! profile runs: only the active component is on the GPU.
//!
//! **The text encoder is the one component with a choice**
//! ([`TextEncoderChoice`]), because it is 50 GB of weights for milliseconds of
//! compute:
//!
//! * *streamed*: nothing resident, ~10 s of host-to-device traffic
//!   per **new** prompt; the conditioning cache makes a repeated prompt free;
//! * *resident*: pays the load once; a new prompt then encodes in ~0.5 s.
//!   bf16 Qwen (50 GB) never fits beside the DiT on a 96 GB card; FP8-E4M3
//!   (22.7 GiB) does when the DiT is MXFP8 (~24 GiB of blocks) or NVFP4
//!   (~11 GiB), not beside a bf16 DiT (~40 GiB) and a 5 s VSA denoise.
//!
//! `Auto` decides at load from the memory plan, not a fixed threshold
//! ([`auto_text_encoder_plan`], [`fastvideo_models::h3::memory::auto_text_encoder`]):
//! resident FP8 when the free memory measured before any load covers the
//! encoder, the resident weights at the DiT's real precision (decoders with
//! their MXFP8 copies, refiner, the image-to-video tower's reserve) plus the
//! measured denoise reserve of the planned request
//! ([`H3PipelineOptions::auto_text_encoder_request`], default 768p 5 s) and
//! the runtime allowance, and still leaves the `dit_offload = auto` placement
//! its need (the DiT has priority). The decision is logged once with its
//! numbers (`h3 text encoder: auto -> …`). A larger request (1080P, a long
//! clip) releases the encoder before its denoise ([`keep_auto_encoder`]);
//! later prompts then stream. Streamed or resident, `Auto` on a 96 GB-class
//! card computes with the FP8 rows ([`AUTO_FP8_NUMBERS_FREE_BYTES`]), so the
//! residency never changes the conditioning (docs/perf/determinism.md). The
//! resident encoder itself lives in [`crate::llm`]; this module only holds
//! the seam ([`HiddenStateEncoder`]).
//!
//! Audio decodes before video: it takes milliseconds and the WAV has to exist
//! before ffmpeg is spawned; the video VAE then streams 17-frame chunks
//! straight into the muxer.

use std::path::{Path, PathBuf};
use std::time::Instant;

use fastvideo_models::h3::config::{
    H3AudioVaeConfig, H3Geometry, H3InferenceContract, H3SigmaSource, H3TransformerConfig,
    H3VideoVaeConfig, H3_AUDIO_CHANNELS, H3_FPS,
};
use fastvideo_models::h3::lora::{
    check_preview_base, is_sol_h3_recipe, preview_lora_strength, sol_h3_forces_ref2va,
    FastH3PreviewVariant, SolH3AdapterSpec, FASTH3_LORA_STRENGTH_ENV,
};
use fastvideo_models::h3::packing::{patchify, H3PackedLayout, KeyframeAnchor};
use fastvideo_models::h3::pika::{is_pika_recipe, trunk_for_recipe, PikaTrunk};
use fastvideo_models::h3::reference::{
    plan_reference_video_canvas, resample_reference_frames, resolve_reference_image_size_with,
    trim_reference_num_frames, validate_references, H3ReferenceSpec, PreparedImageRef,
    PreparedReference, ReferenceImageResize, ReferenceKind,
};
use fastvideo_models::h3::schedule::{H3JointSchedule, H3Schedule};
use fastvideo_models::h3::sol::H3SolAttnPolicy;
use fastvideo_models::h3::techniques::{H3Attention, H3Techniques};
use fastvideo_models::h3::turbo_lora::{
    parse_turbo_recipe, turbo_strength, TURBO_LORA_STRENGTH_ENV,
};
use fastvideo_models::plug::PlugRecipe;
use fastvideo_models::settings::{Live, Snapshot, Source};
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;

use super::audio_vae::H3AudioDecoder;
use super::drain::FrameDrain;
use super::text::{CacheStatus, HiddenStateEncoder};
use super::transformer::{AttnMode, DeviceLayout, H3SolPolicy, H3TextRefiner, H3Transformer};
use super::vae::H3VideoDecoder;
use super::vae_encoder::H3VideoEncoder;
use super::vsa::H3Vsa;
use crate::hooks::{Hooks, Stage};
use crate::rt::offload::{DitOffload, MemoryLog, OffloadStats, PhaseMemory, Residency};
use crate::rt::taehv::{TaeArch, TaeHv};
use crate::rt::tensor::{CudaTensor, TensorError};
use crate::rt::weights::WeightMap;
use crate::wan::pipeline::{interleave_audio, write_wav, PipelineError, Result};

mod load;
use crate::rt::load_stages::DeviceFacts;
pub use load::{H3AdapterPlan, H3DitSource, H3LoadPlan, H3Nvfp4Plan, H3Opened, H3Placed};

fn msg(s: impl Into<String>) -> PipelineError {
    PipelineError::Message(s.into())
}

#[derive(Debug, Clone)]
pub struct H3Request {
    pub prompt: String,
    pub seed: u64,
    pub height: usize,
    pub width: usize,
    /// Aligned up to `17 n + 5`; 4 to 15 seconds at 24 fps (107 to 362
    /// frames). FastVideo-parity callers hold the 5 s floor
    /// (`H3_FASTVIDEO_MIN_DURATION_S`).
    pub num_frames: usize,
    /// Write `output.mp4` (needs ffmpeg) next to the PNG frames.
    pub mp4: bool,
    /// FL2VA first-frame image (canvas-fitted, GPU VAE encode).
    pub first_image: Option<std::path::PathBuf>,
    /// FL2VA last-frame image.
    pub last_image: Option<std::path::PathBuf>,
    /// Ordered Ref2VA references (image / video / audio).
    pub references: Vec<H3ReferenceSpec>,
    /// Open-H3-Regenerate-2K draft video (121 or 124 frames at 24 fps):
    /// fitted to the 768-short-edge draft canvas, VAE-encoded, latent-
    /// upscaled and mixed with noise as the refine forwards' starting
    /// state. Only with the `h3-regen-2k` recipe, which requires it;
    /// `height`/`width` are then the 1440-short-edge output canvas and
    /// `num_frames` the padded 124 (121 delivered, silent).
    pub draft_video: Option<std::path::PathBuf>,
}

impl H3Request {
    /// The default 16:9 canvas (768 x 1344) for a whole number of seconds.
    pub fn seconds(
        prompt: impl Into<String>,
        seconds: usize,
        seed: u64,
    ) -> std::result::Result<Self, String> {
        let g = H3Geometry::default_16x9(seconds)?;
        Ok(Self {
            prompt: prompt.into(),
            seed,
            height: g.height,
            width: g.width,
            num_frames: g.num_frames,
            mp4: true,
            first_image: None,
            last_image: None,
            references: Vec::new(),
            draft_video: None,
        })
    }

    /// An explicit canvas and frame count, checked against the model
    /// ([`H3Geometry::checked`]: multiples of 32, at most 768 x 1344 pixels,
    /// 1:4 to 4:1, 5 to 15 s once aligned to `17 n + 5` frames).
    pub fn sized(
        prompt: impl Into<String>,
        height: usize,
        width: usize,
        num_frames: usize,
        seed: u64,
    ) -> std::result::Result<Self, String> {
        let g = H3Geometry::checked(height, width, num_frames)?;
        let mut r = Self::seconds(prompt, 5, seed)?;
        (r.height, r.width, r.num_frames) = (g.height, g.width, g.num_frames);
        Ok(r)
    }

    /// [`Self::sized`] that also admits the opt-in 1080P tier's canvases, up
    /// to 1088 x 1920 ([`H3Geometry::checked_1080p`]).
    pub fn sized_1080p(
        prompt: impl Into<String>,
        height: usize,
        width: usize,
        num_frames: usize,
        seed: u64,
    ) -> std::result::Result<Self, String> {
        let g = H3Geometry::checked_1080p(height, width, num_frames)?;
        let mut r = Self::seconds(prompt, 5, seed)?;
        (r.height, r.width, r.num_frames) = (g.height, g.width, g.num_frames);
        Ok(r)
    }

    /// [`Self::sized`] for Open-H3-Regenerate-2K: admits the
    /// 1440-short-edge output canvas (up to 2560 x 1440,
    /// [`H3Geometry::checked_regen`]) for that recipe only. The caller
    /// sets [`Self::draft_video`]; the pipeline holds the canvas to the
    /// one the draft's aspect derives and the frames to 124.
    pub fn sized_regen(
        prompt: impl Into<String>,
        height: usize,
        width: usize,
        num_frames: usize,
        seed: u64,
    ) -> std::result::Result<Self, String> {
        let g = H3Geometry::checked_regen(height, width, num_frames)?;
        let mut r = Self::seconds(prompt, 5, seed)?;
        (r.height, r.width, r.num_frames) = (g.height, g.width, g.num_frames);
        Ok(r)
    }

    /// Ordered FL2VA anchors implied by the request images.
    pub fn keyframe_anchors(&self) -> Vec<KeyframeAnchor> {
        let mut a = Vec::new();
        if self.first_image.is_some() {
            a.push(KeyframeAnchor::First);
        }
        if self.last_image.is_some() {
            a.push(KeyframeAnchor::Last);
        }
        a
    }

    pub fn is_ref2va(&self) -> bool {
        !self.references.is_empty()
    }
}

/// How prompts are encoded; see the module docs for the memory arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextEncoderChoice {
    /// [`Self::ResidentFp8`] when the load's memory plan says the encoder
    /// fits beside everything else ([`auto_text_encoder_plan`]), else
    /// streamed. A resident `Auto` encoder is released after encoding when a
    /// larger request's denoise needs its memory ([`keep_auto_encoder`]);
    /// later prompts then stream at the same FP8 numbers.
    #[default]
    Auto,
    /// One decoder layer on the device at a time, per prompt. Nothing resident.
    Streamed,
    /// Layers 0..=49 resident as bf16: 50 GB. Does not fit beside the DiT on a
    /// 96 GB card; for an encode-only process or a larger device.
    ResidentBf16,
    /// Resident with weight-only FP8 rows (24.4 GB): fits beside the DiT at 5 s.
    ResidentFp8,
    /// SearchingMan recovered Qwen3-VL-8B + ARA + 4096→5120 adapter (~11 GiB).
    Recovered8b,
}

/// Which numbers a *streamed* `Auto` encoder computes with: the FP8 rows of
/// the resident encoder on a card with this much free before any load (a
/// 96 GB-class card), bf16 below. This is not a residency rule (that is
/// [`auto_text_encoder_plan`]); it pins the conditioning a deployment has
/// always had, so moving residency to the memory plan changes no output:
/// before the plan, `Auto` loaded the FP8 encoder at this threshold and a
/// later release streamed the same FP8 numbers.
pub const AUTO_FP8_NUMBERS_FREE_BYTES: u64 = 85_000_000_000;

impl TextEncoderChoice {
    pub fn parse(name: &str) -> std::result::Result<Self, String> {
        match name {
            "auto" => Ok(Self::Auto),
            "streamed" => Ok(Self::Streamed),
            "resident-bf16" => Ok(Self::ResidentBf16),
            "resident-fp8" => Ok(Self::ResidentFp8),
            "recovered-8b" => Ok(Self::Recovered8b),
            other => Err(format!(
                "unknown text encoder '{other}' (auto|streamed|resident-fp8|resident-bf16|recovered-8b)"
            )),
        }
    }

    /// `Auto` decided at load: `(choice, load)`, where `choice` names the
    /// numbers and `load` says whether a resident encoder loads. `resident`
    /// is the memory plan's verdict ([`auto_text_encoder_plan`]); `free_bytes`
    /// the free memory before any load (`None`: no device). A streamed `Auto`
    /// on a 96 GB-class card stays [`Self::ResidentFp8`] without loading it,
    /// the state a released encoder leaves: FP8 numbers streamed
    /// ([`AUTO_FP8_NUMBERS_FREE_BYTES`]). Explicit choices pass through.
    pub fn resolve(self, resident: bool, free_bytes: Option<u64>) -> (Self, bool) {
        match self {
            Self::Auto if resident => (Self::ResidentFp8, true),
            Self::Auto if free_bytes.is_some_and(|f| f >= AUTO_FP8_NUMBERS_FREE_BYTES) => {
                (Self::ResidentFp8, false)
            }
            Self::Auto => (Self::Streamed, false),
            explicit => (explicit, explicit.precision().is_some()),
        }
    }

    fn precision(self) -> Option<crate::llm::WeightPrecision> {
        match self {
            Self::ResidentBf16 => Some(crate::llm::WeightPrecision::Native),
            Self::ResidentFp8 => Some(crate::llm::WeightPrecision::Fp8Rows),
            Self::Auto | Self::Streamed | Self::Recovered8b => None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct H3PipelineOptions {
    /// Dense attention without the compression gate: the parity mode the
    /// diffusers oracle judges. The checkpoint was distilled with VSA-H3, so
    /// the default (`false`) is what it should be served with. A dense recipe
    /// forces this to `true`.
    pub dense: bool,
    /// Memoize the precomputed AdaLN table here (155 MB). Building it reads
    /// 26 GB of projections nothing else needs; the file is validated against
    /// the checkpoint and the ladder.
    pub adaln_cache: Option<PathBuf>,
    /// Root holding `tokenizer/` and `text_encoder/` when it is not the
    /// snapshot itself, e.g. the slim re-pack of [`super::slim`].
    pub text_root: Option<PathBuf>,
    /// Conditioning cache directory ([`super::text_cache`]); `None` disables it.
    pub text_cache: Option<PathBuf>,
    pub text_encoder: TextEncoderChoice,
    /// The largest request the process plans to keep an `Auto` encoder
    /// resident for (its configured canvas and length). `None`: the default
    /// request, 1344x768 for 5 s. Larger requests (the 1080P tier, long
    /// clips) still run: the encoder is released before their denoise when
    /// it does not fit ([`keep_auto_encoder`]).
    pub auto_text_encoder_request: Option<H3Geometry>,
    /// Directory or `taeh3.safetensors` file. When set, the official ViT
    /// decoder is not loaded. `FASTVIDEO_TAEH3_WEIGHTS` is the same switch
    /// when this is `None`.
    pub taeh3: Option<PathBuf>,
    /// Named DMD recipe (`8step`, `4step-vsa`, `4step-dense`, `sol-h3`, `sol-h3-spark`, `sol-h3-rtx`). When unset,
    /// `fastvideo_inference.json` under the weight root (or `transformer/`) is
    /// read if present; otherwise the 8-step V2 contract.
    pub recipe: Option<String>,
    /// Load `transformer_ref/` (Ref2VA) instead of `transformer/` (T2AV/FL2VA).
    pub ref2va: bool,
    /// Root holding `transformer_ref/` (and the Ref2VA turbo adapter) when it
    /// is not the snapshot itself, e.g. `weights/h3-ref2va` beside
    /// `weights/h3-base`. The VAEs and the text encoder still come from the
    /// snapshot (and `text_root`).
    pub ref_root: Option<PathBuf>,
    /// Sol-H3 / FastH3 Preview adapter file. When unset, the recipe's adapter is
    /// searched under and beside the weight root.
    pub adapter: Option<PathBuf>,
    /// Strength of a Turbo LoRA recipe (`larry-turbo`, `lightx2v-turbo`;
    /// [`fastvideo_models::h3::turbo_lora`]). `None`:
    /// `FV_H3_TURBO_LORA_STRENGTH`, else 1.0.
    pub adapter_strength: Option<f32>,
    /// Ref2VA reference-image fit. `Auto` is 2048 short-edge, and `match` for Sol-H3.
    pub reference_image_resize: ReferenceImageResize,
    /// Where the refiner and DiT blocks live. `None`: `FASTVIDEO_DIT_OFFLOAD`,
    /// else `Auto` (resident when the free memory covers the planned need).
    /// Streamed also loads the decoders for the decode only.
    pub dit_offload: Option<DitOffload>,
    /// Where the FL2VA / Ref2VA multimodal text encoder lives
    /// ([`I2vEncoderChoice`]).
    pub i2v_encoder: I2vEncoderChoice,
    /// FastH3 Trim's published NVFP4 DiT ([`super::nvfp4`]): the file, or
    /// a directory holding `diffusion_models/<file>`. Its block linears
    /// replace the snapshot's (everything else still comes from the
    /// snapshot). `None`: an NVFP4 recipe (`trim-8step-nvfp4`) reads the
    /// tree beside the snapshot (`../fasth3-trim-8step-nvfp4`); any other
    /// recipe runs without it.
    pub nvfp4_dit: Option<PathBuf>,
    /// VDN-H3 (`vdn-h3-<N>step` recipes, docs/ports/vdn-h3.md): the VDN
    /// checkpoint directory (`stage-b-step-2000/`, or a tree holding one stage
    /// directory). `None`: `FASTVIDEO_H3_VDN`. The snapshot is h3-base.
    pub vdn: Option<PathBuf>,
    /// Where the files `vdn`'s config names but its tree does not carry come
    /// from (the 8-step `stage-dmd-step-250/` reads stage B's byte-identical
    /// linear branch and default adapter). `None`: `FASTVIDEO_H3_VDN_SHARED`.
    pub vdn_shared: Option<PathBuf>,
    /// The technique profile this pipeline loads and runs with (attention
    /// route, VSA schedule, TeaCache, the recipe it names). `None`: the
    /// process's active profile (a binary's `--techniques`,
    /// `FASTVIDEO_TECHNIQUES`). `Some(p)`: `p` (`Some(None)`: no profile),
    /// whatever the process installed: fv-serve serving models of several
    /// profiles from one process (`[engine] swap`) loads each with its own,
    /// under its own load-time settings (`settings::scope_model`).
    pub profile: Option<Option<fastvideo_models::techniques::Profile>>,
    /// An explicit ladder in place of the contract's (a caller that drives
    /// its own sampler through [`H3Pipeline::parts`], e.g. a two-stage run
    /// whose forwards the AdaLN table must cover). `None`: the contract's.
    pub schedule: Option<H3JointSchedule>,
    /// A ComfyUI-layout LoRA file (`<module>.lora_A.weight` / `.lora_B`
    /// pairs only, alpha = rank) at [`Self::adapter_strength`] (default 1),
    /// an unmerged branch unless `FASTVIDEO_H3_LORA_BRANCH=0`. Refused beside
    /// a recipe that brings its own adapter.
    pub lora: Option<PathBuf>,
}

/// The NVFP4 DiT file a load reads ([`H3PipelineOptions::nvfp4_dit`]).
pub fn nvfp4_dit_file(root: &Path, options: &H3PipelineOptions) -> Result<Option<PathBuf>> {
    if let Some(p) = &options.nvfp4_dit {
        return Ok(Some(super::nvfp4::resolve_file(p)?));
    }
    if options
        .recipe
        .as_deref()
        .is_some_and(super::nvfp4::is_nvfp4_recipe)
    {
        let tree = super::nvfp4::sibling_tree(root);
        return super::nvfp4::resolve_file(&tree).map(Some).map_err(|e| {
            msg(format!(
                "recipe {}: {e} (or pass the file: --nvfp4-dit)",
                options.recipe.as_deref().unwrap_or_default()
            ))
        });
    }
    Ok(None)
}

/// `FASTVIDEO_H3_VDN`: the VDN checkpoint directory when the options name none.
pub const H3_VDN_ENV: &str = "FASTVIDEO_H3_VDN";
/// `FASTVIDEO_H3_VDN_SHARED`: [`H3PipelineOptions::vdn_shared`] when unset.
pub const H3_VDN_SHARED_ENV: &str = "FASTVIDEO_H3_VDN_SHARED";

/// Where the multimodal (image-conditioned) text encoder's weights live.
///
/// The language model is the T2V text encoder (same checkpoint, same layers)
/// and runs at its precision either way; the vision tower is ~1.2 GB. So
/// `Resident` keeps the vision tower and reuses the resident text encoder, and
/// `Stream` reads both from the volume for every request (the original path:
/// ~50 GB of bf16 or ~24 GB of FP8 language model per image request). The two
/// give the same bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum I2vEncoderChoice {
    /// `Resident` when the text encoder is resident and the vision tower fits
    /// beside the planned DiT; else `Stream`.
    #[default]
    Auto,
    Resident,
    Stream,
}

/// What [`I2vEncoderChoice::Auto`] sets aside for the vision tower (bf16
/// weights ~1.15 GB plus its forward's transients) when deciding residency.
pub const I2V_VISION_RESERVE_BYTES: u64 = 2 << 30;

impl I2vEncoderChoice {
    pub fn parse(name: &str) -> std::result::Result<Self, String> {
        match name {
            "auto" | "" => Ok(Self::Auto),
            "resident" => Ok(Self::Resident),
            "stream" | "streamed" => Ok(Self::Stream),
            other => Err(format!(
                "unknown i2v encoder '{other}' (auto|resident|stream)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Resident => "resident",
            Self::Stream => "stream",
        }
    }
}

/// The VDN checkpoint a `vdn-h3-<N>step` recipe runs (`options.vdn`, else
/// [`H3_VDN_ENV`]); `None` for other recipes, which may not name one.
pub fn vdn_checkpoint(
    options: &H3PipelineOptions,
    settings: &dyn Source,
) -> Result<Option<fastvideo_models::h3::vdn::VdnCheckpoint>> {
    let recipe = options.recipe.as_deref();
    let is_vdn = recipe.is_some_and(fastvideo_models::h3::vdn::is_vdn_recipe);
    let dir = options
        .vdn
        .clone()
        .or_else(|| settings.env_var_os(H3_VDN_ENV).map(PathBuf::from));
    match (is_vdn, dir) {
        (false, None) => Ok(None),
        (false, Some(d)) if options.vdn.is_none() => {
            let _ = d; // the env var is ignored by other recipes
            Ok(None)
        }
        (false, Some(d)) => Err(msg(format!(
            "VDN weights {} need a vdn-h3-<N>step recipe (got {})",
            d.display(),
            recipe.unwrap_or("auto")
        ))),
        (true, None) => Err(msg(format!(
            "recipe {}: no VDN checkpoint (pass --vdn or set {H3_VDN_ENV})",
            recipe.unwrap_or_default()
        ))),
        (true, Some(d)) => {
            if options.ref2va {
                return Err(msg(
                    "VDN-H3: Ref2VA was not trained (T2VA, I2VA, L2VA, FL2VA only)",
                ));
            }
            let shared = options.vdn_shared.clone().or_else(|| {
                settings
                    .env_var_os(H3_VDN_SHARED_ENV)
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from)
            });
            fastvideo_models::h3::vdn::VdnCheckpoint::open_shared(&d, shared.as_deref())
                .map(Some)
                .map_err(msg)
        }
    }
}

/// Resolve the inference contract: explicit recipe name, then
/// `fastvideo_inference.json`, then the 8-step V2 default.
pub fn resolve_contract(root: &Path, recipe: Option<&str>) -> Result<H3InferenceContract> {
    if let Some(name) = recipe {
        return H3InferenceContract::named(name).map_err(msg);
    }
    for rel in [
        "fastvideo_inference.json",
        "transformer/fastvideo_inference.json",
    ] {
        let path = root.join(rel);
        if path.is_file() {
            return contract_from_inference_json(&path);
        }
    }
    Ok(H3InferenceContract::fasth3_8step())
}

fn contract_from_inference_json(path: &Path) -> Result<H3InferenceContract> {
    let text =
        std::fs::read_to_string(path).map_err(|e| msg(format!("{}: {e}", path.display())))?;
    let v: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| msg(format!("{}: {e}", path.display())))?;
    if v.get("pdd_steps").is_some() {
        return pdd_contract_from_json(&v).map_err(|e| msg(format!("{}: {e}", path.display())));
    }
    let rungs = v
        .get("dmd_denoising_steps")
        .and_then(|x| x.as_array())
        .ok_or_else(|| msg(format!("{}: missing dmd_denoising_steps", path.display())))?;
    let rungs: Vec<u32> = rungs
        .iter()
        .map(|x| {
            x.as_u64()
                .map(|n| n as u32)
                .ok_or_else(|| msg(format!("{}: non-integer dmd rung", path.display())))
        })
        .collect::<Result<_>>()?;
    let video_shift = v
        .get("flow_shift")
        .or_else(|| v.get("video_scheduler_shift"))
        .and_then(|x| x.as_f64())
        .unwrap_or(10.0);
    let audio_shift = v
        .get("audio_flow_shift")
        .or_else(|| v.get("audio_scheduler_shift"))
        .and_then(|x| x.as_f64())
        .unwrap_or(3.0);
    let vsa = v
        .get("vsa_sparsity")
        .and_then(|x| x.as_f64())
        .unwrap_or(0.8);
    let dense = v
        .get("dense")
        .and_then(|x| x.as_bool())
        .unwrap_or(vsa <= 0.0);
    // Match the published Preview / V2 contracts when the JSON is the usual shape.
    match (rungs.as_slice(), dense) {
        ([999, 874, 749, 624, 500, 375, 250, 125], false) => {
            Ok(H3InferenceContract::fasth3_8step())
        }
        ([999, 749, 500, 250], false) => Ok(H3InferenceContract::fasth3_4step_vsa()),
        ([999, 749, 500, 250], true) => Ok(H3InferenceContract::fasth3_4step_dense()),
        _ => Ok(H3InferenceContract {
            num_inference_steps: rungs.len() + 1,
            transformer_forwards: rungs.len(),
            dmd_denoising_steps: rungs,
            video_scheduler_shift: video_shift,
            audio_scheduler_shift: audio_shift,
            guidance_scale: v
                .get("guidance_scale")
                .and_then(|x| x.as_f64())
                .unwrap_or(1.0),
            vsa_sparsity: vsa,
            vsa_tile_size: 64,
            dense,
            sigma_source: H3SigmaSource::Dmd,
            explicit_sigmas: Vec::new(),
            fresh_noise: false,
            pdd: None,
            vsa_ref_keep_rate: None,
        }),
    }
}

/// `_h3_vsa_single_region_segments`: `[text, condition video, audio,
/// video grid]` of a contiguous layout.
fn single_region_vsa_segments(layout: &H3PackedLayout) -> Result<Vec<super::vsa::VsaSegment>> {
    use super::vsa::VsaSegment;
    let contiguous = layout.text.start == 0
        && layout.cond.start == layout.text.end()
        && layout.audio.start == layout.cond.end()
        && layout.video.start == layout.audio.end();
    if !contiguous {
        return Err(msg(
            "vsa-h3: the single-region plan needs the [text | cond | audio | video] packing",
        ));
    }
    Ok(vec![
        VsaSegment::Dense(layout.text.len),
        VsaSegment::Dense(layout.cond.len),
        VsaSegment::Dense(layout.audio.len),
        VsaSegment::Region(layout.token_grid),
    ])
}

/// `_h3_vsa_ref2va_segments`: `[text | each reference (image and audio rows
/// dense, a video's grid a region) | target audio | target video]`, in packed
/// order, checked to tile the sequence.
pub(crate) fn ref2va_vsa_segments(
    layout: &H3PackedLayout,
    refs: &[fastvideo_models::h3::reference::PreparedReference],
    patch: [usize; 3],
) -> std::result::Result<Vec<super::vsa::VsaSegment>, String> {
    use super::vsa::VsaSegment;
    use fastvideo_models::h3::reference::PreparedReference;
    let mut segs = vec![VsaSegment::Dense(layout.text.len)];
    let mut rows = layout.text.len;
    for r in refs {
        match r {
            PreparedReference::Image(_) => {
                let n = r.video_rows(patch)?;
                segs.push(VsaSegment::Dense(n));
                rows += n;
            }
            PreparedReference::Audio { .. } => {
                segs.push(VsaSegment::Dense(r.audio_rows()));
                rows += r.audio_rows();
            }
            PreparedReference::Video {
                num_latent_frames,
                latent_height,
                latent_width,
                ..
            } => {
                if r.audio_rows() > 0 {
                    segs.push(VsaSegment::Dense(r.audio_rows()));
                    rows += r.audio_rows();
                }
                let grid = (
                    num_latent_frames / patch[0],
                    latent_height / patch[1],
                    latent_width / patch[2],
                );
                segs.push(VsaSegment::Region(grid));
                rows += r.video_rows(patch)?;
            }
        }
    }
    let target_audio = layout.audio.len;
    segs.push(VsaSegment::Dense(target_audio));
    rows += target_audio;
    segs.push(VsaSegment::Region(layout.token_grid));
    rows += layout.video.len;
    if rows != layout.sequence_length() || layout.audio.start + target_audio != layout.video.start {
        return Err(format!(
            "vsa-h3: reference segments reach {rows} rows of a {}-row layout",
            layout.sequence_length()
        ));
    }
    Ok(segs)
}

/// A PDD checkpoint's `fastvideo_inference.json` (FastH3 Omni): every field
/// the contract needs, read and checked against itself.
fn pdd_contract_from_json(
    v: &serde_json::Value,
) -> std::result::Result<H3InferenceContract, String> {
    let f = |k: &str| v.get(k).and_then(|x| x.as_f64());
    let u = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|n| n as usize);
    let pdd_steps = u("pdd_steps").ok_or("pdd_steps is not an integer")?;
    let step_indices: Vec<usize> = v
        .get("pdd_step_indices")
        .and_then(|x| x.as_array())
        .ok_or("missing pdd_step_indices")?
        .iter()
        .map(|x| {
            x.as_u64()
                .map(|n| n as usize)
                .ok_or("non-integer pdd step index")
        })
        .collect::<std::result::Result<_, _>>()?;
    let forwards = step_indices.len().saturating_sub(1);
    if let Some(n) = u("transformer_forwards") {
        if n != forwards {
            return Err(format!(
                "transformer_forwards {n} for {forwards} PDD blocks"
            ));
        }
    }
    let pdd = fastvideo_models::h3::config::H3PddContract {
        step_indices,
        pdd_steps,
        grid_max_t: f("grid_max_t").unwrap_or(0.999),
    };
    pdd.validate(forwards)?;
    let vsa = f("vsa_sparsity").unwrap_or(0.0);
    let tile = u("vsa_tile_size").unwrap_or(64);
    if ![64, 128].contains(&tile) {
        return Err(format!("vsa_tile_size {tile} (64 or 128 are served)"));
    }
    if let Some(policy) = v.get("vsa_ref_policy").and_then(|x| x.as_str()) {
        if policy != "p2_multi_region" {
            return Err(format!(
                "vsa_ref_policy {policy} (p2_multi_region is served)"
            ));
        }
    }
    Ok(H3InferenceContract {
        dmd_denoising_steps: Vec::new(),
        num_inference_steps: forwards + 1,
        transformer_forwards: forwards,
        video_scheduler_shift: f("video_scheduler_shift")
            .or(f("flow_shift"))
            .unwrap_or(12.0),
        audio_scheduler_shift: f("audio_scheduler_shift")
            .or(f("audio_flow_shift"))
            .unwrap_or(3.0),
        guidance_scale: f("guidance_scale").unwrap_or(1.0),
        vsa_sparsity: vsa,
        vsa_tile_size: tile,
        dense: vsa <= 0.0,
        sigma_source: H3SigmaSource::Pdd,
        explicit_sigmas: Vec::new(),
        fresh_noise: false,
        pdd: Some(pdd),
        vsa_ref_keep_rate: f("vsa_ref_keep_rate"),
    })
}

#[derive(Debug, Clone, Default)]
pub struct H3Timings {
    pub text_s: f64,
    pub refine_s: f64,
    /// Open-H3-Regenerate-2K only: draft decode + fit + VAE encode +
    /// latent upscale + silent-audio encode + initial mix (zero otherwise).
    pub draft_s: f64,
    pub denoise_s: f64,
    pub step_s: Vec<f64>,
    pub audio_decode_s: f64,
    /// The whole video decode through a finished mp4: VAE, RGB8 conversion,
    /// copy down, hand-off to the writer (see the split below) and ffmpeg's
    /// exit. PNG frames are not in it (`write_s`).
    pub video_decode_s: f64,
    /// Part of `video_decode_s`: last frame handed over → ffmpeg exited.
    pub video_encode_s: f64,
    /// VAE compute alone (GPU time), the part comparable with FastVideo's
    /// `video_decoding_stage`.
    pub video_vae_s: f64,
    /// RGB8 packing and the device-to-host copy (off the decode thread).
    pub video_rgb_s: f64,
    /// Writer backpressure: time the drain thread waited in `VideoWriter::push`.
    pub video_push_s: f64,
    /// Time the decode thread waited on the frame hand-off or the final drain.
    pub video_wait_s: f64,
    /// `frame-NNN.png` written after the mp4 (see `rt::writer`).
    pub write_s: f64,
}

#[derive(Debug, Clone)]
pub struct H3Output {
    pub geometry: H3Geometry,
    pub text_tokens: usize,
    pub text_cache: CacheStatus,
    /// `"streamed"`, `"resident-..."`, or `"cache"` when no encoder ran.
    pub text_encoder: &'static str,
    pub sequence_length: usize,
    pub frames: usize,
    pub frame_paths: Vec<String>,
    pub mp4: Option<String>,
    pub wav: PathBuf,
    pub timings: H3Timings,
    /// Peak device memory of each stage (empty without a device).
    pub memory: Vec<PhaseMemory>,
    /// `"resident"` or `"streamed"`.
    pub dit_residency: &'static str,
    /// Block streaming over the denoise (streamed runs).
    pub offload: Option<OffloadStats>,
}

/// The Regen-2K recipe/draft pairing: `Ok(Some(path))` is a regen
/// request, `Ok(None)` any other recipe without a draft, and the two
/// mismatches refuse (a draft is regen conditioning; the regen recipe
/// regenerates a draft, never noise alone).
fn regen_draft_path<'a>(
    recipe: Option<&str>,
    draft_video: Option<&'a Path>,
) -> Result<Option<&'a Path>> {
    match (
        recipe.is_some_and(fastvideo_models::h3::regen::is_regen_recipe),
        draft_video,
    ) {
        (false, None) => Ok(None),
        (false, Some(_)) => Err(msg(
            "h3: a draft video is Open-H3-Regenerate-2K conditioning; it needs the h3-regen-2k recipe",
        )),
        (true, None) => Err(msg(
            "h3 regen: recipe h3-regen-2k regenerates a draft; pass a draft video (121 or 124 frames at 24 fps)",
        )),
        (true, Some(path)) => Ok(Some(path)),
    }
}

/// Oracle injection of one modality's starting rows (`FASTVIDEO_INJECT_DIR`).
/// The reference dumps its packed rows: the target noise alone, or
/// `[condition | target]` when the request has condition rows. The target
/// part replaces `target`; the condition part replaces `cond` only with
/// `FASTVIDEO_INJECT_COND=1`. Returns `(target, cond)`.
fn inject_start_rows(
    name: &str,
    target: Vec<f32>,
    cond: Option<CudaTensor>,
) -> Result<(Vec<f32>, Option<CudaTensor>)> {
    let Some((shape, v)) = crate::rt::inject::load(name)? else {
        return Ok((target, cond));
    };
    let cond_n = cond.as_ref().map_or(0, CudaTensor::numel);
    if v.len() == target.len() {
        return Ok((v, cond));
    }
    if cond_n == 0 || v.len() != cond_n + target.len() {
        return Err(msg(format!(
            "FASTVIDEO_INJECT_DIR: {name}: reference shape {shape:?} ({} values); ours needs {} target (+ {cond_n} condition)",
            v.len(),
            target.len()
        )));
    }
    let tail = v[cond_n..].to_vec();
    let cond = match cond {
        Some(c)
            if fastvideo_models::settings::env_var("FASTVIDEO_INJECT_COND")
                .is_ok_and(|x| x == "1") =>
        {
            crate::rt::log::info(format_args!(
                "inject: {name} condition rows ({cond_n} values) from the reference"
            ));
            Some(CudaTensor::from_vec(v[..cond_n].to_vec(), c.shape.clone())?.to_device()?)
        }
        c => c,
    };
    crate::rt::log::info(format_args!(
        "inject: {name} target rows from the reference"
    ));
    Ok((tail, cond))
}

/// The request's starting noise, from one generator in the reference's order:
/// video `[24, T, H, W]` first (then patchified), audio rows `[2 Na, 32]`
/// second, drawn directly in row layout. Torch's CPU sampler is not
/// reproduced, so a seed names a different (equally valid) sample than it does
/// upstream; parity runs inject the oracle's noise instead.
pub fn seeded_noise(
    cfg: &H3TransformerConfig,
    geometry: &H3Geometry,
    seed: u64,
) -> std::result::Result<(Vec<f32>, Vec<f32>), String> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let shape = [
        cfg.in_channels,
        geometry.latent_frames,
        geometry.latent_height,
        geometry.latent_width,
    ];
    let video: Vec<f32> = (0..shape.iter().product::<usize>())
        .map(|_| rng.sample::<f32, _>(StandardNormal))
        .collect();
    let audio: Vec<f32> = (0..geometry.audio_rows() * cfg.audio_in_channels)
        .map(|_| rng.sample::<f32, _>(StandardNormal))
        .collect();
    Ok((patchify(&video, shape, cfg.patch_size)?, audio))
}

/// One Euler step of `MiniMaxH3Scheduler.step` on device rows, in the
/// reference's order of operations: `x0 = x + sigma_t v`, then
/// `r x + (1 - r) x0`.
pub fn scheduler_step(
    schedule: &H3Schedule,
    step: usize,
    sample: &CudaTensor,
    velocity: &CudaTensor,
) -> Result<CudaTensor> {
    let c = schedule.step_coeffs(step).map_err(msg)?;
    let denoised = CudaTensor::lincomb(&[(1.0, sample), (c.sigma_from_timestep, velocity)])?;
    Ok(CudaTensor::lincomb(&[
        (c.ratio, sample),
        (1.0 - c.ratio, &denoised),
    ])?)
}

/// The generator of step `step`'s fresh noise (video rows first, then audio
/// rows, as the reference draws them from one request generator).
pub fn fresh_noise_rng(seed: u64, step: usize) -> rand::rngs::StdRng {
    rand::rngs::StdRng::seed_from_u64(
        seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (0xF5E5_0000_0000_0000 | step as u64),
    )
}

/// One step of the LongLive-Plug H3 few-step student
/// (`FreshNoiseMiniMaxH3Scheduler.step`): `x0 = x + (1 - t) v`, then
/// `t' x0 + (1 - t') n` with fresh standard-normal `n` from `rng`; the
/// terminal step returns `x0` and draws nothing. Torch's sampler is not
/// reproduced, so a seed names a different (equally valid) sample.
pub fn fresh_noise_step(
    schedule: &H3Schedule,
    step: usize,
    sample: &CudaTensor,
    velocity: &CudaTensor,
    rng: Option<&mut rand::rngs::StdRng>,
) -> Result<CudaTensor> {
    let c = schedule.step_coeffs(step).map_err(msg)?;
    let clean = CudaTensor::lincomb(&[(1.0, sample), (c.sigma_from_timestep, velocity)])?;
    let next = step + 1;
    if next >= schedule.num_steps() {
        return Ok(clean);
    }
    let rng = rng.ok_or_else(|| msg("h3 fresh noise: a non-terminal step needs a generator"))?;
    let t_next = schedule.timesteps[next];
    let noise: Vec<f32> = (0..sample.numel())
        .map(|_| rng.sample::<f32, _>(StandardNormal))
        .collect();
    let noise = CudaTensor::from_vec(noise, sample.shape.clone())?.to_device()?;
    Ok(CudaTensor::lincomb(&[
        (t_next, &clean),
        (1.0 - t_next, &noise),
    ])?)
}

/// The 8-forward ladder. `observe(step, video_rows, audio_rows)` sees the
/// state after each step; the last call holds the clean latent rows.
#[allow(clippy::too_many_arguments)]
pub fn denoise(
    model: &H3Transformer,
    layout: &DeviceLayout,
    text_refined: &CudaTensor,
    video_rows: CudaTensor,
    audio_rows: CudaTensor,
    schedule: &H3JointSchedule,
    seed: u64,
    mode: AttnMode<'_>,
    cond_rows: Option<&CudaTensor>,
    cond_audio_rows: Option<&CudaTensor>,
    observe: &mut dyn FnMut(usize, &CudaTensor, &CudaTensor) -> Result<()>,
) -> Result<(CudaTensor, CudaTensor)> {
    let (mut video, mut audio) = (video_rows, audio_rows);
    // FASTVIDEO_DUMP_DIR: the inputs, each step's velocity and latents, and the
    // first step's block outputs, for a two-run comparison (compare-dumps).
    let dumping = crate::rt::dump::enabled();
    if dumping {
        crate::rt::dump::tensor("text_refined", text_refined)?;
        crate::rt::dump::tensor("video_step00_in", &video)?;
        crate::rt::dump::tensor("audio_step00_in", &audio)?;
        for (tag, s) in [("video", &schedule.video), ("audio", &schedule.audio)] {
            crate::rt::dump::host(&format!("{tag}_sigmas"), &[s.sigmas.len()], &s.sigmas)?;
            crate::rt::dump::host(
                &format!("{tag}_timesteps"),
                &[s.timesteps.len()],
                &s.timesteps,
            )?;
        }
    }
    for step in 0..schedule.num_steps() {
        let mut dump_blocks = |name: &str, x: &CudaTensor| {
            crate::rt::dump::rows_strided(
                &format!("step00_{name}"),
                x,
                crate::rt::dump::BLOCK_ROW_STRIDE,
            )
        };
        let observer: Option<crate::h3::transformer::Observer<'_>> =
            (dumping && step == 0).then_some(&mut dump_blocks as _);
        let (v_video, v_audio) = model.forward(
            step,
            &video,
            &audio,
            text_refined,
            layout,
            mode,
            observer,
            cond_rows,
            cond_audio_rows,
        )?;
        if schedule.fresh_noise {
            let mut rng = (step + 1 < schedule.num_steps()).then(|| fresh_noise_rng(seed, step));
            video = fresh_noise_step(&schedule.video, step, &video, &v_video, rng.as_mut())?;
            audio = fresh_noise_step(&schedule.audio, step, &audio, &v_audio, rng.as_mut())?;
        } else {
            video = scheduler_step(&schedule.video, step, &video, &v_video)?;
            // Regen-2K: the silent audio is clean conditioning, never stepped.
            if !schedule.audio_clean {
                audio = scheduler_step(&schedule.audio, step, &audio, &v_audio)?;
            }
        }
        if dumping {
            crate::rt::dump::tensor(&format!("video_vel_step{:02}", step + 1), &v_video)?;
            crate::rt::dump::tensor(&format!("video_step{:02}", step + 1), &video)?;
            crate::rt::dump::tensor(&format!("audio_vel_step{:02}", step + 1), &v_audio)?;
            crate::rt::dump::tensor(&format!("audio_step{:02}", step + 1), &audio)?;
        }
        observe(step, &video, &audio)?;
    }
    Ok((video, audio))
}

/// `unpatchify_video_tokens` on the device: rows `[T h w, C pt ph pw]`
/// (channel-major features) to `[1, C, T, H, W]`. The reference's 8-D permute
/// is past the device permute's rank limit; with the singleton temporal patch
/// dropped it is rank 6.
pub fn unpatchify_rows(
    rows: &CudaTensor,
    channels: usize,
    grid: (usize, usize, usize),
    patch: [usize; 3],
) -> std::result::Result<CudaTensor, TensorError> {
    let [pt, ph, pw] = patch;
    let (t, h, w) = grid;
    if pt != 1 {
        return Err(TensorError::Message(format!(
            "unpatchify: temporal patch {pt} is not supported (H3 uses 1)"
        )));
    }
    if rows.shape != [t * h * w, channels * ph * pw] {
        return Err(TensorError::Message(format!(
            "unpatchify: rows {:?} for grid {grid:?}, {channels} channels, patch {patch:?}",
            rows.shape
        )));
    }
    rows.reshape(vec![t, h, w, channels, ph, pw])?
        .permute(&[3, 0, 1, 4, 2, 5])?
        .reshape(vec![1, channels, t, h * ph, w * pw])
}

/// Seconds spent in [`H3Pipeline::load`], by component.
#[derive(Debug, Clone, Default)]
pub struct H3LoadTimings {
    /// Zero when the encoder is streamed.
    pub text_encoder_s: f64,
    /// The resident multimodal vision tower (zero when I2V streams).
    pub vision_s: f64,
    pub refiner_s: f64,
    pub dit_s: f64,
    /// The refiner and DiT came from a pre-quantized tree ([`super::dit_tree`]).
    pub dit_from_tree: bool,
    pub video_vae_s: f64,
    pub audio_vae_s: f64,
}

/// A Regen-2K draft after the host half: the plan and the fitted, padded
/// RGB24 frames (`124 x draft_canvas`) the device half encodes.
struct RegenDraftHost {
    plan: fastvideo_models::h3::regen::RegenPlan,
    frames_u8: Vec<u8>,
}

// One per model block, built once; boxing the large variant would only add an
// indirection on the forward path.
#[allow(clippy::large_enum_variant)]
enum VideoDecoder {
    Official(H3VideoDecoder),
    Taeh3(TaeHv),
}

/// VSA runs only with Sol off, a non-dense run, no interleaved condition
/// audio, and a VSA recipe. A zero-sparsity recipe never builds VSA (its DiT
/// is loaded without `to_gate_compress`).
fn uses_vsa(
    sol: H3SolAttnPolicy,
    dense: bool,
    force_dense: bool,
    contract: &H3InferenceContract,
) -> bool {
    sol == H3SolAttnPolicy::Off && !dense && !force_dense && contract.vsa_sparsity > 0.0
}

/// VSA gate tensors load only when the contract is sparse (Spark) or an MLX
/// snapshot actually ships them. Dense Sol-H3 / MiniMax-H3 stay ungated.
fn dit_loads_vsa_gate(contract: &H3InferenceContract, mlx_vsa_capable: Option<bool>) -> bool {
    contract.vsa_sparsity > 0.0 && mlx_vsa_capable.unwrap_or(true)
}

/// What a pre-quantized DiT tree ([`super::dit_tree`]) for this load must
/// have been built from, or `None` when the load has no stored form: a
/// LongLive-Plug or Ref2VA adapter, or process settings that change how
/// linears load (affine, NVFP4, process-wide FP8). Resolves the adapter
/// exactly as the load does, without opening it.
#[allow(clippy::too_many_arguments)]
fn dit_tree_identity(
    root: &Path,
    options: &H3PipelineOptions,
    schedule: &H3JointSchedule,
    cfg: &H3TransformerConfig,
    with_gate: bool,
    settings: &dyn Source,
    quant: &std::result::Result<crate::rt::quant::QuantMode, String>,
    linear_route: Option<&'static str>,
) -> Result<Option<super::dit_tree::Identity>> {
    if crate::rt::affine::bits_from_env().is_some()
        || fastvideo_models::nvfp4::from_settings(settings).is_some()
    {
        return Ok(None);
    }
    // The published NVFP4 DiT is loaded as it is; no stored form.
    if options.nvfp4_dit.is_some()
        || options
            .recipe
            .as_deref()
            .is_some_and(super::nvfp4::is_nvfp4_recipe)
    {
        return Ok(None);
    }
    // Process-wide FASTVIDEO_FP8 or f32 GEMM math on a device: not stored.
    let Some(route) = linear_route else {
        return Ok(None);
    };
    let name = options.recipe.as_deref();
    let spec = if let Some(variant) = name.and_then(FastH3PreviewVariant::from_recipe) {
        let strength =
            preview_lora_strength(std::env::var(FASTH3_LORA_STRENGTH_ENV).ok().as_deref())
                .map_err(msg)?;
        Some(variant.adapter_spec(strength))
    } else if name.is_some_and(is_sol_h3_recipe) {
        if name.is_some_and(sol_h3_forces_ref2va) {
            return Ok(None);
        }
        if name.is_some_and(fastvideo_models::h3::lora::is_sol_h3_spark_recipe) {
            Some(fastvideo_models::h3::spark::spark_adapter_spec())
        } else {
            Some(SolH3AdapterSpec::t2v_i2v())
        }
    } else if name.is_some_and(|r| PlugRecipe::named(r).is_some() || is_pika_recipe(r)) {
        // Branch adapters are not in a pre-quantized tree.
        return Ok(None);
    } else if name.is_some_and(fastvideo_models::h3::regen::is_regen_recipe) {
        // The rank-576 branch + Sharp AdaLN deltas have no stored tree form.
        return Ok(None);
    } else if name.is_some_and(|r| parse_turbo_recipe(r).is_some()) {
        // Turbo LoRAs: merged at load, no pre-quantized tree (yet).
        return Ok(None);
    } else {
        None
    };
    let (adapter, scale) = match spec {
        Some(spec) => {
            // An adapter that cannot be found fails the checkpoint load with
            // its own message; here it only means "no tree".
            let Ok(path) = spec.resolve(root, options.adapter.as_deref()) else {
                return Ok(None);
            };
            (
                Some(super::dit_tree::adapter_entry(root, &path)?),
                spec.scale,
            )
        }
        None => (None, 1.0f32),
    };
    let quant = quant.clone().map_err(msg)?;
    Ok(Some(super::dit_tree::Identity {
        recipe: name.unwrap_or("auto").to_owned(),
        quant: quant.as_str().into(),
        with_gate,
        num_layers: cfg.num_layers,
        num_refiner_layers: cfg.num_refiner_layers,
        hidden_size: cfg.hidden_size,
        timesteps: (0..schedule.num_steps())
            .map(|i| {
                [
                    schedule.video.timesteps[i].to_bits(),
                    schedule.audio.timesteps[i].to_bits(),
                ]
            })
            .collect(),
        keyframe_t: fastvideo_models::h3::packing::KEYFRAME_NOISE_AUG.to_bits(),
        adapter,
        adapter_scale: scale.to_bits(),
        linear_route: route.into(),
    }))
}

/// [`dit_tree_identity`] for `fv-gpucheck quantize-dit`: the identity of
/// loading `root` with `options`, resolved as the load resolves it.
pub fn dit_tree_identity_for(
    root: &Path,
    options: &H3PipelineOptions,
) -> Result<Option<super::dit_tree::Identity>> {
    let contract = resolve_contract(root, options.recipe.as_deref())?;
    let schedule = H3JointSchedule::from_contract(&contract).map_err(msg)?;
    dit_tree_identity(
        root,
        options,
        &schedule,
        &dit_config(root, options)?,
        dit_loads_vsa_gate(&contract, None),
        &Live,
        &crate::rt::quant::QuantMode::from_settings(&Live),
        crate::rt::load_stages::linear_route(),
    )
}

/// The DiT config of a load: `transformer_ref/config.json` for Ref2VA,
/// `transformer/config.json` otherwise ([`transformer_config`]); an MLX
/// snapshot is H3's own config.
fn dit_config(root: &Path, options: &H3PipelineOptions) -> Result<H3TransformerConfig> {
    if options.ref2va {
        return transformer_config(
            &options
                .ref_root
                .as_deref()
                .unwrap_or(root)
                .join("transformer_ref"),
        );
    }
    if super::mlx::find(root).is_some() {
        return Ok(H3TransformerConfig::fasth3_8step());
    }
    transformer_config(&root.join("transformer"))
}

fn resolve_taeh3(explicit: Option<&Path>, settings: &dyn Source) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    // `FASTVIDEO_TAEH3_WEIGHTS`, or a profile's `[techniques.taeh3] weights`.
    let env = settings.var("FASTVIDEO_TAEH3_WEIGHTS").unwrap_or_default();
    if env.is_empty() {
        None
    } else {
        Some(PathBuf::from(env))
    }
}

/// Everything but the text encoder, resident: load once, generate many times.
/// What [`H3Pipeline::parts`] lends a caller-driven sampler.
pub struct H3Parts<'a> {
    pub cfg: &'a H3TransformerConfig,
    pub schedule: &'a H3JointSchedule,
    pub model: &'a H3Transformer,
    /// `None` when the decoders are streamed (loaded per decode).
    pub audio_vae: Option<&'a H3AudioDecoder>,
    /// Where [`load_audio_decoder`] finds the audio VAE when it is streamed.
    pub audio_vae_dir: PathBuf,
    /// Dense attention (no VSA gate).
    pub dense: bool,
}

pub struct H3Pipeline {
    root: PathBuf,
    /// The video VAE this pipeline decodes and encodes with, resolved at load
    /// ([`resolve_video_vae`]).
    vae_source: VideoVaeSource,
    options: H3PipelineOptions,
    cfg: H3TransformerConfig,
    contract: H3InferenceContract,
    /// The technique set this pipeline runs (recipe + profile + env flags).
    techniques: H3Techniques,
    /// `options.dense` before a `dense_attention` technique forced it (the
    /// caller's `--dense` or a dense recipe); [`Self::set_arm`] restores it.
    base_dense: bool,
    schedule: H3JointSchedule,
    refiner: H3TextRefiner,
    model: H3Transformer,
    /// `None` when streamed: loaded for each decode and dropped after it.
    video_vae: Option<VideoDecoder>,
    audio_vae: Option<H3AudioDecoder>,
    residency: Residency,
    /// Resident encoder, if any. `Auto` may release it before a denoise that
    /// needs its memory (see [`keep_auto_encoder`]); later prompts then stream.
    text_encoder: std::sync::Mutex<Option<Box<dyn HiddenStateEncoder + Send>>>,
    /// The encoder choice was `Auto` (resolved at load), so it may be released.
    auto_text_encoder: bool,
    /// The resident vision tower + tokenizer of the multimodal text path
    /// (`None`: FL2VA/Ref2VA stream it per request).
    multimodal: Option<super::text::MultimodalEncoder>,
    /// Stream the multimodal encoder even when [`Self::multimodal`] is
    /// loaded ([`Self::set_i2v_encoder`]; the parity check).
    i2v_stream: bool,
    pub load_timings: H3LoadTimings,
    /// What this pipeline keeps on the device, by ledger category.
    booking: std::sync::Mutex<crate::rt::ledger::Booking>,
    /// VDN-H3: the hybrid transform every block runs (branch attached).
    vdn: Option<fastvideo_models::h3::vdn::VdnTransform>,
    /// Open-H3-Regenerate-2K's resolved non-base files (`h3-regen-2k`
    /// only): the latent upscaler loads from here per request, beside the
    /// LoRA branch and Sharp curve folded in at load.
    regen_weights: Option<fastvideo_models::h3::regen::RegenWeights>,
    /// The VSA fine stage on sparse FP4 tensor cores (`FASTVIDEO_H3_VSA_FP4`,
    /// docs/ports/fasth3-sparse-fp4-attn.md): only for a ModelOpt NVFP4 DiT on
    /// sm_120 (the default there), decided at load.
    vsa_fp4: bool,
    /// `FASTVIDEO_H3_GRAPHS`: the CUDA graphs of the denoise steps, by
    /// request shape (built on first use).
    #[cfg(feature = "cuda")]
    graphs: std::sync::Mutex<Option<super::step_graph::H3Graphs>>,
}

/// `FASTVIDEO_H3_VSA_FP4` (docs/ports/fasth3-sparse-fp4-attn.md): the VSA
/// fine stage on sparse FP4 tensor cores. The default speed tier of the
/// ModelOpt NVFP4 checkpoints (owner decision 2026-10-14): unset, it is on for
/// them where the sm_120 kernel exists and bf16 VSA elsewhere; `0` keeps bf16
/// VSA; `1` insists, so a device without the kernel refuses it. The FastH3
/// Trim's ComfyUI NVFP4 DiT (`comfy_nvfp4`) takes it only on `1` or under
/// its "fastest" recipe (`recipe_fp4`, `trim-8step-nvfp4-fp4attn`, which asks
/// for it as `=1` does: an error without the kernel; owner decision
/// 2026-10-14, measured in docs/perf/h3-nvfp4-tier-options.md); any other DiT
/// ignores it (with a note when it was set). `0` turns it off everywhere.
fn vsa_fp4_choice(modelopt_nvfp4: bool, comfy_nvfp4: bool, recipe_fp4: bool) -> Result<bool> {
    let setting = crate::rt::attn_fp4::setting();
    if setting == Some(false) {
        if recipe_fp4 {
            crate::rt::log::info(format_args!(
                "h3: {}=0 turns off the sparse FP4 VSA the recipe asks for (bf16 VSA)",
                crate::rt::attn_fp4::ENV
            ));
        }
        return Ok(false);
    }
    // The "fastest" Trim recipe insists, as `=1` does.
    let setting = if recipe_fp4 && comfy_nvfp4 {
        Some(true)
    } else {
        setting
    };
    if comfy_nvfp4 && setting.is_none() {
        crate::rt::log::info(format_args!(
            "h3: VSA fine stage on bf16 for the Trim NVFP4 DiT ({}=1 opts into sparse FP4 attention)",
            crate::rt::attn_fp4::ENV
        ));
        return Ok(false);
    }
    if !modelopt_nvfp4 && !comfy_nvfp4 {
        if setting == Some(true) {
            crate::rt::log::info(format_args!(
                "h3: {}=1 ignored: the sparse FP4 VSA tier is for the ModelOpt NVFP4 checkpoints only",
                crate::rt::attn_fp4::ENV
            ));
        }
        return Ok(false);
    }
    #[cfg(feature = "cuda")]
    {
        if !crate::rt::attn_fp4::available() {
            if setting == Some(true) {
                return Err(msg(format!(
                    "h3: {}=1 needs the sm_120 sparse FP4 attention kernel (not available on this device)",
                    crate::rt::attn_fp4::ENV
                )));
            }
            crate::rt::log::info(format_args!(
                "h3: VSA fine stage on bf16 (no sm_120 sparse FP4 attention kernel on this device)"
            ));
            return Ok(false);
        }
        crate::rt::log::info(format_args!(
            "h3: VSA fine stage on sparse FP4 tensor cores ({}={}, P {})",
            crate::rt::attn_fp4::ENV,
            if recipe_fp4 && comfy_nvfp4 {
                "1 by the recipe"
            } else if setting == Some(true) {
                "1"
            } else {
                "unset: NVFP4 default"
            },
            if crate::rt::attn_fp4::p_single() {
                "single-level"
            } else {
                "two-level"
            }
        ));
        Ok(true)
    }
    #[cfg(not(feature = "cuda"))]
    {
        if setting == Some(true) {
            return Err(msg(format!(
                "h3: {}=1 needs a CUDA build",
                crate::rt::attn_fp4::ENV
            )));
        }
        Ok(false)
    }
}

/// Device bytes a denoise needs beside the resident weights for `rows` packed
/// rows: 1 MiB per row (f32 QKVG `[S, 4 x 7168]`, BHSD Q/K/V, the SwiGLU
/// hidden and the VSA gathers are all live around one block) plus 4 GiB of
/// workspace. Conservative on purpose: a 96 GB card with the FP8 encoder,
/// DiT and decoders resident ran out at the first 5 s VSA step with ~27 GiB
/// free. Under bf16 activations (the GPU default) those tensors are half the
/// size: 640 KiB per row, measured at 5 s 1344x768 as ~25 GiB over the live
/// weights (the peak of a run that released the encoder), where the f32 rule
/// asked for 40.9 GiB and released a 22.7 GiB encoder with 40.8 GiB free, so
/// the warm request streamed it (~89 s of text encoding instead of ~0.5 s).
pub fn denoise_reserve_bytes(rows: usize) -> u64 {
    denoise_reserve_bytes_for(rows, crate::rt::tensor::bf16_activations())
}

/// [`denoise_reserve_bytes`] for an explicit activation width
/// ([`fastvideo_models::h3::memory::denoise_reserve_bytes`], which the
/// load-time plan prices with too).
pub fn denoise_reserve_bytes_for(rows: usize, bf16_act: bool) -> u64 {
    fastvideo_models::h3::memory::denoise_reserve_bytes(rows, bf16_act)
}

/// What the DiT placement (`dit_offload = auto`) and the image-to-video
/// tower decide on: the default request's (1344x768, 5 s) resident plan peak,
/// bf16 block linears whatever the DiT's precision, with the VSA gate and the
/// video decoder's linears as loaded.
pub fn dit_placement_need(gate: bool, vae: fastvideo_models::h3::memory::H3VaeLinears) -> u64 {
    let g = H3Geometry::default_16x9(5).expect("the default H3 request is a valid geometry");
    fastvideo_models::h3::memory::plan(
        &g,
        fastvideo_models::h3::memory::H3PlanOptions {
            gate,
            vae,
            ..Default::default()
        },
    )
    .peak()
}

/// The `Auto` text encoder's load-time decision from the memory plan
/// ([`fastvideo_models::h3::memory::auto_text_encoder`]), with the inputs the
/// load knows before anything is on the card: `free` (measured), the DiT
/// placement policy, how the DiT's block linears load (`dit`), the VSA gate,
/// how the video decoder's linears load (`vae`), the planned request (`None`: 1344x768 for 5 s),
/// the activation width, and whether the image-to-video vision tower may
/// load beside the encoder.
///
/// The DiT has priority: when `dit_offload = auto` would keep it resident
/// on this card ([`dit_placement_need`] fits `free`), the encoder (and the
/// tower) must leave that need, since the placement is measured after they
/// load. An NVFP4 DiT is resident whatever is left; a DiT that streams
/// either way is planned streamed.
#[allow(clippy::too_many_arguments)]
pub fn auto_text_encoder_plan(
    free: u64,
    policy: DitOffload,
    dit: fastvideo_models::h3::memory::H3DitWeights,
    gate: bool,
    vae: fastvideo_models::h3::memory::H3VaeLinears,
    request: Option<H3Geometry>,
    bf16_act: bool,
    i2v_tower: bool,
) -> (
    fastvideo_models::h3::memory::AutoTextEncoderInputs,
    fastvideo_models::h3::memory::AutoTextEncoder,
) {
    use fastvideo_models::h3::memory::{
        auto_text_encoder, AutoTextEncoderInputs, H3DitWeights, H3Placement, H3PlanOptions,
    };
    let need = dit_placement_need(gate, vae);
    let (streamed, dit_need) = if dit == H3DitWeights::Nvfp4 {
        (false, None)
    } else {
        let streamed = policy.resolve(need, Some(free)).is_streamed();
        (
            streamed,
            (policy == DitOffload::Auto && !streamed).then_some(need),
        )
    };
    let inputs = AutoTextEncoderInputs {
        free,
        plan: H3PlanOptions {
            placement: if streamed {
                H3Placement::STREAMED
            } else {
                H3Placement::Resident
            },
            gate,
            vae,
            dit,
            ..Default::default()
        },
        request: request.unwrap_or_else(|| {
            H3Geometry::default_16x9(5).expect("the default H3 request is a valid geometry")
        }),
        bf16_act,
        extra: if i2v_tower {
            I2V_VISION_RESERVE_BYTES
        } else {
            0
        },
        dit_need,
    };
    let decision = auto_text_encoder(&inputs);
    (inputs, decision)
}

/// How the DiT's block linears will load, for the plan: the published NVFP4
/// tree, else `FASTVIDEO_H3_QUANT` as the load resolves it (an MLX tree is
/// priced as bf16, the safe side).
fn planned_dit_weights(
    nvfp4: bool,
    mlx: bool,
    quant: &std::result::Result<crate::rt::quant::QuantMode, String>,
) -> Result<fastvideo_models::h3::memory::H3DitWeights> {
    use crate::rt::quant::QuantMode;
    use fastvideo_models::h3::memory::H3DitWeights;
    if nvfp4 {
        return Ok(H3DitWeights::Nvfp4);
    }
    if mlx {
        return Ok(H3DitWeights::Bf16);
    }
    Ok(match quant.clone().map_err(msg)? {
        QuantMode::Off => H3DitWeights::Bf16,
        QuantMode::W8A8 => H3DitWeights::W8a8,
        QuantMode::Mxfp8 => H3DitWeights::Mxfp8,
        QuantMode::Nvfp4 => H3DitWeights::Nvfp4,
    })
}

/// Free device memory plus what the pool has cached but not in use: what a
/// denoise (or the DiT's load) can allocate. `None` without a device.
fn device_available() -> Option<u64> {
    let (free, _) = crate::rt::device::free_memory()?;
    let cached = crate::rt::device::pool_usage().map_or(0, |p| p.reserved.saturating_sub(p.used));
    Some(free + cached)
}

/// [`I2vEncoderChoice::Auto`] when the resident plan does not fit beside the
/// vision tower: keep the tower anyway when the DiT streams whether or not
/// it loads (`policy` resolves to streamed with `free` and with `free` less
/// the tower) and `free` covers the tower plus the streamed plan.
pub fn i2v_tower_beside_streamed_dit(
    policy: DitOffload,
    free: u64,
    resident_need: u64,
    streamed_need: u64,
) -> bool {
    let after = free.saturating_sub(I2V_VISION_RESERVE_BYTES);
    policy.resolve(resident_need, Some(free)).is_streamed()
        && policy.resolve(resident_need, Some(after)).is_streamed()
        && after >= streamed_need
}

/// Whether an `Auto`-resident encoder may stay on the device through a
/// denoise of `rows` packed rows, given the bytes available after the prompt
/// was encoded (free plus pool-cached). Unknown free memory releases it. The
/// load kept the encoder only when the planned request fits beside it, so
/// this releases it only for a larger request (the 1080P tier, a long clip).
pub fn keep_auto_encoder(free_bytes: Option<u64>, rows: usize) -> bool {
    free_bytes.is_some_and(|free| free >= denoise_reserve_bytes(rows))
}

impl H3Pipeline {
    /// The text refiner's and DiT's resident state ([`super::dit_tree`]):
    /// what `fv-gpucheck quantize-dit` stores and compares.
    pub fn export_dit(&self, w: &mut super::dit_tree::TreeWriter) -> Result<()> {
        self.refiner.export(w)?;
        self.model.export(w)?;
        Ok(())
    }

    /// `root` is the FastH3 snapshot (`transformer/`, `vae/`, `audio_vae/`, and
    /// `tokenizer/` + `text_encoder/` unless `options.text_root` says otherwise).
    /// The load's settings are captured when it starts
    /// ([`Self::load_with_settings`]).
    pub fn load(root: &Path, options: H3PipelineOptions) -> Result<Self> {
        Self::load_with_settings(root, options, &Snapshot::capture())
    }

    /// [`Self::load`] with its `FASTVIDEO_*` settings from `settings`, a
    /// snapshot of the readers taken when the load starts
    /// (`docs/adr/0010-settings-layer.md`): the reads take it as a parameter,
    /// and while the load runs this thread's readers serve it to the code the
    /// load calls ([`Snapshot::scope`]).
    ///
    /// The load is four stages (`docs/adr/0017-loader-stages.md`): the plan
    /// ([`H3LoadPlan::new`]: pure, from the options, the snapshot, the
    /// snapshot's configs and the [`DeviceFacts`] measured here), open
    /// ([`H3LoadPlan::open`]: the mappings and their read-ahead), place
    /// ([`H3LoadPlan::place`]: the device) and fuse ([`H3LoadPlan::fuse`]).
    pub fn load_with_settings(
        root: &Path,
        options: H3PipelineOptions,
        settings: &Snapshot,
    ) -> Result<Self> {
        let _load_scope = settings.scope();
        crate::rt::tensor::default_bf16_activations();
        let facts = DeviceFacts::measure();
        let plan = H3LoadPlan::new(
            root,
            options,
            settings,
            fastvideo_models::techniques::settings::active(),
            facts,
        )?;
        // VDN-H3's bf16 default covers every QuantMode read of the stages
        // below (the DiT's and the refiner's linears).
        let _quant_default = plan.quant_default_guard();
        let opened = plan.open()?;
        let placed = plan.place(opened)?;
        plan.fuse(placed)
    }

    /// [`denoise`] through the graph cache ([`super::step_graph::H3Graphs`]).
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn graph_denoise(
        &self,
        key: super::step_graph::GraphKey,
        make: impl FnOnce() -> Result<(DeviceLayout, Option<H3Vsa>)>,
        text_refined: &CudaTensor,
        video_rows: CudaTensor,
        audio_rows: CudaTensor,
        seed: u64,
        observe: &mut dyn FnMut(usize, &CudaTensor, &CudaTensor) -> Result<()>,
    ) -> Result<(CudaTensor, CudaTensor)> {
        let mut slot = self
            .graphs
            .lock()
            .map_err(|_| msg("h3 graphs: lock poisoned"))?;
        if slot.is_none() {
            *slot = Some(super::step_graph::H3Graphs::new()?);
        }
        slot.as_mut().expect("h3 graphs").denoise(
            &self.model,
            key,
            make,
            text_refined,
            video_rows,
            audio_rows,
            &self.schedule,
            seed,
            observe,
        )
    }

    #[cfg(not(feature = "cuda"))]
    #[allow(clippy::too_many_arguments)]
    fn graph_denoise(
        &self,
        _key: super::step_graph::GraphKey,
        _make: impl FnOnce() -> Result<(DeviceLayout, Option<H3Vsa>)>,
        _text_refined: &CudaTensor,
        _video_rows: CudaTensor,
        _audio_rows: CudaTensor,
        _seed: u64,
        _observe: &mut dyn FnMut(usize, &CudaTensor, &CudaTensor) -> Result<()>,
    ) -> Result<(CudaTensor, CudaTensor)> {
        Err(msg("h3 graphs need a CUDA build"))
    }

    /// Replace the text encoder (tests, or an encoder built elsewhere). It is
    /// consulted only on a conditioning-cache miss.
    pub fn with_text_encoder(mut self, encoder: Box<dyn HiddenStateEncoder + Send>) -> Self {
        if !matches!(
            self.options.text_encoder,
            TextEncoderChoice::ResidentBf16
                | TextEncoderChoice::ResidentFp8
                | TextEncoderChoice::Recovered8b
        ) {
            self.options.text_encoder = TextEncoderChoice::ResidentFp8;
        }
        *self.text_encoder.get_mut().expect("h3 text encoder") = Some(encoder);
        self.auto_text_encoder = false;
        self
    }

    /// Where FL2VA / Ref2VA requests encode their multimodal text now:
    /// `Resident` (the vision tower is loaded and not overridden) or `Stream`.
    pub fn i2v_encoder(&self) -> I2vEncoderChoice {
        if self.multimodal.is_some() && !self.i2v_stream {
            I2vEncoderChoice::Resident
        } else {
            I2vEncoderChoice::Stream
        }
    }

    /// Switch the multimodal text path between the resident vision tower and
    /// per-request streaming (same bytes either way; used by the parity
    /// check). `Resident` needs the tower loaded at [`Self::load`].
    pub fn set_i2v_encoder(&mut self, choice: I2vEncoderChoice) -> Result<()> {
        match choice {
            I2vEncoderChoice::Stream => self.i2v_stream = true,
            I2vEncoderChoice::Resident | I2vEncoderChoice::Auto => {
                if self.multimodal.is_none() && choice == I2vEncoderChoice::Resident {
                    return Err(msg(
                        "i2v encoder: the vision tower was not loaded (i2v_encoder resolved to stream at load)",
                    ));
                }
                self.i2v_stream = false;
            }
        }
        Ok(())
    }

    /// `(kind, device bytes)` of the encoder a cache miss will use.
    pub fn text_encoder(&self) -> (&'static str, u64) {
        self.text_encoder
            .lock()
            .expect("h3 text encoder")
            .as_ref()
            .map_or(("streamed", 0), |e| (e.kind(), e.resident_bytes()))
    }

    /// Encode `prompt` with the resident encoder AND by streaming, bypassing
    /// the cache, and return `(rel_l2, cosine)` of resident against streamed.
    /// What matters about a quantized encoder is how far it moves the
    /// conditioning; this is that number for the prompt at hand. `None` when
    /// the encoder is streamed anyway. Costs one streamed encode (~10 s).
    pub fn text_encoder_drift(&self, prompt: &str) -> Result<Option<(f64, f64)>> {
        let guard = self.text_encoder.lock().expect("h3 text encoder");
        let Some(resident) = guard.as_ref() else {
            return Ok(None);
        };
        let text_root = self.options.text_root.as_deref().unwrap_or(&self.root);
        let ours =
            super::text::encode_prompt_with(text_root, prompt, None, Some(resident.as_ref()))?;
        let streamed = super::text::encode_prompt_with(text_root, prompt, None, None)?;
        let (a, b) = (ours.hidden.host_cow()?, streamed.hidden.host_cow()?);
        let (mut err, mut aa, mut bb, mut ab) = (0f64, 0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b.iter()) {
            let (x, y) = (f64::from(*x), f64::from(*y));
            err += (x - y) * (x - y);
            aa += x * x;
            bb += y * y;
            ab += x * y;
        }
        Ok(Some((
            (err / bb.max(1e-300)).sqrt(),
            ab / (aa * bb).sqrt().max(1e-300),
        )))
    }

    /// The resolved technique set (recipe + profile + env flags).
    pub fn techniques(&self) -> &H3Techniques {
        &self.techniques
    }

    /// Switch the loaded pipeline to another technique profile's runtime
    /// choices (one arm of a multi-arm run: `fv-gpucheck h3 gen --arm`),
    /// without reloading anything. `None` is the process's own profile.
    ///
    /// Only what is decided per request may differ: the attention route
    /// (dense / VSA and its schedule / Sol-Attn and its route), FP8
    /// attention and TeaCache. Everything fixed at load (recipe, linear and
    /// activation precision, kernels, residency, decoder, every installed
    /// `FASTVIDEO_*` setting) must equal the process's, or this is an error
    /// and the arm needs its own process.
    pub fn set_arm(
        &mut self,
        profile: Option<&fastvideo_models::techniques::Profile>,
    ) -> Result<()> {
        let active = fastvideo_models::techniques::settings::active();
        let profile = profile.or(active.profile.as_ref());
        if let Some(p) = profile {
            if let (Some(want), Some(have)) = (p.recipe.as_deref(), self.options.recipe.as_deref())
            {
                if want != have {
                    return Err(msg(format!(
                        "arm {}: recipe {want} differs from the loaded {have}",
                        p.name
                    )));
                }
            }
            let settings = p.settings().map_err(msg)?;
            for (k, v, source) in settings.iter() {
                if active.settings.get(k) != Some(v) {
                    return Err(msg(format!(
                        "arm {}: technique '{source}' installs {k}={v}, the loaded process has {:?}; run it in its own process",
                        p.name,
                        active.settings.get(k)
                    )));
                }
            }
            for (k, v, _) in active.settings.iter() {
                if settings.get(k) != Some(v) {
                    return Err(msg(format!(
                        "arm {}: the loaded process installs {k}={v}, the arm does not; run it in its own process",
                        p.name
                    )));
                }
            }
        }
        let techniques = H3Techniques::resolve(
            self.options.recipe.as_deref(),
            &self.contract,
            self.options.ref2va,
            profile,
            &|k| fastvideo_models::techniques::settings::var(k),
        )
        .map_err(msg)?;
        if techniques.taeh3.is_some() != self.techniques.taeh3.is_some() {
            return Err(msg("arm: the video decoder (taeh3) is fixed at load"));
        }
        // `dense` came from the caller, the contract, or a dense_attention
        // technique; only the last one belongs to the arm.
        let was_forced = self.techniques.forces_dense();
        if was_forced && !techniques.forces_dense() && !self.contract.dense {
            self.options.dense = self.base_dense;
        }
        if techniques.forces_dense() {
            self.options.dense = true;
        }
        self.model.disable_teacache();
        if let Some(state) = techniques
            .teacache_state(self.schedule.num_steps())
            .map_err(msg)?
        {
            self.model.enable_teacache(state)?;
        }
        crate::rt::log::info(format_args!(
            "h3 arm {}: {}",
            profile.map_or("(none)", |p| p.name.as_str()),
            techniques.describe()
        ));
        self.techniques = techniques;
        Ok(())
    }

    pub fn options(&self) -> &H3PipelineOptions {
        &self.options
    }

    /// The loaded parts, for a caller that runs its own sampler over this
    /// pipeline's DiT (forward `step` reads row `step` of the AdaLN table of
    /// [`H3Parts::schedule`]).
    pub fn parts(&self) -> H3Parts<'_> {
        H3Parts {
            cfg: &self.cfg,
            schedule: &self.schedule,
            model: &self.model,
            audio_vae: self.audio_vae.as_ref(),
            audio_vae_dir: audio_vae_dir(&self.root, self.options.text_root.as_deref()),
            dense: self.options.dense,
        }
    }

    /// Normalized video latents `[c, t, h, w]` through this pipeline's video
    /// VAE (resident, else loaded for the call), frames `[f, 3, H, W]` in
    /// `[-1, 1]` to `sink` in order. For a caller that runs its own sampler
    /// and wants the released decoder's view of its latents.
    pub fn decode_latents(
        &self,
        latents: &CudaTensor,
        sink: &mut dyn FnMut(usize, &CudaTensor) -> std::result::Result<(), TensorError>,
    ) -> Result<usize> {
        let transient = match self.video_vae {
            Some(_) => None,
            None => Some(load_video_decoder(
                &self.vae_source,
                self.options.taeh3.as_deref(),
            )?),
        };
        let vae = self
            .video_vae
            .as_ref()
            .or(transient.as_ref())
            .expect("video decoder");
        Ok(match vae {
            VideoDecoder::Official(vae) => vae.decode_streaming(latents, sink)?,
            VideoDecoder::Taeh3(tae) => tae.decode_streaming(latents, sink)?.shape[2],
        })
    }

    /// A text-only prompt's conditioning through the refiner: `(refined
    /// rows, token count)`. The encoder as [`Self::generate`] uses it for a
    /// T2AV request (cache, resident, else streamed), without its release of
    /// an `auto` encoder.
    pub fn refined_text(&self, prompt: &str) -> Result<(CudaTensor, usize)> {
        let encoder_slot = self.text_encoder.lock().expect("h3 text encoder");
        let resident_choice = matches!(
            self.options.text_encoder,
            TextEncoderChoice::ResidentBf16
                | TextEncoderChoice::ResidentFp8
                | TextEncoderChoice::Recovered8b
        );
        let resident = match encoder_slot.as_deref() {
            Some(encoder) if resident_choice => Some(encoder as &dyn HiddenStateEncoder),
            _ => None,
        };
        let tokenizer_root = if matches!(self.options.text_encoder, TextEncoderChoice::Recovered8b)
        {
            self.root.as_path()
        } else {
            self.options.text_root.as_deref().unwrap_or(&self.root)
        };
        let streamed = self
            .options
            .text_encoder
            .precision()
            .unwrap_or(crate::llm::WeightPrecision::Native);
        let text = super::text::encode_prompt_with_at(
            tokenizer_root,
            prompt,
            self.options.text_cache.as_deref(),
            resident,
            streamed,
        )?;
        drop(encoder_slot);
        let n = text.ids.len();
        Ok((self.refiner.forward(&text.hidden)?, n))
    }

    /// Where the refiner and DiT blocks live for this pipeline.
    pub fn residency(&self) -> Residency {
        self.residency
    }

    /// Generate one clip into `out_dir`: `frame-NNN.png`, `audio.wav`, and
    /// `output.mp4` with the audio muxed in.
    fn spark_bridge(&self, latents: &CudaTensor) -> Result<Option<CudaTensor>> {
        if !self
            .options
            .recipe
            .as_deref()
            .is_some_and(fastvideo_models::h3::lora::is_sol_h3_spark_recipe)
        {
            return Ok(None);
        }
        match super::spark::SparkBridge::resolve(&self.root).map_err(|e| msg(e.to_string()))? {
            None => {
                crate::rt::log::info(format_args!(
                    "h3 sol-h3-spark: no upscaler ({}) or H3-to-LTX adapter beside {}; H3 decode continues",
                    fastvideo_models::h3::spark::UPSCALER_FILES.join(" | "),
                    self.root.display()
                ));
                Ok(None)
            }
            Some(bridge) => {
                let refined = bridge.forward(latents).map_err(|e| msg(e.to_string()))?;
                if fastvideo_models::settings::env_var_os("FASTVIDEO_LTX2_WEIGHTS").is_none() {
                    crate::rt::log::info(format_args!(
                        "h3 sol-h3-spark: refiner video latent {:?}. Set FASTVIDEO_LTX2_WEIGHTS to run the 3-step LTX refiner. H3 decode continues.",
                        refined.shape
                    ));
                    return Ok(None);
                }
                crate::rt::log::info(format_args!(
                    "h3 sol-h3-spark: refiner video latent {:?}. 3-step LTX refiner follows H3 decode.",
                    refined.shape
                ));
                Ok(Some(refined))
            }
        }
    }

    /// Open-H3-Regenerate-2K, host half: hold the recipe/draft pairing
    /// and decode + fit + pad the draft. `None` for every other recipe
    /// (which must not carry a draft); the regen recipe must carry one —
    /// a noise-only 2K run is not this model. Runs before the text stage
    /// so a bad draft fails before any device work.
    fn prepare_regen_draft(&self, request: &H3Request) -> Result<Option<RegenDraftHost>> {
        use fastvideo_models::h3::regen::{
            check_draft_fps, pad_draft_frames, RegenDraft, DRAFT_PADDED_FRAMES,
        };
        let Some(draft_path) = regen_draft_path(
            self.options.recipe.as_deref(),
            request.draft_video.as_deref(),
        )?
        else {
            return Ok(None);
        };
        if request.first_image.is_some()
            || request.last_image.is_some()
            || !request.references.is_empty()
        {
            return Err(msg(
                "h3 regen: keyframes and references are not carried into the refine; the draft and the prompt are the conditioning",
            ));
        }
        if self.options.ref2va {
            return Err(msg(
                "h3 regen: the refiner runs on the base transformer, not Ref2VA",
            ));
        }
        if resolve_taeh3(self.options.taeh3.as_deref(), &Live).is_some() {
            return Err(msg(
                "h3 regen: the 2K decode is the base VAE; taeh3 is not the released decoder (the release's vae_fast is likewise not implemented)",
            ));
        }
        if self.techniques.sol_policy != H3SolAttnPolicy::Off || self.vdn.is_some() {
            return Err(msg(
                "h3 regen: dense attention only (no Sol-Attn, no VDN, no VSA at 2K)",
            ));
        }
        if self.model.sol_teacache_enabled() {
            return Err(msg(
                "h3 regen: TeaCache would skip refine forwards; the recipe is exactly 3",
            ));
        }
        if self.schedule.num_steps() != 3 || !self.schedule.audio_clean {
            return Err(msg(format!(
                "h3 regen: the loaded schedule is {} forwards (audio_clean {}); the released recipe is 3 explicit-sigma forwards with clean silent audio",
                self.schedule.num_steps(),
                self.schedule.audio_clean
            )));
        }
        if self.regen_weights.is_none() {
            return Err(msg(
                "h3 regen: the pipeline loaded without the Regen-2K weights tree",
            ));
        }
        let (src_w, src_h, fps) = super::media::probe_video(draft_path)?;
        check_draft_fps(fps).map_err(msg)?;
        let plan = RegenDraft::new(&request.prompt, src_w, src_h, request.seed)
            .plan()
            .map_err(msg)?;
        plan.check_request(request.height, request.width, request.num_frames)
            .map_err(msg)?;
        // One frame past the padded count, so an over-long draft is
        // refused by count instead of silently truncated.
        let (raw, dec_w, dec_h, _) =
            super::media::decode_video_rgb(draft_path, DRAFT_PADDED_FRAMES + 1)?;
        if (dec_w, dec_h) != (src_w, src_h) {
            return Err(msg(format!(
                "h3 regen: draft probed {src_w}x{src_h} but decoded {dec_w}x{dec_h}"
            )));
        }
        let frames = raw.len() / (src_w * src_h * 3);
        let fitted = super::media::resize_rgb_frames(
            &raw,
            frames,
            src_h,
            src_w,
            plan.draft_canvas.0,
            plan.draft_canvas.1,
        )?;
        let padded = pad_draft_frames(&fitted, frames, plan.draft_canvas.0, plan.draft_canvas.1)
            .map_err(msg)?;
        crate::rt::log::info(format_args!(
            "h3 regen: draft {} ({src_w}x{src_h}, {frames} frames @ {fps:.3} fps) fitted to {}x{}, regenerating to {}x{} ({} frames delivered, silent; licence: MiniMax H3 Community, territory excludes US/EU/UK/South Korea)",
            draft_path.display(),
            plan.draft_canvas.1,
            plan.draft_canvas.0,
            plan.output_canvas.1,
            plan.output_canvas.0,
            fastvideo_models::h3::regen::OUTPUT_FRAMES,
        ));
        Ok(Some(RegenDraftHost {
            plan,
            frames_u8: padded,
        }))
    }

    /// Open-H3-Regenerate-2K, device half: base-VAE encode the fitted
    /// draft (posterior sampled at the fixed keyframe-encode seed,
    /// normalised), latent-upscale it to the output grid, mix with the
    /// seeded noise rows, and encode silence as the clean audio rows.
    /// Returns `(video_rows, audio_rows)` in packed-row layout. The video
    /// and audio encoders and the upscaler load for this only (the FL2VA /
    /// Ref2VA precedent) and drop before the denoise.
    fn regen_initial_rows(
        &self,
        draft: &RegenDraftHost,
        geometry: &H3Geometry,
        noise_rows: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        use fastvideo_models::h3::regen::{
            mix_initial_rows, silent_audio_samples, DRAFT_PADDED_FRAMES,
        };
        let plan = &draft.plan;
        let weights = self
            .regen_weights
            .as_ref()
            .ok_or_else(|| msg("h3 regen: no Regen-2K weights tree on this pipeline"))?;
        let cfg = &self.cfg;
        let encoder = H3VideoEncoder::load(
            video_vae_config(&self.vae_source.dir)?,
            &self.vae_source.open()?,
        )?
        .with_posterior_sample(super::vae_encoder::KEYFRAME_ENCODE_SEED);
        let z = encoder.encode_rgb_frames(
            &draft.frames_u8,
            DRAFT_PADDED_FRAMES,
            plan.draft_canvas.0,
            plan.draft_canvas.1,
            false,
            plan.seed,
        )?;
        let want_z = vec![
            1,
            cfg.in_channels,
            plan.latent_frames,
            plan.draft_latent.0,
            plan.draft_latent.1,
        ];
        if z.shape != want_z {
            return Err(msg(format!(
                "h3 regen: draft latent {:?}, plan wants {want_z:?}",
                z.shape
            )));
        }
        drop(encoder);
        let upscaler = super::regen::RegenUpscaler::load(weights)?;
        let up = upscaler.forward(&z, plan)?;
        drop((upscaler, z));
        let want_up = vec![
            1,
            cfg.in_channels,
            plan.latent_frames,
            plan.output_latent.0,
            plan.output_latent.1,
        ];
        if up.shape != want_up {
            return Err(msg(format!(
                "h3 regen: upscaled latent {:?}, plan wants {want_up:?}",
                up.shape
            )));
        }
        let up_host = up.host_cow()?.into_owned();
        drop(up);
        let up_rows = patchify(
            &up_host,
            [
                cfg.in_channels,
                plan.latent_frames,
                plan.output_latent.0,
                plan.output_latent.1,
            ],
            cfg.patch_size,
        )
        .map_err(msg)?;
        let video_rows = mix_initial_rows(plan, &up_rows, noise_rows).map_err(msg)?;

        // Encoded silence: the same sample count the release encodes,
        // normalised by the audio encoder, duplicated per channel.
        let audio_cfg = H3AudioVaeConfig::fasth3_8step();
        let audio_map = WeightMap::open(&audio_vae_dir(
            &self.root,
            self.options.text_root.as_deref(),
        ))?;
        let audio_encoder = super::audio_vae::H3AudioEncoder::load(audio_cfg.clone(), &audio_map)?;
        let samples = silent_audio_samples(audio_cfg.sampling_rate);
        let silent = vec![0.0f32; samples * H3_AUDIO_CHANNELS];
        let audio_rows = audio_encoder.encode_stereo_planar(&silent)?;
        drop((audio_encoder, audio_map));
        let want_audio = vec![geometry.audio_rows(), cfg.audio_in_channels];
        if audio_rows.shape != want_audio {
            return Err(msg(format!(
                "h3 regen: silent audio rows {:?}, geometry wants {want_audio:?}",
                audio_rows.shape
            )));
        }
        Ok((video_rows, audio_rows.host_cow()?.into_owned()))
    }

    pub fn generate(&self, request: &H3Request, out_dir: &Path) -> Result<H3Output> {
        self.generate_with_hooks(request, out_dir, Hooks::NONE)
    }

    /// [`Self::generate`] with cancellation and progress (serve E1): a stage
    /// event at text / denoise / audio / video, one per denoise step, one per
    /// decoded chunk; a tripped token stops at the next of those with
    /// [`PipelineError::Cancelled`], after the step caches, the streamed
    /// ring and the pool are handed back.
    pub fn generate_with_hooks(
        &self,
        request: &H3Request,
        out_dir: &Path,
        hooks: Hooks<'_>,
    ) -> Result<H3Output> {
        let out = self.generate_hooked(request, out_dir, hooks);
        if matches!(&out, Err(e) if e.is_cancelled()) {
            self.model.end_denoise();
            self.model.release_offload_device();
            crate::rt::device::trim_pool().map_err(|e| msg(e.to_string()))?;
        }
        out
    }

    fn generate_hooked(
        &self,
        request: &H3Request,
        out_dir: &Path,
        hooks: Hooks<'_>,
    ) -> Result<H3Output> {
        let cfg = &self.cfg;
        let geometry =
            H3Geometry::new(request.height, request.width, request.num_frames).map_err(msg)?;
        if hooks.has_sink()
            && self
                .options
                .recipe
                .as_deref()
                .is_some_and(fastvideo_models::h3::lora::is_sol_h3_spark_recipe)
        {
            return Err(msg(
                "h3: a frame sink is not supported with sol-h3-spark (its LTX refiner writes its own clip)",
            ));
        }
        let mut timings = H3Timings::default();
        let mut memory = MemoryLog::start("h3");
        // Open-H3-Regenerate-2K: validate the recipe/draft pairing and
        // decode + fit + pad the draft on the host before any device work,
        // so a bad draft fails before the text encode. The device half
        // (VAE encode, upscale, mix, silent audio) runs after the text
        // stage, once an `auto` resident encoder has had its release
        // decision for this canvas.
        let draft_timer = Instant::now();
        let regen = self.prepare_regen_draft(request)?;
        if regen.is_some() {
            timings.draft_s = draft_timer.elapsed().as_secs_f64();
            memory.mark("draft_decode")?;
        }

        // --- text: cache, else resident, else ~50 GB streamed one layer at a time ---
        hooks.stage(Stage::Text, 0)?;
        let timer = Instant::now();
        let mut encoder_slot = self.text_encoder.lock().expect("h3 text encoder");
        let resident_choice = matches!(
            self.options.text_encoder,
            TextEncoderChoice::ResidentBf16
                | TextEncoderChoice::ResidentFp8
                | TextEncoderChoice::Recovered8b
        );
        let resident = match encoder_slot.as_deref() {
            Some(encoder) if resident_choice => Some(encoder as &dyn HiddenStateEncoder),
            // An `Auto` encoder released before an earlier denoise: stream.
            None if resident_choice && !self.auto_text_encoder => {
                return Err(msg(format!(
                    "text encoder {:?} was requested but is not loaded",
                    self.options.text_encoder
                )));
            }
            _ => None,
        };
        // Tokenizer always comes from the DiT snapshot (H3 markers). Recovered
        // 8B weights live under text_root and have no tokenizer of their own.
        let (tokenizer_root, encoder_root) =
            if matches!(self.options.text_encoder, TextEncoderChoice::Recovered8b) {
                (
                    self.root.as_path(),
                    self.options.text_root.as_deref().unwrap_or(&self.root),
                )
            } else {
                let r = self.options.text_root.as_deref().unwrap_or(&self.root);
                (r, r)
            };
        let needs_vl = !request.keyframe_anchors().is_empty() || request.is_ref2va();
        let text = if needs_vl {
            if matches!(self.options.text_encoder, TextEncoderChoice::Recovered8b) {
                return Err(msg(
                    "FL2VA/Ref2VA multimodal text needs Qwen3-VL-32B with vision tower; recovered-8b is text-only",
                ));
            }
            let lm = match (self.i2v_stream, self.multimodal.as_ref()) {
                (false, Some(mm)) => encoder_slot
                    .as_deref()
                    .and_then(|e| e.decoder())
                    .map(|decoder| (mm, decoder)),
                _ => None,
            };
            let precision = self
                .options
                .text_encoder
                .precision()
                .unwrap_or(crate::llm::WeightPrecision::Native);
            let abort = || hooks.is_cancelled();
            let text = encode_request_multimodal(
                encoder_root,
                request,
                lm,
                precision,
                &abort,
                self.options.reference_image_resize,
            );
            // A cancel during the (streamed) multimodal stage stops it
            // between layers; report it as the cancel it is.
            hooks.check()?;
            text?
        } else if matches!(self.options.text_encoder, TextEncoderChoice::Recovered8b) {
            super::text::encode_prompt_recovered(
                tokenizer_root,
                encoder_root,
                &request.prompt,
                self.options.text_cache.as_deref(),
                resident,
            )?
        } else {
            // Without a resident encoder, stream at the numbers the resolved
            // choice stands for: after `auto` released its resident FP8
            // encoder, later prompts still get FP8 conditioning, so a
            // prompt's output does not depend on what the process ran first.
            let streamed = self
                .options
                .text_encoder
                .precision()
                .unwrap_or(crate::llm::WeightPrecision::Native);
            super::text::encode_prompt_with_at(
                tokenizer_root,
                &request.prompt,
                self.options.text_cache.as_deref(),
                resident,
                streamed,
            )?
        };
        timings.text_s = timer.elapsed().as_secs_f64();
        // Auto kept the encoder resident for the planned request size. The
        // conditioning is encoded (and cached) now; release the encoder when
        // a larger request's denoise needs its memory (the safety net).
        let rows = text.ids.len() + geometry.video_rows() + geometry.audio_rows();
        if self.auto_text_encoder && encoder_slot.is_some() {
            let free = device_available();
            if !keep_auto_encoder(free, rows) {
                let released = encoder_slot.take().map_or(0, |e| e.resident_bytes());
                self.booking
                    .lock()
                    .expect("h3 booking")
                    .release(crate::rt::ledger::TEXT_ENCODER);
                crate::rt::log::info(format_args!(
                    "h3 text encoder: auto released the resident encoder ({:.1} GiB) before the denoise ({rows} rows need {:.1} GiB, {:.1} GiB free incl. pool-cached); later prompts stream at the same numbers",
                    released as f64 / f64::from(1u32 << 30),
                    denoise_reserve_bytes(rows) as f64 / f64::from(1u32 << 30),
                    free.unwrap_or(0) as f64 / f64::from(1u32 << 30),
                ));
            }
        }
        drop(encoder_slot);
        let mut text = text;
        // FASTVIDEO_DUMP_DIR: ours before any injection (the text-encoder
        // parity); FASTVIDEO_INJECT_DIR: then the reference's Qwen hidden
        // states in place of ours (same tokenizer, so the same row count), so
        // a parity run measures the DiT and not the text-encoder precision.
        crate::rt::dump::tensor("text_hidden", &text.hidden)?;
        if crate::rt::inject::text_enabled() {
            match crate::rt::inject::load("text_hidden")? {
                Some((_, v)) if v.len() == text.hidden.numel() => {
                    let shape = text.hidden.shape.clone();
                    text.hidden = CudaTensor::from_vec(v, shape)?.to_device()?;
                }
                Some((shape, _)) => crate::rt::log::info(format_args!(
                    "inject: text_hidden {shape:?} does not fit ours {:?} (a different token count); ours kept",
                    text.hidden.shape
                )),
                None => {}
            }
        }
        memory.mark("text")?;
        let timer = Instant::now();
        let text_refined = self.refiner.forward(&text.hidden)?;
        timings.refine_s = timer.elapsed().as_secs_f64();
        memory.mark("refine")?;

        // --- DiT --------------------------------------------------------------------
        if request.is_ref2va() && !self.options.ref2va {
            return Err(msg(
                "Ref2VA request needs H3PipelineOptions.ref2va (load transformer_ref/)",
            ));
        }
        if !request.is_ref2va() && self.options.ref2va {
            return Err(msg(
                "transformer_ref/ was loaded but the request has no references",
            ));
        }
        if request.is_ref2va() && (request.first_image.is_some() || request.last_image.is_some()) {
            return Err(msg(
                "Ref2VA and FL2VA keyframes cannot be combined in one request",
            ));
        }
        if request.is_ref2va() {
            validate_references(&request.references).map_err(msg)?;
        }

        let anchors = request.keyframe_anchors();
        // VSA-H3 segments of a Ref2VA layout (FastVideo
        // `_h3_vsa_ref2va_segments`), for a contract with a reference keep
        // rate: every reference video a region of its own.
        let mut ref_segments: Option<Vec<super::vsa::VsaSegment>> = None;
        let (mut layout, cond_rows, cond_audio_rows) = if request.is_ref2va() {
            let encoded = encode_ref2va_conditions(
                &self.vae_source,
                &audio_vae_dir(&self.root, self.options.text_root.as_deref()),
                cfg,
                &geometry,
                &request.references,
                request.seed,
                self.options.reference_image_resize,
            )?;
            let layout = H3PackedLayout::with_references(
                text.ids.len(),
                (
                    geometry.latent_frames,
                    geometry.latent_height,
                    geometry.latent_width,
                ),
                geometry.audio_latents,
                cfg.patch_size,
                &encoded.prepared,
            )
            .map_err(msg)?;
            ref_segments =
                Some(ref2va_vsa_segments(&layout, &encoded.prepared, cfg.patch_size).map_err(msg)?);
            (layout, Some(encoded.video_rows), encoded.audio_rows)
        } else if anchors.is_empty() {
            (
                H3PackedLayout::from_geometry(&geometry, text.ids.len()).map_err(msg)?,
                None,
                None,
            )
        } else {
            let layout =
                H3PackedLayout::from_geometry_with_keyframes(&geometry, text.ids.len(), &anchors)
                    .map_err(msg)?;
            let rows = encode_fl2va_cond_rows(&self.vae_source, cfg, &geometry, request, &anchors)?;
            (layout, Some(rows), None)
        };
        if !text.token_tags.is_empty() {
            layout.set_text_token_tags(&text.token_tags).map_err(msg)?;
        }
        let sequence_length = layout.sequence_length();
        // The segment plan (FastH3 Omni: tile 128, reference-video regions)
        // tiles any packing; the contiguous plan cannot tile interleaved
        // Ref2VA condition audio.
        let segment_plan =
            self.contract.vsa_ref_keep_rate.is_some() || self.contract.vsa_tile_size != 64;
        let force_dense = layout.num_condition_audio_rows > 0 && !segment_plan;
        let sol_kind = self.techniques.sol_policy;
        // A Sol route with `dense_backend = "vsa"` runs its dense calls on VSA.
        let sol_dense_vsa = self.techniques.sol().is_some_and(|s| s.dense_vsa)
            && !self.options.dense
            && !force_dense
            && self.contract.vsa_sparsity > 0.0;
        let vsa_cfg = if !sol_dense_vsa
            && !uses_vsa(sol_kind, self.options.dense, force_dense, &self.contract)
        {
            if force_dense && !self.options.dense && sol_kind == H3SolAttnPolicy::Off {
                crate::rt::log::info(format_args!(
                    "h3 ref2va: dense attention (interleaved condition audio)"
                ));
            }
            None
        } else {
            // FASTVIDEO_VSA_SPARSITY overrides the profile's, which overrides
            // the recipe's (the oracle's control: 0 keeps every tile,
            // removing the top-k selection while keeping the gated
            // compression branch, as FastVideo's `--vsa-sparsity 0`).
            let sparsity = self.techniques.vsa_sparsity(&self.contract).map_err(msg)?;
            Some(super::vsa::H3VsaConfig {
                sparsity,
                group: self.techniques.vsa_group,
                tile_size: self.contract.vsa_tile_size,
            })
        };
        let make_vsa = |layout: &H3PackedLayout| -> Result<Option<H3Vsa>> {
            let Some(vsa_cfg) = vsa_cfg else {
                return Ok(None);
            };
            let base = if segment_plan {
                // Upstream: reference regions only with a keep rate and
                // references; otherwise `[text, cond, audio, video]`.
                let segments = match (&ref_segments, self.contract.vsa_ref_keep_rate) {
                    (Some(segs), Some(_)) => segs.clone(),
                    _ => single_region_vsa_segments(layout)?,
                };
                H3Vsa::with_segments(
                    &segments,
                    cfg.num_attention_heads,
                    cfg.attention_head_dim,
                    vsa_cfg,
                    self.contract.vsa_ref_keep_rate,
                )?
            } else {
                H3Vsa::new(
                    layout,
                    cfg.num_attention_heads,
                    cfg.attention_head_dim,
                    vsa_cfg,
                )?
            };
            Ok(Some(
                base.with_schedule(vsa_cfg.sparsity, self.techniques.vsa_schedule.clone())
                    .with_fp8(self.techniques.fp8_attention.vsa)
                    .with_fp4(self.vsa_fp4),
            ))
        };
        let vsa = make_vsa(&layout)?;
        let layout = DeviceLayout::new(cfg, layout)?;
        let sol_policy = match &self.techniques.attention {
            H3Attention::Auto | H3Attention::Dense => None,
            H3Attention::Sol(technique) => {
                let kind = sol_kind;
                let policy = H3SolPolicy::from_technique(technique, &layout)?;
                crate::rt::log::info(format_args!(
                    "{}",
                    fastvideo_models::h3::sol::describe_sink(
                        kind,
                        &fastvideo_models::h3::sol::H3SolSinkSpec {
                            sink: policy.sink,
                            plan: None,
                        }
                    )
                ));
                Some(policy)
            }
        };
        let vdn_plan = match &self.vdn {
            Some(t) => Some(super::vdn::VdnPlan::new(&layout.layout, t)?),
            None => None,
        };
        let mode = if let Some(plan) = vdn_plan.as_ref() {
            AttnMode::Vdn(plan)
        } else if let Some(ref policy) = sol_policy {
            match vsa.as_ref() {
                Some(vsa) if sol_dense_vsa => AttnMode::SolVsa { policy, vsa },
                _ => AttnMode::Sol(policy),
            }
        } else {
            vsa.as_ref().map_or(AttnMode::Dense, AttnMode::Vsa)
        };
        let (mut video_noise, mut audio_noise) =
            seeded_noise(cfg, &geometry, request.seed).map_err(msg)?;
        // Open-H3-Regenerate-2K: the starting video rows are the initial
        // mix `(1 - sigma0) * upscaled draft + sigma0 * noise` and the
        // audio rows are encoded silence (clean conditioning, never
        // stepped; the schedule's `audio_clean`). The encoders and the
        // upscaler load for this only and are dropped before the denoise.
        if let Some(draft) = &regen {
            let timer = Instant::now();
            let (mixed, silent) = self.regen_initial_rows(draft, &geometry, &video_noise)?;
            video_noise = mixed;
            audio_noise = silent;
            timings.draft_s += timer.elapsed().as_secs_f64();
            crate::rt::device::trim_pool().map_err(|e| msg(e.to_string()))?;
            memory.mark("draft")?;
        }
        // FastH3 Omni (`scale_pdd_initial_noise`): the target rows start at
        // the first node's noise level, `float(node_sigmas[0]) * eps` (0.999),
        // as the PDD students were trained; condition rows are untouched.
        if let Some((v, a)) = H3JointSchedule::pdd_plans(&self.contract).map_err(msg)? {
            let (sv, sa) = (v.initial_noise_scale(), a.initial_noise_scale());
            video_noise.iter_mut().for_each(|x| *x *= sv);
            audio_noise.iter_mut().for_each(|x| *x *= sa);
        }
        // FASTVIDEO_INJECT_DIR: the reference's packed starting rows (torch's
        // draws, patchified by the reference), in place of our seeded noise.
        // With condition rows (FL2VA / Ref2VA) the reference's rows are
        // `[condition | target]`; only the target part is injected unless
        // FASTVIDEO_INJECT_COND=1, which also takes its condition rows (the
        // control that isolates the DiT from our reference encode).
        let (cond_rows, cond_audio_rows) = {
            let (v, c) = inject_start_rows("video_step00_in", video_noise, cond_rows)?;
            video_noise = v;
            let (a, ca) = inject_start_rows("audio_step00_in", audio_noise, cond_audio_rows)?;
            audio_noise = a;
            (c, ca)
        };
        let video_rows = CudaTensor::from_vec(
            video_noise,
            vec![geometry.video_rows(), cfg.video_patch_dim()],
        )?
        .to_device()?;
        let audio_rows = CudaTensor::from_vec(
            audio_noise,
            vec![geometry.audio_rows(), cfg.audio_in_channels],
        )?
        .to_device()?;

        let steps = self.schedule.num_steps();
        hooks.stage(Stage::Denoise, steps)?;
        let timer = Instant::now();
        // Lazy CUDA events per step (FASTVIDEO_H3_STEP_SYNC=1 / a GPU trace:
        // a synchronize per step), docs/perf/h3-denoise-graphs.md.
        let mut clock = super::step_graph::StepClock::start(steps)?;
        // fp8_attention (opt-in): dense calls of this denoise on the FP8 kernel;
        // the refiner above and the decoders below stay bf16.
        crate::rt::attn_fp8::set_ops(self.techniques.fp8_attention.dense, false);
        let mut observe = |step: usize, _: &CudaTensor, _: &CudaTensor| -> Result<()> {
            clock.step_queued(step)?;
            // Lazy clock: the step is queued, not finished; the host runs
            // at most a block or two ahead of the device.
            hooks.step(Stage::Denoise, step + 1, steps, None)
        };
        // FASTVIDEO_H3_GRAPHS=1 (opt-in): CUDA graphs of the steps, for a
        // plain T2V request on a resident DiT (docs/perf/h3-denoise-graphs.md).
        let graph_key = if super::step_graph::graphs_enabled() {
            let why_not = if !cfg!(feature = "cuda") {
                Some("no CUDA build")
            } else if vdn_plan.is_some() || sol_policy.is_some() {
                Some("a VDN or Sol-Attn route")
            } else if cond_rows.is_some() || cond_audio_rows.is_some() {
                Some("condition rows (FL2VA / Ref2VA)")
            } else if self.schedule.fresh_noise {
                Some("a fresh-noise schedule")
            } else if self.residency.is_streamed() {
                Some("a streamed DiT")
            } else if self.model.sol_teacache_enabled() {
                Some("TeaCache")
            } else if crate::rt::dump::enabled() {
                Some("FASTVIDEO_DUMP_DIR")
            } else {
                None
            };
            match why_not {
                Some(why) => {
                    crate::rt::log::info(format_args!("h3 graphs: off for this request ({why})"));
                    None
                }
                None => Some(super::step_graph::GraphKey {
                    layout: layout.layout.clone(),
                    vsa: vsa_cfg.map(|c| super::step_graph::VsaKey {
                        sparsity_bits: c.sparsity.to_bits(),
                        schedule: self.techniques.vsa_schedule.clone(),
                        fp8: self.techniques.fp8_attention.vsa,
                        fp4: self.vsa_fp4,
                        group: c.group,
                        tile_size: c.tile_size,
                    }),
                    fp8_dense: self.techniques.fp8_attention.dense,
                }),
            }
        } else {
            None
        };
        let denoised = match graph_key {
            Some(key) => self.graph_denoise(
                key,
                || {
                    Ok((
                        DeviceLayout::new(cfg, layout.layout.clone())?,
                        make_vsa(&layout.layout)?,
                    ))
                },
                &text_refined,
                video_rows,
                audio_rows,
                request.seed,
                &mut observe,
            ),
            None => denoise(
                &self.model,
                &layout,
                &text_refined,
                video_rows,
                audio_rows,
                &self.schedule,
                request.seed,
                mode,
                cond_rows.as_ref(),
                cond_audio_rows.as_ref(),
                &mut observe,
            ),
        };
        drop(observe);
        crate::rt::attn_fp8::set_ops(false, false);
        let (video_rows, audio_rows) = denoised?;
        timings.step_s = clock.finish()?;
        timings.denoise_s = timer.elapsed().as_secs_f64();
        // TeaCache rows and the step's AdaLN rows go with the denoise.
        self.model.end_denoise();
        drop((
            vsa,
            sol_policy,
            layout,
            text_refined,
            cond_rows,
            cond_audio_rows,
        ));
        let offload = self
            .residency
            .is_streamed()
            .then(|| self.model.report_offload("denoise"));
        // Streamed: the ring's slots go back before the decoders load.
        self.model.release_offload_device();
        crate::rt::device::trim_pool().map_err(|e| msg(e.to_string()))?;
        memory.mark("denoise")?;

        // --- audio first: the WAV must exist before the muxer starts -------------------
        hooks.stage(Stage::AudioDecode, 0)?;
        let timer = Instant::now();
        let mut transient_booking = crate::rt::ledger::Booking::default();
        // Regen-2K delivers silent video: the audio rows were encoded
        // silence conditioning and are never decoded or muxed. A silent
        // WAV still lands beside the frames (the output shape every H3
        // caller reads), at the audio VAE's rate.
        let (wave, sample_rate) = if regen.is_some() {
            let rate = H3AudioVaeConfig::fasth3_8step().sampling_rate;
            (
                vec![0.0f32; geometry.audio_samples() * H3_AUDIO_CHANNELS],
                rate as u32,
            )
        } else {
            let transient_audio = match self.audio_vae {
                Some(_) => None,
                None => Some(transient_booking.track(
                    crate::rt::ledger::AUDIO_VAE,
                    || {
                        load_audio_decoder(&audio_vae_dir(
                            &self.root,
                            self.options.text_root.as_deref(),
                        ))
                    },
                    |_| None,
                )?),
            };
            let audio_vae = self
                .audio_vae
                .as_ref()
                .or(transient_audio.as_ref())
                .expect("audio decoder");
            let sample_rate = audio_vae.config().sampling_rate as u32;
            let wave = audio_vae
                .decode_rows(&audio_rows, H3_AUDIO_CHANNELS)?
                .host_cow()?
                .into_owned();
            drop(transient_audio);
            transient_booking.release(crate::rt::ledger::AUDIO_VAE);
            (wave, sample_rate)
        };
        let wav = out_dir.join("audio.wav");
        let interleaved = interleave_audio(&wave, H3_AUDIO_CHANNELS)?;
        write_wav(&wav, &interleaved, H3_AUDIO_CHANNELS as u16, sample_rate)?;
        timings.audio_decode_s = timer.elapsed().as_secs_f64();
        if regen.is_none() {
            hooks.audio(&crate::sink::AudioPcm {
                sample_rate,
                channels: H3_AUDIO_CHANNELS,
                samples: &interleaved,
            })?;
        }
        drop(interleaved);
        crate::rt::device::trim_pool().map_err(|e| msg(e.to_string()))?;
        memory.mark("audio_decode")?;

        // --- video: chunks go to the writer as they decode -------------------------------
        let latents = unpatchify_rows(
            &video_rows,
            cfg.in_channels,
            geometry.token_grid,
            cfg.patch_size,
        )?;
        let refined_video = self.spark_bridge(&latents)?;
        hooks.stage(Stage::VideoDecode, 0)?;
        let timer = Instant::now();
        let transient_video = match self.video_vae {
            Some(_) => None,
            None => {
                let timer = Instant::now();
                let vae = transient_booking.track(
                    crate::rt::ledger::VAE,
                    || load_video_decoder(&self.vae_source, self.options.taeh3.as_deref()),
                    |_| None,
                )?;
                crate::rt::log::info(format_args!(
                    "h3 video vae: resident for the decode ({:.1}s load)",
                    timer.elapsed().as_secs_f64()
                ));
                Some(vae)
            }
        };
        let video_vae = self
            .video_vae
            .as_ref()
            .or(transient_video.as_ref())
            .expect("video decoder");
        // With a frame sink (serve E2) the same writer taps its frames to it
        // and writes no PNGs. Regen-2K muxes no audio track (silent).
        let writer = hooks.open_writer(
            out_dir,
            H3_FPS as f64,
            request.mp4,
            regen.is_none().then_some(wav.as_path()),
        )?;
        // Frames delivered: the geometry's, except Regen-2K cuts the
        // padded tail (124 decoded, 121 delivered).
        let deliver = if regen.is_some() {
            fastvideo_models::h3::regen::OUTPUT_FRAMES
        } else {
            geometry.num_frames
        };
        // Chunks go to the writer through a drain thread, so the decode
        // never waits on a copy down or on PNG / mp4 encoding.
        let mut drain = FrameDrain::new(writer)?;
        // The sink speaks TensorError; carry the writer's own error out beside it.
        let mut writer_error: Option<PipelineError> = None;
        let mut delivered = 0usize;
        let mut sink = |offset: usize, frames: &CudaTensor| {
            if offset >= deliver {
                return Ok(());
            }
            let keep = frames.shape[0].min(deliver - offset);
            let chunk;
            let frames = if keep < frames.shape[0] {
                chunk = frames.narrow(0, 0, keep)?;
                &chunk
            } else {
                frames
            };
            delivered = offset + keep;
            drain
                .push(offset, frames)
                .and_then(|()| hooks.frames(delivered))
                .map_err(|e| {
                    let text = e.to_string();
                    writer_error = Some(e);
                    TensorError::Message(text)
                })
        };
        // FASTVIDEO_GPU_TRACE_DECODE=1: CUPTI trace of this decode (kernel
        // time by category, GPU idle); a no-op otherwise.
        crate::rt::gpu_trace::window_begin("h3/decode");
        let decoded = match video_vae {
            VideoDecoder::Official(vae) => vae.decode_streaming(&latents, &mut sink),
            VideoDecoder::Taeh3(tae) => tae
                .decode_streaming(&latents, &mut sink)
                .map(|v| v.shape[2]),
        };
        let frames = match (decoded, writer_error) {
            (_, Some(e)) => return Err(e),
            (r, None) => r?,
        };
        if frames != geometry.num_frames {
            return Err(msg(format!(
                "h3 video decode emitted {frames} frames, geometry wants {}",
                geometry.num_frames
            )));
        }
        if delivered != deliver {
            return Err(msg(format!(
                "h3 video decode delivered {delivered} frames, the request wants {deliver}"
            )));
        }
        let (mut writer, split) = drain.finish()?;
        if crate::rt::gpu_trace::decode_enabled() {
            crate::rt::device::synchronize().map_err(|e| msg(e.to_string()))?;
            crate::rt::gpu_trace::window_end(timer.elapsed().as_secs_f64());
        }
        let tail = Instant::now();
        let mp4 = writer.finish_video()?;
        if let Some(sent) = hooks.finish_sink()? {
            if sent != deliver {
                return Err(msg(format!(
                    "h3: frame sink got {sent} of {deliver} frames"
                )));
            }
        }
        timings.video_encode_s = tail.elapsed().as_secs_f64();
        timings.video_decode_s = timer.elapsed().as_secs_f64();
        timings.video_vae_s = split.vae_s;
        timings.video_rgb_s = split.rgb_s;
        timings.video_push_s = split.push_s;
        timings.video_wait_s = split.wait_s;
        crate::rt::log::info(format_args!(
            "h3 video decode + mp4 {:.2}s: vae {:.2}s, rgb+copy {:.2}s, writer push {:.2}s, decode waited {:.2}s, mp4 tail {:.2}s",
            timings.video_decode_s, split.vae_s, split.rgb_s, split.push_s, split.wait_s, timings.video_encode_s
        ));
        drop(transient_video);
        drop(transient_booking);
        crate::rt::device::trim_pool().map_err(|e| msg(e.to_string()))?;
        memory.mark("video_decode")?;
        let timer = Instant::now();
        let (frame_paths, _) = writer.finish()?;
        timings.write_s = timer.elapsed().as_secs_f64();
        if super::vae::ab_requested() {
            self.vae_ab_redecode(&latents, out_dir, frames, split.vae_s)?;
        }
        if let Some(video) = refined_video {
            let refined = refine_spark(request, &video, &wave, sample_rate, out_dir)?;
            crate::rt::log::info(format_args!(
                "h3 sol-h3-spark: refined {} ({} frames)",
                refined.mp4.as_deref().unwrap_or(refined.wav.as_str()),
                refined.frames.len()
            ));
        }

        Ok(H3Output {
            geometry,
            text_tokens: text.ids.len(),
            text_cache: text.cache,
            text_encoder: text.encoder,
            sequence_length,
            frames: deliver,
            frame_paths,
            mp4,
            wav,
            timings,
            memory: memory.phases,
            dit_residency: self.residency.as_str(),
            offload,
        })
    }
}

/// The official ViT video decoder, or TAEH3 when one is configured.
fn load_video_decoder(vae: &VideoVaeSource, taeh3: Option<&Path>) -> Result<VideoDecoder> {
    load_video_decoder_from(vae, taeh3, None)
}

/// [`load_video_decoder`] reading `vae/` through `opened` when the caller
/// already opened it (and queued its read-ahead).
fn load_video_decoder_from(
    vae: &VideoVaeSource,
    taeh3: Option<&Path>,
    opened: Option<WeightMap>,
) -> Result<VideoDecoder> {
    Ok(match resolve_taeh3(taeh3, &Live) {
        Some(path) => {
            let tae = TaeHv::load_from_path(&path, TaeArch::H3)
                .map_err(|e| msg(format!("FASTVIDEO_TAEH3_WEIGHTS={}: {e}", path.display())))?;
            crate::rt::log::info(format_args!("h3 vae=taeh3 ({})", path.display()));
            VideoDecoder::Taeh3(tae)
        }
        None => VideoDecoder::Official(H3VideoDecoder::load_choice(
            video_vae_config(&vae.dir)?,
            &match opened {
                Some(m) => m,
                None => vae.open()?,
            },
            vae.nvfp4(),
        )?),
    })
}

/// `dir` is the `audio_vae/` directory ([`audio_vae_dir`]).
/// H3's audio VAE decoder from `dir`.
pub fn load_audio_decoder(dir: &Path) -> Result<H3AudioDecoder> {
    load_audio_decoder_from(dir, None)
}

fn load_audio_decoder_from(dir: &Path, opened: Option<WeightMap>) -> Result<H3AudioDecoder> {
    Ok(H3AudioDecoder::load(
        H3AudioVaeConfig::fasth3_8step(),
        &match opened {
            Some(m) => m,
            None => WeightMap::open(dir)?,
        },
    )?)
}

/// The `audio_vae/` a snapshot decodes with: its own, else the one beside the
/// text encoder (`text_root`, the `h3-base` tree). FastH3 Trim's audio VAE is
/// byte-identical to H3's (`audio_vae/diffusion_pytorch_model.safetensors`
/// SHA-256 52c59e67...), so its weights tree does not carry a copy
/// (docs/ports/h3-trim.md).
impl H3Pipeline {
    /// `FASTVIDEO_H3_VAE_AB=1` ([`super::vae::AB_ENV`], measurement only):
    /// the clip's latents decoded again with the bf16 block linears into
    /// `<out_dir>/vae-bf16/` (PNG frames), after the MXFP8 decode, so both
    /// decodes see identical latents. A resident official decoder that ran
    /// MXFP8 only; anything else says so and skips.
    fn vae_ab_redecode(
        &self,
        latents: &CudaTensor,
        out_dir: &Path,
        frames: usize,
        mxfp8_vae_s: f64,
    ) -> Result<()> {
        let vae = match self.video_vae.as_ref() {
            Some(VideoDecoder::Official(vae)) if vae.mxfp8_active() => vae,
            _ => {
                crate::rt::log::info(format_args!(
                    "h3 vae a/b: skipped (needs a resident official decoder running MXFP8)"
                ));
                return Ok(());
            }
        };
        let dir = out_dir.join("vae-bf16");
        std::fs::create_dir_all(&dir).map_err(|e| msg(format!("{}: {e}", dir.display())))?;
        let writer = crate::rt::writer::VideoWriter::spawn_with_audio(
            &dir,
            crate::sink::mp4_fps(H3_FPS as f64),
            false,
            None,
        )?;
        let mut drain = FrameDrain::new(writer)?;
        let mut writer_error: Option<PipelineError> = None;
        let mut sink = |offset: usize, chunk: &CudaTensor| {
            drain.push(offset, chunk).map_err(|e| {
                let text = e.to_string();
                writer_error = Some(e);
                TensorError::Message(text)
            })
        };
        let decoded = super::vae::with_bf16_linears(|| vae.decode_streaming(latents, &mut sink));
        let emitted = match (decoded, writer_error) {
            (_, Some(e)) => return Err(e),
            (r, None) => r?,
        };
        let (mut writer, split) = drain.finish()?;
        writer.finish()?;
        crate::rt::device::trim_pool().map_err(|e| msg(e.to_string()))?;
        if emitted != frames {
            return Err(msg(format!(
                "h3 vae a/b: bf16 re-decode emitted {emitted} frames, the clip has {frames}"
            )));
        }
        crate::rt::log::info(format_args!(
            "h3 vae a/b: video vae mxfp8 {mxfp8_vae_s:.3}s, bf16 {:.3}s ({} frames to {})",
            split.vae_s,
            emitted,
            dir.display()
        ));
        Ok(())
    }
}

pub fn audio_vae_dir(root: &Path, text_root: Option<&Path>) -> PathBuf {
    let own = root.join("audio_vae");
    if own.is_dir() {
        return own;
    }
    match text_root.map(|t| t.join("audio_vae")) {
        Some(shared) if shared.is_dir() => shared,
        _ => own,
    }
}

/// The diffusers weights of a `vae/` directory: its `diffusion_pytorch_model*`
/// shards when it has any, else every safetensors file. FastH3 Trim's `vae/`
/// also carries a ComfyUI file (`minimax_h3_video_vae_int8_convrot.safetensors`,
/// fused `to_qkv`, INT8) whose keys overlap the decoder's.
pub fn vae_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut all: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| msg(format!("{}: {e}", dir.display())))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    all.sort();
    let diffusers: Vec<PathBuf> = all
        .iter()
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("diffusion_pytorch_model"))
        })
        .cloned()
        .collect();
    Ok(if diffusers.is_empty() { all } else { diffusers })
}

/// The video VAE a pipeline decodes (and encodes keyframes / references)
/// with: a `vae/` directory (its `config.json`), the safetensors files to
/// open, and whether its block linears load as the published NVFP4 ones.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoVaeSource {
    /// The `vae/` whose `config.json` describes the decoder.
    pub dir: PathBuf,
    /// The files to open (some may come from h3-base's `vae/`).
    pub files: Vec<PathBuf>,
    /// The decoder [`super::vae::resolve_nvfp4`] chose.
    pub choice: super::vae::VaeLinearsChoice,
}

impl VideoVaeSource {
    /// The block linears are the published NVFP4 ones.
    pub fn nvfp4(&self) -> bool {
        self.choice == super::vae::VaeLinearsChoice::Nvfp4
    }

    pub fn open(&self) -> Result<WeightMap> {
        if self.files.is_empty() {
            // As before: name the directory (missing, or without weights).
            vae_files(&self.dir)?;
            return Err(msg(format!(
                "h3 vae: no safetensors in {}",
                self.dir.display()
            )));
        }
        Ok(WeightMap::open_files(&self.files)?)
    }

    /// How the memory plan prices the decoder: what the load holds (TAEH3:
    /// the official decoder as bf16, the safe side, as before).
    pub fn planned_linears(
        &self,
        taeh3: Option<&Path>,
    ) -> Result<fastvideo_models::h3::memory::H3VaeLinears> {
        self.planned_linears_on(taeh3, &Live, super::vae::device_sm())
    }

    /// [`Self::planned_linears`] with the settings from `settings` and the
    /// device given as the compute capability major ops run on (`None`:
    /// host ops): a load's plan.
    pub fn planned_linears_on(
        &self,
        taeh3: Option<&Path>,
        settings: &dyn Source,
        live_sm: Option<i32>,
    ) -> Result<fastvideo_models::h3::memory::H3VaeLinears> {
        use fastvideo_models::h3::memory::H3VaeLinears;
        if resolve_taeh3(taeh3, settings).is_some() {
            return Ok(H3VaeLinears::Bf16);
        }
        let layers = |dir: &Path| video_vae_config(dir).map(|c| c.decoder_num_layers);
        if self.nvfp4() {
            // MXFP8=1 together with the NVFP4 linears fails here, before anything loads.
            super::vae::mxfp8_wanted_on(layers(&self.dir)?, true, settings, live_sm)?;
            return Ok(H3VaeLinears::Nvfp4);
        }
        Ok(
            if super::vae::mxfp8_wanted_on(layers(&self.dir)?, false, settings, live_sm)? {
                H3VaeLinears::Mxfp8
            } else {
                H3VaeLinears::Bf16
            },
        )
    }
}

/// The diffusers index of a `vae/`, when it has one.
const VAE_INDEX: &str = "diffusion_pytorch_model.safetensors.index.json";

/// The files `dir`'s index names (`None` without an index).
fn vae_index_files(dir: &Path) -> Result<Option<Vec<String>>> {
    let Some(v) = read_json(&dir.join(VAE_INDEX))? else {
        return Ok(None);
    };
    let map = v
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| msg(format!("{}: no weight_map", dir.join(VAE_INDEX).display())))?;
    let mut files: Vec<String> = map
        .values()
        .filter_map(|f| f.as_str().map(str::to_owned))
        .collect();
    files.sort();
    files.dedup();
    Ok(Some(files))
}

/// A file a published tree's index names but the tree leaves out, because
/// it is byte-identical in another tree, whose copy the engine reads instead.
/// Only these files may be absent; [`SHARED_FILES`] mirrors
/// `scripts/gpu/verify-weights.sh` `shared_file` (a test reads that table),
/// which also checks the copy's SHA-256 before a lab run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedFile {
    /// `<tree>/<path in the tree>` of the file the tree leaves out.
    pub file: &'static str,
    /// `<tree>/<path in the tree>` of the copy read in its place.
    pub copy: &'static str,
    /// The copy's length in bytes (checked at load).
    pub bytes: u64,
    /// The copy's SHA-256 (the Hub's LFS SHA-256; checked by verify-weights.sh).
    pub sha256: &'static str,
}

/// H3 VAE shard 3 (`diffusion_pytorch_model-00003-of-00003.safetensors`):
/// the FastH3 V2 / 4-step NVFP4 R2 trees carry `vae/` shards 1-2 (the NVFP4
/// decoder linears), the config and the index; shard 3 equals h3-base's @
/// 42ed227 and was not published (docs/ops/r2-weights.md §15,
/// docs/ports/fasth3-nvfp4.md §1).
const H3_VAE_SHARD3_BYTES: u64 = 398_539_336;
const H3_VAE_SHARD3_SHA256: &str =
    "c05d6ac4b1a33de372799d708531da6320f6a3ce6d1ce6d895e770988e004a39";

/// Every file a tree may leave out (see [`SharedFile`]).
pub const SHARED_FILES: &[SharedFile] = &[
    SharedFile {
        file: "fasth3-v2-nvfp4/vae/diffusion_pytorch_model-00003-of-00003.safetensors",
        copy: "h3-base/vae/diffusion_pytorch_model-00003-of-00003.safetensors",
        bytes: H3_VAE_SHARD3_BYTES,
        sha256: H3_VAE_SHARD3_SHA256,
    },
    SharedFile {
        file: "fasth3-4step-vsa-nvfp4/vae/diffusion_pytorch_model-00003-of-00003.safetensors",
        copy: "h3-base/vae/diffusion_pytorch_model-00003-of-00003.safetensors",
        bytes: H3_VAE_SHARD3_BYTES,
        sha256: H3_VAE_SHARD3_SHA256,
    },
];

/// The last path component of `p`, when it is UTF-8.
fn last_name(p: Option<&Path>) -> Option<&str> {
    p.and_then(Path::file_name).and_then(|n| n.to_str())
}

/// `dir`'s weights, completed from `base` (h3-base's `vae/`) for the shards
/// its index names but it does not carry, and only for the ones
/// [`SHARED_FILES`] lists: the FastH3 V2 / 4-step NVFP4 releases' `vae/` in
/// R2 carries shards 1-2 (the NVFP4 decoder linears), shard 3 is
/// byte-identical to h3-base's (docs/ports/fasth3-nvfp4.md §1). The tree is
/// `dir`'s parent's name, the copy's tree `base`'s parent's; the copy must
/// have the listed length. Any other missing shard is an error: the tree is
/// incomplete, and h3-base's file of that name is not known to be the same.
pub fn completed_vae_files(dir: &Path, base: Option<&Path>) -> Result<Vec<PathBuf>> {
    let Some(names) = vae_index_files(dir)? else {
        return vae_files(dir);
    };
    let index = dir.join(VAE_INDEX);
    let tree = last_name(dir.parent()).unwrap_or("");
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let own = dir.join(&name);
        if own.is_file() {
            out.push(own);
            continue;
        }
        let key = format!("{tree}/vae/{name}");
        let Some(shared) = SHARED_FILES.iter().find(|f| f.file == key) else {
            return Err(msg(format!(
                "h3 vae: {} names {name}, which is not in {}, and {key} is not a shared file (scripts/gpu/verify-weights.sh shared_file: {}): the tree is incomplete; fetch it again",
                index.display(),
                dir.display(),
                SHARED_FILES
                    .iter()
                    .map(|f| f.file)
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        };
        let Some(base) = base else {
            return Err(msg(format!(
                "h3 vae: {} names {name}, which is neither in {} nor in h3-base's vae/ (none given): fetch the h3-base tree beside it and give it as the text weights (--text-weights, or the catalog's text_weights); {key} is read from {}",
                index.display(),
                dir.display(),
                shared.copy
            )));
        };
        let copy = base.join(&name);
        let copy_key = format!("{}/vae/{name}", last_name(base.parent()).unwrap_or(""));
        if copy_key != shared.copy {
            return Err(msg(format!(
                "h3 vae: {key} is read from {}, not from {} ({copy_key}): give the h3-base tree as the text weights (--text-weights, or the catalog's text_weights)",
                shared.copy,
                copy.display()
            )));
        }
        match std::fs::metadata(&copy) {
            Ok(m) if m.is_file() && m.len() == shared.bytes => {}
            Ok(m) if m.is_file() => {
                return Err(msg(format!(
                    "h3 vae: {} is {} bytes, not the {} of the shared copy of {key} (scripts/gpu/verify-weights.sh shared_file): h3-base's vae/ is not the expected revision or is incomplete",
                    copy.display(),
                    m.len(),
                    shared.bytes
                )))
            }
            _ => {
                return Err(msg(format!(
                    "h3 vae: {} names {name}, which is neither in {} nor in h3-base's vae/ ({}): fetch the h3-base tree beside it and give it as the text weights (--text-weights, or the catalog's text_weights)",
                    index.display(),
                    dir.display(),
                    base.display()
                )))
            }
        }
        crate::rt::log::info(format_args!(
            "h3 vae: {} from {} (not in {}; byte-identical in h3-base)",
            name,
            copy.display(),
            dir.display()
        ));
        out.push(copy);
    }
    Ok(out)
}

/// The video VAE for a snapshot at `root` whose text encoder lives at
/// `text_root` (h3-base's tree, whose `vae/` is the bf16 one): the tree's own
/// `vae/` and the decoder [`super::vae::resolve_nvfp4`] picks for it on this
/// device. A `vae/` carrying the published NVFP4 decoder linears (FastH3
/// V2 / 4-step NVFP4) decodes with them by default; `FASTVIDEO_H3_VAE_NVFP4=0`
/// takes h3-base's `vae/` instead (bf16 / MXFP8), the decoder those
/// checkpoints ran before (owner decision 2026-10-14).
pub fn resolve_video_vae(root: &Path, text_root: Option<&Path>) -> Result<VideoVaeSource> {
    resolve_video_vae_on(
        root,
        text_root,
        super::vae::nvfp4_setting()?,
        super::vae::device_sm(),
    )
}

/// [`resolve_video_vae`] for a given `FASTVIDEO_H3_VAE_NVFP4` setting and
/// device (`sm_major`).
pub fn resolve_video_vae_on(
    root: &Path,
    text_root: Option<&Path>,
    setting: Option<bool>,
    sm_major: Option<i32>,
) -> Result<VideoVaeSource> {
    use super::vae::VaeLinearsChoice;
    let own = root.join("vae");
    let base = text_root
        .map(|t| t.join("vae"))
        .filter(|b| b.join("config.json").is_file() || b.join(VAE_INDEX).is_file())
        .filter(|b| b != &own);
    // A tree without a `vae/` takes the text root's, as `audio_vae_dir`
    // does (a DiT-only tree such as `ultraframe convert`'s); without one
    // either, the error comes from whatever opens it.
    if !own.is_dir() {
        if let Some(shared) = base {
            return Ok(VideoVaeSource {
                files: vae_files(&shared)?,
                dir: shared,
                choice: VaeLinearsChoice::Official,
            });
        }
        return Ok(VideoVaeSource {
            dir: own.clone(),
            files: vae_files(&own).unwrap_or_default(),
            choice: VaeLinearsChoice::Official,
        });
    }
    // The probe reads headers only, of the shards the tree has.
    let carries = vae_files(&own)
        .ok()
        .filter(|f| !f.is_empty())
        .and_then(|f| WeightMap::open_files(&f).ok())
        .is_some_and(|m| super::vae::carries_nvfp4(&m));
    let choice = super::vae::resolve_nvfp4(setting, carries, base.is_some(), sm_major)?;
    Ok(match choice {
        VaeLinearsChoice::Official => VideoVaeSource {
            files: vae_files(&own)?,
            dir: own,
            choice,
        },
        VaeLinearsChoice::Nvfp4 => VideoVaeSource {
            files: completed_vae_files(&own, base.as_deref())?,
            dir: own,
            choice,
        },
        VaeLinearsChoice::BaseOfficial => {
            let base = base.expect("resolve_nvfp4 picks h3-base's vae/ only when there is one");
            crate::rt::log::info(format_args!(
                "h3 vae: {}=0: h3-base's vae/ {} (bf16 / MXFP8 linears), not the tree's NVFP4 vae/ {}",
                super::vae::NVFP4_ENV,
                base.display(),
                own.display()
            ));
            VideoVaeSource {
                files: vae_files(&base)?,
                dir: base,
                choice,
            }
        }
    })
}

/// Reads a JSON file when it exists: `Ok(None)` without one.
fn read_json(path: &Path) -> Result<Option<serde_json::Value>> {
    match std::fs::read_to_string(path) {
        Ok(text) => serde_json::from_str(&text)
            .map(Some)
            .map_err(|e| msg(format!("{}: {e}", path.display()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(msg(format!("{}: {e}", path.display()))),
    }
}

/// `<dir>/config.json` (`MiniMaxH3Transformer3DModel`): H3's dims, plus a
/// pruned / rank-reduced checkpoint's `num_layers`, `source_num_layers`,
/// `kept_block_indices` and `adaln_rank` (FastH3 Trim). Every other dim must be
/// H3's: this port has one set of kernels and memory plans for it. No
/// config.json (an MLX or test snapshot) is H3's own config.
pub fn transformer_config(dir: &Path) -> Result<H3TransformerConfig> {
    let base = H3TransformerConfig::fasth3_8step();
    let path = dir.join("config.json");
    let Some(v) = read_json(&path)? else {
        return Ok(base);
    };
    let uint = |k: &str| {
        v.get(k)
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
    };
    for (key, want) in [
        ("num_attention_heads", base.num_attention_heads),
        ("attention_head_dim", base.attention_head_dim),
        ("hidden_size", base.hidden_size),
        ("num_refiner_layers", base.num_refiner_layers),
        ("ffn_dim", base.ffn_dim),
        ("in_channels", base.in_channels),
        ("audio_in_channels", base.audio_in_channels),
        ("text_dim", base.text_dim),
        ("freq_dim", base.freq_dim),
        ("time_embed_hidden_dim", base.time_embed_hidden_dim),
        ("time_embed_dim", base.time_embed_dim),
        ("rope_freq_dim", base.rope_freq_dim),
    ] {
        if let Some(got) = uint(key) {
            if got != want {
                return Err(msg(format!(
                    "{}: {key} = {got}, but the H3 port is built for {want}",
                    path.display()
                )));
            }
        }
    }
    // FastH3 Omni's `transformer_ref`: `pdd_steps` output heads per modality.
    let pdd_steps = match v.get("pdd_steps") {
        None | Some(serde_json::Value::Null) => None,
        Some(x) => match x.as_u64() {
            Some(n) if n >= 2 => Some(n as usize),
            _ => {
                return Err(msg(format!(
                    "{}: pdd_steps {x} (an int >= 2, as FastVideo's validate_pdd_steps)",
                    path.display()
                )))
            }
        },
    };
    let kept = match v.get("kept_block_indices") {
        Some(serde_json::Value::Array(a)) => Some(
            a.iter()
                .map(|x| x.as_u64().map(|n| n as usize))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| msg(format!("{}: kept_block_indices", path.display())))?,
        ),
        _ => None,
    };
    let cfg = base
        .with_pruning(
            uint("num_layers").unwrap_or(50),
            uint("source_num_layers"),
            kept,
            uint("adaln_rank"),
        )
        .map_err(|e| msg(format!("{}: {e}", path.display())))?;
    let cfg = H3TransformerConfig { pdd_steps, ..cfg };
    if cfg.is_pruned() || cfg.adaln_rank.is_some() {
        crate::rt::log::info(format_args!(
            "h3 dit: {} of {} source blocks (kept {:?}), adaln_rank {:?}",
            cfg.num_layers, cfg.source_num_layers, cfg.kept_block_indices, cfg.adaln_rank
        ));
    }
    Ok(cfg)
}

/// `vae/config.json` (`AutoencoderKLMiniMaxH3`): H3's video VAE with the
/// file's `decoder_num_layers` (FastH3 Trim's lightweight VAE: 26). Every other
/// field that this port reads must be H3's.
pub fn video_vae_config(dir: &Path) -> Result<H3VideoVaeConfig> {
    let base = H3VideoVaeConfig::fasth3_8step();
    let path = dir.join("config.json");
    let Some(v) = read_json(&path)? else {
        return Ok(base);
    };
    let uint = |k: &str| {
        v.get(k)
            .and_then(serde_json::Value::as_u64)
            .map(|x| x as usize)
    };
    for (key, want) in [
        ("latent_channels", base.latent_channels),
        (
            "decoder_num_attention_heads",
            base.decoder_num_attention_heads,
        ),
        (
            "decoder_attention_head_dim",
            base.decoder_attention_head_dim,
        ),
        (
            "decoder_num_register_tokens",
            base.decoder_num_register_tokens,
        ),
        ("decoder_ffn_mult", base.decoder_ffn_mult),
        ("clip_length", base.clip_length),
        ("token_drop", base.token_drop),
    ] {
        if let Some(got) = uint(key) {
            if got != want {
                return Err(msg(format!(
                    "{}: {key} = {got}, but the H3 VAE port is built for {want}",
                    path.display()
                )));
            }
        }
    }
    for (key, want) in [
        ("latents_mean", &base.latents_mean),
        ("latents_std", &base.latents_std),
    ] {
        if let Some(a) = v.get(key).and_then(serde_json::Value::as_array) {
            // serde_json's float parsing is not always correctly rounded (no
            // `float_roundtrip`): compare to a relative 1e-12, not bitwise.
            let same = a.len() == want.len()
                && a.iter().zip(want.iter()).all(|(x, w)| {
                    x.as_f64()
                        .is_some_and(|x| (x - w).abs() <= 1e-12 * w.abs().max(1.0))
                });
            if !same {
                return Err(msg(format!(
                    "{}: {key} differs from H3's latent statistics",
                    path.display()
                )));
            }
        }
    }
    let layers = uint("decoder_num_layers").unwrap_or(base.decoder_num_layers);
    if layers == 0 {
        return Err(msg(format!("{}: decoder_num_layers 0", path.display())));
    }
    Ok(H3VideoVaeConfig {
        decoder_num_layers: layers,
        ..base
    })
}

/// Load LTX-2.5 and run the 3-step joint refiner into `out_dir/refined`.
/// The H3 DiT stays resident; this is a second model in the same process.
fn refine_spark(
    request: &H3Request,
    video: &CudaTensor,
    wave: &[f32],
    sample_rate: u32,
    out_dir: &Path,
) -> Result<crate::ltx2::pipeline::Ltx2Output> {
    use crate::ltx2::pipeline::{Ltx2Paths, Ltx2Pipeline, PipelineOptions};

    let weights = match fastvideo_models::settings::env_var("FASTVIDEO_LTX2_WEIGHTS") {
        Ok(raw) => PathBuf::from(raw),
        Err(_) => {
            return Err(msg(
                "h3 sol-h3-spark: FASTVIDEO_LTX2_WEIGHTS was unset before the refiner",
            ))
        }
    };
    if !weights.is_dir() {
        return Err(msg(format!(
            "h3 sol-h3-spark: FASTVIDEO_LTX2_WEIGHTS {} is not a directory",
            weights.display()
        )));
    }
    let dit = fastvideo_models::settings::env_var("FASTVIDEO_LTX2_DIT")
        .ok()
        .map(PathBuf::from)
        .unwrap_or_else(|| weights.join("transformer"));
    // Spark's refiner is the *dev* transformer with the distilled LoRA fused at
    // 0.8 (`Sol-H3-Spark/configs/checkpoints.json:78`, `stage2_ops/models.py:76`):
    // point FASTVIDEO_LTX2_DIT at ltx-2.5-22b-dev-transformer-bf16 and
    // FASTVIDEO_LTX2_LORA at ltx-2.5-22b-distilled-lora-450-bf16 (or keep it
    // beside the weights); `refine_joint` refuses anything else.
    let cfg = fastvideo_models::ltx2::ltx2_5_22b_dev();
    let prompt = fastvideo_models::h3::spark::FIXED_PROMPT;
    crate::rt::log::info(format_args!(
        "h3 sol-h3-spark: loading LTX-2.5 from {} (DiT {}) beside the resident H3 model; fixed prompt {prompt:?}; Gemma cache on",
        weights.display(),
        dit.display()
    ));
    let mut pipeline = Ltx2Pipeline::load(
        &Ltx2Paths {
            weights,
            dit,
            text: None,
        },
        &cfg,
        &PipelineOptions {
            text_cache: crate::ltx2::text_cache::default_dir(),
            ..PipelineOptions::default()
        },
    )?;
    pipeline.refine_joint(
        video,
        wave,
        H3_AUDIO_CHANNELS,
        sample_rate,
        prompt,
        request.seed,
        f64::from(H3_FPS as u32),
        &out_dir.join("refined"),
        request.mp4,
    )
}

/// Qwen3-VL multimodal text for FL2VA keyframes / Ref2VA ordered refs.
///
/// `resident`: the loaded vision tower and the resident language model; else
/// both are read from `text_root` for this request, the language model at
/// `precision` (the resident encoder's, so the bytes match).
fn encode_request_multimodal(
    text_root: &Path,
    request: &H3Request,
    resident: Option<(
        &super::text::MultimodalEncoder,
        &crate::llm::ResidentDecoder,
    )>,
    precision: crate::llm::WeightPrecision,
    abort: &dyn Fn() -> bool,
    resize: ReferenceImageResize,
) -> Result<super::text::TextConditioning> {
    use super::text::{MultimodalLm, VisionImage, VisionVideo};
    use fastvideo_models::h3::presentation::PresentationRef;
    let where_ = if resident.is_some() {
        "resident"
    } else {
        "streamed from the volume"
    };
    let encode = |prompt: &str,
                  images: &[VisionImage<'_>],
                  videos: &[VisionVideo<'_>],
                  refs: Option<&[PresentationRef]>|
     -> Result<super::text::TextConditioning> {
        Ok(match resident {
            Some((mm, decoder)) => mm.encode(
                MultimodalLm::Resident(decoder),
                prompt,
                images,
                videos,
                refs,
            )?,
            None => super::text::encode_multimodal_streamed(
                text_root,
                precision,
                prompt,
                images,
                videos,
                refs,
                Some(abort),
            )?,
        })
    };

    if request.is_ref2va() {
        let mut images_owned: Vec<(Vec<u8>, usize, usize)> = Vec::new();
        let mut videos_owned: Vec<(Vec<u8>, usize, usize, usize)> = Vec::new();
        let mut refs = Vec::new();
        for spec in &request.references {
            match spec.kind {
                ReferenceKind::Audio => refs.push(PresentationRef::Audio),
                ReferenceKind::Image => {
                    let (rgb, h, w, _, _) = load_reference_image(&spec.path, resize)?;
                    images_owned.push((rgb, h, w));
                    refs.push(PresentationRef::Image { token_count: 0 });
                }
                ReferenceKind::Video => {
                    // Cap decode length; Qwen samples at 2 fps from 24 fps.
                    let (frames, w, h, _fps) = super::media::decode_video_rgb(&spec.path, 24 * 16)?;
                    let n = frames.len() / (w * h * 3);
                    videos_owned.push((frames, n, h, w));
                    refs.push(PresentationRef::Video {
                        token_count: 0,
                        block_timestamps: Vec::new(),
                    });
                }
            }
        }
        let images: Vec<VisionImage<'_>> = images_owned
            .iter()
            .map(|(rgb, h, w)| VisionImage {
                rgb,
                height: *h,
                width: *w,
            })
            .collect();
        let videos: Vec<VisionVideo<'_>> = videos_owned
            .iter()
            .map(|(frames, n, h, w)| VisionVideo {
                frames,
                num_frames: *n,
                height: *h,
                width: *w,
            })
            .collect();
        crate::rt::log::info(format_args!(
            "h3 ref2va: Qwen-VL multimodal ({} images, {} videos, {})",
            images.len(),
            videos.len(),
            where_
        ));
        return encode(&request.prompt, &images, &videos, Some(&refs));
    }

    let mut owned = Vec::new();
    for path in [&request.first_image, &request.last_image]
        .into_iter()
        .flatten()
    {
        let img = image::open(path)
            .map_err(|e| msg(format!("open {}: {e}", path.display())))?
            .into_rgb8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        owned.push((img.into_raw(), h, w));
    }
    let images: Vec<VisionImage<'_>> = owned
        .iter()
        .map(|(rgb, h, w)| VisionImage {
            rgb,
            height: *h,
            width: *w,
        })
        .collect();
    crate::rt::log::info(format_args!(
        "h3 fl2va: Qwen-VL multimodal ({} images, {})",
        images.len(),
        where_
    ));
    encode(&request.prompt, &images, &[], None)
}

/// GPU-encode FL2VA keyframe images → patchified cond rows (`[Nc, patch_dim]`).
fn encode_fl2va_cond_rows(
    vae: &VideoVaeSource,
    cfg: &H3TransformerConfig,
    geometry: &H3Geometry,
    request: &H3Request,
    anchors: &[KeyframeAnchor],
) -> Result<CudaTensor> {
    let encoder = H3VideoEncoder::load(video_vae_config(&vae.dir)?, &vae.open()?)?;
    let mut parts = Vec::with_capacity(anchors.len());
    for (i, anchor) in anchors.iter().enumerate() {
        let path =
            match anchor {
                KeyframeAnchor::First => request.first_image.as_deref().ok_or_else(|| {
                    msg("FL2VA first keyframe requested but first_image is missing")
                })?,
                KeyframeAnchor::Last => request.last_image.as_deref().ok_or_else(|| {
                    msg("FL2VA last keyframe requested but last_image is missing")
                })?,
            };
        crate::rt::log::info(format_args!(
            "h3 fl2va: encode {} ({})",
            anchor.as_str(),
            path.display()
        ));
        // Noise-aug seed distinct from video/audio noise.
        let seed = request.seed.wrapping_add(17 + i as u64);
        let z =
            encoder.encode_keyframe_file(path, request.height, request.width, false, true, seed)?;
        // z: [1, C, 1, h, w] → patchify one latent frame into DiT rows.
        let host = z.host_cow()?.into_owned();
        let shape = [
            cfg.in_channels,
            1,
            geometry.latent_height,
            geometry.latent_width,
        ];
        if host.len() != shape.iter().product::<usize>() {
            return Err(msg(format!(
                "h3 fl2va: encoded latent len {} != {:?}",
                host.len(),
                shape
            )));
        }
        let rows = patchify(&host, shape, cfg.patch_size).map_err(msg)?;
        let n_rows =
            geometry.latent_height / cfg.patch_size[1] * geometry.latent_width / cfg.patch_size[2];
        parts.push(CudaTensor::from_vec(rows, vec![n_rows, cfg.video_patch_dim()])?.to_device()?);
    }
    if parts.len() == 1 {
        Ok(parts.pop().unwrap())
    } else {
        let refs: Vec<&CudaTensor> = parts.iter().collect();
        Ok(CudaTensor::cat(&refs, 0)?)
    }
}

/// A Ref2VA reference image as FastVideo prepares it (`reference.py`
/// `prepare_reference_image`): RGB8 resized with Lanczos to the reference
/// canvas (2048 short edge, or `match`). The VAE encodes this image and
/// Qwen-VL sees the same one, so its vision-token count follows the canvas.
/// Returns `(rgb, height, width, source width, source height)`.
fn load_reference_image(
    path: &Path,
    resize: ReferenceImageResize,
) -> Result<(Vec<u8>, usize, usize, usize, usize)> {
    let img = image::open(path)
        .map_err(|e| msg(format!("open {}: {e}", path.display())))?
        .into_rgb8();
    let (sw, sh) = (img.width() as usize, img.height() as usize);
    let (out_h, out_w) = resolve_reference_image_size_with(sw, sh, resize).map_err(msg)?;
    let img = if (sw, sh) == (out_w, out_h) {
        img
    } else {
        image::imageops::resize(
            &img,
            out_w as u32,
            out_h as u32,
            image::imageops::FilterType::Lanczos3,
        )
    };
    Ok((img.into_raw(), out_h, out_w, sw, sh))
}

struct Ref2VaEncoded {
    prepared: Vec<PreparedReference>,
    video_rows: CudaTensor,
    audio_rows: Option<CudaTensor>,
}

/// Encode ordered Ref2VA references (images at 2048 short-edge; videos at the
/// clip's own 768-short-edge canvas, trimmed to VAE chunk geometry).
fn encode_ref2va_conditions(
    vae: &VideoVaeSource,
    audio_dir: &Path,
    cfg: &H3TransformerConfig,
    geometry: &H3Geometry,
    references: &[H3ReferenceSpec],
    seed: u64,
    resize: ReferenceImageResize,
) -> Result<Ref2VaEncoded> {
    let vae_cfg = video_vae_config(&vae.dir)?;
    let audio_cfg = H3AudioVaeConfig::fasth3_8step();
    let ratio = vae_cfg.spatial_compression_ratio();
    let sample_rate = audio_cfg.sampling_rate as u32;
    // Posterior samples, as FastVideo's Ref2VA encode (`_sample_visual_posterior`).
    let encoder = H3VideoEncoder::load(vae_cfg, &vae.open()?)?
        .with_posterior_sample(super::vae_encoder::KEYFRAME_ENCODE_SEED);
    let audio_map = WeightMap::open(audio_dir)?;
    let audio_encoder = super::audio_vae::H3AudioEncoder::load(audio_cfg, &audio_map)?;
    let mut prepared = Vec::with_capacity(references.len());
    let mut video_parts = Vec::new();
    let mut audio_parts = Vec::new();
    let max_audio_samples = geometry.num_frames * sample_rate as usize / H3_FPS;

    for (i, spec) in references.iter().enumerate() {
        match spec.kind {
            ReferenceKind::Audio => {
                crate::rt::log::info(format_args!(
                    "h3 ref2va: encode audio {} ({})",
                    i + 1,
                    spec.path.display()
                ));
                let planar = super::media::decode_audio_stereo_f32(
                    &spec.path,
                    sample_rate,
                    max_audio_samples,
                )?;
                let rows = audio_encoder.encode_stereo_planar(&planar)?;
                let na = rows.shape[0] / H3_AUDIO_CHANNELS;
                audio_parts.push(rows);
                prepared.push(PreparedReference::Audio {
                    num_audio_latents: na,
                });
            }
            ReferenceKind::Image => {
                let (rgb, out_h, out_w, sw, sh) = load_reference_image(&spec.path, resize)?;
                let prep = PreparedImageRef::from_pixel_size(out_h, out_w, ratio).map_err(msg)?;
                crate::rt::log::info(format_args!(
                    "h3 ref2va: encode image {} {}x{} → {}x{} ({})",
                    i + 1,
                    sw,
                    sh,
                    out_w,
                    out_h,
                    spec.path.display()
                ));
                let z = encoder.encode_rgb8(
                    &rgb,
                    out_h,
                    out_w,
                    true,
                    seed.wrapping_add(31 + i as u64),
                )?;
                let host = z.host_cow()?.into_owned();
                let shape = [cfg.in_channels, 1, prep.latent_height, prep.latent_width];
                if host.len() != shape.iter().product::<usize>() {
                    return Err(msg(format!(
                        "h3 ref2va: encoded latent len {} != {:?}",
                        host.len(),
                        shape
                    )));
                }
                let rows = patchify(&host, shape, cfg.patch_size).map_err(msg)?;
                let n_rows = prep.rows_per_frame(cfg.patch_size).map_err(msg)?;
                video_parts.push(
                    CudaTensor::from_vec(rows, vec![n_rows, cfg.video_patch_dim()])?.to_device()?,
                );
                prepared.push(PreparedReference::Image(prep));
            }
            ReferenceKind::Video => {
                let max_src = ((geometry.num_frames as f64) * 2.0).ceil() as usize + 8;
                let max_src = max_src.max(geometry.num_frames + H3_FPS);
                crate::rt::log::info(format_args!(
                    "h3 ref2va: decode video {} ({})",
                    i + 1,
                    spec.path.display()
                ));
                let (raw, src_w, src_h, fps) = super::media::decode_video_rgb(&spec.path, max_src)?;
                let src_frames = raw.len() / (src_w * src_h * 3);
                let (resampled, n24) =
                    resample_reference_frames(&raw, src_frames, src_h, src_w, fps).map_err(msg)?;
                let keep = n24.min(geometry.num_frames);
                let (keep, out_h, out_w) =
                    plan_reference_video_canvas(src_h, src_w, n24, keep).map_err(msg)?;
                let trimmed_n = trim_reference_num_frames(keep).map_err(msg)?.min(keep);
                let trimmed = &resampled[..trimmed_n * src_h * src_w * 3];
                let frames = super::media::resize_rgb_frames(
                    trimmed, trimmed_n, src_h, src_w, out_h, out_w,
                )?;
                crate::rt::log::info(format_args!(
                    "h3 ref2va: encode video {} {} frames @ {:.3}fps → {}x{} / {}f ({})",
                    i + 1,
                    src_frames,
                    fps,
                    out_w,
                    out_h,
                    trimmed_n,
                    spec.path.display()
                ));
                let z = encoder.encode_rgb_frames(
                    &frames,
                    trimmed_n,
                    out_h,
                    out_w,
                    true,
                    seed.wrapping_add(31 + i as u64),
                )?;
                let host = z.host_cow()?.into_owned();
                let lt = z.shape[2];
                let lh = z.shape[3];
                let lw = z.shape[4];
                let shape = [cfg.in_channels, lt, lh, lw];
                if host.len() != shape.iter().product::<usize>() {
                    return Err(msg(format!(
                        "h3 ref2va: video latent len {} != {:?}",
                        host.len(),
                        shape
                    )));
                }
                let rows = patchify(&host, shape, cfg.patch_size).map_err(msg)?;
                let n_rows =
                    (lt / cfg.patch_size[0]) * (lh / cfg.patch_size[1]) * (lw / cfg.patch_size[2]);
                video_parts.push(
                    CudaTensor::from_vec(rows, vec![n_rows, cfg.video_patch_dim()])?.to_device()?,
                );

                let mut num_audio_latents = 0usize;
                if super::media::probe_has_audio(&spec.path).unwrap_or(false) {
                    let planar = super::media::decode_audio_stereo_f32(
                        &spec.path,
                        sample_rate,
                        max_audio_samples,
                    )?;
                    let arows = audio_encoder.encode_stereo_planar(&planar)?;
                    num_audio_latents = arows.shape[0] / H3_AUDIO_CHANNELS;
                    audio_parts.push(arows);
                    crate::rt::log::info(format_args!(
                        "h3 ref2va: encode soundtrack {} → {num_audio_latents} audio latents",
                        i + 1
                    ));
                }
                prepared.push(PreparedReference::Video {
                    num_latent_frames: lt,
                    latent_height: lh,
                    latent_width: lw,
                    num_audio_latents,
                });
            }
        }
    }
    if video_parts.is_empty() {
        return Err(msg(
            "Ref2VA requires at least one visual (image/video) reference",
        ));
    }
    let video_rows = if video_parts.len() == 1 {
        video_parts.pop().unwrap()
    } else {
        let refs: Vec<&CudaTensor> = video_parts.iter().collect();
        CudaTensor::cat(&refs, 0)?
    };
    let audio_rows = if audio_parts.is_empty() {
        None
    } else if audio_parts.len() == 1 {
        Some(audio_parts.pop().unwrap())
    } else {
        let refs: Vec<&CudaTensor> = audio_parts.iter().collect();
        Some(CudaTensor::cat(&refs, 0)?)
    };
    Ok(Ref2VaEncoded {
        prepared,
        video_rows,
        audio_rows,
    })
}

/// Load, generate one clip, drop everything.
pub fn generate(
    root: &Path,
    options: H3PipelineOptions,
    request: &H3Request,
    out_dir: &Path,
) -> Result<H3Output> {
    H3Pipeline::load(root, options)?.generate(request, out_dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastvideo_models::h3::packing::unpatchify;

    /// A temporary snapshot directory holding `<sub>/config.json` = `text`.
    fn snapshot(name: &str, sub: &str, text: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("h3-cfg-{name}-{}", std::process::id()));
        std::fs::create_dir_all(root.join(sub)).unwrap();
        std::fs::write(root.join(sub).join("config.json"), text).unwrap();
        root
    }

    #[test]
    fn regen_recipe_and_draft_must_come_together() {
        let draft = Path::new("draft.mp4");
        assert_eq!(
            regen_draft_path(Some("h3-regen-2k"), Some(draft)).unwrap(),
            Some(draft)
        );
        assert_eq!(regen_draft_path(Some("8step"), None).unwrap(), None);
        assert_eq!(regen_draft_path(None, None).unwrap(), None);
        assert!(regen_draft_path(Some("h3-regen-2k"), None)
            .unwrap_err()
            .to_string()
            .contains("pass a draft video"));
        assert!(regen_draft_path(Some("h3-plug-4step"), Some(draft))
            .unwrap_err()
            .to_string()
            .contains("needs the h3-regen-2k recipe"));
        // The regen canvas is admitted by sized_regen and refused by sized.
        let r = H3Request::sized_regen("a fox", 1440, 2560, 124, 7).unwrap();
        assert_eq!((r.height, r.width, r.num_frames), (1440, 2560, 124));
        assert!(r.draft_video.is_none());
        assert!(H3Request::sized("a fox", 1440, 2560, 124, 7).is_err());
        assert!(H3Request::sized_regen("a fox", 1440, 2592, 124, 7).is_err());
    }

    /// The host half on a stub draft: an ffmpeg-generated 121-frame clip
    /// probes, decodes, fits to the 768-short-edge draft canvas and pads
    /// to 124 by holding the last frame (the device half needs weights).
    #[test]
    fn stub_draft_decodes_fits_and_pads() {
        use fastvideo_models::h3::regen::{check_draft_fps, pad_draft_frames, RegenDraft};
        let dir = std::env::temp_dir().join(format!("h3-regen-draft-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let draft = dir.join("draft.mp4");
        let made = std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=416x240:rate=24",
                "-frames:v",
                "121",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&draft)
            .status();
        if !matches!(made, Ok(s) if s.success()) {
            let _ = std::fs::remove_dir_all(&dir);
            return; // no ffmpeg on this host; the GPU job image carries it
        }
        let (w, h, fps) = super::super::media::probe_video(&draft).unwrap();
        assert_eq!((w, h), (416, 240));
        check_draft_fps(fps).unwrap();
        let plan = RegenDraft::new("a fox", w, h, 7).plan().unwrap();
        assert_eq!(plan.draft_canvas, (768, 1344));
        assert_eq!(plan.output_canvas, (1440, 2560));
        let (raw, dec_w, dec_h, _) = super::super::media::decode_video_rgb(&draft, 125).unwrap();
        assert_eq!((dec_w, dec_h), (416, 240));
        let frames = raw.len() / (w * h * 3);
        assert_eq!(frames, 121);
        let fitted = super::super::media::resize_rgb_frames(&raw, frames, h, w, 768, 1344).unwrap();
        let padded = pad_draft_frames(&fitted, frames, 768, 1344).unwrap();
        assert_eq!(padded.len(), 124 * 768 * 1344 * 3);
        assert_eq!(
            &padded[121 * 768 * 1344 * 3..124 * 768 * 1344 * 3][..3],
            &padded[120 * 768 * 1344 * 3..][..3]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// FastH3 Omni's Hub files (`FastVideo/FastVideo-FastH3-Omni-8-Step-V1`,
    /// copied verbatim): the inference JSON is the named contract, and
    /// `transformer_ref/config.json` is H3 with 32 PDD heads.
    #[test]
    fn omni_hub_files_parse_into_the_omni_contract() {
        let root = std::env::temp_dir().join(format!("h3-omni-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(
            root.join("fastvideo_inference.json"),
            include_str!("fixtures/omni_fastvideo_inference.json"),
        )
        .unwrap();
        assert_eq!(
            resolve_contract(&root, None).unwrap(),
            H3InferenceContract::fasth3_omni()
        );
        assert_eq!(
            resolve_contract(&root, Some("fasth3-omni-8step")).unwrap(),
            H3InferenceContract::fasth3_omni()
        );
        let tref = snapshot(
            "omni",
            "transformer_ref",
            include_str!("fixtures/omni_transformer_ref_config.json"),
        );
        assert_eq!(
            transformer_config(&tref.join("transformer_ref")).unwrap(),
            H3TransformerConfig {
                pdd_steps: Some(32),
                ..H3TransformerConfig::fasth3_8step()
            }
        );
        for d in [root, tref] {
            let _ = std::fs::remove_dir_all(d);
        }
    }

    /// The Hub's own config files (fixtures/*_config.json, copied verbatim):
    /// MiniMax-H3 reads as H3; FastH3 Trim as 42 blocks, rank 16, and a
    /// 26-block VAE with the same latent statistics.
    #[test]
    fn hub_configs_parse_into_the_port_configs() {
        let base = snapshot(
            "base",
            "transformer",
            include_str!("fixtures/h3_transformer_config.json"),
        );
        assert_eq!(
            transformer_config(&base.join("transformer")).unwrap(),
            H3TransformerConfig::fasth3_8step()
        );
        let trim = snapshot(
            "trim",
            "transformer",
            include_str!("fixtures/trim_transformer_config.json"),
        );
        assert_eq!(
            transformer_config(&trim.join("transformer")).unwrap(),
            H3TransformerConfig::fasth3_trim_8step()
        );
        let v = snapshot(
            "base-vae",
            "vae",
            include_str!("fixtures/h3_vae_config.json"),
        );
        assert_eq!(
            video_vae_config(&v.join("vae")).unwrap(),
            H3VideoVaeConfig::fasth3_8step()
        );
        let tv = snapshot(
            "trim-vae",
            "vae",
            include_str!("fixtures/trim_vae_config.json"),
        );
        assert_eq!(
            video_vae_config(&tv.join("vae")).unwrap(),
            H3VideoVaeConfig::fasth3_trim_8step()
        );
        // No config.json: H3's own.
        let none = std::env::temp_dir().join(format!("h3-cfg-none-{}", std::process::id()));
        assert_eq!(
            transformer_config(&none).unwrap(),
            H3TransformerConfig::fasth3_8step()
        );
        assert_eq!(
            video_vae_config(&none).unwrap(),
            H3VideoVaeConfig::fasth3_8step()
        );
        for d in [base, trim, v, tv] {
            let _ = std::fs::remove_dir_all(d);
        }
    }

    #[test]
    fn foreign_configs_are_refused() {
        let wide = snapshot(
            "wide",
            "transformer",
            r#"{"hidden_size": 4096, "num_layers": 50}"#,
        );
        assert!(transformer_config(&wide.join("transformer")).is_err());
        let bad_keep = snapshot(
            "keep",
            "transformer",
            r#"{"num_layers": 2, "source_num_layers": 50, "kept_block_indices": [3, 1], "adaln_rank": 16}"#,
        );
        assert!(transformer_config(&bad_keep.join("transformer")).is_err());
        // FastH3 Omni's transformer_ref: 32 PDD heads are read; 1 is refused.
        let pdd = snapshot(
            "pdd",
            "transformer",
            r#"{"num_layers": 50, "pdd_steps": 32}"#,
        );
        let cfg = transformer_config(&pdd.join("transformer")).unwrap();
        assert_eq!(cfg.pdd_steps, Some(32));
        let pdd1 = snapshot(
            "pdd1",
            "transformer",
            r#"{"num_layers": 50, "pdd_steps": 1}"#,
        );
        assert!(transformer_config(&pdd1.join("transformer")).is_err());
        let _ = std::fs::remove_dir_all(pdd1);
        let vae = snapshot(
            "vae-stats",
            "vae",
            r#"{"decoder_num_layers": 26, "latents_mean": [0.0]}"#,
        );
        assert!(video_vae_config(&vae.join("vae")).is_err());
        for d in [wide, bad_keep, pdd, vae] {
            let _ = std::fs::remove_dir_all(d);
        }
    }

    /// FastH3 Trim's `vae/` holds the diffusers file and a ComfyUI INT8 file
    /// with overlapping keys: only the diffusers shards are opened.
    #[test]
    fn vae_files_skip_the_comfy_file() {
        let dir = std::env::temp_dir().join(format!("h3-vaefiles-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in [
            "diffusion_pytorch_model.safetensors",
            "minimax_h3_video_vae_int8_convrot.safetensors",
            "config.json",
        ] {
            std::fs::write(dir.join(f), b"").unwrap();
        }
        assert_eq!(
            vae_files(&dir).unwrap(),
            [dir.join("diffusion_pytorch_model.safetensors")]
        );
        std::fs::remove_file(dir.join("diffusion_pytorch_model.safetensors")).unwrap();
        for i in 1..=3 {
            std::fs::write(
                dir.join(format!(
                    "diffusion_pytorch_model-0000{i}-of-00003.safetensors"
                )),
                b"",
            )
            .unwrap();
        }
        assert_eq!(vae_files(&dir).unwrap().len(), 3);
        let only = dir.join("only");
        std::fs::create_dir_all(&only).unwrap();
        std::fs::write(only.join("model.safetensors"), b"").unwrap();
        assert_eq!(vae_files(&only).unwrap(), [only.join("model.safetensors")]);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A safetensors file holding one f32 scalar per name (headers are what
    /// the VAE source resolution reads).
    fn scalar_file(path: &Path, names: &[&str]) {
        let mut header = serde_json::Map::new();
        for (i, n) in names.iter().enumerate() {
            header.insert(
                (*n).to_owned(),
                serde_json::json!({"dtype": "F32", "shape": [1], "data_offsets": [4 * i, 4 * i + 4]}),
            );
        }
        let h = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut f = (h.len() as u64).to_le_bytes().to_vec();
        f.extend(h);
        f.extend(std::iter::repeat_n(0u8, 4 * names.len()));
        std::fs::write(path, f).unwrap();
    }

    /// Extends `path` to `len` bytes (zeros; sparse where the filesystem is).
    fn sized(path: &Path, len: u64) {
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_len(len)
            .unwrap();
    }

    /// Only the shared files (SHARED_FILES, verify-weights.sh `shared_file`)
    /// are read from h3-base's `vae/`: another missing shard, a tree not in the
    /// table, a copy outside h3-base or of another length is refused, naming
    /// what is wrong.
    #[test]
    fn only_the_listed_shared_vae_shard_is_read_from_h3_base() {
        let tmp = std::env::temp_dir().join(format!("h3-vaeshared-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let shard = |i: usize| format!("diffusion_pytorch_model-0000{i}-of-00003.safetensors");
        let index = serde_json::json!({"weight_map": {
            "a": shard(1), "b": shard(2), "c": shard(3)
        }})
        .to_string();
        let tree = |name: &str, shards: &[usize]| {
            let d = tmp.join(name).join("vae");
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join(VAE_INDEX), &index).unwrap();
            for &i in shards {
                scalar_file(&d.join(shard(i)), &[["a", "b", "c"][i - 1]]);
            }
            d
        };
        let base = tree("h3-base", &[1, 2, 3]);
        sized(&base.join(shard(3)), H3_VAE_SHARD3_BYTES);
        // Both NVFP4 trees: shard 3 from h3-base.
        for name in ["fasth3-v2-nvfp4", "fasth3-4step-vsa-nvfp4"] {
            let own = tree(name, &[1, 2]);
            assert_eq!(
                completed_vae_files(&own, Some(&base)).unwrap(),
                [own.join(shard(1)), own.join(shard(2)), base.join(shard(3))],
                "{name}"
            );
        }
        // Shard 2 missing: not shared, refused although h3-base has one.
        let odd = tree("y/fasth3-v2-nvfp4", &[1]);
        let e = completed_vae_files(&odd, Some(&base))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(&shard(2)) && e.contains("not a shared file") && e.contains("shared_file"),
            "{e}"
        );
        // A tree not in the table missing shard 3: refused.
        let other = tree("h3-8step-partial", &[1, 2]);
        let e = completed_vae_files(&other, Some(&base))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("h3-8step-partial/vae/") && e.contains("not a shared file"),
            "{e}"
        );
        // The copy from a tree that is not h3-base: refused.
        let not_base = tree("h3-8step", &[1, 2, 3]);
        sized(&not_base.join(shard(3)), H3_VAE_SHARD3_BYTES);
        let nv = tmp.join("fasth3-v2-nvfp4").join("vae");
        let e = completed_vae_files(&nv, Some(&not_base))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("h3-base/vae/") && e.contains("--text-weights"),
            "{e}"
        );
        // h3-base's shard 3 of another length: refused.
        sized(&base.join(shard(3)), H3_VAE_SHARD3_BYTES - 1);
        let e = completed_vae_files(&nv, Some(&base))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("398539335 bytes") && e.contains("398539336"),
            "{e}"
        );
        // h3-base without shard 3: the error says where to get it.
        std::fs::remove_file(base.join(shard(3))).unwrap();
        let e = completed_vae_files(&nv, Some(&base))
            .unwrap_err()
            .to_string();
        assert!(e.contains(&shard(3)) && e.contains("--text-weights"), "{e}");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// One row of verify-weights.sh's `shared_file` table: (file, copy,
    /// bytes, SHA-256).
    type SharedRow = (String, String, u64, String);

    /// verify-weights.sh's `shared_file` table, read strictly: the script's
    /// plain `NAME=value` assignments expanded, and in the function body
    /// only `case "$1" in`, quoted arms (`"<a>" | "<b>")`), each followed by
    /// one `echo "<copy> <bytes> <sha256>" ;;`, `*) return 1 ;;` and `esac`.
    /// Any other line, an echo with no arm before it, an arm with no echo, an
    /// unknown variable or a malformed field is an error, so no arm written
    /// in another form is dropped silently.
    fn parse_shared_file_table(text: &str) -> std::result::Result<Vec<SharedRow>, String> {
        let mut vars = std::collections::HashMap::new();
        for line in text.lines() {
            if let Some((k, v)) = line.split_once('=') {
                if !k.is_empty()
                    && k.chars()
                        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
                    && !v.is_empty()
                    && !v.contains([' ', '"', '$', '('])
                {
                    vars.insert(k.to_owned(), v.to_owned());
                }
            }
        }
        let expand = |s: &str| -> std::result::Result<String, String> {
            let mut out = s.to_owned();
            for (k, v) in &vars {
                out = out.replace(&format!("${{{k}}}"), v);
            }
            let mut keys: Vec<&String> = vars.keys().collect();
            keys.sort_by_key(|k| std::cmp::Reverse(k.len()));
            for k in keys {
                out = out.replace(&format!("${k}"), &vars[k]);
            }
            if out.contains('$') {
                return Err(format!("{s}: an unknown variable"));
            }
            Ok(out)
        };
        let lines: Vec<&str> = text.lines().collect();
        let open = lines
            .iter()
            .position(|l| *l == "shared_file() {")
            .ok_or("no shared_file() function")?;
        let mut got = Vec::new();
        let mut patterns: Option<Vec<String>> = None;
        let mut closed = false;
        for line in &lines[open + 1..] {
            if *line == "}" {
                closed = true;
                break;
            }
            let t = line.trim();
            if t.is_empty() || t == "case \"$1\" in" || t == "esac" {
                continue;
            }
            if t == "*) return 1 ;;" {
                if patterns.is_some() {
                    return Err(format!("an arm with no echo before: {line}"));
                }
                continue;
            }
            if let Some(echo) = t
                .strip_prefix("echo \"")
                .and_then(|e| e.strip_suffix("\" ;;"))
            {
                let pats = patterns
                    .take()
                    .ok_or_else(|| format!("an echo with no arm: {line}"))?;
                let f: Vec<String> = expand(echo)?
                    .split_whitespace()
                    .map(str::to_owned)
                    .collect();
                let ok = f.len() == 3
                    && f[1].parse::<u64>().is_ok()
                    && f[2].len() == 64
                    && f[2]
                        .chars()
                        .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase());
                if !ok {
                    return Err(format!("not \"<copy> <bytes> <sha256>\": {line}"));
                }
                let bytes = f[1].parse::<u64>().map_err(|e| e.to_string())?;
                for p in pats {
                    got.push((p, f[0].clone(), bytes, f[2].clone()));
                }
                continue;
            }
            let arm = t.strip_suffix(')').map(|a| {
                a.split('|')
                    .map(|p| {
                        let p = p.trim();
                        match p.strip_prefix('"').and_then(|p| p.strip_suffix('"')) {
                            Some(q) if !q.is_empty() && !q.contains('"') => expand(q),
                            _ => Err(format!("not a quoted pattern: {p}")),
                        }
                    })
                    .collect::<std::result::Result<Vec<String>, String>>()
            });
            match arm {
                Some(Ok(pats)) if patterns.is_none() => patterns = Some(pats),
                Some(Ok(_)) => return Err(format!("an arm with no echo before: {line}")),
                _ => return Err(format!("an unexpected line: {line}")),
            }
        }
        if !closed {
            return Err("shared_file() is not closed".into());
        }
        if patterns.is_some() {
            return Err("an arm with no echo at the end".into());
        }
        if got.is_empty() {
            return Err("shared_file lists no file".into());
        }
        Ok(got)
    }

    /// The parser refuses what it cannot read instead of dropping it: an
    /// unquoted pattern, a one-line arm, an echo with no arm, an unknown
    /// variable, a malformed field.
    #[test]
    fn the_shared_file_parser_refuses_unexpected_forms() {
        let sha = "c05d6ac4b1a33de372799d708531da6320f6a3ce6d1ce6d895e770988e004a39";
        let script = |extra: &str| {
            format!(
                "F=f.safetensors\nshared_file() {{\n  case \"$1\" in\n    \"a/vae/$F\" | \"b/vae/$F\")\n      echo \"base/vae/$F 12 {sha}\" ;;\n{extra}    *) return 1 ;;\n  esac\n}}\n"
            )
        };
        let good = parse_shared_file_table(&script("")).unwrap();
        assert_eq!(
            good,
            [
                (
                    "a/vae/f.safetensors".into(),
                    "base/vae/f.safetensors".into(),
                    12,
                    sha.into()
                ),
                (
                    "b/vae/f.safetensors".into(),
                    "base/vae/f.safetensors".into(),
                    12,
                    sha.into()
                ),
            ]
        );
        for (what, extra) in [
            (
                "an unquoted pattern",
                "    z/vae/$F)\n      echo \"base/vae/$F 12 SHA\" ;;\n",
            ),
            (
                "a one-line arm",
                "    \"z/vae/f\") echo \"other/vae/f 1 SHA\" ;;\n",
            ),
            (
                "an echo with no arm",
                "      echo \"base/vae/$F 12 SHA\" ;;\n",
            ),
            ("an arm with no echo", "    \"z/vae/f\")\n"),
            (
                "an unknown variable",
                "    \"z/vae/$G\")\n      echo \"base/vae/$F 12 SHA\" ;;\n",
            ),
            (
                "a short echo",
                "    \"z/vae/f\")\n      echo \"base/vae/f 12\" ;;\n",
            ),
            ("another statement", "    \"z/vae/f\")\n      printf x ;;\n"),
        ] {
            let text = script(&extra.replace("SHA", sha));
            assert!(
                parse_shared_file_table(&text).is_err(),
                "{what} accepted:\n{text}"
            );
        }
        assert!(parse_shared_file_table("#!/bin/bash\n").is_err());
    }

    /// SHARED_FILES is scripts/gpu/verify-weights.sh's `shared_file` table:
    /// the same files, copies, lengths and SHA-256s (the script is the one
    /// the lab runs before an arm; gen-configs.mjs reads it too).
    #[test]
    fn shared_files_mirror_verify_weights_shared_file() {
        let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../scripts/gpu/verify-weights.sh");
        let text = std::fs::read_to_string(&script).unwrap();
        let mut got =
            parse_shared_file_table(&text).unwrap_or_else(|e| panic!("{}: {e}", script.display()));
        got.sort();
        let mut want: Vec<(String, String, u64, String)> = SHARED_FILES
            .iter()
            .map(|f| {
                (
                    f.file.to_owned(),
                    f.copy.to_owned(),
                    f.bytes,
                    f.sha256.to_owned(),
                )
            })
            .collect();
        want.sort();
        assert!(!want.is_empty());
        assert_eq!(got, want, "{}", script.display());
    }

    /// The NVFP4 tier's video VAE (owner decision 2026-10-14): the tree's own
    /// published NVFP4 `vae/` by default, its third shard read from h3-base's
    /// (byte-identical; the R2 tree carries shards 1-2); `=0` decodes with
    /// h3-base's `vae/`, the previous decoder; a bf16 tree is unchanged; a
    /// missing shard or a missing h3-base is an error that names the fix.
    #[test]
    fn the_nvfp4_trees_vae_is_its_default_decoder_completed_from_h3_base() {
        use super::super::vae::{VaeLinearsChoice, NVFP4_PROBE};
        let tmp = std::env::temp_dir().join(format!("h3-vaesrc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let (nv, base) = (tmp.join("fasth3-v2-nvfp4"), tmp.join("h3-base"));
        let shard = |i: usize| format!("diffusion_pytorch_model-0000{i}-of-00003.safetensors");
        let index = serde_json::json!({"weight_map": {
            NVFP4_PROBE: shard(1), "decoder.proj_in.weight": shard(2), "encoder.conv_in.weight": shard(3)
        }})
        .to_string();
        for d in [&nv, &base] {
            std::fs::create_dir_all(d.join("vae")).unwrap();
            std::fs::write(d.join("vae/config.json"), "{}").unwrap();
            std::fs::write(d.join("vae").join(VAE_INDEX), &index).unwrap();
        }
        scalar_file(&nv.join("vae").join(shard(1)), &[NVFP4_PROBE]);
        scalar_file(&nv.join("vae").join(shard(2)), &["decoder.proj_in.weight"]);
        for i in 1..=3 {
            scalar_file(
                &base.join("vae").join(shard(i)),
                &[[
                    "decoder.transformer_blocks.0.attn.to_q.weight",
                    "decoder.proj_in.weight",
                    "encoder.conv_in.weight",
                ][i - 1]],
            );
        }
        // The shared copy has the listed length (a sparse tail of zeros).
        sized(&base.join("vae").join(shard(3)), H3_VAE_SHARD3_BYTES);
        let r = |setting, text: Option<&Path>| resolve_video_vae_on(&nv, text, setting, Some(12));
        // Default (and =1): the tree's NVFP4 vae/, shard 3 from h3-base.
        for setting in [None, Some(true)] {
            let s = r(setting, Some(&base)).unwrap();
            assert_eq!(s.choice, VaeLinearsChoice::Nvfp4);
            assert!(s.nvfp4() && s.dir == nv.join("vae"));
            assert_eq!(
                s.files,
                [
                    nv.join("vae").join(shard(1)),
                    nv.join("vae").join(shard(2)),
                    base.join("vae").join(shard(3))
                ]
            );
            assert!(super::super::vae::carries_nvfp4(&s.open().unwrap()));
        }
        // No h3-base: shard 3 is missing, and the error says where to get it.
        let e = r(None, None).unwrap_err().to_string();
        assert!(
            e.contains(&shard(3)) && e.contains("h3-base") && e.contains("--text-weights"),
            "{e}"
        );
        // =0: h3-base's vae/ (bf16 / MXFP8), the decoder the tier ran before.
        let s = r(Some(false), Some(&base)).unwrap();
        assert_eq!(
            (s.choice, s.dir.clone()),
            (VaeLinearsChoice::BaseOfficial, base.join("vae"))
        );
        assert_eq!(s.files.len(), 3);
        assert!(s.files.iter().all(|f| f.starts_with(base.join("vae"))));
        let e = r(Some(false), None).unwrap_err().to_string();
        assert!(e.contains("h3-base"), "{e}");
        // No NVFP4 tensor cores: an error, never a silent bf16 fallback.
        let e = resolve_video_vae_on(&nv, Some(&base), None, Some(9))
            .unwrap_err()
            .to_string();
        assert!(e.contains("=0"), "{e}");
        // h3-base itself (no probe): official, its own files, any setting but =1.
        for setting in [None, Some(false)] {
            let s = resolve_video_vae_on(&base, Some(&base), setting, Some(12)).unwrap();
            assert_eq!((s.choice, s.files.len()), (VaeLinearsChoice::Official, 3));
        }
        assert!(resolve_video_vae_on(&base, Some(&base), Some(true), Some(12)).is_err());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// A snapshot without `audio_vae/` (FastH3 Trim's tree) decodes with the
    /// one beside the text encoder; its own wins when present.
    #[test]
    fn audio_vae_falls_back_to_the_text_root() {
        let tmp = std::env::temp_dir().join(format!("h3-avae-{}", std::process::id()));
        let (trim, base) = (tmp.join("trim"), tmp.join("base"));
        std::fs::create_dir_all(base.join("audio_vae")).unwrap();
        std::fs::create_dir_all(&trim).unwrap();
        assert_eq!(audio_vae_dir(&trim, Some(&base)), base.join("audio_vae"));
        assert_eq!(audio_vae_dir(&trim, None), trim.join("audio_vae"));
        std::fs::create_dir_all(trim.join("audio_vae")).unwrap();
        assert_eq!(audio_vae_dir(&trim, Some(&base)), trim.join("audio_vae"));
        let _ = std::fs::remove_dir_all(tmp);
    }

    #[test]
    fn device_unpatchify_is_the_inverse_of_the_host_patchify() {
        let (c, t, h, w) = (3usize, 2usize, 4usize, 6usize);
        let lat: Vec<f32> = (0..c * t * h * w).map(|v| v as f32).collect();
        let rows = patchify(&lat, [c, t, h, w], [1, 2, 2]).unwrap();
        let got = unpatchify_rows(
            &CudaTensor::from_vec(rows.clone(), vec![t * 2 * 3, c * 4]).unwrap(),
            c,
            (t, 2, 3),
            [1, 2, 2],
        )
        .unwrap();
        assert_eq!(got.shape, vec![1, c, t, h, w]);
        assert_eq!(&*got.host_cow().unwrap(), &lat[..]);
        assert_eq!(unpatchify(&rows, [c, t, h, w], [1, 2, 2]).unwrap(), lat);
    }

    #[test]
    fn a_step_is_the_reference_blend_and_the_last_one_lands_on_x0() {
        let schedule = H3JointSchedule::fasth3_8step();
        let x = vec![0.5f32, -1.25, 2.0];
        let v = vec![1.0f32, 0.25, -0.5];
        let (xt, vt) = (
            CudaTensor::from_vec(x.clone(), vec![3, 1]).unwrap(),
            CudaTensor::from_vec(v.clone(), vec![3, 1]).unwrap(),
        );
        for (sched, step) in [
            (&schedule.video, 0usize),
            (&schedule.audio, 4),
            (&schedule.video, 7),
        ] {
            let got = scheduler_step(sched, step, &xt, &vt).unwrap();
            let want = sched.step(step, &x, &v).unwrap();
            for (g, w) in got.host_cow().unwrap().iter().zip(&want) {
                assert!((g - w).abs() <= 1e-6 * w.abs().max(1.0), "{g} vs {w}");
            }
        }
        // sigma[8] = 0: the last step returns x0 = x + sigma * v (note the plus).
        let last = scheduler_step(&schedule.video, 7, &xt, &vt).unwrap();
        let sigma = 1.0f32 - schedule.video.timesteps[7];
        assert!((last.host_cow().unwrap()[0] - (0.5 + sigma * 1.0)).abs() < 1e-6);
    }

    /// gpu-check-2026-10-13: beside the 11 GB upsampler sidecar the turbo
    /// load saw 60.6 GiB free against a 64.6 GiB resident plan, so the DiT
    /// streamed and the vision tower was streamed too (the language model
    /// re-read from the volume per anchored chunk). The DiT streams either
    /// way there, so the tower stays resident; a forced-resident DiT or a
    /// card without room for the streamed plan keeps streaming it.
    #[test]
    fn the_vision_tower_stays_resident_when_the_dit_streams_anyway() {
        use fastvideo_models::h3::memory::{plan, H3Placement, H3PlanOptions};
        const GIB: u64 = 1 << 30;
        let g = H3Geometry::default_16x9(5).unwrap();
        let resident = plan(
            &g,
            H3PlanOptions {
                gate: true,
                ..Default::default()
            },
        )
        .peak();
        let streamed = plan(
            &g,
            H3PlanOptions {
                placement: H3Placement::STREAMED,
                gate: true,
                ..Default::default()
            },
        )
        .peak();
        assert!(
            streamed + 4 * GIB < 60 * GIB,
            "streamed plan {} GiB",
            streamed / GIB
        );
        let free = 60 * GIB + 6 * GIB / 10;
        assert!(
            free < resident,
            "the case of the check: {} vs {} GiB",
            free / GIB,
            resident / GIB
        );
        assert!(super::i2v_tower_beside_streamed_dit(
            DitOffload::Auto,
            free,
            resident,
            streamed
        ));
        assert!(super::i2v_tower_beside_streamed_dit(
            DitOffload::Streamed,
            free,
            resident,
            streamed
        ));
        assert!(
            !super::i2v_tower_beside_streamed_dit(DitOffload::Resident, free, resident, streamed),
            "a resident DiT needs the room"
        );
        // Loading the tower would push a fitting DiT out of residency: no.
        assert!(!super::i2v_tower_beside_streamed_dit(
            DitOffload::Auto,
            resident + GIB,
            resident,
            streamed
        ));
        // Not even the streamed plan beside the tower: no.
        assert!(!super::i2v_tower_beside_streamed_dit(
            DitOffload::Auto,
            streamed + GIB,
            resident,
            streamed
        ));
    }

    #[test]
    fn i2v_encoder_names() {
        use super::I2vEncoderChoice as C;
        for (name, want) in [
            ("auto", C::Auto),
            ("", C::Auto),
            ("resident", C::Resident),
            ("stream", C::Stream),
            ("streamed", C::Stream),
        ] {
            assert_eq!(C::parse(name), Ok(want), "{name}");
        }
        assert!(C::parse("vram").is_err());
        assert_eq!(C::default(), C::Auto);
        assert_eq!(C::parse(C::Resident.as_str()), Ok(C::Resident));
    }

    #[test]
    fn auto_resolves_from_the_plan_and_keeps_its_numbers() {
        use TextEncoderChoice::*;
        // The plan says resident: the FP8 encoder loads.
        assert_eq!(
            Auto.resolve(true, Some(95_000_000_000)),
            (ResidentFp8, true)
        );
        // The plan says stream on a 96 GB-class card: FP8 numbers, streamed
        // (what a released encoder streams), so the conditioning is the one
        // this card always had.
        assert_eq!(
            Auto.resolve(false, Some(95_000_000_000)),
            (ResidentFp8, false)
        );
        assert_eq!(
            Auto.resolve(false, Some(AUTO_FP8_NUMBERS_FREE_BYTES)),
            (ResidentFp8, false)
        );
        // Smaller cards stream bf16, as before.
        assert_eq!(Auto.resolve(false, Some(79_000_000_000)), (Streamed, false));
        assert_eq!(Auto.resolve(false, None), (Streamed, false));
        // Explicit choices are not second-guessed.
        assert_eq!(Streamed.resolve(true, Some(u64::MAX)), (Streamed, false));
        assert_eq!(ResidentFp8.resolve(false, Some(0)), (ResidentFp8, true));
        assert_eq!(ResidentBf16.resolve(false, Some(0)), (ResidentBf16, true));
        for name in ["auto", "streamed", "resident-fp8", "resident-bf16"] {
            assert!(TextEncoderChoice::parse(name).is_ok());
        }
        assert!(TextEncoderChoice::parse("fp8").is_err());
    }

    /// Free bytes before any load, as the cards report them: the RTX PRO
    /// 6000 (96 GB; `free_gib_before_load` 94.35 in the 768p logs), the RTX
    /// 5090 (32 GB), an 80 GB-class card, and the PRO 6000 beside the 11 GB
    /// upsampler sidecar.
    const GIB: u64 = 1 << 30;
    fn gib(g: f64) -> u64 {
        (g * GIB as f64) as u64
    }
    const PRO6000: f64 = 94.35;
    const RTX5090: f64 = 31.3;
    const CARD80: f64 = 79.1;
    const SIDECAR: f64 = PRO6000 - 11e9 / GIB as f64;
    /// The default decoder's linears (bf16 + MXFP8 copies, sm_100+).
    const MX: fastvideo_models::h3::memory::H3VaeLinears =
        fastvideo_models::h3::memory::H3VaeLinears::Mxfp8;

    /// A served T2V/I2V model's load: `dit_offload = auto`, bf16 activations,
    /// the VAE MXFP8 copies, `i2v_encoder = auto` (the tower's reserve).
    fn served(
        free: f64,
        dit: fastvideo_models::h3::memory::H3DitWeights,
        gate: bool,
        request: Option<H3Geometry>,
    ) -> fastvideo_models::h3::memory::AutoTextEncoder {
        let (inputs, d) = auto_text_encoder_plan(
            gib(free),
            DitOffload::Auto,
            dit,
            gate,
            MX,
            request,
            true,
            true,
        );
        eprintln!("{}", d.describe(&inputs));
        d
    }

    /// The unit-test table of the `Auto` decisions, with the real plans
    /// (`gate`: the VSA turbo recipe; `h3-max` is Sol-Attn without it).
    #[test]
    fn auto_text_encoder_table() {
        use fastvideo_models::h3::memory::H3DitWeights::{Bf16, Mxfp8, Nvfp4, W8a8};
        let cases = [
            // 96 GB + MXFP8 at 768p 5 s: resident (h3-turbo and h3-max).
            ("96GB mxfp8 turbo", PRO6000, Mxfp8, true, true),
            ("96GB mxfp8 max", PRO6000, Mxfp8, false, true),
            ("96GB nvfp4", PRO6000, Nvfp4, true, true),
            // bf16: streamed from the load (before: loaded, then released
            // before the first 768p denoise; FP8 numbers either way).
            ("96GB bf16 gated", PRO6000, Bf16, true, false),
            ("96GB bf16", PRO6000, Bf16, false, false),
            ("5090 mxfp8", RTX5090, Mxfp8, true, false),
            ("5090 nvfp4", RTX5090, Nvfp4, true, false),
            ("80GB mxfp8", CARD80, Mxfp8, true, false),
            ("80GB w8a8", CARD80, W8a8, true, false),
            ("80GB bf16", CARD80, Bf16, true, false),
            ("80GB nvfp4", CARD80, Nvfp4, true, true),
            // The sidecar: the encoder would cost the DiT its residency
            // (the bf16-priced placement need), so it streams.
            ("sidecar mxfp8 turbo", SIDECAR, Mxfp8, true, false),
            ("sidecar mxfp8 max", SIDECAR, Mxfp8, false, false),
            ("sidecar nvfp4", SIDECAR, Nvfp4, true, true),
        ];
        for (name, free, dit, gate, resident) in cases {
            let d = served(free, dit, gate, None);
            assert_eq!(
                d.resident,
                resident,
                "{name}: need {:.1} GiB",
                d.need as f64 / GIB as f64
            );
        }
    }

    /// The DiT has priority: whenever `Auto` keeps the encoder, the free
    /// memory the DiT placement measures after it (and the tower) loads still
    /// covers the placement's need, at every card size.
    #[test]
    fn a_resident_auto_encoder_never_streams_the_dit() {
        use fastvideo_models::h3::memory::H3DitWeights::{Bf16, Mxfp8, Nvfp4, W8a8};
        for dit in [Bf16, Mxfp8, W8a8, Nvfp4] {
            for gate in [false, true] {
                let need = dit_placement_need(gate, MX);
                for free_gib in 16..=200 {
                    let free = free_gib * GIB;
                    let (_, d) = auto_text_encoder_plan(
                        free,
                        DitOffload::Auto,
                        dit,
                        gate,
                        MX,
                        None,
                        true,
                        true,
                    );
                    let dit_resident =
                        DitOffload::Auto.resolve(need, Some(free)) == Residency::Resident;
                    if d.resident && dit != Nvfp4 {
                        let after = free - d.encoder - I2V_VISION_RESERVE_BYTES;
                        assert_eq!(
                            DitOffload::Auto.resolve(need, Some(after)),
                            if dit_resident {
                                Residency::Resident
                            } else {
                                Residency::Streamed
                            },
                            "{dit:?} gate {gate} at {free_gib} GiB"
                        );
                    }
                }
            }
        }
        // Before the plan, an 85 GB threshold loaded the encoder beside the
        // sidecar (84.1 GiB = 90.3 GB free) and the placement then streamed
        // the DiT: 84.1 - 22.7 < its need.
        let need = dit_placement_need(true, MX);
        assert!(gib(SIDECAR) >= AUTO_FP8_NUMBERS_FREE_BYTES);
        assert!(gib(SIDECAR) - gib(22.7) < need && gib(SIDECAR) >= need);
    }

    /// The planned request decides; larger requests are the post-encode
    /// release's job: on the 96 GB card with an MXFP8 DiT, a 768p 5 s denoise
    /// keeps the encoder, a 1080p (or 768p 15 s) one releases it.
    #[test]
    fn larger_requests_release_the_auto_encoder_after_encoding() {
        use fastvideo_models::h3::memory::H3DitWeights::Mxfp8;
        let d = served(PRO6000, Mxfp8, true, None);
        assert!(d.resident);
        // After the load and the encode: the encoder, the resident weights
        // (with the tower's reserve) and ~5 GiB of live state the ledgers
        // show beside the weights (the text phase's `activations`).
        let after = gib(PRO6000) - d.encoder - d.weights - 5 * GIB;
        let rows = |g: &H3Geometry| g.sequence_length(600);
        let r768 = rows(&H3Geometry::default_16x9(5).unwrap());
        let r1080 = rows(&H3Geometry::new(1088, 1920, 5 * 24).unwrap());
        let r768_15 = rows(&H3Geometry::default_16x9(15).unwrap());
        let keep = |r| after >= denoise_reserve_bytes_for(r, true);
        assert!(keep(r768), "768p 5 s keeps it");
        assert!(!keep(r1080), "1080p 5 s releases it");
        assert!(!keep(r768_15), "768p 15 s releases it");
        // A process that plans for 1080p streams from the load instead.
        let hd = served(
            PRO6000,
            Mxfp8,
            true,
            Some(H3Geometry::new(1088, 1920, 5 * 24).unwrap()),
        );
        assert!(!hd.resident);
    }

    #[test]
    fn auto_releases_the_encoder_when_the_denoise_needs_the_memory() {
        const GIB: u64 = 1 << 30;
        // 5 s at 1344x768: 37296 video + 414 audio + ~540 text rows.
        let rows = 37_296 + 414 + 540;
        let reserve = denoise_reserve_bytes(rows);
        assert!(reserve > 40 * GIB && reserve < 42 * GIB);
        // The 96 GB card that OOMed: ~27 GiB free with encoder + DiT + VAEs resident.
        assert!(!keep_auto_encoder(Some(27 * GIB), rows));
        // A 141 GB card keeps it (~70 GiB free after the same loads).
        assert!(keep_auto_encoder(Some(70 * GIB), rows));
        assert!(!keep_auto_encoder(None, rows));
        assert!(denoise_reserve_bytes(2 * rows) > reserve);
    }

    #[test]
    fn bf16_activations_reserve_less_for_the_denoise() {
        const GIB: u64 = 1 << 30;
        let rows = 37_756; // 5 s 1344x768, as logged by the FastH3 768p run
        let f32 = denoise_reserve_bytes_for(rows, false);
        let bf16 = denoise_reserve_bytes_for(rows, true);
        assert!(f32 > 40 * GIB && f32 < 42 * GIB);
        assert!(bf16 > 26 * GIB && bf16 < 28 * GIB);
        // That run had 40.8 GiB free with the FP8 encoder resident: the f32
        // rule released it, the bf16 rule keeps it (~25 GiB measured need).
        assert!(40 * GIB < f32);
        assert!(40 * GIB > bf16);
    }

    #[test]
    fn noise_is_video_first_then_audio_rows_from_one_generator() {
        let cfg = H3TransformerConfig::fasth3_8step();
        let g = H3Geometry::default_16x9(5).unwrap();
        let (video, audio) = seeded_noise(&cfg, &g, 7).unwrap();
        assert_eq!((video.len(), audio.len()), (37_296 * 96, 414 * 32));
        assert_eq!(
            seeded_noise(&cfg, &g, 7).unwrap().1,
            audio,
            "a seed names one sample"
        );
        assert_ne!(seeded_noise(&cfg, &g, 8).unwrap().1, audio);
        let mean = video.iter().map(|&v| f64::from(v)).sum::<f64>() / video.len() as f64;
        let var = video.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / video.len() as f64;
        assert!(
            mean.abs() < 5e-3 && (var - 1.0).abs() < 5e-3,
            "N(0, 1): mean {mean} var {var}"
        );
    }

    #[test]
    fn spark_recipe_is_vsa_and_one_gpu_sol_h3_is_dense() {
        use fastvideo_models::h3::sol::recipe_sol_attn_policy;
        let spark = resolve_contract(Path::new("/"), Some("sol-h3-spark")).unwrap();
        assert_eq!(spark.vsa_sparsity, 0.9);
        assert_eq!(spark.vsa_tile_size, 64);
        assert!(!spark.dense);
        let sol = resolve_contract(Path::new("/"), Some("sol-h3")).unwrap();
        assert!(sol.dense);
        assert_eq!(sol.transformer_forwards, 4);
        assert_eq!(sol.vsa_sparsity, 0.0);
        let rtx = resolve_contract(Path::new("/"), Some("sol-h3-rtx")).unwrap();
        assert_eq!(rtx.transformer_forwards, 49);
        let vsa = resolve_contract(Path::new("/"), Some("4step-vsa")).unwrap();
        assert_eq!(vsa.transformer_forwards, 4);
        assert_eq!(vsa.vsa_sparsity, 0.9);
        assert_eq!(
            recipe_sol_attn_policy(Some("sol-h3"), None, false).unwrap(),
            H3SolAttnPolicy::Off
        );
        assert_eq!(
            recipe_sol_attn_policy(Some("sol-h3-rtx"), None, false).unwrap(),
            H3SolAttnPolicy::Rtx
        );
        assert_eq!(
            recipe_sol_attn_policy(Some("sol-h3-spark"), None, false).unwrap(),
            H3SolAttnPolicy::Off
        );
        // Dense sol-h3 (FASTVIDEO_H3_SOL_ATTN unset or `off`) never builds
        // VSA, whose gate the zero-sparsity DiT does not load.
        for recipe in ["sol-h3", "sol-h3-rtx"] {
            let c = resolve_contract(Path::new("/"), Some(recipe)).unwrap();
            assert!(!dit_loads_vsa_gate(&c, None));
            assert!(
                !uses_vsa(H3SolAttnPolicy::Off, false, false, &c),
                "{recipe}"
            );
            assert!(
                !uses_vsa(H3SolAttnPolicy::Off, c.dense, false, &c),
                "{recipe}"
            );
        }
        assert!(uses_vsa(H3SolAttnPolicy::Off, false, false, &spark));
        assert!(!uses_vsa(H3SolAttnPolicy::Spark, false, false, &spark));
        assert!(!uses_vsa(H3SolAttnPolicy::Off, false, true, &spark));
        assert_eq!(
            fastvideo_models::h3::spark::FIXED_PROMPT,
            "4K, refined, high quality, cinematic detail, clean textures, natural motion."
        );
    }

    #[test]
    fn sol_h3_with_gate_follows_sparsity() {
        let sol = fastvideo_models::h3::config::H3InferenceContract::sol_h3();
        let spark = fastvideo_models::h3::config::H3InferenceContract::sol_h3_spark();
        assert!(!dit_loads_vsa_gate(&sol, None));
        assert!(dit_loads_vsa_gate(&spark, None));
        assert!(!dit_loads_vsa_gate(&spark, Some(false)));
        assert!(sol.dense && !spark.dense);
    }
    #[test]
    fn fresh_noise_step_renoises_to_the_next_grid_point() {
        // The published four-forward grid, video shift 12.
        let s = H3Schedule::uniform(5, 12.0).unwrap();
        assert_eq!(s.num_steps(), 4);
        let xs = vec![0.5f32, -1.0, 2.0, 0.0];
        let vs = vec![1.0f32, 0.25, -0.5, 3.0];
        let x = CudaTensor::from_vec(xs.clone(), vec![2, 2]).unwrap();
        let v = CudaTensor::from_vec(vs.clone(), vec![2, 2]).unwrap();
        for step in 0..4 {
            let c = s.step_coeffs(step).unwrap();
            let x0: Vec<f32> = xs
                .iter()
                .zip(&vs)
                .map(|(x, v)| x + c.sigma_from_timestep * v)
                .collect();
            let mut rng = fresh_noise_rng(7, step);
            let got = fresh_noise_step(&s, step, &x, &v, Some(&mut rng)).unwrap();
            let got = got.host_cow().unwrap().to_vec();
            let want: Vec<f32> = if step == 3 {
                x0.clone()
            } else {
                let mut again = fresh_noise_rng(7, step);
                let t = s.timesteps[step + 1];
                x0.iter()
                    .map(|x0| {
                        let n: f32 = again.sample(StandardNormal);
                        t * x0 + (1.0 - t) * n
                    })
                    .collect()
            };
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() <= 1e-5, "step {step}: {g} vs {w}");
            }
        }
        // The terminal step draws nothing; earlier ones need the generator.
        assert!(fresh_noise_step(&s, 3, &x, &v, None).is_ok());
        assert!(fresh_noise_step(&s, 0, &x, &v, None).is_err());
        // Each step has its own stream.
        let a: f32 = fresh_noise_rng(7, 0).sample(StandardNormal);
        let b: f32 = fresh_noise_rng(7, 1).sample(StandardNormal);
        assert_ne!(a, b);
    }
}

/// Plan B3: the H3 load's settings from its snapshot resolve what the
/// readers they replaced resolved from the same sources.
#[cfg(test)]
pub(crate) mod load_settings_tests {
    use std::collections::BTreeMap;
    use std::ffi::OsString;

    use fastvideo_models::settings::{var_in, Settings};

    use super::*;
    use crate::rt::quant::QuantMode;

    /// One case: names set in the environment, names set by the profile
    /// table.
    pub(crate) struct Case {
        pub(crate) env: BTreeMap<String, String>,
        pub(crate) table: Settings,
    }

    impl Case {
        pub(crate) fn snapshot(&self) -> Snapshot {
            Snapshot::from_parts(&|k| self.env.get(k).map(OsString::from), &self.table)
        }
        /// `settings::var` before the snapshot: env, else the table.
        pub(crate) fn layered(&self, k: &str) -> Option<String> {
            var_in(&self.table, &|n: &str| self.env.get(n).cloned(), k)
        }
        /// `settings::env_var(_os)` before the snapshot: env only.
        pub(crate) fn env(&self, k: &str) -> Option<String> {
            self.env.get(k).cloned()
        }
    }

    /// No setting; each value of each name from the environment; each value
    /// of each layered name from the table.
    pub(crate) fn cases(arms: &[(&str, &[&str], bool)]) -> Vec<Case> {
        let mut out = vec![Case {
            env: BTreeMap::new(),
            table: Settings::default(),
        }];
        for &(name, values, layered) in arms {
            for v in values {
                out.push(Case {
                    env: [(name.to_string(), v.to_string())].into(),
                    table: Settings::default(),
                });
                if layered {
                    let mut t = Settings::default();
                    t.set(name, v, "test").unwrap();
                    out.push(Case {
                        env: BTreeMap::new(),
                        table: t,
                    });
                }
            }
        }
        out
    }

    #[test]
    fn h3_load_settings_resolve_as_before() {
        let arms: &[(&str, &[&str], bool)] = &[
            (
                "FASTVIDEO_H3_QUANT",
                &["off", "w8a8", "mxfp8", "junk"],
                true,
            ),
            (
                "FASTVIDEO_DIT_OFFLOAD",
                &["auto", "resident", "streamed", "junk"],
                true,
            ),
            ("FASTVIDEO_H3_NVFP4_ATTN", &["0", "1", "junk"], true),
            (
                "FASTVIDEO_H3_NVFP4_ACT",
                &["static", "dynamic", "junk"],
                true,
            ),
            ("FASTVIDEO_TAEH3_WEIGHTS", &["", "/taeh3"], true),
            ("FASTVIDEO_NVFP4", &["1", "0"], true),
            ("FASTVIDEO_H3_VDN", &["/no/such/vdn"], false),
        ];
        let empty = Snapshot::from_parts(&|_| None, &Settings::default());
        let unset_quant = QuantMode::from_settings(&empty).unwrap();
        let vdn_recipe = H3PipelineOptions {
            recipe: Some("vdn-h3-8step".into()),
            ..Default::default()
        };
        for case in cases(arms) {
            let s = case.snapshot();
            let what = format!("env={:?} table={:?}", case.env, case.table);
            // QuantMode::from_env: the layered value parsed, else the default.
            let quant = case
                .layered(crate::rt::quant::ENV)
                .map_or(Ok(unset_quant), |v| QuantMode::parse(&v));
            assert_eq!(quant, QuantMode::from_settings(&s), "{what}");
            // planned_dit_weights prices that recipe.
            use fastvideo_models::h3::memory::H3DitWeights;
            let weights = quant.as_ref().ok().map(|q| match q {
                QuantMode::Off => H3DitWeights::Bf16,
                QuantMode::W8A8 => H3DitWeights::W8a8,
                QuantMode::Mxfp8 => H3DitWeights::Mxfp8,
                QuantMode::Nvfp4 => H3DitWeights::Nvfp4,
            });
            assert_eq!(
                weights,
                planned_dit_weights(false, false, &QuantMode::from_settings(&s)).ok(),
                "{what}"
            );
            // DitOffload::from_env_or.
            for explicit in [None, Some(DitOffload::Resident)] {
                let before = match explicit {
                    Some(p) => Ok(p),
                    None => match case.layered(crate::rt::offload::ENV) {
                        Some(v) => DitOffload::parse(&v)
                            .map_err(|e| format!("{}: {e}", crate::rt::offload::ENV)),
                        None => Ok(DitOffload::Auto),
                    },
                };
                assert_eq!(before, DitOffload::from_settings_or(&s, explicit), "{what}");
            }
            // ModelOptOptions::from_env.
            let attention = match case
                .layered(super::super::nvfp4::ATTN_ENV)
                .as_deref()
                .map(str::trim)
            {
                None | Some("" | "0" | "off" | "false" | "bf16") => Ok(false),
                Some("1" | "on" | "true" | "nvfp4") => Ok(true),
                Some(_) => Err(()),
            };
            let static_act = match case
                .layered(super::super::nvfp4::ACT_ENV)
                .as_deref()
                .map(str::trim)
            {
                None | Some("" | "static") => Ok(true),
                Some("dynamic") => Ok(false),
                Some(_) => Err(()),
            };
            let got = super::super::nvfp4::ModelOptOptions::from_settings(&s);
            match (attention, static_act) {
                (Ok(a), Ok(b)) => {
                    let got = got.unwrap();
                    assert_eq!((got.attention, got.static_act), (a, b), "{what}");
                }
                _ => assert!(got.is_err(), "{what}"),
            }
            // resolve_taeh3: the layered value, empty = none.
            let taeh3 = case
                .layered("FASTVIDEO_TAEH3_WEIGHTS")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from);
            assert_eq!(taeh3, resolve_taeh3(None, &s), "{what}");
            // vdn_checkpoint: the environment only; other recipes ignore it.
            assert!(
                matches!(vdn_checkpoint(&H3PipelineOptions::default(), &s), Ok(None)),
                "{what}"
            );
            let vdn = vdn_checkpoint(&vdn_recipe, &s)
                .map(|c| c.is_some())
                .map_err(|e| e.to_string());
            match case.env(H3_VDN_ENV) {
                None => assert!(
                    vdn.as_ref().is_err_and(|e| e.contains("no VDN checkpoint")),
                    "{what}: {vdn:?}"
                ),
                Some(_) => assert!(
                    vdn.as_ref()
                        .is_err_and(|e| !e.contains("no VDN checkpoint")),
                    "{what}: {vdn:?}"
                ),
            }
            // nvfp4::from_env (dit_tree_identity's gate).
            assert_eq!(
                fastvideo_models::nvfp4::requested(case.layered("FASTVIDEO_NVFP4").as_deref()),
                fastvideo_models::nvfp4::from_settings(&s),
                "{what}"
            );
        }
    }

    /// Inside the load's scope the readers the load's callees use (`QuantMode::from_env`,
    /// `DitOffload::from_env_or`) return the snapshot's values.
    #[test]
    fn the_load_scope_serves_the_callees() {
        let mut t = Settings::default();
        t.set("FASTVIDEO_DIT_OFFLOAD", "streamed", "test").unwrap();
        t.set("FASTVIDEO_H3_QUANT", "w8a8", "test").unwrap();
        let s = Snapshot::from_parts(&|_| None, &t);
        let _scope = s.scope();
        assert_eq!(DitOffload::from_env_or(None), Ok(DitOffload::Streamed));
        assert_eq!(QuantMode::from_env(), Ok(QuantMode::W8A8));
        assert_eq!(QuantMode::from_env(), QuantMode::from_settings(&s));
    }
}
