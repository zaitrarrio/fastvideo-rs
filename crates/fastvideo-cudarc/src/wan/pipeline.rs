//! Wan inference pipeline: UMT5 → DiT sampling → VAE decode → PNG / optional MP4.
//!
//! Behavioral parity target: Candle `fastvideo_models::wan::pipeline` (MoE, I2V, dual CFG).

use std::path::Path;
use std::process::Command;

use fastvideo_models::schedulers::{
    DmdSchedule, FlowUniPCMultistepScheduler, RcmSchedule, SelfForcingSchedule, UniPcTerm,
    FAST_WAN_1_3B_DMD_STEPS, RCM_SIGMA_MAX_T2V, SF_WAN_1_3B_DMD_STEPS,
};
use fastvideo_models::settings::{Live, Snapshot, Source};
use fastvideo_models::wan::{
    i2v_first_frame_mask, moe_expert, MoeExpert, Umt5Config, WanVaeConfig, WanVideoArchConfig,
};
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;
use thiserror::Error;

use super::clip::{ClipVision, ClipVisionConfig};
use super::tensor::{CudaTensor, Result as TensorResult, TensorError};
use super::transformer::{WanBlockResidency, WanTransformer3D};
use super::umt5::{pad_prompt_embeds, Umt5Encoder};
use super::vae::AutoencoderKlWan;
use super::vae21_encode::Wan21ChunkedEncoder;
use super::weights::WeightMap;
use crate::hooks::{Hooks, Stage};
use crate::rt::prompt_cache;

/// TAEHV replaces the Wan VAE decode when `FASTVIDEO_TAEHV_WEIGHTS` names a
/// directory holding `taew2_1.safetensors` (`taew2_2.safetensors` for the
/// 48-channel Wan 2.2 latent space).
///
/// A path rather than a boolean, because the weights ship separately from the
/// Wan checkpoint (they live in madebyollin/taehv, not the Diffusers repo) and
/// there is no sensible place to guess. A set-but-unloadable path is an error
/// rather than a silent fall back to the Wan VAE: asking for TAEHV and getting
/// a 3.9s Wan decode would look exactly like TAEHV being slow.
fn load_taehv(arch: TaeArch, settings: &dyn Source) -> Result<Option<super::taehv::TaeHv>> {
    let dir = settings
        .env_var("FASTVIDEO_TAEHV_WEIGHTS")
        .unwrap_or_default();
    if dir.is_empty() {
        return Ok(None);
    }
    let tae = open_taehv(Path::new(&dir), arch)
        .map_err(|e| PipelineError::Message(format!("FASTVIDEO_TAEHV_WEIGHTS={dir}: {e}")))?;
    super::log::info(format_args!("vae=taehv ({dir})"));
    Ok(Some(tae))
}

/// The TAEHV file name the Wan 2.1 latent space (16 channels) decodes with.
pub const TAEW2_1: &str = "taew2_1.safetensors";
/// The TAEHV file for the Wan 2.2 TI2V-5B latent space (48 channels, 16×).
pub const TAEW2_2: &str = "taew2_2.safetensors";

use super::taehv::TaeArch;

/// The TAEHV checkpoint for a VAE latent width.
pub fn taehv_arch(z_dim: usize) -> TaeArch {
    if z_dim == 48 {
        TaeArch::Wan22
    } else {
        TaeArch::Wan
    }
}

/// `taew2_1` / `taew2_2` from a file, or a directory holding it (only that
/// file: a TAE directory may also hold taeh3 / taeltx weights).
fn open_taehv(path: &Path, arch: TaeArch) -> TensorResult<super::taehv::TaeHv> {
    let file = if path.is_dir() && path.join(arch.file_name()).is_file() {
        path.join(arch.file_name())
    } else {
        path.to_path_buf()
    };
    let map = if file.is_file() {
        WeightMap::open_files(&[file])?
    } else {
        WeightMap::from_dir(path)?
    };
    super::taehv::TaeHv::load_arch(&map, arch)
}

/// Where the distilled presets look for `taew2_1.safetensors` when
/// `FASTVIDEO_TAEHV_WEIGHTS` is unset: `FASTVIDEO_TAE_DIR`, `<weights>/taehv`,
/// `<weights>/../taehv`, then `$XDG_CACHE_HOME` (or `~/.cache`)
/// `/fastvideo/taehv` — where `scripts/gpu/fetch_taehv.sh` puts it.
pub fn default_taehv_dirs(root: &Path, settings: &dyn Source) -> Vec<std::path::PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(d) = settings.env_var("FASTVIDEO_TAE_DIR") {
        if !d.is_empty() {
            dirs.push(std::path::PathBuf::from(d));
        }
    }
    dirs.push(root.join("taehv"));
    if let Some(parent) = root.parent() {
        dirs.push(parent.join("taehv"));
    }
    let cache = std::env::var_os("XDG_CACHE_HOME")
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| Path::new(&h).join(".cache")));
    if let Some(c) = cache {
        dirs.push(c.join("fastvideo").join("taehv"));
    }
    dirs
}

/// Which decoder a request uses (`FASTVIDEO_WAN_VAE`): `auto` (default:
/// TAEHV for the distilled DMD / rCM / self-forcing presets when its weights
/// are found, the Wan VAE otherwise), `full` (always the Wan VAE: the
/// opt-out) or `taehv` (always TAEHV; an error without its weights).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WanVaeChoice {
    Auto,
    Full,
    Taehv,
}

impl WanVaeChoice {
    pub fn from_env() -> Result<Self> {
        Self::from_settings(&Live)
    }

    /// [`Self::from_env`] with `FASTVIDEO_WAN_VAE` from `settings` (a load's
    /// snapshot).
    pub fn from_settings(settings: &dyn Source) -> Result<Self> {
        match settings
            .env_var("FASTVIDEO_WAN_VAE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "" | "auto" => Ok(Self::Auto),
            "full" | "wan" | "vae" | "official" => Ok(Self::Full),
            "taehv" | "tae" | "tiny" => Ok(Self::Taehv),
            other => Err(PipelineError::Message(format!(
                "FASTVIDEO_WAN_VAE={other}: expected auto, full or taehv"
            ))),
        }
    }
}

/// `FASTVIDEO_DEVICE_STATS=1`: log host↔device transfer counts after `generate()`.
fn log_device_stats_if_enabled() {
    if !super::envflag::bool_flag("FASTVIDEO_DEVICE_STATS", false) {
        return;
    }
    let s = super::stats::snapshot();
    super::log::info(format_args!(
        "device stats: h2d {} ({} MiB) d2h {} ({} MiB) kernel launches {} host fallbacks {:?}",
        s.h2d_count,
        s.h2d_bytes >> 20,
        s.d2h_count,
        s.d2h_bytes >> 20,
        s.launches,
        s.host_fallbacks
    ));
}

#[derive(Debug, Error)]
pub enum PipelineError {
    #[error(transparent)]
    Tensor(#[from] TensorError),
    #[error("{0}")]
    Message(String),
    /// A [`crate::hooks::CancelToken`] was tripped; the run stopped at the
    /// next step or decode chunk.
    #[error("cancelled")]
    Cancelled,
}

impl PipelineError {
    pub fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled)
    }
}

pub type Result<T> = std::result::Result<T, PipelineError>;

fn cuda_context_live() -> bool {
    #[cfg(feature = "cuda")]
    {
        super::device::global_device().is_some()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

#[derive(Debug, Clone)]
pub struct GenerateConfig {
    pub prompt: String,
    pub negative_prompt: String,
    pub height: usize,
    pub width: usize,
    pub num_frames: usize,
    pub num_inference_steps: usize,
    pub guidance_scale: f32,
    pub seed: u64,
    pub output_dir: String,
    pub tiny: bool,
    pub is_dmd: bool,
    /// TurboWan rCM sampler.
    pub is_rcm: bool,
    pub flow_shift: f64,
    pub dmd_steps: Option<Vec<i32>>,
    /// rCM `sigma_max` (T2V 80 / I2V 200).
    pub rcm_sigma_max: Option<f64>,
    pub tokenizer_path: Option<String>,
    /// First-frame path for I2V (PNG/JPEG).
    pub image_path: Option<String>,
    /// Control / reference video or frame for Fun Control / Lucy (PNG/JPEG).
    pub control_path: Option<String>,
    /// Wan 2.2 low-noise CFG. Falls back to `guidance_scale`.
    pub guidance_scale_2: Option<f32>,
    pub boundary_ratio: Option<f32>,
    /// When true, mux PNG frames to `output.mp4` via ffmpeg if available.
    pub save_video: bool,
    pub fps: u32,
    /// Directory of the UMT5 prompt cache (`None`: encode every request).
    /// Entries are keyed by prompt, tokenizer, text length and encoder
    /// weights; a damaged entry is a miss (`rt::prompt_cache`, ADR-0021).
    pub text_cache: Option<std::path::PathBuf>,
}

impl Default for GenerateConfig {
    fn default() -> Self {
        Self {
            prompt: "a cat walking".into(),
            negative_prompt: String::new(),
            height: 480,
            width: 832,
            num_frames: 81,
            num_inference_steps: 50,
            guidance_scale: 5.0,
            seed: 42,
            output_dir: "out".into(),
            tiny: false,
            is_dmd: false,
            is_rcm: false,
            flow_shift: 5.0,
            dmd_steps: None,
            rcm_sigma_max: None,
            tokenizer_path: None,
            image_path: None,
            control_path: None,
            guidance_scale_2: None,
            boundary_ratio: None,
            save_video: false,
            fps: 16,
            text_cache: None,
        }
    }
}

/// Transformer weights that stand in for the root's own: `high` for
/// `transformer/` (the only DiT, or the A14B's high-noise expert), `low` for
/// `transformer_2/`. A `low` makes the load a two-expert one.
#[derive(Default)]
struct DitMaps {
    high: Option<WeightMap>,
    low: Option<WeightMap>,
}

/// Which heavy components [`WanPipeline::load_with`] materializes.
#[derive(Debug, Clone, Copy)]
pub struct LoadParts {
    /// UMT5-XXL (~21GB F32 on disk). Skip it when prompt embeddings are
    /// precomputed (see [`WanPipeline::denoise`]): it is by far the largest
    /// component and the only one a validation run on a 24GB card can't hold.
    pub text_encoder: bool,
}

impl Default for LoadParts {
    fn default() -> Self {
        Self { text_encoder: true }
    }
}

/// Per-step progress passed to a [`WanPipeline::denoise`] observer. The
/// observer runs after each step's latent update; returning `Err` aborts the
/// run immediately (fail-fast on NaN, time budget, etc.).
pub struct DenoiseStep<'a> {
    /// 0-based step index.
    pub index: usize,
    pub total: usize,
    pub timestep: f32,
    pub latents: &'a CudaTensor,
    /// The causal block this step belongs to (SF-Wan block rollout), else
    /// `None`. `index` / `total` still count every block's steps.
    pub block: Option<usize>,
}

pub type StepObserver<'o> = dyn FnMut(&DenoiseStep<'_>) -> Result<()> + 'o;

/// Where one [`WanPipeline::generate_to`] call spent its time (seconds).
#[derive(Debug, Clone, Default)]
pub struct WanTimings {
    /// Prompt conditioning (UMT5, or a cache read).
    pub text_s: f64,
    pub denoise_s: f64,
    /// Per denoise step (each step ends with a device sync).
    pub step_s: Vec<f64>,
    /// Decode through the finished mp4: decoder, RGB packing, writer
    /// hand-off and the mp4 tail. PNG frames are not in it.
    pub decode_s: f64,
    /// Decoder compute alone (GPU time between chunk hand-offs).
    pub vae_s: f64,
    /// RGB8 packing plus the copy down.
    pub rgb_s: f64,
    /// Drain-thread time blocked in [`VideoWriter::push`].
    pub push_s: f64,
    /// Decode-thread time blocked on the hand-off queue.
    pub wait_s: f64,
    /// From the last frame handed over to ffmpeg's exit.
    pub encode_s: f64,
    /// PNG frames, written after the mp4.
    pub write_s: f64,
    /// The opt-in V2A sidecar (`FASTVIDEO_WAN_AUDIO=mmaudio`,
    /// `crate::mmaudio::sidecar`): read-back, MMAudio and the AAC mux,
    /// after the mp4 and before the PNGs. 0 when off.
    pub audio_s: f64,
    /// Of `audio_s`: MMAudio itself (features through vocoder).
    pub audio_generate_s: f64,
    /// Seconds of audio produced.
    pub audio_clip_s: f64,
    /// The opt-in lip-sync sidecar (`FASTVIDEO_WAN_LIPSYNC=<wav>`,
    /// `crate::musetalk::sidecar`): read-back, MuseTalk dub and the
    /// speech mux, after the mp4 and before the PNGs. 0 when off.
    pub lipsync_s: f64,
    /// Of `lipsync_s`: the dub itself (face+audio+unet+blend stages).
    pub lipsync_generate_s: f64,
    /// Seconds of dubbed video produced.
    pub lipsync_clip_s: f64,
}

/// What [`WanPipeline::generate_to`] produced.
#[derive(Debug, Clone)]
pub struct WanOutput {
    pub frames: usize,
    pub frame_paths: Vec<String>,
    pub mp4: Option<String>,
    /// `taehv` or `wan-vae`.
    pub decoder: &'static str,
    /// `hit`, `miss` or `off`.
    pub text_cache: &'static str,
    pub timings: WanTimings,
}

pub struct WanPipeline {
    text: Option<Umt5Encoder>,
    dit: WanTransformer3D,
    dit_2: Option<WanTransformer3D>,
    vae: AutoencoderKlWan,
    /// `FASTVIDEO_TAEHV_WEIGHTS=<dir>`: decode through the tiny autoencoder
    /// instead of the Wan VAE. Loaded alongside rather than instead of it, so
    /// the Wan VAE stays available and the choice is per-decode.
    taehv: Option<super::taehv::TaeHv>,
    /// TAEHV came from `FASTVIDEO_TAEHV_WEIGHTS` (used for every request)
    /// rather than the default search (used by the distilled presets).
    taehv_explicit: bool,
    vae_choice: WanVaeChoice,
    /// `text_encoder/` of the checkpoint (the text-cache key reads it).
    text_dir: Option<std::path::PathBuf>,
    text_identity: std::sync::OnceLock<[u8; 32]>,
    clip: Option<ClipVision>,
    /// The 36-channel I2V models' conditioning encoder, which runs Diffusers'
    /// chunked encode over the whole clip ([`Self::encode_i2v_condition`]).
    i2v_encoder: Option<Wan21ChunkedEncoder>,
    tiny: bool,
    boundary_ratio: Option<f32>,
    /// Wan 2.2 A14B: both experts resident, or swapped at the boundary
    /// (`fastvideo_models::wan::moe`). `None` for single-DiT models.
    moe: Option<fastvideo_models::wan::moe::MoePlan>,
    /// Preset name for clear errors (Fun Control / Lucy).
    preset: String,
    /// A recipe-bound sampler override ([`Self::set_step_distill`]).
    step_distill: Option<StepDistill>,
}

/// LightX2V's `WanStepDistillScheduler` (the LongLive-Plug Wan2.1-14B
/// few-step card's `inference_config.json`): train timesteps warped onto the
/// shift-`shift` 1000-point table (the Self-Forcing table: `1000, 937.5,
/// 833.3, 625` for `[1000, 750, 500, 250]` at shift 5), one conditional pass
/// per step, and a deterministic Euler update `x' = x + (sigma' - sigma) v`
/// (`sigma' = 0` on the last step, which leaves `x0 = x - sigma v`).
#[derive(Debug, Clone, PartialEq)]
pub struct StepDistill {
    pub timesteps: Vec<i32>,
    pub shift: f64,
}

impl WanPipeline {
    /// Zero-weight tiny graph with eager DiT + VAE decode.
    pub fn tiny() -> Self {
        Self {
            text: Some(Umt5Encoder::zeros(Umt5Config::tiny())),
            dit: WanTransformer3D::zeros(WanVideoArchConfig::tiny()),
            dit_2: None,
            vae: AutoencoderKlWan::zeros(WanVaeConfig::tiny()),
            taehv: None,
            taehv_explicit: false,
            vae_choice: WanVaeChoice::Auto,
            text_dir: None,
            text_identity: Default::default(),
            clip: None,
            i2v_encoder: None,
            tiny: true,
            boundary_ratio: None,
            moe: None,
            preset: "tiny".into(),
            step_distill: None,
        }
    }

    /// T2V pipeline from already-built components (e.g. seeded random weights
    /// for parity tests). Uses real latent-shape logic, unlike [`Self::tiny`].
    pub fn from_parts(
        text: Option<Umt5Encoder>,
        dit: WanTransformer3D,
        vae: AutoencoderKlWan,
    ) -> Self {
        let boundary_ratio = dit.cfg.boundary_ratio;
        Self {
            text,
            dit,
            dit_2: None,
            vae,
            taehv: None,
            taehv_explicit: false,
            vae_choice: WanVaeChoice::Auto,
            text_dir: None,
            text_identity: Default::default(),
            clip: None,
            i2v_encoder: None,
            tiny: false,
            boundary_ratio,
            moe: None,
            preset: "custom".into(),
            step_distill: None,
        }
    }

    /// Load Diffusers layout using a registry preset (arch-aware).
    pub fn load(root: &Path, preset: &str) -> Result<Self> {
        Self::load_with(root, preset, LoadParts::default())
    }

    /// [`Self::load`] with control over which components are materialized.
    pub fn load_with(root: &Path, preset: &str, parts: LoadParts) -> Result<Self> {
        Self::load_with_dit(root, preset, parts, None)
    }

    /// [`Self::load_with`] with the transformer's weights from `dit` (a
    /// Diffusers-named map, e.g. `wan::longlive::load_transformer_map`)
    /// instead of `<root>/transformer`; the rest of the tree (text encoder,
    /// VAE, TAEHV) as usual.
    ///
    /// The load's settings are captured when it starts
    /// ([`Self::load_with_settings`]).
    pub fn load_with_dit(
        root: &Path,
        preset: &str,
        parts: LoadParts,
        dit: Option<WeightMap>,
    ) -> Result<Self> {
        Self::load_with_settings(root, preset, parts, dit, &Snapshot::capture())
    }

    /// [`Self::load_with`] with both experts of a Wan 2.2 A14B from `high`
    /// and `low` (Diffusers-named maps, e.g. [`super::experts::open_original`]
    /// of LightX2V's two files) instead of `<root>/transformer` and
    /// `<root>/transformer_2`. `root` gives the rest: a Wan 2.1 tree's text
    /// encoder, tokenizer and VAE, which the A14B shares.
    pub fn load_with_experts(
        root: &Path,
        preset: &str,
        parts: LoadParts,
        high: WeightMap,
        low: WeightMap,
    ) -> Result<Self> {
        if !WanVideoArchConfig::from_preset(preset).is_moe() {
            return Err(PipelineError::Message(format!(
                "preset {preset} has one transformer, not a high- and a low-noise expert"
            )));
        }
        let dits = DitMaps {
            high: Some(high),
            low: Some(low),
        };
        Self::load_maps(root, preset, parts, dits, &Snapshot::capture())
    }

    /// [`Self::load_with_dit`] with its `FASTVIDEO_*` settings from
    /// `settings`, a snapshot of the readers taken when the load starts
    /// (`docs/adr/0010-settings-layer.md`): the reads below take it as a
    /// parameter, and while the load runs this thread's readers serve it to
    /// the code the load calls ([`Snapshot::scope`]). The techniques-layer
    /// settings Wan reads are the ones `techniques::registry::wan_spec`
    /// declares.
    pub fn load_with_settings(
        root: &Path,
        preset: &str,
        parts: LoadParts,
        dit: Option<WeightMap>,
        settings: &Snapshot,
    ) -> Result<Self> {
        let dits = DitMaps {
            high: dit,
            low: None,
        };
        Self::load_maps(root, preset, parts, dits, settings)
    }

    fn load_maps(
        root: &Path,
        preset: &str,
        parts: LoadParts,
        dits: DitMaps,
        settings: &Snapshot,
    ) -> Result<Self> {
        let _load_scope = settings.scope();
        // The DiT runs bf16 activations as FastVideo does (`dit_precision`
        // bf16); UMT5 and the VAE keep f32 (`text_encoder_precisions` /
        // `vae_precision` fp32), see umt5.rs / vae.rs. FASTVIDEO_BF16_ACT=0
        // restores f32 activations everywhere.
        crate::rt::tensor::default_bf16_activations();
        let mut cfg = WanVideoArchConfig::from_preset(preset);
        if cfg.causal {
            // Diagnostic: FASTVIDEO_WAN_CAUSAL_FPB=1 with FASTVIDEO_WAN_CAUSAL_AR=0
            // is the per-frame whole-clip mask this port ran before it
            // followed FastVideo's blocks.
            cfg.num_frames_per_block = settings
                .usize_flag("FASTVIDEO_WAN_CAUSAL_FPB", cfg.num_frames_per_block)
                .max(1);
        }
        // A two-expert checkpoint (Wan 2.2 A14B) is 2 x 57 GB of f32 on
        // disk. The eager map copies a whole directory into host memory and
        // the first one is held for the whole load, so with UMT5 and the
        // mapped shards the host peak passed a 188 GB container limit (sol-bench
        // phase B, exit 137). Its experts are opened lazily instead: tensors stay
        // in the mapped shards and go to the device one at a time as bf16, the
        // same bits the eager path uploads (`weights::fill_bf16`).
        // A one-DiT checkpoint is opened lazily too while the weights are still
        // streaming from R2 (`FASTVIDEO_STREAMING_FETCH=1`): its views wait per
        // part of the file, so the DiT loads under the fetch instead of after it
        // (ready 3.8 s after the last byte vs ~82 s eager, the same output bytes:
        // docs/ops/r2-bench-2026-10-13-wan-lazy.md). `FASTVIDEO_WAN_DIT_LAZY=1`
        // opens it lazily in any case, `=0` keeps any checkpoint on the eager path.
        let two_experts = dits.low.is_some() || root.join("transformer_2").is_dir();
        let streaming = fastvideo_loader::stream::streaming_fetch_from(settings);
        let lazy_dit = settings.bool_flag("FASTVIDEO_WAN_DIT_LAZY", two_experts || streaming);
        let open_dit = |dir: &Path| -> Result<WeightMap> {
            Ok(if lazy_dit {
                WeightMap::open(dir)?
            } else {
                WeightMap::from_dir(dir)?
            })
        };
        let dit = match dits.high {
            Some(map) => map,
            None => open_dit(&root.join("transformer"))?,
        };
        // The VAE's own config.json (Wan 2.2 TI2V-5B: 48 channels, 16×
        // spatial, residual blocks, patchify 2); the preset's built-in
        // config when the file is missing.
        let vae_cfg = match WanVaeConfig::from_dir(&root.join("vae")) {
            Ok(c) => c,
            Err(e) => {
                let c = if cfg.out_channels == 48 {
                    WanVaeConfig::wan_2_2()
                } else {
                    WanVaeConfig::wan_2_1()
                };
                super::log::info(format_args!(
                    "vae config: {e}; using the built-in {}-channel config",
                    c.z_dim
                ));
                c
            }
        };
        if vae_cfg.z_dim != cfg.out_channels {
            return Err(PipelineError::Message(format!(
                "VAE z_dim {} does not match the DiT's {} output channels",
                vae_cfg.z_dim, cfg.out_channels
            )));
        }
        let vae = WeightMap::from_dir(&root.join("vae"))?;
        let text_dir = if root.join("text_encoder").is_dir() {
            root.join("text_encoder")
        } else {
            root.join("text_encoder_2")
        };
        let text = if parts.text_encoder {
            let map = WeightMap::from_dir(&text_dir)?;
            Some(Umt5Encoder::load(Umt5Config::xxl(), &map)?)
        } else {
            None
        };
        let text_dir = Some(text_dir);

        // Where the DiT blocks live. A two-expert checkpoint (Wan 2.2 A14B)
        // keeps both resident when the device has room after the text
        // encoder, else parks both in pinned host memory and swaps them at
        // the boundary (`FASTVIDEO_WAN_MOE`). `FASTVIDEO_DIT_OFFLOAD=streamed`
        // streams any Wan DiT layer by layer instead.
        let offload = super::offload::DitOffload::from_settings_or(settings, None)
            .map_err(PipelineError::Message)?;
        let (residency, moe) = if offload == super::offload::DitOffload::Streamed {
            (WanBlockResidency::Streamed, None)
        } else if two_experts {
            use fastvideo_models::wan::moe::{self, MoePlan, MoeResidency};
            let asked = MoeResidency::from_settings(settings).map_err(PipelineError::Message)?;
            let expert = moe::expert_bf16_bytes(&cfg);
            let free = super::device::free_memory().map(|(f, _)| f);
            let plan = asked.resolve(expert, moe::headroom_bytes_from(settings), free);
            super::log::info(format_args!(
                "wan moe: {asked:?} -> {} (expert {:.1} GiB bf16, {} free after the text encoder)",
                plan.as_str(),
                expert as f64 / f64::from(1u32 << 30),
                free.map_or("unknown".into(), |f| format!(
                    "{:.1} GiB",
                    f as f64 / f64::from(1u32 << 30)
                )),
            ));
            let r = match plan {
                MoePlan::Both => WanBlockResidency::Resident,
                MoePlan::Swap => WanBlockResidency::Parked,
            };
            (r, Some(plan))
        } else {
            (WanBlockResidency::Resident, None)
        };
        let dit_2 = if two_experts {
            let map = match dits.low {
                Some(map) => map,
                None => open_dit(&root.join("transformer_2"))?,
            };
            Some(WanTransformer3D::load_with_residency(
                cfg.clone(),
                &map,
                residency,
            )?)
        } else {
            None
        };

        let clip = if root.join("image_encoder").is_dir() && cfg.is_i2v() {
            let map = WeightMap::from_dir(&root.join("image_encoder"))?;
            Some(ClipVision::load(ClipVisionConfig::vit_h_14(), &map)?)
        } else {
            None
        };

        let i2v_encoder = if cfg.is_i2v() {
            Some(Wan21ChunkedEncoder::load(&vae)?)
        } else {
            None
        };

        let boundary_ratio = cfg.boundary_ratio;
        let vae_choice = WanVaeChoice::from_settings(settings)?;
        // taew2_1 decodes the 16-channel Wan 2.1 latent space, taew2_2 the
        // 48-channel Wan 2.2 one.
        let tae_arch = taehv_arch(vae_cfg.z_dim);
        let mut taehv = load_taehv(tae_arch, settings)?;
        let taehv_explicit = taehv.is_some();
        if taehv.is_none() && matches!(vae_cfg.z_dim, 16 | 48) && vae_choice != WanVaeChoice::Full {
            for dir in default_taehv_dirs(root, settings) {
                if !dir.join(tae_arch.file_name()).is_file() {
                    continue;
                }
                match open_taehv(&dir, tae_arch) {
                    Ok(t) => {
                        super::log::info(format_args!(
                            "taehv available for the distilled presets ({})",
                            dir.display()
                        ));
                        taehv = Some(t);
                        break;
                    }
                    Err(e) => {
                        super::log::info(format_args!("taehv at {} not loaded: {e}", dir.display()))
                    }
                }
            }
        }
        if vae_choice == WanVaeChoice::Taehv && taehv.is_none() {
            return Err(PipelineError::Message(format!(
                "FASTVIDEO_WAN_VAE=taehv but no {} (FASTVIDEO_TAEHV_WEIGHTS, or one of {:?}; scripts/gpu/fetch_taehv.sh)",
                tae_arch.file_name(),
                default_taehv_dirs(root, settings)
            )));
        }
        let dit = WanTransformer3D::load_with_residency(cfg, &dit, residency)?;
        super::log::info(format_args!(
            "wan load: host peak RSS {} ({} dit{})",
            super::hostmem::peak_rss_human(),
            if lazy_dit { "lazy" } else { "eager" },
            if two_experts { " x2" } else { "" },
        ));
        Ok(Self {
            text,
            dit,
            dit_2,
            vae: AutoencoderKlWan::load(vae_cfg, &vae)?,
            taehv,
            taehv_explicit,
            vae_choice,
            text_dir,
            text_identity: Default::default(),
            clip,
            i2v_encoder,
            tiny: false,
            boundary_ratio,
            moe,
            preset: preset.to_string(),
            step_distill: None,
        })
    }

    /// Wan 2.2 A14B placement (`both` / `swap`), `None` for one DiT.
    pub fn moe_plan(&self) -> Option<&'static str> {
        self.moe.map(|p| p.as_str())
    }

    /// Where the (high-noise) DiT's blocks live.
    pub fn dit_residency(&self) -> &'static str {
        self.dit.block_residency().as_str()
    }

    /// Log and reset the block-copy statistics of both experts (streamed or
    /// parked DiTs; resident ones have none).
    pub fn report_offload(&self, what: &str) {
        self.dit.report_offload(what);
        if let Some(low) = &self.dit_2 {
            low.report_offload(what);
        }
    }

    /// Run every request on LightX2V's step-distill Euler sampler (a
    /// LongLive-Plug recipe whose adapters were distilled for it), or clear
    /// it with `None`. Guidance is 1.0 (one conditional pass per step)
    /// whatever the request says.
    pub fn set_step_distill(&mut self, sampler: Option<StepDistill>) {
        self.step_distill = sampler;
    }

    /// Backward-compatible 1.3B load.
    pub fn load_1_3b(root: &Path) -> Result<Self> {
        Self::load(root, "wan_t2v_1_3b")
    }

    /// `[neg, prompt]` UMT5 embeddings padded to `text_len`: `[2, text_len, 4096]`.
    pub fn encode_prompt_embeds(&self, cfg: &GenerateConfig) -> Result<CudaTensor> {
        Ok(self.encode_text(cfg, true)?.0)
    }

    /// Whether a request's sampler reads the negative prompt at all: the
    /// distilled samplers run one conditional pass, and a guidance scale of
    /// exactly 1 cancels the unconditional branch.
    fn needs_negative(cfg: &GenerateConfig) -> bool {
        let unit = |g: f32| (g - 1.0).abs() < 1e-6;
        !(cfg.is_dmd
            || cfg.is_rcm
            || (unit(cfg.guidance_scale) && cfg.guidance_scale_2.is_none_or(unit)))
    }

    /// UMT5 of one text, `[1, tokens, 4096]` unpadded, through the disk cache
    /// when `cfg.text_cache` names one. Returns whether it was a hit.
    fn encode_one(
        &self,
        text: &Umt5Encoder,
        cfg: &GenerateConfig,
        ids: &[u32],
        prompt: &str,
    ) -> Result<(CudaTensor, bool)> {
        const WIDTH: usize = 4096;
        let Some(dir) = cfg.text_cache.as_deref() else {
            return Ok((text.forward(ids, 1, ids.len())?, false));
        };
        let key = self.text_cache_key(cfg, prompt)?;
        let (entry, hit) =
            prompt_cache::tokens_width::get_or_compute(dir, &key, ids, WIDTH, || {
                text.forward(ids, 1, ids.len())?
                    .host_cow()
                    .map(|h| h.into_owned())
            })
            .map_err(PipelineError::from)?;
        Ok((
            CudaTensor::from_vec(entry.data, vec![1, ids.len(), WIDTH])?.to_device()?,
            hit,
        ))
    }

    /// The disk-cache key of `prompt` ([`prompt_cache::WAN_KEY`]): the text,
    /// `tokenizer.json`, the padded length and an identity of the UMT5
    /// weights ([`prompt_cache::identity::files_head`]: file names, sizes and
    /// each file's first 256 KiB: the safetensors header and the start of the
    /// data) and, since B4c2, the [`prompt_cache::Numerics`] of the encode.
    fn text_cache_key(&self, cfg: &GenerateConfig, prompt: &str) -> Result<[u8; 32]> {
        let identity = self
            .text_identity
            .get_or_init(|| prompt_cache::identity::files_head(self.text_dir.as_deref()));
        // tokenizer.json is ~16 MB: hash it once per path per process.
        static TOKENIZER_SHA: std::sync::OnceLock<
            std::sync::Mutex<std::collections::HashMap<String, [u8; 32]>>,
        > = std::sync::OnceLock::new();
        let memo = || {
            TOKENIZER_SHA
                .get_or_init(Default::default)
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        };
        let path = cfg.tokenizer_path.clone().unwrap_or_default();
        let known = memo().get(&path).copied();
        let tokenizer_sha = match known {
            Some(s) => s,
            None => {
                let bytes = if path.is_empty() {
                    Vec::new()
                } else {
                    std::fs::read(&path)
                        .map_err(|e| PipelineError::Message(format!("tokenizer: {e}")))?
                };
                let s = prompt_cache::sha256(&bytes);
                memo().insert(path, s);
                s
            }
        };
        // The GEMM math, card and activations this encode runs with
        // (ADR-0021 "B4c2", gap 3): resolved by the live device context.
        Ok(wan_text_key(
            prompt,
            &tokenizer_sha,
            self.dit.cfg.text_len,
            identity,
            &umt5_numerics(),
        ))
    }

    /// Prompt embeddings, `[neg, prompt]` or (`with_negative` false) the
    /// prompt alone, padded to `text_len`; and `hit` / `miss` / `off` for the
    /// disk cache.
    fn encode_text(
        &self,
        cfg: &GenerateConfig,
        with_negative: bool,
    ) -> Result<(CudaTensor, &'static str)> {
        let text_len = self.dit.cfg.text_len;
        let text = self.text.as_ref().ok_or_else(|| {
            PipelineError::Message(
                "text encoder not loaded (LoadParts::text_encoder=false); pass precomputed embeddings"
                    .into(),
            )
        })?;
        if let Some(tokenizer) = cfg.tokenizer_path.as_ref() {
            let (prompt_ids, prompt_len) = tokenize_prompt(tokenizer, &cfg.prompt, text_len)?;
            let (prompt_embeds, mut hit) = self.encode_one(text, cfg, &prompt_ids, &cfg.prompt)?;
            let prompt_embeds = pad_prompt_embeds(&prompt_embeds, &[prompt_len], text_len)?;
            let embeds = if with_negative {
                let (neg_ids, neg_len) =
                    tokenize_prompt(tokenizer, &cfg.negative_prompt, text_len)?;
                let (neg_embeds, neg_hit) =
                    self.encode_one(text, cfg, &neg_ids, &cfg.negative_prompt)?;
                hit &= neg_hit;
                let neg_embeds = pad_prompt_embeds(&neg_embeds, &[neg_len], text_len)?;
                CudaTensor::cat(&[&neg_embeds, &prompt_embeds], 0)?
            } else {
                prompt_embeds
            };
            let state = match (cfg.text_cache.is_some(), hit) {
                (false, _) => "off",
                (true, true) => "hit",
                (true, false) => "miss",
            };
            return Ok((embeds, state));
        }
        if self.tiny {
            let seq = text_len.min(8);
            let dummy: Vec<u32> = (0..seq).map(|i| (i % 10) as u32).collect();
            let prompt_embeds = text.forward(&dummy, 1, seq)?;
            let neg_embeds = prompt_embeds.clone();
            let prompt_embeds = pad_prompt_embeds(&prompt_embeds, &[seq], text_len)?;
            let neg_embeds = pad_prompt_embeds(&neg_embeds, &[seq], text_len)?;
            return Ok((CudaTensor::cat(&[&neg_embeds, &prompt_embeds], 0)?, "off"));
        }
        Err(PipelineError::Message(
            "real generate needs tokenizer.json next to the Diffusers weights".into(),
        ))
    }

    /// The 20 conditioning channels of a 36-channel I2V DiT, `(mask, latent)`:
    /// the clip `[image, 0, 0, …]` through the VAE encoder, normalized, and a
    /// mask that is 1 on latent frame 0 (Diffusers
    /// `WanImageToVideoPipeline.prepare_latents`).
    ///
    /// Latent frames 1.. are the encoding of mid-grey frames that follow the
    /// image, not zeros: the causal encoder carries the image into them, and
    /// the DiT was trained on that.
    fn encode_i2v_condition(
        &self,
        image_path: &str,
        height: usize,
        width: usize,
        z_t: usize,
        z_h: usize,
        z_w: usize,
    ) -> Result<(CudaTensor, CudaTensor)> {
        let encoder = self.i2v_encoder.as_ref().ok_or_else(|| {
            PipelineError::Message(format!("preset {}: no I2V encoder loaded", self.preset))
        })?;
        let image = load_rgb_frame(image_path, height, width)?.to_device()?;
        let encoded = encoder.encode_opening_frame(&image, z_t)?;
        let latent = self.vae.normalize_latents(&encoded)?;
        if latent.shape[2..] != [z_t, z_h, z_w] {
            return Err(PipelineError::Message(format!(
                "I2V condition latent {:?} does not match the {z_t}x{z_h}x{z_w} latent grid",
                latent.shape
            )));
        }
        let mask = CudaTensor::from_vec(
            i2v_first_frame_mask(z_t, z_h, z_w),
            vec![1, 4, z_t, z_h, z_w],
        )?;
        Ok((mask.to_device()?, latent.to_device()?))
    }

    /// Wan 2.2 TI2V first-frame condition: the image (resized to the
    /// request) through the VAE encoder, normalized to DiT space —
    /// `[1, 48, 1, H/16, W/16]` (Diffusers `WanImageToVideoPipeline` with
    /// `expand_timesteps`, FastVideo `WanFirstFrameEncodingStage`).
    fn encode_first_frame(
        &self,
        image_path: &str,
        height: usize,
        width: usize,
        z_h: usize,
        z_w: usize,
    ) -> Result<CudaTensor> {
        let video = load_rgb_frame(image_path, height, width)?;
        let encoded = self.vae.encode_video(&video)?;
        let latent = self.vae.normalize_latents(&encoded)?.narrow(2, 0, 1)?;
        if latent.shape[3] != z_h || latent.shape[4] != z_w {
            return Err(PipelineError::Message(format!(
                "TI2V first-frame latent {:?} does not match the {z_h}x{z_w} latent grid",
                latent.shape
            )));
        }
        Ok(latent.to_device()?)
    }

    /// Whether `cfg` runs Wan 2.2 TI2V image-to-video: a 48-channel
    /// text-and-image DiT (same width in and out), the Wan 2.2 VAE, an image.
    fn is_ti2v(&self, cfg: &GenerateConfig) -> bool {
        !self.tiny
            && cfg.image_path.is_some()
            && self.vae.cfg.is_residual
            && self.dit.cfg.in_channels == self.dit.cfg.out_channels
            && self.preset != "lucy_edit_dev"
    }

    /// Generate one clip into `cfg.output_dir`; returns the PNG frame paths.
    /// See [`Self::generate_to`].
    pub fn generate(&mut self, cfg: &GenerateConfig) -> Result<Vec<String>> {
        let out = self.generate_to(cfg, Path::new(&cfg.output_dir), cfg.save_video)?;
        Ok(out.frame_paths)
    }

    /// One request end to end: text, denoise, then a streamed decode. Each
    /// decoded chunk is packed to RGB8 on the device and handed to a
    /// [`VideoWriter`] (through the H3 / LTX frame drain) while the decoder
    /// works on the next one. The mp4 (when `mp4`) is finished inside the
    /// decode time; the `frame-NNN.png` files are written after it
    /// (`timings.write_s`).
    pub fn generate_to(
        &self,
        cfg: &GenerateConfig,
        out_dir: &Path,
        mp4: bool,
    ) -> Result<WanOutput> {
        self.generate_to_with_hooks(cfg, out_dir, mp4, Hooks::NONE)
    }

    /// [`Self::generate_to`] with cancellation and progress (serve E1): stage
    /// events at text / denoise / video decode, one per denoise step (with
    /// the causal block on the SF-Wan path), one per decoded chunk. A tripped
    /// token stops at the next of those with [`PipelineError::Cancelled`] and
    /// hands the pool back.
    pub fn generate_to_with_hooks(
        &self,
        cfg: &GenerateConfig,
        out_dir: &Path,
        mp4: bool,
        hooks: Hooks<'_>,
    ) -> Result<WanOutput> {
        let out = self.generate_to_hooked(cfg, out_dir, mp4, hooks);
        if matches!(&out, Err(e) if e.is_cancelled()) {
            super::device::trim_pool().map_err(|e| PipelineError::Message(e.to_string()))?;
        }
        out
    }

    fn generate_to_hooked(
        &self,
        cfg: &GenerateConfig,
        out_dir: &Path,
        mp4: bool,
        hooks: Hooks<'_>,
    ) -> Result<WanOutput> {
        let _gen = super::log::StepTimer::start("generate");
        let needs_control = matches!(
            self.preset.as_str(),
            "wan_fun_1_3b_control" | "lucy_edit_dev"
        ) && !self.tiny;
        if needs_control && cfg.control_path.is_none() && cfg.image_path.is_none() {
            return Err(PipelineError::Message(format!(
                "preset `{}` needs --control <png|jpeg> (or --image) for control/edit \
                 conditioning. Pass a reference frame to enable the Fun Control / Lucy path.",
                self.preset
            )));
        }

        let (z_c, z_t, z_h, z_w) = self.latent_shape(cfg);
        super::log::info(format_args!(
            "generate preset={} tiny={} {}x{} frames={} steps={} dmd={} rcm={} latent=1x{}x{}x{}x{} \
             nvfp4={} resident={} cuda={}",
            self.preset,
            self.tiny,
            cfg.width,
            cfg.height,
            cfg.num_frames,
            cfg.num_inference_steps,
            cfg.is_dmd,
            cfg.is_rcm,
            z_c,
            z_t,
            z_h,
            z_w,
            fastvideo_models::nvfp4::from_env()
                .map(|r| r.as_str())
                .unwrap_or("off"),
            super::resident::residency_enabled(),
            cuda_context_live(),
        ));
        if cfg.is_rcm {
            warn_sla_backend();
        }
        let control_src = cfg
            .control_path
            .as_ref()
            .or(cfg.image_path.as_ref())
            .map(|s| s.as_str());

        let i2v = !self.tiny && self.dit.cfg.in_channels > self.dit.cfg.out_channels;
        let ti2v = self.is_ti2v(cfg);
        if i2v && cfg.image_path.is_none() && control_src.is_none() {
            return Err(PipelineError::Message(
                "I2V generate needs --image <png|jpeg> for 36-channel latent packing".into(),
            ));
        }

        let mut latents = self.initial_latents(cfg)?;

        let i2v_pack = if i2v {
            let image = cfg
                .image_path
                .as_deref()
                .or(control_src)
                .ok_or_else(|| PipelineError::Message("missing --image".into()))?;
            Some(self.encode_i2v_condition(image, cfg.height, cfg.width, z_t, z_h, z_w)?)
        } else if needs_control {
            // Fun Control / Lucy with T2V-width DiT: inject control into first latent frame.
            let path = control_src.ok_or_else(|| {
                PipelineError::Message("control/lucy needs --control or --image".into())
            })?;
            let first = self.encode_first_frame(path, cfg.height, cfg.width, z_h, z_w)?;
            // first is [1,C,1,H,W] with C==z_c typically after VAE; blend frame 0.
            if first.shape.get(1).copied() == Some(z_c) {
                let rest = if z_t > 1 {
                    latents.narrow(2, 1, z_t - 1)?
                } else {
                    CudaTensor::zeros(&[1, z_c, 0, z_h, z_w])
                };
                latents = if z_t > 1 {
                    CudaTensor::cat(&[&first, &rest], 2)?
                } else {
                    first
                };
            }
            None
        } else {
            None
        };

        // TI2V: the image's latent replaces latent frame 0 (and its tokens
        // run at timestep 0) for the whole denoise.
        let first_frame = match (ti2v, cfg.image_path.as_deref()) {
            (true, Some(image)) => {
                Some(self.encode_first_frame(image, cfg.height, cfg.width, z_h, z_w)?)
            }
            _ => None,
        };

        let clip_tokens = match (&self.clip, cfg.image_path.as_ref()) {
            (Some(clip), Some(path)) => Some(clip.encode_image_file(path)?),
            _ => None,
        };

        let mut timings = WanTimings::default();
        hooks.stage(Stage::Text, 0)?;
        let timer = std::time::Instant::now();
        let (mut encoder_hs, text_cache) = self.encode_text(cfg, Self::needs_negative(cfg))?;
        if self.dit.cfg.causal && super::dump::enabled() {
            super::dump::tensor("text_hidden", &encoder_hs)?;
        }
        if self.dit.cfg.causal && super::inject::text_enabled() && encoder_hs.shape[0] == 1 {
            if let Some(v) = super::inject::load_numel("text_hidden", encoder_hs.numel())? {
                encoder_hs = CudaTensor::from_vec(v, encoder_hs.shape.clone())?.to_device()?;
            }
        }
        timings.text_s = timer.elapsed().as_secs_f64();
        hooks.stage(Stage::Denoise, 0)?;
        let timer = std::time::Instant::now();
        let mut last = std::time::Instant::now();
        let mut step_s = Vec::new();
        let mut record = |s: &DenoiseStep<'_>| -> Result<()> {
            step_s.push(last.elapsed().as_secs_f64());
            last = std::time::Instant::now();
            hooks.step(Stage::Denoise, s.index + 1, s.total, s.block)
        };
        let latents = self.denoise_inner(
            cfg,
            latents,
            &encoder_hs,
            clip_tokens.as_ref(),
            i2v_pack.as_ref().map(|(m, c)| (m, c)),
            first_frame.as_ref(),
            Some(&mut record),
        )?;
        timings.denoise_s = timer.elapsed().as_secs_f64();
        timings.step_s = step_s;
        drop(encoder_hs);
        if self.dit.cfg.causal && !causal_ar_enabled() {
            // The whole-clip path's result, under the causal sampler's name.
            super::dump::tensor("sf_latents_out", &latents)?;
        }

        let timer = std::time::Instant::now();
        // A missing ffmpeg costs the mp4, not the clip (as the PNG mux did).
        let mp4 = mp4 && cfg.fps > 0 && ffmpeg_available();
        // With a frame sink (serve E2) the same writer taps its frames to it
        // and writes no PNGs; without one this is `VideoWriter::spawn`.
        let writer = hooks.open_writer(out_dir, f64::from(cfg.fps), mp4, None)?;
        let mut drain = crate::h3::drain::FrameDrain::new(writer)?;
        let use_taehv = self.uses_taehv(cfg);
        hooks.stage(Stage::VideoDecode, 0)?;
        // `FASTVIDEO_GPU_TRACE_DECODE=1`: every kernel, copy and gap of the
        // decode (the LTX pipeline's window; ADR-0024 step 3, WO-3b-iv A).
        crate::rt::gpu_trace::window_begin("wan/decode");
        let decode_t0 = std::time::Instant::now();
        let video = self.decode_streaming_with(&latents, use_taehv, &mut |offset, frames| {
            drain.push(offset, frames)?;
            hooks.frames(offset + frames.shape[0])
        })?;
        let frames = video.shape[2];
        drop(video);
        let (mut writer, split) = drain.finish()?;
        crate::rt::gpu_trace::window_end(decode_t0.elapsed().as_secs_f64());
        let tail = std::time::Instant::now();
        let mp4_path = writer.finish_video()?;
        if let Some(sent) = hooks.finish_sink()? {
            if sent != frames {
                return Err(PipelineError::Message(format!(
                    "frame sink got {sent} of {frames} frames"
                )));
            }
        }
        timings.encode_s = tail.elapsed().as_secs_f64();
        timings.decode_s = timer.elapsed().as_secs_f64();
        timings.vae_s = split.vae_s;
        timings.rgb_s = split.rgb_s;
        timings.push_s = split.push_s;
        timings.wait_s = split.wait_s;
        if crate::musetalk::sidecar::requested() && crate::mmaudio::sidecar::requested() {
            return Err(PipelineError::Message(
                "FASTVIDEO_WAN_LIPSYNC and FASTVIDEO_WAN_AUDIO=mmaudio are \
                 mutually exclusive in v1: both fight over the audio track \
                 (docs/ports/musetalk.md)"
                    .into(),
            ));
        }
        if let (true, Some(p)) = (crate::musetalk::sidecar::requested(), &mp4_path) {
            let wav = fastvideo_models::settings::env_var_os("FASTVIDEO_WAN_LIPSYNC")
                .map(std::path::PathBuf::from)
                .expect("requested() implies FASTVIDEO_WAN_LIPSYNC is set");
            let timer = std::time::Instant::now();
            let rep = crate::musetalk::sidecar::run_on_mp4(Path::new(p), &wav, frames, cfg.fps)?;
            timings.lipsync_s = timer.elapsed().as_secs_f64();
            timings.lipsync_generate_s = rep.face_s + rep.audio_s + rep.unet_s + rep.blend_s;
            timings.lipsync_clip_s = rep.clip_s;
            super::log::info(format_args!(
                "lipsync sidecar (musetalk): {:.2}s dub, {:.2}s total, rtf {:.3} -> {p}",
                timings.lipsync_generate_s,
                timings.lipsync_s,
                rep.lipsync_rtf()
            ));
        }
        if let (true, Some(p)) = (crate::mmaudio::sidecar::requested(), &mp4_path) {
            let timer = std::time::Instant::now();
            let rep = crate::mmaudio::sidecar::run_on_mp4(
                Path::new(p),
                &cfg.prompt,
                cfg.seed,
                frames,
                cfg.fps,
            )?;
            timings.audio_s = timer.elapsed().as_secs_f64();
            timings.audio_generate_s = rep.audio_s;
            timings.audio_clip_s =
                rep.audio.waveform.len() as f64 / f64::from(rep.audio.sample_rate);
            super::log::info(format_args!(
                "audio sidecar (mmaudio): {:.2}s generate, {:.2}s total, rtf {:.3} -> {p}",
                rep.audio_s,
                timings.audio_s,
                rep.audio_rtf()
            ));
        }
        let timer = std::time::Instant::now();
        let (frame_paths, _) = writer.finish()?;
        timings.write_s = timer.elapsed().as_secs_f64();
        if let Some(p) = &mp4_path {
            super::log::info(format_args!("wrote mp4 {p}"));
        }
        super::log::info(format_args!(
            "wrote {} png frames → {} (text {:.2}s, denoise {:.2}s, decode+mp4 {:.2}s, png {:.2}s)",
            frame_paths.len(),
            out_dir.display(),
            timings.text_s,
            timings.denoise_s,
            timings.decode_s,
            timings.write_s
        ));
        log_device_stats_if_enabled();
        Ok(WanOutput {
            frames,
            frame_paths,
            mp4: mp4_path,
            decoder: if use_taehv { "taehv" } else { "wan-vae" },
            text_cache,
            timings,
        })
    }

    /// `(C, T, H, W)` of the latent for `cfg` (tiny graphs use a fixed shape).
    pub fn latent_shape(&self, cfg: &GenerateConfig) -> (usize, usize, usize, usize) {
        if self.tiny {
            (4, 2, 4, 4)
        } else {
            // Wan 2.1: 8× spatial; Wan 2.2 TI2V-5B: 16× (the VAE's patchify).
            let s = self.vae.spatial_compression();
            let tc = self.vae.cfg.temporal_compression();
            (
                self.dit.cfg.out_channels,
                (cfg.num_frames.saturating_sub(1)) / tc + 1,
                cfg.height / s,
                cfg.width / s,
            )
        }
    }

    /// Seeded `StdRng` + `StandardNormal` noise, in the same order as the
    /// Candle pipeline, so both backends start from bit-identical latents.
    /// rCM scales by `sigmas[0]` (`x₀ = noise · σ₀`).
    pub fn initial_latents(&self, cfg: &GenerateConfig) -> Result<CudaTensor> {
        let (z_c, z_t, z_h, z_w) = self.latent_shape(cfg);
        let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed);
        let n_el = z_c * z_t * z_h * z_w;
        let noise: Vec<f32> = (0..n_el)
            .map(|_| rng.sample::<f32, _>(StandardNormal))
            .collect();
        let mut latents = CudaTensor::from_vec(noise, vec![1, z_c, z_t, z_h, z_w])?;
        if self.dit.cfg.causal && !self.tiny {
            // The oracle: FastVideo's initial latents (`sf_latents_in`).
            if let Some(v) = super::inject::load_numel("sf_latents_in", n_el)? {
                latents = CudaTensor::from_vec(v, vec![1, z_c, z_t, z_h, z_w])?;
            }
        }
        if cfg.is_rcm {
            let sigma = cfg.rcm_sigma_max.unwrap_or(RCM_SIGMA_MAX_T2V);
            let scale =
                RcmSchedule::new(cfg.num_inference_steps.max(1), sigma).init_noise_scale() as f32;
            latents = latents.mul_scalar(scale);
        }
        Ok(latents)
    }

    /// Text-to-video denoise from precomputed `[neg, prompt]` embeddings
    /// (see [`Self::encode_prompt_embeds`]). `observer` runs after every step.
    pub fn denoise(
        &self,
        cfg: &GenerateConfig,
        latents: CudaTensor,
        encoder_hs: &CudaTensor,
        observer: Option<&mut StepObserver<'_>>,
    ) -> Result<CudaTensor> {
        if self.dit.cfg.in_channels > self.dit.cfg.out_channels {
            return Err(PipelineError::Message(
                "denoise() is text-to-video only; use generate() for I2V".into(),
            ));
        }
        self.denoise_inner(cfg, latents, encoder_hs, None, None, None, observer)
    }

    #[allow(clippy::too_many_arguments)]
    fn denoise_inner(
        &self,
        cfg: &GenerateConfig,
        latents: CudaTensor,
        encoder_hs: &CudaTensor,
        image: Option<&CudaTensor>,
        i2v: Option<(&CudaTensor, &CudaTensor)>,
        first_frame: Option<&CudaTensor>,
        observer: Option<&mut StepObserver<'_>>,
    ) -> Result<CudaTensor> {
        // Inputs cross to the device once; every step then stays there.
        let latents = latents.to_device()?;
        // TI2V: latent frame 0 is the image's from the start (FastVideo
        // `WanDenoisingStage.prepare_denoising`).
        let latents = pin_first_frame(first_frame, latents)?;
        let encoder_hs = encoder_hs.clone().to_device()?;
        let boundary = cfg.boundary_ratio.or(self.boundary_ratio);
        // DMD / rCM students are distilled for a single conditional pass.
        let (guidance, guidance_2) = if cfg.is_dmd || cfg.is_rcm || self.step_distill.is_some() {
            (1.0, 1.0)
        } else {
            (
                cfg.guidance_scale,
                cfg.guidance_scale_2.unwrap_or(cfg.guidance_scale),
            )
        };
        let n_steps = if let Some(sd) = &self.step_distill {
            sd.timesteps.len()
        } else if cfg.is_rcm {
            RcmSchedule::new(
                cfg.num_inference_steps.max(1),
                cfg.rcm_sigma_max.unwrap_or(RCM_SIGMA_MAX_T2V),
            )
            .num_steps()
        } else if cfg.is_dmd {
            cfg.dmd_steps
                .as_ref()
                .map(|s| s.len())
                .unwrap_or(FAST_WAN_1_3B_DMD_STEPS.len())
        } else {
            cfg.num_inference_steps.max(1)
        };
        let tea_cache = TeaCache::from_env()?;
        let a14b = super::sol_cache::uses_a14b_cache(self.dit.cfg.is_moe());
        self.dit.configure_attn_route();
        self.dit.configure_sol_teacache(n_steps)?;
        self.dit.configure_sol_taylor(n_steps)?;
        self.dit.configure_a14b_cache(n_steps)?;
        if let Some(low) = &self.dit_2 {
            low.configure_attn_route();
            low.configure_sol_teacache(n_steps)?;
            low.configure_sol_taylor(n_steps)?;
            low.configure_a14b_cache(n_steps)?;
        }
        let easy_cache = if a14b {
            None
        } else {
            EasyCacheRuntime::from_env(n_steps)?
        };
        if tea_cache.enabled()
            && (easy_cache.is_some()
                || self.dit.sol_teacache_enabled()
                || self.dit.sol_taylor_enabled()
                || self.dit.sol_a14b_enabled())
        {
            return Err(PipelineError::Message(
                "FASTVIDEO_TEACACHE and FASTVIDEO_WAN_SOL_CACHE both set".into(),
            ));
        }
        // `encoder_hs` is `[negative, prompt]`; a single row is the prompt
        // alone. The rows are split once, so every step passes the same
        // tensors and the DiTs can keep their text K/V for the whole denoise.
        let (cond_hs, uncond_hs) = if encoder_hs.shape[0] > 1 {
            (
                encoder_hs.narrow(0, 1, 1)?,
                Some(encoder_hs.narrow(0, 0, 1)?),
            )
        } else {
            (encoder_hs.clone(), None)
        };
        let _text_cache = TextCacheScope::begin(&[Some(&self.dit), self.dit_2.as_ref()]);
        let mut ctx = DenoiseCtx {
            high: &self.dit,
            low: self.dit_2.as_ref(),
            boundary_ratio: boundary,
            image,
            i2v,
            first_frame,
            guidance,
            guidance_2,
            tea_cache,
            easy_cache,
            sol_tea_step: 0,
            attn_clock: 0,
            cond_hs,
            uncond_hs,
        };
        if cfg.is_rcm {
            let sigma = cfg.rcm_sigma_max.unwrap_or(RCM_SIGMA_MAX_T2V);
            let sched = RcmSchedule::new(cfg.num_inference_steps.max(1), sigma);
            super::log::info(format_args!(
                "denoise=rcm steps={} sigma_max={sigma}",
                sched.num_steps()
            ));
            let _denoise = super::log::StepTimer::start(format!("rcm {} steps", sched.num_steps()));
            rcm_denoise(latents, &encoder_hs, &sched, cfg.seed, &mut ctx, observer)
        } else if let Some(sd) = &self.step_distill {
            let sched = SelfForcingSchedule::new(&sd.timesteps, sd.shift, 1000, true);
            super::log::info(format_args!(
                "denoise=step-distill euler timesteps {:?} (shift {})",
                sched.timesteps, sd.shift
            ));
            let _denoise =
                super::log::StepTimer::start(format!("step-distill {} steps", sched.num_steps()));
            step_distill_denoise(latents, &encoder_hs, &sched, &mut ctx, observer)
        } else if cfg.is_dmd && self.dit.cfg.causal && causal_ar_enabled() {
            let steps = cfg
                .dmd_steps
                .clone()
                .unwrap_or_else(|| SF_WAN_1_3B_DMD_STEPS.to_vec());
            let sched = SelfForcingSchedule::new(&steps, cfg.flow_shift, 1000, true);
            super::log::info(format_args!(
                "denoise=causal-dmd blocks of {} frames, timesteps {:?}",
                self.dit.cfg.num_frames_per_block, sched.timesteps
            ));
            let _denoise =
                super::log::StepTimer::start(format!("causal dmd {} steps", steps.len()));
            causal_dmd_denoise(&self.dit, latents, &ctx.cond_hs, &sched, cfg.seed, observer)
        } else if cfg.is_dmd {
            let steps = cfg
                .dmd_steps
                .clone()
                .unwrap_or_else(|| FAST_WAN_1_3B_DMD_STEPS.to_vec());
            super::log::info(format_args!("denoise=dmd steps={}", steps.len()));
            let sched = DmdSchedule::new(&steps, 1000);
            let _denoise = super::log::StepTimer::start(format!("dmd {} steps", steps.len()));
            dmd_denoise(latents, &encoder_hs, &sched, cfg.seed, &mut ctx, observer)
        } else {
            let sigmas = fastvideo_models::schedulers::UniPcSigmas::from_env()
                .map_err(PipelineError::Message)?;
            let mut sched = FlowUniPCMultistepScheduler::with_sigmas(sigmas, 1000, cfg.flow_shift);
            sched.set_timesteps(cfg.num_inference_steps);
            super::log::info(format_args!(
                "denoise=unipc steps={} shift={} sigmas={}",
                cfg.num_inference_steps,
                cfg.flow_shift,
                sigmas.as_str()
            ));
            let _denoise =
                super::log::StepTimer::start(format!("unipc {} steps", cfg.num_inference_steps));
            unipc_denoise(latents, &encoder_hs, &mut sched, &mut ctx, observer)
        }
    }

    /// Un-normalize latents and run the feat-cache VAE decode → `[1, 3, F, H, W]` in `[-1, 1]`.
    pub fn decode_latents(&self, latents: &CudaTensor) -> Result<CudaTensor> {
        self.decode_latents_streaming(latents, &mut |_, _| Ok(()))
    }

    /// `decode_latents`, calling `sink(frame_offset, frames)` with each chunk
    /// of finished frames (`[frames, 3, H, W]` in `[-1, 1]`, in order) while
    /// the decoder is still busy with the next one. Feed a [`VideoWriter`]
    /// from the sink and frame encoding overlaps the decode.
    ///
    /// TAEHV decodes here only when `FASTVIDEO_TAEHV_WEIGHTS` asked for it;
    /// [`Self::generate_to`] also uses it by default for distilled requests
    /// (see [`Self::uses_taehv`]).
    pub fn decode_latents_streaming(
        &self,
        latents: &CudaTensor,
        sink: &mut dyn FnMut(usize, &CudaTensor) -> Result<()>,
    ) -> Result<CudaTensor> {
        let tae = self.taehv.is_some()
            && self.vae_choice != WanVaeChoice::Full
            && (self.taehv_explicit || self.vae_choice == WanVaeChoice::Taehv);
        self.decode_streaming_with(latents, tae, sink)
    }

    /// Whether `cfg` decodes through TAEHV: never with `FASTVIDEO_WAN_VAE=full`;
    /// always when TAEHV was asked for explicitly; otherwise for the distilled
    /// samplers (DMD, rCM, causal DMD), whose few-step outputs are what the
    /// tiny decoder is for, when its weights were found at load.
    pub fn uses_taehv(&self, cfg: &GenerateConfig) -> bool {
        if self.taehv.is_none() {
            if cfg.is_dmd || cfg.is_rcm {
                static SAID: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if self.vae_choice == WanVaeChoice::Auto && !self.tiny {
                    super::log::info_once(
                        &SAID,
                        format_args!(
                            "distilled preset: no {} found, decoding with the Wan VAE \
                             (scripts/gpu/fetch_taehv.sh <dir>, then FASTVIDEO_TAE_DIR=<dir>)",
                            taehv_arch(self.vae.cfg.z_dim).file_name()
                        ),
                    );
                }
            }
            return false;
        }
        match self.vae_choice {
            WanVaeChoice::Full => false,
            WanVaeChoice::Taehv => true,
            WanVaeChoice::Auto => self.taehv_explicit || cfg.is_dmd || cfg.is_rcm,
        }
    }

    fn decode_streaming_with(
        &self,
        latents: &CudaTensor,
        use_taehv: bool,
        sink: &mut dyn FnMut(usize, &CudaTensor) -> Result<()>,
    ) -> Result<CudaTensor> {
        // Errors from the sink are pipeline errors, not tensor errors; carry
        // them across the decoder's own `Result` type.
        let mut sink_err: Option<PipelineError> = None;
        let mut tensor_sink = |offset: usize, frames: &CudaTensor| -> TensorResult<()> {
            match sink(offset, frames) {
                Ok(()) => Ok(()),
                Err(e) => {
                    let text = e.to_string();
                    sink_err = Some(e);
                    Err(TensorError::Message(text))
                }
            }
        };
        // TAEHV takes latents in DiT space — *without* the per-channel
        // un-normalisation the Wan VAE needs. That difference is the whole
        // reason this branch sits above `scale_latents` rather than inside the
        // decoder, and the oracle stage is what established it.
        let decoded = if let Some(tae) = self.taehv.as_ref().filter(|_| use_taehv) {
            let _vae = super::log::StepTimer::start("taehv.decode");
            tae.decode_streaming(latents, &mut tensor_sink)
        } else {
            let latents = if !self.tiny {
                self.vae.scale_latents(latents)?
            } else {
                latents.clone()
            };
            let _vae = super::log::StepTimer::start("vae.decode");
            self.vae.decode_streaming(&latents, &mut tensor_sink)
        };
        match (decoded, sink_err) {
            (_, Some(e)) => Err(e),
            (Ok(v), None) => Ok(v),
            (Err(e), None) => Err(e.into()),
        }
    }

    pub fn transformer(&self) -> &WanTransformer3D {
        &self.dit
    }

    /// The tiny decoder, when its weights were found at load.
    pub fn taehv(&self) -> Option<&super::taehv::TaeHv> {
        self.taehv.as_ref()
    }

    /// The prompt row alone (`[1, text_len, 4096]`, padded), through the
    /// disk cache when `cfg.text_cache` names one: what the causal sampler
    /// conditions on (`wan::stream` re-encodes with it on a prompt switch).
    pub fn encode_prompt(&self, cfg: &GenerateConfig) -> Result<CudaTensor> {
        Ok(self.encode_text(cfg, false)?.0)
    }

    pub fn vae(&self) -> &AutoencoderKlWan {
        &self.vae
    }

    pub fn clip(&self) -> Option<&ClipVision> {
        self.clip.as_ref()
    }
}

struct DenoiseCtx<'a> {
    high: &'a WanTransformer3D,
    low: Option<&'a WanTransformer3D>,
    boundary_ratio: Option<f32>,
    image: Option<&'a CudaTensor>,
    i2v: Option<(&'a CudaTensor, &'a CudaTensor)>,
    /// Wan 2.2 TI2V: the image latent pinned to latent frame 0, whose
    /// tokens run at timestep 0 (`expand_timesteps`).
    first_frame: Option<&'a CudaTensor>,
    guidance: f32,
    guidance_2: f32,
    tea_cache: TeaCache,
    easy_cache: Option<EasyCacheRuntime>,
    sol_tea_step: usize,
    /// Transformer calls so far (the Sol-Attn step clock; see [`forwards_per_step`]).
    attn_clock: usize,
    /// The prompt row of the encoder states (the whole tensor when it has one row).
    cond_hs: CudaTensor,
    /// The negative row, when there is one.
    uncond_hs: Option<CudaTensor>,
}

/// Text K/V caching on the denoising DiTs for one denoise
/// ([`WanTransformer3D::begin_text_cache`]), ended on drop, errors included.
struct TextCacheScope<'a>(Vec<&'a WanTransformer3D>);

impl<'a> TextCacheScope<'a> {
    fn begin(dits: &[Option<&'a WanTransformer3D>]) -> Self {
        let dits: Vec<_> = dits.iter().flatten().copied().collect();
        for d in &dits {
            d.begin_text_cache();
        }
        Self(dits)
    }
}

impl Drop for TextCacheScope<'_> {
    fn drop(&mut self) {
        for d in &self.0 {
            d.end_text_cache();
        }
    }
}

/// Simple residual TeaCache with Wan2.1-1.3B poly rescale (upstream TeaCache4Wan2.1).
/// Gate with `FASTVIDEO_TEACACHE=1`. Threshold via `FASTVIDEO_TEACACHE_THRESH`
/// (default 0.08 = upstream "fast" for 1.3B without ret_steps). The decision
/// is the one TeaCache implementation with the TeaCache4Wan2.1 parameters
/// ([`fastvideo_models::wan::sol_cache::teacache4wan21`], ADR-0020); this
/// runtime keeps the tensors.
struct TeaCache {
    /// `None` unless `FASTVIDEO_TEACACHE` is on.
    state: Option<fastvideo_models::wan::sol_cache::TeaCache4Wan21>,
    prev_modulated: Option<CudaTensor>,
    prev_residual: Option<CudaTensor>,
    cached: Option<CudaTensor>,
}

impl TeaCache {
    fn from_env() -> Result<Self> {
        let enabled = fastvideo_models::settings::env_var("FASTVIDEO_TEACACHE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let thresh = fastvideo_models::settings::env_var("FASTVIDEO_TEACACHE_THRESH")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.08);
        // Wan2.1 T2V 1.3B coefficients (use_ret_steps=False) from TeaCache4Wan2.1;
        // `FASTVIDEO_TEACACHE_RET` picks the use_ret_steps=True ones.
        let ret_steps = fastvideo_models::settings::env_var("FASTVIDEO_TEACACHE_RET")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let state = if enabled {
            Some(
                fastvideo_models::wan::sol_cache::TeaCache4Wan21::new(thresh, ret_steps)
                    .map_err(|e| PipelineError::Message(e.to_string()))?,
            )
        } else {
            None
        };
        Ok(Self {
            state,
            prev_modulated: None,
            prev_residual: None,
            cached: None,
        })
    }

    fn enabled(&self) -> bool {
        self.state.is_some()
    }

    fn maybe_reuse(&mut self, latents: &CudaTensor) -> TensorResult<Option<CudaTensor>> {
        let Some(state) = self.state.as_mut() else {
            return Ok(None);
        };
        let (Some(prev), Some(cached)) = (&self.prev_modulated, &self.cached) else {
            return Ok(None);
        };
        if prev.shape != latents.shape {
            return Ok(None);
        }
        let Ok((num, den, _)) = super::sol_cache::abs_sums(latents, prev) else {
            return Ok(None);
        };
        let rel = num / (den + 1e-6);
        // Always compute first / last-ish steps; skip when accumulated below thresh.
        if !state.reuse(rel).map_err(super::sol_cache::cache_err)? {
            return Ok(None);
        }
        if let Some(res) = &self.prev_residual {
            return Ok(Some(latents.add(res).unwrap_or_else(|_| cached.clone())));
        }
        Ok(Some(cached.clone()))
    }

    fn store(&mut self, latents: &CudaTensor, out: &CudaTensor) {
        if !self.enabled() {
            return;
        }
        self.prev_modulated = Some(latents.clone());
        self.cached = Some(out.clone());
        if let Ok(res) = out.sub(latents) {
            self.prev_residual = Some(res);
        }
    }
}

/// Sol-engine EasyCache (`WAN22_CACHE_FAMILY=easycache`). Off unless
/// `FASTVIDEO_WAN_SOL_CACHE=easycache`. Cond decides; uncond follows.
struct EasyCacheRuntime {
    state: fastvideo_models::techniques::step_cache::EasyCache,
    step: usize,
    previous_step_input: Option<CudaTensor>,
    last_full_input: Option<CudaTensor>,
    last_full_output: Option<CudaTensor>,
    cond_residual: Option<CudaTensor>,
    uncond_residual: Option<CudaTensor>,
}

// Device reductions (two scalars back), host loops only off-device.
use super::sol_cache::{mean_abs, mean_abs_delta};
use fastvideo_models::techniques::step_cache::{Lane, Refresh, Signal, StepCache};

impl EasyCacheRuntime {
    fn from_env(num_steps: usize) -> Result<Option<Self>> {
        let family =
            fastvideo_models::settings::env_var("FASTVIDEO_WAN_SOL_CACHE").unwrap_or_default();
        let family = family.trim().to_ascii_lowercase();
        if family.is_empty() || matches!(family.as_str(), "0" | "off" | "none" | "false") {
            return Ok(None);
        }
        if family == "taylorseer" || family == "teacache" {
            return Ok(None);
        }
        if family != "easycache" {
            return Err(PipelineError::Message(format!(
                "FASTVIDEO_WAN_SOL_CACHE={family} is not supported (easycache, teacache, or taylorseer)"
            )));
        }
        let (threshold, retain, cooldown) = super::sol_cache::easy_cache_params()?;
        let state =
            fastvideo_models::wan::sol_cache::easycache(num_steps, threshold, retain, cooldown)
                .map_err(|e| PipelineError::Message(e.to_string()))?;
        super::log::info(format_args!(
            "wan sol easycache: threshold {threshold} retain {retain} cooldown {cooldown} steps {num_steps} (cond decides, uncond follows)"
        ));
        Ok(Some(Self {
            state,
            step: 0,
            previous_step_input: None,
            last_full_input: None,
            last_full_output: None,
            cond_residual: None,
            uncond_residual: None,
        }))
    }
}

/// The DiT's timestep input for `rows` batch rows at `t`: `[t; rows]`, or
/// under TI2V one value per (row, latent frame) with frame 0 at 0 — Diffusers'
/// `(first_frame_mask[:, ::2, ::2] * t).flatten()` is constant over each
/// frame's tokens, so per frame carries the same values.
fn timestep_input(
    ctx: &DenoiseCtx<'_>,
    latents: &CudaTensor,
    t: f32,
    rows: usize,
) -> TensorResult<CudaTensor> {
    match ctx.first_frame {
        Some(_) => {
            let frames = latents.dim(2)?;
            let mut v = Vec::with_capacity(rows * frames);
            for _ in 0..rows {
                v.push(0.0);
                v.extend(std::iter::repeat_n(t, frames.saturating_sub(1)));
            }
            CudaTensor::from_vec(v, vec![rows * frames])
        }
        None => CudaTensor::from_vec(vec![t; rows], vec![rows]),
    }
}

/// TI2V: put the image latent back into latent frame 0 (FastVideo
/// `WanDenoisingStage.finish_step`: `(1 - mask) * first_frame + mask * latents`).
fn pin_first_frame(
    first_frame: Option<&CudaTensor>,
    latents: CudaTensor,
) -> TensorResult<CudaTensor> {
    let Some(ff) = first_frame else {
        return Ok(latents);
    };
    let t = latents.dim(2)?;
    if t <= 1 {
        return Ok(ff.clone());
    }
    CudaTensor::cat(&[ff, &latents.narrow(2, 1, t - 1)?], 2)
}

fn pick_expert<'a>(ctx: &'a DenoiseCtx<'_>, t: f32) -> (&'a WanTransformer3D, f32) {
    if let (Some(ratio), Some(low)) = (ctx.boundary_ratio, ctx.low) {
        let (active, idle, scale) = match moe_expert(f64::from(t), ratio, 1000) {
            MoeExpert::LowNoise => (low, ctx.high, ctx.guidance_2),
            MoeExpert::HighNoise => (ctx.high, low, ctx.guidance),
        };
        // The A14B swap: the idle expert's device copy goes before the
        // active one's first forward brings it in (parked models only; a
        // no-op once it is gone, and for resident experts).
        if idle.is_on_device() && idle.block_residency() == WanBlockResidency::Parked {
            super::log::info(format_args!(
                "wan moe swap at t={t:.1}: parking the {} expert",
                if std::ptr::eq(idle, ctx.high) {
                    "high-noise"
                } else {
                    "low-noise"
                }
            ));
            idle.park();
        }
        (active, scale)
    } else {
        (ctx.high, ctx.guidance)
    }
}

fn pack_dit_input(
    latents: &CudaTensor,
    i2v: Option<(&CudaTensor, &CudaTensor)>,
) -> TensorResult<CudaTensor> {
    if let Some((mask, cond)) = i2v {
        CudaTensor::cat(&[latents, mask, cond], 1)
    } else {
        Ok(latents.clone())
    }
}

fn dit_cfg_easy(
    ctx: &mut DenoiseCtx<'_>,
    latents: &CudaTensor,
    encoder_hs: &CudaTensor,
    t: f32,
) -> TensorResult<CudaTensor> {
    let latent_in = pack_dit_input(latents, ctx.i2v)?;
    let clock = ctx.attn_clock;
    ctx.attn_clock += forwards_per_step(ctx, t);
    arm_attn(ctx, clock);
    let decision = {
        let easy = ctx.easy_cache.as_mut().expect("easycache");
        let step = easy.step;
        easy.step += 1;
        // A needed signal always has both tensors (a computed step stored
        // them); without them the cache's own error reports the step.
        let signal = match (
            easy.state.needs_signal(Lane::COND, step),
            &easy.previous_step_input,
            &easy.last_full_output,
        ) {
            (true, Some(prev), Some(last_out)) => Signal::Drift {
                input_change: mean_abs_delta(&latent_in, prev)?,
                output_norm: mean_abs(last_out)?,
            },
            _ => Signal::None,
        };
        easy.previous_step_input = Some(latent_in.clone());
        easy.state
            .decide(Lane::COND, step, signal)
            .map_err(super::sol_cache::cache_err)?
    };
    let rows = encoder_hs.shape[0];
    let cond_hs = ctx.cond_hs.clone();
    let t1 = timestep_input(ctx, latents, t, 1)?;
    let (scale, cond) = {
        let (dit, scale) = pick_expert(ctx, t);
        if decision.compute() {
            let out = dit.forward_ctx(&latent_in, &t1, &cond_hs, ctx.image)?;
            (scale, Some(out))
        } else {
            (scale, None)
        }
    };
    let cond = if let Some(out) = cond {
        let easy = ctx.easy_cache.as_mut().expect("easycache");
        let (full_in, out_change) = match (&easy.last_full_input, &easy.last_full_output) {
            (Some(prev_in), Some(prev_out)) => (
                mean_abs_delta(&latent_in, prev_in)?,
                mean_abs_delta(&out, prev_out)?,
            ),
            _ => (0.0, 0.0),
        };
        easy.state
            .note_computed(
                Lane::COND,
                Refresh::Drift {
                    full_input_change: full_in,
                    output_change: out_change,
                    output_norm: None,
                },
            )
            .map_err(super::sol_cache::cache_err)?;
        easy.last_full_input = Some(latent_in.clone());
        easy.last_full_output = Some(out.clone());
        easy.cond_residual = Some(out.sub(&latent_in)?);
        out
    } else {
        super::log::debug(format_args!(
            "wan easycache reuse step reason {}",
            decision.reason
        ));
        let res = ctx
            .easy_cache
            .as_ref()
            .expect("easycache")
            .cond_residual
            .as_ref()
            .expect("cond residual");
        latent_in.add(res)?
    };
    if (scale - 1.0).abs() < 1e-6 || rows < 2 {
        return Ok(cond);
    }
    let follow = {
        let easy = ctx.easy_cache.as_ref().expect("easycache");
        easy.state
            .uncond_compute(Lane::COND, easy.uncond_residual.is_some())
    };
    let uncond_hs = uncond_row(ctx)?;
    let uncond = if follow {
        arm_attn(ctx, clock + 1);
        let out = {
            let (dit, _) = pick_expert(ctx, t);
            dit.forward_ctx(&latent_in, &t1, &uncond_hs, ctx.image)?
        };
        let easy = ctx.easy_cache.as_mut().expect("easycache");
        easy.uncond_residual = Some(out.sub(&latent_in)?);
        out
    } else {
        let res = ctx
            .easy_cache
            .as_ref()
            .expect("easycache")
            .uncond_residual
            .as_ref()
            .expect("uncond residual");
        latent_in.add(res)?
    };
    CudaTensor::lincomb(&[(1.0 - scale, &uncond), (scale, &cond)])
}

/// Transformer calls one denoise step makes in the reference (cond, then
/// uncond under CFG): the Sol-Attn step clock counts these, not steps.
fn forwards_per_step(ctx: &DenoiseCtx<'_>, t: f32) -> usize {
    let (_, scale) = pick_expert(ctx, t);
    if (scale - 1.0).abs() < 1e-6 || ctx.uncond_hs.is_none() {
        1
    } else {
        2
    }
}

/// Route the next forward(s) as transformer call `clock` of the denoise.
fn arm_attn(ctx: &DenoiseCtx<'_>, clock: usize) {
    ctx.high.arm_attn_step(clock);
    if let Some(low) = ctx.low {
        low.arm_attn_step(clock);
    }
}

/// The negative-prompt row a CFG step needs.
fn uncond_row(ctx: &DenoiseCtx<'_>) -> TensorResult<CudaTensor> {
    ctx.uncond_hs.clone().ok_or_else(|| {
        TensorError::Message("classifier-free guidance without negative embeddings".into())
    })
}

fn dit_cfg(
    ctx: &mut DenoiseCtx<'_>,
    latents: &CudaTensor,
    encoder_hs: &CudaTensor,
    t: f32,
) -> TensorResult<CudaTensor> {
    if ctx.easy_cache.is_some() {
        return dit_cfg_easy(ctx, latents, encoder_hs, t);
    }
    let tea_step = ctx.sol_tea_step;
    let tea_on =
        ctx.high.sol_teacache_enabled() || ctx.low.is_some_and(|dit| dit.sol_teacache_enabled());
    let a14b_on = ctx.high.sol_a14b_enabled() || ctx.low.is_some_and(|dit| dit.sol_a14b_enabled());
    let attn_on = ctx.high.sol_attn_enabled() || ctx.low.is_some_and(|dit| dit.sol_attn_enabled());
    if tea_on || a14b_on || attn_on {
        ctx.sol_tea_step += 1;
    }
    // The Sol-Attn dense-step guard counts transformer calls (the reference's
    // per-forward step clock): cond is call `clock`, uncond `clock + 1`; a
    // batched [uncond, cond] forward is routed as the cond call.
    let clock = ctx.attn_clock;
    ctx.attn_clock += forwards_per_step(ctx, t);
    arm_attn(ctx, clock);
    if let Some(cached) = ctx.tea_cache.maybe_reuse(latents)? {
        static TEA: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = TEA.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        super::log::debug(format_args!("teacache hit #{n}"));
        return Ok(cached);
    }
    let (dit, scale) = pick_expert(ctx, t);
    let latent_in = pack_dit_input(latents, ctx.i2v)?;
    // `encoder_hs` is `[negative, prompt]`; a single row is the prompt alone.
    let rows = encoder_hs.shape[0];
    let cond_hs = ctx.cond_hs.clone();
    let t1 = timestep_input(ctx, latents, t, 1)?;

    let out = if (scale - 1.0).abs() < 1e-6 {
        if tea_on {
            dit.arm_sol_teacache(true, tea_step);
        }
        if a14b_on {
            dit.arm_a14b_cache(true, tea_step);
        }
        dit.forward_ctx(&latent_in, &t1, &cond_hs, ctx.image)?
    } else if ctx.i2v.is_none() && ctx.image.is_none() && rows == 2 && !a14b_on {
        // One batch-2 forward for [uncond, cond]: the embeddings are already
        // in that order, so only the latents are duplicated. TeaCache decides
        // each row and skips the blocks only when both rows reuse.
        if tea_on {
            dit.arm_sol_teacache_batch(tea_step);
        }
        let latent_batch = CudaTensor::cat(&[&latent_in, &latent_in], 0)?;
        let t_batch = timestep_input(ctx, latents, t, 2)?;
        let out_batch = dit.forward_ctx(&latent_batch, &t_batch, encoder_hs, None)?;
        let uncond = out_batch.narrow(0, 0, 1)?;
        let cond = out_batch.narrow(0, 1, 1)?;
        // uncond + s·(cond − uncond)
        CudaTensor::lincomb(&[(1.0 - scale, &uncond), (scale, &cond)])?
    } else {
        let uncond_hs = uncond_row(ctx)?;
        if tea_on {
            dit.arm_sol_teacache(true, tea_step);
        }
        if a14b_on {
            dit.arm_a14b_cache(true, tea_step);
        }
        let cond = dit.forward_ctx(&latent_in, &t1, &cond_hs, ctx.image)?;
        if tea_on {
            dit.arm_sol_teacache(false, tea_step);
        }
        if a14b_on {
            dit.arm_a14b_cache(false, tea_step);
        }
        arm_attn(ctx, clock + 1);
        let uncond = dit.forward_ctx(&latent_in, &t1, &uncond_hs, ctx.image)?;
        CudaTensor::lincomb(&[(1.0 - scale, &uncond), (scale, &cond)])?
    };
    ctx.tea_cache.store(latents, &out);
    Ok(out)
}

fn notify(
    observer: &mut Option<&mut StepObserver<'_>>,
    index: usize,
    total: usize,
    timestep: f32,
    latents: &CudaTensor,
) -> Result<()> {
    match observer.as_deref_mut() {
        Some(obs) => obs(&DenoiseStep {
            index,
            total,
            timestep,
            latents,
            block: None,
        }),
        None => Ok(()),
    }
}

/// [`notify`] for a step of causal block `block`.
fn notify_block(
    observer: &mut Option<&mut StepObserver<'_>>,
    index: usize,
    total: usize,
    timestep: f32,
    latents: &CudaTensor,
    block: usize,
) -> Result<()> {
    match observer.as_deref_mut() {
        Some(obs) => obs(&DenoiseStep {
            index,
            total,
            timestep,
            latents,
            block: Some(block),
        }),
        None => Ok(()),
    }
}

/// Seeded standard-normal noise for DMD step `i` (independent per step).
fn dmd_noise(seed: u64, step: usize, shape: &[usize]) -> Result<CudaTensor> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(
        seed ^ (0x9E37_79B9_7F4A_7C15u64.wrapping_mul(step as u64 + 1)),
    );
    let n: usize = shape.iter().product();
    let noise: Vec<f32> = (0..n)
        .map(|_| rng.sample::<f32, _>(StandardNormal))
        .collect();
    Ok(CudaTensor::from_vec(noise, shape.to_vec())?.to_device()?)
}

/// FastVideo DMD sampler: predict x0 = x − σ_t·v, then re-noise to the next
/// table sigma with fresh noise; the last step returns x0.
fn dmd_denoise(
    mut latents: CudaTensor,
    encoder_hs: &CudaTensor,
    sched: &DmdSchedule,
    seed: u64,
    ctx: &mut DenoiseCtx<'_>,
    mut observer: Option<&mut StepObserver<'_>>,
) -> Result<CudaTensor> {
    let total = sched.num_steps();
    for (i, &t) in sched.train_timesteps.iter().enumerate() {
        let t = t as f32;
        let _step = super::log::StepTimer::start(format!("dmd step {}/{total} t={t:.0}", i + 1));
        let velocity = dit_cfg(ctx, &latents, encoder_hs, t)?;
        if i == 0 && ctx.high.cfg.causal && super::dump::enabled() {
            // Causal Wan over the whole clip (FASTVIDEO_WAN_CAUSAL_AR=0): the
            // first block's step-1 prediction, comparable with FastVideo's
            // first causal forward (same t = 1000, same injected noise).
            let n = 3.min(latents.shape[2]);
            super::dump::tensor("sf_c0_s0_flow", &velocity.narrow(2, 0, n)?)?;
        }
        let c = sched.step_coeffs(i);
        let x0 = CudaTensor::lincomb(&[(1.0, &latents), (-(c.sigma_t as f32), &velocity)])?;
        latents = match c.sigma_next {
            Some(next) => {
                let noise = dmd_noise(seed, i, &latents.shape)?;
                CudaTensor::lincomb(&[(1.0 - next as f32, &x0), (next as f32, &noise)])?
            }
            None => x0,
        };
        let latents_pinned = pin_first_frame(ctx.first_frame, latents)?;
        latents = latents_pinned;
        super::device::synchronize().map_err(|e| PipelineError::Message(e.to_string()))?;
        notify(&mut observer, i, total, t, &latents)?;
    }
    Ok(latents)
}

/// [`StepDistill`]: deterministic Euler on the warped Self-Forcing table.
fn step_distill_denoise(
    mut latents: CudaTensor,
    encoder_hs: &CudaTensor,
    sched: &SelfForcingSchedule,
    ctx: &mut DenoiseCtx<'_>,
    mut observer: Option<&mut StepObserver<'_>>,
) -> Result<CudaTensor> {
    let total = sched.num_steps();
    for (i, &t) in sched.timesteps.iter().enumerate() {
        let _step = super::log::StepTimer::start(format!("euler step {}/{total} t={t:.1}", i + 1));
        let velocity = dit_cfg(ctx, &latents, encoder_hs, t)?;
        let (sigma, next) = step_distill_sigmas(sched, i);
        latents = CudaTensor::lincomb(&[(1.0, &latents), (next - sigma, &velocity)])?;
        latents = pin_first_frame(ctx.first_frame, latents)?;
        super::device::synchronize().map_err(|e| PipelineError::Message(e.to_string()))?;
        notify(&mut observer, i, total, t, &latents)?;
    }
    Ok(latents)
}

/// `(sigma_i, sigma_{i+1})` of a step-distill schedule, `0` after the last step.
pub fn step_distill_sigmas(sched: &SelfForcingSchedule, i: usize) -> (f32, f32) {
    let sigma = sched.sigma(sched.timesteps[i]) as f32;
    let next = sched
        .timesteps
        .get(i + 1)
        .map_or(0.0, |&t| sched.sigma(t) as f32);
    (sigma, next)
}

/// `FASTVIDEO_WAN_CAUSAL_AR` (default on): causal Wan DMD generates the clip
/// block by block through the KV cache, as FastVideo does. `=0` denoises the
/// whole clip at once under the block-causal mask (FastWan's DMD sampler).
pub fn causal_ar_enabled() -> bool {
    static FLAG: super::envflag::CachedBool = super::envflag::CachedBool::new();
    FLAG.get_or_init(|| super::envflag::bool_flag("FASTVIDEO_WAN_CAUSAL_AR", true))
}

/// FastVideo `CausalDMDDenosingStage.forward` (T2V, one expert): for each
/// block of `num_frames_per_block` latent frames, every Self-Forcing timestep
/// through the KV cache (`x0 = x - sigma_t * v`, re-noised with fresh noise
/// to the next timestep's sigma, the last step keeps `x0`), then one pass at
/// `t = context_noise` (0) that rewrites the block's cache slots from the
/// clean latents. With bf16 activations the latents take FastVideo's bf16
/// rounding points (the DiT input, `x0`, the re-noised latents).
///
/// Oracle names (with `FASTVIDEO_DUMP_DIR`): `sf_c<c>_s<i>_{flow,x0}`,
/// `sf_c<c>_out`, `sf_latents_out`; block outputs `sf_c<c>_s<i>_block_<l>`
/// (and `sf_c0_ctx_block_<l>`) for block 0 step 0, block 1 step 0 and block
/// 0's context pass. `FASTVIDEO_INJECT_DIR` supplies `sf_noise_<k>` (the k-th
/// re-noise draw, FastVideo's `[B, F, C, H, W]` layout).
fn causal_dmd_denoise(
    dit: &WanTransformer3D,
    latents: CudaTensor,
    cond: &CudaTensor,
    sched: &SelfForcingSchedule,
    seed: u64,
    mut observer: Option<&mut StepObserver<'_>>,
) -> Result<CudaTensor> {
    use super::dump;
    let [b, c, t, h, w] = latents.shape[..] else {
        return Err(PipelineError::Message(format!(
            "latents {:?}",
            latents.shape
        )));
    };
    let fpb = dit.cfg.num_frames_per_block.max(1);
    if t % fpb != 0 {
        return Err(PipelineError::Message(format!(
            "causal DMD: {t} latent frames is not a multiple of num_frames_per_block {fpb}"
        )));
    }
    let p = dit.cfg.patch_size;
    let frame_tokens = (h / p[1].max(1)) * (w / p[2].max(1));
    let cache = super::causal::CausalKvCache::new(
        super::causal::KvSpec::for_config(&dit.cfg, frame_tokens),
        dit.cfg.num_layers,
    );
    let act16 = super::tensor::bf16_activations();
    let round = |x: CudaTensor| -> TensorResult<CudaTensor> {
        if act16 {
            x.quantize_bf16()
        } else {
            Ok(x)
        }
    };
    let context_noise = 0.0f32;
    let steps = sched.num_steps();
    let blocks = t / fpb;
    let total = blocks * steps;
    let mut chunks = Vec::with_capacity(blocks);
    let mut draw = 0usize;
    for blk in 0..blocks {
        let start = blk * fpb;
        let mut cur = latents.narrow(2, start, fpb)?;
        for (i, &ts) in sched.timesteps.iter().enumerate() {
            let _step = super::log::StepTimer::start(format!(
                "causal block {}/{blocks} step {}/{steps} t={ts:.1}",
                blk + 1,
                i + 1
            ));
            dump::set_prefix(&format!("sf_c{blk}_s{i}_"));
            dump::set_blocks(i == 0 && blk <= 1);
            let t1 = CudaTensor::from_vec(vec![ts], vec![1])?;
            let input = round(cur.clone())?;
            let flow = dit.forward_kv(&input, &t1, cond, &cache, start);
            dump::set_blocks(false);
            let flow = flow?;
            let sigma = sched.sigma(ts) as f32;
            let x0 = round(CudaTensor::lincomb(&[(1.0, &cur), (-sigma, &flow)])?)?;
            if dump::enabled() {
                dump::tensor(&dump::named("flow"), &flow)?;
                dump::tensor(&dump::named("x0"), &x0)?;
            }
            cur = if i + 1 < steps {
                let next = sched.sigma(sched.timesteps[i + 1]) as f32;
                let noise = causal_noise(seed, draw, [b, fpb, c, h, w])?;
                draw += 1;
                round(CudaTensor::lincomb(&[(1.0 - next, &x0), (next, &noise)])?)?
            } else {
                x0
            };
            super::device::synchronize().map_err(|e| PipelineError::Message(e.to_string()))?;
            notify_block(&mut observer, blk * steps + i, total, ts, &cur, blk)?;
        }
        // The clean context pass: the same block at t = context_noise.
        dump::set_prefix(&format!("sf_c{blk}_ctx_"));
        dump::set_blocks(blk == 0);
        let t0 = CudaTensor::from_vec(vec![context_noise], vec![1])?;
        let ctx_pass = dit.forward_kv(&cur, &t0, cond, &cache, start);
        dump::set_blocks(false);
        dump::set_prefix("");
        ctx_pass?;
        if dump::enabled() {
            dump::tensor(&format!("sf_c{blk}_out"), &cur)?;
        }
        chunks.push(cur);
    }
    let out = CudaTensor::cat(&chunks.iter().collect::<Vec<_>>(), 2)?;
    if dump::enabled() {
        dump::tensor("sf_latents_out", &out)?;
    }
    Ok(out)
}

/// Re-noise draw `k` of a causal DMD run, `[B, C, F, H, W]`: FastVideo's
/// (`sf_noise_<k>`, drawn `[B, F, C, H, W]`) when injected, else seeded
/// standard normal in the same layout. bf16-valued with bf16 activations
/// (FastVideo draws it in the DiT dtype).
pub(crate) fn causal_noise(seed: u64, k: usize, btchw: [usize; 5]) -> Result<CudaTensor> {
    causal_noise_from(causal_noise_draw(seed, k, btchw)?, btchw)
}

/// The host values of [`causal_noise`] draw `k` (`[B, T, C, H, W]`), before
/// the upload: what an open-ended rollout draws ahead while the device works.
pub(crate) fn causal_noise_draw(seed: u64, k: usize, btchw: [usize; 5]) -> Result<Vec<f32>> {
    let n: usize = btchw.iter().product();
    Ok(
        match super::inject::load_numel(&format!("sf_noise_{k:03}"), n)? {
            Some(v) => v,
            None => {
                let mut rng = rand::rngs::StdRng::seed_from_u64(
                    seed ^ (0xD1B5_4A32_D192_ED03u64.wrapping_mul(k as u64 + 1)),
                );
                (0..n)
                    .map(|_| rng.sample::<f32, _>(StandardNormal))
                    .collect()
            }
        },
    )
}

/// [`causal_noise`] from drawn values.
pub(crate) fn causal_noise_from(v: Vec<f32>, btchw: [usize; 5]) -> Result<CudaTensor> {
    let raw = CudaTensor::from_vec(v, btchw.to_vec())?.to_device()?;
    let raw = if super::tensor::bf16_activations() {
        raw.quantize_bf16()?
    } else {
        raw
    };
    Ok(raw.permute(&[0, 2, 1, 3, 4])?)
}

/// TurboDiffusion rCM: same x0 / re-noise shape as DMD, TrigFlow→RF sigmas.
fn rcm_denoise(
    mut latents: CudaTensor,
    encoder_hs: &CudaTensor,
    sched: &RcmSchedule,
    seed: u64,
    ctx: &mut DenoiseCtx<'_>,
    mut observer: Option<&mut StepObserver<'_>>,
) -> Result<CudaTensor> {
    let total = sched.num_steps();
    for i in 0..total {
        let c = sched.step_coeffs(i);
        let t = c.model_timestep;
        let _step = super::log::StepTimer::start(format!("rcm step {}/{total} t={t:.3}", i + 1));
        let velocity = dit_cfg(ctx, &latents, encoder_hs, t)?;
        let x0 = CudaTensor::lincomb(&[(1.0, &latents), (-(c.t_cur as f32), &velocity)])?;
        latents = if c.t_next == 0.0 {
            x0
        } else {
            let noise = dmd_noise(seed, i, &latents.shape)?;
            CudaTensor::lincomb(&[(1.0 - c.t_next as f32, &x0), (c.t_next as f32, &noise)])?
        };
        super::device::synchronize().map_err(|e| PipelineError::Message(e.to_string()))?;
        notify(&mut observer, i, total, t, &latents)?;
    }
    Ok(latents)
}

fn warn_sla_backend() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if super::sla::sla_enabled() {
            let cfg = super::sla::SlaConfig::from_env();
            super::log::info(format_args!(
                "TurboWan: SLA attention (topk={:.2} BLKQ={} BLKK={})",
                cfg.topk_ratio, cfg.blk_q, cfg.blk_k
            ));
        } else {
            super::log::info(format_args!(
                "TurboWan: dense SDPA (set FASTVIDEO_ATTENTION_BACKEND=SLA_ATTN for Sparse-Linear Attention)"
            ));
        }
    });
}

/// Σ coef·term over one UniPC plan combination.
fn unipc_combine(
    terms: &[(UniPcTerm, f64)],
    sample: &CudaTensor,
    last_sample: Option<&CudaTensor>,
    converted: &CudaTensor,
    history: &std::collections::VecDeque<CudaTensor>,
) -> Result<CudaTensor> {
    let mut parts: Vec<(f32, &CudaTensor)> = Vec::with_capacity(terms.len());
    for (term, coef) in terms {
        let t = match term {
            UniPcTerm::Sample => sample,
            UniPcTerm::Converted => converted,
            UniPcTerm::LastSample => last_sample
                .ok_or_else(|| PipelineError::Message("unipc: plan needs a last sample".into()))?,
            UniPcTerm::History(k) => history
                .get(*k)
                .ok_or_else(|| PipelineError::Message(format!("unipc: plan needs history[{k}]")))?,
        };
        parts.push((*coef as f32, t));
    }
    Ok(CudaTensor::lincomb(&parts)?)
}

/// Order-2 bh2 UniPC predictor-corrector (FastVideo defaults) with every
/// update a linear combination of latent-shaped tensors: device kernels on
/// GPU runs, the same math on host for CPU runs.
fn unipc_denoise(
    mut latents: CudaTensor,
    encoder_hs: &CudaTensor,
    sched: &mut FlowUniPCMultistepScheduler,
    ctx: &mut DenoiseCtx<'_>,
    mut observer: Option<&mut StepObserver<'_>>,
) -> Result<CudaTensor> {
    let ts: Vec<f32> = sched
        .inference_timesteps_i64()
        .iter()
        .map(|t| *t as f32)
        .collect();
    let mut history = std::collections::VecDeque::new();
    let mut last_sample: Option<CudaTensor> = None;
    for (i, &t) in ts.iter().enumerate() {
        let _step =
            super::log::StepTimer::start(format!("unipc step {}/{} t={t:.0}", i + 1, ts.len()));
        let velocity = dit_cfg(ctx, &latents, encoder_hs, t)?;
        let plan = sched.plan_step().map_err(PipelineError::Message)?;
        let converted =
            CudaTensor::lincomb(&[(1.0, &latents), (-(plan.convert_scale as f32), &velocity)])?;
        let corrected = match &plan.corrector {
            Some(terms) => {
                unipc_combine(terms, &latents, last_sample.as_ref(), &converted, &history)?
            }
            None => latents.clone(),
        };
        let prev = unipc_combine(
            &plan.predictor,
            &corrected,
            last_sample.as_ref(),
            &converted,
            &history,
        )?;
        history.push_front(converted);
        history.truncate(plan.history_len);
        last_sample = Some(corrected);
        latents = pin_first_frame(ctx.first_frame, prev)?;
        super::device::synchronize().map_err(|e| PipelineError::Message(e.to_string()))?;
        notify(&mut observer, i, ts.len(), t, &latents)?;
    }
    Ok(latents)
}

fn tokenize_prompt(path: &str, text: &str, max_len: usize) -> Result<(Vec<u32>, usize)> {
    fastvideo_models::tokenize_prompt(path, text, max_len)
        .map_err(|e| PipelineError::Message(e.to_string()))
}

fn load_rgb_frame(path: &str, height: usize, width: usize) -> Result<CudaTensor> {
    let img = image::open(path)
        .map_err(|e| PipelineError::Message(format!("open image {path}: {e}")))?
        .into_rgb8();
    let img = image::imageops::resize(
        &img,
        width as u32,
        height as u32,
        image::imageops::FilterType::Lanczos3,
    );
    let mut data = vec![0.0f32; 3 * height * width];
    for y in 0..height {
        for x in 0..width {
            let p = img.get_pixel(x as u32, y as u32);
            for ch in 0..3 {
                let v = f32::from(p[ch]) / 127.5 - 1.0;
                data[ch * height * width + y * width + x] = v;
            }
        }
    }
    // [1, 3, 1, H, W] single-frame video for VAE encode
    CudaTensor::from_vec(data, vec![1, 3, 1, height, width]).map_err(Into::into)
}

/// Write `[1, C>=3, F, H, W]` video in `[-1, 1]` as `frame-%03d.png`.
pub fn write_frames(video: &CudaTensor, dir: &Path) -> Result<Vec<String>> {
    if video.rank() != 5 || video.shape[0] != 1 {
        return Err(PipelineError::Message(format!(
            "expected 1CTHW video, got {:?}",
            video.shape
        )));
    }
    let (c, t, h, w) = (
        video.shape[1],
        video.shape[2],
        video.shape[3],
        video.shape[4],
    );
    if c < 3 {
        return Err(PipelineError::Message("video needs RGB channels".into()));
    }
    // [1, C, T, H, W] → [T, 3, H, W], the per-frame layout the packer takes.
    let by_frame = video
        .reshape(vec![c, t, h, w])?
        .narrow(0, 0, 3)?
        .permute(&[1, 0, 2, 3])?;
    let rgb = frames_to_rgb8(&by_frame)?;
    let mut writer = VideoWriter::spawn(dir, 0, false)?;
    writer.push(0, h, w, rgb)?;
    Ok(writer.finish()?.0)
}

/// `[frames, 3, H, W]` in `[-1, 1]` → interleaved 8-bit RGB, `[frames, H, W, 3]`.
///
/// On a device tensor this is one kernel plus a 3-byte-per-pixel copy down.
/// The host loop only runs when the tensor has no device buffer, i.e. CPU
/// builds and tests: a GPU run never silently converts on the host.
pub fn frames_to_rgb8(frames: &CudaTensor) -> Result<Vec<u8>> {
    let [f, c, h, w] = frames.shape[..] else {
        return Err(PipelineError::Message(format!(
            "frames_to_rgb8 expects [frames, 3, H, W], got {:?}",
            frames.shape
        )));
    };
    if c != 3 {
        return Err(PipelineError::Message(format!(
            "frames_to_rgb8 needs 3 channels, got {c}"
        )));
    }
    #[cfg(feature = "cuda")]
    {
        let mut on_device = frames.clone();
        on_device.ensure_device()?;
        if let Some(slice) = on_device.device_slice() {
            return Ok(super::ops::pack_rgb_u8_device(
                slice, f, h, w, 127.5, 127.5,
            )?);
        }
    }
    let host = frames.host_cow()?;
    let plane = h * w;
    let mut rgb = vec![0u8; f * plane * 3];
    for (i, px) in rgb.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let (fi, p) = (i / plane, i % plane);
        for (ch, out) in px.iter_mut().enumerate() {
            let v = host[(fi * 3 + ch) * plane + p];
            *out = ((v + 1.0) * 127.5).clamp(0.0, 255.0) as u8;
        }
    }
    Ok(rgb)
}

pub use super::writer::{active_writers, PngMode, VideoWriter, WriterStats};

/// Interleaved `[-1, 1]` samples as a 16-bit PCM WAV. `samples.len()` must be
/// a whole number of `channels`-wide frames. Out-of-range values saturate
/// rather than wrap: a decoder overshooting by 1% must not become a click.
pub fn write_wav(path: &Path, samples: &[f32], channels: u16, sample_rate: u32) -> Result<()> {
    use std::io::Write as _;
    if channels == 0 || !samples.len().is_multiple_of(usize::from(channels)) {
        return Err(PipelineError::Message(format!(
            "{} samples is not whole {channels}-channel frames",
            samples.len()
        )));
    }
    let data_len = u32::try_from(samples.len() * 2)
        .ok()
        .filter(|n| *n <= u32::MAX - 36)
        .ok_or_else(|| PipelineError::Message("audio too long for a WAV header".into()))?;
    let block = channels * 2;
    let mut buf = Vec::with_capacity(44 + samples.len() * 2);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_len).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * u32::from(block)).to_le_bytes());
    buf.extend_from_slice(&block.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_len.to_le_bytes());
    for &v in samples {
        let q = (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&q.to_le_bytes());
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| PipelineError::Message(e.to_string()))?;
    }
    std::fs::File::create(path)
        .and_then(|mut f| f.write_all(&buf))
        .map_err(|e| PipelineError::Message(format!("{}: {e}", path.display())))
}

/// `[channels, samples]` planar (what the audio decoders emit) → interleaved.
pub fn interleave_audio(planar: &[f32], channels: usize) -> Result<Vec<f32>> {
    if channels == 0 || !planar.len().is_multiple_of(channels) {
        return Err(PipelineError::Message(format!(
            "{} samples over {channels} channels",
            planar.len()
        )));
    }
    let n = planar.len() / channels;
    let mut out = Vec::with_capacity(planar.len());
    for i in 0..n {
        for c in 0..channels {
            out.push(planar[c * n + i]);
        }
    }
    Ok(out)
}

/// Whether an `ffmpeg` binary runs here (checked once per process).
fn ffmpeg_available() -> bool {
    static FOUND: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FOUND.get_or_init(|| {
        let ok = Command::new("ffmpeg")
            .arg("-version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if !ok {
            super::log::info(format_args!("mp4 skipped: ffmpeg not available"));
        }
        ok
    })
}

/// Mux `frame-%03d.png` in `dir` into `dir/output.mp4`.
pub fn mux_mp4(dir: &Path, fps: u32) -> Result<String> {
    let out = dir.join("output.mp4");
    let pattern = dir.join("frame-%03d.png");
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-nostats",
            "-framerate",
            &fps.to_string(),
            "-i",
            &pattern.to_string_lossy(),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            &out.to_string_lossy(),
        ])
        .status()
        .map_err(|e| PipelineError::Message(format!("ffmpeg not available: {e}")))?;
    if !status.success() {
        return Err(PipelineError::Message(format!(
            "ffmpeg failed with {status}"
        )));
    }
    Ok(out.to_string_lossy().into_owned())
}

/// The numerics a UMT5 encode runs with: resolved inside the f32-activation
/// scope [`Umt5Encoder::forward`] runs in, so the `act` field is what the
/// encode used, not the DiT's default.
fn umt5_numerics() -> prompt_cache::Numerics {
    super::tensor::with_bf16_act(false, prompt_cache::Numerics::live)
}

/// Wan's prompt-cache key ([`prompt_cache::WAN_KEY`]): the prompt, the
/// tokenizer digest, the padded length, then the UMT5 file identity
/// ([`prompt_cache::identity::files_head`]) and the numerics of the encode.
fn wan_text_key(
    prompt: &str,
    tokenizer_sha: &[u8; 32],
    text_len: usize,
    identity: &[u8; 32],
    numerics: &prompt_cache::Numerics,
) -> [u8; 32] {
    prompt_cache::WAN_KEY.key(
        prompt,
        tokenizer_sha,
        text_len as u64,
        &[identity.as_slice(), &numerics.field()],
    )
}

#[cfg(test)]
mod text_key_tests {
    use super::*;
    use crate::rt::prompt_cache::{Gemm, Numerics};

    /// An H100-class card with the default GEMM math; UMT5's f32
    /// activations.
    const NUM: Numerics = Numerics {
        gemm: Gemm::Bf16,
        arch: Some((9, 0)),
        bf16_act: false,
    };

    #[test]
    fn the_umt5_numerics_are_its_f32_activations_whatever_the_default() {
        for default in [true, false] {
            let n = super::super::tensor::with_bf16_act(default, umt5_numerics);
            assert!(!n.bf16_act, "default {default}");
            assert!(n.field().ends_with(b";act=f32"));
        }
    }

    #[test]
    fn the_wan_key_is_pinned_and_follows_the_numerics() {
        let tok = prompt_cache::sha256(b"");
        let key = wan_text_key("a cat", &tok, 512, &[3; 32], &NUM);
        // Pinned (recomputed independently with Python hashlib, ADR-0021 "B4c2").
        assert_eq!(
            prompt_cache::hex(&key),
            "1f09144a175a39a3fe78a56c6b6f2cadaf75940662b82baa30096b62ffde2f0e"
        );
        assert_eq!(key, wan_text_key("a cat", &tok, 512, &[3; 32], &NUM));
        // Gap 3: the resolved GEMM math (FASTVIDEO_BF16 / FASTVIDEO_TF32 on a
        // tensor-core card), the card, the activations.
        let others = [
            Numerics {
                gemm: Gemm::Tf32,
                ..NUM
            },
            Numerics {
                gemm: Gemm::F32,
                ..NUM
            },
            Numerics {
                gemm: Gemm::Host,
                arch: None,
                ..NUM
            },
            Numerics {
                arch: Some((12, 0)),
                ..NUM
            },
            Numerics {
                bf16_act: true,
                ..NUM
            },
        ]
        .map(|n| wan_text_key("a cat", &tok, 512, &[3; 32], &n));
        for (i, a) in others.iter().enumerate() {
            assert_ne!(*a, key, "{i}");
            for b in &others[i + 1..] {
                assert_ne!(a, b);
            }
        }
        // The rest still moves it.
        assert_ne!(key, wan_text_key("a cat ", &tok, 512, &[3; 32], &NUM));
        assert_ne!(key, wan_text_key("a cat", &tok, 226, &[3; 32], &NUM));
        assert_ne!(key, wan_text_key("a cat", &tok, 512, &[4; 32], &NUM));
        // And it is never the pre-B4c2 key of the same prompt and weights.
        assert_ne!(
            key,
            prompt_cache::WAN_KEY_V1.key("a cat", &tok, 512, &[[3u8; 32].as_slice()])
        );
    }
}

#[cfg(test)]
mod step_distill_tests {
    use super::*;

    #[test]
    fn lightx2v_sigmas_and_the_euler_update_end_on_x0() {
        // WanStepDistillScheduler: [1000, 750, 500, 250] at shift 5.
        let sched = SelfForcingSchedule::new(&[1000, 750, 500, 250], 5.0, 1000, true);
        let want = [
            (1.0f32, 0.9375f32),
            (0.9375, 0.833_333_3),
            (0.833_333_3, 0.625),
            (0.625, 0.0),
        ];
        for (i, (s, n)) in want.iter().enumerate() {
            let (gs, gn) = step_distill_sigmas(&sched, i);
            assert!(
                (gs - s).abs() < 1e-5 && (gn - n).abs() < 1e-5,
                "step {i}: {gs} {gn}"
            );
        }
        // A velocity field that is exact for the flow (v = noise - x0) lands
        // on x0 after the four updates, whatever the grid.
        let (x0, noise) = (0.75f32, -1.25f32);
        let mut x = noise; // sigma = 1 at the first step
        for i in 0..sched.num_steps() {
            let (s, n) = step_distill_sigmas(&sched, i);
            x += (n - s) * (noise - x0);
        }
        assert!((x - x0).abs() < 1e-5, "{x}");
    }
}

#[cfg(test)]
mod frame_output_tests {
    use super::*;

    /// The packer's byte mapping is the one the old per-pixel writer used:
    /// trunc(clamp((v + 1) * 127.5, 0, 255)), with -1 → 0 and 1 → 255.
    #[test]
    fn rgb8_mapping_matches_the_previous_writer() {
        let (f, h, w) = (2usize, 2usize, 3usize);
        let vals: Vec<f32> = (0..f * 3 * h * w)
            .map(|i| match i % 5 {
                0 => -1.0,
                1 => 1.0,
                2 => -2.5,
                3 => 0.0,
                _ => 0.25,
            })
            .collect();
        let frames = CudaTensor::from_vec(vals.clone(), vec![f, 3, h, w]).unwrap();
        let rgb = frames_to_rgb8(&frames).unwrap();
        assert_eq!(rgb.len(), f * h * w * 3);
        let plane = h * w;
        for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
            let (fi, p) = (i / plane, i % plane);
            for ch in 0..3 {
                let v = vals[(fi * 3 + ch) * plane + p];
                let want = ((v + 1.0) * 127.5).clamp(0.0, 255.0) as u8;
                assert_eq!(px[ch], want, "frame {fi} pixel {p} channel {ch}");
            }
        }
    }

    /// Batches pushed in order come out as `frame-%03d.png` in order, whatever
    /// the batch boundaries were.
    #[test]
    fn writer_numbers_frames_across_batches() {
        let dir = std::env::temp_dir().join(format!("fv-writer-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (h, w) = (4usize, 6usize);
        let mut writer = VideoWriter::spawn(&dir, 0, false).unwrap();
        writer.push(0, h, w, vec![10u8; 3 * h * w * 3]).unwrap();
        writer.push(3, h, w, vec![200u8; 2 * h * w * 3]).unwrap();
        let (paths, mp4) = writer.finish().unwrap();
        assert!(mp4.is_none());
        assert_eq!(paths.len(), 5);
        for (i, p) in paths.iter().enumerate() {
            assert!(p.ends_with(&format!("frame-{i:03}.png")), "{p}");
        }
        let last = image::open(&paths[4]).unwrap().to_rgb8();
        assert_eq!(last.dimensions(), (w as u32, h as u32));
        assert_eq!(last.get_pixel(0, 0).0, [200, 200, 200]);
        let first = image::open(&paths[0]).unwrap().to_rgb8();
        assert_eq!(first.get_pixel(0, 0).0, [10, 10, 10]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wav_header_and_samples_are_exact() {
        let path = std::env::temp_dir().join(format!("fv-wav-{}.wav", std::process::id()));
        // Stereo, planar in, 3 frames; one sample beyond full scale.
        let inter = interleave_audio(&[0.0, 0.5, -1.0, 1.5, -0.25, 0.0], 2).unwrap();
        assert_eq!(inter, vec![0.0, 1.5, 0.5, -0.25, -1.0, 0.0]);
        write_wav(&path, &inter, 2, 32_000).unwrap();
        let b = std::fs::read(&path).unwrap();
        assert_eq!(&b[..4], b"RIFF");
        assert_eq!(
            u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize,
            b.len() - 8
        );
        assert_eq!(
            u16::from_le_bytes(b[22..24].try_into().unwrap()),
            2,
            "channels"
        );
        assert_eq!(u32::from_le_bytes(b[24..28].try_into().unwrap()), 32_000);
        assert_eq!(
            u32::from_le_bytes(b[28..32].try_into().unwrap()),
            32_000 * 4,
            "byte rate"
        );
        assert_eq!(
            u32::from_le_bytes(b[40..44].try_into().unwrap()),
            12,
            "data bytes"
        );
        let pcm: Vec<i16> = b[44..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(
            pcm,
            vec![0, 32767, 16384, -8192, -32767, 0],
            "saturates, never wraps"
        );
        assert!(
            write_wav(&path, &[0.0; 3], 2, 32_000).is_err(),
            "ragged frames"
        );
        let _ = std::fs::remove_file(&path);
    }

    /// End to end through real ffmpeg: frames pushed in batches plus a WAV
    /// come out as one mp4 with a video and an AAC stream. Skipped where ffmpeg
    /// is not installed (it is on every box that generates).
    #[test]
    fn mp4_carries_the_audio_track() {
        let have = |bin: &str| {
            Command::new(bin)
                .arg("-version")
                .output()
                .is_ok_and(|o| o.status.success())
        };
        if !have("ffmpeg") || !have("ffprobe") {
            eprintln!("skip: ffmpeg/ffprobe not installed");
            return;
        }
        let dir = std::env::temp_dir().join(format!("fv-av-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let wav = dir.join("audio.wav");
        let tone: Vec<f32> = (0..32_000)
            .flat_map(|i| {
                let v = (i as f32 * 440.0 * std::f32::consts::TAU / 32_000.0).sin() * 0.3;
                [v, v]
            })
            .collect();
        write_wav(&wav, &tone, 2, 32_000).unwrap();
        let (h, w, fps) = (32usize, 48usize, 24u32);
        let mut writer =
            VideoWriter::spawn_with_audio(&dir.join("frames"), fps, true, Some(&wav)).unwrap();
        for batch in 0..3 {
            writer
                .push(
                    batch * 8,
                    h,
                    w,
                    vec![(60 * batch) as u8 + 40; 8 * h * w * 3],
                )
                .unwrap();
        }
        let (frames, mp4) = writer.finish().unwrap();
        assert_eq!(frames.len(), 24);
        let probe = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,codec_name",
                "-of",
                "csv=p=0",
            ])
            .arg(mp4.expect("an mp4 was requested"))
            .output()
            .unwrap();
        let streams = String::from_utf8_lossy(&probe.stdout);
        assert!(
            streams.contains("h264,video") && streams.contains("aac,audio"),
            "streams: {streams}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_missing_audio_track_is_an_error_before_any_frame() {
        let dir = std::env::temp_dir().join(format!("fv-writer-noaudio-{}", std::process::id()));
        let err =
            VideoWriter::spawn_with_audio(&dir, 24, true, Some(Path::new("/no/such/track.wav")));
        assert!(err
            .err()
            .is_some_and(|e| e.to_string().contains("does not exist")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A batch that is not whole frames is refused, and the error reaches the
    /// caller at `finish` rather than being lost on the worker thread.
    #[test]
    fn writer_reports_worker_errors() {
        let dir = std::env::temp_dir().join(format!("fv-writer-bad-{}", std::process::id()));
        let mut writer = VideoWriter::spawn(&dir, 0, false).unwrap();
        writer.push(0, 4, 4, vec![0u8; 7]).unwrap();
        let err = writer.finish().unwrap_err().to_string();
        assert!(err.contains("not whole"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Plan B3: the Wan load's settings from its snapshot resolve what the
/// readers they replaced resolved from the same sources.
#[cfg(test)]
mod load_settings_tests {
    use super::*;
    use crate::h3::pipeline::load_settings_tests::cases;
    use fastvideo_models::settings::parse;
    use fastvideo_models::wan::moe::{self, MoeResidency};

    #[test]
    fn wan_load_settings_resolve_as_before() {
        let arms: &[(&str, &[&str], bool)] = &[
            ("FASTVIDEO_WAN_CAUSAL_FPB", &["1", "3", "0", "junk"], true),
            ("FASTVIDEO_WAN_DIT_LAZY", &["0", "1", "junk"], true),
            ("FASTVIDEO_STREAMING_FETCH", &["1", " 1 ", "0"], false),
            (
                "FASTVIDEO_DIT_OFFLOAD",
                &["streamed", "resident", "junk"],
                true,
            ),
            (
                "FASTVIDEO_WAN_MOE",
                &["auto", "both", "swap", "junk"],
                false,
            ),
            (
                "FASTVIDEO_WAN_MOE_HEADROOM_GIB",
                &["12", "-1", "junk"],
                false,
            ),
            ("FASTVIDEO_WAN_VAE", &["", "full", "taehv", "junk"], false),
            ("FASTVIDEO_TAEHV_WEIGHTS", &["", "/no/such/taehv"], false),
            ("FASTVIDEO_TAE_DIR", &["", "/tae"], false),
        ];
        let root = Path::new("/weights/wan");
        for case in cases(arms) {
            let s = case.snapshot();
            let what = format!("env={:?} table={:?}", case.env, case.table);
            for fpb in [1usize, 3] {
                assert_eq!(
                    parse::usize_or(case.layered("FASTVIDEO_WAN_CAUSAL_FPB").as_deref(), fpb),
                    s.usize_flag("FASTVIDEO_WAN_CAUSAL_FPB", fpb),
                    "{what}"
                );
            }
            let streaming = case
                .env("FASTVIDEO_STREAMING_FETCH")
                .is_some_and(|v| v.trim() == "1");
            assert_eq!(
                streaming,
                fastvideo_loader::stream::streaming_fetch_from(&s),
                "{what}"
            );
            for default in [false, true] {
                assert_eq!(
                    parse::flag(case.layered("FASTVIDEO_WAN_DIT_LAZY").as_deref(), default),
                    s.bool_flag("FASTVIDEO_WAN_DIT_LAZY", default),
                    "{what}"
                );
            }
            let offload = match case.layered(crate::rt::offload::ENV) {
                Some(v) => super::super::offload::DitOffload::parse(&v)
                    .map_err(|e| format!("{}: {e}", crate::rt::offload::ENV)),
                None => Ok(super::super::offload::DitOffload::Auto),
            };
            assert_eq!(
                offload,
                super::super::offload::DitOffload::from_settings_or(&s, None),
                "{what}"
            );
            let asked = case
                .env(moe::ENV)
                .map_or(Ok(MoeResidency::Auto), |v| MoeResidency::parse(&v));
            assert_eq!(asked, MoeResidency::from_settings(&s), "{what}");
            let gib = case
                .env(moe::HEADROOM_ENV)
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|g| g.is_finite() && *g >= 0.0)
                .unwrap_or(moe::DEFAULT_HEADROOM_GIB);
            assert_eq!(
                (gib * f64::from(1u32 << 30)) as u64,
                moe::headroom_bytes_from(&s),
                "{what}"
            );
            let vae = match case
                .env("FASTVIDEO_WAN_VAE")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str()
            {
                "" | "auto" => Some(WanVaeChoice::Auto),
                "full" | "wan" | "vae" | "official" => Some(WanVaeChoice::Full),
                "taehv" | "tae" | "tiny" => Some(WanVaeChoice::Taehv),
                _ => None,
            };
            assert_eq!(vae, WanVaeChoice::from_settings(&s).ok(), "{what}");
            // load_taehv: unset / empty is no TAEHV; a path that does not
            // load is an error naming it.
            let taehv = load_taehv(TaeArch::Wan, &s).map(|t| t.is_some());
            match case
                .env("FASTVIDEO_TAEHV_WEIGHTS")
                .filter(|d| !d.is_empty())
            {
                None => assert!(matches!(taehv, Ok(false)), "{what}"),
                Some(_) => assert!(taehv.is_err(), "{what}"),
            }
            let mut dirs = Vec::new();
            if let Some(d) = case.env("FASTVIDEO_TAE_DIR").filter(|d| !d.is_empty()) {
                dirs.push(std::path::PathBuf::from(d));
            }
            let got = default_taehv_dirs(root, &s);
            assert_eq!(dirs[..], got[..dirs.len()], "{what}");
            assert_eq!(got[dirs.len()], root.join("taehv"), "{what}");
        }
    }
}
