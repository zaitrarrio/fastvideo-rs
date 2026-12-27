//! LTX-2 stages: each judges one part of the port against the reference dump
//! written by `scripts/gpu/ltx2_oracle.py` (see docs/ports/ltx2.md, section j).
//! Owned by the LTX-2 track; `main.rs` only dispatches here.
//!
//! Every stage feeds **our** code the **oracle's** input for that stage, so an
//! error belongs to the code the stage names and not to whatever ran before
//! it. All stages share one report name (`ltx2`); pass the global
//! `--tag <stage>` to keep their JSON files apart.
//!
//! Precision: the global `--mode exact` (the default) runs every GEMM in
//! float32, which is what the `_f32` oracle variants are compared under. The
//! 19B DiT does not fit 96 GB that way — its stages say so and want
//! `--mode fast` (bf16 weights, what production runs).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::Context;
use fastvideo_cudarc::llm::DecoderConfig;
use fastvideo_cudarc::ltx2::audio_vae::AudioDecoder;
use fastvideo_cudarc::ltx2::keys::{Keys, Layout};
use fastvideo_cudarc::ltx2::pipeline::{
    self as ltx2_pipeline, Decoders, Ltx2Paths, Ltx2Pipeline, Ltx2Request, PipelineOptions,
    TextResidency,
};
use fastvideo_cudarc::ltx2::slim::{copy_dir_files, write_slim_decoder, EmbedDtype, SlimOptions};
use fastvideo_cudarc::ltx2::text::{HiddenStack, PaddedPrompt, TextConnectors};
use fastvideo_cudarc::ltx2::transformer::{Ltx2Transformer, Ropes};
use fastvideo_cudarc::ltx2::vae::VideoDecoder;
use fastvideo_cudarc::ltx2::vocoder::Vocoder;
use fastvideo_cudarc::rt::weights::WeightMap;
use fastvideo_cudarc::wan::pipeline::{interleave_audio, write_wav};
use fastvideo_cudarc::CudaTensor;
use fastvideo_models::ltx2::config::{
    ltx2_19b_distilled, ltx2_23_22b_distilled, ltx2_5_22b_distilled, Ltx2Config,
};
use fastvideo_models::ltx2::memory::{plan_distilled_two_stage, PlanOptions};
use fastvideo_models::ltx2::{Ltx2RopeTables, Ltx2Schedule, Rtx5090Workload, SplitRope};
use serde_json::json;

use crate::metrics::diff;
use crate::model::measure;
use crate::report::{Report, StageResult};
use crate::st::F32Tensor;

/// Which distilled LTX checkpoint the port targets (`gen` loads the matching config).
#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub enum ModelVersion {
    /// LTX-2.0 19B distilled, deterministic Euler stage 1.
    #[value(name = "2.0")]
    V20,
    /// LTX-2.3 22B distilled, Euler + optional 5+2 / 8+3 two-stage.
    #[value(name = "2.3")]
    V23,
    /// LTX-2.5 22B distilled, ancestral Euler stage 1.
    #[value(name = "2.5")]
    V25,
}

impl ModelVersion {
    pub fn config(self) -> Ltx2Config {
        match self {
            Self::V20 => ltx2_19b_distilled(),
            Self::V23 => ltx2_23_22b_distilled(),
            Self::V25 => ltx2_5_22b_distilled(),
        }
    }
}

// clap subcommand: one value per process, so the variant sizes do not matter.
#[allow(clippy::large_enum_variant)]
#[derive(clap::Subcommand, Debug)]
pub enum Stage {
    /// Print the configuration the port targets.
    Info,
    /// Tokenizer parity, Gemma's 49 hidden states, and both connector outputs.
    Text {
        /// `Lightricks/LTX-2` snapshot: reads `tokenizer/tokenizer.json` and
        /// `text_encoder/model-*-of-00011.safetensors`.
        #[arg(long)]
        weights: PathBuf,
        /// The distilled connectors: `ltx-2-19b-distilled.safetensors`, or a
        /// diffusers folder holding (or being) `connectors/`. The connectors
        /// under `--weights` are the *dev* model's and do not match a
        /// distilled oracle.
        #[arg(long)]
        dit: PathBuf,
        /// `--out` file of `ltx2_oracle.py` (stages `text` and `conn`).
        #[arg(long)]
        oracle: PathBuf,
        /// `--meta` file of `ltx2_oracle.py`, for the prompt. Defaults to the
        /// oracle path with a `.json` extension.
        #[arg(long)]
        meta: Option<PathBuf>,
        /// The prompt, when no meta file is at hand.
        #[arg(long)]
        prompt: Option<String>,
        #[arg(long, default_value = "cuda")]
        device: String,
        /// Skip our Gemma forward (47 GB of float32 shards streamed once) and
        /// judge the connectors on the oracle's hidden states only.
        #[arg(long)]
        skip_llm: bool,
        /// Connector outputs against the oracle's float32 rerun.
        #[arg(long, default_value_t = 1e-3)]
        max_rel: f64,
        /// Our Gemma states against the bf16 reference, late layers.
        #[arg(long, default_value_t = 5e-2)]
        max_rel_llm: f64,
        /// Connector outputs when chained on *our* Gemma states (bf16 reference
        /// upstream, so this is a sanity bound, not a parity gate).
        #[arg(long, default_value_t = 0.15)]
        max_rel_e2e: f64,
    },
    /// The audio VAE decoder and the vocoder on the oracle's fixed latent,
    /// float32 on both sides (run with the default `--mode exact`).
    Audio {
        /// A diffusers LTX-2 snapshot: reads `audio_vae/` and `vocoder/`
        /// (identical in `Lightricks/LTX-2` and the distilled conversion).
        #[arg(long)]
        weights: PathBuf,
        /// `--out` file of `ltx2_oracle.py` (stage `audio`).
        #[arg(long)]
        oracle: PathBuf,
        #[arg(long, default_value = "cuda")]
        device: String,
        /// Also write our waveform here as a 24 kHz stereo WAV, for ears.
        #[arg(long)]
        wav: Option<PathBuf>,
        /// Log-mel, relative L2.
        #[arg(long, default_value_t = 1e-4)]
        max_rel_mel: f64,
        /// Waveform signal-to-error ratio on the oracle's mel, dB.
        #[arg(long, default_value_t = 60.0)]
        min_snr_db: f64,
        /// The same with our own mel upstream.
        #[arg(long, default_value_t = 50.0)]
        min_snr_db_e2e: f64,
    },
    /// The video VAE decoder on the oracle's fixed latent, float32 on both
    /// sides (default `--mode exact`), whole and streamed in small chunks.
    Vae {
        /// A diffusers LTX-2 snapshot: reads `vae/` (identical in
        /// `Lightricks/LTX-2` and the distilled conversion).
        #[arg(long)]
        weights: PathBuf,
        /// `--out` file of `ltx2_oracle.py` (stage `vae`).
        #[arg(long)]
        oracle: PathBuf,
        #[arg(long, default_value = "cuda")]
        device: String,
        /// Pixels live in [-1, 1].
        #[arg(long, default_value_t = 1e-3)]
        max_abs: f64,
        #[arg(long, default_value_t = 1e-4)]
        max_rmse: f64,
        /// Streaming is the same arithmetic in another order of arrival; only
        /// cuDNN picking another algorithm for another shape may show here.
        #[arg(long, default_value_t = 1e-4)]
        max_abs_streamed: f64,
    },
    /// The rotary tables, then one DiT forward on the oracle's seeded latents
    /// and connector outputs, diffed at three blocks and at both outputs.
    /// Needs the global `--mode fast`: 19B parameters are 38 GB as bf16 and
    /// 76 GB as the float32 that `--mode exact` would load.
    Dit {
        /// The distilled DiT: `ltx-2-19b-distilled.safetensors`, or a
        /// diffusers folder holding (or being) `transformer/`.
        #[arg(long)]
        dit: PathBuf,
        /// `--out` file of `ltx2_oracle.py` (stages `text`, `conn`, `dit`).
        #[arg(long)]
        oracle: PathBuf,
        #[arg(long, default_value = "cuda")]
        device: String,
        #[command(flatten)]
        geometry: Geometry,
        /// Only compare the rotary tables (host arithmetic, no weights read).
        #[arg(long)]
        rope_only: bool,
        /// cos/sin against the reference's tables.
        #[arg(long, default_value_t = 1e-6)]
        max_abs_rope: f64,
        /// Output of block 0 against a bf16 reference.
        #[arg(long, default_value_t = 2e-3)]
        max_rel_first: f64,
        /// Later blocks and both velocities.
        #[arg(long, default_value_t = 2e-2)]
        max_rel: f64,
        /// With a float32 reference in the file (`--dit-dtype both`): ours may
        /// be this many times as far from float32 as the bf16 reference is.
        #[arg(long, default_value_t = 1.25)]
        floor_factor: f64,
    },
    /// The 8-step distilled loop from the oracle's noise on the oracle's
    /// connector outputs, diffed after every step; with `--weights`, the final
    /// latents decoded at full size as well. Needs `--mode fast` (see `dit`).
    Loop {
        /// The distilled DiT (single file or diffusers `transformer/`).
        #[arg(long)]
        dit: PathBuf,
        /// `--out` file of `ltx2_oracle.py --sample`.
        #[arg(long)]
        oracle: PathBuf,
        /// A diffusers snapshot with `vae/`, `audio_vae/`, `vocoder/`: also
        /// compare decoded frames and audio against the oracle's.
        #[arg(long)]
        weights: Option<PathBuf>,
        #[arg(long, default_value = "cuda")]
        device: String,
        #[command(flatten)]
        geometry: Geometry,
        /// Latents after each of the first four steps (sigma 1 → 0.975), where
        /// the trajectory has barely moved and a wrong update rule, sigma or
        /// velocity shows undiluted. Measured on hardware: 6e-4 … 3.4e-3.
        #[arg(long, default_value_t = 5e-3)]
        max_rel_first: f64,
        /// Reference line for the last four steps — *recorded, not gated*
        /// against a bf16 dump. Those steps take 93% of the way to the data, and
        /// a few-step distilled sampler roughly doubles a rounding-level
        /// difference per step (measured 2e-2 → 3e-1 here, the same shape on the
        /// H3 port, both with clean clips): against a reference whose own
        /// residual stream is bf16 that number measures the sampler's
        /// sensitivity, not the port. With `sample32.*` in the file every step
        /// *is* gated, against the measured floor.
        #[arg(long, default_value_t = 5e-2)]
        max_rel: f64,
        /// Our decoders on the *oracle's* final latents (decoder parity at
        /// production size), and on our own (the whole chain).
        #[arg(long, default_value_t = 45.0)]
        min_psnr_db: f64,
        #[arg(long, default_value_t = 35.0)]
        min_psnr_db_e2e: f64,
        /// As for `dit`: the gate when `sample32.*` is in the file.
        #[arg(long, default_value_t = 1.25)]
        floor_factor: f64,
    },
    /// Generate a clip end to end: prompt → mp4 with sound, plus timings and
    /// peak VRAM. Needs `--mode fast`.
    Gen {
        /// Distilled model family: `2.0` (19B, Euler) or `2.5` (22B, ancestral).
        #[arg(long, value_enum, default_value_t = ModelVersion::V20)]
        model_version: ModelVersion,
        /// A diffusers LTX-2 snapshot: `tokenizer/`, `text_encoder/`, `vae/`,
        /// `audio_vae/`, `vocoder/`.
        #[arg(long)]
        weights: PathBuf,
        /// The distilled DiT + connectors: `ltx-2-19b-distilled.safetensors`, or
        /// a diffusers root with `transformer/` and `connectors/`.
        #[arg(long)]
        dit: PathBuf,
        #[arg(long)]
        prompt: String,
        /// Output directory: `output.mp4`, `audio.wav`, `frame-NNN.png`.
        #[arg(long)]
        clip: PathBuf,
        #[arg(long, default_value_t = 10)]
        seed: u64,
        /// A prompt set (`scripts/gpu/prompts-eval.json`): every prompt runs in
        /// this one process (warm after the first), each clip under
        /// `<clip>/<name>/`, and `benchmark.json` beside the clip dir holds
        /// each prompt's numbers and their medians. `--prompt` / `--seed` are
        /// then unused.
        #[arg(long)]
        prompts: Option<PathBuf>,
        #[arg(long, default_value = "cuda")]
        device: String,
        #[command(flatten)]
        geometry: GenGeometry,
        /// Frames and WAV only (no ffmpeg needed).
        #[arg(long)]
        no_mp4: bool,
        /// Directory of the text-conditioning cache. Default:
        /// `$FASTVIDEO_CACHE` / `$XDG_CACHE_HOME/fastvideo` / `~/.cache/fastvideo`,
        /// under `ltx2-text`. A hit skips Gemma and the connectors entirely.
        #[arg(long)]
        text_cache: Option<PathBuf>,
        /// Always encode the prompt; neither read nor write the cache.
        #[arg(long)]
        no_text_cache: bool,
        /// Generate once untimed first (cache bypassed, outputs under
        /// `<clip>/warmup`), then the reported run on the loaded pipeline.
        #[arg(long)]
        warm: bool,
        /// Another root for `tokenizer/` + `text_encoder/`: the output of
        /// `ltx2 slim-text`. Default: under `--weights`.
        #[arg(long)]
        text_weights: Option<PathBuf>,
        /// `auto` (resident when the device has room beside the DiT),
        /// `resident` or `streamed`. `FASTVIDEO_LTX2_TEXT` overrides.
        #[arg(long, default_value = "auto")]
        text: String,
        /// DiT block residency: `auto` (resident when the free memory covers
        /// the resident plan, else streamed), `resident`, or `streamed`
        /// (blocks copied from pinned host memory one ahead of the computing
        /// block, decoders loaded only around their calls: the RTX 5090
        /// `--offload cpu` profile). Default: `FASTVIDEO_DIT_OFFLOAD`, else `auto`.
        #[arg(long)]
        dit_offload: Option<String>,
        /// The reference's `--offload` placement: `none` (each model by its
        /// own policy) or `cpu` (sol-engine's BF16 RTX 5090 profile: DiT and
        /// Gemma streamed, connectors / upsampler / VAEs on the device only
        /// around their calls). Default: `FASTVIDEO_LTX_OFFLOAD`, else `none`.
        #[arg(long)]
        offload: Option<String>,
        /// Run as if the card had only this many GiB (e.g. 32 on a 96 GB card
        /// to emulate an RTX 5090): every auto policy decides for that card,
        /// the rest is held back, and a phase peaking above it fails the run.
        /// Default: `FASTVIDEO_DEVICE_BUDGET_GIB`.
        #[arg(long)]
        device_budget_gib: Option<f64>,
        /// Distilled two-stage: half-res stage-1 → spatial ×2 → 3-step stage-2
        /// (one unguided forward per step). Requires `--model-version 2.3` or
        /// `2.5` and `latent_upsampler/` under `--weights`.
        #[arg(long, default_value_t = false)]
        two_stage: bool,
        /// DiffVAE diffusion video decoder instead of the conv VAE.
        /// Requires `--model-version 2.5` and `diffusion_decoder/` under `--weights`.
        #[arg(long, default_value_t = false)]
        diff_vae: bool,
        /// First-frame PNG/JPEG for I2V encode (`docs/ports/ltx2.md`).
        #[arg(long)]
        image: Option<PathBuf>,
        /// More image conditionings, `PATH@FRAME[@STRENGTH[@CRF]]` (the
        /// reference's `--image PATH FRAME_IDX STRENGTH [CRF]`); `FRAME` may
        /// be `last` (`num_frames - 1`). Repeatable.
        #[arg(long = "cond-image")]
        cond_image: Vec<String>,
        /// IC-LoRA reference-to-video (`ic_lora.py --video-conditioning`): a
        /// still (the Ingredients reference sheet) looped into a static clip
        /// of the output's length, conditioned on at stage 1 with the
        /// `--ic-lora` fused. Needs `--two-stage` and runs a dense stage 2.
        #[arg(long)]
        reference: Option<PathBuf>,
        /// The IC-LoRA file (`ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors`).
        /// Default: `FASTVIDEO_LTX2_IC_LORA`.
        #[arg(long)]
        ic_lora: Option<PathBuf>,
        /// `--reference`'s conditioning strength (denoise mask `1 − s`), 0 to 1.
        #[arg(long, default_value_t = 1.0)]
        reference_strength: f32,
        /// The IC-LoRA's stage-1 fuse strength.
        #[arg(long, default_value_t = 1.0)]
        ic_lora_strength: f32,
        /// Audio-to-video (`a2vid_two_stage.py --audio-path`, on the distilled
        /// 2.5 stages): the driving audio file, VAE-encoded and pinned clean
        /// on both stages; the output carries this audio. Must last at least
        /// `num_frames / frame_rate`.
        #[arg(long)]
        audio: Option<PathBuf>,
        /// Retake / extend (`ltx_pipelines/retake.py`, LTX-Desktop's extend;
        /// one distilled stage at `--width` x `--height`): the oracle's spec,
        /// `retake:SRC:START:END:av|v|a` or `extend:SRC:FRAMES:start|end`.
        /// The frame count and rate follow the source (the whole source, cut
        /// to 8k+1 frames, plus any extension); not with `--two-stage`.
        #[arg(long)]
        edit: Option<String>,
        /// Guided audio-to-video (`a2vid_two_stage.py` proper, needs `--audio`,
        /// `--two-stage`, `--dense-stage2` and `--model-version 2.5`): `--dit`
        /// names the LTX-2.5 *dev* transformer (`ltx25-dev/transformer_full`),
        /// stage 1 runs the multimodal guider (CFG, STG on block 28, modality
        /// guidance, rescale 0.7) over the `LTX2Scheduler` schedule, stage 2
        /// the distilled LoRA (beside `--weights`) fused at 1. The unfused
        /// base stays in pinned host memory (`FASTVIDEO_LTX2_LORA_BASE`).
        #[arg(long)]
        guided: bool,
        /// `--guided`: the video CFG scale (the reference default 3).
        #[arg(long)]
        guidance_scale: Option<f32>,
        /// `--guided`: stage-1 steps (the reference default 30).
        #[arg(long)]
        num_inference_steps: Option<usize>,
        /// `--guided`: the negative prompt (default: the reference CLI's).
        #[arg(long)]
        negative_prompt: Option<String>,
        /// LTX-2.5 stage-2 Sol route (needs `--two-stage`, 3 refine steps):
        /// video self-attention on layer 0 dense, layers 1-47 on the Sol-Attn
        /// kernel at tau 1.0 / 1.25 / 1.5 (one per forward, `thresh_type=diag`,
        /// no sinks). Cross- and audio attention stay dense. On by default for
        /// the 2.5 distilled two-stage, as in the reference profile.
        #[arg(long, default_value_t = false)]
        sol_stage2: bool,
        /// Dense stage 2 (the reference's "Dense Stage 2" control column).
        #[arg(long, default_value_t = false)]
        dense_stage2: bool,
        /// LTX-2.3 stage-2 PISA route (needs `--two-stage`, 3 refine steps):
        /// video self-attention on layers 0-1 dense, layers 2-47 on the PISA
        /// score-route kernel at sparsity 0.9, block 64.
        #[arg(long, default_value_t = false)]
        pisa_stage2: bool,
        /// LTX-2.3 official HQ (sol-engine `models/ltx23.toml`): the *dev*
        /// DiT (`--dit …/ltx-2.3-22b-dev.safetensors`, the distilled LoRA
        /// found beside it fused at 0.25 for stage 1 and 0.5 for stage 2), a
        /// 15-step res2s stage 1 at CFG 3 (audio CFG 7) on the dev schedule,
        /// the 3-sigma stage 2, 1920x1088x241 at 24 fps unless
        /// `--height` / `--width` / `--num-frames` say otherwise, and
        /// sol-engine's negative prompt unless `--negative-prompt`. Needs
        /// `--model-version 2.3`; implies `--two-stage`.
        #[arg(long, default_value_t = false)]
        hq: bool,
        /// `taeltx2_3_wide.safetensors` (or its directory): decode video with
        /// madebyollin's wide LTX tiny autoencoder instead of the conv VAE,
        /// as sol-engine's LTX-2.5 refiner does. Audio is unchanged.
        /// Default: `FASTVIDEO_LTX2_TAE_WEIGHTS`.
        #[arg(long)]
        ltx_tae_weights: Option<PathBuf>,
        /// Silent clip (serve E4): skip the audio VAE and vocoder; no WAV, and
        /// the mp4 has no audio track.
        #[arg(long)]
        skip_audio_decode: bool,
        /// Serve E2: the timed run also delivers its frames and audio to an
        /// in-memory frame sink (PNG frames kept) and checks the sink's
        /// frames are byte-identical to the `frame-NNN.png` files.
        #[arg(long)]
        sink_check: bool,
    },
    /// Decode only: the conv video VAE on saved latents
    /// (`FASTVIDEO_LTX2_SAVE_LATENTS` from a `gen`) or synthetic ones, at a
    /// `gen` workload's geometry and tiled as `gen` tiles it. Times each
    /// decoder asked for (split as `gen` reports it), optionally writes its
    /// frames for `compare-clips`. Needs `--mode fast`.
    VaeBench {
        /// Root holding `vae/`.
        #[arg(long)]
        weights: PathBuf,
        #[arg(long, value_enum, default_value_t = ModelVersion::V25)]
        model_version: ModelVersion,
        #[command(flatten)]
        geometry: GenGeometry,
        /// `<prefix>` of `<prefix>.f32` / `<prefix>.shape` latents `[1, C, F, H, W]`.
        /// Default: deterministic N(0, 1) latents of the geometry's shape.
        #[arg(long)]
        latents: Option<PathBuf>,
        /// `fast` (channels-last bf16), `streaming` (the f32 streaming
        /// decoder), or `both` (fast first).
        #[arg(long, default_value = "fast")]
        decoder: String,
        /// Write the timed decode's frames (`frame-NNN.png`) to `<clip>`, or to
        /// `<clip>/<decoder>` with `--decoder both`.
        #[arg(long)]
        clip: Option<PathBuf>,
        /// Decode once untimed first (plan search, allocator growth).
        #[arg(long)]
        warm: bool,
        /// With `--clip`, also encode `output.mp4` (gen's writer and ffmpeg).
        #[arg(long)]
        mp4: bool,
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value = "cuda")]
        device: String,
    },
    /// CPU only: rewrite the text encoder as the language model alone, its
    /// projections narrowed float32 → bf16 once, in load order (47 GB → 25.5 GB,
    /// or 23.5 GB with `--embed bf16`), plus a copy of `tokenizer/`.
    SlimText {
        /// Root holding `text_encoder/` and `tokenizer/`.
        #[arg(long)]
        weights: PathBuf,
        /// Output root: `<slim>/text_encoder/model-slim-*.safetensors`, `<slim>/tokenizer/`.
        #[arg(long)]
        slim: PathBuf,
        /// `f32` keeps the embedding rows bit-identical to the original's;
        /// `bf16` saves 2 GB and matches what a bf16 reference embeds.
        #[arg(long, default_value = "f32")]
        embed: String,
        #[arg(long, default_value_t = 5.0)]
        shard_gib: f64,
    },
}

/// The request geometry the oracle was run with (its own defaults).
#[derive(clap::Args, Debug, Clone, Copy)]
pub struct Geometry {
    #[arg(long, default_value_t = 512)]
    height: usize,
    #[arg(long, default_value_t = 768)]
    width: usize,
    #[arg(long, default_value_t = 121)]
    num_frames: usize,
    #[arg(long, default_value_t = 24.0)]
    frame_rate: f64,
}

/// `gen`'s geometry: the sol-engine single-GPU workload (`run_ltx25_gpu.sh`,
/// `LTX25_WORKLOAD`), each field overridable.
#[derive(clap::Args, Debug, Clone)]
pub struct GenGeometry {
    /// `4k5s` (3840x2176, 121 frames) or `1080p20s` (1920x1088, 481 frames),
    /// both at 24 fps. `--height`/`--width`/`--num-frames`/`--frame-rate`
    /// override single fields.
    #[arg(long, default_value = "4k5s")]
    workload: String,
    #[arg(long)]
    height: Option<usize>,
    #[arg(long)]
    width: Option<usize>,
    #[arg(long)]
    num_frames: Option<usize>,
    #[arg(long)]
    frame_rate: Option<f64>,
}

impl GenGeometry {
    fn resolve(&self) -> anyhow::Result<Geometry> {
        let w = Rtx5090Workload::from_name(&self.workload).ok_or_else(|| {
            anyhow::anyhow!("--workload {}: expected 4k5s or 1080p20s", self.workload)
        })?;
        Ok(Geometry {
            height: self.height.unwrap_or(w.height()),
            width: self.width.unwrap_or(w.width()),
            num_frames: self.num_frames.unwrap_or(w.num_frames()),
            frame_rate: self.frame_rate.unwrap_or(w.frame_rate()),
        })
    }
}

pub fn run(report: &mut Report, stage: &Stage) -> StageResult<()> {
    match stage {
        Stage::Info => {
            let c = ltx2_19b_distilled();
            report.set("config", format!("{c:?}"));
            Ok(())
        }
        Stage::Text {
            weights,
            dit,
            oracle,
            meta,
            prompt,
            device,
            skip_llm,
            max_rel,
            max_rel_llm,
            max_rel_e2e,
        } => text(
            report,
            &TextArgs {
                weights,
                dit,
                oracle,
                meta: meta.as_deref(),
                prompt: prompt.as_deref(),
                device,
                skip_llm: *skip_llm,
            },
            [*max_rel, *max_rel_llm, *max_rel_e2e],
        ),
        Stage::Audio {
            weights,
            oracle,
            device,
            wav,
            max_rel_mel,
            min_snr_db,
            min_snr_db_e2e,
        } => audio(
            report,
            weights,
            oracle,
            device,
            wav.as_deref(),
            [*max_rel_mel, *min_snr_db, *min_snr_db_e2e],
        ),
        Stage::Vae {
            weights,
            oracle,
            device,
            max_abs,
            max_rmse,
            max_abs_streamed,
        } => vae(
            report,
            weights,
            oracle,
            device,
            [*max_abs, *max_rmse, *max_abs_streamed],
        ),
        Stage::Dit {
            dit: path,
            oracle,
            device,
            geometry,
            rope_only,
            max_abs_rope,
            max_rel_first,
            max_rel,
            floor_factor,
        } => dit(
            report,
            path,
            oracle,
            device,
            *geometry,
            *rope_only,
            [*max_abs_rope, *max_rel_first, *max_rel, *floor_factor],
        ),
        Stage::Loop {
            dit: path,
            oracle,
            weights,
            device,
            geometry,
            max_rel_first,
            max_rel,
            min_psnr_db,
            min_psnr_db_e2e,
            floor_factor,
        } => sample_loop(
            report,
            path,
            oracle,
            weights.as_deref(),
            device,
            *geometry,
            [
                *max_rel_first,
                *max_rel,
                *min_psnr_db,
                *min_psnr_db_e2e,
                *floor_factor,
            ],
        ),
        Stage::VaeBench {
            weights,
            model_version,
            geometry,
            latents,
            decoder,
            clip,
            warm,
            mp4,
            seed,
            device,
        } => vae_bench(
            report,
            weights,
            *model_version,
            geometry.resolve()?,
            latents.as_deref(),
            decoder,
            clip.as_deref(),
            *warm,
            *mp4,
            *seed,
            device,
        ),
        Stage::Gen {
            model_version,
            weights,
            dit: path,
            prompt,
            clip,
            seed,
            prompts,
            device,
            geometry,
            no_mp4,
            text_cache,
            no_text_cache,
            warm,
            text_weights,
            text,
            dit_offload,
            offload,
            device_budget_gib,
            two_stage,
            diff_vae,
            image,
            cond_image,
            reference,
            ic_lora,
            reference_strength,
            ic_lora_strength,
            audio,
            edit,
            guided,
            guidance_scale,
            num_inference_steps,
            negative_prompt,
            sol_stage2,
            dense_stage2,
            pisa_stage2,
            hq,
            ltx_tae_weights,
            skip_audio_decode,
            sink_check,
        } => {
            if let Some(gib) = device_budget_gib {
                crate::gpu::set_budget_gib(*gib)?;
            }
            if *hq && (!matches!(model_version, ModelVersion::V23) || *guided) {
                return Err(anyhow::anyhow!(
                    "--hq is the LTX-2.3 dev two-stage HQ cell: pass --model-version 2.3 (not --guided)"
                )
                .into());
            }
            let two_stage = &(*two_stage || *hq);
            if *guided
                && !(audio.is_some()
                    && *two_stage
                    && *dense_stage2
                    && matches!(model_version, ModelVersion::V25))
            {
                return Err(anyhow::anyhow!(
                    "--guided is the LTX-2.5 dev audio-to-video: pass --model-version 2.5 --audio FILE --two-stage --dense-stage2"
                )
                .into());
            }
            if !*guided
                && !*hq
                && (guidance_scale.is_some()
                    || num_inference_steps.is_some()
                    || negative_prompt.is_some())
            {
                return Err(anyhow::anyhow!(
                    "--guidance-scale / --num-inference-steps / --negative-prompt need --guided or --hq"
                )
                .into());
            }
            if *sol_stage2 && *dense_stage2 {
                return Err(anyhow::anyhow!("--sol-stage2 and --dense-stage2 conflict").into());
            }
            if reference.is_some() && !*dense_stage2 {
                return Err(anyhow::anyhow!(
                    "--reference runs `ICLoraPipeline`, whose stage 2 is dense: pass --dense-stage2"
                )
                .into());
            }
            // The stage-2 route: command line, else the technique profile,
            // else the recipe default (docs/techniques.md).
            let techniques = fastvideo_models::ltx2::techniques::Ltx2Techniques::from_process(
                fastvideo_models::ltx2::techniques::Stage2Flags {
                    sol: *sol_stage2,
                    dense: *dense_stage2,
                    pisa: *pisa_stage2,
                },
                fastvideo_cudarc::ltx2::pipeline::default_sol_stage2(
                    &model_version.config(),
                    *two_stage,
                    hq.then_some(3),
                    false,
                    false,
                ),
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            eprintln!("ltx2 {}", techniques.describe());
            let geometry = if *hq {
                use fastvideo_models::ltx2::hq;
                Ok(Geometry {
                    height: geometry.height.unwrap_or(hq::HEIGHT),
                    width: geometry.width.unwrap_or(hq::WIDTH),
                    num_frames: geometry.num_frames.unwrap_or(hq::FRAMES),
                    frame_rate: geometry.frame_rate.unwrap_or(hq::FPS),
                })
            } else {
                geometry.resolve()
            };
            let sol_stage2 = techniques.sol_stage2();
            let pisa_stage2 = &techniques.pisa_stage2();
            let text_cache = if *no_text_cache {
                None
            } else {
                text_cache
                    .clone()
                    .or_else(fastvideo_cudarc::ltx2::text_cache::default_dir)
            };
            let text_residency = match text.as_str() {
                "auto" => TextResidency::Auto,
                "resident" => TextResidency::Resident,
                "streamed" => TextResidency::Streamed,
                other => {
                    return Err(anyhow::anyhow!(
                        "--text {other}: expected auto, resident or streamed"
                    )
                    .into())
                }
            };
            let paths = Ltx2Paths {
                weights: weights.clone(),
                dit: path.clone(),
                text: text_weights.clone(),
            };
            gen(
                report,
                *model_version,
                &paths,
                &PipelineOptions {
                    text_cache,
                    text_residency,
                    dit_offload: dit_offload
                        .as_deref()
                        .map(fastvideo_cudarc::rt::offload::DitOffload::parse)
                        .transpose()
                        .map_err(|e| anyhow::anyhow!(e))?,
                    offload: offload
                        .as_deref()
                        .map(fastvideo_cudarc::ltx2::pipeline::LtxOffload::parse)
                        .transpose()
                        .map_err(|e| anyhow::anyhow!(e))?,
                    tae: ltx_tae_weights.clone(),
                    ic_lora: ic_lora.clone(),
                    // Stage 1 / stage 2 fuse different LoRA strengths (the
                    // guided A2V's 0 / 1, the HQ cell's 0.25 / 0.5): keep the
                    // unfused base in pinned host memory, not a second
                    // device copy of the DiT.
                    lora_base_host: *guided || *hq,
                    in_place: false,
                    ..PipelineOptions::default()
                },
                &match prompts {
                    Some(file) => (crate::benchmark::load_prompts(file, *seed)?, true),
                    None => (
                        vec![crate::benchmark::PromptSpec {
                            name: "default".into(),
                            prompt: prompt.clone(),
                            seed: *seed,
                            size: None,
                        }],
                        false,
                    ),
                },
                clip,
                device,
                geometry?,
                !*no_mp4,
                *warm,
                *two_stage,
                *diff_vae,
                sol_stage2,
                *pisa_stage2,
                image.as_deref(),
                GenExtras {
                    skip_audio_decode: *skip_audio_decode,
                    sink_check: *sink_check,
                    cond_images: cond_image.clone(),
                    reference: reference.clone().map(|path| {
                        fastvideo_cudarc::ltx2::pipeline::IcReference {
                            path,
                            strength: *reference_strength,
                            lora_strength: *ic_lora_strength,
                        }
                    }),
                    audio: audio
                        .clone()
                        .map(fastvideo_cudarc::ltx2::a2v::DrivingAudio::new),
                    edit: edit
                        .as_deref()
                        .map(fastvideo_cudarc::ltx2::v2v::VideoEdit::from_spec)
                        .transpose()
                        .map_err(|e| anyhow::anyhow!(e.to_string()))?,
                    guided: guided.then(|| GuidedArgs {
                        guidance_scale: guidance_scale.unwrap_or(
                            fastvideo_models::ltx2::guidance::ltx25_video_guider().cfg_scale,
                        ),
                        steps: *num_inference_steps,
                        negative_prompt: negative_prompt.clone().unwrap_or_default(),
                    }),
                    hq: hq.then(|| GuidedArgs {
                        guidance_scale: guidance_scale
                            .unwrap_or(fastvideo_models::ltx2::hq::GUIDANCE_SCALE),
                        steps: Some(
                            num_inference_steps.unwrap_or(fastvideo_models::ltx2::hq::STAGE1_STEPS),
                        ),
                        negative_prompt: negative_prompt
                            .clone()
                            .unwrap_or_else(|| fastvideo_models::ltx2::hq::NEGATIVE_PROMPT.into()),
                    }),
                },
            )
        }
        Stage::SlimText {
            weights,
            slim,
            embed,
            shard_gib,
        } => slim_text(report, weights, slim, embed, *shard_gib),
    }
}

// ---- oracle file ------------------------------------------------------------

/// The tensors of the oracle file whose names start with one of `prefixes`, as
/// float32. `crate::st` reads float32 only and reads everything; the LTX-2 dump
/// carries int32 ids and masks and, with `--sample`, far more than one stage
/// wants in memory.
fn load_oracle(path: &Path, prefixes: &[&str]) -> anyhow::Result<HashMap<String, F32Tensor>> {
    use safetensors::{Dtype, SafeTensors};
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let file = SafeTensors::deserialize(&bytes)
        .with_context(|| format!("parse safetensors {}", path.display()))?;
    let mut out = HashMap::new();
    for (name, view) in file.tensors() {
        if !prefixes.iter().any(|p| name.starts_with(p)) {
            continue;
        }
        let word = |c: &[u8]| [c[0], c[1], c[2], c[3]];
        let data: Vec<f32> = match view.dtype() {
            Dtype::F32 => view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(word(c)))
                .collect(),
            Dtype::I32 => view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(word(c)) as f32)
                .collect(),
            other => anyhow::bail!(
                "{}: tensor {name} is {other:?}, expected F32 or I32",
                path.display()
            ),
        };
        out.insert(name, F32Tensor::new(view.shape().to_vec(), data)?);
    }
    Ok(out)
}

fn take(
    map: &mut HashMap<String, F32Tensor>,
    name: &str,
    path: &Path,
) -> anyhow::Result<F32Tensor> {
    map.remove(name).with_context(|| {
        format!(
            "{} has no tensor `{name}` — was that ltx2_oracle.py stage skipped?",
            path.display()
        )
    })
}

fn ints(t: &F32Tensor, name: &str) -> anyhow::Result<Vec<u32>> {
    t.data
        .iter()
        .map(|&v| {
            if v < 0.0 || v.fract() != 0.0 || v > 16_777_216.0 {
                anyhow::bail!("{name}: {v} is not an integer id");
            }
            Ok(v as u32)
        })
        .collect()
}

fn read_prompt(oracle: &Path, meta: Option<&Path>, prompt: Option<&str>) -> anyhow::Result<String> {
    if let Some(p) = prompt {
        return Ok(p.to_string());
    }
    let path = meta.map_or_else(|| oracle.with_extension("json"), Path::to_path_buf);
    let text = std::fs::read_to_string(&path).with_context(|| {
        format!(
            "no --prompt, and the oracle meta {} could not be read",
            path.display()
        )
    })?;
    let doc: serde_json::Value =
        serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
    doc.get("prompt")
        .and_then(|p| p.as_str())
        .map(str::to_string)
        .with_context(|| format!("{} has no `prompt`", path.display()))
}

// ---- weights ----------------------------------------------------------------

/// The distilled DiT/connectors: the single file, or a diffusers component
/// folder named `component` under (or at) `path`.
///
/// Also accepts `--dit …/transformer` when looking up `connectors`: the sibling
/// `…/connectors` directory is used (Diffusers split pack).
fn open_distilled(path: &Path, component: &str) -> anyhow::Result<(WeightMap, Layout)> {
    let map = if path.is_file() {
        WeightMap::open_files(&[path.to_path_buf()])?
    } else if path.join(component).is_dir() {
        WeightMap::open(&path.join(component))?
    } else if let Some(sibling) = path
        .parent()
        .map(|p| p.join(component))
        .filter(|p| p.is_dir())
    {
        WeightMap::open(&sibling)?
    } else if path.is_dir() {
        WeightMap::open(path)?
    } else {
        anyhow::bail!(
            "{} is neither a .safetensors file nor a directory",
            path.display()
        );
    };
    let layout = Keys::detect(&map);
    Ok((map, layout))
}

fn gib(map: &WeightMap, prefix: &str) -> f64 {
    map.lazy().map_or(0.0, |s| {
        s.bytes_with_prefix(prefix) as f64 / f64::from(1u32 << 30)
    })
}

// ---- text -------------------------------------------------------------------

struct TextArgs<'a> {
    weights: &'a Path,
    dit: &'a Path,
    oracle: &'a Path,
    meta: Option<&'a Path>,
    prompt: Option<&'a str>,
    device: &'a str,
    skip_llm: bool,
}

/// Rows `[total - real, total)` of a `[1, total, width]` reference: where the
/// left-padded pipeline keeps what we compute for the real tokens alone.
fn tail_rows(t: &F32Tensor, real: usize) -> anyhow::Result<&[f32]> {
    let [_, total, width] = t.shape[..] else {
        anyhow::bail!("expected [1, S, C], got {:?}", t.shape)
    };
    anyhow::ensure!(
        real <= total,
        "{real} real tokens in a reference of {total}"
    );
    Ok(&t.data[(total - real) * width..])
}

fn text(
    report: &mut Report,
    a: &TextArgs<'_>,
    [max_rel, max_rel_llm, max_rel_e2e]: [f64; 3],
) -> StageResult<()> {
    report.set("device", crate::gpu::init(a.device)?);
    let cfg: Ltx2Config = ltx2_19b_distilled();
    let max_len = cfg.defaults.max_sequence_length;
    let mut orc = load_oracle(a.oracle, &["text.", "conn."])?;

    // --- tokenizer parity: ours on the prompt vs the pipeline's padded ids ----
    let want_ids = ints(
        &take(&mut orc, "text.input_ids", a.oracle)?,
        "text.input_ids",
    )?;
    let want_mask = ints(
        &take(&mut orc, "text.attention_mask", a.oracle)?,
        "text.attention_mask",
    )?;
    let prompt = read_prompt(a.oracle, a.meta, a.prompt)?;
    let ours = PaddedPrompt::tokenize(
        &a.weights.join("tokenizer").join("tokenizer.json"),
        &prompt,
        max_len,
    )?;
    let first_diff = ours.ids.iter().zip(&want_ids).position(|(x, y)| x != y);
    report.check(
        "token_ids",
        ours.ids == want_ids && ours.attention_mask() == want_mask,
        json!({"ours_real": ours.real, "ours_len": ours.ids.len(), "first_difference_at": first_diff}),
        json!({"reference_real": want_mask.iter().sum::<u32>(), "reference_len": want_ids.len(), "exact": true}),
    )?;
    // From here on the reference's own ids are used, so a tokenizer difference
    // under --keep-going cannot leak into the arithmetic checks.
    let real = want_mask.iter().sum::<u32>() as usize;
    let reference_prompt =
        PaddedPrompt::from_ids(&want_ids[want_ids.len() - real..], want_ids.len())?;

    let states = take(&mut orc, "text.hidden_states", a.oracle)?;
    let [n, hidden, depth] = states.shape[..] else {
        return Err(anyhow::anyhow!(
            "text.hidden_states: expected [tokens, hidden, states], got {:?}",
            states.shape
        )
        .into());
    };
    if n != real {
        return Err(
            anyhow::anyhow!("text.hidden_states holds {n} tokens, the mask says {real}").into(),
        );
    }
    let oracle_stack = HiddenStack::from_interleaved(&states.data, n, hidden, depth)?;
    drop(states);

    // --- connectors on the oracle's hidden states -----------------------------
    let (map, layout) = open_distilled(a.dit, "connectors")?;
    let keys = Keys::connectors(layout);
    report.set(
        "connectors",
        json!({"source": a.dit.display().to_string(), "layout": format!("{layout:?}")}),
    );
    let timer = std::time::Instant::now();
    let connectors = TextConnectors::load(&map, &keys, &cfg.connectors)?;
    report.note(
        "load_connectors",
        json!({"seconds": timer.elapsed().as_secs_f64()}),
    );

    let host = |t: &fastvideo_cudarc::CudaTensor| -> anyhow::Result<Vec<f32>> {
        Ok(t.host_cow()?.into_owned())
    };
    let (got, seconds) = measure(report, "connectors", || {
        let out = connectors.forward(&oracle_stack, max_len)?;
        Ok((host(&out.proj)?, host(&out.video)?, host(&out.audio)?))
    })?;
    report.note(
        "connectors",
        json!({"seconds": seconds, "tokens": n, "padded_to": max_len}),
    );

    let proj_ref = take(&mut orc, "conn.proj", a.oracle)?;
    let refs: Vec<(&str, F32Tensor, F32Tensor)> = vec![
        (
            "video",
            take(&mut orc, "conn.video", a.oracle)?,
            take(&mut orc, "conn.video_f32", a.oracle)?,
        ),
        (
            "audio",
            take(&mut orc, "conn.audio", a.oracle)?,
            take(&mut orc, "conn.audio_f32", a.oracle)?,
        ),
    ];
    // Every metric lands before the first gate can stop the stage.
    let d_proj = diff(&got.0, tail_rows(&proj_ref, n)?);
    let pairs: Vec<_> = refs
        .iter()
        .zip([&got.1, &got.2])
        .map(|((name, bf16, f32_), ours)| {
            (
                *name,
                diff(ours, &f32_.data),
                diff(ours, &bf16.data),
                diff(&bf16.data, &f32_.data),
            )
        })
        .collect();
    report.set(
        "metrics",
        json!({
            "proj_vs_bf16": d_proj.to_json(),
            "video": {"vs_f32": pairs[0].1.to_json(), "vs_bf16": pairs[0].2.to_json(), "oracle_bf16_vs_f32": pairs[0].3.to_json()},
            "audio": {"vs_f32": pairs[1].1.to_json(), "vs_bf16": pairs[1].2.to_json(), "oracle_bf16_vs_f32": pairs[1].3.to_json()},
        }),
    );
    // The only projection reference is the pipeline's bf16 one, whose
    // normalisation sums ~n·3840 values in bf16: informational.
    report.note("conn.proj_vs_bf16", d_proj.to_json());
    for (name, vs_f32, vs_bf16, floor) in &pairs {
        report.note(format!("conn.{name}_oracle_bf16_vs_f32"), floor.to_json());
        report.note(format!("conn.{name}_vs_bf16"), vs_bf16.to_json());
        report.check(
            format!("conn.{name}_vs_f32"),
            vs_f32.within(max_rel) && vs_f32.cosine >= 0.9999,
            vs_f32.to_json(),
            json!({"rel_l2": max_rel, "cosine_min": 0.9999}),
        )?;
    }
    if a.skip_llm {
        return Ok(());
    }

    // --- Gemma on the reference's ids, then the chain on our own states -------
    let text_dir = a.weights.join("text_encoder");
    let gemma = WeightMap::open(&text_dir)?;
    report.set(
        "text_encoder",
        json!({"language_model_gib": gib(&gemma, "language_model."), "tokens": real}),
    );
    // The oracle's text stage runs bf16 unless told otherwise; its embedding
    // multiplier is then 62.0 rather than sqrt(3840).
    let llm_cfg = DecoderConfig::gemma3_12b_text().for_bf16_reference();
    let (our_stack, seconds) = measure(report, "gemma", || {
        Ok(HiddenStack::encode(&gemma, &llm_cfg, &reference_prompt)?)
    })?;
    report.note(
        "gemma",
        json!({"seconds": seconds, "layers": llm_cfg.num_layers(), "tokens": real}),
    );
    let per_state: Vec<_> = our_stack
        .states
        .iter()
        .zip(&oracle_stack.states)
        .map(|(o, r)| diff(o, r))
        .collect();
    report.set(
        "gemma_rel_l2_by_state",
        per_state.iter().map(|d| d.rel_l2).collect::<Vec<_>>(),
    );
    for k in [0usize, 1, 6, 24, 47, 48] {
        let Some(d) = per_state.get(k) else { continue };
        report.check(
            format!("text.hidden_{k}"),
            d.within(max_rel_llm),
            d.to_json(),
            json!({"rel_l2": max_rel_llm}),
        )?;
    }

    let (e2e, _) = measure(report, "connectors_e2e", || {
        let out = connectors.forward(&our_stack, max_len)?;
        Ok((host(&out.video)?, host(&out.audio)?))
    })?;
    for ((name, bf16, _), ours) in refs.iter().zip([&e2e.0, &e2e.1]) {
        let d = diff(ours, &bf16.data);
        report.check(
            format!("e2e.{name}_vs_bf16"),
            d.within(max_rel_e2e) && d.cosine >= 0.99,
            d.to_json(),
            json!({"rel_l2": max_rel_e2e, "cosine_min": 0.99}),
        )?;
    }
    Ok(())
}

// ---- audio ------------------------------------------------------------------

/// Root-mean-square error and signal-to-error ratio in dB, from a [`diff`].
fn rmse_snr(d: &crate::metrics::Diff, n: usize) -> (f64, f64) {
    let rmse = d.rel_l2 * d.ref_norm / (n.max(1) as f64).sqrt();
    let snr = if d.rel_l2 > 0.0 {
        -20.0 * d.rel_l2.log10()
    } else {
        f64::INFINITY
    };
    (rmse, snr)
}

fn audio(
    report: &mut Report,
    weights: &Path,
    oracle: &Path,
    device: &str,
    wav: Option<&Path>,
    [max_rel_mel, min_snr, min_snr_e2e]: [f64; 3],
) -> StageResult<()> {
    report.set("device", crate::gpu::init(device)?);
    let cfg = ltx2_19b_distilled();
    let mut orc = load_oracle(oracle, &["audio."])?;
    let latent = take(&mut orc, "audio.latent", oracle)?;
    let want_mel = take(&mut orc, "audio.mel", oracle)?;
    let want_wave = take(&mut orc, "audio.wave", oracle)?;
    drop(orc);

    let timer = std::time::Instant::now();
    let decoder = AudioDecoder::load(
        &WeightMap::open(&weights.join("audio_vae"))?,
        &cfg.audio_vae,
    )?;
    let vocoder = Vocoder::load(&WeightMap::open(&weights.join("vocoder"))?, &cfg.vocoder)?;
    report.note(
        "load_audio",
        json!({"seconds": timer.elapsed().as_secs_f64()}),
    );

    let packed = CudaTensor::from_vec(latent.data, latent.shape.clone())?;
    let (mel, seconds) = measure(report, "audio_vae", || Ok(decoder.decode_packed(&packed)?))?;
    report.note(
        "audio_vae",
        json!({"seconds": seconds, "latent": latent.shape, "mel": mel.shape}),
    );
    let reference_mel = CudaTensor::from_vec(want_mel.data.clone(), want_mel.shape.clone())?;
    let (wave, seconds) = measure(report, "vocoder", || Ok(vocoder.forward(&reference_mel)?))?;
    report.note(
        "vocoder",
        json!({"seconds": seconds, "wave": wave.shape, "sample_rate": vocoder.sample_rate()}),
    );
    let (wave_e2e, _) = measure(report, "vocoder_e2e", || Ok(vocoder.forward(&mel)?))?;

    let shape_ok = mel.shape == want_mel.shape && wave.shape == want_wave.shape;
    report.check(
        "audio.shapes",
        shape_ok,
        json!({"mel": mel.shape, "wave": wave.shape}),
        json!({"mel": want_mel.shape, "wave": want_wave.shape}),
    )?;
    let (mel_h, wave_h, e2e_h) = (mel.host_cow()?, wave.host_cow()?, wave_e2e.host_cow()?);
    // Every metric lands before the first gate can stop the stage.
    let d_mel = diff(&mel_h, &want_mel.data);
    let d_wave = diff(&wave_h, &want_wave.data);
    let d_e2e = diff(&e2e_h, &want_wave.data);
    let with = |d: &crate::metrics::Diff, n: usize| {
        let (rmse, snr) = rmse_snr(d, n);
        let mut v = d.to_json();
        v["rmse"] = json!(rmse);
        v["snr_db"] = json!(if snr.is_finite() { snr } else { 999.0 });
        v
    };
    if let Some(path) = wav {
        write_wav(
            path,
            &interleave_audio(&e2e_h, cfg.vocoder.out_channels)?,
            cfg.vocoder.out_channels as u16,
            cfg.vocoder.output_sampling_rate as u32,
        )?;
        report.set("wav", path.display().to_string());
    }
    report.check(
        "audio.mel",
        d_mel.within(max_rel_mel),
        with(&d_mel, mel_h.len()),
        json!({"rel_l2": max_rel_mel}),
    )?;
    let snr = |d: &crate::metrics::Diff| rmse_snr(d, 1).1;
    report.check(
        "audio.wave",
        d_wave.non_finite == 0 && snr(&d_wave) >= min_snr,
        with(&d_wave, wave_h.len()),
        json!({"snr_db_min": min_snr}),
    )?;
    report.check(
        "e2e.wave",
        d_e2e.non_finite == 0 && snr(&d_e2e) >= min_snr_e2e,
        with(&d_e2e, e2e_h.len()),
        json!({"snr_db_min": min_snr_e2e}),
    )?;
    Ok(())
}

// ---- video vae --------------------------------------------------------------

fn vae(
    report: &mut Report,
    weights: &Path,
    oracle: &Path,
    device: &str,
    [max_abs, max_rmse, max_abs_streamed]: [f64; 3],
) -> StageResult<()> {
    report.set("device", crate::gpu::init(device)?);
    let cfg = ltx2_19b_distilled();
    let mut orc = load_oracle(oracle, &["vae."])?;
    let latent = take(&mut orc, "vae.latent", oracle)?;
    let want = take(&mut orc, "vae.video", oracle)?;
    drop(orc);

    let timer = std::time::Instant::now();
    let map = WeightMap::open(&weights.join("vae"))?;
    let decoder = VideoDecoder::load(&map, &cfg.vae)?;
    report.note(
        "load_vae",
        json!({"seconds": timer.elapsed().as_secs_f64(), "decoder_gib": gib(&map, "decoder.")}),
    );

    let z = CudaTensor::from_vec(latent.data, latent.shape.clone())?;
    // [frames, 3, H, W] runs → one [3, F, H, W] host buffer, the oracle's order.
    let decode = |chunk: usize| -> anyhow::Result<(Vec<f32>, Vec<usize>)> {
        let (mut runs, mut pieces) = (Vec::new(), Vec::new());
        decoder.decode_streaming_chunked(&z, chunk, &mut |_, frames| {
            runs.push(frames.shape[0]);
            pieces.push(frames.clone());
            Ok(())
        })?;
        let all = CudaTensor::cat(&pieces.iter().collect::<Vec<_>>(), 0)?.permute(&[1, 0, 2, 3])?;
        Ok((all.host_cow()?.into_owned(), runs))
    };
    // Warm-up: cuDNN plan search stays out of the timing.
    decode(usize::MAX)?;
    let ((whole, runs), seconds) = measure(report, "vae_decode", || decode(usize::MAX))?;
    report.note(
        "vae_decode",
        json!({"seconds": seconds, "latent": latent.shape, "runs": runs}),
    );
    let ((streamed, runs), seconds) = measure(report, "vae_decode_streamed", || decode(2))?;
    report.note(
        "vae_decode_streamed",
        json!({"seconds": seconds, "chunk": 2, "runs": runs}),
    );

    let d = diff(&whole, &want.data);
    let (rmse, _) = rmse_snr(&d, whole.len());
    let mut values = d.to_json();
    values["rmse"] = json!(rmse);
    values["psnr_db"] = json!(crate::metrics::psnr(&whole, &want.data, 2.0).min(999.0));
    let d_stream = diff(&streamed, &whole);
    report.set(
        "metrics",
        json!({"video": values, "streamed_vs_whole": d_stream.to_json()}),
    );
    report.check(
        "vae.video",
        d.non_finite == 0
            && whole.len() == want.data.len()
            && d.max_abs <= max_abs
            && rmse <= max_rmse,
        values,
        json!({"max_abs": max_abs, "rmse": max_rmse, "shape": want.shape}),
    )?;
    report.check(
        "vae.streamed_equals_whole",
        d_stream.non_finite == 0 && d_stream.max_abs <= max_abs_streamed,
        d_stream.to_json(),
        json!({"max_abs": max_abs_streamed}),
    )?;
    Ok(())
}

// ---- dit --------------------------------------------------------------------

fn host(t: &CudaTensor) -> anyhow::Result<Vec<f32>> {
    Ok(t.host_cow()?.into_owned())
}

fn cuda(t: &F32Tensor) -> anyhow::Result<CudaTensor> {
    Ok(CudaTensor::from_vec(t.data.clone(), t.shape.clone())?)
}

/// One of our tensors against the bf16 reference and, when the oracle ran
/// `--dit-dtype both`, against the float32 one — with the distance *between*
/// the two references as the floor.
///
/// bf16 weights widen to float32 exactly, so the float32 pass is the same
/// function without rounding, and the bf16 pass is "the product". A port is
/// wrong by what separates it from float32 *beyond* what separates the product
/// from float32; against the bf16 dump alone, the reference's own noise is
/// indistinguishable from ours.
struct Judged {
    /// Without a float32 reference: gate, or only record?
    gated: bool,
    name: String,
    vs_bf16: crate::metrics::Diff,
    vs_f32: Option<(crate::metrics::Diff, crate::metrics::Diff)>,
    limit_bf16: f64,
}

impl Judged {
    fn new(
        name: String,
        ours: &[f32],
        bf16: &F32Tensor,
        f32_ref: Option<&F32Tensor>,
        limit_bf16: f64,
    ) -> Self {
        Self {
            gated: true,
            name,
            vs_bf16: diff(ours, &bf16.data),
            vs_f32: f32_ref.map(|r| (diff(ours, &r.data), diff(&bf16.data, &r.data))),
            limit_bf16,
        }
    }

    fn to_json(&self) -> serde_json::Value {
        match &self.vs_f32 {
            Some((ours, floor)) => {
                json!({"vs_bf16": self.vs_bf16.to_json(), "vs_f32": ours.to_json(), "reference_bf16_vs_f32": floor.to_json()})
            }
            None => json!({"vs_bf16": self.vs_bf16.to_json()}),
        }
    }

    /// With a float32 reference: ours must be within `factor` of the floor (or
    /// under an absolute 1e-3, below which the comparison is rounding on both
    /// sides). Without one: the published bf16 limit.
    fn check(&self, report: &mut Report, factor: f64) -> StageResult<()> {
        match &self.vs_f32 {
            Some((ours, floor)) => {
                let limit = (factor * floor.rel_l2).max(1e-3);
                report.check(
                    self.name.clone(),
                    ours.within(limit),
                    json!({"rel_l2_vs_f32": ours.rel_l2, "cosine_vs_f32": ours.cosine, "reference_bf16_vs_f32": floor.rel_l2, "rel_l2_vs_bf16": self.vs_bf16.rel_l2}),
                    json!({"rel_l2_vs_f32": limit, "floor_factor": factor}),
                )
            }
            None if !self.gated => {
                let mut values = self.vs_bf16.to_json();
                values["reference_line"] = json!(self.limit_bf16);
                values["gated"] = json!(false);
                report.note(self.name.clone(), values);
                Ok(())
            }
            None => {
                // A relative error r between near-parallel vectors costs about r²/2
                // of cosine; r² leaves room without admitting a sign or scale slip.
                let cosine_min = 1.0 - self.limit_bf16 * self.limit_bf16;
                report.check(
                    self.name.clone(),
                    self.vs_bf16.within(self.limit_bf16) && self.vs_bf16.cosine >= cosine_min,
                    self.vs_bf16.to_json(),
                    json!({"rel_l2": self.limit_bf16, "cosine_min": cosine_min}),
                )
            }
        }
    }
}

/// Every `stride`-th token of `[1, S, C]`, on the device — the oracle keeps the
/// sub-layer taps of the long (video) stream that way and the short one whole.
fn strided(t: &CudaTensor, stride: usize) -> anyhow::Result<Vec<f32>> {
    let [_, tokens, width] = t.shape[..] else {
        anyhow::bail!("tap of shape {:?}", t.shape)
    };
    if stride <= 1 || tokens <= 1024 {
        return host(t);
    }
    let rows: Vec<usize> = (0..tokens).step_by(stride).collect();
    host(&t.reshape(vec![tokens, width])?.index_select_rows(&rows)?)
}

fn dit(
    report: &mut Report,
    path: &Path,
    oracle: &Path,
    device: &str,
    g: Geometry,
    rope_only: bool,
    [max_abs_rope, max_rel_first, max_rel, floor_factor]: [f64; 4],
) -> StageResult<()> {
    report.set("device", crate::gpu::init(device)?);
    let cfg = ltx2_19b_distilled();
    let t_cfg = &cfg.transformer;
    let mut orc = load_oracle(oracle, &["dit.", "dit32.", "conn.video", "conn.audio"])?;
    let video_in = take(&mut orc, "dit.video_in", oracle)?;
    let audio_in = take(&mut orc, "dit.audio_in", oracle)?;
    let grid = t_cfg.latent_grid(g.num_frames, g.height, g.width);
    let audio_tokens = t_cfg.audio_tokens(g.num_frames, g.frame_rate);
    let geometry_ok = video_in.shape == [1, grid.iter().product::<usize>(), t_cfg.in_channels]
        && audio_in.shape == [1, audio_tokens, t_cfg.audio_in_channels];
    report.check(
        "dit.geometry",
        geometry_ok,
        json!({"video_in": video_in.shape, "audio_in": audio_in.shape}),
        json!({"latent_grid": grid, "audio_tokens": audio_tokens, "hint": "pass the oracle's --height/--width/--num-frames/--frame-rate"}),
    )?;

    // --- rotary tables: pure host arithmetic, judged to the last digits --------
    // Built the way torch builds them on CUDA (scalar division as a multiply by
    // the float32 reciprocal), which is where the oracle runs.
    let tables = Ltx2RopeTables::new(t_cfg, grid, audio_tokens, g.frame_rate as f32);
    let named: [(&str, &SplitRope); 4] = [
        ("video", &tables.video),
        ("audio", &tables.audio),
        ("cross_video", &tables.cross_video),
        ("cross_audio", &tables.cross_audio),
    ];
    let mut rope_diffs = Vec::new();
    for (name, ours) in named {
        for (part, values) in [("cos", &ours.cos), ("sin", &ours.sin)] {
            let want = take(&mut orc, &format!("dit.rope.{name}.{part}"), oracle)?;
            let shape_ok = want.shape == [1, ours.heads, ours.tokens, ours.half];
            rope_diffs.push((
                format!("dit.rope.{name}.{part}"),
                shape_ok,
                want.shape.clone(),
                diff(values, &want.data),
            ));
        }
    }
    for (name, shape_ok, shape, d) in &rope_diffs {
        report.check(
            name.clone(),
            *shape_ok && d.non_finite == 0 && d.max_abs <= max_abs_rope,
            d.to_json(),
            json!({"max_abs": max_abs_rope, "reference_shape": shape}),
        )?;
    }
    if rope_only {
        return Ok(());
    }

    // --- one forward on the oracle's inputs -----------------------------------
    let timestep = take(&mut orc, "dit.timestep", oracle)?
        .data
        .first()
        .copied()
        .context("dit.timestep is empty")?;
    let stride = orc
        .remove("dit.tap_stride")
        .and_then(|t| t.data.first().copied())
        .map_or(1, |s| s as usize);
    let has_f32 = orc.contains_key("dit32.video_out");
    let (map, layout) = open_distilled(path, "transformer")?;
    let keys = Keys::transformer(layout);
    report.set(
        "dit",
        json!({
            "source": path.display().to_string(), "layout": format!("{layout:?}"), "timestep": timestep,
            "video_tokens": video_in.shape[1], "audio_tokens": audio_in.shape[1], "float32_reference": has_f32, "tap_stride": stride,
        }),
    );
    let peak = crate::gpu::PeakMem::start();
    let timer = std::time::Instant::now();
    let model = Ltx2Transformer::load(&map, &keys, t_cfg)?;
    report.note(
        "load_dit",
        json!({"seconds": timer.elapsed().as_secs_f64()}),
    );

    let ropes = Ropes::upload(&tables)?;
    let text = model.project_text(
        &cuda(&take(&mut orc, "conn.video", oracle)?)?,
        &cuda(&take(&mut orc, "conn.audio", oracle)?)?,
    )?;
    let (video, audio) = (cuda(&video_in)?, cuda(&audio_in)?);
    // What the oracle tapped: block outputs `dit.blockNN.{video,audio}` and, inside
    // some blocks and at the heads, sub-layer taps under the names the DiT's probe
    // emits. Only what the file holds is downloaded.
    let wanted: std::collections::HashSet<String> = orc
        .keys()
        .filter_map(|k| k.strip_prefix("dit."))
        .map(str::to_string)
        .collect();
    let mut ours: Vec<(String, Vec<f32>)> = Vec::new();
    let mut probe_err: Option<anyhow::Error> = None;
    let ((v_out, a_out), seconds) = measure(report, "dit_forward", || {
        let mut block_taps: Vec<(String, Vec<f32>)> = Vec::new();
        let mut observe = |i: usize,
                           v: &CudaTensor,
                           a: &CudaTensor|
         -> fastvideo_cudarc::rt::tensor::Result<()> {
            for (stream, t) in [("video", v), ("audio", a)] {
                let name = format!("block{i:02}.{stream}");
                if wanted.contains(&name) {
                    block_taps.push((name, t.host_cow()?.into_owned()));
                }
            }
            Ok(())
        };
        let mut probe = |name: &str, t: &CudaTensor| -> fastvideo_cudarc::rt::tensor::Result<()> {
            if wanted.contains(name) && probe_err.is_none() {
                match strided(t, stride) {
                    Ok(values) => ours.push((name.to_string(), values)),
                    Err(e) => probe_err = Some(e),
                }
            }
            Ok(())
        };
        let (v, a) = model.forward_probed(
            &video,
            &audio,
            &text,
            timestep,
            &ropes,
            Some(&mut observe),
            Some(&mut probe),
            fastvideo_cudarc::ltx2::transformer::Ltx2VideoAttn::Off,
        )?;
        ours.extend(block_taps);
        Ok((host(&v)?, host(&a)?))
    })?;
    if let Some(e) = probe_err {
        return Err(e.into());
    }
    report.note("dit_forward", json!({"seconds": seconds, "includes": "tap downloads", "taps": ours.len(), "peak_vram_mib": peak.stop()}));
    ours.push(("video_out".into(), v_out));
    ours.push(("audio_out".into(), a_out));
    // In execution order, so the report reads as the forward does.
    let order = |n: &str| -> (usize, usize) {
        let block = n
            .strip_prefix("block")
            .and_then(|r| r.get(..2))
            .and_then(|b| b.parse().ok())
            .unwrap_or(usize::MAX);
        let step = [
            "attn1_in",
            "attn1_out",
            "attn1_after",
            "attn2_in",
            "attn2_out",
            "attn2_after",
            "av_in",
            "av_out",
            "av_after",
            "ff_in",
            "ff_out",
        ]
        .iter()
        .position(|s| n.ends_with(s))
        .unwrap_or(99);
        (block, step)
    };
    ours.sort_by_key(|(n, _)| (order(n), n.clone()));

    // Every metric lands before the first gate can stop the stage: the first tap
    // at which ours leaves the floor is the diagnosis.
    let mut judged = Vec::new();
    for (name, values) in &ours {
        let bf16 = take(&mut orc, &format!("dit.{name}"), oracle)?;
        let f32_ref = orc.remove(&format!("dit32.{name}"));
        let limit = if name.starts_with("block00") {
            max_rel_first
        } else {
            max_rel
        };
        judged.push(Judged::new(
            format!("dit.{name}"),
            values,
            &bf16,
            f32_ref.as_ref(),
            limit,
        ));
    }
    report.set(
        "metrics",
        judged
            .iter()
            .map(|j| (j.name.clone(), j.to_json()))
            .collect::<serde_json::Map<_, _>>(),
    );
    for j in &judged {
        j.check(report, floor_factor)?;
    }
    Ok(())
}

// ---- sampling loop ----------------------------------------------------------

/// Frames `keep` of a full-size decode, each `[3, H, W]` on the host, without
/// holding the clip: the sink downloads only the frames asked for.
fn decode_frames(
    dec: &Decoders,
    tokens: &CudaTensor,
    grid: [usize; 3],
    keep: &[usize],
) -> anyhow::Result<Vec<Vec<f32>>> {
    let z = fastvideo_cudarc::ltx2::transformer::unpack_video(tokens, grid)?;
    let mut out: Vec<Option<Vec<f32>>> = vec![None; keep.len()];
    dec.video.decode_streaming(&z, &mut |offset, frames| {
        for (slot, &k) in out.iter_mut().zip(keep) {
            if k >= offset && k < offset + frames.shape[0] {
                *slot = Some(frames.narrow(0, k - offset, 1)?.host_cow()?.into_owned());
            }
        }
        Ok(())
    })?;
    out.into_iter()
        .enumerate()
        .map(|(i, f)| f.with_context(|| format!("frame {} was never decoded", keep[i])))
        .collect()
}

fn sample_loop(
    report: &mut Report,
    path: &Path,
    oracle: &Path,
    weights: Option<&Path>,
    device: &str,
    g: Geometry,
    [max_rel_first, max_rel, min_psnr, min_psnr_e2e, floor_factor]: [f64; 5],
) -> StageResult<()> {
    report.set("device", crate::gpu::init(device)?);
    let cfg = ltx2_19b_distilled();
    let t_cfg = &cfg.transformer;
    let mut orc = load_oracle(
        oracle,
        &["sample.", "sample32.", "conn.video", "conn.audio"],
    )?;
    let noise_v = take(&mut orc, "sample.video_noise", oracle)?;
    let noise_a = take(&mut orc, "sample.audio_noise", oracle)?;
    let grid = t_cfg.latent_grid(g.num_frames, g.height, g.width);
    let audio_tokens = t_cfg.audio_tokens(g.num_frames, g.frame_rate);
    report.check(
        "loop.geometry",
        noise_v.shape == [1, grid.iter().product::<usize>(), t_cfg.in_channels]
            && noise_a.shape == [1, audio_tokens, t_cfg.audio_in_channels],
        json!({"video_noise": noise_v.shape, "audio_noise": noise_a.shape}),
        json!({"latent_grid": grid, "audio_tokens": audio_tokens}),
    )?;

    let peak = crate::gpu::PeakMem::start();
    let (map, layout) = open_distilled(path, "transformer")?;
    let timer = std::time::Instant::now();
    let model = Ltx2Transformer::load(&map, &Keys::transformer(layout), t_cfg)?;
    report.note(
        "load_dit",
        json!({"seconds": timer.elapsed().as_secs_f64(), "layout": format!("{layout:?}")}),
    );
    let ropes = Ropes::new(t_cfg, grid, audio_tokens, g.frame_rate as f32)?;
    let text = model.project_text(
        &cuda(&take(&mut orc, "conn.video", oracle)?)?,
        &cuda(&take(&mut orc, "conn.audio", oracle)?)?,
    )?;

    let schedule = Ltx2Schedule::distilled();
    let mut steps: Vec<(Vec<f32>, Vec<f32>, f64)> = Vec::new();
    let ((final_v, final_a), seconds) = measure(report, "denoise", || {
        let mut observe = |_: usize,
                           v: &CudaTensor,
                           a: &CudaTensor,
                           s: f64|
         -> fastvideo_cudarc::wan::pipeline::Result<()> {
            steps.push((v.host_cow()?.into_owned(), a.host_cow()?.into_owned(), s));
            Ok(())
        };
        Ok(ltx2_pipeline::denoise(
            &model,
            &text,
            &ropes,
            &schedule,
            cuda(&noise_v)?,
            cuda(&noise_a)?,
            Some(&mut observe),
            fastvideo_cudarc::ltx2::transformer::Ltx2Stage2Attn::Off,
        )?)
    })?;
    report.note("denoise", json!({"seconds": seconds, "step_seconds": steps.iter().map(|s| s.2).collect::<Vec<_>>(), "peak_vram_mib": peak.stop()}));
    drop((model, text, ropes));

    // Every step's metric lands before the first gate can stop the stage: where
    // the drift starts is the diagnosis.
    let last = steps.len().saturating_sub(1);
    let mut results: Vec<Judged> = Vec::new();
    let mut oracle_final: Option<(F32Tensor, F32Tensor)> = None;
    for (i, (v, a, _)) in steps.iter().enumerate() {
        // The first half of the schedule covers sigma 1 → 0.975: gated tight.
        let early = i < steps.len() / 2;
        let limit = if early { max_rel_first } else { max_rel };
        let (want_v, want_a) = (
            take(&mut orc, &format!("sample.step{i}.video"), oracle)?,
            take(&mut orc, &format!("sample.step{i}.audio"), oracle)?,
        );
        let (v32, a32) = (
            orc.remove(&format!("sample32.step{i}.video")),
            orc.remove(&format!("sample32.step{i}.audio")),
        );
        for (stream, ours, want, want32) in [
            ("video", v, &want_v, v32.as_ref()),
            ("audio", a, &want_a, a32.as_ref()),
        ] {
            results.push(Judged {
                gated: early,
                ..Judged::new(format!("loop.step{i}.{stream}"), ours, want, want32, limit)
            });
        }
        if i == last {
            oracle_final = Some((want_v, want_a));
        }
    }
    report.set(
        "metrics",
        results
            .iter()
            .map(|j| (j.name.clone(), j.to_json()))
            .collect::<serde_json::Map<_, _>>(),
    );
    for j in &results {
        j.check(report, floor_factor)?;
    }

    // --- decoded output, when the decoders are at hand -------------------------
    let (Some(weights), Some((oracle_v, oracle_a))) = (weights, oracle_final) else {
        return Ok(());
    };
    let Some(frames_ref) = orc.remove("sample.frames") else {
        report.note(
            "loop.decode",
            json!({"skipped": "the oracle file has no sample.frames"}),
        );
        return Ok(());
    };
    let decoders = Decoders::load(weights, &cfg)?;
    let total = cfg.vae.decoded_frames(grid[0]);
    let mut keep = vec![0, total / 2, total - 1];
    keep.dedup();
    let [_, c, kept, h, w] = frames_ref.shape[..] else {
        return Err(anyhow::anyhow!(
            "sample.frames: expected [1, 3, K, H, W], got {:?}",
            frames_ref.shape
        )
        .into());
    };
    if kept != keep.len() || c != 3 {
        return Err(anyhow::anyhow!(
            "sample.frames holds {kept} frames, expected frames {keep:?} of {total}"
        )
        .into());
    }
    // Reference frame k out of the [C, K, H, W] layout, as [3, H, W].
    let plane = h * w;
    let reference = |k: usize| -> Vec<f32> {
        (0..c)
            .flat_map(|ch| {
                frames_ref.data[(ch * kept + k) * plane..(ch * kept + k + 1) * plane]
                    .iter()
                    .copied()
            })
            .collect()
    };
    for (tag, tokens, limit) in [
        ("oracle_latents", cuda(&oracle_v)?, min_psnr),
        ("e2e", final_v.clone(), min_psnr_e2e),
    ] {
        let (ours, seconds) = measure(report, &format!("vae_decode_{tag}"), || {
            decode_frames(&decoders, &tokens, grid, &keep)
        })?;
        let psnr: Vec<f64> = ours
            .iter()
            .enumerate()
            .map(|(k, f)| crate::metrics::psnr(f, &reference(k), 2.0).min(999.0))
            .collect();
        let worst = psnr.iter().copied().fold(f64::INFINITY, f64::min);
        report.check(
            format!("loop.frames_{tag}"),
            worst >= limit,
            json!({"psnr_db": psnr, "frames": keep, "decode_seconds": seconds}),
            json!({"psnr_db_min": limit}),
        )?;
    }
    if let (Some(want_mel), Some(want_wave)) = (orc.remove("sample.mel"), orc.remove("sample.wave"))
    {
        for (tag, tokens, limit) in [
            ("oracle_latents", cuda(&oracle_a)?, 50.0),
            ("e2e", final_a.clone(), 20.0),
        ] {
            let mel = decoders.audio.decode_packed(&tokens)?;
            let wave = decoders.vocoder.forward(&mel)?;
            let (d_mel, d_wave) = (
                diff(&host(&mel)?, &want_mel.data),
                diff(&host(&wave)?, &want_wave.data),
            );
            let snr = rmse_snr(&d_wave, 1).1.min(999.0);
            let mut values = d_wave.to_json();
            values["snr_db"] = json!(snr);
            values["mel_rel_l2"] = json!(d_mel.rel_l2);
            // A vocoder is phase-sensitive: on our own latents the waveform SNR
            // is reported, and only the attributed decode is gated.
            let ok = d_wave.non_finite == 0 && (tag == "e2e" || snr >= limit);
            report.check(format!("loop.wave_{tag}"), ok, values, json!({"snr_db_min": if tag == "e2e" { serde_json::Value::Null } else { json!(limit) }}))?;
        }
    }
    Ok(())
}

// ---- gen --------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
/// Deterministic N(0, 1) samples (splitmix64 + Box-Muller).
fn normal_samples(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let (u, v) = (next(), next());
            ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn vae_bench(
    report: &mut Report,
    weights: &Path,
    model_version: ModelVersion,
    g: Geometry,
    latents: Option<&Path>,
    decoder: &str,
    clip: Option<&Path>,
    warm: bool,
    mp4: bool,
    seed: u64,
    device: &str,
) -> StageResult<()> {
    use fastvideo_cudarc::wan::pipeline::VideoWriter;
    use fastvideo_models::ltx2::tiling::TileSizeConfig;
    let pe = |e: fastvideo_cudarc::wan::pipeline::PipelineError| anyhow::anyhow!("{e}");
    report.set("device", crate::gpu::init(device)?);
    // As the pipeline runs it (bf16 activations on the GPU).
    fastvideo_cudarc::rt::tensor::default_bf16_activations();
    let cfg = model_version.config();
    let timer = std::time::Instant::now();
    let map = WeightMap::open(&weights.join("vae"))?;
    let vae = VideoDecoder::load(&map, &cfg.vae)?;
    let load_s = timer.elapsed().as_secs_f64();
    let z = match latents {
        Some(prefix) => {
            let (shape, data) = fastvideo_cudarc::rt::dump::read_raw(prefix)?;
            CudaTensor::from_vec(data, shape)?.to_device()?
        }
        None => {
            let [st, sh, sw] = vae.scale();
            let (f, h, w) = ((g.num_frames - 1) / st + 1, g.height / sh, g.width / sw);
            let shape = vec![1, cfg.vae.latent_channels, f, h, w];
            let n = shape.iter().product();
            CudaTensor::from_vec(normal_samples(n, seed), shape)?.to_device()?
        }
    };
    let tiling = match model_version {
        ModelVersion::V25 => {
            Some(TileSizeConfig::conv_auto(g.height, g.width).map_err(|e| anyhow::anyhow!(e))?)
        }
        _ => None,
    };
    report.set(
        "request",
        json!({
            "height": g.height, "width": g.width, "num_frames": g.num_frames,
            "latents": latents.map(|p| p.display().to_string()), "latent_shape": z.shape,
            "tiling": tiling.as_ref().map(|t| format!("{t:?}")), "load_s": load_s, "seed": seed,
        }),
    );
    let names: Vec<&str> = match decoder {
        "both" => vec!["fast", "streaming"],
        "fast" | "streaming" => vec![decoder],
        other => {
            return Err(
                anyhow::anyhow!("--decoder {other}: expected fast, streaming or both").into(),
            )
        }
    };
    let mut runs = Vec::new();
    for name in names {
        #[cfg(feature = "cuda")]
        fastvideo_cudarc::ltx2::vae::fast::set_override(Some(name == "fast"));
        #[cfg(not(feature = "cuda"))]
        if name == "fast" {
            return Err(anyhow::anyhow!("the channels-last decoder needs the cuda feature").into());
        }
        let mut warm_s = None;
        if warm {
            let t = std::time::Instant::now();
            let mut sink = |_: usize, _: &CudaTensor| Ok(());
            match &tiling {
                Some(tiles) => vae.decode_tiled(&z, tiles, &mut sink)?,
                None => vae.decode_streaming(&z, &mut sink)?,
            };
            fastvideo_cudarc::rt::device::synchronize()?;
            warm_s = Some(t.elapsed().as_secs_f64());
        }
        fastvideo_cudarc::rt::device::trim_pool()?;
        let writer = match clip {
            Some(dir) if decoder == "both" => {
                VideoWriter::spawn(&dir.join(name), 24, mp4).map_err(pe)?
            }
            Some(dir) => VideoWriter::spawn(dir, 24, mp4).map_err(pe)?,
            None => VideoWriter::spawn_discard().map_err(pe)?,
        };
        let peak = crate::gpu::PeakMem::start();
        let (mut writer, decode_s, split) =
            ltx2_pipeline::decode_video_drained(&vae, &z, tiling.as_ref(), writer).map_err(pe)?;
        let peak_mib = peak.stop();
        // As gen times it: through ffmpeg's exit, PNG frames after.
        let t = std::time::Instant::now();
        writer.finish_video().map_err(pe)?;
        let encode_s = t.elapsed().as_secs_f64();
        let decode_s = decode_s + encode_s;
        let t = std::time::Instant::now();
        let (frames, _) = writer.finish().map_err(pe)?;
        let write_s = t.elapsed().as_secs_f64();
        eprintln!(
            "ltx2 vae-bench {name}: decode {decode_s:.2}s (vae {:.2}s, rgb {:.2}s, push {:.2}s, wait {:.2}s, mp4 tail {encode_s:.2}s), png frames after {write_s:.2}s, peak {peak_mib:?} MiB",
            split.vae_s, split.rgb_s, split.push_s, split.wait_s
        );
        let mut run = json!({
            "decoder": name, "warm_s": warm_s, "decode_video_s": decode_s,
            "video_vae_s": split.vae_s, "video_rgb_s": split.rgb_s,
            "video_push_s": split.push_s, "video_wait_s": split.wait_s,
            "video_encode_s": encode_s, "write_s": write_s, "frames_written": frames.len(),
            "writer": writer_json(writer.stats()), "peak_vram_mib": peak_mib,
        });
        if let Some(trace) = fastvideo_cudarc::rt::gpu_trace::last_window_report() {
            run["gpu_trace_decode"] = trace;
            fastvideo_cudarc::rt::gpu_trace::reset_report();
        }
        runs.push(run);
    }
    #[cfg(feature = "cuda")]
    fastvideo_cudarc::ltx2::vae::fast::set_override(None);
    report.set("runs", runs);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gen(
    report: &mut Report,
    model_version: ModelVersion,
    paths: &Ltx2Paths,
    options: &PipelineOptions,
    (prompts, multi): &(Vec<crate::benchmark::PromptSpec>, bool),
    clip: &Path,
    device: &str,
    g: Geometry,
    mp4: bool,
    warm: bool,
    two_stage: bool,
    diff_vae: bool,
    sol_stage2: bool,
    pisa_stage2: bool,
    image: Option<&Path>,
    extras: GenExtras,
) -> StageResult<()> {
    report.set("device", crate::gpu::init(device)?);
    report.set(
        "model_version",
        match model_version {
            ModelVersion::V20 => "2.0",
            ModelVersion::V23 => "2.3",
            ModelVersion::V25 => "2.5",
        },
    );
    report.set("two_stage", two_stage);
    report.set("diff_vae", diff_vae);
    report.set(
        "video_vae",
        match &options.tae {
            Some(p) => json!({ "decoder": "taeltx2_3_wide", "weights": p.display().to_string() }),
            None if diff_vae => json!({ "decoder": "diffvae" }),
            None => json!({ "decoder": "conv_vae" }),
        },
    );
    let multi = *multi;
    let (prompt, seed) = (prompts[0].prompt.as_str(), prompts[0].seed);
    let cfg = match (&extras.guided, &extras.hq) {
        (Some(_), _) => fastvideo_models::ltx2::config::ltx2_5_22b_dev(),
        // The dev bundle: dynamic-shift schedule, LoRA fused per stage.
        (None, Some(_)) => fastvideo_models::ltx2::config::ltx2_23_22b(),
        (None, None) => model_version.config(),
    };
    report.set(
        "hq",
        extras.hq.as_ref().map(|h| {
            json!({"guidance_scale": h.guidance_scale, "stage1_steps": h.steps, "stage1_sampler": "res2s",
                   "stage2_sigmas": fastvideo_models::ltx2::hq::STAGE2_SIGMAS,
                   "lora_strengths": fastvideo_models::ltx2::hq::LORA_STRENGTHS,
                   "audio_guidance_scale": fastvideo_models::ltx2::hq::AUDIO_GUIDANCE_SCALE,
                   "upstream": "sol-engine models/ltx23.toml [official_config]"})
        }),
    );
    // The request's sampler knobs: `--guided`, else `--hq`, else distilled.
    let knobs = extras.guided.as_ref().or(extras.hq.as_ref());
    report.set(
        "guided",
        extras.guided.as_ref().map(|g| {
            json!({"guidance_scale": g.guidance_scale, "steps": g.steps, "negative_prompt": g.negative_prompt})
        }),
    );
    // Retake / extend: the frame count and rate follow the source.
    let mut g = g;
    if let Some(e) = &extras.edit {
        g.num_frames = e.target_frames();
        g.frame_rate = e.source_fps;
        report.set(
            "edit",
            json!({"source": e.source.display().to_string(), "kind": format!("{:?}", e.kind), "window_frames": e.window_frames,
                   "source_fps": e.source_fps, "source_audio": e.source_audio, "region": [e.region().0, e.region().1]}),
        );
    }
    let request = Ltx2Request {
        prompt: prompt.to_string(),
        height: g.height,
        width: g.width,
        num_frames: g.num_frames,
        frame_rate: g.frame_rate,
        seed,
        output_dir: clip.to_path_buf(),
        mp4,
        two_stage,
        diff_vae,
        negative_prompt: knobs.map(|g| g.negative_prompt.clone()).unwrap_or_default(),
        guidance_scale: knobs.map_or(1.0, |g| g.guidance_scale),
        audio_guidance_scale: if extras.hq.is_some() {
            fastvideo_models::ltx2::hq::AUDIO_GUIDANCE_SCALE
        } else {
            1.0
        },
        ots_preview: false,
        num_inference_steps: knobs.and_then(|g| g.steps),
        refine_steps: extras.hq.as_ref().map(|_| 3),
        sol_stage2,
        pisa_stage2,
        image_path: image.map(Path::to_path_buf),
        images: extras
            .cond_images
            .iter()
            .map(|s| parse_cond_image(s, g.num_frames))
            .collect::<StageResult<Vec<_>>>()?,
        skip_audio_decode: extras.skip_audio_decode,
        reference: extras.reference.clone(),
        audio: extras.audio.clone(),
        edit: extras.edit.clone(),
        distilled_schedule: Default::default(),
    };
    if let Some(a) = &extras.audio {
        report.set("audio_in", json!({"path": a.path.display().to_string()}));
    }
    report.set("skip_audio_decode", extras.skip_audio_decode);
    if let Some(r) = &extras.reference {
        report.set(
            "reference",
            json!({"path": r.path.display().to_string(), "strength": r.strength, "ic_lora_strength": r.lora_strength}),
        );
    }
    report.set("sink_check", extras.sink_check);
    report.set(
        "request",
        json!({
            "prompt": prompt, "height": g.height, "width": g.width, "num_frames": g.num_frames,
            "frame_rate": g.frame_rate, "seed": seed, "two_stage": two_stage, "diff_vae": diff_vae,
            "sol_stage2": sol_stage2,
            "pisa_stage2": pisa_stage2,
            "image": image.map(|p| p.display().to_string()),
            "cond_images": extras.cond_images,
            "prompt_set": multi.then(|| prompts.iter().map(|p| json!({"name": p.name, "seed": p.seed})).collect::<Vec<_>>()),
        }),
    );
    if two_stage {
        let plan_with = |opts| {
            plan_distilled_two_stage(&cfg, g.height, g.width, g.num_frames, g.frame_rate, opts)
        };
        let (plan, streamed) = (
            plan_with(PlanOptions::default()),
            plan_with(PlanOptions::streamed()),
        );
        let phases = |plan: &fastvideo_models::ltx2::MemoryPlan| -> Vec<serde_json::Value> {
            plan.phases
                .iter()
                .map(|p| json!({"phase": p.phase, "gib": gib_of(p.total())}))
                .collect()
        };
        eprintln!(
            "ltx2 gen {}x{}x{}: planned peak {:.2} GiB resident, {:.2} GiB streamed",
            g.width,
            g.height,
            g.num_frames,
            gib_of(plan.peak()),
            gib_of(streamed.peak())
        );
        report.set(
            "memory_plan",
            json!({
                "peak_gib": gib_of(plan.peak()), "phases": phases(&plan),
                "streamed": {"peak_gib": gib_of(streamed.peak()), "phases": phases(&streamed)},
            }),
        );
    }
    let peak = crate::gpu::PeakMem::start();
    let wall = std::time::Instant::now();
    let mut pipeline = Ltx2Pipeline::load(paths, &cfg, options)?;
    fastvideo_cudarc::rt::device::trim_pool()?;
    let load_used = fastvideo_cudarc::rt::device::pool_usage();
    if warm {
        // Untimed: first-use costs (cuDNN plan search, allocator growth, page
        // cache) land here. The cache is bypassed so this run cannot turn the
        // timed one into a hit it would not otherwise have been.
        let timer = std::time::Instant::now();
        let warmup = Ltx2Request {
            output_dir: clip.join("warmup"),
            mp4: false,
            ..request.clone()
        };
        pipeline.generate(&warmup, false, None)?;
        report.note("warmup", json!({"seconds": timer.elapsed().as_secs_f64()}));
    }
    let mut docs: Vec<(crate::benchmark::PromptSpec, serde_json::Value)> = Vec::new();
    let mut load_peak = Some(peak);
    for spec in prompts.iter() {
        let clip_owned = if multi {
            clip.join(&spec.name)
        } else {
            clip.to_path_buf()
        };
        let request = Ltx2Request {
            prompt: spec.prompt.clone(),
            seed: spec.seed,
            output_dir: clip_owned.clone(),
            ..request.clone()
        };
        let ck = |name: &str| {
            if multi {
                format!("{name}/{}", spec.name)
            } else {
                name.to_string()
            }
        };
        // The first prompt's peak includes the load, as before prompt sets.
        let peak = load_peak.take().unwrap_or_else(crate::gpu::PeakMem::start);
        fastvideo_cudarc::rt::evalstats::reset();
        // Latent statistics per step: a run that diverges shows here, not in a grey video.
        let mut stats: Vec<serde_json::Value> = Vec::new();
        let mut observe = |i: usize,
                           v: &CudaTensor,
                           a: &CudaTensor,
                           s: f64|
         -> fastvideo_cudarc::wan::pipeline::Result<()> {
            let (vh, ah) = (v.host_cow()?, a.host_cow()?);
            let ((vm, vs), (am, as_)) =
                (crate::metrics::mean_std(&vh), crate::metrics::mean_std(&ah));
            let bad = crate::metrics::non_finite(&vh) + crate::metrics::non_finite(&ah);
            stats.push(json!({"step": i, "seconds": s, "video_mean": vm, "video_std": vs, "audio_mean": am, "audio_std": as_, "non_finite": bad}));
            Ok(())
        };
        fastvideo_cudarc::rt::gpu_trace::reset_report();
        let timed = std::time::Instant::now();
        let mut collected = fastvideo_cudarc::sink::CollectFrames::default();
        let sink_check =
            extras.sink_check || std::env::var("FV_SINK_CHECK").is_ok_and(|v| v == "1");
        let out = if sink_check {
            let port = fastvideo_cudarc::sink::SinkPort::new(&mut collected).with_pngs(true);
            let hooks = fastvideo_cudarc::Hooks::default().with_sink(&port);
            pipeline.generate_with_hooks(&request, true, Some(&mut observe), hooks)?
        } else {
            pipeline.generate(&request, true, Some(&mut observe))?
        };
        let generate_s = timed.elapsed().as_secs_f64();
        let counters = fastvideo_cudarc::rt::evalstats::snapshot();
        let wall_s = wall.elapsed().as_secs_f64();
        let peak_mib = peak.stop();
        let t = &out.timings;
        report.set(
        &if multi { format!("timings/{}", spec.name) } else { "timings".to_string() },
        json!({
            "warm": warm, "wall_s": wall_s, "generate_s": generate_s, "load_s": pipeline.load_s, "text_s": t.text_s, "image_s": t.image_s,
            "denoise_s": t.denoise_s, "stage1_s": t.stage1_s, "upsample_s": t.upsample_s, "stage2_s": t.stage2_s,
            "step_s": t.step_s, "decode_audio_s": t.decode_audio_s, "decode_video_s": t.decode_video_s, "video_encode_s": t.video_encode_s, "write_s": t.write_s,
            "writer": t.writer.as_ref().map(writer_json),
            "video_vae_s": t.video_vae_s, "video_rgb_s": t.video_rgb_s, "video_push_s": t.video_push_s, "video_wait_s": t.video_wait_s,
        }),
    );
        report.set(
        "text",
        json!({
            "cache": out.text.cache.as_str(), "mode": out.text.mode, "seconds": out.text.seconds, "tokens": out.text.tokens,
            "cache_dir": options.text_cache.as_ref().map(|p| p.display().to_string()), "key": out.text.key,
            "text_weights": paths.text.as_ref().map(|p| p.display().to_string()),
        }),
    );
        report.set("peak_vram_mib", peak_mib);
        // FASTVIDEO_GPU_TRACE: the timed generate's traced step.
        if let Some(trace) = fastvideo_cudarc::rt::gpu_trace::last_report() {
            report.set("gpu_trace", trace);
        }
        // FASTVIDEO_GPU_TRACE_DECODE: the timed generate's video decode.
        if let Some(trace) = fastvideo_cudarc::rt::gpu_trace::last_window_report() {
            report.set("gpu_trace_decode", trace);
        }
        // Per-phase peaks from the allocator pool's high-water marks.
        if let Some(u) = load_used {
            eprintln!(
                "ltx2 memory load: {:.2} GiB live after load",
                gib_of(u.used)
            );
        }
        let phases: Vec<serde_json::Value> = out
        .memory
        .iter()
        .map(|p| {
            eprintln!(
                "ltx2 memory {:>8}: peak {:6.2} GiB used, {:6.2} GiB reserved, {:6.2} GiB live after",
                p.phase,
                gib_of(p.peak_used),
                gib_of(p.peak_reserved),
                gib_of(p.end_used)
            );
            json!({
                "phase": p.phase,
                "peak_used_gib": gib_of(p.peak_used),
                "peak_reserved_gib": gib_of(p.peak_reserved),
                "end_used_gib": gib_of(p.end_used),
            })
        })
        .collect();
        report.set(
        "phase_memory",
        json!({"load_used_gib": load_used.map(|u| gib_of(u.used)), "phases": phases, "dit_residency": out.dit_residency, "offload": out.offload}),
    );
        report.set(
            &if multi {
                format!("steps/{}", spec.name)
            } else {
                "steps".to_string()
            },
            &stats,
        );
        report.set("outputs", json!({"mp4": out.mp4, "wav": out.wav, "frames": out.frames.len(), "first_frame": out.frames.first()}));
        report.set(
        "tokens",
        json!({"prompt": out.prompt_tokens, "video": out.video_tokens, "audio": out.audio_tokens}),
    );

        // Distilled: 8 (+ 3 refine); guided A2V: its stage-1 steps (30) + 3.
        let stage1 = match &extras.guided {
            Some(_) => request
                .num_inference_steps
                .unwrap_or(fastvideo_models::ltx2::guidance::LTX25_DEV_STEPS),
            None => request.stage1_steps(),
        };
        let want_steps = stage1 + if two_stage { request.stage2_steps() } else { 0 };
        let finite = stats.iter().all(|s| {
            s["non_finite"] == json!(0) && s["video_std"].as_f64().is_some_and(|v| v > 1e-4)
        });
        let mut doc = ltx2_benchmark(&Ltx2Bench {
            spec,
            model_version,
            g,
            out: &out,
            generate_s,
            load_s: pipeline.load_s,
            warm,
            peak_mib,
            two_stage,
            sol_stage2,
            pisa_stage2,
            tae: options.tae.is_some(),
        });
        let probe = if mp4 {
            out.mp4.as_deref().map(|p| probe_mp4(Path::new(p)))
        } else {
            None
        };
        let sink = sink_check.then(|| sink_vs_pngs(&collected, &out.frames, &out.wav));
        if let Some(map) = doc.as_object_mut() {
            map.insert("skip_audio_decode".into(), json!(extras.skip_audio_decode));
            map.insert("mp4_probe".into(), json!(probe));
            map.insert("sink_check".into(), json!(sink));
        }
        docs.push((spec.clone(), crate::benchmark::merge(doc, counters)));
        if let Some(sink) = &sink {
            report.set(&ck("sink"), sink);
            report.check(
                ck("gen.sink_frames_identical"),
                sink["frames"] == json!(g.num_frames) && sink["mismatched_frames"] == json!(0),
                sink.clone(),
                json!({"frames": g.num_frames, "mismatched_frames": 0}),
            )?;
            report.check(
                ck("gen.sink_audio"),
                if extras.skip_audio_decode {
                    sink["audio_samples"] == json!(0)
                } else {
                    sink["audio_matches_wav"] == json!(true)
                },
                sink.clone(),
                json!({"audio_matches_wav": !extras.skip_audio_decode}),
            )?;
        }
        if let Some(p) = &probe {
            report.set(&ck("mp4_probe"), p);
            let want_rate = format!("{}/1", g.frame_rate.round() as u64);
            report.check(
                ck("gen.mp4_frames_and_rate"),
                p["video_frames"] == json!(g.num_frames)
                    && p["r_frame_rate"] == json!(want_rate)
                    && p["has_audio"] == json!(!extras.skip_audio_decode),
                p.clone(),
                json!({"video_frames": g.num_frames, "r_frame_rate": want_rate, "has_audio": !extras.skip_audio_decode}),
            )?;
        }
        report.check(
            ck("gen.latents_finite"),
            finite && stats.len() == want_steps,
            json!({"steps": stats.len()}),
            json!({"steps": want_steps, "non_finite": 0}),
        )?;
        report.check(
            ck("gen.frames"),
            out.frames.len() == g.num_frames,
            json!({"frames": out.frames.len()}),
            json!({"frames": g.num_frames}),
        )?;
        let wav_bytes = std::fs::metadata(&out.wav).map(|m| m.len()).unwrap_or(0);
        let want_samples = cfg
            .vocoder
            .waveform_samples(cfg.audio_vae.mel_frames(out.audio_tokens));
        if extras.skip_audio_decode {
            report.check(
                ck("gen.no_wav"),
                out.wav.is_empty() && !clip_owned.join("audio.wav").exists(),
                json!({"wav": out.wav}),
                json!({"wav": ""}),
            )?;
        } else if let Some(a) = &extras.audio {
            // Audio-to-video: the WAV is the driving audio, stereo at its own
            // rate, cut to the clip (`decode_audio_from_file(max_duration)`).
            use fastvideo_cudarc::ltx2::a2v;
            let rate = a2v::probe(&a.path).map(|(r, _)| r).unwrap_or(0);
            let want = a2v::max_samples(g.num_frames as f64 / g.frame_rate, rate);
            report.check(
                ck("gen.wav"),
                wav_bytes == 44 + (want * a2v::ENCODER_CHANNELS * 2) as u64,
                json!({"bytes": wav_bytes}),
                json!({"samples_per_channel": want, "sample_rate": rate, "channels": a2v::ENCODER_CHANNELS, "source": "driving audio"}),
            )?;
        } else {
            report.check(
        ck("gen.wav"),
        wav_bytes == 44 + (want_samples * cfg.vocoder.out_channels * 2) as u64,
        json!({"bytes": wav_bytes}),
        json!({"samples_per_channel": want_samples, "sample_rate": cfg.vocoder.output_sampling_rate, "channels": cfg.vocoder.out_channels}),
    )?;
        }
        if mp4 {
            let size = out
                .mp4
                .as_ref()
                .and_then(|p| std::fs::metadata(p).ok())
                .map_or(0, |m| m.len());
            report.check(
                ck("gen.mp4"),
                size > 0,
                json!({"path": out.mp4, "bytes": size}),
                json!({"bytes_min": 1}),
            )?;
        }
    }
    let path = crate::benchmark::path_beside(clip);
    let doc = if multi {
        crate::benchmark::summarize(&docs)
    } else {
        docs.pop().map(|(_, d)| d).unwrap_or_default()
    };
    crate::benchmark::write(&path, &doc)?;
    report.set("benchmark_json", path.display().to_string());
    Ok(())
}

/// `gen` switches beyond the pipeline's own (serve E2 / E4).
#[derive(Debug, Clone, Default)]
struct GenExtras {
    skip_audio_decode: bool,
    sink_check: bool,
    /// `--cond-image` specs.
    cond_images: Vec<String>,
    /// `--reference` (IC-LoRA reference-to-video).
    reference: Option<fastvideo_cudarc::ltx2::pipeline::IcReference>,
    /// `--audio` (audio-to-video).
    audio: Option<fastvideo_cudarc::ltx2::a2v::DrivingAudio>,
    /// `--edit` (retake / extend).
    edit: Option<fastvideo_cudarc::ltx2::v2v::VideoEdit>,
    /// `--guided` (the dev transformer's guided audio-to-video).
    guided: Option<GuidedArgs>,
    /// `--hq` (the LTX-2.3 dev two-stage HQ cell).
    hq: Option<GuidedArgs>,
}

/// `--guided`'s knobs.
#[derive(Debug, Clone)]
struct GuidedArgs {
    guidance_scale: f32,
    steps: Option<usize>,
    /// Empty: the reference CLI's default negative prompt.
    negative_prompt: String,
}

/// `PATH@FRAME[@STRENGTH[@CRF]]` → a conditioning image.
fn parse_cond_image(
    spec: &str,
    num_frames: usize,
) -> StageResult<fastvideo_cudarc::ltx2::i2v_encode::ConditioningImage> {
    let parts: Vec<&str> = spec.split('@').collect();
    let bad = || {
        crate::report::StageError::Error(anyhow::anyhow!(
            "--cond-image {spec}: expected PATH@FRAME[@STRENGTH[@CRF]]"
        ))
    };
    if parts.len() < 2 || parts.len() > 4 {
        return Err(bad());
    }
    let frame_idx = match parts[1] {
        "last" => num_frames - 1,
        f => f.parse().map_err(|_| bad())?,
    };
    Ok(fastvideo_cudarc::ltx2::i2v_encode::ConditioningImage {
        path: PathBuf::from(parts[0]),
        frame_idx,
        strength: parts
            .get(2)
            .map_or(Ok(1.0), |v| v.parse())
            .map_err(|_| bad())?,
        crf: parts
            .get(3)
            .map(|v| v.parse())
            .transpose()
            .map_err(|_| bad())?,
    })
}

/// `ffprobe` of a finished mp4: the video stream's decoded frame count and
/// rate, and whether (and how long) an audio stream is present.
fn probe_mp4(path: &Path) -> serde_json::Value {
    let run = |args: &[&str]| -> Option<serde_json::Value> {
        let out = std::process::Command::new("ffprobe")
            .args(["-v", "error", "-of", "json"])
            .args(args)
            .arg(path)
            .output()
            .ok()?;
        serde_json::from_slice(&out.stdout).ok()
    };
    let video = run(&[
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=nb_read_frames,r_frame_rate,avg_frame_rate,duration,width,height",
    ]);
    let audio = run(&[
        "-select_streams",
        "a",
        "-show_entries",
        "stream=codec_name,sample_rate,channels,duration",
    ]);
    let v = video
        .as_ref()
        .and_then(|j| j["streams"].get(0).cloned())
        .unwrap_or(serde_json::Value::Null);
    let a = audio
        .as_ref()
        .and_then(|j| j["streams"].get(0).cloned())
        .unwrap_or(serde_json::Value::Null);
    let frames = v["nb_read_frames"]
        .as_str()
        .and_then(|s| s.parse::<u64>().ok());
    json!({
        "path": path.display().to_string(),
        "ffprobe": video.is_some(),
        "video_frames": frames,
        "r_frame_rate": v["r_frame_rate"],
        "avg_frame_rate": v["avg_frame_rate"],
        "video_duration_s": v["duration"].as_str().and_then(|s| s.parse::<f64>().ok()),
        "width": v["width"],
        "height": v["height"],
        "has_audio": !a.is_null(),
        "audio": a,
    })
}

/// The sink's frames against the same run's `frame-NNN.png` files (decoded
/// to RGB8), and its PCM against `audio.wav` (16-bit, as `write_wav` rounds).
pub(crate) fn sink_vs_pngs(
    sink: &fastvideo_cudarc::sink::CollectFrames,
    pngs: &[String],
    wav: &str,
) -> serde_json::Value {
    let mut mismatched = 0usize;
    let mut unreadable = 0usize;
    let frames: Vec<&[u8]> = sink.frames().collect();
    for (i, p) in pngs.iter().enumerate() {
        match image::open(p) {
            Ok(img) => {
                let rgb = img.to_rgb8();
                if frames.get(i).is_none_or(|f| *f != rgb.as_raw().as_slice()) {
                    mismatched += 1;
                }
            }
            Err(_) => unreadable += 1,
        }
    }
    mismatched += frames.len().abs_diff(pngs.len());
    let (audio_samples, audio_matches_wav, rate) = match &sink.audio {
        None => (0, wav.is_empty(), None),
        Some((rate, channels, pcm)) => {
            let bytes = std::fs::read(wav).unwrap_or_default();
            let body = bytes.get(44..).unwrap_or_default();
            let quantized = |v: f32| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            let same = body.len() == pcm.len() * 2
                && body
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(pcm.iter())
                    .all(|(b, &v)| {
                        let w = i16::from_le_bytes([b[0], b[1]]);
                        (i32::from(w) - i32::from(quantized(v))).abs() <= 1
                    });
            let header_rate = bytes
                .get(24..28)
                .map(|r| u32::from_le_bytes([r[0], r[1], r[2], r[3]]));
            (
                pcm.len() / (*channels).max(1),
                same && header_rate == Some(*rate),
                Some(*rate),
            )
        }
    };
    json!({
        "frames": frames.len(),
        "chunks": sink.chunks.len(),
        "png_frames": pngs.len(),
        "mismatched_frames": mismatched,
        "unreadable_pngs": unreadable,
        "audio_samples": audio_samples,
        "audio_rate": rate,
        "audio_matches_wav": audio_matches_wav,
    })
}

struct Ltx2Bench<'a> {
    spec: &'a crate::benchmark::PromptSpec,
    model_version: ModelVersion,
    g: Geometry,
    out: &'a fastvideo_cudarc::ltx2::pipeline::Ltx2Output,
    generate_s: f64,
    load_s: f64,
    warm: bool,
    peak_mib: Option<u64>,
    two_stage: bool,
    sol_stage2: bool,
    pisa_stage2: bool,
    tae: bool,
}

/// One LTX-2 generation as `benchmark.json` (see [`crate::benchmark`]).
fn ltx2_benchmark(b: &Ltx2Bench<'_>) -> serde_json::Value {
    use crate::benchmark::gib;
    let t = &b.out.timings;
    // The PNG frames are written after the mp4, inside generate() but outside
    // every timed number (sol-engine writes no frames).
    let e2e = b.generate_s - t.write_s;
    let peak_used = b.out.memory.iter().map(|p| p.peak_used).max();
    let peak_reserved = b.out.memory.iter().map(|p| p.peak_reserved).max();
    let version = match b.model_version {
        ModelVersion::V20 => "2.0",
        ModelVersion::V23 => "2.3",
        ModelVersion::V25 => "2.5",
    };
    let doc = json!({
        "model": format!("Lightricks/LTX-{version}"),
        "pipeline_variant": if b.two_stage { "distilled_two_stage" } else { "distilled" },
        "dtype": "bfloat16",
        "task": "t2va",
        "stage2_attention": if b.sol_stage2 { "sol" } else if b.pisa_stage2 { "pisa" } else { "dense" },
        "video_decoder": if b.tae { "taeltx2_3_wide" } else { "conv_vae" },
        "workload": {
            "task": "t2va",
            "prompt_name": b.spec.name,
            "prompt_sha256": crate::benchmark::sha256_hex(&b.spec.prompt),
            "seed": b.spec.seed,
            "height": b.g.height,
            "width": b.g.width,
            "num_frames": b.g.num_frames,
            "frame_rate": b.g.frame_rate,
            "measured_steps": t.step_s.len(),
            "video_tokens": b.out.video_tokens,
            "audio_tokens": b.out.audio_tokens,
            "prompt_tokens": b.out.prompt_tokens,
        },
        "total_s": e2e,
        "e2e_seconds": e2e,
        "inference_time_s": e2e,
        "generate_wall_s": b.generate_s,
        "png_frames_s": t.write_s,
        "denoise_s": t.denoise_s,
        "decode_s": t.decode_audio_s + t.decode_video_s,
        "load_s": b.load_s,
        "text_s": t.text_s,
        "image_s": t.image_s,
        "text_cache": b.out.text.cache.as_str(),
        "stage_1_seconds": t.stage1_s,
        "stage_2_seconds": t.upsample_s + t.stage2_s,
        "video_vae_seconds": t.decode_video_s,
        "stage_seconds": {
            "text": t.text_s,
            "stage_1": t.stage1_s,
            "upsample": t.upsample_s,
            "stage_2": t.stage2_s,
            "audio_decode": t.decode_audio_s,
            "video_decode": t.decode_video_s,
            "video_vae": t.video_vae_s,
            "video_rgb": t.video_rgb_s,
            "video_push": t.video_push_s,
            "video_wait": t.video_wait_s,
            "video_encode_tail": t.video_encode_s,
            "png_frames": t.write_s,
        },
        "writer": t.writer.as_ref().map(writer_json),
        "step_seconds": t.step_s,
        "peak_memory_mb": peak_reserved.map(|b| b as f64 / f64::from(1u32 << 20)),
        "peak_allocated_gib": peak_used.map(gib),
        "peak_reserved_gib": peak_reserved.map(gib),
        "max_device_memory_used_mib": b.peak_mib,
        "memory": {
            "dit_residency": b.out.dit_residency,
            "offload": b.out.offload,
            "stages": b.out.memory.iter().map(|p| json!({
                "stage": p.phase,
                "peak_allocated_gib": gib(p.peak_used),
                "peak_reserved_gib": gib(p.peak_reserved),
                "end_allocated_gib": gib(p.end_used),
            })).collect::<Vec<_>>(),
        },
        "gpu_trace": fastvideo_cudarc::rt::gpu_trace::last_report(),
    });
    crate::benchmark::merge(crate::benchmark::common("ltx2", b.warm), doc)
}

/// A frame writer's account ([`fastvideo_cudarc::rt::writer::WriterStats`]).
pub(crate) fn writer_json(s: &fastvideo_cudarc::rt::writer::WriterStats) -> serde_json::Value {
    json!({
        "png_mode": s.png_mode, "frames": s.frames, "ffmpeg_feed_s": s.ffmpeg_feed_s,
        "video_tail_s": s.video_tail_s, "png_inline": s.png_inline, "png_deferred": s.png_deferred,
        "png_s": s.png_s, "png_gib": gib_of(s.png_bytes),
        "buffered_peak_gib": gib_of(s.buffered_peak_bytes as u64),
        "buffer_budget_gib": gib_of(s.buffer_budget_bytes as u64),
        "active_at_spawn": s.active_at_spawn,
    })
}

fn gib_of(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1u32 << 30)
}

// ---- slim text encoder ------------------------------------------------------

fn slim_text(
    report: &mut Report,
    weights: &Path,
    slim: &Path,
    embed: &str,
    shard_gib: f64,
) -> StageResult<()> {
    let embed = match embed {
        "f32" => EmbedDtype::F32,
        "bf16" => EmbedDtype::Bf16,
        other => return Err(anyhow::anyhow!("--embed {other}: expected f32 or bf16").into()),
    };
    let options = SlimOptions {
        embed,
        shard_bytes: (shard_gib.max(0.001) * f64::from(1u32 << 30)) as u64,
    };
    let cfg = DecoderConfig::gemma3_12b_text();
    let timer = std::time::Instant::now();
    let out = write_slim_decoder(
        &weights.join("text_encoder"),
        &slim.join("text_encoder"),
        &cfg,
        &options,
    )?;
    let copied = copy_dir_files(&weights.join("tokenizer"), &slim.join("tokenizer"))?;
    let gib = |b: u64| b as f64 / f64::from(1u32 << 30);
    report.set(
        "slim",
        json!({
            "seconds": timer.elapsed().as_secs_f64(), "tensors": out.tensors, "narrowed": out.narrowed,
            "bytes_in": out.bytes_in, "bytes_out": out.bytes_out, "gib_in": gib(out.bytes_in), "gib_out": gib(out.bytes_out),
            "files": out.files.iter().map(|(p, n)| json!({"path": p.display().to_string(), "bytes": n})).collect::<Vec<_>>(),
            "tokenizer_files": copied, "use_with": format!("ltx2 gen --text-weights {}", slim.display()),
        }),
    );
    // The written directory must be exactly what the decoder asks for.
    let store = WeightMap::open(&slim.join("text_encoder"))?;
    let lazy = store.lazy().context("slim store is lazy")?;
    let order = fastvideo_cudarc::ltx2::slim::load_order(&cfg);
    let missing = order.iter().filter(|k| !lazy.contains(k)).count();
    report.check(
        "slim.keys",
        missing == 0 && lazy.len() == order.len() && copied > 0,
        json!({"written": lazy.len(), "missing": missing, "tokenizer_files": copied}),
        json!({"expected": order.len()}),
    )?;
    Ok(())
}
