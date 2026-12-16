use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use fastvideo_core::family::{h3::H3Options, ltx2::Ltx2Options, wan, wan::WanOptions};
use fastvideo_core::upscale::{upscale_output, UpscaleOptions};
use fastvideo_core::{
    registered, resolve, AvGenerateOptions, BackendKind, Canvas, FamilyOptions, Hooks, LoadOptions,
    Request, Sampler, Timing, VideoGenerator,
};
use fastvideo_models::{DmdSchedule, FlowUniPCMultistepScheduler, RcmSchedule};
use serde::Deserialize;
use std::path::{Path, PathBuf};

mod tpu;

fn write_sidecar(dir: Option<&str>, name: &str, value: &serde_json::Value) {
    let Some(dir) = dir.filter(|d| !d.is_empty()) else {
        return;
    };
    let path = Path::new(dir).join(name);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(body) = serde_json::to_string_pretty(value) {
        let _ = std::fs::write(path, body);
    }
}

/// GPU builds run on the GPU unless told otherwise.
#[cfg(feature = "cuda-cudarc")]
const DEFAULT_DEVICE: &str = "cuda";
#[cfg(not(feature = "cuda-cudarc"))]
const DEFAULT_DEVICE: &str = "cpu";

#[derive(Parser)]
#[command(
    name = "fastvideo",
    about = "Rust FastVideo inference (Wan / LTX / H3 / T2I / T2A; cudarc CUDA primary)."
)]
struct Cli {
    /// Technique profile (`profiles/<model>/*.toml`, or a sol-engine config):
    /// the techniques, kernels and settings the pipeline runs with
    /// (docs/techniques.md). Default: `FASTVIDEO_TECHNIQUES`. Every
    /// `FASTVIDEO_*` env var still overrides it.
    #[arg(long, global = true, value_name = "FILE")]
    techniques: Option<std::path::PathBuf>,
    #[command(subcommand)]
    command: Commands,
}

// clap subcommand: one value per process, so the variant sizes do not matter.
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
enum Commands {
    /// List registered Hugging Face ids (Wan, LTX, H3, image, audio families).
    ListModels,
    /// Resolve a model id and run generation (use --tiny for Wan zero-weight smoke).
    Generate(GenerateArgs),
    /// Time CUDA generate (Vast GPU). Not a laptop CPU job.
    Bench(BenchArgs),
    /// Print the flow-match or DMD sigma table for a resolved Wan model.
    Schedule(ScheduleArgs),
    /// Google TPU (PJRT / libtpu): device info, op checks, the Wan DiT
    /// (docs/adr/0025-tpu-runtime.md).
    Tpu(tpu::TpuArgs),
}

#[derive(clap::Args)]
struct GenerateArgs {
    /// Hugging Face repo id, e.g. Wan-AI/Wan2.1-T2V-1.3B-Diffusers
    #[arg(long)]
    model: String,
    #[arg(long, default_value = "cudarc")]
    backend: CliBackend,
    #[arg(long)]
    prompt: Option<String>,
    #[arg(long)]
    negative: Option<String>,
    #[arg(long, default_value_t = 1)]
    num_gpus: u32,
    /// Zero-weight tiny graph (no Hub download). Writes PNG frames.
    #[arg(long, default_value_t = false)]
    tiny: bool,
    /// Local Diffusers directory with transformer/, vae/, and text_encoder/.
    /// If omitted, uses FASTVIDEO_WEIGHTS or the cached Hugging Face snapshot.
    #[arg(long)]
    weights: Option<String>,
    /// Directory for decoded PNG frames.
    #[arg(long)]
    output: Option<String>,
    /// `cpu`, `cuda`, or `cuda:0`. GPU builds (`--features cuda-cudarc` or `cuda`)
    /// default to `cuda`; CPU builds default to `cpu`.
    #[arg(long, default_value = DEFAULT_DEVICE)]
    device: String,
    /// `f32`, `f16`, or `bf16`. Defaults to bf16 on CUDA, f32 on CPU.
    #[arg(long)]
    dtype: Option<String>,
    #[arg(long)]
    steps: Option<u32>,
    #[arg(long)]
    frames: Option<u32>,
    #[arg(long)]
    height: Option<u32>,
    #[arg(long)]
    width: Option<u32>,
    #[arg(long)]
    guidance: Option<f32>,
    #[arg(long)]
    guidance_2: Option<f32>,
    #[arg(long)]
    seed: Option<u64>,
    /// First-frame image for I2V / H3 FL2VA (PNG or JPEG).
    #[arg(long)]
    image: Option<String>,
    /// H3 FL2VA last-frame image (PNG or JPEG).
    #[arg(long)]
    last_image: Option<String>,
    /// H3 Ref2VA reference (repeatable, ordered). Image / video / audio by
    /// extension; needs MiniMax-H3 `transformer_ref/`.
    #[arg(long = "ref")]
    references: Vec<String>,
    /// Open-H3-Regenerate-2K draft video (121 or 124 frames at 24 fps):
    /// regenerate it at a 1440-pixel short edge, silent. Needs
    /// `--h3-recipe h3-regen-2k`.
    #[arg(long)]
    draft_video: Option<String>,
    /// Control / reference frame for Fun Control / Lucy (PNG or JPEG).
    #[arg(long)]
    control: Option<String>,
    /// TOML overlay for common generate knobs (height, width, frames, steps, …).
    /// CLI flags override values from the file.
    #[arg(long)]
    config: Option<String>,
    /// Mux PNG frames to `output.mp4` via ffmpeg (same as FASTVIDEO_SAVE_MP4=1).
    #[arg(long, default_value_t = false)]
    save_mp4: bool,
    /// Wan family: add a soundtrack to the mp4 with a video-to-audio sidecar
    /// (`mmaudio`: MMAudio large-44k-v2, AAC). Same as FASTVIDEO_WAN_AUDIO.
    #[arg(long)]
    audio: Option<String>,
    /// Wan family: lip-sync the mp4 to this speech wav with the
    /// MuseTalk v1.5 sidecar (mouth re-rendered, speech muxed as AAC;
    /// needs FASTVIDEO_MUSETALK_BBOX). Same as FASTVIDEO_WAN_LIPSYNC.
    /// Mutually exclusive with `--audio mmaudio`.
    #[arg(long)]
    lipsync: Option<String>,
    /// LTX distilled two-stage (2.3 / 2.5): half-res → upsampler → refine.
    #[arg(long, default_value_t = false)]
    two_stage: bool,
    /// LTX-2.5: DiffVAE video decode instead of conv VAE.
    #[arg(long, default_value_t = false)]
    diff_vae: bool,
    /// LTX two-stage refine steps (2 or 3). Default: 2 when `--steps 5`, else 3.
    #[arg(long)]
    refine_steps: Option<u32>,
    /// LTX-2.5 stage-2 Sol route: video self-attention on layer 0 dense, layers
    /// 1-47 on the Sol-Attn kernel at tau 1 / 1.25 / 1.5 (`thresh_type=diag`).
    /// Requires `--two-stage` and 3 refine steps. On by default for the 2.5
    /// distilled two-stage, as in the reference single-GPU profile.
    #[arg(long, default_value_t = false)]
    sol_stage2: bool,
    /// Dense stage 2 (the reference's dense control run).
    #[arg(long, default_value_t = false)]
    dense_stage2: bool,
    /// LTX-2.3 stage-2 PISA route: video self-attention on layers 0-1 dense,
    /// layers 2-47 on the PISA score-route kernel at sparsity 0.9, block 64.
    /// Requires `--two-stage` and 3 refine steps.
    #[arg(long, default_value_t = false)]
    pisa_stage2: bool,
    /// LTX-2.3 official HQ: 15-step stage-1 + 3-sigma refine, guidance 3, 1920×1088 / 241f.
    /// Requires the 2.3 base line (`Lightricks/LTX-2.3`). Also `FASTVIDEO_LTX2_HQ=1`.
    #[arg(long, default_value_t = false)]
    ltx23_hq: bool,
    /// LTX: update the latents in place (one fused pass over the latent
    /// buffer per denoise step, same arithmetic; the
    /// `ltx25-distill-inplace` variant's engine knob).
    #[arg(long, default_value_t = false)]
    in_place: bool,
    /// FastH3 / Sol-H3 recipe (`8step`, `4step-vsa`, `4step-dense`, `sol-h3`, `sol-h3-ref2va`, `sol-h3-spark`, `sol-h3-rtx`, `h3-regen-2k` with `--draft-video`).
    #[arg(long)]
    h3_recipe: Option<String>,
    /// Sol-H3 / FastH3 Preview (`4step-vsa`, `4step-dense`) LoRA adapter. Default: searched
    /// under and next to the MiniMax-H3 snapshot.
    #[arg(long)]
    h3_adapter: Option<String>,
    /// FastH3 duration in whole seconds (5..=15).
    #[arg(long)]
    seconds: Option<u32>,
    /// Alternate root for `tokenizer/` + `text_encoder/` (LTX slim / H3 slim).
    #[arg(long)]
    text_weights: Option<String>,
    /// Alternate DiT root for LTX (default: `<weights>/transformer`).
    #[arg(long)]
    dit: Option<String>,
    /// LTX / H3 DiT block residency: `auto` (resident when the free device
    /// memory covers the planned need, else streamed), `resident`, or
    /// `streamed` (blocks copied from pinned host memory one ahead of the
    /// computing block; decoders on the device only while decoding).
    /// Default: `FASTVIDEO_DIT_OFFLOAD`, else `auto`.
    #[arg(long)]
    dit_offload: Option<String>,
    /// Tiny autoencoder video decoder (madebyollin/taehv): LTX-2.3/2.5 takes
    /// `taeltx2_3_wide.safetensors`, H3 takes `taeh3.safetensors` (file or
    /// directory). Default: the full video VAE.
    #[arg(long)]
    tae_weights: Option<String>,
    /// After the frames are written: Real-ESRGAN `realesr-animevideov3`
    /// (2.5 MB, BSD-3; docs/ports/upscaler.md) ×2, ×3 or ×4 of every frame
    /// into `frames-up/` and `output-up.mp4` next to them (same fps, H3's
    /// audio track kept). Any family whose output is PNG frames.
    #[arg(long)]
    upscale: Option<usize>,
    /// The upscaler checkpoint (`realesr-animevideov3.pth`, or a safetensors
    /// with the same keys). Default: FASTVIDEO_ESRGAN_WEIGHTS,
    /// $FASTVIDEO_TAE_DIR/realesr-animevideov3.pth, then
    /// `auxiliary/upscalers/realesr-animevideov3.pth` under `--weights`, its
    /// parent, FASTVIDEO_WEIGHTS or FV_WEIGHTS.
    #[arg(long)]
    upscale_weights: Option<String>,
}

/// Minimal TOML overlay for `generate` (not full upstream YAML).
#[derive(Debug, Default, Deserialize)]
struct GenerateToml {
    height: Option<u32>,
    width: Option<u32>,
    frames: Option<u32>,
    num_frames: Option<u32>,
    steps: Option<u32>,
    num_inference_steps: Option<u32>,
    guidance: Option<f32>,
    guidance_scale: Option<f32>,
    guidance_2: Option<f32>,
    guidance_scale_2: Option<f32>,
    seed: Option<u64>,
    image: Option<String>,
    last_image: Option<String>,
    /// Ordered Ref2VA image paths.
    references: Option<Vec<String>>,
    draft_video: Option<String>,
    control: Option<String>,
    output: Option<String>,
    prompt: Option<String>,
    negative: Option<String>,
    save_mp4: Option<bool>,
    dtype: Option<String>,
    device: Option<String>,
    refine_steps: Option<u32>,
    two_stage: Option<bool>,
    sol_stage2: Option<bool>,
    dense_stage2: Option<bool>,
    pisa_stage2: Option<bool>,
    ltx23_hq: Option<bool>,
    in_place: Option<bool>,
    diff_vae: Option<bool>,
    tae_weights: Option<String>,
    upscale: Option<usize>,
    upscale_weights: Option<String>,
}

fn load_generate_toml(path: &str) -> Result<GenerateToml> {
    let body = std::fs::read_to_string(path).with_context(|| format!("read --config {path}"))?;
    toml::from_str(&body).with_context(|| format!("parse --config {path}"))
}

#[derive(clap::Args)]
struct BenchArgs {
    #[arg(long, default_value = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")]
    model: String,
    #[arg(long, default_value = "cudarc")]
    backend: CliBackend,
    #[arg(long, default_value = "A curious raccoon in a field of sunflowers.")]
    prompt: String,
    #[arg(long)]
    weights: Option<String>,
    #[arg(long)]
    output: Option<String>,
    #[arg(long, default_value = "cuda")]
    device: String,
    #[arg(long)]
    dtype: Option<String>,
    #[arg(long)]
    steps: Option<u32>,
    #[arg(long)]
    frames: Option<u32>,
    #[arg(long)]
    height: Option<u32>,
    #[arg(long)]
    width: Option<u32>,
    #[arg(long)]
    guidance: Option<f32>,
    #[arg(long)]
    seed: Option<u64>,
    #[arg(long)]
    image: Option<String>,
    /// Only time CLIP ViT-H `image_encoder/` (no DiT).
    #[arg(long, default_value_t = false)]
    clip_only: bool,
}

#[derive(clap::Args)]
struct ScheduleArgs {
    #[arg(long)]
    model: String,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliBackend {
    Cudarc,
}

impl From<CliBackend> for BackendKind {
    fn from(_value: CliBackend) -> Self {
        Self::Cudarc
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    // Before any FASTVIDEO_* setting is read (getters cache on first read).
    fastvideo_models::techniques::settings::install_from_env(cli.techniques.as_deref())
        .map_err(|e| anyhow::anyhow!("technique profile: {e}"))?;
    match cli.command {
        Commands::Tpu(args) => tpu::run(args)?,
        Commands::ListModels => {
            for (family, variant) in registered() {
                for id in variant.hub_ids {
                    println!(
                        "{}\tfamily={}\tpreset={}",
                        id,
                        family.name(),
                        variant.preset
                    );
                }
            }
        }
        Commands::Generate(args) => {
            match args.audio.as_deref() {
                None | Some("none") => {}
                Some("mmaudio") => std::env::set_var("FASTVIDEO_WAN_AUDIO", "mmaudio"),
                Some(other) => anyhow::bail!("--audio {other}: want none or mmaudio"),
            }
            if let Some(wav) = &args.lipsync {
                if matches!(args.audio.as_deref(), Some("mmaudio")) {
                    anyhow::bail!(
                        "--lipsync and --audio mmaudio are mutually exclusive in v1: \
                         both fight over the audio track (docs/ports/musetalk.md)"
                    );
                }
                std::env::set_var("FASTVIDEO_WAN_LIPSYNC", wav);
            }
            let file = args
                .config
                .as_deref()
                .map(load_generate_toml)
                .transpose()?
                .unwrap_or_default();
            let prompt = args
                .prompt
                .or(file.prompt)
                .unwrap_or_else(|| "A curious raccoon in a field of sunflowers.".into());
            let resolved = resolve(&args.model)?;
            let family = resolved.family;
            if args.tiny && !family.supports_tiny() {
                anyhow::bail!(
                    "--tiny is Wan-only; LTX/H3 need real weights (family={})",
                    family.name()
                );
            }
            let references: Vec<PathBuf> = if args.references.is_empty() {
                file.references
                    .unwrap_or_default()
                    .into_iter()
                    .map(PathBuf::from)
                    .collect()
            } else {
                args.references.into_iter().map(PathBuf::from).collect()
            };
            // `--guidance-2`: the second expert's guidance (Wan 2.2), or the
            // audio branch's for the families that have one (LTX-2).
            let guidance_2 = args
                .guidance_2
                .or(file.guidance_2)
                .or(file.guidance_scale_2);
            let request = Request {
                prompt,
                negative: args.negative.or(file.negative),
                seed: args.seed.or(file.seed),
                canvas: Canvas {
                    width: args.width.or(file.width),
                    height: args.height.or(file.height),
                },
                timing: Timing {
                    frames: args.frames.or(file.frames).or(file.num_frames),
                    seconds: args.seconds,
                    fps: None,
                },
                sampler: Sampler {
                    steps: args.steps.or(file.steps).or(file.num_inference_steps),
                    guidance: args.guidance.or(file.guidance).or(file.guidance_scale),
                    guidance_2: guidance_2.filter(|_| !family.second_guidance_is_audio()),
                    audio_guidance: guidance_2.filter(|_| family.second_guidance_is_audio()),
                },
                conditioning: {
                    let mut c = Request::conditioning_from_inputs(
                        args.image.or(file.image).map(PathBuf::from),
                        args.last_image.or(file.last_image).map(PathBuf::from),
                        references,
                        args.control.or(file.control).map(PathBuf::from),
                    );
                    if let Some(draft) = args.draft_video.or(file.draft_video) {
                        c.push(fastvideo_core::request::Conditioning::DraftVideo(
                            PathBuf::from(draft),
                        ));
                    }
                    c
                },
            };
            // The flag wins; else the config file; else `cuda` for the
            // CUDA-only families and the build's default for Wan.
            let device = if args.device != DEFAULT_DEVICE {
                args.device
            } else if family.requires_cuda() {
                file.device.unwrap_or_else(|| "cuda".into())
            } else {
                file.device.unwrap_or(args.device)
            };
            let upscale = args.upscale.or(file.upscale).map(|factor| UpscaleOptions {
                factor,
                weights: args
                    .upscale_weights
                    .clone()
                    .or(file.upscale_weights.clone())
                    .map(PathBuf::from),
            });
            if let Some(u) = &upscale {
                if !(2..=4).contains(&u.factor) {
                    anyhow::bail!("--upscale {}: want 2, 3 or 4", u.factor);
                }
            }
            let options = AvGenerateOptions {
                model_id: args.model,
                weights: args.weights.map(PathBuf::from),
                output: args.output.or(file.output).map(PathBuf::from),
                device,
                save_mp4: args.save_mp4 || file.save_mp4.unwrap_or(false),
                family: FamilyOptions {
                    wan: WanOptions {
                        backend: args.backend.into(),
                        num_gpus: args.num_gpus,
                        tiny: args.tiny,
                        dtype: args.dtype.or(file.dtype),
                    },
                    ltx2: Ltx2Options {
                        text_weights: args.text_weights.clone().map(PathBuf::from),
                        dit: args.dit.map(PathBuf::from),
                        two_stage: args.two_stage || file.two_stage.unwrap_or(false),
                        diff_vae: args.diff_vae || file.diff_vae.unwrap_or(false),
                        refine_steps: args.refine_steps.or(file.refine_steps),
                        sol_stage2: args.sol_stage2 || file.sol_stage2.unwrap_or(false),
                        dense_stage2: args.dense_stage2 || file.dense_stage2.unwrap_or(false),
                        pisa_stage2: args.pisa_stage2 || file.pisa_stage2.unwrap_or(false),
                        ltx23_hq: args.ltx23_hq || file.ltx23_hq.unwrap_or(false),
                        in_place: args.in_place || file.in_place.unwrap_or(false),
                        dit_offload: args.dit_offload.clone(),
                        tae_weights: args
                            .tae_weights
                            .clone()
                            .or(file.tae_weights.clone())
                            .map(PathBuf::from),
                    },
                    h3: H3Options {
                        recipe: args.h3_recipe,
                        adapter: args.h3_adapter.map(PathBuf::from),
                        text_weights: args.text_weights.map(PathBuf::from),
                        dit_offload: args.dit_offload,
                        tae_weights: args.tae_weights.or(file.tae_weights).map(PathBuf::from),
                    },
                },
            };
            let mut pipeline = family.load(resolved.variant, &options)?;
            println!("{}", pipeline.describe(&request)?);
            match pipeline.generate(&request, Hooks::NONE) {
                Ok(out) => {
                    if let Some(path) = out.frame_paths.first() {
                        println!("wrote {} frames, first={path}", out.frame_paths.len());
                    }
                    if let Some(wav) = &out.wav {
                        println!("wav={wav}");
                    }
                    if let Some(mp4) = &out.mp4 {
                        println!("mp4={mp4}");
                    }
                    if let Some(u) = &upscale {
                        let timer = std::time::Instant::now();
                        let r = upscale_output(&out, u, options.weights.as_deref())?;
                        println!(
                            "upscaled x{} {} frames {}x{} -> {}x{} in {:.2}s ({}; {:.2}s with read/load/write), first={}{}",
                            r.factor,
                            r.frames,
                            r.in_width,
                            r.in_height,
                            r.out_width,
                            r.out_height,
                            r.upscale_s,
                            r.device,
                            timer.elapsed().as_secs_f64(),
                            r.frame_paths.first().map(String::as_str).unwrap_or("-"),
                            r.mp4.as_deref().map(|m| format!(" mp4={m}")).unwrap_or_default(),
                        );
                    }
                }
                Err(err) => {
                    eprintln!("{err}");
                    std::process::exit(2);
                }
            }
        }
        Commands::Bench(args) => {
            if !args.device.to_ascii_lowercase().starts_with("cuda") {
                eprintln!("bench is a Vast CUDA job; got --device {}", args.device);
                std::process::exit(2);
            }
            let output_path = args
                .output
                .clone()
                .or_else(|| Some("/workspace/fastvideo-bench".into()));
            let gen = VideoGenerator::from_pretrained(
                &args.model,
                LoadOptions {
                    backend: args.backend.into(),
                    weights_path: args.weights,
                    output_path,
                    device: args.device,
                    dtype: args.dtype,
                    height: args.height,
                    width: args.width,
                    num_frames: args.frames,
                    num_inference_steps: args.steps,
                    guidance_scale: args.guidance,
                    seed: args.seed,
                    image_path: args.image.clone(),
                    ..LoadOptions::default()
                },
            )?;
            println!("{}", gen.summary());
            if args.clip_only {
                let image = args
                    .image
                    .ok_or_else(|| anyhow::anyhow!("--clip-only needs --image <png|jpeg>"))?;
                match gen.bench_clip(&image) {
                    Ok(stats) => {
                        let json = serde_json::json!({
                            "clip_hidden": stats.hidden,
                            "clip_load_ms": stats.load_ms,
                            "clip_encode_ms": stats.encode_ms,
                            "image_encoder": stats.path,
                        });
                        println!("{json}");
                        write_sidecar(args.output.as_deref(), "clip.json", &json);
                    }
                    Err(err) => {
                        eprintln!("{err}");
                        std::process::exit(2);
                    }
                }
            } else {
                match gen.bench_video(&args.prompt) {
                    Ok((out, stats)) => {
                        let json = serde_json::json!({
                            "model": stats.model,
                            "backend": stats.backend,
                            "device": stats.device,
                            "dtype": stats.dtype,
                            "height": stats.height,
                            "width": stats.width,
                            "frames": stats.frames,
                            "steps": stats.steps,
                            "load_ms": stats.load_ms,
                            "generate_ms": stats.generate_ms,
                            "load_and_generate_ms": stats.load_and_generate_ms,
                            "frames_written": stats.frames_written,
                            "first_frame": out.frame_paths.first(),
                        });
                        println!("{json}");
                        eprintln!(
                            "bench load_ms={} generate_ms={} total_ms={}",
                            stats.load_ms, stats.generate_ms, stats.load_and_generate_ms
                        );
                        let sidecar_dir = args.output.clone().or_else(|| {
                            out.frame_paths.first().and_then(|p| {
                                Path::new(p)
                                    .parent()
                                    .map(|d| d.to_string_lossy().into_owned())
                            })
                        });
                        write_sidecar(sidecar_dir.as_deref(), "bench.json", &json);
                    }
                    Err(err) => {
                        eprintln!("{err}");
                        std::process::exit(2);
                    }
                }
            }
        }
        Commands::Schedule(args) => {
            let resolved = resolve(&args.model)?;
            if resolved.family.name() != wan::NAME {
                anyhow::bail!(
                    "schedule is Wan-only for now (got family={} preset={})",
                    resolved.family.name(),
                    resolved.preset()
                );
            }
            let gen = VideoGenerator::from_pretrained(&args.model, LoadOptions::default())?;
            println!("{}", gen.summary());
            match gen.definition.sampling {
                fastvideo_core::SamplingAlgorithm::Dmd
                | fastvideo_core::SamplingAlgorithm::CausalDmd => {
                    let steps = gen
                        .pipeline
                        .dmd_steps
                        .unwrap_or(&fastvideo_models::schedulers::FAST_WAN_1_3B_DMD_STEPS);
                    let sched = DmdSchedule::new(steps, 1000);
                    println!("dmd_timesteps={:?}", sched.train_timesteps);
                    println!("dmd_sigmas={:?}", sched.sigmas);
                }
                fastvideo_core::SamplingAlgorithm::Rcm => {
                    let sigma = gen
                        .pipeline
                        .rcm_sigma_max
                        .unwrap_or(fastvideo_models::schedulers::RCM_SIGMA_MAX_T2V);
                    let sched = RcmSchedule::new(gen.sampling.num_inference_steps as usize, sigma);
                    println!(
                        "rcm_sigma_max={sigma} init_noise_scale={:.6} n={}",
                        sched.init_noise_scale(),
                        sched.num_steps()
                    );
                    println!("rcm_sigmas={:?}", sched.sigmas);
                    println!("rcm_timesteps={:?}", sched.timesteps);
                }
                fastvideo_core::SamplingAlgorithm::UniPc => {
                    let mut sched =
                        FlowUniPCMultistepScheduler::new(1000, f64::from(gen.pipeline.flow_shift));
                    sched.set_timesteps(gen.sampling.num_inference_steps as usize);
                    println!(
                        "unipc_first_timestep={:.6} last={:.6} n={} first_sigma={:.6} i64_t0={}",
                        sched.inference_timesteps()[0],
                        sched.inference_timesteps().last().copied().unwrap_or(0.0),
                        sched.inference_timesteps().len(),
                        sched.inference_sigmas()[0],
                        sched.inference_timesteps_i64()[0]
                    );
                }
            }
        }
    }
    Ok(())
}
