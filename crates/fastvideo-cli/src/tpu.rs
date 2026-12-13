//! `fastvideo tpu …`: the Google TPU runtime (docs/adr/0025-tpu-runtime.md).

use anyhow::{bail, Context, Result};
use fastvideo_models::wan::{tokenize_prompt, WanVideoArchConfig};
use fastvideo_models::DmdSchedule;
use fastvideo_tpu::pjrt::{default_plugin_path, Client, Plugin};
use fastvideo_tpu::shlo::{Elem, Precision};
use fastvideo_tpu::umt5::{self, Umt5Program, Umt5Tpu};
use fastvideo_tpu::wan::{self, WanDitTpu};
use fastvideo_tpu::wan_dit::DitProgram;
use fastvideo_tpu::wan_vae::{self, VaeArch, WanVaeTpu};
use std::path::{Path, PathBuf};

#[derive(clap::Args)]
pub struct TpuArgs {
    #[command(subcommand)]
    command: TpuCommand,
}

// Parsed once per process: the size difference between variants is moot.
#[allow(clippy::large_enum_variant)]
#[derive(clap::Subcommand)]
enum TpuCommand {
    /// Load the PJRT plugin and list its devices.
    Info(PluginArgs),
    /// Compile and run the op checks on the first device (no weights).
    Selftest(PluginArgs),
    /// Write the op checks as run directories for scripts/tpu/run_stablehlo.py.
    ExportSelftest {
        #[arg(long)]
        out: PathBuf,
    },
    /// Write the Wan DiT program (MLIR text only, no weights) for a preset
    /// and video size: to inspect it or to compile-check it at full size.
    EmitWanDit {
        /// `wan_t2v_1_3b` (also FastWan 1.3B) or `wan_t2v_14b`.
        #[arg(long, default_value = "wan_t2v_1_3b")]
        preset: String,
        #[arg(long, default_value_t = 81)]
        frames: usize,
        #[arg(long, default_value_t = 480)]
        height: usize,
        #[arg(long, default_value_t = 832)]
        width: usize,
        #[arg(long, default_value = "bf16")]
        weights_dtype: String,
        #[arg(long, default_value_t = 1024)]
        attn_chunk: usize,
        #[arg(long)]
        out: PathBuf,
    },
    /// Write one Wan DiT forward (program + every argument) as a run
    /// directory, for scripts/tpu/run_stablehlo.py or a parity check.
    ExportWanDit(WanDitArgs),
    /// Run one Wan DiT forward on the device; writes the velocity.
    WanDit {
        #[command(flatten)]
        plugin: PluginArgs,
        #[command(flatten)]
        dit: WanDitArgs,
    },
    /// Write the UMT5-XXL program (MLIR text only, no weights): to inspect
    /// it or to compile-check it at full size.
    EmitUmt5 {
        #[arg(long, default_value_t = 512)]
        seq: usize,
        #[arg(long, default_value = "bf16")]
        weights_dtype: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Write one UMT5 encode (program + every argument) as a run directory,
    /// for scripts/tpu/run_stablehlo.py or a parity check.
    ExportUmt5 {
        #[command(flatten)]
        enc: Umt5Args,
        /// Output run directory.
        #[arg(long)]
        out: PathBuf,
    },
    /// Encode a prompt with UMT5 on the device; writes the prompt's rows
    /// `[len, d_model]` (dump format), the `--text` input of `wan-dit` /
    /// `wan-denoise`.
    Umt5 {
        #[command(flatten)]
        plugin: PluginArgs,
        #[command(flatten)]
        enc: Umt5Args,
        /// Output prefix.
        #[arg(long)]
        out: PathBuf,
    },
    /// FastWan DMD (timesteps 1000 / 757 / 522) on the device, from a prompt
    /// (UMT5 on the device too) or precomputed UMT5 embeddings; writes the
    /// final latents.
    WanDenoise {
        #[command(flatten)]
        plugin: PluginArgs,
        #[command(flatten)]
        model: ModelArgs,
        /// UMT5 embeddings `[n, 4096]` in the dump format (`<prefix>.f32` +
        /// `<prefix>.shape`), e.g. a `FASTVIDEO_DUMP_DIR` `text_hidden`.
        #[arg(long, conflicts_with = "prompt", required_unless_present = "prompt")]
        text: Option<PathBuf>,
        /// Prompt, encoded on the device by the model root's `text_encoder/`
        /// with its `tokenizer/tokenizer.json` (see `--text-encoder`,
        /// `--tokenizer`).
        #[arg(long)]
        prompt: Option<String>,
        /// UMT5 `text_encoder/` (default: next to the transformer).
        #[arg(long)]
        text_encoder: Option<PathBuf>,
        /// `tokenizer.json` (default: the model root's `tokenizer/`).
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// UMT5 linear weight type on the device.
        #[arg(long, default_value = "bf16")]
        text_weights_dtype: String,
        #[arg(long, default_value_t = 1024)]
        seed: u64,
        /// Video frames (4k + 1).
        #[arg(long, default_value_t = 81)]
        frames: usize,
        #[arg(long, default_value_t = 480)]
        height: usize,
        #[arg(long, default_value_t = 832)]
        width: usize,
        /// DMD timesteps (default FastWan 1.3B's).
        #[arg(long, value_delimiter = ',')]
        dmd_steps: Option<Vec<i32>>,
        /// Output prefix (dump format, `[16, F, H, W]`).
        #[arg(long)]
        out: PathBuf,
        #[command(flatten)]
        video: VideoArgs,
    },
    /// Write the Wan VAE decoder's two chunk programs and their weights as a
    /// run directory (scripts/tpu/check_wan_vae.py).
    ExportWanVae {
        #[command(flatten)]
        vae: VaeArgs,
        /// Latent grid height / width (pixels / 8).
        #[arg(long)]
        latent_h: usize,
        #[arg(long)]
        latent_w: usize,
        #[arg(long)]
        out: PathBuf,
    },
    /// Decode latents `[16, F, h, w]` with the Wan VAE on the device; writes
    /// the frames `[3, T, H, W]` in [-1, 1] (dump format) and, with
    /// `--video`, an mp4.
    WanVae {
        #[command(flatten)]
        plugin: PluginArgs,
        #[command(flatten)]
        vae: VaeArgs,
        /// Latents (dump format prefix), e.g. `wan-denoise --out`.
        #[arg(long)]
        latents: PathBuf,
        /// Frames output prefix (dump format); omit to write only `--video`.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Encode an mp4 (ffmpeg, libx264) at this path.
        #[arg(long)]
        video: Option<PathBuf>,
        #[arg(long, default_value_t = 16)]
        fps: u32,
        #[arg(long, default_value = "ffmpeg")]
        ffmpeg: String,
    },
}

#[derive(clap::Args)]
struct VaeArgs {
    /// Diffusers `vae/` directory (config.json + safetensors), or the model
    /// root that contains it.
    #[arg(long)]
    vae: PathBuf,
    /// Convolution kernel type on the device (activations stay f32).
    #[arg(long, default_value = "bf16")]
    vae_dtype: String,
}

impl VaeArgs {
    fn dir(&self) -> PathBuf {
        let sub = self.vae.join("vae");
        if sub.join("config.json").is_file() {
            sub
        } else {
            self.vae.clone()
        }
    }

    fn elem(&self) -> Result<Elem> {
        Ok(match self.vae_dtype.as_str() {
            "f32" => Elem::F32,
            "bf16" => Elem::Bf16,
            o => bail!("--vae-dtype {o}: want f32 or bf16"),
        })
    }

    fn load(&self) -> Result<(VaeArch, Vec<wan::HostArray>)> {
        let dir = self.dir();
        let arch = wan_vae::arch_from_dir(&dir)?;
        let w = wan_vae::load_weights(&dir, &arch, self.elem()?)?;
        Ok((arch, w))
    }
}

/// `wan-denoise`'s optional decode: the VAE on the device after the DiT.
#[derive(clap::Args)]
struct VideoArgs {
    /// Decode the latents on the device and encode an mp4 at this path
    /// (the VAE from `--vae`, default the model root's `vae/`).
    #[arg(long)]
    video: Option<PathBuf>,
    /// Diffusers `vae/` directory (default: next to the transformer).
    #[arg(long)]
    vae: Option<PathBuf>,
    #[arg(long, default_value = "bf16")]
    vae_dtype: String,
    #[arg(long, default_value_t = 16)]
    fps: u32,
    #[arg(long, default_value = "ffmpeg")]
    ffmpeg: String,
}

#[derive(clap::Args)]
struct PluginArgs {
    /// PJRT plugin (default: FASTVIDEO_PJRT_PLUGIN, TPU_LIBRARY_PATH, then
    /// the `libtpu` pip package's libtpu.so).
    #[arg(long)]
    plugin: Option<PathBuf>,
}

impl PluginArgs {
    fn client(&self) -> Result<(Plugin, Client)> {
        let path = match &self.plugin {
            Some(p) => p.clone(),
            None => default_plugin_path().context(
                "no PJRT plugin found: pip install libtpu, or set FASTVIDEO_PJRT_PLUGIN / \
                 TPU_LIBRARY_PATH / --plugin",
            )?,
        };
        let plugin = Plugin::load(&path)?;
        let (maj, min) = plugin.api_version();
        println!("plugin={} pjrt_c_api={maj}.{min}", plugin.path());
        let client = plugin.client()?;
        Ok((plugin, client))
    }
}

#[derive(clap::Args)]
struct Umt5Args {
    /// UMT5 `text_encoder/` directory (config.json + safetensors).
    #[arg(long)]
    text_encoder: PathBuf,
    /// Token ids, whitespace-separated in a text file (instead of a prompt).
    #[arg(long, conflicts_with = "prompt", required_unless_present = "prompt")]
    ids: Option<PathBuf>,
    #[arg(long)]
    prompt: Option<String>,
    /// `tokenizer.json` for `--prompt` (default: `<text_encoder>/../tokenizer/`).
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    /// Sequence length of the program (Wan: 512).
    #[arg(long, default_value_t = 512)]
    seq: usize,
    #[arg(long, default_value = "bf16")]
    weights_dtype: String,
    /// Matmul precision: `default` or `highest` (default: highest for f32).
    #[arg(long)]
    precision: Option<String>,
}

impl Umt5Args {
    fn program(&self) -> Result<Umt5Program> {
        umt5_program(
            &self.text_encoder,
            self.seq,
            &self.weights_dtype,
            self.precision.as_deref(),
        )
    }

    fn ids(&self) -> Result<Vec<u32>> {
        if let Some(p) = &self.ids {
            let t = std::fs::read_to_string(p).with_context(|| p.display().to_string())?;
            let ids = t
                .split_whitespace()
                .map(|w| {
                    w.parse::<u32>()
                        .with_context(|| format!("{}: {w:?}", p.display()))
                })
                .collect::<Result<Vec<_>>>()?;
            if ids.is_empty() || ids.len() > self.seq {
                bail!("{} ids for a {}-token encoder", ids.len(), self.seq);
            }
            return Ok(ids);
        }
        let prompt = self.prompt.as_deref().unwrap_or_default();
        let tok = match &self.tokenizer {
            Some(t) => t.clone(),
            None => default_tokenizer(&self.text_encoder),
        };
        prompt_ids(&tok, prompt, self.seq)
    }
}

fn umt5_program(
    dir: &Path,
    seq: usize,
    weights_dtype: &str,
    precision: Option<&str>,
) -> Result<Umt5Program> {
    let cfg = dir.join("config.json");
    let text = std::fs::read_to_string(&cfg).with_context(|| cfg.display().to_string())?;
    let mut p = Umt5Program::reference(umt5::config_from_json(&text)?, seq);
    p.weight_elem = match weights_dtype {
        "f32" => Elem::F32,
        "bf16" => Elem::Bf16,
        o => bail!("--weights-dtype {o}: want f32 or bf16"),
    };
    p.precision = match precision {
        Some("highest") => Precision::Highest,
        Some("default") => Precision::Default,
        None if p.weight_elem == Elem::F32 => Precision::Highest,
        None => Precision::Default,
        Some(o) => bail!("--precision {o}: want default or highest"),
    };
    p.validate().map_err(anyhow::Error::msg)?;
    Ok(p)
}

/// `<text_encoder>/../tokenizer/tokenizer.json` (the Diffusers layout).
fn default_tokenizer(text_encoder: &Path) -> PathBuf {
    text_encoder
        .parent()
        .unwrap_or(Path::new("."))
        .join("tokenizer")
        .join("tokenizer.json")
}

fn prompt_ids(tokenizer: &Path, prompt: &str, seq: usize) -> Result<Vec<u32>> {
    let path = tokenizer.to_str().context("tokenizer path is not UTF-8")?;
    let (ids, _len) = tokenize_prompt(path, prompt, seq).map_err(anyhow::Error::msg)?;
    if ids.is_empty() {
        bail!("the prompt tokenized to nothing");
    }
    Ok(ids)
}

#[derive(clap::Args)]
struct ModelArgs {
    /// Diffusers `transformer/` directory (config.json + safetensors), or the
    /// model root that contains it.
    #[arg(long)]
    transformer: PathBuf,
    /// Linear weight type on the device.
    #[arg(long, default_value = "bf16")]
    weights_dtype: String,
    /// Matmul precision: `default` (TPU bf16 passes) or `highest`.
    #[arg(long)]
    precision: Option<String>,
    /// Query rows per attention chunk.
    #[arg(long, default_value_t = 1024)]
    attn_chunk: usize,
    /// Self-attention through this flash-attention kernel (TPU only; from
    /// scripts/tpu/make_flash_attention.py for the padded shapes the error
    /// names) instead of the chunk loop.
    #[arg(long)]
    attn_kernel: Option<PathBuf>,
    /// Text rows the program takes (Wan: 512).
    #[arg(long)]
    text_len: Option<usize>,
}

impl ModelArgs {
    fn dir(&self) -> PathBuf {
        let sub = self.transformer.join("transformer");
        if sub.join("config.json").is_file() {
            sub
        } else {
            self.transformer.clone()
        }
    }

    fn program(&self, frames: usize, height: usize, width: usize) -> Result<DitProgram> {
        let cfg = self.dir().join("config.json");
        let text = std::fs::read_to_string(&cfg).with_context(|| cfg.display().to_string())?;
        let arch: WanVideoArchConfig = wan::arch_from_config_json(&text)?;
        let mut p = DitProgram::reference(arch, frames, height, width);
        if let Some(n) = self.text_len {
            p.text_len = n;
        }
        p.weight_elem = match self.weights_dtype.as_str() {
            "f32" => Elem::F32,
            "bf16" => Elem::Bf16,
            o => bail!("--weights-dtype {o}: want f32 or bf16"),
        };
        p.precision = match self.precision.as_deref() {
            Some("highest") => Precision::Highest,
            Some("default") => Precision::Default,
            None if p.weight_elem == Elem::F32 => Precision::Highest,
            None => Precision::Default,
            Some(o) => bail!("--precision {o}: want default or highest"),
        };
        p.attn_chunk = self.attn_chunk;
        if let Some(path) = &self.attn_kernel {
            let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
            let (sp, dp) = fastvideo_tpu::wan_dit::FlashKernel::padded(
                p.tokens().map_err(anyhow::Error::msg)?,
                p.arch.attention_head_dim,
            );
            p.flash = Some(
                fastvideo_tpu::wan_dit::FlashKernel::from_text(
                    text,
                    p.arch.num_attention_heads,
                    sp,
                    dp,
                )
                .map_err(anyhow::Error::msg)?,
            );
        }
        p.validate().map_err(anyhow::Error::msg)?;
        Ok(p)
    }
}

#[derive(clap::Args)]
struct WanDitArgs {
    #[command(flatten)]
    model: ModelArgs,
    /// Latent `[C, F, H, W]` (dump format prefix).
    #[arg(long)]
    latent: PathBuf,
    /// Timestep (0–1000).
    #[arg(long)]
    t: f32,
    /// UMT5 embeddings `[n, text_dim]` (dump format prefix).
    #[arg(long)]
    text: PathBuf,
    /// Output: a run directory (export-wan-dit) or a dump prefix (wan-dit).
    #[arg(long)]
    out: PathBuf,
}

impl WanDitArgs {
    fn load(&self) -> Result<(DitProgram, Vec<f32>, Vec<f32>)> {
        let (ls, latent) = fastvideo_tpu::io::read_f32(&self.latent)
            .with_context(|| self.latent.display().to_string())?;
        let ls: Vec<usize> = match ls.as_slice() {
            [1, rest @ ..] if rest.len() == 4 => rest.to_vec(),
            s if s.len() == 4 => s.to_vec(),
            s => bail!("latent shape {s:?}: want [C, F, H, W]"),
        };
        let p = self.model.program(ls[1], ls[2], ls[3])?;
        if ls[0] != p.arch.in_channels {
            bail!(
                "latent has {} channels, the model takes {}",
                ls[0],
                p.arch.in_channels
            );
        }
        let (ts, text) = fastvideo_tpu::io::read_f32(&self.text)
            .with_context(|| self.text.display().to_string())?;
        let text = wan::pad_text(&ts, &text, &p)?;
        Ok((p, latent, text))
    }
}

fn print_devices(client: &Client) -> Result<()> {
    println!(
        "platform={} version={}",
        client.platform_name()?,
        client.platform_version()?
    );
    for d in client.devices()? {
        println!("device id={} kind={} {}", d.id, d.kind, d.debug);
    }
    Ok(())
}

/// Wan 2.1 VAE: 4× in time (first frame alone), 8× in space; the DiT's 2×2
/// patches need multiples of 16 pixels.
fn latent_grid(frames: usize, height: usize, width: usize) -> Result<(usize, usize, usize)> {
    if frames == 0
        || !(frames - 1).is_multiple_of(4)
        || !height.is_multiple_of(16)
        || !width.is_multiple_of(16)
    {
        bail!("{frames}x{height}x{width}: frames must be 4k + 1, height / width multiples of 16");
    }
    Ok(((frames - 1) / 4 + 1, height / 8, width / 8))
}

fn write_out(prefix: &Path, shape: &[usize], data: &[f32]) -> Result<()> {
    fastvideo_tpu::io::write_f32(prefix, shape, data).with_context(|| prefix.display().to_string())
}

pub fn run(args: TpuArgs) -> Result<()> {
    match args.command {
        TpuCommand::Info(p) => {
            let (_plugin, client) = p.client()?;
            print_devices(&client)?;
        }
        TpuCommand::Selftest(p) => {
            let (_plugin, client) = p.client()?;
            print_devices(&client)?;
            let results = fastvideo_tpu::selftest::run(&client)?;
            let mut failed = 0;
            for r in &results {
                let ok = r.passed();
                failed += usize::from(!ok);
                println!(
                    "{} {} max_abs={:.3e} tol={:.1e}",
                    if ok { "PASS" } else { "FAIL" },
                    r.name,
                    r.max_abs,
                    r.tol
                );
            }
            println!("{}/{} passed", results.len() - failed, results.len());
            if failed > 0 {
                bail!("{failed} TPU op checks failed");
            }
        }
        TpuCommand::ExportSelftest { out } => {
            for (i, (name, mlir, inputs, want, tol)) in
                fastvideo_tpu::selftest::cases().into_iter().enumerate()
            {
                let dir = out.join(format!("case{i}"));
                std::fs::create_dir_all(dir.join("args"))?;
                std::fs::write(dir.join("program.mlir"), mlir)?;
                std::fs::write(
                    dir.join("compile_options.hex"),
                    fastvideo_tpu::compile_options::single_device_hex(),
                )?;
                let mut list = Vec::new();
                for (j, (v, d)) in inputs.iter().enumerate() {
                    let dims: Vec<usize> = d.iter().map(|&x| x as usize).collect();
                    write_out(&dir.join("args").join(format!("{j:04}")), &dims, v)?;
                    list.push(serde_json::json!({
                        "file": format!("args/{j:04}"), "name": format!("in{j}"),
                        "dims": dims, "dtype": "f32"
                    }));
                }
                write_out(&dir.join("expected"), &[want.len()], &want)?;
                let meta = serde_json::json!({
                    "name": name, "tol": tol, "program": "program.mlir", "args": list,
                    "outputs": [{"name": "out", "dims": [want.len()]}],
                });
                std::fs::write(dir.join("args.json"), serde_json::to_string_pretty(&meta)?)?;
                println!("{} {}", dir.display(), name);
            }
        }
        TpuCommand::EmitWanDit {
            preset,
            frames,
            height,
            width,
            weights_dtype,
            attn_chunk,
            out,
        } => {
            let arch = match preset.as_str() {
                "wan_t2v_1_3b" => WanVideoArchConfig::wan_t2v_1_3b(),
                "wan_t2v_14b" => WanVideoArchConfig::wan_t2v_14b(),
                o => bail!("--preset {o}: want wan_t2v_1_3b or wan_t2v_14b"),
            };
            let (lf, lh, lw) = latent_grid(frames, height, width)?;
            let mut p = DitProgram::reference(arch, lf, lh, lw);
            p.attn_chunk = attn_chunk;
            if weights_dtype == "bf16" {
                p.weight_elem = Elem::Bf16;
                p.precision = Precision::Default;
            } else if weights_dtype != "f32" {
                bail!("--weights-dtype {weights_dtype}: want f32 or bf16");
            }
            let text = fastvideo_tpu::wan_dit::build(&p).map_err(anyhow::Error::msg)?;
            std::fs::write(&out, &text).with_context(|| out.display().to_string())?;
            println!(
                "wrote {} ({} bytes, latent {lf}x{lh}x{lw}, {} tokens)",
                out.display(),
                text.len(),
                p.tokens().map_err(anyhow::Error::msg)?
            );
        }
        TpuCommand::ExportWanDit(a) => {
            let (p, latent, text) = a.load()?;
            let mut args = wan::data_args(&p, &latent, a.t, text)?;
            args.extend(wan::load_weights(&a.model.dir(), &p)?);
            wan::export(&a.out, &p, &args)?;
            println!(
                "wrote {} ({} arguments, {} tokens)",
                a.out.display(),
                args.len(),
                p.tokens().map_err(anyhow::Error::msg)?
            );
        }
        TpuCommand::WanDit { plugin, dit } => {
            let (_plugin, client) = plugin.client()?;
            let (p, latent, text) = dit.load()?;
            let weights = wan::load_weights(&dit.model.dir(), &p)?;
            let out_dims = p.output_dims();
            let mut m = WanDitTpu::new(&client, p, &weights)?;
            drop(weights);
            println!(
                "compiled in {:.1} s on device {}",
                m.compile_s,
                m.device().kind
            );
            m.set_text(&text)?;
            let t0 = std::time::Instant::now();
            let v = m.forward(&latent, dit.t)?;
            println!("forward {:.3} s", t0.elapsed().as_secs_f64());
            write_out(&dit.out, &out_dims, &v)?;
        }
        TpuCommand::EmitUmt5 {
            seq,
            weights_dtype,
            out,
        } => {
            let mut p = Umt5Program::reference(fastvideo_models::wan::Umt5Config::xxl(), seq);
            if weights_dtype == "bf16" {
                p.weight_elem = Elem::Bf16;
                p.precision = Precision::Default;
            } else if weights_dtype != "f32" {
                bail!("--weights-dtype {weights_dtype}: want f32 or bf16");
            }
            let text = umt5::build(&p).map_err(anyhow::Error::msg)?;
            std::fs::write(&out, &text).with_context(|| out.display().to_string())?;
            println!(
                "wrote {} ({} bytes, {seq} tokens)",
                out.display(),
                text.len()
            );
        }
        TpuCommand::ExportUmt5 { enc, out } => {
            let p = enc.program()?;
            let ids = enc.ids()?;
            let st = fastvideo_tpu::weights::SafetensorsDir::open(&enc.text_encoder)?;
            let hidden = umt5::embed(&st, &p.cfg, &ids, p.seq)?;
            drop(st);
            let mut args = umt5::data_args(&p, hidden, ids.len());
            args.extend(umt5::load_weights(&enc.text_encoder, &p)?);
            let mlir = umt5::build(&p).map_err(anyhow::Error::msg)?;
            let dims = [p.seq, p.cfg.d_model];
            wan::export_program(&out, &mlir, &[("hidden", &dims)], &args)?;
            std::fs::write(out.join("len.txt"), ids.len().to_string())?;
            println!(
                "wrote {} ({} arguments, {} of {} tokens)",
                out.display(),
                args.len(),
                ids.len(),
                p.seq
            );
        }
        TpuCommand::Umt5 { plugin, enc, out } => {
            let (_plugin, client) = plugin.client()?;
            let p = enc.program()?;
            let ids = enc.ids()?;
            let d = p.cfg.d_model;
            let m = Umt5Tpu::new(&client, p, &enc.text_encoder)?;
            println!(
                "compiled in {:.1} s on device {}",
                m.compile_s,
                m.device().kind
            );
            let t0 = std::time::Instant::now();
            let h = m.encode(&ids)?;
            println!(
                "encode {:.3} s ({} tokens)",
                t0.elapsed().as_secs_f64(),
                ids.len()
            );
            write_out(&out, &[ids.len(), d], &h[..ids.len() * d])?;
        }
        TpuCommand::WanDenoise {
            plugin,
            model,
            text,
            prompt,
            text_encoder,
            tokenizer,
            text_weights_dtype,
            seed,
            frames,
            height,
            width,
            dmd_steps,
            out,
            video,
        } => {
            let (lf, lh, lw) = latent_grid(frames, height, width)?;
            let p = model.program(lf, lh, lw)?;
            let (_plugin, client) = plugin.client()?;
            let text = match (&text, &prompt) {
                (Some(text), _) => {
                    let (ts, tv) = fastvideo_tpu::io::read_f32(text)
                        .with_context(|| text.display().to_string())?;
                    wan::pad_text(&ts, &tv, &p)?
                }
                (None, Some(prompt)) => {
                    let root = model.dir();
                    let root = root.parent().unwrap_or(Path::new("."));
                    let te = text_encoder
                        .clone()
                        .unwrap_or_else(|| root.join("text_encoder"));
                    let tok = tokenizer
                        .clone()
                        .unwrap_or_else(|| root.join("tokenizer").join("tokenizer.json"));
                    let ids = prompt_ids(&tok, prompt, p.text_len)?;
                    let up = umt5_program(&te, p.text_len, &text_weights_dtype, None)?;
                    if up.cfg.d_model != p.arch.text_dim {
                        bail!(
                            "text encoder width {} != the DiT's text_dim {}",
                            up.cfg.d_model,
                            p.arch.text_dim
                        );
                    }
                    // The encoder's buffers are freed before the DiT's upload.
                    let enc = Umt5Tpu::new(&client, up, &te)?;
                    let t0 = std::time::Instant::now();
                    let h = enc.encode(&ids)?;
                    println!(
                        "umt5: compiled in {:.1} s, encode {:.3} s ({} tokens)",
                        enc.compile_s,
                        t0.elapsed().as_secs_f64(),
                        ids.len()
                    );
                    h
                }
                (None, None) => bail!("--text or --prompt"),
            };
            let weights = wan::load_weights(&model.dir(), &p)?;
            let dims = p.latent_dims();
            let mut m = WanDitTpu::new(&client, p, &weights)?;
            drop(weights);
            println!(
                "compiled in {:.1} s on device {}",
                m.compile_s,
                m.device().kind
            );
            m.set_text(&text)?;
            let sched = match dmd_steps {
                Some(s) => DmdSchedule::new(&s, 1000),
                None => DmdSchedule::fast_wan_1_3b(),
            };
            let latents = wan::initial_latents(seed, dims.iter().product());
            let t0 = std::time::Instant::now();
            let mut last = t0;
            let z = wan::dmd_denoise(
                &sched,
                seed,
                latents,
                |x, t| m.forward(x, t),
                |i, t, _| {
                    let now = std::time::Instant::now();
                    println!(
                        "dmd step {}/{} t={t:.0} {:.3} s",
                        i + 1,
                        sched.num_steps(),
                        (now - last).as_secs_f64()
                    );
                    last = now;
                },
            )?;
            println!("denoise {:.3} s", t0.elapsed().as_secs_f64());
            write_out(&out, &dims, &z)?;
            if let Some(path) = &video.video {
                // The DiT's buffers are freed before the VAE's upload.
                drop(m);
                let root = model.dir();
                let root = root.parent().unwrap_or(Path::new(".")).to_path_buf();
                let va = VaeArgs {
                    vae: video.vae.clone().unwrap_or_else(|| root.join("vae")),
                    vae_dtype: video.vae_dtype.clone(),
                };
                let (arch, weights) = va.load()?;
                let frames = decode_on_device(&client, arch, &weights, &z, dims)?;
                drop(weights);
                let [_, t, h, w] = frames.1;
                encode_mp4(&video.ffmpeg, path, &frames.0, t, h, w, video.fps)?;
            }
        }
        TpuCommand::ExportWanVae {
            vae,
            latent_h,
            latent_w,
            out,
        } => {
            let (arch, weights) = vae.load()?;
            wan_vae::export(&out, &arch, latent_h, latent_w, &weights)?;
            println!("wrote {} ({} weights)", out.display(), weights.len());
        }
        TpuCommand::WanVae {
            plugin,
            vae,
            latents,
            out,
            video,
            fps,
            ffmpeg,
        } => {
            let (zs, z) = fastvideo_tpu::io::read_f32(&latents)
                .with_context(|| latents.display().to_string())?;
            let dims: [usize; 4] = match zs.as_slice() {
                [1, c, f, h, w] | [c, f, h, w] => [*c, *f, *h, *w],
                s => bail!("latents shape {s:?}: want [C, F, H, W]"),
            };
            let (arch, weights) = vae.load()?;
            let (_plugin, client) = plugin.client()?;
            let (frames, fd) = decode_on_device(&client, arch, &weights, &z, dims)?;
            drop(weights);
            if let Some(o) = &out {
                write_out(o, &fd, &frames)?;
            }
            if let Some(v) = &video {
                encode_mp4(&ffmpeg, v, &frames, fd[1], fd[2], fd[3], fps)?;
            }
            if out.is_none() && video.is_none() {
                bail!("--out or --video");
            }
        }
    }
    Ok(())
}

/// Decode `z` `[C, F, h, w]` on the client's first device; returns the
/// frames `[3, T, H, W]` and their dims.
fn decode_on_device(
    client: &Client,
    arch: VaeArch,
    weights: &[wan::HostArray],
    z: &[f32],
    dims: [usize; 4],
) -> Result<(Vec<f32>, [usize; 4])> {
    let [c, f, h, w] = dims;
    if c != arch.z_dim {
        bail!("latents have {c} channels, the VAE takes {}", arch.z_dim);
    }
    let m = WanVaeTpu::new(client, arch, h, w, weights)?;
    println!(
        "vae: compiled in {:.1} s on device {}",
        m.compile_s,
        m.device().kind
    );
    let t0 = std::time::Instant::now();
    let frames = m.decode(z, f, |i, s| {
        if i < 2 || i + 1 == f {
            println!("vae chunk {}/{f} {s:.3} s", i + 1);
        }
    })?;
    println!("vae decode {:.3} s", t0.elapsed().as_secs_f64());
    let [_, _, oh, ow] = m.first.output_dims();
    let t = m.first.arch.output_frames(f);
    Ok((frames, [3, t, oh, ow]))
}

/// Frames `[3, T, H, W]` in [-1, 1] to an H.264 mp4 through ffmpeg.
fn encode_mp4(
    ffmpeg: &str,
    path: &Path,
    frames: &[f32],
    t: usize,
    h: usize,
    w: usize,
    fps: u32,
) -> Result<()> {
    use std::io::Write as _;
    use std::process::{Command, Stdio};
    let mut child = Command::new(ffmpeg)
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
        ])
        .args(["-s", &format!("{w}x{h}"), "-r", &fps.to_string(), "-i", "-"])
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18"])
        .arg(path)
        .stdin(Stdio::piped())
        .spawn()
        .with_context(|| format!("starting {ffmpeg} (set --ffmpeg)"))?;
    {
        let mut stdin = child.stdin.take().context("ffmpeg stdin")?;
        for f in wan_vae::to_rgb8(frames, t, h, w) {
            stdin.write_all(&f)?;
        }
    }
    let st = child.wait()?;
    if !st.success() {
        bail!("{ffmpeg} exited with {st}");
    }
    println!("wrote {} ({t} frames {w}x{h} at {fps} fps)", path.display());
    Ok(())
}
