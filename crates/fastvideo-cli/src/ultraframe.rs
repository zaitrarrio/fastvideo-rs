// SPDX-License-Identifier: AGPL-3.0-or-later
//! `fastvideo ultraframe …` (feature `dwd`): DWD UltraFrame
//! (`Relic-Studios/DWD-UltraFrame`) through `crates/fastvideo-dwd`, which is
//! AGPL-3.0-or-later; a binary built with this feature is covered by it.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use fastvideo_cudarc::h3::pipeline::{H3Pipeline, H3PipelineOptions};
use fastvideo_dwd::convert::{convert, HEAD_FILE, LORA_FILE};
use fastvideo_dwd::head::Frames;
use fastvideo_dwd::pipeline::{Job, UltraFrame};
use fastvideo_dwd::sampler::Mode;

#[derive(clap::Args)]
pub struct UltraframeArgs {
    #[command(subcommand)]
    command: UltraframeCommand,
}

#[allow(clippy::large_enum_variant)]
#[derive(clap::Subcommand)]
enum UltraframeCommand {
    /// The DWD head on the device against the host path (random weights at
    /// the release's refiner width): the gate before trusting `run`.
    Check {
        #[arg(long, default_value = "cuda")]
        device: String,
        #[arg(long, default_value_t = 2)]
        layers: usize,
        /// DiT token grid `T,H,W` (wider than one 16-row window once doubled).
        #[arg(long, default_value = "6,10,12")]
        grid: String,
        #[arg(long, default_value = "/tmp/dwd-check")]
        dir: PathBuf,
        /// Largest relative error accepted at any stage.
        #[arg(long, default_value_t = 3e-2)]
        tol: f32,
        /// Instead of the synthetic head: h3-rs's `H3_DWD_DUMP` directory,
        /// run through the real head (`--adapter`) and compared.
        #[arg(long)]
        dump: Option<PathBuf>,
        /// `DWD_Ultraframe.safetensors`, with `--dump`.
        #[arg(long)]
        adapter: Option<PathBuf>,
        /// The DiT's final-norm eps, with `--dump`.
        #[arg(long, default_value_t = 1e-6)]
        eps: f32,
    },
    /// Write the converted tree: `<out>/transformer/` (Diffusers names, the
    /// adapter's whole-tensor replacements applied, curve-form AdaLN),
    /// `<out>/dwd_lora.safetensors` and `<out>/dwd_head.safetensors`.
    Convert {
        /// ComfyUI's single-file MiniMax-H3 Ref2VA
        /// (`minimax_h3_ref2va_pruned_bf16.safetensors`, Comfy-Org/MiniMax-H3),
        /// the model the adapter was trained on.
        #[arg(long)]
        base: PathBuf,
        /// `DWD_Ultraframe.safetensors`.
        #[arg(long)]
        adapter: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// One two-stage clip (pi-Flow, the latent upscaler, the DWD head).
    Run {
        /// A tree `ultraframe convert` wrote.
        #[arg(long)]
        tree: PathBuf,
        /// The MiniMax-H3 download holding `tokenizer/`, `text_encoder/` and
        /// `audio_vae/` (and `vae/`, which the load opens).
        #[arg(long)]
        text_root: PathBuf,
        /// The latent upscaler (`h3_upscaler_lms_v0.1.safetensors`).
        #[arg(long)]
        upscaler: PathBuf,
        #[arg(long)]
        prompt: String,
        /// fast (2+1 steps), cinema (3+1), draft (1+1).
        #[arg(long, default_value = "fast")]
        mode: String,
        /// Stage-1 canvas WxH (the pack's portrait 2K preset: 768x1344).
        #[arg(long, default_value = "768x1344")]
        low: String,
        /// Output canvas WxH.
        #[arg(long, default_value = "1440x2560")]
        high: String,
        /// `17k + 5` frames.
        #[arg(long, default_value_t = 124)]
        frames: usize,
        #[arg(long, default_value_t = 1007)]
        seed: u64,
        /// The LoRA pairs' strength (the whole-tensor replacements always apply).
        #[arg(long, default_value_t = 1.0)]
        strength: f32,
        /// Where `video.y4m` and `audio.wav` go.
        #[arg(long, default_value = "out-ultraframe")]
        out: PathBuf,
        /// `cuda`, `cuda:N` (or `cpu`: the host twins, tiny models only).
        #[arg(long, default_value = "cuda")]
        device: String,
    },
}

fn canvas(s: &str) -> Result<(usize, usize)> {
    let (w, h) = s
        .split_once('x')
        .with_context(|| format!("canvas `{s}`: WxH"))?;
    Ok((w.parse()?, h.parse()?))
}

/// 8-bit 4:4:4 Y4M (BT.601 full range) of frames in `[0, 1]`.
fn write_y4m(path: &Path, f: &Frames, fps: usize) -> Result<()> {
    if f.c != 3 {
        bail!("{} channels, expected RGB", f.c);
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(
        out,
        "YUV4MPEG2 W{} H{} F{fps}:1 Ip A1:1 C444 XCOLORRANGE=FULL",
        f.w, f.h
    )?;
    let plane = f.h * f.w;
    let at = |c: usize, t: usize, i: usize| f.data[(c * f.f + t) * plane + i];
    let byte = |v: f32| (v * 255.0).round().clamp(0.0, 255.0) as u8;
    for t in 0..f.f {
        writeln!(out, "FRAME")?;
        let mut planes = vec![vec![0u8; plane]; 3];
        for i in 0..plane {
            let (r, g, b) = (at(0, t, i), at(1, t, i), at(2, t, i));
            let y = 0.299 * r + 0.587 * g + 0.114 * b;
            planes[0][i] = byte(y);
            planes[1][i] = byte((b - y) * 0.564 + 0.5);
            planes[2][i] = byte((r - y) * 0.713 + 0.5);
        }
        for p in &planes {
            out.write_all(p)?;
        }
    }
    out.flush()?;
    Ok(())
}

pub fn run(args: UltraframeArgs) -> Result<()> {
    match args.command {
        UltraframeCommand::Check {
            device,
            layers,
            grid,
            dir,
            tol,
            dump,
            adapter,
            eps,
        } => {
            if let Some(dump) = dump {
                let adapter = adapter.context("--dump needs --adapter")?;
                let stages = fastvideo_dwd::check::against_dump(&dump, &adapter, &device, eps)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                for s in &stages {
                    println!("{:<40} rel {:.3e}", s.name, s.rel);
                }
                return Ok(());
            }
            let g: Vec<usize> = grid
                .split(',')
                .map(|v| v.trim().parse::<usize>())
                .collect::<std::result::Result<_, _>>()
                .context("--grid T,H,W")?;
            let [t, h, w] = g[..] else {
                bail!("--grid takes T,H,W");
            };
            let stages = fastvideo_dwd::check::device_vs_host(&dir, &device, layers, (t, h, w), 7)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut worst = 0.0f32;
            for s in &stages {
                println!("{:<22} rel {:.3e}", s.name, s.rel);
                worst = worst.max(s.rel);
            }
            if worst.is_nan() || worst > tol {
                bail!("DWD head on {device}: worst stage {worst:.3e} > {tol:.1e}");
            }
            println!(
                "DWD head on {device} matches the host ({} stages, worst {worst:.3e})",
                stages.len()
            );
        }
        UltraframeCommand::Convert { base, adapter, out } => {
            let c = convert(&base, &adapter, &out).map_err(|e| anyhow::anyhow!("{e}"))?;
            println!(
                "{}: {} tensors ({} replaced by the adapter), adaln_rank {}; {} LoRA tensors in {}, {} head tensors in {}",
                c.transformer.display(),
                c.tensors,
                c.replaced,
                c.adaln_rank,
                c.lora_tensors,
                c.lora.display(),
                c.head_tensors,
                c.head.display()
            );
        }
        UltraframeCommand::Run {
            tree,
            text_root,
            upscaler,
            prompt,
            mode,
            low,
            high,
            frames,
            seed,
            strength,
            out,
            device,
        } => {
            // Without a global device the load takes the host path and holds
            // the whole DiT in host memory.
            fastvideo_cudarc::resolve_device(&device)
                .map_err(|e| anyhow::anyhow!("--device {device}: {e}"))?;
            let mode = Mode::by_name(&mode).map_err(|e| anyhow::anyhow!("{e}"))?;
            let options = H3PipelineOptions {
                dense: true,
                // The converted tree has no `fastvideo_inference.json`, and
                // without a recipe the load takes the V2 contract (VSA 0.8),
                // which asks for `to_gate_compress`: the Ref2VA base is the
                // dense base (no gate, no CFG), with the mode's forwards.
                recipe: Some(format!("base-{}step", mode.steps)),
                text_root: Some(text_root),
                schedule: Some(mode.joint_schedule().map_err(|e| anyhow::anyhow!("{e}"))?),
                lora: Some(tree.join(LORA_FILE)),
                adapter_strength: Some(strength),
                ..H3PipelineOptions::default()
            };
            let t0 = std::time::Instant::now();
            let pipe = H3Pipeline::load(&tree, options).map_err(|e| anyhow::anyhow!("{e}"))?;
            let uf = UltraFrame::new(
                pipe,
                &tree.join("transformer"),
                &tree.join(HEAD_FILE),
                &upscaler,
                mode,
            )
            .map_err(|e| anyhow::anyhow!("{e}"))?;
            eprintln!("ultraframe: loaded in {:.1} s", t0.elapsed().as_secs_f64());
            let job = Job {
                prompt,
                low: canvas(&low)?,
                high: canvas(&high)?,
                frames,
                seed,
            };
            let clip = uf.run(&job).map_err(|e| anyhow::anyhow!("{e}"))?;
            std::fs::create_dir_all(&out)?;
            write_y4m(&out.join("video.y4m"), &clip.frames, 24)?;
            if let Some(v) = &clip.vae_frames {
                write_y4m(&out.join("vae.y4m"), v, 24)?;
            }
            fastvideo_cudarc::wan::pipeline::write_wav(
                &out.join("audio.wav"),
                &clip.audio,
                2,
                clip.sample_rate,
            )
            .map_err(|e| anyhow::anyhow!("{e}"))?;
            let t = &clip.timings;
            println!(
                "{}: {} frames {}x{}; text {:.1} s, stage 1 {:.1} s, upscale {:.1} s, stage 2 {:.1} s, head {:.1} s, audio {:.1} s",
                out.display(),
                clip.frames.f,
                clip.frames.w,
                clip.frames.h,
                t.text_s,
                t.stage1_s,
                t.upscale_s,
                t.stage2_s,
                t.head_s,
                t.audio_s
            );
        }
    }
    Ok(())
}
