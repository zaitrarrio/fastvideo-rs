//! FastWan text-to-video on one TPU, every model resident: UMT5 encodes the
//! prompt, the Wan DiT runs FastWan's DMD steps, TAEHV decodes to RGB, all
//! on the device. What a server keeps loaded between requests (fv-serve's
//! TPU engine, `fastvideo tpu generate`); the CLI's other commands load one
//! model at a time.
//!
//! One canvas per pipeline: every program is compiled for one latent shape
//! at [`FastWanTpu::load`]. On a v6e-1 (32 GB HBM) the three models take
//! ~12 GB in bf16 (UMT5-XXL 9.3 GB, the 1.3B DiT 2.6 GB, TAEHV 0.02 GB).

use crate::pjrt::{Client, Device};
use crate::shlo::{Elem, Precision};
use crate::taehv::{self, Frames, TaeProgram, TaeTpu};
use crate::umt5::{self, Umt5Program, Umt5Tpu};
use crate::vsa::{VsaConfig, VsaFine};
use crate::wan::{self, Result, WanDitTpu, WanTpuError};
use crate::wan_dit::{DitProgram, FlashKernel};
use fastvideo_models::wan::tokenize_prompt;
use fastvideo_models::DmdSchedule;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// jax's Pallas TPU flash attention for 12 heads × 32768 tokens × 128
/// (Wan 1.3B at 832×480×81 and 480×832×81: 32760 tokens padded), lowered by
/// `scripts/tpu/make_flash_attention.py --heads 12 --seq 32768 --head-dim
/// 128 --scale-dim 128` with jax 0.12.1. The Mosaic body is versioned: run
/// it with the libtpu that jax pins ([`LIBTPU_VERSION`]).
pub const FLASH_H12_S32768_D128: &str = include_str!("../kernels/flash_h12_s32768_d128.mlir");

/// The libtpu the built-in kernels were lowered for (jax 0.12.1's pin).
pub const LIBTPU_VERSION: &str = "0.0.53.3";

/// The built-in flash kernel for `heads` × `seq` (padded) × `head_dim`
/// (padded), when there is one.
pub fn builtin_flash(heads: usize, seq: usize, head_dim: usize) -> Option<&'static str> {
    (heads, seq, head_dim)
        .eq(&(12, 32768, 128))
        .then_some(FLASH_H12_S32768_D128)
}

/// Self-attention of the DiT.
#[derive(Debug, Clone, PartialEq)]
pub enum Attention {
    /// The built-in flash kernel for the shape, else the chunk loop.
    Auto,
    /// Dense attention in query chunks of this many rows (XLA only).
    Chunked(usize),
    /// A flash kernel from `make_flash_attention.py`.
    FlashFile(PathBuf),
    /// Video sparse attention at this sparsity, the fine stage through XLA
    /// gathers in chunks of `chunk` query tiles.
    Vsa { sparsity: f64, chunk: usize },
}

/// The options of [`DitProgram`] a caller picks.
#[derive(Debug, Clone)]
pub struct DitOptions {
    pub weight_elem: Elem,
    /// `None`: highest for f32 weights, default for bf16.
    pub precision: Option<Precision>,
    pub attention: Attention,
    pub text_len: Option<usize>,
}

impl Default for DitOptions {
    fn default() -> Self {
        Self {
            weight_elem: Elem::Bf16,
            precision: None,
            attention: Attention::Auto,
            text_len: None,
        }
    }
}

/// `transformer/` itself, or the `transformer/` of a model root.
pub fn transformer_dir(path: &Path) -> PathBuf {
    let sub = path.join("transformer");
    if sub.join("config.json").is_file() {
        sub
    } else {
        path.to_path_buf()
    }
}

fn read(path: &Path) -> Result<String> {
    std::fs::read_to_string(path).map_err(|err| WanTpuError::Io {
        path: path.display().to_string(),
        err,
    })
}

/// The DiT program for latents `[16, frames, height, width]` from a
/// Diffusers `transformer/` (or model root).
pub fn dit_program(
    transformer: &Path,
    frames: usize,
    height: usize,
    width: usize,
    o: &DitOptions,
) -> Result<DitProgram> {
    let dir = transformer_dir(transformer);
    let arch = wan::arch_from_config_json(&read(&dir.join("config.json"))?)?;
    let mut p = DitProgram::reference(arch, frames, height, width);
    if let Some(n) = o.text_len {
        p.text_len = n;
    }
    p.weight_elem = o.weight_elem;
    p.precision = o.precision.unwrap_or(match o.weight_elem {
        Elem::F32 => Precision::Highest,
        _ => Precision::Default,
    });
    let input = WanTpuError::Input;
    let flash = |p: &DitProgram, text: String| -> Result<FlashKernel> {
        let (sp, dp) = FlashKernel::padded(p.tokens().map_err(input)?, p.arch.attention_head_dim);
        FlashKernel::from_text(text, p.arch.num_attention_heads, sp, dp).map_err(input)
    };
    match &o.attention {
        Attention::Auto => {
            let (sp, dp) =
                FlashKernel::padded(p.tokens().map_err(input)?, p.arch.attention_head_dim);
            // The kernel's scale is 1/√128: only for a real head width of 128.
            if p.arch.attention_head_dim == 128 {
                if let Some(t) = builtin_flash(p.arch.num_attention_heads, sp, dp) {
                    p.flash = Some(flash(&p, t.to_owned())?);
                }
            }
        }
        Attention::Chunked(n) => p.attn_chunk = *n,
        Attention::FlashFile(path) => p.flash = Some(flash(&p, read(path)?)?),
        Attention::Vsa { sparsity, chunk } => {
            p.vsa = Some(VsaConfig {
                sparsity: *sparsity,
                fine: VsaFine::Xla { chunk: *chunk },
            });
        }
    }
    p.validate().map_err(input)?;
    Ok(p)
}

/// The UMT5 program of a `text_encoder/` tree for `seq` tokens.
pub fn umt5_program(dir: &Path, seq: usize, weight_elem: Elem) -> Result<Umt5Program> {
    let cfg = umt5::config_from_json(&read(&dir.join("config.json"))?)?;
    let mut p = Umt5Program::reference(cfg, seq);
    p.weight_elem = weight_elem;
    p.precision = match weight_elem {
        Elem::F32 => Precision::Highest,
        _ => Precision::Default,
    };
    p.validate().map_err(WanTpuError::Input)?;
    Ok(p)
}

/// Pixel frames `4k + 1` to latent frames, and the latent grid.
pub fn latent_grid(frames: usize, height: usize, width: usize) -> Result<(usize, usize, usize)> {
    if frames == 0 || !(frames - 1).is_multiple_of(4) {
        return Err(WanTpuError::Input(format!("{frames} frames: want 4k + 1")));
    }
    if !height.is_multiple_of(16) || !width.is_multiple_of(16) || height == 0 || width == 0 {
        return Err(WanTpuError::Input(format!(
            "{width}x{height}: sides must be multiples of 16"
        )));
    }
    Ok(((frames - 1) / 4 + 1, height / 8, width / 8))
}

/// What [`FastWanTpu::load`] loads.
#[derive(Debug, Clone)]
pub struct FastWanSpec {
    /// The Diffusers model root: `transformer/`, `text_encoder/`,
    /// `tokenizer/tokenizer.json`.
    pub root: PathBuf,
    /// `taew2_1.safetensors` (a file or its directory).
    pub taehv: PathBuf,
    pub width: usize,
    pub height: usize,
    /// Pixel frames (4k + 1).
    pub frames: usize,
    pub dit: DitOptions,
    pub text_weights: Elem,
    /// DMD timesteps (default FastWan 1.3B's 1000 / 757 / 522).
    pub dmd_steps: Option<Vec<i32>>,
}

impl FastWanSpec {
    /// 832×480×81, bf16, the built-in flash kernel, FastWan's three steps.
    pub fn fastwan_480p(root: impl Into<PathBuf>, taehv: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            taehv: taehv.into(),
            width: 832,
            height: 480,
            frames: 81,
            dit: DitOptions::default(),
            text_weights: Elem::Bf16,
            dmd_steps: None,
        }
    }

    fn tokenizer(&self) -> PathBuf {
        self.root.join("tokenizer").join("tokenizer.json")
    }
}

/// Seconds per stage of one generation.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Timings {
    pub encode_s: f64,
    pub denoise_s: f64,
    pub decode_s: f64,
}

/// One finished clip: RGB `[frames, height, width, 3]`.
#[derive(Debug, Clone)]
pub struct Clip {
    pub rgb: Vec<u8>,
    pub frames: usize,
    pub width: usize,
    pub height: usize,
    pub timings: Timings,
}

impl Clip {
    /// Frame `i`'s RGB bytes.
    pub fn frame(&self, i: usize) -> &[u8] {
        let n = self.width * self.height * 3;
        &self.rgb[i * n..(i + 1) * n]
    }
}

/// Why a generation stopped early.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stopped;

/// FastWan T2V with UMT5, the DiT and TAEHV resident on one device.
pub struct FastWanTpu {
    spec: FastWanSpec,
    umt5: Umt5Tpu,
    dit: WanDitTpu,
    tae: TaeTpu,
    sched: DmdSchedule,
    /// Seconds spent compiling the three programs.
    pub compile_s: f64,
    /// Seconds from the start of [`FastWanTpu::load`] to its end.
    pub load_s: f64,
}

impl FastWanTpu {
    /// Compile the three programs for the spec's canvas and upload every
    /// weight to the client's first device. `stage` is told each model
    /// before its load (`text_encoder`, `dit`, `decoder`).
    pub fn load(
        client: &Client,
        spec: FastWanSpec,
        stage: &mut dyn FnMut(&'static str),
    ) -> Result<Self> {
        let t0 = Instant::now();
        let (lf, lh, lw) = latent_grid(spec.frames, spec.height, spec.width)?;
        let dp = dit_program(&spec.root, lf, lh, lw, &spec.dit)?;
        if !spec.tokenizer().is_file() {
            return Err(WanTpuError::Input(format!(
                "no tokenizer at {}",
                spec.tokenizer().display()
            )));
        }

        stage("text_encoder");
        let te = spec.root.join("text_encoder");
        let up = umt5_program(&te, dp.text_len, spec.text_weights)?;
        if up.cfg.d_model != dp.arch.text_dim {
            return Err(WanTpuError::Input(format!(
                "text encoder width {} != the DiT's text_dim {}",
                up.cfg.d_model, dp.arch.text_dim
            )));
        }
        let umt5 = Umt5Tpu::new(client, up, &te)?;

        stage("dit");
        let weights = wan::load_weights(&transformer_dir(&spec.root), &dp)?;
        let dit = WanDitTpu::new(client, dp, &weights)?;
        drop(weights);

        stage("decoder");
        let tp = TaeProgram::new(lf, lh, lw);
        tp.validate().map_err(WanTpuError::Input)?;
        let tw = taehv::load_weights(&spec.taehv, &tp)?;
        let device = dit.device().clone();
        let tae = TaeTpu::new(client, &device, tp, &tw)?;

        let sched = match &spec.dmd_steps {
            Some(s) => DmdSchedule::new(s, 1000),
            None => DmdSchedule::fast_wan_1_3b(),
        };
        let compile_s = umt5.compile_s + dit.compile_s + tae.compile_s;
        Ok(Self {
            spec,
            umt5,
            dit,
            tae,
            sched,
            compile_s,
            load_s: t0.elapsed().as_secs_f64(),
        })
    }

    pub fn device(&self) -> &Device {
        self.dit.device()
    }

    pub fn spec(&self) -> &FastWanSpec {
        &self.spec
    }

    pub fn num_steps(&self) -> usize {
        self.sched.num_steps()
    }

    /// Tokenize `prompt` for the encoder (Wan's tokenizer, `seq` tokens at
    /// most).
    pub fn prompt_ids(&self, prompt: &str) -> Result<Vec<u32>> {
        let tok = self.spec.tokenizer();
        let path = tok
            .to_str()
            .ok_or_else(|| WanTpuError::Input("tokenizer path is not UTF-8".into()))?;
        let (ids, _) =
            tokenize_prompt(path, prompt, self.umt5.program.seq).map_err(WanTpuError::Input)?;
        if ids.is_empty() {
            return Err(WanTpuError::Input("the prompt tokenized to nothing".into()));
        }
        Ok(ids)
    }

    /// One clip. `step(i, n)` runs before DMD step `i` of `n` (and with
    /// `i == n` before the decode); an `Err(Stopped)` ends the generation
    /// there with `Ok(None)`.
    pub fn generate(
        &mut self,
        prompt: &str,
        seed: u64,
        step: &mut dyn FnMut(usize, usize) -> std::result::Result<(), Stopped>,
    ) -> Result<Option<Clip>> {
        let mut timings = Timings::default();
        let t0 = Instant::now();
        let ids = self.prompt_ids(prompt)?;
        let text = self.umt5.encode(&ids)?;
        self.dit.set_text(&text)?;
        timings.encode_s = t0.elapsed().as_secs_f64();

        let t0 = Instant::now();
        let n = self.sched.num_steps();
        let dims = self.dit.program.latent_dims();
        let mut z = wan::initial_latents(seed, dims.iter().product());
        for i in 0..n {
            if step(i, n).is_err() {
                return Ok(None);
            }
            let t = self.sched.train_timesteps[i] as f32;
            let v = self.dit.forward(&z, t)?;
            let noise = (!self.sched.is_last(i)).then(|| wan::dmd_noise(seed, i, z.len()));
            z = self
                .sched
                .step(i, &z, &v, noise.as_deref())
                .map_err(WanTpuError::Input)?;
        }
        timings.denoise_s = t0.elapsed().as_secs_f64();
        if step(n, n).is_err() {
            return Ok(None);
        }

        let t0 = Instant::now();
        let rgb = match self.tae.decode(&z)? {
            Frames::Rgb8(v) => v,
            Frames::F32(_) => {
                return Err(WanTpuError::Input("the decoder returned f32 frames".into()))
            }
        };
        timings.decode_s = t0.elapsed().as_secs_f64();
        let [frames, height, width, _] = self.tae.program.output_dims()[..] else {
            return Err(WanTpuError::Input("unexpected decoder output dims".into()));
        };
        if rgb.len() != frames * height * width * 3 {
            return Err(WanTpuError::Input(format!(
                "{} RGB bytes for {frames} frames of {width}x{height}",
                rgb.len()
            )));
        }
        Ok(Some(Clip {
            rgb,
            frames,
            width,
            height,
            timings,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latent_grid_checks_the_shape() {
        assert_eq!(latent_grid(81, 480, 832).unwrap(), (21, 60, 104));
        assert!(latent_grid(80, 480, 832).is_err());
        assert!(latent_grid(81, 488, 832).is_err());
    }

    /// The built-in kernel is the 480p shape and has the signature
    /// `FlashKernel::from_text` checks.
    #[test]
    fn builtin_flash_matches_480p() {
        let tokens = 21 * 30 * 52;
        let (sp, dp) = FlashKernel::padded(tokens, 128);
        let t = builtin_flash(12, sp, dp).expect("480p kernel");
        FlashKernel::from_text(t.to_owned(), 12, sp, dp).unwrap();
        assert!(builtin_flash(12, 16384, 128).is_none());
    }
}
