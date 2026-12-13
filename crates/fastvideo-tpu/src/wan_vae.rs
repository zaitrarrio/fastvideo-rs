//! The Wan 2.1 VAE decoder as StableHLO programs (diffusers 0.43.0
//! `AutoencoderKLWan`, `is_residual = false`), decoded latent frame by latent
//! frame on the device.
//!
//! diffusers decodes one latent frame per call with a feature cache: every
//! causal 3-D convolution (kernel depth 3) sees the last two frames of its
//! input stream before the chunk, zeros at the start, so the chunked decode
//! equals one causal convolution over the whole stream. The upsample3d
//! resamplers skip their time convolution on the first chunk ("Rep") and
//! start its stream, from zeros, at the second; each later frame becomes two.
//! Here a chunk is one program call: the program takes the latent frame and
//! every cache (`[C, 2, h, w]`, the last two input frames of that
//! convolution) and returns the decoded frames and the next caches, which
//! stay on the device. Two programs: the first chunk (no time convolutions,
//! one output frame) and the rest (`2^n` frames for `n` upsample3d blocks,
//! 4 for Wan 2.1). Frames come out clamped to [-1, 1], `[3, T, H, W]`.
//!
//! The program takes normalized latents (the DiT's output) and de-normalizes
//! them with the config's `latents_mean` / `latents_std` (`z · std + mean`,
//! diffusers' `z / (1 / std) + mean`).

use crate::compile_options;
use crate::pjrt::{Buffer, Client, Device, Executable};
use crate::shlo::{module, Body, Elem, Func, Precision, Ty, Val};
use crate::wan::{HostArray, HostData, Result, WanTpuError};
use crate::weights::SafetensorsDir;
use std::collections::HashMap;
use std::path::Path;

/// Decoder hyper-parameters (the `vae/config.json` fields it reads).
#[derive(Debug, Clone, PartialEq)]
pub struct VaeArch {
    pub base_dim: usize,
    pub z_dim: usize,
    pub dim_mult: Vec<usize>,
    pub num_res_blocks: usize,
    pub temperal_downsample: Vec<bool>,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Up {
    None,
    /// upsample2d
    Spatial,
    /// upsample3d (time convolution, then 2-D)
    Temporal,
}

#[derive(Debug, Clone, Copy)]
struct UpBlock {
    in_dim: usize,
    out_dim: usize,
    up: Up,
}

impl VaeArch {
    /// Wan 2.1's VAE (diffusers' defaults; FastWan / Wan2.1-T2V `vae/`).
    pub fn wan21() -> Self {
        Self {
            base_dim: 96,
            z_dim: 16,
            dim_mult: vec![1, 2, 4, 4],
            num_res_blocks: 2,
            temperal_downsample: vec![false, true, true],
            latents_mean: vec![
                -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134,
                -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
            ],
            latents_std: vec![
                2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526,
                2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
            ],
        }
    }

    /// From a Diffusers `vae/config.json`; refuses Wan 2.2's residual
    /// decoder, patching and attention scales.
    pub fn from_config_json(text: &str) -> Result<Self> {
        let bad = |m: String| WanTpuError::Input(format!("vae config: {m}"));
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| bad(e.to_string()))?;
        let mut a = Self::wan21();
        let uint = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize);
        let floats = |k: &str| -> Option<Vec<f32>> {
            v.get(k)?
                .as_array()?
                .iter()
                .map(|x| x.as_f64().map(|f| f as f32))
                .collect()
        };
        if let Some(n) = uint("base_dim") {
            a.base_dim = n;
        }
        if let Some(n) = uint("decoder_base_dim") {
            a.base_dim = n;
        }
        if let Some(n) = uint("z_dim") {
            a.z_dim = n;
        }
        if let Some(n) = uint("num_res_blocks") {
            a.num_res_blocks = n;
        }
        if let Some(m) = v.get("dim_mult").and_then(|x| x.as_array()) {
            a.dim_mult = m
                .iter()
                .filter_map(|x| x.as_u64())
                .map(|x| x as usize)
                .collect();
        }
        if let Some(m) = v.get("temperal_downsample").and_then(|x| x.as_array()) {
            a.temperal_downsample = m.iter().filter_map(|x| x.as_bool()).collect();
        }
        if let Some(m) = floats("latents_mean") {
            a.latents_mean = m;
        }
        if let Some(m) = floats("latents_std") {
            a.latents_std = m;
        }
        if v.get("is_residual").and_then(|x| x.as_bool()) == Some(true) {
            return Err(bad("the residual (Wan 2.2) decoder is not supported".into()));
        }
        if v.get("patch_size").is_some_and(|x| !x.is_null()) {
            return Err(bad("patch_size is not supported".into()));
        }
        if v.get("attn_scales")
            .and_then(|x| x.as_array())
            .is_some_and(|x| !x.is_empty())
        {
            return Err(bad("attn_scales is not supported".into()));
        }
        if uint("out_channels").is_some_and(|c| c != 3) {
            return Err(bad("out_channels != 3".into()));
        }
        a.validate().map_err(bad)?;
        Ok(a)
    }

    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.dim_mult.is_empty() || self.temperal_downsample.len() + 1 != self.dim_mult.len() {
            return Err(format!(
                "dim_mult {:?} / temperal_downsample {:?}",
                self.dim_mult, self.temperal_downsample
            ));
        }
        if self.latents_mean.len() != self.z_dim || self.latents_std.len() != self.z_dim {
            return Err("latents_mean / latents_std length != z_dim".into());
        }
        Ok(())
    }

    fn dims(&self) -> Vec<usize> {
        let m = &self.dim_mult;
        let mut d = vec![self.base_dim * m[m.len() - 1]];
        d.extend(m.iter().rev().map(|u| self.base_dim * u));
        d
    }

    fn up_blocks(&self) -> Vec<UpBlock> {
        let dims = self.dims();
        let tu: Vec<bool> = self.temperal_downsample.iter().rev().copied().collect();
        (0..self.dim_mult.len())
            .map(|i| {
                let in_dim = if i > 0 { dims[i] / 2 } else { dims[i] };
                let up_flag = i != self.dim_mult.len() - 1;
                let up = match (up_flag, up_flag && tu[i]) {
                    (true, true) => Up::Temporal,
                    (true, false) => Up::Spatial,
                    _ => Up::None,
                };
                UpBlock {
                    in_dim,
                    out_dim: dims[i + 1],
                    up,
                }
            })
            .collect()
    }

    /// Output frames per latent frame after the first (`2^n`, n = upsample3d
    /// blocks).
    pub fn frames_per_chunk(&self) -> usize {
        1 << self
            .up_blocks()
            .iter()
            .filter(|b| b.up == Up::Temporal)
            .count()
    }

    /// Spatial factor (`2^n`, n = upsampling blocks).
    pub fn spatial_factor(&self) -> usize {
        1 << self.up_blocks().iter().filter(|b| b.up != Up::None).count()
    }

    /// Output frames for `latent_frames` latent frames.
    pub fn output_frames(&self, latent_frames: usize) -> usize {
        if latent_frames == 0 {
            0
        } else {
            1 + (latent_frames - 1) * self.frames_per_chunk()
        }
    }
}

/// One decoder weight: Diffusers name, shape, and whether it is a
/// convolution / projection kernel (bf16 on the device with bf16 weights).
#[derive(Debug, Clone, PartialEq)]
pub struct VaeWeight {
    pub name: String,
    pub dims: Vec<i64>,
    pub kernel: bool,
}

/// One causal cache: `[C, 2, h, w]`.
#[derive(Debug, Clone, PartialEq)]
pub struct VaeCache {
    pub name: String,
    pub dims: Vec<i64>,
}

fn w(v: &mut Vec<VaeWeight>, name: String, dims: &[usize], kernel: bool) {
    v.push(VaeWeight {
        name,
        dims: dims.iter().map(|&d| d as i64).collect(),
        kernel,
    });
}

fn resnet_weights(v: &mut Vec<VaeWeight>, p: &str, i: usize, o: usize) {
    w(v, format!("{p}.norm1.gamma"), &[i, 1, 1, 1], false);
    w(v, format!("{p}.conv1.weight"), &[o, i, 3, 3, 3], true);
    w(v, format!("{p}.conv1.bias"), &[o], false);
    w(v, format!("{p}.norm2.gamma"), &[o, 1, 1, 1], false);
    w(v, format!("{p}.conv2.weight"), &[o, o, 3, 3, 3], true);
    w(v, format!("{p}.conv2.bias"), &[o], false);
    if i != o {
        w(
            v,
            format!("{p}.conv_shortcut.weight"),
            &[o, i, 1, 1, 1],
            true,
        );
        w(v, format!("{p}.conv_shortcut.bias"), &[o], false);
    }
}

/// Every decoder weight, in program parameter order.
pub fn weight_specs(a: &VaeArch) -> Vec<VaeWeight> {
    let mut v = Vec::new();
    let z = a.z_dim;
    let dims = a.dims();
    let c0 = dims[0];
    w(
        &mut v,
        "post_quant_conv.weight".into(),
        &[z, z, 1, 1, 1],
        true,
    );
    w(&mut v, "post_quant_conv.bias".into(), &[z], false);
    w(
        &mut v,
        "decoder.conv_in.weight".into(),
        &[c0, z, 3, 3, 3],
        true,
    );
    w(&mut v, "decoder.conv_in.bias".into(), &[c0], false);
    resnet_weights(&mut v, "decoder.mid_block.resnets.0", c0, c0);
    let ap = "decoder.mid_block.attentions.0";
    w(&mut v, format!("{ap}.norm.gamma"), &[c0, 1, 1], false);
    w(
        &mut v,
        format!("{ap}.to_qkv.weight"),
        &[3 * c0, c0, 1, 1],
        true,
    );
    w(&mut v, format!("{ap}.to_qkv.bias"), &[3 * c0], false);
    w(&mut v, format!("{ap}.proj.weight"), &[c0, c0, 1, 1], true);
    w(&mut v, format!("{ap}.proj.bias"), &[c0], false);
    resnet_weights(&mut v, "decoder.mid_block.resnets.1", c0, c0);
    for (i, b) in a.up_blocks().iter().enumerate() {
        let mut cin = b.in_dim;
        for j in 0..=a.num_res_blocks {
            resnet_weights(
                &mut v,
                &format!("decoder.up_blocks.{i}.resnets.{j}"),
                cin,
                b.out_dim,
            );
            cin = b.out_dim;
        }
        let o = b.out_dim;
        let up = format!("decoder.up_blocks.{i}.upsamplers.0");
        if b.up != Up::None {
            w(
                &mut v,
                format!("{up}.resample.1.weight"),
                &[o / 2, o, 3, 3],
                true,
            );
            w(&mut v, format!("{up}.resample.1.bias"), &[o / 2], false);
        }
        if b.up == Up::Temporal {
            w(
                &mut v,
                format!("{up}.time_conv.weight"),
                &[2 * o, o, 3, 1, 1],
                true,
            );
            w(&mut v, format!("{up}.time_conv.bias"), &[2 * o], false);
        }
    }
    let last = a.base_dim * a.dim_mult[0];
    w(
        &mut v,
        "decoder.norm_out.gamma".into(),
        &[last, 1, 1, 1],
        false,
    );
    w(
        &mut v,
        "decoder.conv_out.weight".into(),
        &[3, last, 3, 3, 3],
        true,
    );
    w(&mut v, "decoder.conv_out.bias".into(), &[3], false);
    v
}

/// Every causal cache for a latent grid `lh × lw`, in program order.
pub fn cache_specs(a: &VaeArch, lh: usize, lw: usize) -> Vec<VaeCache> {
    let mut v = Vec::new();
    let mut c = |name: String, ch: usize, h: usize, w: usize| {
        v.push(VaeCache {
            name,
            dims: vec![ch as i64, 2, h as i64, w as i64],
        })
    };
    let dims = a.dims();
    let (mut h, mut wd) = (lh, lw);
    c("decoder.conv_in".into(), a.z_dim, h, wd);
    for r in 0..2 {
        let p = format!("decoder.mid_block.resnets.{r}");
        c(format!("{p}.conv1"), dims[0], h, wd);
        c(format!("{p}.conv2"), dims[0], h, wd);
    }
    for (i, b) in a.up_blocks().iter().enumerate() {
        let mut cin = b.in_dim;
        for j in 0..=a.num_res_blocks {
            let p = format!("decoder.up_blocks.{i}.resnets.{j}");
            c(format!("{p}.conv1"), cin, h, wd);
            c(format!("{p}.conv2"), b.out_dim, h, wd);
            cin = b.out_dim;
        }
        if b.up == Up::Temporal {
            c(
                format!("decoder.up_blocks.{i}.upsamplers.0.time_conv"),
                b.out_dim,
                h,
                wd,
            );
        }
        if b.up != Up::None {
            h *= 2;
            wd *= 2;
        }
    }
    c("decoder.conv_out".into(), a.base_dim * a.dim_mult[0], h, wd);
    v
}

/// Forms of the VAE's elementwise math. The TPU's f32 `rsqrt` and
/// `logistic` are approximations, and the decoder runs an RMS norm and a SiLU
/// in every block; these pick more exact forms. From
/// `FASTVIDEO_TPU_VAE_NUMERICS` (comma-separated: `rsqrt-newton`,
/// `silu-div`, `exp-poly`; `none` = the device's own ops), default
/// `exp-poly`: on a TPU v5e the FastWan VAE in f32 lands 1.36e-6 from
/// diffusers with it, 2.0e-5 with `none`, at the same speed
/// (`docs/runs/2026-12-12-gcp-tpu-v5e-vae-numerics`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Numerics {
    /// One Newton step on the norm's `rsqrt`: `y · (1.5 − 0.5 · s · y²)`.
    pub rsqrt_newton: bool,
    /// SiLU as `x / (1 + exp(−x))` instead of `x · logistic(x)`.
    pub silu_div: bool,
    /// `exp` from [`Body::exp_exact`] (1 ulp) in SiLU and the mid-block
    /// softmax instead of the device's `exponential`; implies `silu_div`.
    pub exp_poly: bool,
}

impl Default for Numerics {
    fn default() -> Self {
        Self {
            rsqrt_newton: false,
            silu_div: false,
            exp_poly: true,
        }
    }
}

impl Numerics {
    /// The device's own `rsqrt`, `logistic` and `exponential`.
    pub const DEVICE: Self = Self {
        rsqrt_newton: false,
        silu_div: false,
        exp_poly: false,
    };

    /// An empty spec is the default; otherwise exactly the forms named.
    pub fn parse(spec: &str) -> std::result::Result<Self, String> {
        if spec.trim().is_empty() {
            return Ok(Self::default());
        }
        let mut n = Self::DEVICE;
        for t in spec.split(',').map(str::trim).filter(|t| !t.is_empty()) {
            match t {
                "rsqrt-newton" => n.rsqrt_newton = true,
                "silu-div" => n.silu_div = true,
                "exp-poly" => n.exp_poly = true,
                "none" => {}
                _ => return Err(format!("unknown VAE numerics form {t:?}")),
            }
        }
        Ok(n)
    }

    pub fn from_env() -> std::result::Result<Self, String> {
        // A row of fastvideo-models' settings table (this crate does not
        // depend on it, like FASTVIDEO_PJRT_PLUGIN).
        const VAR: &str = "FASTVIDEO_TPU_VAE_NUMERICS";
        Self::parse(&std::env::var(VAR).unwrap_or_default())
    }
}

/// One decoder chunk program.
#[derive(Debug, Clone)]
pub struct VaeProgram {
    pub arch: VaeArch,
    /// Latent grid.
    pub lh: usize,
    pub lw: usize,
    /// The first chunk (no time convolutions, one output frame).
    pub first: bool,
    /// Kernel element type on the device (activations stay f32, every
    /// convolution accumulates in f32).
    pub weight_elem: Elem,
    pub precision: Precision,
    pub numerics: Numerics,
}

impl VaeProgram {
    pub fn new(arch: VaeArch, lh: usize, lw: usize, first: bool, weight_elem: Elem) -> Self {
        Self {
            arch,
            lh,
            lw,
            first,
            weight_elem,
            precision: if weight_elem == Elem::F32 {
                Precision::Highest
            } else {
                Precision::Default
            },
            numerics: Numerics::default(),
        }
    }

    pub fn output_dims(&self) -> [usize; 4] {
        let s = self.arch.spatial_factor();
        let t = if self.first {
            1
        } else {
            self.arch.frames_per_chunk()
        };
        [3, t, self.lh * s, self.lw * s]
    }
}

struct Graph<'a> {
    b: &'a mut Body,
    w: HashMap<String, Val>,
    cin: std::vec::IntoIter<Val>,
    cout: Vec<Val>,
    welem: Elem,
    prec: Precision,
    num: Numerics,
}

impl Graph<'_> {
    fn wt(&self, name: &str) -> Val {
        self.w
            .get(name)
            .unwrap_or_else(|| panic!("no weight {name}"))
            .clone()
    }

    /// Per-channel `[C]` vector broadcast over `x` `[C, …]`.
    fn per_channel(&mut self, v: &Val, x: &Val) -> Val {
        let c = v.ty.numel();
        let v = self.b.reshape(v, &[c]);
        self.b.broadcast_in_dim(&v, &x.ty.dims.clone(), &[0])
    }

    /// A convolution of `x` `[C, T, H, W]` with the 5-D kernel `wname`
    /// (`[O, I, kt, kh, kw]`, reshaped from 4-D for 2-D kernels) and bias;
    /// no time padding (callers prepend a cache), spatial "same" padding.
    fn conv(&mut self, x: &Val, wname: &str, bname: &str) -> Val {
        let k = self.wt(wname);
        let kd = k.dims().to_vec();
        let k = if kd.len() == 4 {
            self.b.reshape(&k, &[kd[0], kd[1], 1, kd[2], kd[3]])
        } else {
            k
        };
        let kd = k.dims().to_vec();
        let xd = x.dims().to_vec();
        let x5 = self.b.reshape(x, &[1, xd[0], xd[1], xd[2], xd[3]]);
        let x5 = self.b.convert(&x5, self.welem);
        let ph = kd[3] / 2;
        let pw = kd[4] / 2;
        let y = self
            .b
            .conv3d(&x5, &k, [(0, 0), (ph, ph), (pw, pw)], Elem::F32, self.prec);
        let yd = y.dims().to_vec();
        let y = self.b.reshape(&y, &[yd[1], yd[2], yd[3], yd[4]]);
        let bias = self.wt(bname);
        let bias = self.per_channel(&bias, &y);
        self.b.add(&y, &bias)
    }

    /// The streaming cache rule: the convolution reads `[cache, x]`, the
    /// next cache is the last two frames of that stream.
    fn with_cache(&mut self, x: &Val) -> Val {
        let cache = self.cin.next().expect("cache inputs run out");
        let xc = self.b.concatenate(&[&cache, x], 1);
        let d = xc.dims().to_vec();
        let next = self.b.slice(&xc, &[0, d[1] - 2, 0, 0], &d);
        self.cout.push(next);
        xc
    }

    fn causal(&mut self, x: &Val, p: &str) -> Val {
        let xc = self.with_cache(x);
        self.conv(&xc, &format!("{p}.weight"), &format!("{p}.bias"))
    }

    /// diffusers' `WanRMS_norm`: `F.normalize` over channels (`x / max(‖x‖,
    /// 1e-12)`) · √C · γ.
    fn norm(&mut self, x: &Val, gamma: &str) -> Val {
        let d = x.dims().to_vec();
        let sq = self.b.mul(x, x);
        let ss = self.b.reduce_sum(&sq, &[0]);
        let floor = self.b.splat(1e-24, ss.dims());
        let ss = self.b.max(&ss, &floor);
        let mut inv = self.b.rsqrt(&ss);
        if self.num.rsqrt_newton {
            let yy = self.b.mul(&inv, &inv);
            let syy = self.b.mul(&ss, &yy);
            let h = self.b.scale(&syy, -0.5);
            let h = self.b.add_scalar(&h, 1.5);
            inv = self.b.mul(&inv, &h);
        }
        let inv = self.b.broadcast_in_dim(&inv, &d, &[1, 2, 3]);
        let g = self.wt(gamma);
        let g = self.b.scale(&g, (d[0] as f32).sqrt());
        let g = self.per_channel(&g, x);
        let y = self.b.mul(x, &inv);
        self.b.mul(&y, &g)
    }

    fn silu(&mut self, x: &Val) -> Val {
        if self.num.silu_div || self.num.exp_poly {
            let nx = self.b.neg(x);
            let e = if self.num.exp_poly {
                self.b.exp_exact(&nx)
            } else {
                self.b.exp(&nx)
            };
            let d = self.b.add_scalar(&e, 1.0);
            return self.b.div(x, &d);
        }
        let s = self.b.logistic(x);
        self.b.mul(x, &s)
    }

    fn resnet(&mut self, x: &Val, p: &str) -> Val {
        let sc = format!("{p}.conv_shortcut.weight");
        let h = if self.w.contains_key(&sc) {
            self.conv(x, &sc, &format!("{p}.conv_shortcut.bias"))
        } else {
            x.clone()
        };
        let y = self.norm(x, &format!("{p}.norm1.gamma"));
        let y = self.silu(&y);
        let y = self.causal(&y, &format!("{p}.conv1"));
        let y = self.norm(&y, &format!("{p}.norm2.gamma"));
        let y = self.silu(&y);
        let y = self.causal(&y, &format!("{p}.conv2"));
        self.b.add(&y, &h)
    }

    /// `W [O, C, 1, 1] · x [C, M]` + bias, f32 out.
    fn proj(&mut self, x: &Val, wname: &str, bname: &str) -> Val {
        let k = self.wt(wname);
        let kd = k.dims().to_vec();
        let k = self.b.reshape(&k, &[kd[0], kd[1]]);
        let xw = self.b.convert(x, self.welem);
        let y = self
            .b
            .dot_general(&k, &xw, &[], &[], &[1], &[0], Elem::F32, self.prec);
        let bias = self.wt(bname);
        let bias = self.per_channel(&bias, &y);
        self.b.add(&y, &bias)
    }

    /// `WanAttentionBlock`: one head over each frame's pixels.
    fn attention(&mut self, x: &Val, p: &str) -> Val {
        let d = x.dims().to_vec();
        let (c, t, n) = (d[0], d[1], d[2] * d[3]);
        let y = self.norm(x, &format!("{p}.norm.gamma"));
        let y = self.b.reshape(&y, &[c, t * n]);
        let qkv = self.proj(
            &y,
            &format!("{p}.to_qkv.weight"),
            &format!("{p}.to_qkv.bias"),
        );
        let part = |g: &mut Self, i: i64| {
            let s = g.b.slice(&qkv, &[i * c, 0], &[(i + 1) * c, t * n]);
            let s = g.b.reshape(&s, &[c, t, n]);
            g.b.convert(&s, g.welem)
        };
        let q = part(self, 0);
        let k = part(self, 1);
        let v = part(self, 2);
        // [T, N, N]
        let s = self
            .b
            .dot_general(&q, &k, &[1], &[1], &[0], &[0], Elem::F32, self.prec);
        let s = self.b.scale(&s, 1.0 / (c as f32).sqrt());
        let m = self.b.reduce_max(&s, &[2]);
        let m = self.b.broadcast_in_dim(&m, &[t, n, n], &[0, 1]);
        let e = self.b.sub(&s, &m);
        let e = if self.num.exp_poly {
            self.b.exp_exact(&e)
        } else {
            self.b.exp(&e)
        };
        let z = self.b.reduce_sum(&e, &[2]);
        let z = self.b.broadcast_in_dim(&z, &[t, n, n], &[0, 1]);
        let pr = self.b.div(&e, &z);
        let pr = self.b.convert(&pr, self.welem);
        // [T, N, C]
        let o = self
            .b
            .dot_general(&pr, &v, &[0], &[1], &[2], &[2], Elem::F32, self.prec);
        let o = self.b.transpose(&o, &[2, 0, 1]);
        let o = self.b.reshape(&o, &[c, t * n]);
        let o = self.proj(&o, &format!("{p}.proj.weight"), &format!("{p}.proj.bias"));
        let o = self.b.reshape(&o, &d);
        self.b.add(&o, x)
    }

    /// Nearest ×2 in H and W (`nearest-exact` at an exact factor of 2).
    fn upsample(&mut self, x: &Val) -> Val {
        let d = x.dims().to_vec();
        let y = self
            .b
            .broadcast_in_dim(x, &[d[0], d[1], d[2], 2, d[3], 2], &[0, 1, 2, 4]);
        self.b.reshape(&y, &[d[0], d[1], 2 * d[2], 2 * d[3]])
    }

    fn resample(&mut self, x: &Val, p: &str, up: Up, first: bool) -> Val {
        let mut x = x.clone();
        if up == Up::Temporal {
            if first {
                // "Rep": the time convolution starts at the next chunk, from
                // zeros; its cache passes through unchanged (zeros).
                let cache = self.cin.next().expect("cache inputs run out");
                self.cout.push(cache);
            } else {
                let d = x.dims().to_vec();
                let y = self.causal(&x, &format!("{p}.time_conv"));
                let y = self.b.reshape(&y, &[2, d[0], d[1], d[2], d[3]]);
                let y = self.b.transpose(&y, &[1, 2, 0, 3, 4]);
                x = self.b.reshape(&y, &[d[0], 2 * d[1], d[2], d[3]]);
            }
        }
        let y = self.upsample(&x);
        self.conv(
            &y,
            &format!("{p}.resample.1.weight"),
            &format!("{p}.resample.1.bias"),
        )
    }
}

/// The program text: parameters `z [z_dim, 1, lh, lw]` (normalized),
/// `latents_mean [z_dim]`, `latents_std [z_dim]`, every cache of
/// [`cache_specs`], every weight of [`weight_specs`]; results the frames
/// `[3, T, H, W]` (clamped) and the next caches.
pub fn build(p: &VaeProgram) -> std::result::Result<String, String> {
    p.arch.validate()?;
    let a = &p.arch;
    let z = a.z_dim as i64;
    let (lh, lw) = (p.lh as i64, p.lw as i64);
    let mut f = Func::new("main", true);
    let zin = f.param(Ty::f32(&[z, 1, lh, lw]));
    let mean = f.param(Ty::f32(&[z]));
    let std = f.param(Ty::f32(&[z]));
    let caches: Vec<Val> = cache_specs(a, p.lh, p.lw)
        .iter()
        .map(|c| f.param(Ty::f32(&c.dims)))
        .collect();
    let mut wmap = HashMap::new();
    for s in weight_specs(a) {
        let elem = if s.kernel { p.weight_elem } else { Elem::F32 };
        let v = f.param(Ty::new(elem, &s.dims));
        wmap.insert(s.name, v);
    }
    let mut g = Graph {
        b: &mut f.body,
        w: wmap,
        cin: caches.into_iter(),
        cout: Vec::new(),
        welem: p.weight_elem,
        prec: p.precision,
        num: p.numerics,
    };
    let stdb = g.per_channel(&std, &zin);
    let meanb = g.per_channel(&mean, &zin);
    let x = g.b.mul(&zin, &stdb);
    let x = g.b.add(&x, &meanb);
    let x = g.conv(&x, "post_quant_conv.weight", "post_quant_conv.bias");
    let x = g.causal(&x, "decoder.conv_in");
    let x = g.resnet(&x, "decoder.mid_block.resnets.0");
    let x = g.attention(&x, "decoder.mid_block.attentions.0");
    let mut x = g.resnet(&x, "decoder.mid_block.resnets.1");
    for (i, b) in a.up_blocks().iter().enumerate() {
        for j in 0..=a.num_res_blocks {
            x = g.resnet(&x, &format!("decoder.up_blocks.{i}.resnets.{j}"));
        }
        if b.up != Up::None {
            x = g.resample(
                &x,
                &format!("decoder.up_blocks.{i}.upsamplers.0"),
                b.up,
                p.first,
            );
        }
    }
    let x = g.norm(&x, "decoder.norm_out.gamma");
    let x = g.silu(&x);
    let x = g.causal(&x, "decoder.conv_out");
    let out = g.b.clamp_scalar(&x, -1.0, 1.0);
    if g.cin.next().is_some() {
        return Err("cache inputs left unused".into());
    }
    let cout = std::mem::take(&mut g.cout);
    let want = p.output_dims().map(|d| d as i64);
    if out.dims() != want {
        return Err(format!("output {:?}, expected {want:?}", out.dims()));
    }
    let mut results: Vec<&Val> = vec![&out];
    results.extend(cout.iter());
    Ok(module("wan_vae_decode", &[f.finish(&results)]))
}

/// The decoder's weights from a Diffusers `vae/` directory, kernels in
/// `weight_elem`.
pub fn load_weights(dir: &Path, arch: &VaeArch, weight_elem: Elem) -> Result<Vec<HostArray>> {
    let st = SafetensorsDir::open(dir)?;
    weight_specs(arch)
        .into_iter()
        .map(|s| {
            let dims: Vec<usize> = s.dims.iter().map(|&d| d as usize).collect();
            let data = if s.kernel && weight_elem == Elem::Bf16 {
                HostData::Bf16(st.bf16(&s.name, &dims)?)
            } else {
                HostData::F32(st.f32(&s.name, &dims)?)
            };
            Ok(HostArray {
                name: s.name,
                dims,
                data,
            })
        })
        .collect()
}

/// The decoder from a `vae/` directory (its `config.json`).
pub fn arch_from_dir(dir: &Path) -> Result<VaeArch> {
    let p = dir.join("config.json");
    let text = std::fs::read_to_string(&p).map_err(|err| WanTpuError::Io {
        path: p.display().to_string(),
        err,
    })?;
    VaeArch::from_config_json(&text)
}

/// Write both chunk programs and their constant arguments as a run directory
/// for `scripts/tpu/check_wan_vae.py`: `first.mlir`, `rest.mlir`,
/// `compile_options.hex`, `args/NNNN.{f32|bf16}` (latents_mean,
/// latents_std, then every weight) and `vae.json` (argument list, cache
/// shapes, latent and output shapes). The script feeds the chunks itself:
/// `z`, the stats, the caches (zeros first), the weights.
pub fn export(
    out: &Path,
    arch: &VaeArch,
    lh: usize,
    lw: usize,
    weights: &[HostArray],
) -> Result<()> {
    let weight_elem = weights
        .iter()
        .find(|w| matches!(w.data, HostData::Bf16(_)))
        .map_or(Elem::F32, |_| Elem::Bf16);
    let mut first = VaeProgram::new(arch.clone(), lh, lw, true, weight_elem);
    first.numerics = Numerics::from_env().map_err(WanTpuError::Input)?;
    let rest = VaeProgram {
        first: false,
        ..first.clone()
    };
    let ioe = |p: &Path, err: std::io::Error| WanTpuError::Io {
        path: p.display().to_string(),
        err,
    };
    std::fs::create_dir_all(out.join("args")).map_err(|e| ioe(out, e))?;
    for (name, prog) in [("first.mlir", &first), ("rest.mlir", &rest)] {
        let p = out.join(name);
        std::fs::write(&p, build(prog).map_err(WanTpuError::Input)?).map_err(|e| ioe(&p, e))?;
    }
    let p = out.join("compile_options.hex");
    std::fs::write(&p, compile_options::single_device_hex()).map_err(|e| ioe(&p, e))?;
    let mut args = vec![
        HostArray {
            name: "latents_mean".into(),
            dims: vec![arch.z_dim],
            data: HostData::F32(arch.latents_mean.clone()),
        },
        HostArray {
            name: "latents_std".into(),
            dims: vec![arch.z_dim],
            data: HostData::F32(arch.latents_std.clone()),
        },
    ];
    args.extend(weights.iter().cloned());
    let mut list = Vec::new();
    for (i, a) in args.iter().enumerate() {
        let prefix = out.join("args").join(format!("{i:04}"));
        let dtype = match &a.data {
            HostData::F32(v) => {
                crate::io::write_f32(&prefix, &a.dims, v).map_err(|e| ioe(&prefix, e))?;
                "f32"
            }
            HostData::Bf16(v) => {
                crate::io::write_bf16(&prefix, &a.dims, v).map_err(|e| ioe(&prefix, e))?;
                "bf16"
            }
            HostData::I32(v) => {
                crate::io::write_i32(&prefix, &a.dims, v).map_err(|e| ioe(&prefix, e))?;
                "i32"
            }
        };
        list.push(serde_json::json!({
            "file": format!("args/{i:04}"), "name": a.name, "dims": a.dims, "dtype": dtype,
        }));
    }
    let caches: Vec<_> = cache_specs(arch, lh, lw)
        .into_iter()
        .map(|c| serde_json::json!({"name": c.name, "dims": c.dims}))
        .collect();
    let meta = serde_json::json!({
        "z_dims": [arch.z_dim, 1, lh, lw],
        "first_out": first.output_dims(),
        "rest_out": rest.output_dims(),
        "caches": caches,
        "args": list,
    });
    let p = out.join("vae.json");
    let body =
        serde_json::to_string_pretty(&meta).map_err(|e| WanTpuError::Input(e.to_string()))?;
    std::fs::write(&p, body).map_err(|e| ioe(&p, e))
}

/// Latent frame `i` of `z` `[C, F, H, W]` as `[C, 1, H, W]`.
pub fn latent_frame(z: &[f32], dims: [usize; 4], i: usize) -> Vec<f32> {
    let [c, f, h, w] = dims;
    let plane = h * w;
    let mut out = Vec::with_capacity(c * plane);
    for ch in 0..c {
        let o = (ch * f + i) * plane;
        out.extend_from_slice(&z[o..o + plane]);
    }
    out
}

/// The decoder compiled and resident on one PJRT device.
pub struct WanVaeTpu {
    pub first: VaeProgram,
    client: Client,
    device: Device,
    exe_first: Executable,
    exe_rest: Executable,
    stats: [Buffer; 2],
    weights: Vec<Buffer>,
    /// Seconds spent compiling both programs.
    pub compile_s: f64,
}

impl WanVaeTpu {
    pub fn new(
        client: &Client,
        arch: VaeArch,
        lh: usize,
        lw: usize,
        weights: &[HostArray],
    ) -> Result<Self> {
        let device = client
            .devices()?
            .into_iter()
            .next()
            .ok_or_else(|| WanTpuError::Input("the PJRT client has no devices".into()))?;
        let weight_elem = weights
            .iter()
            .find(|w| matches!(w.data, HostData::Bf16(_)))
            .map_or(Elem::F32, |_| Elem::Bf16);
        let mut first = VaeProgram::new(arch.clone(), lh, lw, true, weight_elem);
        first.numerics = Numerics::from_env().map_err(WanTpuError::Input)?;
        let rest = VaeProgram {
            first: false,
            ..first.clone()
        };
        let t0 = std::time::Instant::now();
        let opts = compile_options::single_device();
        let exe_first = client.compile(&build(&first).map_err(WanTpuError::Input)?, &opts)?;
        let exe_rest = client.compile(&build(&rest).map_err(WanTpuError::Input)?, &opts)?;
        let compile_s = t0.elapsed().as_secs_f64();
        let specs = weight_specs(&arch);
        if weights.len() != specs.len() {
            return Err(WanTpuError::Input(format!(
                "{} VAE weights, the program takes {}",
                weights.len(),
                specs.len()
            )));
        }
        let mut bufs = Vec::with_capacity(weights.len());
        for (wt, s) in weights.iter().zip(&specs) {
            if wt.name != s.name {
                return Err(WanTpuError::Input(format!(
                    "weight {} where the program takes {}",
                    wt.name, s.name
                )));
            }
            bufs.push(wt.upload(client, &device)?);
        }
        let z = [arch.z_dim as i64];
        let stats = [
            client.upload_f32(&arch.latents_mean, &z, &device)?,
            client.upload_f32(&arch.latents_std, &z, &device)?,
        ];
        Ok(Self {
            first,
            client: client.clone(),
            device,
            exe_first,
            exe_rest,
            stats,
            weights: bufs,
            compile_s,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Decode normalized latents `[z_dim, F, lh, lw]` into frames
    /// `[3, 1 + (F − 1)·k, H, W]` in [-1, 1]. `on_chunk(i, seconds)` runs
    /// after each latent frame.
    pub fn decode(
        &self,
        z: &[f32],
        frames: usize,
        mut on_chunk: impl FnMut(usize, f64),
    ) -> Result<Vec<f32>> {
        let a = &self.first.arch;
        let (lh, lw) = (self.first.lh, self.first.lw);
        let dims = [a.z_dim, frames, lh, lw];
        if z.len() != dims.iter().product::<usize>() {
            return Err(WanTpuError::Input(format!(
                "latents of {} values, expected {dims:?}",
                z.len()
            )));
        }
        let [_, _, oh, ow] = self.first.output_dims();
        let total = a.output_frames(frames);
        let plane = oh * ow;
        let mut out = vec![0f32; 3 * total * plane];
        let mut caches: Vec<Buffer> = cache_specs(a, lh, lw)
            .iter()
            .map(|c| {
                let n: i64 = c.dims.iter().product();
                self.client
                    .upload_f32(&vec![0f32; n as usize], &c.dims, &self.device)
            })
            .collect::<std::result::Result<_, _>>()?;
        let zd = [a.z_dim as i64, 1, lh as i64, lw as i64];
        let mut t_out = 0;
        for i in 0..frames {
            let t0 = std::time::Instant::now();
            let zi = self
                .client
                .upload_f32(&latent_frame(z, dims, i), &zd, &self.device)?;
            let mut ins: Vec<&Buffer> = vec![&zi, &self.stats[0], &self.stats[1]];
            ins.extend(caches.iter());
            ins.extend(self.weights.iter());
            let exe = if i == 0 {
                &self.exe_first
            } else {
                &self.exe_rest
            };
            let mut outs = exe.execute(&ins)?.into_iter();
            let frames_buf = outs
                .next()
                .ok_or_else(|| WanTpuError::Input("decoder returned nothing".into()))?;
            caches = outs.collect();
            let v = frames_buf.to_host_f32()?;
            let t = v.len() / (3 * plane);
            for ch in 0..3 {
                for k in 0..t {
                    let src = (ch * t + k) * plane;
                    let dst = (ch * total + t_out + k) * plane;
                    out[dst..dst + plane].copy_from_slice(&v[src..src + plane]);
                }
            }
            t_out += t;
            on_chunk(i, t0.elapsed().as_secs_f64());
        }
        Ok(out)
    }
}

/// Frames `[3, T, H, W]` in [-1, 1] as packed RGB8 frames (diffusers'
/// `(x + 1) / 2`, rounded).
pub fn to_rgb8(frames: &[f32], t: usize, h: usize, w: usize) -> Vec<Vec<u8>> {
    let plane = h * w;
    (0..t)
        .map(|k| {
            let mut rgb = vec![0u8; plane * 3];
            for ch in 0..3 {
                let src = &frames[(ch * t + k) * plane..(ch * t + k + 1) * plane];
                for (p, &v) in src.iter().enumerate() {
                    let u = ((v.clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0).round();
                    rgb[p * 3 + ch] = u as u8;
                }
            }
            rgb
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wan21_blocks_and_factors() {
        let a = VaeArch::wan21();
        let b = a.up_blocks();
        let got: Vec<(usize, usize, Up)> = b.iter().map(|b| (b.in_dim, b.out_dim, b.up)).collect();
        assert_eq!(
            got,
            vec![
                (384, 384, Up::Temporal),
                (192, 384, Up::Temporal),
                (192, 192, Up::Spatial),
                (96, 96, Up::None)
            ]
        );
        assert_eq!(a.frames_per_chunk(), 4);
        assert_eq!(a.spatial_factor(), 8);
        assert_eq!(a.output_frames(21), 81);
    }

    #[test]
    fn wan21_weight_count() {
        // post_quant_conv 2, conv_in 2, mid 2 resnets × 6 + attention 5,
        // 12 up resnets × 6 + block 1's 192 → 384 shortcut 2, 3 resamplers
        // × 2, 2 time convs × 2, norm_out + conv_out 3 (diffusers' decoder
        // state dict; `check_wan_vae.py` loads every name).
        assert_eq!(weight_specs(&VaeArch::wan21()).len(), 108);
    }

    #[test]
    fn caches_follow_the_resolution() {
        let a = VaeArch::wan21();
        let c = cache_specs(&a, 6, 10);
        assert_eq!(c[0].dims, vec![16, 2, 6, 10]);
        let last = c.last().unwrap();
        assert_eq!(last.dims, vec![96, 2, 48, 80]);
        assert_eq!(
            c.iter().filter(|c| c.name.ends_with("time_conv")).count(),
            2
        );
        // conv_in + 2 mid resnets × 2 + 12 up resnets × 2 + 2 time convs + conv_out
        assert_eq!(c.len(), 1 + 4 + 24 + 2 + 1);
    }

    #[test]
    fn numerics_forms_parse_and_change_the_program() {
        assert_eq!(Numerics::parse("").unwrap(), Numerics::default());
        assert!(Numerics::default().exp_poly);
        assert_eq!(Numerics::parse("none").unwrap(), Numerics::DEVICE);
        let n = Numerics::parse("rsqrt-newton, silu-div").unwrap();
        assert!(n.rsqrt_newton && n.silu_div && !n.exp_poly);
        assert!(Numerics::parse("fast").is_err());
        assert!(Numerics::parse("exp-poly").unwrap().exp_poly);
        let mut p = VaeProgram::new(VaeArch::wan21(), 4, 6, false, Elem::F32);
        assert!(!build(&p).unwrap().contains("stablehlo.exponential"));
        p.numerics = Numerics::DEVICE;
        let plain = build(&p).unwrap();
        assert!(plain.contains("stablehlo.logistic"));
        p.numerics = n;
        let exact = build(&p).unwrap();
        assert!(!exact.contains("stablehlo.logistic"));
        assert!(exact.contains("stablehlo.divide"));
        assert_eq!(
            exact.matches("stablehlo.rsqrt").count(),
            plain.matches("stablehlo.rsqrt").count()
        );
    }

    #[test]
    fn both_programs_build() {
        let a = VaeArch::wan21();
        for first in [true, false] {
            let p = VaeProgram::new(a.clone(), 4, 6, first, Elem::Bf16);
            let text = build(&p).unwrap();
            assert!(text.contains("stablehlo.convolution"));
            let t = if first { 1 } else { 4 };
            assert!(text.contains(&format!("tensor<3x{t}x32x48xf32>")));
        }
    }

    #[test]
    fn config_refuses_wan22() {
        assert!(VaeArch::from_config_json(r#"{"is_residual": true}"#).is_err());
        assert!(VaeArch::from_config_json(r#"{"patch_size": 2}"#).is_err());
        assert_eq!(VaeArch::from_config_json("{}").unwrap(), VaeArch::wan21());
    }

    #[test]
    fn rgb8_rounds_like_diffusers() {
        let f = [-1.0, 0.0, 1.0, 0.5];
        // [3, 1, 1, 1] needs 3 values; use t=1, h=1, w=1 and 3 channels.
        let rgb = to_rgb8(&f[..3], 1, 1, 1);
        assert_eq!(rgb[0], vec![0, 128, 255]);
    }
}
