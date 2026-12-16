// SPDX-License-Identifier: AGPL-3.0-or-later
//! DWD UltraFrame's pixel head (LakonLab's `DWDPixelHead` with the
//! `SolH3DWDHead` refiner, `dwd_runtime/{dwd_head,sol_h3,minimax_h3_dwd}.py`).
//!
//! At the last sampling step the DiT's final hidden states of the target
//! video rows `h [t·h·w, d]` (DiT tokens, 2×2 latents each) become pixels:
//!
//! 1. `dwd_norm_out`: `LayerNorm(h)·(1 + scale) + shift` (no affine, the
//!    DiT's final-norm eps), `(scale, shift) = linear(silu(t_emb))`;
//! 2. `feature_expand [4·D, d]`: one DiT token → the 2×2 Sol tokens it
//!    covers, feature `(ey·2 + ex)·D + c` landing on Sol row
//!    `(t, 2y + ey, 2x + ex)`;
//! 3. the Sol-H3 decoder's layers on those tokens (each native 5-latent
//!    block's global rows = `register_tokens` + one zero row): RMSNorm,
//!    per-head-normed q / k with window-local rotate-half RoPE, attention in
//!    5×16×16 windows shifted by 2 frames / half a window on odd layers
//!    (zero padding in front: a border window is a smaller box), each window
//!    also reading the global rows of the 1–2 blocks its slab overlaps, the
//!    global rows reading their block; SwiGLU FFN; layer scales;
//! 4. its final LayerNorm, then `first_frame_proj_out` (one frame) on the
//!    first latent of every native block and `proj_out` (4 frames) on the
//!    others;
//! 5. `pixels·std + mean` (Sol's ImageNet-normalised RGB → `[-1, 1]`),
//!    clamped, then `(x + 1) / 2`.
//!
//! Windows are gathered (`index_select_rows`) into `[windows, heads, rows,
//! d]` batches of equal size and run as one dense `sdpa` each; the outputs
//! go back to row order with one more gather. Held to the reference in
//! `tests/parity.rs` (the fixture h3-rs's `h3-dwd` is held to).

use std::collections::BTreeMap;

use fastvideo_cudarc::rt::nn::Linear;
use fastvideo_cudarc::rt::sdpa::{sdpa, Plan};
use fastvideo_cudarc::rt::tensor::CudaTensor;
use fastvideo_cudarc::rt::weights::WeightMap;

use crate::{msg, Result};

/// Sol's RGB codec: `[-1, 1] = sol · std + mean` (`sol_h3.COLOR_*`).
pub const COLOR_MEAN: [f32; 3] = [-0.03, -0.088, -0.188];
pub const COLOR_STD: [f32; 3] = [0.458, 0.448, 0.45];
/// A DiT token covers 2×2 Sol tokens (32 pixels against 16).
pub const EXPANSION: usize = 2;
/// Frames of a native block's first latent.
pub const FIRST_FRAMES: usize = 1;
/// The head's tensors in the adapter.
pub const REFINER: &str = "dwd_pixel_refiner.";
pub const NORM_OUT: &str = "dwd_norm_out.linear.";

/// The Sol-H3 refiner's geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct SolConfig {
    pub heads: usize,
    pub head_dim: usize,
    pub layers: usize,
    pub ffn_mult: usize,
    pub registers: usize,
    /// Spatial window (Sol tokens).
    pub window: usize,
    /// Native latent block (frames).
    pub block: usize,
    /// Temporal shift of odd layers.
    pub t_shift: usize,
    pub patch: usize,
    pub patch_t: usize,
    pub out_channels: usize,
    /// RoPE channels per head (a sixth per axis and half).
    pub rot: usize,
    pub theta: f64,
    pub eps: f32,
}

impl SolConfig {
    /// The release's refiner (`SolH3DWDHead`: D = 2048, 32 heads of 64,
    /// RoPE on 48 channels at θ 100) with `layers` layers.
    pub fn ultraframe(layers: usize) -> Self {
        Self {
            heads: 32,
            head_dim: 64,
            layers,
            ffn_mult: 4,
            registers: 4,
            window: 16,
            block: 5,
            t_shift: 2,
            patch: 16,
            patch_t: 4,
            out_channels: 3,
            rot: 48,
            theta: 100.0,
            eps: 1e-5,
        }
    }

    pub fn dim(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Global rows per native block.
    pub fn globals(&self) -> usize {
        self.registers + 1
    }

    /// `(spatial shift, temporal shift)` of layer `l`.
    pub fn shifts(&self, l: usize) -> (usize, usize) {
        if l % 2 == 1 {
            (self.window / 2, self.t_shift)
        } else {
            (0, 0)
        }
    }

    /// Video frames for `t` latent frames (`4t − 3·⌈t/5⌉`).
    pub fn frames(&self, t: usize) -> usize {
        t * self.patch_t - (self.patch_t - FIRST_FRAMES) * t.div_ceil(self.block)
    }
}

/// The refiner's layer count: `blocks.N` among `names`.
pub fn refiner_layers<'a>(names: impl Iterator<Item = &'a str>) -> usize {
    names
        .filter_map(|n| n.strip_prefix("dwd_pixel_refiner.blocks."))
        .filter_map(|r| r.split('.').next()?.parse::<usize>().ok())
        .max()
        .map_or(0, |m| m + 1)
}

/// The refiner layer count of an opened adapter. A lazily opened file keeps
/// its names in the store: `raw_keys` lists only eagerly loaded tensors
/// (none), which once counted 0 layers and ran the release head without its
/// refiner (a grid texture over the whole clip).
pub fn adapter_refiner_layers(map: &WeightMap) -> usize {
    match map.lazy() {
        Some(lazy) => refiner_layers(lazy.keys()),
        None => refiner_layers(map.raw_keys().iter().map(String::as_str)),
    }
}

/// Rows per refiner FFN pass (see [`DwdHead::refine`]).
const FFN_CHUNK: usize = 32768;

struct Layer {
    norm1: CudaTensor,
    /// Rows `[q | k | v]` (the file's per-head `[q|k|v]`, permuted at load).
    qkv: Linear,
    out: Linear,
    scale1: CudaTensor,
    norm2: CudaTensor,
    /// Rows `[up | gate]` (the file's `[gate | up]`, swapped at load) for
    /// [`CudaTensor::swiglu_value_first`].
    ff_in: Linear,
    ff_out: Linear,
    scale2: CudaTensor,
}

/// Pixels in `[0, 1]`, channel-major `[c, f, h, w]`.
#[derive(Debug, Clone)]
pub struct Frames {
    pub c: usize,
    pub f: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
}

pub struct DwdHead {
    pub cfg: SolConfig,
    /// DiT width.
    pub hidden: usize,
    /// AdaLN input width (the curve-form rank).
    pub t_dim: usize,
    /// The DiT's final-norm eps.
    pub eps: f32,
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    expand: Linear,
    layers: Vec<Layer>,
    registers: Vec<f32>,
    norm_out: (CudaTensor, CudaTensor),
    first_proj: Linear,
    proj_out: Linear,
}

fn get(map: &WeightMap, key: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let (s, v) = map.get_f32(key)?;
    if s.iter().product::<usize>() != shape.iter().product::<usize>() {
        return Err(msg(format!("{key}: shape {s:?}, expected {shape:?}")));
    }
    Ok(v)
}

fn tensor(map: &WeightMap, key: &str, shape: &[usize]) -> Result<CudaTensor> {
    CudaTensor::from_vec(get(map, key, shape)?, shape.to_vec())?.to_device()
}

fn linear(map: &WeightMap, key: &str, rows: usize, cols: usize) -> Result<Linear> {
    let w = tensor(map, &format!("{key}.weight"), &[rows, cols])?;
    let b = tensor(map, &format!("{key}.bias"), &[rows])?;
    Linear::from_tensors(w, Some(b))
}

/// `rows` of `w [n, cols]` (and of `b`) in the order `perm`.
fn permuted(w: &[f32], b: &[f32], cols: usize, perm: &[usize]) -> Result<Linear> {
    let wd: Vec<f32> = perm
        .iter()
        .flat_map(|&r| w[r * cols..(r + 1) * cols].iter().copied())
        .collect();
    let bd: Vec<f32> = perm.iter().map(|&r| b[r]).collect();
    Linear::from_tensors(
        CudaTensor::from_vec(wd, vec![perm.len(), cols])?.to_device()?,
        Some(CudaTensor::from_vec(bd, vec![perm.len()])?.to_device()?),
    )
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// One attention batch member: query rows and key / value rows.
struct Win {
    q: Vec<usize>,
    kv: Vec<usize>,
}

impl DwdHead {
    /// From the adapter's tensors (`dwd_norm_out.*`, `dwd_pixel_refiner.*`);
    /// `eps` is the DiT's final-norm eps. The refiner's geometry is the
    /// release's with the file's layer count, sizes read from the shapes.
    pub fn load(map: &WeightMap, eps: f32) -> Result<Self> {
        let layers = adapter_refiner_layers(map);
        if layers == 0 {
            return Err(msg("adapter has no dwd_pixel_refiner.blocks.N layers"));
        }
        let reg = map
            .shape("dwd_pixel_refiner.register_tokens")
            .ok_or_else(|| msg("adapter has no dwd_pixel_refiner.register_tokens"))?;
        let d = *reg.last().ok_or_else(|| msg("register_tokens shape"))?;
        let mut cfg = SolConfig::ultraframe(layers);
        cfg.registers = reg.iter().product::<usize>() / d;
        if d != cfg.dim() {
            // Smaller refiners (the fixtures): 64-wide heads unless that
            // does not divide; the reference's head_dim is in its config.
            return Err(msg(format!(
                "refiner width {d}: use DwdHead::load_with (release width {})",
                cfg.dim()
            )));
        }
        Self::load_with(map, cfg, eps)
    }

    /// [`DwdHead::load`] with an explicit refiner geometry.
    pub fn load_with(map: &WeightMap, cfg: SolConfig, eps: f32) -> Result<Self> {
        if map.has_tensor("dwd_linear_head.weight")
            || map.has_tensor("first_frame_dwd_linear_head.weight")
        {
            return Err(msg(
                "DWD linear heads are not supported (nor by the reference)",
            ));
        }
        let shape = map
            .shape("dwd_norm_out.linear.weight")
            .ok_or_else(|| msg("adapter has no dwd_norm_out.linear.weight"))?;
        if shape.len() != 2 || !shape[0].is_multiple_of(2) {
            return Err(msg(format!(
                "dwd_norm_out.linear.weight is {shape:?}, expected [2·hidden, t_dim]"
            )));
        }
        let (hidden, t_dim) = (shape[0] / 2, shape[1]);
        let d = cfg.dim();
        let (hd, ff) = (cfg.head_dim, cfg.ffn_mult * d);
        let ee = EXPANSION * EXPANSION;
        let p = |k: &str| format!("{REFINER}{k}");
        let qkv_perm: Vec<usize> = (0..3)
            .flat_map(|part| {
                (0..cfg.heads).flat_map(move |h| (0..hd).map(move |c| h * 3 * hd + part * hd + c))
            })
            .collect();
        let ff_perm: Vec<usize> = (ff..2 * ff).chain(0..ff).collect();
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let b = |k: &str| p(&format!("blocks.{l}.{k}"));
            let wq = get(map, &b("attn.to_qkv.weight"), &[3 * d, d])?;
            let bq = get(map, &b("attn.to_qkv.bias"), &[3 * d])?;
            let w1 = get(map, &b("ff.w1.weight"), &[2 * ff, d])?;
            let b1 = get(map, &b("ff.w1.bias"), &[2 * ff])?;
            layers.push(Layer {
                norm1: tensor(map, &b("norm1.weight"), &[d])?,
                qkv: permuted(&wq, &bq, d, &qkv_perm)?,
                out: linear(map, &b("attn.to_out"), d, d)?,
                scale1: tensor(map, &b("scale1"), &[d])?,
                norm2: tensor(map, &b("norm2.weight"), &[d])?,
                ff_in: permuted(&w1, &b1, d, &ff_perm)?,
                ff_out: linear(map, &b("ff.w2"), d, ff)?,
                scale2: tensor(map, &b("scale2"), &[d])?,
            });
        }
        let first_dim = cfg.out_channels * FIRST_FRAMES * cfg.patch * cfg.patch;
        let out_dim = cfg.out_channels * cfg.patch_t * cfg.patch * cfg.patch;
        Ok(Self {
            hidden,
            t_dim,
            eps,
            norm_w: get(map, "dwd_norm_out.linear.weight", &[2 * hidden, t_dim])?,
            norm_b: get(map, "dwd_norm_out.linear.bias", &[2 * hidden])?,
            expand: linear(map, &p("feature_expand"), ee * d, hidden)?,
            registers: get(map, &p("register_tokens"), &[cfg.registers, d])?,
            norm_out: (
                tensor(map, &p("norm_out.weight"), &[d])?,
                tensor(map, &p("norm_out.bias"), &[d])?,
            ),
            first_proj: linear(map, &p("first_frame_proj_out"), first_dim, d)?,
            proj_out: linear(map, &p("proj_out"), out_dim, d)?,
            layers,
            cfg,
        })
    }

    /// `(scale, shift)` of `dwd_norm_out` for the AdaLN input `t_emb`.
    pub fn modulation(&self, t_emb: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        if t_emb.len() != self.t_dim {
            return Err(msg(format!(
                "DWD norm: t_emb of {} values, expected {}",
                t_emb.len(),
                self.t_dim
            )));
        }
        let x: Vec<f32> = t_emb.iter().map(|&v| silu(v)).collect();
        let y: Vec<f32> = (0..2 * self.hidden)
            .map(|o| {
                let row = &self.norm_w[o * self.t_dim..(o + 1) * self.t_dim];
                self.norm_b[o] + row.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>()
            })
            .collect();
        Ok((y[..self.hidden].to_vec(), y[self.hidden..].to_vec()))
    }

    /// `dwd_norm_out` of DiT rows `[n, hidden]`.
    pub fn norm(&self, rows: &CudaTensor, t_emb: &[f32]) -> Result<CudaTensor> {
        let (scale, shift) = self.modulation(t_emb)?;
        let w: Vec<f32> = scale.iter().map(|s| 1.0 + s).collect();
        let w = CudaTensor::from_vec(w, vec![self.hidden])?;
        let b = CudaTensor::from_vec(shift, vec![self.hidden])?;
        rows.layer_norm(self.eps, Some(&w), Some(&b))
    }

    /// The Sol rows of normed DiT rows `[t·h·w, hidden]`: tokens in
    /// `(t, Y, X)` order on the `(t, 2h, 2w)` grid, then every native
    /// block's global rows.
    pub fn expand(
        &self,
        normed: &CudaTensor,
        (t, h, w): (usize, usize, usize),
    ) -> Result<CudaTensor> {
        let d = self.cfg.dim();
        let ee = EXPANSION * EXPANSION;
        let n = t * h * w;
        let parts = self.expand.forward(normed)?.reshape(vec![n * ee, d])?;
        let (gh, gw) = (EXPANSION * h, EXPANSION * w);
        let mut idx = Vec::with_capacity(t * gh * gw);
        for ti in 0..t {
            for yy in 0..gh {
                for xx in 0..gw {
                    let tok = (ti * h + yy / EXPANSION) * w + xx / EXPANSION;
                    idx.push(tok * ee + (yy % EXPANSION) * EXPANSION + xx % EXPANSION);
                }
            }
        }
        let tokens = parts.index_select_rows(&idx)?;
        let sg = self.cfg.globals();
        let nb = t.div_ceil(self.cfg.block);
        let mut g = vec![0.0f32; nb * sg * d];
        for b in 0..nb {
            for k in 0..self.cfg.registers {
                let o = (b * sg + k) * d;
                g[o..o + d].copy_from_slice(&self.registers[k * d..(k + 1) * d]);
            }
        }
        let g = CudaTensor::from_vec(g, vec![nb * sg, d])?.to_device()?;
        CudaTensor::cat(&[&tokens, &g], 0)
    }

    /// RoPE tables `[rows, rot]` for layer `l`: token rows at their position
    /// in the shifted window partition, global rows unrotated.
    fn rope_tables(
        &self,
        l: usize,
        (t, gh, gw): (usize, usize, usize),
        rows: usize,
    ) -> Result<(CudaTensor, CudaTensor)> {
        let cfg = &self.cfg;
        let (s, st) = cfg.shifts(l);
        let r = cfg.rot;
        let half = r / 2;
        let per_axis = r / 6;
        let inv: Vec<f64> = (0..per_axis)
            .map(|k| 1.0 / cfg.theta.powf(k as f64 * 6.0 / r as f64))
            .collect();
        let id = |a: usize, sh: usize, size: usize| {
            ((((a + sh) % size) as f64) + 0.5) / size as f64 * 2.0 - 1.0
        };
        let mut cos = vec![1.0f32; rows * r];
        let mut sin = vec![0.0f32; rows * r];
        let mut ang = vec![0.0f32; half];
        for ti in 0..t {
            let it = id(ti, st, cfg.block);
            for yy in 0..gh {
                let iy = id(yy, s, cfg.window);
                for xx in 0..gw {
                    let ix = id(xx, s, cfg.window);
                    for (a, axis) in [it, iy, ix].into_iter().enumerate() {
                        for (k, f) in inv.iter().enumerate() {
                            ang[a * per_axis + k] = (std::f64::consts::TAU * axis * f) as f32;
                        }
                    }
                    let row = (ti * gh + yy) * gw + xx;
                    for j in 0..r {
                        cos[row * r + j] = ang[j % half].cos();
                        sin[row * r + j] = ang[j % half].sin();
                    }
                }
            }
        }
        Ok((
            CudaTensor::from_vec(cos, vec![rows, r])?.to_device()?,
            CudaTensor::from_vec(sin, vec![rows, r])?.to_device()?,
        ))
    }

    /// Layer `l`'s attention batches: the shifted windows (tokens + the
    /// global rows of the blocks their slab overlaps) and, except on the
    /// last layer, each block's global rows (its tokens + its globals).
    fn windows(&self, l: usize, (t, gh, gw): (usize, usize, usize)) -> Vec<Win> {
        let cfg = &self.cfg;
        let (s, st) = cfg.shifts(l);
        let (tb, ws, sg) = (cfg.block, cfg.window, cfg.globals());
        let n = t * gh * gw;
        let nb = t.div_ceil(tb);
        let ranges = |len: usize, size: usize, sh: usize| -> Vec<(usize, usize)> {
            (0..(len + sh).div_ceil(size))
                .map(|i| {
                    (
                        (i * size).saturating_sub(sh),
                        ((i + 1) * size - sh).min(len),
                    )
                })
                .filter(|(a, b)| b > a)
                .collect()
        };
        let globals = |b: usize| (n + b * sg..n + (b + 1) * sg).collect::<Vec<_>>();
        let mut wins = Vec::new();
        for (t0, t1) in ranges(t, tb, st) {
            let (b0, b1) = (t0 / tb, (t1 - 1) / tb);
            let mut gl = globals(b0);
            if b1 != b0 {
                gl.extend(globals(b1));
            }
            for &(y0, y1) in &ranges(gh, ws, s) {
                for &(x0, x1) in &ranges(gw, ws, s) {
                    let mut q = Vec::with_capacity((t1 - t0) * (y1 - y0) * (x1 - x0));
                    for ti in t0..t1 {
                        for yy in y0..y1 {
                            for xx in x0..x1 {
                                q.push((ti * gh + yy) * gw + xx);
                            }
                        }
                    }
                    let mut kv = q.clone();
                    kv.extend_from_slice(&gl);
                    wins.push(Win { q, kv });
                }
            }
        }
        if l + 1 < cfg.layers {
            for b in 0..nb {
                let toks = (b * tb * gh * gw..((b + 1) * tb).min(t) * gh * gw).chain(globals(b));
                wins.push(Win {
                    q: globals(b),
                    kv: toks.collect(),
                });
            }
        }
        wins
    }

    /// Attention of `wins` over row-major `q`, `k`, `v` `[rows, D]`: rows in
    /// the order of every window's `q`, concatenated, and that order.
    fn attend(
        &self,
        q: &CudaTensor,
        k: &CudaTensor,
        v: &CudaTensor,
        wins: &[Win],
    ) -> Result<(CudaTensor, Vec<usize>)> {
        let (heads, hd) = (self.cfg.heads, self.cfg.head_dim);
        let d = self.cfg.dim();
        let mut groups: BTreeMap<(usize, usize), Vec<&Win>> = BTreeMap::new();
        for w in wins {
            groups.entry((w.q.len(), w.kv.len())).or_default().push(w);
        }
        let mut outs = Vec::with_capacity(groups.len());
        let mut order = Vec::new();
        for ((mq, mk), ws) in groups {
            let nw = ws.len();
            let qi: Vec<usize> = ws.iter().flat_map(|w| w.q.iter().copied()).collect();
            let ki: Vec<usize> = ws.iter().flat_map(|w| w.kv.iter().copied()).collect();
            let bhsd = |x: &CudaTensor, idx: &[usize], m: usize| -> Result<CudaTensor> {
                x.index_select_rows(idx)?
                    .reshape(vec![nw, m, heads, hd])?
                    .permute(&[0, 2, 1, 3])
            };
            let o = sdpa(
                &bhsd(q, &qi, mq)?,
                &bhsd(k, &ki, mk)?,
                &bhsd(v, &ki, mk)?,
                &Plan::dense(None),
            )?;
            outs.push(o.permute(&[0, 2, 1, 3])?.reshape(vec![nw * mq, d])?);
            order.extend(qi);
        }
        let refs: Vec<&CudaTensor> = outs.iter().collect();
        Ok((CudaTensor::cat(&refs, 0)?, order))
    }

    /// q or k `[rows, D]`: per-head RMSNorm (no weight), RoPE.
    fn qk(
        &self,
        x: &CudaTensor,
        ones: &CudaTensor,
        cos: &CudaTensor,
        sin: &CudaTensor,
    ) -> Result<CudaTensor> {
        let (heads, hd) = (self.cfg.heads, self.cfg.head_dim);
        let rows = x.dim(0)?;
        x.reshape(vec![rows, heads, hd])?
            .rms_norm(ones, self.cfg.eps)?
            .reshape(vec![1, rows, heads, hd])?
            .permute(&[0, 2, 1, 3])?
            .rope_half(cos, sin)?
            .permute(&[0, 2, 1, 3])?
            .reshape(vec![rows, heads * hd])
    }

    /// The refiner's layers and final LayerNorm on Sol rows `x` (from
    /// [`DwdHead::expand`]) of a `(t, gh, gw)` grid: the token rows `[t·gh·gw, D]`.
    pub fn refine(&self, mut x: CudaTensor, grid: (usize, usize, usize)) -> Result<CudaTensor> {
        let cfg = &self.cfg;
        let d = cfg.dim();
        let (t, gh, gw) = grid;
        let n = t * gh * gw;
        let rows = n + t.div_ceil(cfg.block) * cfg.globals();
        if x.dim(0)? != rows || x.dim(1)? != d {
            return Err(msg(format!(
                "refiner rows {:?}, expected [{rows}, {d}]",
                x.shape
            )));
        }
        let ones = CudaTensor::ones(&[cfg.head_dim]).to_device()?;
        for (l, layer) in self.layers.iter().enumerate() {
            let last = l + 1 == cfg.layers;
            let (cos, sin) = self.rope_tables(l, grid, rows)?;
            let qkv = layer.qkv.forward(&x.rms_norm(&layer.norm1, cfg.eps)?)?;
            let q = self.qk(&qkv.narrow(1, 0, d)?, &ones, &cos, &sin)?;
            let k = self.qk(&qkv.narrow(1, d, d)?, &ones, &cos, &sin)?;
            let v = qkv.narrow(1, 2 * d, d)?;
            drop(qkv);
            let wins = self.windows(l, grid);
            let (o, order) = self.attend(&q, &k, &v, &wins)?;
            drop((q, k, v));
            let live = if last { n } else { rows };
            let mut inv = vec![usize::MAX; live];
            for (pos, &r) in order.iter().enumerate() {
                inv[r] = pos;
            }
            if inv.contains(&usize::MAX) {
                return Err(msg("refiner windows do not cover every row"));
            }
            let o = o.index_select_rows(&inv)?;
            if last {
                x = x.narrow(0, 0, n)?;
            }
            x = x.add(&layer.out.forward(&o)?.mul(&layer.scale1)?)?;
            // The FFN in row chunks: at 2K the refiner holds ~460k Sol rows,
            // and one pass's `[rows, 2·ffn]` intermediate alone was ~15 GB
            // (out of memory beside the resident DiT on a 96 GB card).
            let xn = x.rms_norm(&layer.norm2, cfg.eps)?;
            let live_rows = xn.dim(0)?;
            let mut parts = Vec::with_capacity(live_rows.div_ceil(FFN_CHUNK));
            for r0 in (0..live_rows).step_by(FFN_CHUNK) {
                let len = FFN_CHUNK.min(live_rows - r0);
                let h = layer
                    .ff_in
                    .forward(&xn.narrow(0, r0, len)?)?
                    .swiglu_value_first()?;
                parts.push(layer.ff_out.forward(&h)?.mul(&layer.scale2)?);
            }
            drop(xn);
            let refs: Vec<&CudaTensor> = parts.iter().collect();
            x = x.add(&CudaTensor::cat(&refs, 0)?)?;
        }
        if cfg.layers == 0 {
            x = x.narrow(0, 0, n)?;
        }
        x.layer_norm(cfg.eps, Some(&self.norm_out.0), Some(&self.norm_out.1))
    }

    /// Frames in `[0, 1]`, `[3, F, 32h, 32w]`, of the DiT's final hidden
    /// states `rows [t·h·w, hidden]` (the target video's tokens in `(t, y,
    /// x)` order) at the AdaLN input `t_emb`.
    pub fn decode(
        &self,
        rows: &CudaTensor,
        (t, h, w): (usize, usize, usize),
        t_emb: &[f32],
    ) -> Result<Frames> {
        if rows.dim(0)? != t * h * w || rows.dim(1)? != self.hidden {
            return Err(msg(format!(
                "DWD head: rows {:?} for a {t}×{h}×{w} grid of width {}",
                rows.shape, self.hidden
            )));
        }
        let normed = self.norm(rows, t_emb)?;
        let x = self.expand(&normed, (t, h, w))?;
        drop(normed);
        let grid = (t, EXPANSION * h, EXPANSION * w);
        let sol = self.refine(x, grid)?;
        self.pixels(&sol, grid)
    }

    /// The projections and colour codec of refined Sol token rows.
    pub fn pixels(&self, sol: &CudaTensor, (t, gh, gw): (usize, usize, usize)) -> Result<Frames> {
        let cfg = &self.cfg;
        let (ps, pt, oc) = (cfg.patch, cfg.patch_t, cfg.out_channels);
        let hw = gh * gw;
        let (ph, pw) = (gh * ps, gw * ps);
        let total = cfg.frames(t);
        let plane = ph * pw;
        let mut data = vec![0.0f32; oc * total * plane];
        let mut f0 = 0;
        for i in 0..t.div_ceil(cfg.block) {
            let (lo, hi) = (i * cfg.block, ((i + 1) * cfg.block).min(t));
            for (proj, first, frames, n) in [
                (&self.first_proj, lo, FIRST_FRAMES, 1),
                (&self.proj_out, lo + 1, pt, hi - lo - 1),
            ] {
                if n == 0 {
                    continue;
                }
                let out = proj.forward(&sol.narrow(0, first * hw, n * hw)?)?;
                let out = out.host_cow()?;
                let width = oc * frames * ps * ps;
                for (r, feat) in out.chunks_exact(width).enumerate() {
                    let (lt, yy, xx) = (r / hw, (r / gw) % gh, r % gw);
                    for c in 0..oc {
                        let (m, s) = (COLOR_MEAN[c % 3], COLOR_STD[c % 3]);
                        for kt in 0..frames {
                            let f = f0 + lt * frames + kt;
                            for kh in 0..ps {
                                let row = ((c * total + f) * ph + yy * ps + kh) * pw + xx * ps;
                                let src = ((c * frames + kt) * ps + kh) * ps;
                                for kw in 0..ps {
                                    let v = feat[src + kw];
                                    data[row + kw] = ((v * s + m).clamp(-1.0, 1.0) + 1.0) * 0.5;
                                }
                            }
                        }
                    }
                }
                f0 += n * frames;
            }
        }
        Ok(Frames {
            c: oc,
            f: total,
            h: ph,
            w: pw,
            data,
        })
    }
}
