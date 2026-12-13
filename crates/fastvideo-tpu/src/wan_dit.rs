//! The Wan 2.1 DiT forward (`WanTransformer3DModel`, diffusers 0.43.0) as one
//! StableHLO program, plus the host-side inputs it takes.
//!
//! Scope: text-to-video, batch 1, dense attention or VSA ([`crate::vsa`],
//! with the checkpoint's `to_gate_compress`), the Diffusers checkpoint
//! layout (`Wan-AI/Wan2.1-T2V-1.3B-Diffusers`, FastWan 1.3B, 14B). Not here:
//! image conditioning (`image_dim` / added K/V), causal masks.
//!
//! Program `main` parameters, in order:
//!
//! | # | name | shape |
//! |---|------|-------|
//! | 0 | latent | `[C_in, F, H, W]` f32 |
//! | 1 | t_freq | `[freq_dim]` f32, [`timestep_freqs`] |
//! | 2 | text | `[text_len, text_dim]` f32 (UMT5 output, zero-padded) |
//! | 3 | rope_cos | `[S, head_dim / 2]` f32, [`rope_tables`] |
//! | 4 | rope_sin | `[S, head_dim / 2]` f32 |
//! | (VSA) 5..9 | tile indices | [`crate::vsa::TilePlan::program_arrays`] |
//! | then | weights | [`weight_specs_for`] order |
//!
//! and one result, the velocity `[C_out, F, H, W]` f32. `S = F/pt · H/ph ·
//! W/pw` tokens. Linear weights (and the patch embedding) take
//! [`DitProgram::weight_elem`]; norms, biases and modulation tables stay f32,
//! as diffusers keeps them (`_keep_in_fp32_modules`). With bf16 weights every
//! matmul runs on bf16 operands with f32 results; norms, softmax and residuals
//! are f32 throughout.
//!
//! Each block is a private function called once per layer; attention runs
//! as a `while` loop over query chunks of `attn_chunk` rows, so the score
//! matrix is `[heads, chunk, keys]`, not `[heads, S, S]` (32760² f32 per head
//! at 480p would not fit any TPU's HBM).

use crate::shlo::{module, Body, Elem, Func, Precision, Ty, Val};
use crate::vsa::{self, TilePlan, VsaConfig, VsaFine, VsaIdx};
use fastvideo_models::wan::WanVideoArchConfig;

/// Shapes and numerics of one compiled forward.
#[derive(Debug, Clone)]
pub struct DitProgram {
    pub arch: WanVideoArchConfig,
    /// Latent frames, height, width (after the VAE).
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    /// Rows of the text input (the checkpoint's `text_len`, 512 for Wan).
    pub text_len: usize,
    /// Element type of the linear weights: f32 (the reference) or bf16.
    pub weight_elem: Elem,
    pub precision: Precision,
    /// Query rows per attention chunk.
    pub attn_chunk: usize,
    /// Self-attention through a fused Pallas flash-attention kernel
    /// (`scripts/tpu/make_flash_attention.py`) instead of the chunk loop.
    pub flash: Option<FlashKernel>,
    /// Self-attention through VSA (takes precedence over `flash`); the
    /// weights then include every block's `to_gate_compress`.
    pub vsa: Option<VsaConfig>,
}

/// Block size of the flash kernel's query / key tiles: the token count is
/// padded to a multiple of it (pad keys masked by segment ids).
pub const FLASH_BLOCK: usize = 512;

/// A TPU flash-attention kernel lowered by jax (a `tpu_custom_call` with a
/// serialized Mosaic body), spliced into the module as the private function
/// `@fv_flash_attn(q, k, v [H, Sp, Dp] bf16, seg [Sp] i32) -> [H, Sp, Dp]
/// bf16` with `sm_scale = 1/√D` of the real head width. Runs on a TPU only
/// (XLA:CPU has no Mosaic).
#[derive(Debug, Clone)]
pub struct FlashKernel {
    /// The function texts (`fv_flash_attn` and its callees).
    pub text: String,
    pub heads: usize,
    /// Padded tokens (a multiple of [`FLASH_BLOCK`]).
    pub seq: usize,
    /// Padded head width (a multiple of 128).
    pub head_dim: usize,
}

impl FlashKernel {
    /// The padded `(seq, head_dim)` a kernel must have for `tokens` tokens
    /// of `head_dim` channels.
    pub fn padded(tokens: usize, head_dim: usize) -> (usize, usize) {
        (
            tokens.div_ceil(FLASH_BLOCK) * FLASH_BLOCK,
            head_dim.div_ceil(128) * 128,
        )
    }

    /// Check a `make_flash_attention.py` output against the shapes it must
    /// take.
    pub fn from_text(
        text: String,
        heads: usize,
        seq: usize,
        head_dim: usize,
    ) -> Result<Self, String> {
        let ty = format!("tensor<{heads}x{seq}x{head_dim}xbf16>");
        let sig = format!(
            "func.func private @fv_flash_attn(%arg0: {ty}, %arg1: {ty}, %arg2: {ty}, %arg3: tensor<{seq}xi32>)"
        );
        if !text.contains(&sig) {
            return Err(format!(
                "the flash kernel does not take {heads} heads x {seq} tokens x {head_dim}: \
                 make it with scripts/tpu/make_flash_attention.py --heads {heads} --seq {seq} \
                 --head-dim {head_dim} --scale-dim <D>"
            ));
        }
        if text.contains("func.func public") || text.contains("module") {
            return Err("the flash kernel text must hold private functions only".into());
        }
        Ok(Self {
            text,
            heads,
            seq,
            head_dim,
        })
    }
}

impl DitProgram {
    /// f32 weights, HIGHEST precision, 1024-row attention chunks.
    pub fn reference(arch: WanVideoArchConfig, frames: usize, height: usize, width: usize) -> Self {
        let text_len = arch.text_len;
        Self {
            arch,
            frames,
            height,
            width,
            text_len,
            weight_elem: Elem::F32,
            precision: Precision::Highest,
            attn_chunk: 1024,
            flash: None,
            vsa: None,
        }
    }

    /// The VSA tiling of this program's patch grid.
    pub fn vsa_plan(&self) -> Result<Option<TilePlan>, String> {
        if self.vsa.is_none() {
            return Ok(None);
        }
        let [f, h, w] = self.patch_grid()?;
        TilePlan::new((f, h, w)).map(Some)
    }

    /// Non-weight parameters before the weights.
    pub fn data_params(&self) -> usize {
        DATA_PARAMS + if self.vsa.is_some() { 4 } else { 0 }
    }

    pub fn patch_grid(&self) -> Result<[usize; 3], String> {
        let [pt, ph, pw] = self.arch.patch_size;
        if !self.frames.is_multiple_of(pt)
            || !self.height.is_multiple_of(ph)
            || !self.width.is_multiple_of(pw)
        {
            return Err(format!(
                "latent {}x{}x{} is not a multiple of the patch {:?}",
                self.frames, self.height, self.width, self.arch.patch_size
            ));
        }
        Ok([self.frames / pt, self.height / ph, self.width / pw])
    }

    pub fn tokens(&self) -> Result<usize, String> {
        let [a, b, c] = self.patch_grid()?;
        Ok(a * b * c)
    }

    pub fn latent_dims(&self) -> [usize; 4] {
        [self.arch.in_channels, self.frames, self.height, self.width]
    }

    pub fn output_dims(&self) -> [usize; 4] {
        [self.arch.out_channels, self.frames, self.height, self.width]
    }

    pub fn validate(&self) -> Result<(), String> {
        let a = &self.arch;
        if a.is_i2v() || a.added_kv_proj_dim.is_some() {
            return Err("the TPU Wan program is T2V only (no image conditioning)".into());
        }
        if a.causal {
            return Err("the TPU Wan program has no causal mask".into());
        }
        if !a.attention_head_dim.is_multiple_of(2) {
            return Err("RoPE needs an even head dimension".into());
        }
        if self.attn_chunk == 0 {
            return Err("attn_chunk must be positive".into());
        }
        if let Some(k) = &self.flash {
            let (sp, dp) = FlashKernel::padded(self.tokens()?, a.attention_head_dim);
            if (k.heads, k.seq, k.head_dim) != (a.num_attention_heads, sp, dp) {
                return Err(format!(
                    "flash kernel for {}x{}x{}, the program needs {}x{sp}x{dp}",
                    k.heads, k.seq, k.head_dim, a.num_attention_heads
                ));
            }
        }
        if let Some(cfg) = &self.vsa {
            if !(0.0..1.0).contains(&cfg.sparsity) {
                return Err(format!("VSA sparsity {} outside [0, 1)", cfg.sparsity));
            }
            if let VsaFine::Pallas(k) = &cfg.fine {
                let plan = self.vsa_plan()?.expect("vsa set");
                let nb = plan.num_tiles();
                let topk = vsa::topk_for(cfg.sparsity, nb);
                let dp = vsa::VsaKernel::padded_head_dim(a.attention_head_dim);
                if (k.tiles, k.topk, k.head_dim) != (nb, topk, dp) {
                    return Err(format!(
                        "VSA kernel for {} tiles top {} width {}, the program needs {nb} tiles \
                         top {topk} width {dp}",
                        k.tiles, k.topk, k.head_dim
                    ));
                }
            }
        }
        let [f, h, w] = self.patch_grid()?;
        if f.max(h).max(w) > a.rope_max_seq_len {
            return Err(format!(
                "patch grid {f}x{h}x{w} exceeds rope_max_seq_len {}",
                a.rope_max_seq_len
            ));
        }
        Ok(())
    }
}

/// Is a weight a linear (or patch) weight, stored in the program's weight
/// element type? Everything else is f32.
fn is_matmul_weight(name: &str) -> bool {
    name.ends_with(".weight")
        && !name.contains("norm_q")
        && !name.contains("norm_k")
        && !name.contains(".norm2.")
}

/// One weight parameter: Diffusers key and shape.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightSpec {
    pub name: String,
    pub dims: Vec<i64>,
    /// Stored in the program's weight element type (else f32).
    pub matmul: bool,
}

fn spec(name: String, dims: &[usize]) -> WeightSpec {
    let matmul = is_matmul_weight(&name);
    WeightSpec {
        name,
        dims: dims.iter().map(|&d| d as i64).collect(),
        matmul,
    }
}

fn block_specs(a: &WanVideoArchConfig, i: usize, gate: bool) -> Vec<WeightSpec> {
    let d = a.hidden_size();
    let p = |s: &str| format!("blocks.{i}.{s}");
    let mut v = vec![spec(p("scale_shift_table"), &[1, 6, d])];
    for attn in ["attn1", "attn2"] {
        for proj in ["to_q", "to_k", "to_v", "to_out.0"] {
            v.push(spec(p(&format!("{attn}.{proj}.weight")), &[d, d]));
            v.push(spec(p(&format!("{attn}.{proj}.bias")), &[d]));
        }
        v.push(spec(p(&format!("{attn}.norm_q.weight")), &[d]));
        v.push(spec(p(&format!("{attn}.norm_k.weight")), &[d]));
    }
    v.push(spec(p("norm2.weight"), &[d]));
    v.push(spec(p("norm2.bias"), &[d]));
    v.push(spec(p("ffn.net.0.proj.weight"), &[a.ffn_dim, d]));
    v.push(spec(p("ffn.net.0.proj.bias"), &[a.ffn_dim]));
    v.push(spec(p("ffn.net.2.weight"), &[d, a.ffn_dim]));
    v.push(spec(p("ffn.net.2.bias"), &[d]));
    if gate {
        v.push(spec(p("to_gate_compress.weight"), &[d, d]));
        v.push(spec(p("to_gate_compress.bias"), &[d]));
    }
    v
}

const BLOCK_WEIGHTS: usize = 1 + 2 * (8 + 2) + 2 + 4;

fn block_weights(gate: bool) -> usize {
    BLOCK_WEIGHTS + if gate { 2 } else { 0 }
}

/// Every weight a dense program takes (see [`weight_specs_for`]).
pub fn weight_specs(a: &WanVideoArchConfig) -> Vec<WeightSpec> {
    specs_with(a, false)
}

/// Every weight `p` takes, in parameter order: the embedders, each block's
/// weights ([`block_specs`] order, with `to_gate_compress` under VSA), the
/// head.
pub fn weight_specs_for(p: &DitProgram) -> Vec<WeightSpec> {
    specs_with(&p.arch, p.vsa.is_some())
}

fn specs_with(a: &WanVideoArchConfig, gate: bool) -> Vec<WeightSpec> {
    let d = a.hidden_size();
    let [pt, ph, pw] = a.patch_size;
    let mut v = vec![
        spec(
            "patch_embedding.weight".into(),
            &[d, a.in_channels, pt, ph, pw],
        ),
        spec("patch_embedding.bias".into(), &[d]),
        spec(
            "condition_embedder.time_embedder.linear_1.weight".into(),
            &[d, a.freq_dim],
        ),
        spec(
            "condition_embedder.time_embedder.linear_1.bias".into(),
            &[d],
        ),
        spec(
            "condition_embedder.time_embedder.linear_2.weight".into(),
            &[d, d],
        ),
        spec(
            "condition_embedder.time_embedder.linear_2.bias".into(),
            &[d],
        ),
        spec("condition_embedder.time_proj.weight".into(), &[6 * d, d]),
        spec("condition_embedder.time_proj.bias".into(), &[6 * d]),
        spec(
            "condition_embedder.text_embedder.linear_1.weight".into(),
            &[d, a.text_dim],
        ),
        spec(
            "condition_embedder.text_embedder.linear_1.bias".into(),
            &[d],
        ),
        spec(
            "condition_embedder.text_embedder.linear_2.weight".into(),
            &[d, d],
        ),
        spec(
            "condition_embedder.text_embedder.linear_2.bias".into(),
            &[d],
        ),
    ];
    for i in 0..a.num_layers {
        v.extend(block_specs(a, i, gate));
    }
    v.push(spec("scale_shift_table".into(), &[1, 2, d]));
    v.push(spec(
        "proj_out.weight".into(),
        &[a.out_channels * pt * ph * pw, d],
    ));
    v.push(spec(
        "proj_out.bias".into(),
        &[a.out_channels * pt * ph * pw],
    ));
    v
}

/// Number of non-weight parameters before the weights.
pub const DATA_PARAMS: usize = 5;

// ---- graph helpers ----------------------------------------------------------

struct Ctx {
    elem: Elem,
    precision: Precision,
    eps: f32,
}

impl Ctx {
    /// `x @ wᵀ + b` for `x [N, in]`, `w [out, in]`: f32 result.
    fn linear(&self, b: &mut Body, x: &Val, w: &Val, bias: &Val) -> Val {
        let xin = b.convert(x, w.elem());
        let y = b.dot_general(&xin, w, &[], &[], &[1], &[1], Elem::F32, self.precision);
        let n = y.dims()[0];
        let bb = b.broadcast_in_dim(bias, &[n, bias.dims()[0]], &[1]);
        b.add(&y, &bb)
    }

    /// Row-wise mean over the last axis of a 2-D value, broadcast back.
    fn row_mean(b: &mut Body, x: &Val) -> Val {
        let [n, d] = [x.dims()[0], x.dims()[1]];
        let s = b.reduce_sum(x, &[1]);
        let m = b.scale(&s, 1.0 / d as f32);
        b.broadcast_in_dim(&m, &[n, d], &[0])
    }

    /// `FP32LayerNorm` without affine parameters (biased variance).
    fn layer_norm(&self, b: &mut Body, x: &Val) -> Val {
        let mean = Self::row_mean(b, x);
        let xc = b.sub(x, &mean);
        let sq = b.mul(&xc, &xc);
        let var = Self::row_mean(b, &sq);
        let ve = b.add_scalar(&var, self.eps);
        let r = b.rsqrt(&ve);
        b.mul(&xc, &r)
    }

    fn layer_norm_affine(&self, b: &mut Body, x: &Val, w: &Val, bias: &Val) -> Val {
        let y = self.layer_norm(b, x);
        let dims = y.dims().to_vec();
        let wb = b.broadcast_in_dim(w, &dims, &[1]);
        let bb = b.broadcast_in_dim(bias, &dims, &[1]);
        let y = b.mul(&y, &wb);
        b.add(&y, &bb)
    }

    /// `torch.nn.RMSNorm` over the last axis with weight `w`.
    fn rms_norm(&self, b: &mut Body, x: &Val, w: &Val) -> Val {
        let sq = b.mul(x, x);
        let ms = Self::row_mean(b, &sq);
        let me = b.add_scalar(&ms, self.eps);
        let r = b.rsqrt(&me);
        let y = b.mul(x, &r);
        let dims = y.dims().to_vec();
        let wb = b.broadcast_in_dim(w, &dims, &[1]);
        b.mul(&y, &wb)
    }

    fn silu(b: &mut Body, x: &Val) -> Val {
        let s = b.logistic(x);
        b.mul(x, &s)
    }

    /// `gelu(approximate="tanh")`.
    fn gelu_tanh(b: &mut Body, x: &Val) -> Val {
        let x2 = b.mul(x, x);
        let x3 = b.mul(&x2, x);
        let k = b.scale(&x3, 0.044715);
        let inner = b.add(x, &k);
        let inner = b.scale(&inner, (2.0f64 / std::f64::consts::PI).sqrt() as f32);
        let t = b.tanh(&inner);
        let t1 = b.add_scalar(&t, 1.0);
        let hx = b.scale(x, 0.5);
        b.mul(&hx, &t1)
    }

    /// Interleaved-pair RoPE (diffusers `apply_rotary_emb`): `x [S, H, D]`,
    /// `cos` / `sin` `[S, D/2]`.
    fn rope(b: &mut Body, x: &Val, cos: &Val, sin: &Val) -> Val {
        let [s, h, d] = [x.dims()[0], x.dims()[1], x.dims()[2]];
        let half = d / 2;
        let x4 = b.reshape(x, &[s, h, half, 2]);
        let x1 = b.slice(&x4, &[0, 0, 0, 0], &[s, h, half, 1]);
        let x2 = b.slice(&x4, &[0, 0, 0, 1], &[s, h, half, 2]);
        let x1 = b.reshape(&x1, &[s, h, half]);
        let x2 = b.reshape(&x2, &[s, h, half]);
        let c = b.broadcast_in_dim(cos, &[s, h, half], &[0, 2]);
        let sn = b.broadcast_in_dim(sin, &[s, h, half], &[0, 2]);
        let a = b.mul(&x1, &c);
        let bb = b.mul(&x2, &sn);
        let o1 = b.sub(&a, &bb);
        let a = b.mul(&x1, &sn);
        let bb = b.mul(&x2, &c);
        let o2 = b.add(&a, &bb);
        let o1 = b.reshape(&o1, &[s, h, half, 1]);
        let o2 = b.reshape(&o2, &[s, h, half, 1]);
        let o = b.concatenate(&[&o1, &o2], 3);
        b.reshape(&o, &[s, h, d])
    }

    /// `softmax(q kᵀ / √d) v` for `q [H, Sq, D]`, `k, v [H, Sk, D]` →
    /// `[H, Sq, D]` f32.
    fn sdpa(&self, b: &mut Body, q: &Val, k: &Val, v: &Val) -> Val {
        let d = q.dims()[2];
        let qe = b.convert(q, self.elem);
        let ke = b.convert(k, self.elem);
        let s = b.dot_general(&qe, &ke, &[0], &[0], &[2], &[2], Elem::F32, self.precision);
        let s = b.scale(&s, 1.0 / (d as f32).sqrt());
        let dims = s.dims().to_vec();
        let m = b.reduce_max(&s, &[2]);
        let m = b.broadcast_in_dim(&m, &dims, &[0, 1]);
        let e = b.sub(&s, &m);
        let e = b.exp(&e);
        let z = b.reduce_sum(&e, &[2]);
        let z = b.broadcast_in_dim(&z, &dims, &[0, 1]);
        let p = b.div(&e, &z);
        let pe = b.convert(&p, self.elem);
        let ve = b.convert(v, self.elem);
        b.dot_general(&pe, &ve, &[0], &[0], &[2], &[1], Elem::F32, self.precision)
    }

    /// Self-attention through the spliced flash kernel: `q, k, v [S, H, D]`
    /// f32 → `[S, H·D]` f32. Tokens are padded to `seq` (segment 0, masked
    /// from the real tokens' segment 1), heads to `head_dim` with zeros
    /// (which leave `q·k` unchanged; the kernel scales by the real width).
    fn flash_attention(b: &mut Body, q: &Val, k: &Val, v: &Val, seq: i64, dp: i64) -> Val {
        let [s, h, d] = [q.dims()[0], q.dims()[1], q.dims()[2]];
        let prep = |b: &mut Body, x: &Val| {
            let x = b.transpose(x, &[1, 0, 2]);
            let x = b.pad_zero(&x, &[0, 0, 0], &[0, seq - s, dp - d]);
            b.convert(&x, Elem::Bf16)
        };
        let qp = prep(b, q);
        let kp = prep(b, k);
        let vp = prep(b, v);
        let idx = b.iota(Elem::I32, &[seq], 0);
        let lim = b.splat_elem(s as f32, Elem::I32, &[seq]);
        let real = b.compare_lt(&idx, &lim);
        let seg = b.convert(&real, Elem::I32);
        let o = b.call(
            "fv_flash_attn",
            &[&qp, &kp, &vp, &seg],
            Ty::new(Elem::Bf16, &[h, seq, dp]),
        );
        let o = b.convert(&o, Elem::F32);
        let o = b.slice(&o, &[0, 0, 0], &[h, s, d]);
        let o = b.transpose(&o, &[1, 0, 2]);
        b.reshape(&o, &[s, h * d])
    }

    /// Attention over heads with query chunking: `q [S, H, D]`,
    /// `k, v [L, H, D]` → `[S, H·D]`.
    fn attention(&self, b: &mut Body, q: &Val, k: &Val, v: &Val, chunk: usize) -> Val {
        let [s, h, d] = [q.dims()[0], q.dims()[1], q.dims()[2]];
        let qt = b.transpose(q, &[1, 0, 2]);
        let kt = b.transpose(k, &[1, 0, 2]);
        let vt = b.transpose(v, &[1, 0, 2]);
        let c = chunk as i64;
        let out = if s <= c {
            self.sdpa(b, &qt, &kt, &vt)
        } else {
            let n = (s + c - 1) / c;
            let sp = n * c;
            let qp = b.pad_zero(&qt, &[0, 0, 0], &[0, sp - s, 0]);
            let acc = b.splat(0.0, &[h, sp, d]);
            let i0 = b.const_i32(0);
            let nn = b.const_i32(n as i32);
            let res = b.while_loop(
                &[&i0, &acc, &qp, &kt, &vt, &nn],
                |r, a| r.compare_lt(&a[0], &a[5]),
                |r, a| {
                    let (i, acc, qp, kt, vt, nn) = (&a[0], &a[1], &a[2], &a[3], &a[4], &a[5]);
                    let cc = r.const_i32(c as i32);
                    let row = r.mul(i, &cc);
                    let z = r.const_i32(0);
                    let qi = r.dynamic_slice(qp, &[&z, &row, &z], &[h, c, d]);
                    let oi = self.sdpa(r, &qi, kt, vt);
                    let acc = r.dynamic_update_slice(acc, &oi, &[&z, &row, &z]);
                    let one = r.const_i32(1);
                    let i1 = r.add(i, &one);
                    vec![i1, acc, qp.clone(), kt.clone(), vt.clone(), nn.clone()]
                },
            );
            b.slice(&res[1], &[0, 0, 0], &[h, s, d])
        };
        let o = b.transpose(&out, &[1, 0, 2]);
        b.reshape(&o, &[s, h * d])
    }

    /// Row `i` of a `[6|2, D]` modulation table, broadcast to `[S, D]`.
    fn mod_row(b: &mut Body, table: &Val, i: i64, s: i64) -> Val {
        let d = table.dims()[1];
        let r = b.slice(table, &[i, 0], &[i + 1, d]);
        let r = b.reshape(&r, &[d]);
        b.broadcast_in_dim(&r, &[s, d], &[1])
    }

    /// `norm(x) * (1 + scale) + shift`.
    fn modulate(b: &mut Body, n: &Val, shift: &Val, scale: &Val) -> Val {
        let s1 = b.add_scalar(scale, 1.0);
        let y = b.mul(n, &s1);
        b.add(&y, shift)
    }
}

fn block_function(p: &DitProgram, s: i64) -> String {
    let a = &p.arch;
    let d = a.hidden_size() as i64;
    let heads = a.num_attention_heads as i64;
    let hd = a.attention_head_dim as i64;
    let l = p.text_len as i64;
    let ctx = Ctx {
        elem: p.weight_elem,
        precision: p.precision,
        eps: a.eps,
    };
    let mut f = Func::new("wan_block", false);
    let x = f.param(Ty::f32(&[s, d]));
    let text = f.param(Ty::f32(&[l, d]));
    let tproj = f.param(Ty::f32(&[6, d]));
    let cos = f.param(Ty::f32(&[s, hd / 2]));
    let sin = f.param(Ty::f32(&[s, hd / 2]));
    let idx = vsa_params(&mut f, p);
    let w: Vec<Val> = block_specs(a, 0, p.vsa.is_some())
        .into_iter()
        .map(|ws| {
            let elem = if ws.matmul { p.weight_elem } else { Elem::F32 };
            f.param(Ty::new(elem, &ws.dims))
        })
        .collect();
    assert_eq!(w.len(), block_weights(p.vsa.is_some()));
    let b = &mut f.body;
    // w: [table, attn1 (q w,b k w,b v w,b o w,b nq nk), attn2 (same), norm2 w b, ffn0 w b, ffn2 w b]
    let table = b.reshape(&w[0], &[6, d]);
    let m = b.add(&table, &tproj);
    let shift_msa = Ctx::mod_row(b, &m, 0, s);
    let scale_msa = Ctx::mod_row(b, &m, 1, s);
    let gate_msa = Ctx::mod_row(b, &m, 2, s);
    let c_shift = Ctx::mod_row(b, &m, 3, s);
    let c_scale = Ctx::mod_row(b, &m, 4, s);
    let c_gate = Ctx::mod_row(b, &m, 5, s);

    // self-attention
    let n1 = ctx.layer_norm(b, &x);
    let n1 = Ctx::modulate(b, &n1, &shift_msa, &scale_msa);
    let a1 = &w[1..11];
    let q = ctx.linear(b, &n1, &a1[0], &a1[1]);
    let k = ctx.linear(b, &n1, &a1[2], &a1[3]);
    let v = ctx.linear(b, &n1, &a1[4], &a1[5]);
    let q = ctx.rms_norm(b, &q, &a1[8]);
    let k = ctx.rms_norm(b, &k, &a1[9]);
    let q = b.reshape(&q, &[s, heads, hd]);
    let k = b.reshape(&k, &[s, heads, hd]);
    let v = b.reshape(&v, &[s, heads, hd]);
    let q = Ctx::rope(b, &q, &cos, &sin);
    let k = Ctx::rope(b, &k, &cos, &sin);
    let o = match (&p.vsa, &idx, &p.flash) {
        (Some(cfg), Some(ix), _) => {
            let gate = ctx.linear(b, &n1, &w[27], &w[28]);
            let ix = VsaIdx {
                slot_src: &ix[0],
                token_slot: &ix[1],
                tile_of_token: &ix[2],
                counts: &ix[3],
            };
            vsa::attention(b, &q, &k, &v, &gate, &ix, cfg, ctx.elem, ctx.precision)
        }
        (_, _, Some(fk)) => Ctx::flash_attention(b, &q, &k, &v, fk.seq as i64, fk.head_dim as i64),
        _ => ctx.attention(b, &q, &k, &v, p.attn_chunk),
    };
    let o = ctx.linear(b, &o, &a1[6], &a1[7]);
    let og = b.mul(&o, &gate_msa);
    let x = b.add(&x, &og);

    // cross-attention (norm2 with affine: cross_attn_norm = true)
    let n2 = ctx.layer_norm_affine(b, &x, &w[21], &w[22]);
    let a2 = &w[11..21];
    let q = ctx.linear(b, &n2, &a2[0], &a2[1]);
    let k = ctx.linear(b, &text, &a2[2], &a2[3]);
    let v = ctx.linear(b, &text, &a2[4], &a2[5]);
    let q = ctx.rms_norm(b, &q, &a2[8]);
    let k = ctx.rms_norm(b, &k, &a2[9]);
    let q = b.reshape(&q, &[s, heads, hd]);
    let k = b.reshape(&k, &[l, heads, hd]);
    let v = b.reshape(&v, &[l, heads, hd]);
    let o = ctx.attention(b, &q, &k, &v, p.attn_chunk);
    let o = ctx.linear(b, &o, &a2[6], &a2[7]);
    let x = b.add(&x, &o);

    // feed-forward
    let n3 = ctx.layer_norm(b, &x);
    let n3 = Ctx::modulate(b, &n3, &c_shift, &c_scale);
    let hdn = ctx.linear(b, &n3, &w[23], &w[24]);
    let hdn = Ctx::gelu_tanh(b, &hdn);
    let ff = ctx.linear(b, &hdn, &w[25], &w[26]);
    let fg = b.mul(&ff, &c_gate);
    let x = b.add(&x, &fg);
    f.finish(&[&x])
}

/// The VSA index parameters of a function, when `p` runs VSA.
fn vsa_params(f: &mut Func, p: &DitProgram) -> Option<Vec<Val>> {
    let plan = p.vsa_plan().expect("validated")?;
    Some(
        plan.program_dims()
            .iter()
            .map(|&n| f.param(Ty::new(Elem::I32, &[n as i64])))
            .collect(),
    )
}

/// The types of `p`'s parameters, in order (data, VSA indices, weights).
fn param_types(p: &DitProgram) -> Result<Vec<Ty>, String> {
    let a = &p.arch;
    let s = p.tokens()? as i64;
    let hd = a.attention_head_dim as i64;
    let mut v = vec![
        Ty::f32(&p.latent_dims().map(|v| v as i64)),
        Ty::f32(&[a.freq_dim as i64]),
        Ty::f32(&[p.text_len as i64, a.text_dim as i64]),
        Ty::f32(&[s, hd / 2]),
        Ty::f32(&[s, hd / 2]),
    ];
    if let Some(plan) = p.vsa_plan()? {
        v.extend(
            plan.program_dims()
                .iter()
                .map(|&n| Ty::new(Elem::I32, &[n as i64])),
        );
    }
    for ws in weight_specs_for(p) {
        let elem = if ws.matmul { p.weight_elem } else { Elem::F32 };
        v.push(Ty::new(elem, &ws.dims));
    }
    Ok(v)
}

/// The private functions every module of `p` holds: `wan_forward` (the
/// whole forward, `main`'s parameters → velocity), `wan_block` and the
/// spliced kernels.
fn shared_functions(p: &DitProgram) -> Result<Vec<String>, String> {
    let s = p.tokens()? as i64;
    let mut funcs = vec![forward_function(p)?, block_function(p, s)];
    if let Some(VsaConfig {
        fine: VsaFine::Pallas(k),
        ..
    }) = &p.vsa
    {
        funcs.push(k.text.clone());
    } else if let Some(k) = &p.flash {
        funcs.push(k.text.clone());
    }
    Ok(funcs)
}

/// The whole module (`main` → `wan_forward` → `wan_block`).
pub fn build(p: &DitProgram) -> Result<String, String> {
    p.validate()?;
    let mut f = Func::new("main", true);
    let params: Vec<Val> = param_types(p)?.into_iter().map(|t| f.param(t)).collect();
    let refs: Vec<&Val> = params.iter().collect();
    let out = f.body.call(
        "wan_forward",
        &refs,
        Ty::f32(&p.output_dims().map(|v| v as i64)),
    );
    let mut funcs = vec![f.finish(&[&out])];
    funcs.extend(shared_functions(p)?);
    Ok(module("wan_dit", &funcs))
}

/// FastWan's DMD sampler on the device: one program runs every step.
///
/// `main(latent, noise [n, C, F, H, W], t_freqs [n, freq_dim], sigma [n],
/// sigma_next [n], text, rope_cos, rope_sin, (VSA indices), weights...)` →
/// the final latents. Step `i`: `v = forward(x, t_freqs[i])`, `x0 = x −
/// sigma[i]·v`, `x = (1 − sigma_next[i])·x0 + sigma_next[i]·noise[i]`; the
/// last step passes `sigma_next = 0` and zero noise, which leaves `x0`.
pub fn build_dmd(p: &DitProgram, steps: usize) -> Result<String, String> {
    p.validate()?;
    if steps == 0 {
        return Err("a DMD program needs at least one step".into());
    }
    let a = &p.arch;
    let ld = p.latent_dims().map(|v| v as i64);
    let n = steps as i64;
    let types = param_types(p)?;
    let mut f = Func::new("main", true);
    let latent = f.param(types[0].clone());
    let mut nd = vec![n];
    nd.extend_from_slice(&ld);
    let noise = f.param(Ty::f32(&nd));
    let tfreqs = f.param(Ty::f32(&[n, a.freq_dim as i64]));
    let sig = f.param(Ty::f32(&[n]));
    let sig_next = f.param(Ty::f32(&[n]));
    // everything after the latent and t_freq: text, rope, indices, weights
    let rest: Vec<Val> = types[2..].iter().map(|t| f.param(t.clone())).collect();
    let b = &mut f.body;
    let i0 = b.const_i32(0);
    let nn = b.const_i32(n as i32);
    let mut carried: Vec<&Val> = vec![&i0, &latent, &noise, &tfreqs, &sig, &sig_next, &nn];
    carried.extend(rest.iter());
    let out_ty = Ty::f32(&ld);
    let fd = a.freq_dim as i64;
    let res = b.while_loop(
        &carried,
        |r, c| r.compare_lt(&c[0], &c[6]),
        |r, c| {
            let (i, x, noise, tfreqs, sig, sig_next) = (&c[0], &c[1], &c[2], &c[3], &c[4], &c[5]);
            let z = r.const_i32(0);
            let tf = r.dynamic_slice(tfreqs, &[i, &z], &[1, fd]);
            let tf = r.reshape(&tf, &[fd]);
            let mut ins: Vec<&Val> = vec![x, &tf];
            ins.extend(c[7..].iter());
            let v = r.call("wan_forward", &ins, out_ty.clone());
            let s = r.dynamic_slice(sig, &[i], &[1]);
            let s = r.reshape(&s, &[]);
            let s = r.broadcast_in_dim(&s, &ld, &[]);
            let sn = r.dynamic_slice(sig_next, &[i], &[1]);
            let sn = r.reshape(&sn, &[]);
            let sn = r.broadcast_in_dim(&sn, &ld, &[]);
            let sv = r.mul(&s, &v);
            let x0 = r.sub(x, &sv);
            let zs: Vec<Val> = (0..ld.len()).map(|_| r.const_i32(0)).collect();
            let mut starts: Vec<&Val> = vec![i];
            starts.extend(zs.iter());
            let mut sz = vec![1];
            sz.extend_from_slice(&ld);
            let e = r.dynamic_slice(noise, &starts, &sz);
            let e = r.reshape(&e, &ld);
            let one = r.splat(1.0, &ld);
            let keep = r.sub(&one, &sn);
            let a1 = r.mul(&keep, &x0);
            let a2 = r.mul(&sn, &e);
            let xn = r.add(&a1, &a2);
            let o = r.const_i32(1);
            let i1 = r.add(i, &o);
            let mut next = vec![i1, xn];
            next.extend(c[2..].iter().cloned());
            next
        },
    );
    let mut funcs = vec![f.finish(&[&res[1]])];
    funcs.extend(shared_functions(p)?);
    Ok(module("wan_dmd", &funcs))
}

/// `wan_forward`: the forward graph as a private function.
fn forward_function(p: &DitProgram) -> Result<String, String> {
    let a = &p.arch;
    let [fp, hp, wp] = p.patch_grid()?.map(|v| v as i64);
    let [pt, ph, pw] = a.patch_size.map(|v| v as i64);
    let s = fp * hp * wp;
    let d = a.hidden_size() as i64;
    let hd = a.attention_head_dim as i64;
    let cin = a.in_channels as i64;
    let cout = a.out_channels as i64;
    let ctx = Ctx {
        elem: p.weight_elem,
        precision: p.precision,
        eps: a.eps,
    };

    let mut f = Func::new("wan_forward", false);
    let latent = f.param(Ty::f32(&p.latent_dims().map(|v| v as i64)));
    let t_freq = f.param(Ty::f32(&[a.freq_dim as i64]));
    let text = f.param(Ty::f32(&[p.text_len as i64, a.text_dim as i64]));
    let cos = f.param(Ty::f32(&[s, hd / 2]));
    let sin = f.param(Ty::f32(&[s, hd / 2]));
    assert_eq!(f.num_params(), DATA_PARAMS);
    let idx = vsa_params(&mut f, p);
    assert_eq!(f.num_params(), p.data_params());
    let specs = weight_specs_for(p);
    let w: Vec<Val> = specs
        .iter()
        .map(|ws| {
            let elem = if ws.matmul { p.weight_elem } else { Elem::F32 };
            f.param(Ty::new(elem, &ws.dims))
        })
        .collect();
    let b = &mut f.body;

    // patch embedding: Conv3d with kernel = stride = patch, as one matmul
    let k = cin * pt * ph * pw;
    let x = b.reshape(&latent, &[cin, fp, pt, hp, ph, wp, pw]);
    let x = b.transpose(&x, &[1, 3, 5, 0, 2, 4, 6]);
    let x = b.reshape(&x, &[s, k]);
    let pw_ = b.reshape(&w[0], &[d, k]);
    let mut x = ctx.linear(b, &x, &pw_, &w[1]);

    // condition embedder
    let tf = b.reshape(&t_freq, &[1, a.freq_dim as i64]);
    let temb = ctx.linear(b, &tf, &w[2], &w[3]);
    let temb = Ctx::silu(b, &temb);
    let temb = ctx.linear(b, &temb, &w[4], &w[5]);
    let ts = Ctx::silu(b, &temb);
    let tproj = ctx.linear(b, &ts, &w[6], &w[7]);
    let tproj = b.reshape(&tproj, &[6, d]);
    let te = ctx.linear(b, &text, &w[8], &w[9]);
    let te = Ctx::gelu_tanh(b, &te);
    let te = ctx.linear(b, &te, &w[10], &w[11]);

    // blocks
    let first = 12;
    let bw = block_weights(p.vsa.is_some());
    for i in 0..a.num_layers {
        let base = first + i * bw;
        let mut ins: Vec<&Val> = vec![&x, &te, &tproj, &cos, &sin];
        if let Some(ix) = &idx {
            ins.extend(ix.iter());
        }
        ins.extend(w[base..base + bw].iter());
        x = b.call("wan_block", &ins, Ty::f32(&[s, d]));
    }

    // head
    let hb = first + a.num_layers * bw;
    let table = b.reshape(&w[hb], &[2, d]);
    let tb = b.broadcast_in_dim(&temb, &[2, d], &[0, 1]);
    let m = b.add(&table, &tb);
    let shift = Ctx::mod_row(b, &m, 0, s);
    let scale = Ctx::mod_row(b, &m, 1, s);
    let n = ctx.layer_norm(b, &x);
    let n = Ctx::modulate(b, &n, &shift, &scale);
    let y = ctx.linear(b, &n, &w[hb + 1], &w[hb + 2]);
    let y = b.reshape(&y, &[fp, hp, wp, pt, ph, pw, cout]);
    let y = b.transpose(&y, &[6, 0, 3, 1, 4, 2, 5]);
    let out = b.reshape(&y, &p.output_dims().map(|v| v as i64));
    assert_eq!(w.len(), hb + 3);

    Ok(f.finish(&[&out]))
}

// ---- host-side inputs -------------------------------------------------------

/// Diffusers `Timesteps(freq_dim, flip_sin_to_cos=True,
/// downscale_freq_shift=0)` for one timestep, in f32 as torch computes it:
/// `[cos(t·e_i) | sin(t·e_i)]` with `e_i = exp(−ln(10000)·i / half)`.
pub fn timestep_freqs(t: f32, freq_dim: usize) -> Vec<f32> {
    let half = freq_dim / 2;
    let ln = -(10000f64.ln()) as f32;
    let mut out = vec![0f32; freq_dim];
    for i in 0..half {
        let e = ((ln * i as f32) / half as f32).exp();
        let arg = t * e;
        out[i] = arg.cos();
        out[half + i] = arg.sin();
    }
    out
}

/// Wan 3-D RoPE (`WanRotaryPosEmbed`): per token `(f, h, w)` in row-major
/// order, the cosines and sines of the frame / height / width frequencies
/// (`t_dim / 2`, `h_dim / 2`, `w_dim / 2` of them; the pair-duplicated tables
/// of diffusers carry each value twice). Computed in f64 like diffusers'
/// buffers, rounded to f32. Returns `(cos, sin)`, each `[S, head_dim / 2]`.
pub fn rope_tables(head_dim: usize, grid: [usize; 3]) -> (Vec<f32>, Vec<f32>) {
    let h_dim = 2 * (head_dim / 6);
    let w_dim = h_dim;
    let t_dim = head_dim - h_dim - w_dim;
    let freqs = |dim: usize| -> Vec<f64> {
        (0..dim / 2)
            .map(|j| 1.0 / 10000f64.powf((2 * j) as f64 / dim as f64))
            .collect()
    };
    let (ft, fh, fw) = (freqs(t_dim), freqs(h_dim), freqs(w_dim));
    let half = head_dim / 2;
    let [nf, nh, nw] = grid;
    let n = nf * nh * nw;
    let mut cos = Vec::with_capacity(n * half);
    let mut sin = Vec::with_capacity(n * half);
    for f in 0..nf {
        for h in 0..nh {
            for w in 0..nw {
                for (pos, fr) in [(f, &ft), (h, &fh), (w, &fw)] {
                    for &fq in fr.iter() {
                        let a = pos as f64 * fq;
                        cos.push(a.cos() as f32);
                        sin.push(a.sin() as f32);
                    }
                }
            }
        }
    }
    debug_assert_eq!(cos.len(), n * half);
    (cos, sin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_program_builds() {
        let p = DitProgram::reference(WanVideoArchConfig::tiny(), 2, 4, 4);
        let text = build(&p).unwrap();
        assert!(text.contains("func.func public @main"));
        assert!(text.contains("func.func private @wan_block"));
        assert_eq!(text.matches("func.call @wan_block").count(), 1);
        assert_eq!(text.matches("func.call @wan_forward").count(), 1);
    }

    fn vsa_program() -> DitProgram {
        // grid 5x8x8 → tiles 2x2x2, partial along time
        let mut p = DitProgram::reference(WanVideoArchConfig::tiny(), 5, 16, 16);
        p.vsa = Some(VsaConfig {
            sparsity: 0.8,
            fine: VsaFine::Xla { chunk: 4 },
        });
        p
    }

    #[test]
    fn vsa_program_takes_indices_and_gates() {
        let p = vsa_program();
        assert_eq!(p.data_params(), DATA_PARAMS + 4);
        let specs = weight_specs_for(&p);
        assert_eq!(
            specs.len(),
            weight_specs(&p.arch).len() + 2 * p.arch.num_layers
        );
        assert!(specs
            .iter()
            .any(|s| s.name == "blocks.0.to_gate_compress.weight" && s.matmul));
        let text = build(&p).unwrap();
        assert!(text.contains("stablehlo.gather"));
        assert!(text.contains("stablehlo.sort"));
        assert!(text.contains("tensor<512xi32>"), "8 tiles x 64 slots");
    }

    #[test]
    fn vsa_pallas_kernel_shape_is_checked() {
        let mut p = vsa_program();
        let text = "  func.func private @fv_vsa_fine(%arg0: tensor<16xi32>, %arg1: tensor<8xi32>, \
                    %arg2: tensor<512x128xbf16>) {\n";
        let k = vsa::VsaKernel::from_text(text.into(), 8, 2, 128).unwrap();
        p.vsa.as_mut().unwrap().fine = VsaFine::Pallas(k.clone());
        let m = build(&p).unwrap();
        assert_eq!(
            m.matches("func.call @fv_vsa_fine").count(),
            p.arch.num_attention_heads
        );
        let mut bad = k;
        bad.topk = 3;
        p.vsa.as_mut().unwrap().fine = VsaFine::Pallas(bad);
        assert!(build(&p).is_err());
    }

    #[test]
    fn dmd_program_loops_over_steps() {
        let p = DitProgram::reference(WanVideoArchConfig::tiny(), 2, 4, 4);
        let text = build_dmd(&p, 3).unwrap();
        assert!(text.contains("module @wan_dmd"));
        assert!(text.contains("stablehlo.while"));
        assert_eq!(text.matches("func.call @wan_forward").count(), 1);
        assert!(build_dmd(&p, 0).is_err());
        let text = build_dmd(&vsa_program(), 3).unwrap();
        assert!(text.contains("stablehlo.sort"));
    }

    /// Writes the tiny DMD programs (dense, VSA) to `$FV_DMD_EMIT` for an
    /// XLA compile check (`run_stablehlo.py --compile-only`).
    #[test]
    #[ignore]
    fn emit_dmd_programs() {
        let Ok(dir) = std::env::var("FV_DMD_EMIT") else {
            return;
        };
        let dir = std::path::Path::new(&dir);
        std::fs::create_dir_all(dir).unwrap();
        let p = DitProgram::reference(WanVideoArchConfig::tiny(), 2, 4, 4);
        std::fs::write(dir.join("dmd_dense.mlir"), build_dmd(&p, 3).unwrap()).unwrap();
        let mut v = vsa_program();
        v.weight_elem = Elem::Bf16;
        v.precision = Precision::Default;
        std::fs::write(dir.join("dmd_vsa.mlir"), build_dmd(&v, 3).unwrap()).unwrap();
        let t = crate::taehv::TaeProgram::new(21, 60, 104);
        std::fs::write(
            dir.join("taehv_480p.mlir"),
            crate::taehv::build(&t).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn chunked_attention_uses_a_loop() {
        let mut p = DitProgram::reference(WanVideoArchConfig::tiny(), 2, 4, 4);
        p.attn_chunk = 3; // 8 tokens → 3 chunks, padded to 9
        let text = build(&p).unwrap();
        assert!(text.contains("stablehlo.while"));
        assert!(text.contains("stablehlo.dynamic_update_slice"));
    }

    #[test]
    fn bf16_weights_are_bf16_params() {
        let mut p = DitProgram::reference(WanVideoArchConfig::tiny(), 2, 4, 4);
        p.weight_elem = Elem::Bf16;
        let text = build(&p).unwrap();
        assert!(text.contains("xbf16>"));
    }

    #[test]
    fn rejects_i2v_and_off_grid() {
        let p = DitProgram::reference(WanVideoArchConfig::i2v_block(), 2, 4, 4);
        assert!(build(&p).is_err());
        let p = DitProgram::reference(WanVideoArchConfig::tiny(), 2, 3, 4);
        assert!(build(&p).is_err());
    }

    /// The parameter list is exactly the checkpoint's tensors (names and
    /// shapes) for Wan2.1-T2V-1.3B-Diffusers (the manifest fastvideo-cudarc
    /// pins).
    #[test]
    fn weights_match_the_1_3b_manifest() {
        let text = include_str!(
            "../../fastvideo-cudarc/src/wan/manifests/wan21_t2v_1_3b_transformer.json"
        );
        let v: serde_json::Value = serde_json::from_str(text).unwrap();
        let tensors = v["tensors"].as_object().unwrap();
        let specs = weight_specs(&WanVideoArchConfig::wan_t2v_1_3b());
        assert_eq!(specs.len(), tensors.len(), "tensor count");
        for s in &specs {
            let t = tensors
                .get(&s.name)
                .unwrap_or_else(|| panic!("{} not in the manifest", s.name));
            let dims: Vec<i64> = t[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d.as_i64().unwrap())
                .collect();
            assert_eq!(dims, s.dims, "{}", s.name);
        }
    }

    #[test]
    fn timestep_freqs_at_zero() {
        let f = timestep_freqs(0.0, 8);
        assert_eq!(f, vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn rope_split_for_head_128() {
        // t / h / w dims 44 / 42 / 42 → 22 + 21 + 21 = 64 pairs per token.
        let (c, s) = rope_tables(128, [2, 3, 4]);
        assert_eq!(c.len(), 24 * 64);
        assert_eq!(s.len(), 24 * 64);
        // token (0,0,0): every angle is 0
        assert!(c[..64].iter().all(|&v| v == 1.0));
        assert!(s[..64].iter().all(|&v| v == 0.0));
        // token (1,0,0): the first frame frequency is 1 rad
        assert_eq!(c[12 * 64], 1f64.cos() as f32);
    }
}
