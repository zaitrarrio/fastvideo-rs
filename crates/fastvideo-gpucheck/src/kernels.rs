//! Kernel-level parity on a live GPU: every NVRTC kernel, cuBLAS and cuDNN
//! path the Wan graph uses, called through its public device wrapper and
//! compared with an independent plain-Rust reference. Also times the two
//! conv3d strategies at VAE sizes and checks that GPU runs refuse to compute
//! on the host.
//!
//! Shapes deliberately include non-power-of-two widths, partial reduction
//! blocks, chunked attention, rank-6 permutes and B=2.

use cudarc::driver::CudaSlice;
#[cfg(feature = "cudnn-ref")]
use fastvideo_cudarc::rt::conv;
use fastvideo_cudarc::rt::device::GemmMath;
use fastvideo_cudarc::rt::fused::Rope;
use fastvideo_cudarc::rt::nn::Linear;
use fastvideo_cudarc::rt::ops::{self, host, BcastOp};
use fastvideo_cudarc::rt::sdpa;
use fastvideo_cudarc::rt::{attn, device, kernels as k, vsa};
use fastvideo_cudarc::CudaTensor;
use serde_json::json;

use crate::metrics::diff;
use crate::mode::Limits;
use crate::rand_weights::randn;
use crate::report::{Report, StageError, StageResult};

mod attn2;
mod attn3;
mod attn_aot;
mod determinism;
mod h3vae;
mod moe_aot;
mod vsa_dc;

fn dev() -> anyhow::Result<std::sync::Arc<device::DeviceContext>> {
    device::global_device().ok_or_else(|| anyhow::anyhow!("no live CUDA device"))
}

fn up(v: &[f32]) -> anyhow::Result<CudaSlice<f32>> {
    Ok(dev()?.stream.memcpy_stod(v)?)
}

fn down(s: &CudaSlice<f32>) -> anyhow::Result<Vec<f32>> {
    Ok(dev()?.stream.memcpy_dtov(s)?)
}

fn t(data: Vec<f32>, shape: &[usize]) -> anyhow::Result<CudaTensor> {
    Ok(CudaTensor::from_vec(data, shape.to_vec())?.to_device()?)
}

fn host_of(x: &CudaTensor) -> anyhow::Result<Vec<f32>> {
    Ok(x.host_cow()?.into_owned())
}

struct Ctx<'r> {
    report: &'r mut Report,
    seed: u64,
    /// `--groups`: run only these (all when `None`).
    only: Option<Vec<String>>,
}

impl Ctx<'_> {
    fn rand(&mut self, n: usize, std: f32) -> Vec<f32> {
        self.seed += 1;
        randn(self.seed, n, std)
    }

    fn cmp(&mut self, name: &str, got: &[f32], want: &[f32], limit: f64) -> StageResult<()> {
        let d = diff(got, want);
        self.report
            .check(name, d.within(limit), d.to_json(), json!({"rel_l2": limit}))
    }
}

// ---- independent references (f64 accumulation, index math) ---------------

fn ref_softmax(x: &[f32], width: usize) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for (row, o) in x.chunks(width).zip(out.chunks_mut(width)) {
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let s: f64 = row.iter().map(|&v| f64::from(v - m).exp()).sum();
        for (oi, &v) in o.iter_mut().zip(row) {
            *oi = (f64::from(v - m).exp() / s) as f32;
        }
    }
    out
}

fn ref_rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let width = w.len();
    let mut out = vec![0.0; x.len()];
    for (row, o) in x.chunks(width).zip(out.chunks_mut(width)) {
        let ms = row
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / width as f64;
        let inv = 1.0 / (ms + f64::from(eps)).sqrt();
        for i in 0..width {
            o[i] = (f64::from(row[i]) * inv) as f32 * w[i];
        }
    }
    out
}

fn ref_layer_norm(x: &[f32], width: usize, affine: Option<(&[f32], &[f32])>, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for (row, o) in x.chunks(width).zip(out.chunks_mut(width)) {
        let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / width as f64;
        let var = row
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / width as f64;
        let inv = 1.0 / (var + f64::from(eps)).sqrt();
        for i in 0..width {
            let y = ((f64::from(row[i]) - mean) * inv) as f32;
            o[i] = match affine {
                Some((w, b)) => y * w[i] + b[i],
                None => y,
            };
        }
    }
    out
}

fn ref_gelu_tanh(v: f32) -> f32 {
    let t = 0.797_884_6 * (v + 0.044715 * v * v * v);
    0.5 * v * (1.0 + t.tanh())
}

/// Row-major `a[m,k] @ b[k,n]`.
fn ref_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let acc: f64 = (0..k)
                .map(|t| f64::from(a[i * k + t]) * f64::from(b[t * n + j]))
                .sum();
            out[i * n + j] = acc as f32;
        }
    }
    out
}

fn transpose2(w: &[f32], r: usize, c: usize) -> Vec<f32> {
    let mut out = vec![0.0; r * c];
    for i in 0..r {
        for j in 0..c {
            out[j * r + i] = w[i * c + j];
        }
    }
    out
}

/// `[bh, sq, d] × [bh, sk, d]` scaled dot-product attention.
#[allow(clippy::too_many_arguments)]
fn ref_sdpa(
    q: &[f32],
    kk: &[f32],
    v: &[f32],
    bh: usize,
    sq: usize,
    sk: usize,
    d: usize,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0; bh * sq * d];
    let mut scores = vec![0.0f32; sk];
    for h in 0..bh {
        for i in 0..sq {
            let qi = &q[(h * sq + i) * d..(h * sq + i + 1) * d];
            for (j, s) in scores.iter_mut().enumerate() {
                let kj = &kk[(h * sk + j) * d..(h * sk + j + 1) * d];
                *s = qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
            }
            let p = ref_softmax(&scores, sk);
            let o = &mut out[(h * sq + i) * d..(h * sq + i + 1) * d];
            for (j, pj) in p.iter().enumerate() {
                let vj = &v[(h * sk + j) * d..(h * sk + j + 1) * d];
                for t in 0..d {
                    o[t] += pj * vj[t];
                }
            }
        }
    }
    out
}

/// Naive 3-D cross-correlation (`kt=1` gives conv2d) with symmetric padding.
#[allow(clippy::too_many_arguments)]
/// [`ref_conv3d`] with groups: each group's channels convolve separately
/// (`w` is `[oc, ic / groups, kt, kh, kw]`), the outputs concatenated along
/// the channel axis per batch.
#[allow(clippy::too_many_arguments)]
fn ref_conv3d_groups(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    (n, ic, it, ih, iw): (usize, usize, usize, usize, usize),
    (oc, kt, kh, kw): (usize, usize, usize, usize),
    pad: (usize, usize, usize),
    stride: (usize, usize, usize),
    groups: usize,
) -> (Vec<f32>, [usize; 3]) {
    let (cg, og) = (ic / groups, oc / groups);
    let (vol, taps) = (it * ih * iw, kt * kh * kw);
    let mut parts = Vec::with_capacity(n * groups);
    let mut dims = [0usize; 3];
    for b in 0..n {
        for g in 0..groups {
            let xg = &x[(b * ic + g * cg) * vol..(b * ic + (g + 1) * cg) * vol];
            let wg = &w[g * og * cg * taps..(g + 1) * og * cg * taps];
            let (y, d) = ref_conv3d(
                xg,
                wg,
                bias.map(|b| &b[g * og..(g + 1) * og]),
                (1, cg, it, ih, iw),
                (og, kt, kh, kw),
                pad,
                stride,
            );
            dims = d;
            parts.push(y);
        }
    }
    (parts.concat(), dims)
}

fn ref_conv3d(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    (n, ic, it, ih, iw): (usize, usize, usize, usize, usize),
    (oc, kt, kh, kw): (usize, usize, usize, usize),
    (pt, ph, pw): (usize, usize, usize),
    (st, sh, sw): (usize, usize, usize),
) -> (Vec<f32>, [usize; 3]) {
    let (ot, oh, ow) = (
        (it + 2 * pt - kt) / st + 1,
        (ih + 2 * ph - kh) / sh + 1,
        (iw + 2 * pw - kw) / sw + 1,
    );
    let mut out = vec![0.0; n * oc * ot * oh * ow];
    for b in 0..n {
        for o in 0..oc {
            for tt in 0..ot {
                for y in 0..oh {
                    for xx in 0..ow {
                        let mut acc = f64::from(bias.map_or(0.0, |bs| bs[o]));
                        for c in 0..ic {
                            for dt in 0..kt {
                                for dy in 0..kh {
                                    for dx in 0..kw {
                                        let (zt, zy, zx) =
                                            (tt * st + dt, y * sh + dy, xx * sw + dx);
                                        if zt < pt
                                            || zy < ph
                                            || zx < pw
                                            || zt - pt >= it
                                            || zy - ph >= ih
                                            || zx - pw >= iw
                                        {
                                            continue;
                                        }
                                        let xi = (((b * ic + c) * it + zt - pt) * ih + zy - ph)
                                            * iw
                                            + zx
                                            - pw;
                                        let wi = (((o * ic + c) * kt + dt) * kh + dy) * kw + dx;
                                        acc += f64::from(x[xi]) * f64::from(w[wi]);
                                    }
                                }
                            }
                        }
                        out[(((b * oc + o) * ot + tt) * oh + y) * ow + xx] = acc as f32;
                    }
                }
            }
        }
    }
    (out, [ot, oh, ow])
}

fn ref_permute(x: &[f32], shape: &[usize], perm: &[usize]) -> Vec<f32> {
    let rank = shape.len();
    let strides: Vec<usize> = (0..rank).map(|i| shape[i + 1..].iter().product()).collect();
    let out_shape: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
    let mut out = vec![0.0; x.len()];
    for (i, o) in out.iter_mut().enumerate() {
        let (mut rem, mut src) = (i, 0usize);
        for k in (0..rank).rev() {
            src += (rem % out_shape[k]) * strides[perm[k]];
            rem /= out_shape[k];
        }
        *o = x[src];
    }
    out
}

// ---- suite ----------------------------------------------------------------

/// Run one kernel group. An error inside a group becomes a failed check, so
/// with `--keep-going` the remaining groups still run.
///
/// `--groups a,b,...` (or, without it, `FV_KERNEL_GROUPS=a,b,...`, which
/// runpod-http.sh forwards through FV_EXTRA_ENV) runs only the named groups.
fn group(
    c: &mut Ctx<'_>,
    name: &str,
    f: impl FnOnce(&mut Ctx<'_>) -> StageResult<()>,
) -> StageResult<()> {
    if c.only
        .as_ref()
        .is_some_and(|o| !o.iter().any(|g| g == name))
    {
        return Ok(());
    }
    match f(c) {
        Err(StageError::Error(e)) => c.report.check(
            format!("{name}/completed"),
            false,
            json!({"error": format!("{e:#}")}),
            json!({}),
        ),
        other => other,
    }
}

pub fn run(report: &mut Report, lim: Limits, seed: u64, groups: Option<&str>) -> StageResult<()> {
    let info = crate::gpu::init("cuda")?;
    report.set("device", &info);
    report.set("limits", lim);
    let math = dev()?.gemm_math;
    report.set("gemm_math", format!("{math:?}"));
    let env_groups = std::env::var("FV_KERNEL_GROUPS").ok();
    let groups = groups.or(env_groups.as_deref());
    let only = groups.map(|g| {
        g.split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
    });
    let mut c = Ctx { report, seed, only };
    let op = lim.op;
    // cuBLAS math: TF32 perturbs F32 results; bf16 compute more so.
    let gemm = op.max(match math {
        GemmMath::F32 => 0.0,
        GemmMath::Tf32 => 2e-3,
        GemmMath::Bf16 => 5e-3,
    });

    group(&mut c, "elementwise", |c| {
        for n in [1usize, 1000, 65_537] {
            let (a, b, z) = (c.rand(n, 1.0), c.rand(n, 1.0), c.rand(n, 1.0));
            let (da, db, dz) = (up(&a)?, up(&b)?, up(&z)?);
            for (kind, name, f) in [
                (
                    ops::ElemBinary::Add,
                    "add",
                    (|x: f32, y: f32| x + y) as fn(f32, f32) -> f32,
                ),
                (ops::ElemBinary::Sub, "sub", |x, y| x - y),
                (ops::ElemBinary::Mul, "mul", |x, y| x * y),
            ] {
                let got = down(&ops::elem_binary_device(&da, &db, kind)?)?;
                let want: Vec<f32> = a.iter().zip(&b).map(|(&x, &y)| f(x, y)).collect();
                c.cmp(&format!("elem_{name}_n{n}"), &got, &want, op)?;
            }
            c.cmp(
                &format!("mul_scalar_n{n}"),
                &down(&ops::mul_scalar_device(&da, -1.75)?)?,
                &a.iter().map(|v| v * -1.75).collect::<Vec<_>>(),
                op,
            )?;
            c.cmp(
                &format!("add_scalar_n{n}"),
                &down(&ops::add_scalar_device(&da, 0.5)?)?,
                &a.iter().map(|v| v + 0.5).collect::<Vec<_>>(),
                op,
            )?;
            let want: Vec<f32> = a.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
            c.cmp(
                &format!("silu_n{n}"),
                &down(&ops::unary_device(&da, ops::ElemUnary::Silu)?)?,
                &want,
                op,
            )?;
            let half = (n / 2).max(1);
            let packed = c.rand(2 * half, 1.0);
            let want = host::swiglu_value_first(&packed, half);
            c.cmp(
                &format!("swiglu_h{half}"),
                &down(&ops::swiglu_value_first_device(&up(&packed)?, half)?)?,
                &want,
                op,
            )?;
            let want: Vec<f32> = a.iter().map(|&v| ref_gelu_tanh(v)).collect();
            c.cmp(
                &format!("gelu_tanh_n{n}"),
                &down(&ops::unary_device(&da, ops::ElemUnary::GeluTanh)?)?,
                &want,
                op,
            )?;
            c.cmp(
                &format!("clamp_n{n}"),
                &down(&ops::clamp_device(&da, -0.3, 0.7)?)?,
                &a.iter().map(|v| v.clamp(-0.3, 0.7)).collect::<Vec<_>>(),
                op,
            )?;
            c.cmp(
                &format!("fill_n{n}"),
                &down(&ops::fill_device(n, 0.25)?)?,
                &vec![0.25; n],
                0.0,
            )?;
            // Five terms: one lincomb3 launch plus one chained launch.
            let coefs = [0.7f32, -1.3, 0.25, 2.0, -0.5];
            let bufs = [&da, &db, &dz, &da, &db];
            let terms: Vec<(f32, &CudaSlice<f32>)> = coefs.iter().copied().zip(bufs).collect();
            let want: Vec<f32> = (0..n)
                .map(|i| {
                    let v = [a[i], b[i], z[i], a[i], b[i]];
                    coefs
                        .iter()
                        .zip(v)
                        .map(|(k, x)| f64::from(*k) * f64::from(x))
                        .sum::<f64>() as f32
                })
                .collect();
            c.cmp(
                &format!("lincomb5_n{n}"),
                &down(&ops::lincomb_device(&terms)?)?,
                &want,
                op,
            )?;
        }
        // LTX latent step in place: the fused kernel against its host twin,
        // bit for bit (tolerance 0), conditioned rows in both states.
        {
            use fastvideo_cudarc::rt::ops::LtxCondSegment;
            use fastvideo_cudarc::rt::tensor::LtxStepConditioning;
            let (rows, width) = (37usize, 128usize);
            let n = rows * width;
            let (x, v, noise) = (c.rand(n, 1.0), c.rand(n, 1.0), c.rand(n, 1.0));
            let clean = c.rand(11 * width, 1.0);
            let segments = vec![
                LtxCondSegment {
                    start: 0,
                    len: 5,
                    mask: 0.0,
                    clean_row: 0,
                },
                LtxCondSegment {
                    start: 20,
                    len: 6,
                    mask: 0.5,
                    clean_row: 5,
                },
            ];
            let cond =
                LtxStepConditioning::new(segments.clone(), t(clean.clone(), &[1, 11, width])?)?;
            for bf16 in [true, false] {
                let mut got = t(x.clone(), &[1, rows, width])?;
                let id = got.storage_id();
                got.euler_step_inplace(
                    &t(v.clone(), &[1, rows, width])?,
                    0.909375,
                    0.725,
                    bf16,
                    Some(&cond),
                )?;
                assert_eq!(got.storage_id(), id, "same latent allocation");
                let mut want = x.clone();
                host::ltx_latent_step_inplace(
                    &mut want,
                    &v,
                    None,
                    Some(&clean),
                    &segments,
                    width,
                    ops::LtxStepParams::euler(0.909375, 0.725, bf16),
                );
                c.cmp(
                    &format!("ltx_euler_inplace_bf16{bf16}"),
                    &host_of(&got)?,
                    &want,
                    0.0,
                )?;
                let mut got = t(x.clone(), &[1, rows, width])?;
                got.ancestral_step_inplace(
                    &t(v.clone(), &[1, rows, width])?,
                    Some(&t(noise.clone(), &[1, rows, width])?),
                    0.909375,
                    0.725,
                    1.0,
                    1.0,
                    bf16,
                    Some(&cond),
                )?;
                let mut want = x.clone();
                host::ltx_latent_step_inplace(
                    &mut want,
                    &v,
                    Some(&noise),
                    Some(&clean),
                    &segments,
                    width,
                    ops::LtxStepParams::ancestral(0.909375, 0.725, 1.0, 1.0, bf16).0,
                );
                c.cmp(
                    &format!("ltx_ancestral_inplace_bf16{bf16}"),
                    &host_of(&got)?,
                    &want,
                    0.0,
                )?;
            }
        }
        // Broadcast binary: trailing repeat, channel broadcast, leading batch.
        for (big_shape, inner, period) in [
            (vec![2usize, 6, 7], 1usize, 42usize),
            (vec![2, 5, 3, 4], 12, 5),
            (vec![3, 4, 5], 1, 5),
        ] {
            let nb: usize = big_shape.iter().product();
            let (big, small) = (
                c.rand(nb, 1.0),
                c.rand(period, 1.0)
                    .iter()
                    .map(|v| v + 2.0)
                    .collect::<Vec<_>>(),
            );
            let (dbig, dsmall) = (up(&big)?, up(&small)?);
            for bop in [
                BcastOp::Add,
                BcastOp::Sub,
                BcastOp::Mul,
                BcastOp::Div,
                BcastOp::RSub,
                BcastOp::RDiv,
            ] {
                let got = down(&ops::bcast_binary_device(
                    &dbig, &dsmall, inner, period, bop,
                )?)?;
                let want: Vec<f32> = (0..nb)
                    .map(|i| bop.apply(big[i], small[(i / inner) % period]))
                    .collect();
                c.cmp(&format!("bcast_{bop:?}_{big_shape:?}"), &got, &want, op)?;
            }
        }
        Ok(())
    })?;

    group(&mut c, "row_reductions", |c| {
        // Widths straddle the 256-thread block and non-powers of 2.
        for (rows, width) in [
            (1usize, 7usize),
            (5, 64),
            (33, 255),
            (3, 256),
            (4, 300),
            (2, 1536),
            (2, 4096),
        ] {
            let x = c.rand(rows * width, 2.0);
            let dx = up(&x)?;
            c.cmp(
                &format!("softmax_{rows}x{width}"),
                &down(&ops::softmax_last_device(&dx, width)?)?,
                &ref_softmax(&x, width),
                op,
            )?;
            // bf16 probabilities for dense attention: same softmax, half the
            // bytes, so it is held to bf16 round-off rather than `op`.
            let got: Vec<f32> = dev()?
                .stream
                .memcpy_dtov(&ops::softmax_last_bf16_device(&dx, width)?)?
                .iter()
                .map(|v: &half::bf16| v.to_f32())
                .collect();
            c.cmp(
                &format!("softmax_bf16_{rows}x{width}"),
                &got,
                &ref_softmax(&x, width),
                8e-3,
            )?;
            let w: Vec<f32> = c.rand(width, 0.1).iter().map(|v| 1.0 + v).collect();
            let b = c.rand(width, 0.1);
            let (dw, db) = (up(&w)?, up(&b)?);
            c.cmp(
                &format!("rms_norm_{rows}x{width}"),
                &down(&ops::rms_norm_last_device(&dx, &dw, 1e-6)?)?,
                &ref_rms(&x, &w, 1e-6),
                op,
            )?;
            let got = down(&ops::layer_norm_last_device(
                &dx,
                Some((&dw, &db)),
                width,
                1e-6,
            )?)?;
            c.cmp(
                &format!("layer_norm_affine_{rows}x{width}"),
                &got,
                &ref_layer_norm(&x, width, Some((&w, &b)), 1e-6),
                op,
            )?;
            let got = down(&ops::layer_norm_last_device(&dx, None, width, 1e-6)?)?;
            c.cmp(
                &format!("layer_norm_plain_{rows}x{width}"),
                &got,
                &ref_layer_norm(&x, width, None, 1e-6),
                op,
            )?;
        }
        Ok(())
    })?;

    group(&mut c, "dit_fused", |c| {
        for (b, s, d) in [(1usize, 17usize, 64usize), (2, 300, 1536)] {
            let x = c.rand(b * s * d, 1.0);
            let e = c.rand(b * 6 * d, 0.2);
            let upd = c.rand(b * s * d, 1.0);
            let (xt, et, ut) = (
                t(x.clone(), &[b, s, d])?,
                t(e.clone(), &[b, 6, d])?,
                t(upd.clone(), &[b, s, d])?,
            );
            let normed = ref_layer_norm(&x, d, None, 1e-6);
            let mut want = vec![0.0; x.len()];
            let mut want_gate = vec![0.0; x.len()];
            for i in 0..x.len() {
                let (bi, j) = (i / (s * d), i % d);
                want[i] = normed[i] * (1.0 + e[(bi * 6 + 4) * d + j]) + e[(bi * 6 + 3) * d + j];
                want_gate[i] = x[i] + upd[i] * e[(bi * 6 + 5) * d + j];
            }
            c.cmp(
                &format!("ln_adaln_e_{b}x{s}x{d}"),
                &host_of(&xt.ln_adaln_e(&et, 4, 3, 1e-6)?)?,
                &want,
                op,
            )?;
            c.cmp(
                &format!("residual_gate_add_e_{b}x{s}x{d}"),
                &host_of(&xt.residual_gate_add_e(&ut, &et, 5)?)?,
                &want_gate,
                op,
            )?;

            let bias = c.rand(d, 0.5);
            let mut out = up(&x)?;
            ops::add_bias_inplace_device(&mut out, &up(&bias)?, 1)?;
            c.cmp(
                &format!("add_bias_last_{b}x{s}x{d}"),
                &down(&out)?,
                &x.iter()
                    .enumerate()
                    .map(|(i, v)| v + bias[i % d])
                    .collect::<Vec<_>>(),
                op,
            )?;
            let mut out = up(&x)?;
            ops::bias_gelu_inplace_device(&mut out, &up(&bias)?)?;
            let want: Vec<f32> = x
                .iter()
                .enumerate()
                .map(|(i, v)| ref_gelu_tanh(v + bias[i % d]))
                .collect();
            c.cmp(&format!("bias_gelu_{b}x{s}x{d}"), &down(&out)?, &want, op)?;
        }
        // q/k prep from a fused QKV row: [b, s, 3*heads*hd].
        for (b, s, heads, hd) in [(1usize, 9usize, 2usize, 8usize), (2, 128, 12, 128)] {
            let width = heads * hd;
            let x = c.rand(b * s * 3 * width, 1.0);
            let w: Vec<f32> = c.rand(width, 0.1).iter().map(|v| 1.0 + v).collect();
            let ang = c.rand(s * hd, 3.0);
            let (cos, sin): (Vec<f32>, Vec<f32>) = ang.iter().map(|a| (a.cos(), a.sin())).unzip();
            let xt = t(x.clone(), &[b, s, 3 * width])?;
            let (wt, ct, st) = (
                t(w.clone(), &[width])?,
                t(cos.clone(), &[s, hd])?,
                t(sin.clone(), &[s, hd])?,
            );
            for (col, rope) in [(0usize, true), (1, true), (1, false)] {
                let got = xt.qk_norm_rope_bhsd(
                    col * width,
                    heads,
                    &wt,
                    rope.then_some(Rope { cos: &ct, sin: &st }),
                    1e-6,
                )?;
                let slice: Vec<f32> = (0..b * s)
                    .flat_map(|r| {
                        x[r * 3 * width + col * width..r * 3 * width + (col + 1) * width].to_vec()
                    })
                    .collect();
                let n = ref_rms(&slice, &w, 1e-6);
                let mut want = vec![0.0; b * heads * s * hd];
                for bi in 0..b {
                    for si in 0..s {
                        for h in 0..heads {
                            for p in 0..hd {
                                let src = (bi * s + si) * width + h * hd + p;
                                let o = ((bi * heads + h) * s + si) * hd + p;
                                want[o] = if rope {
                                    let even = p & !1;
                                    let (x1, x2) = (n[src - (p & 1)], n[src - (p & 1) + 1]);
                                    let (cs, sn) = (cos[si * hd + even], sin[si * hd + even + 1]);
                                    if p & 1 == 1 {
                                        x1 * sn + x2 * cs
                                    } else {
                                        x1 * cs - x2 * sn
                                    }
                                } else {
                                    n[src]
                                };
                            }
                        }
                    }
                }
                c.cmp(
                    &format!("qk_norm_rope_bhsd_col{col}_rope{rope}_{b}x{s}x{heads}x{hd}"),
                    &host_of(&got)?,
                    &want,
                    op,
                )?;
            }
            let v = xt.split_heads_bhsd(2 * width, heads, hd)?;
            let merged = host_of(&v.merge_heads()?)?;
            let want: Vec<f32> = (0..b * s)
                .flat_map(|r| x[r * 3 * width + 2 * width..r * 3 * width + 3 * width].to_vec())
                .collect();
            c.cmp(
                &format!("split_merge_heads_{b}x{s}x{heads}x{hd}"),
                &merged,
                &want,
                0.0,
            )?;
        }
        Ok(())
    })?;

    group(&mut c, "data_movement", |c| {
        for (shape, perm) in [
            (vec![2usize, 3, 5, 7], vec![0usize, 2, 1, 3]),
            (vec![2, 3, 5, 7], vec![3, 2, 1, 0]),
            (vec![1, 4, 3, 6, 5], vec![0, 2, 1, 3, 4]),
            (vec![2, 3, 2, 4, 2, 3], vec![0, 5, 1, 3, 2, 4]),
            (vec![6, 2, 3, 4, 2, 5], vec![0, 1, 5, 2, 4, 3]),
        ] {
            let x = c.rand(shape.iter().product(), 1.0);
            let got = down(&ops::gather_nd_device(&up(&x)?, &shape, &perm)?)?;
            c.cmp(
                &format!("gather_nd_{shape:?}_{perm:?}"),
                &got,
                &ref_permute(&x, &shape, &perm),
                0.0,
            )?;
        }
        // Tensor-level narrow / cat / pad on every axis (block_copy).
        let shape = [2usize, 3, 4, 5, 6];
        let x = c.rand(shape.iter().product(), 1.0);
        let xt = t(x.clone(), &shape)?;
        for dim in 0..shape.len() {
            let d = shape[dim];
            let (outer, inner): (usize, usize) = (
                shape[..dim].iter().product(),
                shape[dim + 1..].iter().product(),
            );
            let a = xt.narrow(dim, 1, d - 1)?;
            let mut want = Vec::new();
            for o in 0..outer {
                want.extend_from_slice(&x[(o * d + 1) * inner..(o + 1) * d * inner]);
            }
            c.cmp(&format!("narrow_dim{dim}"), &host_of(&a)?, &want, 0.0)?;
            let first = xt.narrow(dim, 0, 1)?;
            c.cmp(
                &format!("cat_dim{dim}"),
                &host_of(&CudaTensor::cat(&[&first, &a], dim)?)?,
                &x,
                0.0,
            )?;
            let padded = xt.pad_zeros(dim, 2, 1)?;
            let mut want = vec![0.0f32; outer * (d + 3) * inner];
            for o in 0..outer {
                let dst = (o * (d + 3) + 2) * inner;
                want[dst..dst + d * inner].copy_from_slice(&x[o * d * inner..(o + 1) * d * inner]);
            }
            c.cmp(&format!("pad_dim{dim}"), &host_of(&padded)?, &want, 0.0)?;
        }
        {
            let (nc, h, w) = (6usize, 7usize, 9usize);
            let x = c.rand(nc * h * w, 1.0);
            let got = down(&ops::upsample_nearest_device(&up(&x)?, nc, h, w, 2, 2)?)?;
            c.cmp(
                "upsample_nearest_2x",
                &got,
                &host::upsample_nearest(&x, nc, h, w, 2, 2),
                0.0,
            )?;
            let mut want = vec![0.0; nc * 4 * h * w];
            for ci in 0..nc {
                for y in 0..2 * h {
                    for xx in 0..2 * w {
                        want[(ci * 2 * h + y) * 2 * w + xx] = x[(ci * h + y / 2) * w + xx / 2];
                    }
                }
            }
            c.cmp("upsample_nearest_2x_ref", &got, &want, 0.0)?;
        }
        {
            let (n, ch, spatial) = (2usize, 12usize, 5 * 9 * 11);
            let x = c.rand(n * ch * spatial, 1.0);
            let g: Vec<f32> = c.rand(ch, 0.1).iter().map(|v| 1.0 + v).collect();
            let got = down(&ops::rms_norm_channels_device(
                &up(&x)?,
                &up(&g)?,
                n,
                ch,
                spatial,
                1e-12,
                false,
            )?)?;
            let mut want = vec![0.0; x.len()];
            for ni in 0..n {
                for s in 0..spatial {
                    let acc: f64 = (0..ch)
                        .map(|ci| f64::from(x[(ni * ch + ci) * spatial + s]).powi(2))
                        .sum();
                    let inv = 1.0 / (acc / ch as f64 + 1e-12).sqrt();
                    for ci in 0..ch {
                        let i = (ni * ch + ci) * spatial + s;
                        want[i] = (f64::from(x[i]) * inv) as f32 * g[ci];
                    }
                }
            }
            c.cmp("rms_norm_channels", &got, &want, op)?;
            // Folding SiLU into the norm must not move the result: it is the
            // same expression, written in one pass instead of two.
            let fused = down(&ops::rms_norm_channels_device(
                &up(&x)?,
                &up(&g)?,
                n,
                ch,
                spatial,
                1e-12,
                true,
            )?)?;
            let want_silu: Vec<f32> = want.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
            c.cmp("rms_norm_channels_silu", &fused, &want_silu, op)?;
        }
        {
            let (v, d) = (50usize, 33usize);
            let table = c.rand(v * d, 1.0);
            let idx: Vec<usize> = (0..17).map(|i| (i * 13 + 7) % v).collect();
            let got = host_of(&t(table.clone(), &[v, d])?.index_select_rows(&idx)?)?;
            let want: Vec<f32> = idx
                .iter()
                .flat_map(|&i| table[i * d..(i + 1) * d].to_vec())
                .collect();
            c.cmp("index_select_rows", &got, &want, 0.0)?;
        }
        Ok(())
    })?;

    group(&mut c, "gemm", |c| {
        for (m, kk, n) in [
            (1usize, 1usize, 1usize),
            (37, 64, 19),
            (512, 1536, 1536),
            (300, 1536, 8960),
        ] {
            let (a, b) = (c.rand(m * kk, 1.0), c.rand(kk * n, 0.05));
            let mut out = up(&vec![0.0; m * n])?;
            device::matmul_2d_f32_device(&up(&a)?, &up(&b)?, &mut out, m, kk, n)?;
            c.cmp(
                &format!("gemm_2d_{m}x{kk}x{n}"),
                &down(&out)?,
                &ref_matmul(&a, &b, m, kk, n),
                gemm,
            )?;
            let w = c.rand(n * kk, 0.05);
            let mut out = up(&vec![0.0; m * n])?;
            device::matmul_linear_wt_device(&up(&a)?, &up(&w)?, &mut out, m, kk, n)?;
            c.cmp(
                &format!("gemm_linear_{m}x{kk}x{n}"),
                &down(&out)?,
                &ref_matmul(&a, &transpose2(&w, n, kk), m, kk, n),
                gemm,
            )?;
        }
        {
            let (batch, m, kk, n) = (24usize, 50usize, 32usize, 70usize);
            let (a, b) = (c.rand(batch * m * kk, 1.0), c.rand(batch * kk * n, 0.2));
            let mut out = up(&vec![0.0; batch * m * n])?;
            device::matmul_2d_strided_batched(&up(&a)?, &up(&b)?, &mut out, batch, m, kk, n)?;
            let want: Vec<f32> = (0..batch)
                .flat_map(|bi| {
                    ref_matmul(
                        &a[bi * m * kk..(bi + 1) * m * kk],
                        &b[bi * kk * n..(bi + 1) * kk * n],
                        m,
                        kk,
                        n,
                    )
                })
                .collect();
            c.cmp("gemm_strided_batched", &down(&out)?, &want, gemm)?;
        }
        {
            // bf16 casts: round-trip error is bf16 precision; bias+GELU fused on the way out.
            let x = c.rand(100_002, 3.0); // multiple of the bias width
            let bias = c.rand(7, 0.5);
            let x16 = ops::cast_f32_bf16_device(&up(&x)?)?;
            let bits: Vec<f32> = dev()?
                .stream
                .memcpy_dtov(&x16)?
                .iter()
                .map(|v| v.to_f32())
                .collect();
            let want: Vec<f32> = x
                .iter()
                .map(|&v| half::bf16::from_f32(v).to_f32())
                .collect();
            c.cmp("cast_f32_bf16_matches_half", &bits, &want, 0.0)?;
            let got = down(&ops::cast_bf16_f32_bias_act_device(
                &x16,
                Some(&up(&bias)?),
                true,
            )?)?;
            let want: Vec<f32> = want
                .iter()
                .enumerate()
                .map(|(i, v)| ref_gelu_tanh(v + bias[i % 7]))
                .collect();
            c.cmp("cast_bf16_f32_bias_gelu", &got, &want, op)?;
            let got = down(&ops::cast_bf16_f32_bias_act_device(&x16, None, false)?)?;
            c.cmp("cast_bf16_f32_plain", &got, &bits, 0.0)?;
            // Quantized-linear epilogue: bias and GELU each rounded to bf16,
            // f32 or bf16 out. Bias alone is exact; GELU is within one bf16
            // step of the host twin (tanhf vs f32::tanh may flip a rounding).
            let bias_d = up(&bias)?;
            let want = ops::host::quant_linear_epilogue(&bits, Some(&bias), false);
            let got = match ops::quant_linear_epilogue_device(&x16, Some(&bias_d), false, false)? {
                Err(y) => down(&y)?,
                Ok(_) => unreachable!("f32 out requested"),
            };
            c.cmp("quant_linear_epilogue_bias_f32", &got, &want, 0.0)?;
            let want = ops::host::quant_linear_epilogue(&bits, Some(&bias), true);
            let got: Vec<f32> =
                match ops::quant_linear_epilogue_device(&x16, Some(&bias_d), true, true)? {
                    Ok(y) => dev()?
                        .stream
                        .memcpy_dtov(&y)?
                        .iter()
                        .map(|v| v.to_f32())
                        .collect(),
                    Err(_) => unreachable!("bf16 out requested"),
                };
            c.cmp("quant_linear_epilogue_bias_gelu_bf16", &got, &want, 1e-3)?;
        }
        {
            // H3 video VAE glue (`h3v_*`): bf16 in, bf16 out, against the host
            // twins. Outputs are rounded to bf16 on both sides; only a
            // reduction-order difference may flip a rounding, so the limit is
            // bf16 round-off. Odd seq and a partial last warp-block included.
            use fastvideo_cudarc::rt::ops::h3v_host;
            let bf = |v: &[f32]| {
                v.iter()
                    .map(|&x| half::bf16::from_f32(x))
                    .collect::<Vec<_>>()
            };
            let upb = |v: &[half::bf16]| -> anyhow::Result<CudaSlice<half::bf16>> {
                Ok(dev()?.stream.memcpy_stod(v)?)
            };
            let downb = |s: &CudaSlice<half::bf16>| -> anyhow::Result<Vec<f32>> {
                Ok(dev()?
                    .stream
                    .memcpy_dtov(s)?
                    .iter()
                    .map(|v| v.to_f32())
                    .collect())
            };
            let tof = |v: &[half::bf16]| v.iter().map(|x| x.to_f32()).collect::<Vec<_>>();
            let bf16_lim = 5e-3;
            let (batch, seq, heads, d, r) = (2usize, 37usize, 3usize, 64usize, 48usize);
            let (rows, width) = (batch * seq, heads * d);
            let x = c.rand(rows * width, 1.0);
            let upd = bf(&c.rand(rows * width, 2.0));
            let (bias, scale, w) = (c.rand(width, 0.3), c.rand(width, 0.1), c.rand(width, 1.0));
            let (want_x, want_n) =
                h3v_host::residual_norm(&x, width, Some((&upd, &bias, &scale)), Some(&w), 1e-5);
            let (got_x, got_n) = ops::h3v_residual_norm_bf16_device(
                &up(&x)?,
                width,
                Some((&upb(&upd)?, &up(&bias)?, &up(&scale)?)),
                Some(&up(&w)?),
                1e-5,
            )?;
            let got_x = got_x.ok_or_else(|| anyhow::anyhow!("no residual"))?;
            let got_n = got_n.ok_or_else(|| anyhow::anyhow!("no norm"))?;
            c.cmp("h3v_residual", &down(&got_x)?, &want_x, op)?;
            c.cmp(
                "h3v_residual_norm_bf16",
                &downb(&got_n)?,
                &tof(&want_n.unwrap_or_default()),
                bf16_lim,
            )?;
            let (_, want_n) = h3v_host::residual_norm(&x, width, None, Some(&w), 1e-5);
            let (none, got_n) =
                ops::h3v_residual_norm_bf16_device(&up(&x)?, width, None, Some(&up(&w)?), 1e-5)?;
            c.report.check(
                "h3v_norm_only_writes_no_residual",
                none.is_none(),
                json!({"residual": none.is_some()}),
                json!({"residual": false}),
            )?;
            c.cmp(
                "h3v_norm_bf16",
                &downb(&got_n.ok_or_else(|| anyhow::anyhow!("no norm"))?)?,
                &tof(&want_n.unwrap_or_default()),
                bf16_lim,
            )?;

            let qkv = bf(&c.rand(rows * 3 * width, 1.5));
            let qkv_bias = c.rand(3 * width, 0.2);
            let (cos, sin) = (c.rand(seq * r, 0.7), c.rand(seq * r, 0.7));
            let want =
                h3v_host::qkv_heads(&qkv, &qkv_bias, &cos, &sin, batch, seq, heads, d, r, 1e-5);
            let got = ops::h3v_qkv_heads_bf16_device(
                &upb(&qkv)?,
                &up(&qkv_bias)?,
                &up(&cos)?,
                &up(&sin)?,
                batch,
                seq,
                heads,
                d,
                r,
                1e-5,
            )?;
            for (name, (g, w)) in ["q", "k", "v"].iter().zip(got.iter().zip(&want)) {
                c.cmp(
                    &format!("h3v_qkv_heads_{name}"),
                    &downb(g)?,
                    &tof(w),
                    bf16_lim,
                )?;
            }
            let bhsd = bf(&c.rand(rows * width, 1.0));
            c.cmp(
                "h3v_merge_heads_bf16",
                &downb(&ops::h3v_merge_heads_bf16_device(
                    &upb(&bhsd)?,
                    batch,
                    heads,
                    seq,
                    d,
                )?)?,
                &tof(&h3v_host::merge_heads(&bhsd, batch, heads, seq, d)),
                0.0,
            )?;
            let half = 300usize;
            let packed = bf(&c.rand(rows * 2 * half, 2.0));
            let ff_bias = c.rand(2 * half, 0.3);
            c.cmp(
                "h3v_swiglu_bf16",
                &downb(&ops::h3v_swiglu_bf16_device(
                    &upb(&packed)?,
                    &up(&ff_bias)?,
                    half,
                )?)?,
                &tof(&h3v_host::swiglu(&packed, &ff_bias, half)),
                bf16_lim,
            )?;
        }
        {
            // LTX video VAE channels-last glue (`ltxv_*`) against the host
            // twins, which round at the same points. Rearrangements and bias
            // adds are exact; PixelNorm's channel sum may add in another
            // order, so the normalized outputs get a bf16 round-off limit.
            use cudarc::driver::DevicePtr;
            use fastvideo_cudarc::ltx2::vae::fast::{self as lv, flags as lf, host as lh};
            let d = dev()?;
            let bf = |v: &[f32]| {
                v.iter()
                    .map(|&x| half::bf16::from_f32(x))
                    .collect::<Vec<_>>()
            };
            let upb = |v: &[half::bf16]| -> anyhow::Result<CudaSlice<half::bf16>> {
                Ok(dev()?.stream.memcpy_stod(v)?)
            };
            let downb = |s: &CudaSlice<half::bf16>| -> anyhow::Result<Vec<f32>> {
                Ok(dev()?
                    .stream
                    .memcpy_dtov(s)?
                    .iter()
                    .map(|v| v.to_f32())
                    .collect())
            };
            let tof = |v: &[half::bf16]| v.iter().map(|x| x.to_f32()).collect::<Vec<_>>();
            let a16 = |s: &CudaSlice<half::bf16>| s.device_ptr(&d.stream).0;
            let a32 = |s: &CudaSlice<f32>| s.device_ptr(&d.stream).0;
            let bf16_lim = 5e-3;

            // latent_in: f32 [c, f, p] -> padded bf16 [f + 2, p, c].
            let (lc, lf_, lp) = (8usize, 3usize, 35usize);
            let z = c.rand(lc * lf_ * lp, 1.0);
            let (std_, mean) = (tof(&bf(&c.rand(lc, 1.0))), tof(&bf(&c.rand(lc, 0.5))));
            let want = lh::latent_in(&z, &std_, &mean, lp, lc, lf_);
            let out = upb(&vec![half::bf16::ZERO; want.len()])?;
            let (zd, sd, md) = (up(&z)?, up(&std_)?, up(&mean)?);
            lv::launch_latent_in(a32(&zd), a32(&sd), a32(&md), a16(&out), lp, lc, lf_)?;
            c.cmp("ltxv_latent_in", &downb(&out)?, &tof(&want), 0.0)?;

            // norm_silu, every flag combination the decoder uses.
            let eps = 1e-8f32;
            for &(ch, p, tt, t0, nt, fl, name) in &[
                (
                    256usize,
                    37usize,
                    5usize,
                    0usize,
                    5usize,
                    lf::Y | lf::BIAS | lf::READ_X | lf::WRITE_X | lf::WRITE_P,
                    "ltxv_norm_silu_residual",
                ),
                (
                    128,
                    29,
                    6,
                    2,
                    3,
                    lf::Y | lf::BIAS | lf::WRITE_P,
                    "ltxv_norm_silu_bias_chunk",
                ),
                (
                    1024,
                    9,
                    3,
                    0,
                    3,
                    lf::READ_X | lf::WRITE_P,
                    "ltxv_norm_silu_norm_only",
                ),
                (
                    512,
                    11,
                    4,
                    1,
                    3,
                    lf::Y | lf::BIAS | lf::WRITE_X,
                    "ltxv_norm_silu_bias_only",
                ),
            ] {
                let y = bf(&c.rand(nt * p * ch, 1.5));
                let bias = tof(&bf(&c.rand(ch, 0.3)));
                let x0 = bf(&c.rand(tt * p * ch, 1.0));
                let (mut hx, mut hp) = (x0.clone(), vec![half::bf16::ZERO; (tt + 2) * p * ch]);
                lh::norm_silu(
                    Some(&y),
                    Some(&bias),
                    &mut hx,
                    &mut hp,
                    p,
                    ch,
                    t0,
                    nt,
                    tt,
                    eps,
                    fl,
                );
                let (yd, bd, xd, pd) = (
                    upb(&y)?,
                    up(&bias)?,
                    upb(&x0)?,
                    upb(&hp.iter().map(|_| half::bf16::ZERO).collect::<Vec<_>>())?,
                );
                lv::launch_norm_silu(
                    a16(&yd),
                    a32(&bd),
                    a16(&xd),
                    a16(&pd),
                    p,
                    ch,
                    t0,
                    nt,
                    tt,
                    eps,
                    fl,
                )?;
                c.cmp(&format!("{name}_x"), &downb(&xd)?, &tof(&hx), 0.0)?;
                c.cmp(&format!("{name}_pad"), &downb(&pd)?, &tof(&hp), bf16_lim)?;
            }
            // X_EDGES: the interior's first / last frame repeated around it.
            {
                let (ch, p, tt) = (128usize, 13usize, 4usize);
                let y = bf(&c.rand(tt * p * ch, 1.0));
                let bias = c.rand(ch, 0.2);
                let (yd, bd) = (upb(&y)?, up(&bias)?);
                let xd = upb(&vec![half::bf16::ZERO; (tt + 2) * p * ch])?;
                let interior = a16(&xd) + (p * ch * 2) as u64;
                lv::launch_norm_silu(
                    a16(&yd),
                    a32(&bd),
                    interior,
                    0,
                    p,
                    ch,
                    0,
                    tt,
                    tt,
                    eps,
                    lf::Y | lf::BIAS | lf::WRITE_X | lf::X_EDGES,
                )?;
                let got = downb(&xd)?;
                let fr = |i: usize| got[i * p * ch..(i + 1) * p * ch].to_vec();
                let ok = fr(0) == fr(1) && fr(tt + 1) == fr(tt) && fr(1) != fr(2);
                c.report.check(
                    "ltxv_norm_silu_x_edges",
                    ok,
                    json!({"replicated": ok}),
                    json!({"replicated": true}),
                )?;
            }

            // d2s_bias: the three upsampler strides.
            for &(stride, drop, name) in &[
                ((2usize, 2usize, 2usize), 1usize, "ltxv_d2s_bias_st222"),
                ((1, 2, 2), 0, "ltxv_d2s_bias_s122"),
                ((2, 1, 1), 1, "ltxv_d2s_bias_t211"),
            ] {
                let (h, w, ch, tt, t0, nt) = (3usize, 5usize, 4usize, 3usize, 1usize, 2usize);
                let prod = stride.0 * stride.1 * stride.2;
                let y = bf(&c.rand(nt * h * w * ch * prod, 1.0));
                let bias = tof(&bf(&c.rand(ch * prod, 0.3)));
                let t_out = stride.0 * tt - drop;
                let mut ho = vec![half::bf16::ZERO; t_out * stride.1 * h * stride.2 * w * ch];
                lh::d2s_bias(&y, &bias, &mut ho, h, w, ch, stride, t0, nt, drop);
                let (yd, bd) = (upb(&y)?, up(&bias)?);
                let od = upb(&vec![half::bf16::ZERO; ho.len()])?;
                lv::launch_d2s_bias(a16(&yd), a32(&bd), a16(&od), h, w, ch, stride, t0, nt, drop)?;
                c.cmp(name, &downb(&od)?, &tof(&ho), 0.0)?;
            }

            // out_unpatch.
            {
                let (h, w, co, pz, tt, t0, nt) =
                    (3usize, 4usize, 3usize, 4usize, 4usize, 1usize, 2usize);
                let y = bf(&c.rand(nt * h * w * co * pz * pz, 1.0));
                let bias = tof(&bf(&c.rand(co * pz * pz, 0.3)));
                let mut ho = vec![half::bf16::ZERO; tt * co * pz * h * pz * w];
                lh::out_unpatch(&y, &bias, &mut ho, h, w, co, pz, t0, nt);
                let (yd, bd) = (upb(&y)?, up(&bias)?);
                let od = upb(&vec![half::bf16::ZERO; ho.len()])?;
                lv::launch_out_unpatch(a16(&yd), a32(&bd), a16(&od), h, w, co, pz, t0, nt)?;
                c.cmp("ltxv_out_unpatch", &downb(&od)?, &tof(&ho), 0.0)?;
            }
            c.report.check(
                "ltxv_balanced_chunks",
                lv::balanced(73, 16) == vec![(0, 15), (15, 15), (30, 15), (45, 14), (59, 14)],
                json!(lv::balanced(73, 16)),
                json!("5 chunks of 15/14 frames"),
            )?;
        }
        {
            // Ops the decoder-only text encoders and the audio decoders add.
            // Each is held to its host twin, which the unit tests hold to an
            // independent formula, so the chain reaches the kernel.
            use fastvideo_cudarc::rt::ops::host;
            let x = c.rand(4099, 2.0);
            let got = down(&ops::unary_device(&up(&x)?, ops::ElemUnary::GeluErf)?)?;
            c.cmp("gelu_erf", &got, &host::map1(&x, host::gelu_erf), op)?;
            let got = down(&ops::leaky_relu_device(&up(&x)?, 0.1)?)?;
            c.cmp(
                "leaky_relu",
                &got,
                &host::map1(&x, |v| host::leaky_relu(v, 0.1)),
                0.0,
            )?;

            let (n, ch, l) = (2usize, 7usize, 129usize);
            let x = c.rand(n * ch * l, 1.5);
            let alpha: Vec<f32> = c
                .rand(ch, 0.3)
                .iter()
                .map(|v| (1.0 + v).abs() + 0.1)
                .collect();
            let inv_beta: Vec<f32> = alpha.iter().map(|a| 1.0 / (a + 1e-9)).collect();
            let got = down(&ops::snake_beta_device(
                &up(&x)?,
                &up(&alpha)?,
                &up(&inv_beta)?,
                ch,
                l,
            )?)?;
            c.cmp(
                "snake_beta",
                &got,
                &host::snake_beta(&x, &alpha, &inv_beta, ch, l),
                op,
            )?;

            // Qwen3 / H3 head shape: D = 128 with 96 rotated channels, and the
            // full-rotary case.
            for (b, h, s, d, r) in [
                (1usize, 8usize, 77usize, 128usize, 96usize),
                (2, 4, 33, 64, 64),
            ] {
                let x = c.rand(b * h * s * d, 1.0);
                let ang = c.rand(s * r, 3.0);
                let (cs, sn): (Vec<f32>, Vec<f32>) = ang.iter().map(|a| (a.cos(), a.sin())).unzip();
                let got = down(&ops::rope_half_device(
                    &up(&x)?,
                    &up(&cs)?,
                    &up(&sn)?,
                    s,
                    d,
                    r,
                )?)?;
                c.cmp(
                    &format!("rope_half_d{d}_r{r}"),
                    &got,
                    &host::rope_half(&x, &cs, &sn, s, d, r),
                    op,
                )?;
            }
            let (b, hkv, s, d, rep) = (2usize, 8usize, 19usize, 128usize, 8usize);
            let x = c.rand(b * hkv * s * d, 1.0);
            let got = down(&ops::repeat_kv_device(&up(&x)?, hkv, rep, s * d)?)?;
            c.cmp(
                "repeat_kv_8x8",
                &got,
                &host::repeat_kv(&x, hkv, rep, s * d),
                0.0,
            )?;
        }
        {
            // Weight-only FP8 with per-row scales (a resident Qwen3-VL beside the
            // H3 DiT). Codes and scales must equal the host quantizer's EXACTLY —
            // the host twin is what the unit tests hold to the format — and the
            // dequantized bf16 weight must equal the host's, bit for bit.
            use fastvideo_cudarc::rt::ops::host;
            for (rows, cols) in [(64usize, 5120usize), (257, 1000), (3, 25600)] {
                // Rows of very different magnitude, plus one dead row.
                let mut w = c.rand(rows * cols, 1.0);
                for (r, row) in w.chunks_mut(cols).enumerate() {
                    let g = if r == 1 {
                        0.0
                    } else {
                        10f32.powi((r % 7) as i32 - 3)
                    };
                    row.iter_mut().for_each(|v| *v *= g);
                }
                let (q, scales) = ops::fp8_rows_quantize_device(&up(&w)?, rows, cols)?;
                let (hq, hs) = host::fp8_rows_quantize(&w, rows, cols);
                let dq = dev()?.stream.memcpy_dtov(&q)?;
                let mism = dq.iter().zip(&hq).filter(|(a, b)| a != b).count();
                c.report.check(
                    &format!("fp8_rows_codes_{rows}x{cols}"),
                    mism == 0,
                    serde_json::json!({"mismatched_codes": mism, "n": dq.len()}),
                    serde_json::json!({"mismatched_codes": 0}),
                )?;
                c.cmp(
                    &format!("fp8_rows_scales_{rows}x{cols}"),
                    &down(&scales)?,
                    &hs,
                    0.0,
                )?;
                let w16: Vec<f32> = dev()?
                    .stream
                    .memcpy_dtov(&ops::fp8_rows_dequant_bf16_device(&q, &scales, cols)?)?
                    .iter()
                    .map(|v: &half::bf16| v.to_f32())
                    .collect();
                c.cmp(
                    &format!("fp8_rows_dequant_bf16_{rows}x{cols}"),
                    &w16,
                    &host::fp8_rows_dequant(&hq, &hs, cols),
                    0.0,
                )?;
            }
        }
        {
            // MLX affine group-64: codes/scales/biases match the host twin, and
            // the fused W8A16 GEMM equals dequant-then-matmul (no full weight).
            use fastvideo_cudarc::rt::affine;
            for bits in [8u8, 6, 4] {
                let (rows, cols) = (5usize, 128usize);
                let mut w = c.rand(rows * cols, 1.0);
                for (r, row) in w.chunks_mut(cols).enumerate() {
                    let g = if r == 2 {
                        0.0
                    } else {
                        4f32.powi((r % 3) as i32 - 1)
                    };
                    row.iter_mut().for_each(|v| *v *= g);
                }
                let (hq, hs, hb) =
                    affine::quantize(&w, rows, cols, bits).map_err(|e| anyhow::anyhow!("{e}"))?;
                let (q, scales, biases) =
                    ops::affine_quantize_device(&up(&w)?, rows, cols, bits, affine::GROUP)?;
                let dq = dev()?.stream.memcpy_dtov(&q)?;
                let mism = dq.iter().zip(&hq).filter(|(a, b)| a != b).count();
                c.report.check(
                    &format!("affine_codes_int{bits}_{rows}x{cols}"),
                    mism == 0,
                    serde_json::json!({"mismatched_codes": mism, "n": dq.len()}),
                    serde_json::json!({"mismatched_codes": 0}),
                )?;
                c.cmp(
                    &format!("affine_scales_int{bits}"),
                    &down(&scales)?,
                    &hs,
                    0.0,
                )?;
                c.cmp(
                    &format!("affine_biases_int{bits}"),
                    &down(&biases)?,
                    &hb,
                    0.0,
                )?;
                let got = down(&ops::affine_dequant_device(
                    &q,
                    &scales,
                    &biases,
                    cols,
                    bits,
                    affine::GROUP,
                )?)?;
                let want = affine::dequant(&hq, &hs, &hb, cols, bits)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                c.cmp(&format!("affine_dequant_int{bits}"), &got, &want, 0.0)?;
                let (m, n, k) = (7usize, rows, cols);
                let x = c.rand(m * k, 0.8);
                let yg = down(&ops::affine_gemm_device(
                    &up(&x)?,
                    &q,
                    &scales,
                    &biases,
                    m,
                    n,
                    k,
                    bits,
                    affine::GROUP,
                )?)?;
                let yg_host = affine::gemm(&x, &hq, &hs, &hb, m, n, k, bits)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                c.cmp(&format!("affine_gemm_int{bits}"), &yg, &yg_host, 1e-4)?;
            }
        }
        {
            // The streamed text encoder stages layer i+1 (pinned memory, copy
            // stream) while layer i computes. Same bits as the plain path, for
            // a stored-bf16 and a stored-f32 checkpoint.
            let dir =
                std::env::temp_dir().join(format!("fv-gpucheck-prefetch-{}", std::process::id()));
            // Prefetching needs bf16 linears, which exact mode turns off: the
            // fast-mode kernels stage is where this runs.
            let stored_kinds: &[bool] = if fastvideo_cudarc::rt::nn::bf16_linears_active() {
                &[true, false]
            } else {
                &[]
            };
            for &stored in stored_kinds {
                let r = fastvideo_cudarc::llm::prefetch_self_check(&dir, stored)?;
                c.report.check(
                    &format!("llm_prefetch_equals_streamed_{}", r.stored),
                    r.max_abs_diff == 0.0,
                    serde_json::json!({"max_abs_diff": r.max_abs_diff, "elements": r.elements}),
                    serde_json::json!({"max_abs_diff": 0.0}),
                )?;
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
        {
            // Padding modes and GroupNorm for the VAE decoders. GroupNorm at a
            // group size in the millions is the case that needs the f64
            // reduction; a small group exercises the narrow-block path.
            use fastvideo_cudarc::rt::ops::{host, PadMode};
            let (outer, len, inner) = (6usize, 37usize, 29usize);
            let x = c.rand(outer * len * inner, 1.0);
            for (mode, name) in [
                (PadMode::Zeros, "zeros"),
                (PadMode::Reflect, "reflect"),
                (PadMode::Replicate, "replicate"),
            ] {
                let got = down(&ops::pad_axis_device(&up(&x)?, len, inner, 5, 3, mode)?)?;
                c.cmp(
                    &format!("pad_axis_{name}"),
                    &got,
                    &host::pad_axis(&x, len, inner, 5, 3, mode),
                    0.0,
                )?;
            }
            for (n, ch, spatial, groups) in [
                (1usize, 128usize, 4 * 96 * 168usize, 32usize),
                (3, 32, 7, 32),
                (2, 512, 1024, 32),
            ] {
                // An offset mean makes the variance a small difference of large sums.
                let x: Vec<f32> = c
                    .rand(n * ch * spatial, 0.5)
                    .iter()
                    .map(|v| v + 3.0)
                    .collect();
                let w: Vec<f32> = c.rand(ch, 0.1).iter().map(|v| 1.0 + v).collect();
                let b = c.rand(ch, 0.1);
                for silu in [false, true] {
                    let got = down(&ops::group_norm_device(
                        &up(&x)?,
                        &up(&w)?,
                        &up(&b)?,
                        n,
                        ch,
                        spatial,
                        groups,
                        1e-6,
                        silu,
                    )?)?;
                    let want = host::group_norm(&x, &w, &b, ch, spatial, groups, 1e-6, silu);
                    c.cmp(
                        &format!(
                            "group_norm_{n}x{ch}x{spatial}{}",
                            if silu { "_silu" } else { "" }
                        ),
                        &got,
                        &want,
                        op,
                    )?;
                }
            }
        }
        {
            // 1-D convolutions for the audio decoders: cuDNN over a unit height,
            // forward and backward-data, against the host loops (which the unit
            // tests hold to the adjoint identity and to hand-worked cases).
            // Shapes are a DAC/BigVGAN decoder's: dilated residual convs, a
            // strided transposed upsampler, a depthwise anti-alias filter.
            for (name, ch, oc, k, pad, stride, dil, groups, l) in [
                (
                    "resblock_d3",
                    64usize,
                    64usize,
                    7usize,
                    9usize,
                    1usize,
                    3usize,
                    1usize,
                    400usize,
                ),
                ("downsample_depthwise", 32, 32, 12, 5, 2, 1, 32, 801),
                ("grouped", 48, 96, 3, 1, 1, 1, 4, 257),
            ] {
                let x = c.rand(2 * ch * l, 1.0);
                let w = c.rand(oc * (ch / groups) * k, 0.2);
                let b = c.rand(oc, 0.1);
                let got = t(x.clone(), &[2, ch, l])?.conv1d(
                    &t(w.clone(), &[oc, ch / groups, k])?,
                    Some(&t(b.clone(), &[oc])?),
                    pad,
                    stride,
                    dil,
                    groups,
                )?;
                let (mut want, lo) =
                    ops::host::conv1d(&x, (2, ch, l), &w, (oc, k), pad, stride, dil, groups);
                for (i, v) in want.iter_mut().enumerate() {
                    *v += b[(i / lo) % oc];
                }
                c.cmp(&format!("conv1d_{name}"), &host_of(&got)?, &want, op)?;
            }
            for (name, ch, og, k, pad, stride, groups, out_pad, l) in [
                (
                    "upsample_x5",
                    128usize,
                    64usize,
                    10usize,
                    3usize,
                    5usize,
                    1usize,
                    1usize,
                    200usize,
                ),
                ("upsample_x2", 32, 16, 4, 1, 2, 1, 0, 1000),
                ("upsample_depthwise", 24, 1, 12, 5, 2, 24, 0, 513),
            ] {
                let x = c.rand(2 * ch * l, 1.0);
                let w = c.rand(ch * og * k, 0.2);
                let got = t(x.clone(), &[2, ch, l])?.conv_transpose1d(
                    &t(w.clone(), &[ch, og, k])?,
                    None,
                    pad,
                    stride,
                    1,
                    groups,
                    out_pad,
                )?;
                let (want, _) = ops::host::conv_transpose1d(
                    &x,
                    (2, ch, l),
                    &w,
                    (og, k),
                    pad,
                    stride,
                    1,
                    groups,
                    out_pad,
                );
                c.cmp(
                    &format!("conv_transpose1d_{name}"),
                    &host_of(&got)?,
                    &want,
                    op,
                )?;
            }
            // WO-3c: the other 1-D routes. A pointwise conv is the shared-left
            // GEMM; a dense conv with C >= 256 (a vocoder resblock, dilated,
            // and a strided one the TMA kernel can take) goes to the implicit
            // GEMM under reduced-precision math (bf16 operands: the conv_routes
            // tolerance) and to the direct kernel under f32 math; a dilated
            // transposed conv with output padding stays on the direct kernel.
            {
                let (ch, oc, l) = (40usize, 24usize, 33usize);
                let x = c.rand(2 * ch * l, 1.0);
                let w = c.rand(oc * ch, 0.2);
                let got = t(x.clone(), &[2, ch, l])?.conv1d(
                    &t(w.clone(), &[oc, ch, 1])?,
                    None,
                    0,
                    1,
                    1,
                    1,
                )?;
                let (want, _) = ops::host::conv1d(&x, (2, ch, l), &w, (oc, 1), 0, 1, 1, 1);
                c.cmp("conv1d_pointwise_gemm", &host_of(&got)?, &want, gemm)?;
            }
            let wide_igemm = fastvideo_cudarc::rt::conv_direct::conv1d_igemm_route(256, 1);
            c.report
                .note("conv1d_dense_c256_route", json!({"igemm": wide_igemm}));
            let wide_tol = if wide_igemm { op.max(5e-3) } else { op };
            for (name, k, pad, stride, dil, l) in [
                ("k7_d3", 7usize, 9usize, 1usize, 3usize, 300usize),
                ("k3_s2", 3, 1, 2, 1, 257),
            ] {
                let (ch, oc) = (256usize, 64usize);
                let x = c.rand(ch * l, 1.0);
                let w = c.rand(oc * ch * k, 0.05);
                let b = c.rand(oc, 0.1);
                let got = t(x.clone(), &[1, ch, l])?.conv1d(
                    &t(w.clone(), &[oc, ch, k])?,
                    Some(&t(b.clone(), &[oc])?),
                    pad,
                    stride,
                    dil,
                    1,
                )?;
                let (mut want, lo) =
                    ops::host::conv1d(&x, (1, ch, l), &w, (oc, k), pad, stride, dil, 1);
                for (i, v) in want.iter_mut().enumerate() {
                    *v += b[(i / lo) % oc];
                }
                c.cmp(
                    &format!("conv1d_dense_c256_{name}"),
                    &host_of(&got)?,
                    &want,
                    wide_tol,
                )?;
            }
            {
                let (ch, og, k, l) = (16usize, 8usize, 4usize, 50usize);
                let x = c.rand(2 * ch * l, 1.0);
                let w = c.rand(ch * og * k, 0.2);
                let got = t(x.clone(), &[2, ch, l])?.conv_transpose1d(
                    &t(w.clone(), &[ch, og, k])?,
                    None,
                    1,
                    2,
                    2,
                    1,
                    1,
                )?;
                let (want, _) =
                    ops::host::conv_transpose1d(&x, (2, ch, l), &w, (og, k), 1, 2, 2, 1, 1);
                c.cmp("conv_transpose1d_dilated", &host_of(&got)?, &want, op)?;
            }
        }
        {
            // Frame output: the device packer must produce byte-for-byte what
            // the host writer produced, including truncation and the clamp of
            // out-of-range decoder values. A one-code difference here would be
            // invisible in every metric and visible in every video.
            let (frames, h, w) = (3usize, 17usize, 23usize);
            let x = c.rand(frames * 3 * h * w, 0.8);
            let planar = fastvideo_cudarc::CudaTensor::from_vec(x.clone(), vec![frames, 3, h, w])?;
            let got = ops::pack_rgb_u8_device(&up(&x)?, frames, h, w, 127.5, 127.5)?;
            let plane = h * w;
            let mut want: Vec<u8> = Vec::with_capacity(frames * plane * 3);
            for i in 0..frames * plane {
                let (f, p) = (i / plane, i % plane);
                for ch in 0..3 {
                    want.push(
                        ((x[(f * 3 + ch) * plane + p] + 1.0) * 127.5).clamp(0.0, 255.0) as u8,
                    );
                }
            }
            let mism = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            c.report.check(
                "pack_rgb_u8_matches_host",
                got.len() == want.len() && mism == 0,
                serde_json::json!({"mismatched_bytes": mism, "n": got.len()}),
                serde_json::json!({"mismatched_bytes": 0}),
            )?;
            // And the pipeline entry point takes the device path for a device tensor.
            let via_tensor = fastvideo_cudarc::wan::pipeline::frames_to_rgb8(&planar)?;
            c.report.check(
                "frames_to_rgb8_uses_device",
                via_tensor == want,
                serde_json::json!({"equal": via_tensor == want}),
                serde_json::json!({"equal": true}),
            )?;
        }
        for (rows, kk, n, gelu) in [
            (97usize, 1536usize, 8960usize, true),
            (300, 1536, 1536, false),
        ] {
            // Production Linear: bf16 buffers in fast mode, F32 GEMM in exact mode.
            let (x, w, b) = (c.rand(rows * kk, 1.0), c.rand(n * kk, 0.05), c.rand(n, 0.1));
            let lin = Linear::from_tensors(
                CudaTensor::from_vec(w.clone(), vec![n, kk])?,
                Some(CudaTensor::from_vec(b.clone(), vec![n])?),
            )?;
            let xt = t(x.clone(), &[1, rows, kk])?;
            let got = if gelu {
                lin.forward_gelu(&xt)?
            } else {
                lin.forward(&xt)?
            };
            let mut want = ref_matmul(&x, &transpose2(&w, n, kk), rows, kk, n);
            for (i, v) in want.iter_mut().enumerate() {
                *v += b[i % n];
                if gelu {
                    *v = ref_gelu_tanh(*v);
                }
            }
            c.cmp(
                &format!("linear_{math:?}_{rows}x{kk}x{n}_gelu{gelu}"),
                &host_of(&got)?,
                &want,
                gemm,
            )?;
        }
        {
            // 1×1 conv as a shared-weight GEMM over channel-first activations.
            let (batch, oc, ic, s) = (3usize, 7usize, 5usize, 41usize);
            let (w, x) = (c.rand(oc * ic, 0.3), c.rand(batch * ic * s, 1.0));
            let mut out = up(&vec![0.0; batch * oc * s])?;
            device::matmul_shared_left(&up(&w)?, &up(&x)?, &mut out, batch, oc, ic, s)?;
            let want: Vec<f32> = (0..batch)
                .flat_map(|bi| ref_matmul(&w, &x[bi * ic * s..(bi + 1) * ic * s], oc, ic, s))
                .collect();
            c.cmp("gemm_shared_left", &down(&out)?, &want, gemm)?;
        }
        Ok(())
    })?;

    group(&mut c, "vsa", |c| {
        // Grids cover full tiles, a partial tile on every axis, and the real
        // 8s-clip aspect at reduced depth. Device output is checked against the
        // host reference, which is itself checked against dense attention.
        for (grid, heads, dim, sparsity) in [
            ((4usize, 4usize, 4usize), 2usize, 64usize, 0.0f64),
            ((2, 3, 5), 2, 64, 0.0),
            ((5, 6, 9), 3, 128, 0.8),
            ((9, 8, 13), 2, 128, 0.8),
        ] {
            let plan = vsa::TilePlan::new(grid)?;
            let (b, seq, nb) = (1usize, plan.seq, plan.num_tiles());
            let topk = vsa::topk_for(sparsity, nb);
            let bh = b * heads;
            let n = bh * seq * dim;
            let (q, k, v, g) = (
                c.rand(n, 1.0),
                c.rand(n, 1.0),
                c.rand(n, 1.0),
                c.rand(n, 0.5),
            );
            let scale = 1.0 / (dim as f32).sqrt();
            let want =
                vsa::vsa_attention_host(&q, &k, &v, Some(&g), &plan, topk, b, heads, dim, scale)?;

            let dev = dev()?;
            let (qd, kd, vd, gd) = (
                dev.stream.memcpy_stod(&q)?,
                dev.stream.memcpy_stod(&k)?,
                dev.stream.memcpy_stod(&v)?,
                dev.stream.memcpy_stod(&g)?,
            );
            let plan_dev =
                ops::vsa_plan_upload(&plan.slot_src, &plan.block_sizes, vsa::TILE_ELEMS)?;
            // A group smaller than the tile count exercises the chunked loop.
            for group in [nb, 2.min(nb)] {
                // Pinned by name: on the first tensor-core run `auto` picked
                // the new kernel here too, and a "gather" failure was really a
                // second copy of the mma failure.
                std::env::set_var("FASTVIDEO_VSA_KERNEL", "gather");
                let got = vsa::vsa_attention_device(
                    &qd,
                    &kd,
                    &vd,
                    Some(&gd),
                    &plan_dev,
                    topk,
                    bh,
                    seq,
                    dim,
                    scale,
                    group,
                );
                std::env::remove_var("FASTVIDEO_VSA_KERNEL");
                let got = got?;
                let host = dev.stream.memcpy_dtov(&got)?;
                let tag = format!(
                    "vsa_{}x{}x{}_h{heads}_d{dim}_k{topk}_g{group}",
                    grid.0, grid.1, grid.2
                );
                // bf16 gathers on the fine stage, so this is bf16 round-off.
                c.cmp(&tag, &host, &want, 2e-2)?;
            }
            // The fused fine stage must land on the same answer as gather +
            // batched GEMM: same algorithm, different execution.
            std::env::set_var("FASTVIDEO_VSA_FUSED", "1");
            let fused = vsa::vsa_attention_device(
                &qd,
                &kd,
                &vd,
                Some(&gd),
                &plan_dev,
                topk,
                bh,
                seq,
                dim,
                scale,
                nb,
            )?;
            std::env::remove_var("FASTVIDEO_VSA_FUSED");
            let host_fused = dev.stream.memcpy_dtov(&fused)?;
            let tag = format!(
                "vsa_fused_{}x{}x{}_h{heads}_d{dim}_k{topk}",
                grid.0, grid.1, grid.2
            );
            c.cmp(&tag, &host_fused, &want, 2e-2)?;

            // The tensor-core fine stage: same answer as the host reference,
            // through mma.sync + ldmatrix + cp.async instead of a gather.
            // P is bf16 on this path exactly as on the gather path, so the
            // limit is the same bf16 round-off.
            if dim == 128 && dev.sm_major >= 8 {
                std::env::set_var("FASTVIDEO_VSA_KERNEL", "mma");
                let got = vsa::vsa_attention_device(
                    &qd,
                    &kd,
                    &vd,
                    Some(&gd),
                    &plan_dev,
                    topk,
                    bh,
                    seq,
                    dim,
                    scale,
                    nb,
                )?;
                std::env::remove_var("FASTVIDEO_VSA_KERNEL");
                let tag = format!(
                    "vsa_mma_{}x{}x{}_h{heads}_d{dim}_k{topk}",
                    grid.0, grid.1, grid.2
                );
                c.cmp(&tag, &dev.stream.memcpy_dtov(&got)?, &want, 2e-2)?;
                if dev.sm_major >= 9 {
                    std::env::set_var("FASTVIDEO_VSA_KERNEL", "tma");
                    let got = vsa::vsa_attention_device(
                        &qd,
                        &kd,
                        &vd,
                        Some(&gd),
                        &plan_dev,
                        topk,
                        bh,
                        seq,
                        dim,
                        scale,
                        nb,
                    )?;
                    std::env::remove_var("FASTVIDEO_VSA_KERNEL");
                    let tag = format!(
                        "vsa_tma_{}x{}x{}_h{heads}_d{dim}_k{topk}",
                        grid.0, grid.1, grid.2
                    );
                    c.cmp(&tag, &dev.stream.memcpy_dtov(&got)?, &want, 2e-2)?;
                }
            } else {
                c.report.note(
                    format!("vsa_mma_{}x{}x{}_skipped", grid.0, grid.1, grid.2),
                    serde_json::json!({"dim": dim, "sm_major": dev.sm_major, "needs": "dim 128, sm80+"}),
                );
            }

            // Tile means and top-k are exact, so they get tight limits of their own.
            let qc = ops::vsa_tile_mean_device(&qd, &plan_dev, bh, seq, dim)?;
            let mut want_mean = vec![0.0f32; bh * nb * dim];
            for h in 0..bh {
                for t in 0..nb {
                    let cnt = plan.block_sizes[t] as usize;
                    for sl in t * vsa::TILE_ELEMS..t * vsa::TILE_ELEMS + cnt {
                        let tok = plan.slot_src[sl] as usize;
                        for d in 0..dim {
                            want_mean[(h * nb + t) * dim + d] +=
                                q[(h * seq + tok) * dim + d] / cnt as f32;
                        }
                    }
                }
            }
            c.cmp(
                &format!("vsa_tile_mean_{}x{}x{}", grid.0, grid.1, grid.2),
                &down(&qc)?,
                &want_mean,
                op,
            )?;
        }

        // Speed, at the token counts the scalar fused kernel was rejected at
        // (1,456 / 4,368 / 13,104 — FVID-2026-09-18-fused-block-sparse-rejected
        // recorded 0.107 / 0.870 s for the gather path). Median of three
        // synchronized runs after a warm-up; the gather path is the baseline
        // and the number that matters is the ratio.
        let dev = dev()?;
        if dev.sm_major >= 8 {
            let time = |f: &mut dyn FnMut() -> anyhow::Result<()>| -> anyhow::Result<f64> {
                f()?;
                let mut t = Vec::new();
                for _ in 0..3 {
                    device::synchronize()?;
                    let s = std::time::Instant::now();
                    f()?;
                    device::synchronize()?;
                    t.push(s.elapsed().as_secs_f64());
                }
                t.sort_by(|a, b| a.total_cmp(b));
                Ok(t[1])
            };
            for grid in [(1usize, 28usize, 52usize), (3, 28, 52), (9, 28, 52)] {
                let plan = vsa::TilePlan::new(grid)?;
                let (heads, dim) = (12usize, 128usize);
                let (bh, seq, nb) = (heads, plan.seq, plan.num_tiles());
                let topk = vsa::topk_for(0.8, nb);
                let n = bh * seq * dim;
                let (q, k, v, g) = (
                    c.rand(n, 1.0),
                    c.rand(n, 1.0),
                    c.rand(n, 1.0),
                    c.rand(n, 0.5),
                );
                let (qd, kd, vd, gd) = (
                    dev.stream.memcpy_stod(&q)?,
                    dev.stream.memcpy_stod(&k)?,
                    dev.stream.memcpy_stod(&v)?,
                    dev.stream.memcpy_stod(&g)?,
                );
                let plan_dev =
                    ops::vsa_plan_upload(&plan.slot_src, &plan.block_sizes, vsa::TILE_ELEMS)?;
                let scale = 1.0 / (dim as f32).sqrt();
                let mut run = |kernel: &str| -> anyhow::Result<f64> {
                    std::env::set_var("FASTVIDEO_VSA_KERNEL", kernel);
                    let r = time(&mut || {
                        vsa::vsa_attention_device(
                            &qd,
                            &kd,
                            &vd,
                            Some(&gd),
                            &plan_dev,
                            topk,
                            bh,
                            seq,
                            dim,
                            scale,
                            32,
                        )?;
                        Ok(())
                    });
                    std::env::remove_var("FASTVIDEO_VSA_KERNEL");
                    r
                };
                let gather_s = run("gather")?;
                let mma_s = run("mma")?;
                c.report.note(
                    format!("vsa_fine_time_{}tok", seq),
                    serde_json::json!({
                        "tokens": seq, "tiles": nb, "topk": topk,
                        "gather_s": gather_s, "mma_s": mma_s,
                        "mma_speedup": gather_s / mma_s,
                    }),
                );
            }
        }
        Ok(())
    })?;

    group(&mut c, "sol", |c| {
        // Fused Sol-Attn (sol_prep_* + sol_mma_fwd) against the
        // reference-faithful host oracle, stage by stage: pooled Kc/Vc,
        // thresholds from the device Kc, route ballots (flips only in the
        // near-tie band), output and natural-log LSE. Data is "structured"
        // (per-block bases + noise) so routing is non-trivial.
        use fastvideo_models::sol_attn::{
            num_blocks, pool_kv_faithful, round_all, sink_blocks, sol_attn_bhsd,
            sol_attn_head_faithful, threshold_faithful, SolNumerics, SolParams, SolThresh,
            ROUTE_GROUP,
        };
        const D: usize = 128;
        let dev = dev()?;
        if dev.sm_major < 8 {
            c.report.note(
                "sol_skipped",
                json!({"sm_major": dev.sm_major, "needs": "sm80+ (bf16 mma.sync)"}),
            );
            return Ok(());
        }
        let faithful = SolNumerics {
            bf16_faithful: true,
        };
        let sc = 1.0 / (D as f32).sqrt();
        let diag = |tau: f32| SolParams::diag(tau, sc);
        let sunk = |tau: f32, start: Option<usize>, len: usize| SolParams {
            sink_start: start,
            sink_tokens: len,
            ..SolParams::diag(tau, sc)
        };
        let exact = SolParams {
            thresh: SolThresh::Exact,
            ..SolParams::diag(1.0, sc)
        };
        let cases: Vec<(String, usize, usize, SolParams)> = vec![
            ("t4096_tau1".into(), 2, 4096, diag(1.0)),
            ("t4096_tau1.25".into(), 2, 4096, diag(1.25)),
            ("t4096_tau1.5".into(), 2, 4096, diag(1.5)),
            ("t4000_tail32".into(), 2, 4000, diag(1.0)),
            ("t4033_tail1".into(), 2, 4033, diag(1.0)),
            ("t8256_g3".into(), 2, 8256, diag(1.25)),
            ("sink_suffix100".into(), 2, 4096, sunk(1.0, None, 100)),
            ("sink_1000_300".into(), 2, 4096, sunk(1.0, Some(1000), 300)),
            ("sink_all".into(), 1, 2048, sunk(1.0, Some(0), 2048)),
            ("tau_neg_1e4".into(), 1, 2048, diag(-1.0e4)),
            ("tau_1e4_local".into(), 2, 4096, diag(1.0e4)),
            ("tiny_1".into(), 1, 1, diag(1.0)),
            ("tiny_63".into(), 1, 63, diag(1.0)),
            ("tiny_64".into(), 1, 64, diag(1.0)),
            ("tiny_65".into(), 1, 65, diag(1.0)),
            ("tiny_130".into(), 1, 130, diag(1.0)),
            ("exact_t4096".into(), 2, 4096, exact),
            ("batch2x3_t1000".into(), 6, 1000, diag(1.25)),
        ];
        let structured = |c: &mut Ctx<'_>, bh: usize, tokens: usize| -> Vec<f32> {
            let n = num_blocks(tokens);
            let base = c.rand(bh * n * D, 1.5);
            let common = c.rand(bh * n * D, 1.5);
            let noise = c.rand(bh * tokens * D, 0.3);
            (0..bh * tokens * D)
                .map(|i| {
                    let (h, t, d) = (i / (tokens * D), (i / D) % tokens, i % D);
                    let b = t / 64;
                    let src = if b % 4 < 2 { &common } else { &base };
                    src[(h * n + b) * D + d] + noise[i]
                })
                .collect()
        };
        let bf16_down = |x: &CudaSlice<half::bf16>| -> anyhow::Result<Vec<f32>> {
            Ok(dev
                .stream
                .memcpy_dtov(x)?
                .iter()
                .map(|b| b.to_f32())
                .collect())
        };
        for (tag, bh, tokens, p) in cases {
            let q = structured(c, bh, tokens);
            let k = structured(c, bh, tokens);
            let v = c.rand(bh * tokens * D, 1.0);
            let (qd, kd, vd) = (up(&q)?, up(&k)?, up(&v)?);
            let prep =
                ops::sol_prep_device(&qd, &kd, &vd, bh, tokens, D, p.tau, p.scale, p.thresh)?;
            let sinks = sink_blocks(tokens, p.sink_start, p.sink_tokens);
            let fwd = ops::sol_fwd_device(&prep, p.scale, sinks, true, true)?;
            let out = down(&fwd.out)?;
            let lse = down(fwd.lse.as_ref().expect("lse requested"))?;
            let route = dev
                .stream
                .memcpy_dtov(fwd.route.as_ref().expect("route requested"))?;
            let kc_dev = bf16_down(&prep.kc)?;
            let vc_dev = bf16_down(&prep.vc)?;
            let thr_dev = down(&prep.thr)?;

            let n = num_blocks(tokens);
            let groups = n.div_ceil(ROUTE_GROUP);
            let stride = tokens * D;
            let (mut want_out, mut want_lse) = (Vec::new(), Vec::new());
            let (mut kv_ulp, mut thr_err) = (0.0f32, 0.0f32);
            let (mut flips, mut band_violations, mut forced_flips, mut exact_bits) =
                (0, 0, 0, 0usize);
            for h in 0..bh {
                let s = h * stride..(h + 1) * stride;
                let head = sol_attn_head_faithful(
                    &q[s.clone()],
                    &k[s.clone()],
                    &v[s.clone()],
                    tokens,
                    D,
                    &p,
                    faithful,
                );
                let kr = round_all(&k[s.clone()], faithful);
                let vr = round_all(&v[s.clone()], faithful);
                let (kc, vc) = pool_kv_faithful(&kr, &vr, tokens, D, faithful);
                let blk = h * n * D..(h + 1) * n * D;
                for (a, b) in kc_dev[blk.clone()]
                    .iter()
                    .zip(&kc)
                    .chain(vc_dev[blk.clone()].iter().zip(&vc))
                {
                    // In units of one bf16 ulp of the reference value.
                    kv_ulp = kv_ulp.max((a - b).abs() / (b.abs() / 128.0).max(1e-30));
                }
                let qr = round_all(&q[s], faithful);
                let thr = threshold_faithful(&qr, &kc_dev[blk], tokens, D, &p, faithful);
                for (a, b) in thr_dev[h * n..(h + 1) * n].iter().zip(&thr) {
                    thr_err = thr_err.max((a - b).abs() / b.abs().max(1.0));
                }
                for i in 0..n {
                    for j in 0..n {
                        let word = route[(h * n + i) * 2 * groups + j / 32];
                        let got = (word >> (j % 32)) & 1 == 1;
                        exact_bits += usize::from(got);
                        if got != head.mask[i * n + j] {
                            flips += 1;
                            if i.abs_diff(j) <= 1 || (sinks.0..sinks.1).contains(&j) {
                                forced_flips += 1;
                            }
                            let th = head.threshold[i];
                            if (head.col_mean[i * n + j] - th).abs() > 1e-3 * th.abs().max(1.0) {
                                band_violations += 1;
                            }
                        }
                    }
                }
                want_out.extend(head.out);
                want_lse.extend(head.lse);
            }
            let pairs = bh * n * n;
            c.report.check(
                format!("sol_prep_kv_{tag}"),
                kv_ulp <= 1.0,
                json!({"max_bf16_ulp": kv_ulp}),
                json!({"max_bf16_ulp": 1.0}),
            )?;
            c.report.check(
                format!("sol_prep_thr_{tag}"),
                thr_err <= 1e-4,
                json!({"max_rel": thr_err}),
                json!({"max_rel": 1e-4}),
            )?;
            c.report.check(
                format!("sol_route_{tag}"),
                forced_flips == 0 && band_violations == 0 && flips * 1000 <= pairs,
                json!({"flips": flips, "pairs": pairs, "forced_flips": forced_flips,
                       "outside_band": band_violations,
                       "exact_fraction": exact_bits as f64 / pairs as f64}),
                json!({"max_flip_fraction": 1e-3, "forced_flips": 0, "outside_band": 0}),
            )?;
            let d = diff(&out, &want_out);
            let mx = out
                .iter()
                .zip(&want_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            c.report.check(
                format!("sol_out_{tag}"),
                d.within(1e-2) && mx <= 3e-2,
                json!({"diff": d.to_json(), "max_abs": mx}),
                json!({"rel_l2": 1e-2, "max_abs": 3e-2}),
            )?;
            let lerr = lse
                .iter()
                .zip(&want_lse)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            c.report.check(
                format!("sol_lse_{tag}"),
                lerr <= 2e-3,
                json!({"max_abs": lerr}),
                json!({"max_abs": 2e-3}),
            )?;
            // The f32 "ideal" oracle (per-row fold order, no bf16) — only
            // for diag without sinks, which it shares the API of.
            if p.thresh == SolThresh::Diag && p.sink_tokens == 0 {
                let ideal = sol_attn_bhsd(&q, &k, &v, 1, bh, tokens, D, p.tau, sc, None, 0)
                    .map_err(|e| anyhow::anyhow!(e))?;
                c.cmp(&format!("sol_out_vs_ideal_{tag}"), &out, &ideal, 2e-2)?;
            }
        }
        // All-exact through the public entry must equal dense SDPA.
        let (b, h, seq) = (1usize, 2usize, 1100usize);
        let n = b * h * seq * D;
        let (q, k, v) = (c.rand(n, 1.0), c.rand(n, 1.0), c.rand(n, 1.0));
        let want = ref_sdpa(&q, &k, &v, b * h, seq, seq, D, sc);
        let shape = [b, h, seq, D];
        let (qt, kt, vt) = (t(q, &shape)?, t(k, &shape)?, t(v, &shape)?);
        let got = fastvideo_cudarc::sol_attn::sol_attn(&qt, &kt, &vt, 1.0, Some(sc), Some(0), seq)?;
        c.cmp("sol_entry_all_exact_vs_sdpa", &host_of(&got)?, &want, 5e-3)?;

        // Speed of the four launches at a typical video shape.
        let (bh, tokens) = (16usize, 8192usize);
        let q = structured(c, bh, tokens);
        let k = structured(c, bh, tokens);
        let v = c.rand(bh * tokens * D, 1.0);
        let (qd, kd, vd) = (up(&q)?, up(&k)?, up(&v)?);
        let p = diag(1.25);
        let run = || -> anyhow::Result<()> {
            let _ = ops::sol_fused_device(&qd, &kd, &vd, bh, tokens, D, &p)?;
            dev.synchronize()?;
            Ok(())
        };
        run()?;
        let mut times = Vec::new();
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            run()?;
            times.push(t0.elapsed().as_secs_f64());
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let prep = ops::sol_prep_device(&qd, &kd, &vd, bh, tokens, D, p.tau, p.scale, p.thresh)?;
        let fwd = ops::sol_fwd_device(&prep, p.scale, (0, 0), false, true)?;
        let route = dev.stream.memcpy_dtov(fwd.route.as_ref().expect("route"))?;
        let nt = num_blocks(tokens);
        let exact: u32 = route.iter().map(|w| w.count_ones()).sum();
        c.report.note(
            format!("sol_time_bh{bh}_t{tokens}"),
            json!({"median_s": times[1], "exact_fraction": exact as f64 / (bh * nt * nt) as f64}),
        );
        Ok(())
    })?;

    group(&mut c, "pisa", |c| {
        // PISA score route (`route=score`, block 64) on the device against
        // the f32 host oracle `fastvideo_models::pisa_attn::pisa_attn_bhsd`
        // (exact selected blocks, zeroth-order remainder, first-order tail
        // term): the fused tensor-core route (`pisa_mma_fwd`, bf16 operands)
        // and the multi-launch legacy route (f32). Data is "structured"
        // (per-block bases + noise) so the top-k is not a coin flip. Then
        // the speed of fused PISA 0.9 vs the legacy route and dense SDPA at
        // the Wan2.2-5B and LTX-2.3 stage-2 token counts.
        use fastvideo_models::pisa_attn::{pisa_attn_bhsd, pisa_attn_head_zeroth};
        use fastvideo_models::sol_attn::num_blocks;
        const D: usize = 128;
        let dev = dev()?;
        if dev.sm_major < 8 {
            c.report.note(
                "pisa_skipped",
                json!({"sm_major": dev.sm_major, "needs": "sm80+ (bf16 mma.sync)"}),
            );
            return Ok(());
        }
        let sc = 1.0 / (D as f32).sqrt();
        let structured = |c: &mut Ctx<'_>, bh: usize, tokens: usize| -> Vec<f32> {
            let n = num_blocks(tokens);
            let base = c.rand(bh * n * D, 1.5);
            let common = c.rand(bh * n * D, 1.5);
            let noise = c.rand(bh * tokens * D, 0.3);
            (0..bh * tokens * D)
                .map(|i| {
                    let (h, t, d) = (i / (tokens * D), (i / D) % tokens, i % D);
                    let b = t / 64;
                    let src = if b % 4 < 2 { &common } else { &base };
                    src[(h * n + b) * D + d] + noise[i]
                })
                .collect()
        };
        for (tag, bh, tokens, sp) in [
            ("t1000_sp0.9", 2usize, 1000usize, 0.9f64),
            ("t2048_sp0.5", 2, 2048, 0.5),
            ("t4100_sp0.9", 2, 4100, 0.9),
            ("t4033_sp0.75", 1, 4033, 0.75),
            // 313 blocks: five 64-block route groups (bitmap words 0-9).
            ("t20000_sp0.9", 1, 20_000, 0.9),
        ] {
            let q = structured(c, bh, tokens);
            let k = structured(c, bh, tokens);
            let v = c.rand(bh * tokens * D, 1.0);
            let want =
                pisa_attn_bhsd(&q, &k, &v, 1, bh, tokens, D, sp, sc).map_err(anyhow::Error::msg)?;
            // How far the first-order term moves the output: a route that
            // dropped it would miss the oracle by about this much.
            let stride = tokens * D;
            let zeroth: Vec<f32> = (0..bh)
                .flat_map(|h| {
                    let r = h * stride..(h + 1) * stride;
                    pisa_attn_head_zeroth(&q[r.clone()], &k[r.clone()], &v[r], tokens, D, sp, sc)
                })
                .collect();
            let (qd, kd, vd) = (up(&q)?, up(&k)?, up(&v)?);
            let fused = down(&ops::pisa_fused_device(
                &qd, &kd, &vd, bh, tokens, D, sp, sc,
            )?)?;
            let first_order = diff(&zeroth, &want);
            let d = diff(&fused, &want);
            c.report.check(
                format!("pisa_fused_vs_oracle_{tag}"),
                d.within(2e-2),
                json!({"diff": d.to_json(), "first_order_term": first_order.to_json()}),
                json!({"rel_l2": 2e-2}),
            )?;
            let legacy = down(&ops::pisa_attn_device_legacy(
                &qd, &kd, &vd, 1, bh, tokens, D, sp, sc,
            )?)?;
            c.cmp(
                &format!("pisa_legacy_vs_oracle_{tag}"),
                &legacy,
                &want,
                1e-3,
            )?;
        }
        // Sparsity 0: every block is selected, so PISA is dense attention.
        let (bh, seq) = (2usize, 1100usize);
        let n = bh * seq * D;
        let (q, k, v) = (c.rand(n, 1.0), c.rand(n, 1.0), c.rand(n, 1.0));
        let want = ref_sdpa(&q, &k, &v, bh, seq, seq, D, sc);
        let (qd, kd, vd) = (up(&q)?, up(&k)?, up(&v)?);
        let got = down(&ops::pisa_fused_device(&qd, &kd, &vd, bh, seq, D, 0.0, sc)?)?;
        c.cmp("pisa_fused_sparsity0_vs_sdpa", &got, &want, 5e-3)?;
        // The public entry (BHSD tensors) takes the fused route.
        let shape = [1, bh, seq, D];
        let (qt, kt, vt) = (
            t(q.clone(), &shape)?,
            t(k.clone(), &shape)?,
            t(v.clone(), &shape)?,
        );
        let entry = fastvideo_cudarc::pisa_attn::pisa_attn(&qt, &kt, &vt, 0.0, Some(sc))?;
        c.cmp(
            "pisa_entry_sparsity0_vs_sdpa",
            &host_of(&entry)?,
            &want,
            5e-3,
        )?;

        // Speed: Wan2.2 TI2V-5B (24 heads, 27 280 tokens at 704x1280x121)
        // and LTX-2.3 HQ stage 2 (32 heads, 75 600 tokens). One warm-up,
        // then the median of three (legacy: one call, it is the slow path).
        let median =
            |f: &mut dyn FnMut() -> anyhow::Result<()>, reps: usize| -> anyhow::Result<f64> {
                f()?;
                dev.synchronize()?;
                let mut ts = Vec::new();
                for _ in 0..reps {
                    let t0 = std::time::Instant::now();
                    f()?;
                    dev.synchronize()?;
                    ts.push(t0.elapsed().as_secs_f64());
                }
                ts.sort_by(|a, b| a.total_cmp(b));
                Ok(ts[ts.len() / 2])
            };
        for (bh, tokens, with_legacy) in [(24usize, 27_280usize, true), (32, 75_600, false)] {
            let n = bh * tokens * D;
            let (q, k, v) = (c.rand(n, 1.0), c.rand(n, 1.0), c.rand(n, 1.0));
            let (qd, kd, vd) = (up(&q)?, up(&k)?, up(&v)?);
            let fused_s = median(
                &mut || {
                    ops::pisa_fused_device(&qd, &kd, &vd, bh, tokens, D, 0.9, sc)?;
                    Ok(())
                },
                3,
            )?;
            let legacy_s = if with_legacy {
                let t0 = std::time::Instant::now();
                ops::pisa_attn_device_legacy(&qd, &kd, &vd, 1, bh, tokens, D, 0.9, sc)?;
                dev.synchronize()?;
                Some(t0.elapsed().as_secs_f64())
            } else {
                None
            };
            drop((qd, kd, vd));
            let shape = [1, bh, tokens, D];
            let (qt, kt, vt) = (t(q, &shape)?, t(k, &shape)?, t(v, &shape)?);
            let dense_s = median(
                &mut || {
                    sdpa::sdpa(&qt, &kt, &vt, &sdpa::Plan::dense(None))?;
                    Ok(())
                },
                3,
            )?;
            c.report.check(
                format!("pisa_time_bh{bh}_t{tokens}"),
                fused_s < dense_s,
                json!({"fused_s": fused_s, "dense_sdpa_s": dense_s, "legacy_s": legacy_s,
                       "dense_over_fused": dense_s / fused_s,
                       "legacy_over_fused": legacy_s.map(|l| l / fused_s)}),
                json!({"fused_s": "< dense_sdpa_s"}),
            )?;
        }
        Ok(())
    })?;

    group(&mut c, "attention", |c| {
        // Includes the Wan VAE mid-block shape (one 384-wide head) and a small
        // score budget that forces the chunked in-place path.
        for (b, h, sq, sk, d, budget) in [
            (1usize, 2usize, 70usize, 70usize, 64usize, usize::MAX),
            (2, 12, 257, 257, 128, usize::MAX),
            (1, 12, 300, 512, 128, usize::MAX),
            (2, 12, 300, 512, 128, 12 * 512 * 64),
            (2, 1, 256, 256, 384, usize::MAX),
        ] {
            let q = c.rand(b * h * sq * d, 1.0);
            let kk = c.rand(b * h * sk * d, 1.0);
            let v = c.rand(b * h * sk * d, 1.0);
            let scale = 1.0 / (d as f32).sqrt();
            let want = ref_sdpa(&q, &kk, &v, b * h, sq, sk, d, scale);
            let (qt, kt, vt) = (
                t(q, &[b, h, sq, d])?,
                t(kk, &[b, h, sk, d])?,
                t(v, &[b, h, sk, d])?,
            );
            let tag = format!("{b}x{h}x{sq}x{sk}x{d}");
            let dense = attn::device_dense_sdpa_with_budget(&qt, &kt, &vt, Some(scale), budget)?
                .ok_or_else(|| anyhow::anyhow!("dense sdpa declined on a live device"))?;
            let chunked = if budget == usize::MAX { "" } else { "_chunked" };
            c.cmp(
                &format!("dense_sdpa{chunked}_{tag}"),
                &host_of(&dense)?,
                &want,
                gemm.max(op),
            )?;
            if d % 32 == 0 && d <= attn::FLASH_MAX_HEAD_DIM {
                let got = attn::device_flash_sdpa(&qt, &kt, &vt, Some(scale))?
                    .ok_or_else(|| anyhow::anyhow!("flash declined"))?;
                c.cmp(
                    &format!("flash_sdpa_{tag}"),
                    &host_of(&got)?,
                    &want,
                    op.max(1e-4),
                )?;
            }
        }
        Ok(())
    })?;

    group(&mut c, "flash_mma", |c| {
        // Fused tensor-core dense SDPA (flash_mma_fwd_d{64,128}), the default
        // dense path on bf16 sm80+ contexts. Its numerics are bf16 Q/K/V and
        // bf16 P with f32 softmax/accumulation, so it is held to 1e-2 vs the
        // f32 reference and to 2e-3 vs the same reference on bf16-rounded
        // inputs (what is left is only P's rounding). Shapes cover query and
        // key tails, sq != sk, B*H > 1, one-key / one-query edges and scores
        // large enough to exercise the online-softmax rescale.
        let dev = dev()?;
        if !attn::mma_sdpa_supported(1, 1, 1, 1, 128, dev.sm_major) {
            c.report.note(
                "flash_mma_skipped",
                json!({"sm_major": dev.sm_major, "needs": "sm80+ (bf16 mma.sync)"}),
            );
            return Ok(());
        }
        let round = |x: &[f32]| -> Vec<f32> {
            x.iter()
                .map(|&v| half::bf16::from_f32(v).to_f32())
                .collect()
        };
        for (b, h, sq, sk, d, std) in [
            (1usize, 1usize, 1usize, 1usize, 128usize, 1.0f32),
            (1, 2, 64, 64, 128, 1.0),
            (1, 2, 70, 70, 64, 1.0),
            (2, 3, 257, 257, 128, 1.0),
            (1, 4, 300, 512, 128, 1.0),
            (2, 2, 1000, 333, 64, 1.0),
            (1, 3, 130, 1, 128, 1.0),
            (1, 2, 63, 4097, 128, 1.0),
            (2, 2, 1024, 1024, 128, 2.0),
            (1, 2, 2048, 2048, 128, 1.0),
        ] {
            let bh = b * h;
            let q = c.rand(bh * sq * d, std);
            let kk = c.rand(bh * sk * d, std);
            let v = c.rand(bh * sk * d, 1.0);
            let scale = 1.0 / (d as f32).sqrt();
            let want = ref_sdpa(&q, &kk, &v, bh, sq, sk, d, scale);
            let want_bf16_in = ref_sdpa(&round(&q), &round(&kk), &round(&v), bh, sq, sk, d, scale);
            let (qt, kt, vt) = (
                t(q, &[b, h, sq, d])?,
                t(kk, &[b, h, sk, d])?,
                t(v, &[b, h, sk, d])?,
            );
            let tag = format!("{b}x{h}x{sq}x{sk}x{d}_s{std}");
            let got = attn::device_mma_sdpa(&qt, &kt, &vt, Some(scale), false)?
                .ok_or_else(|| anyhow::anyhow!("fused mma sdpa declined {tag}"))?;
            let got = host_of(&got)?;
            c.cmp(&format!("mma_sdpa_{tag}_vs_f32"), &got, &want, 1e-2)?;
            c.cmp(
                &format!("mma_sdpa_{tag}_vs_bf16_in"),
                &got,
                &want_bf16_in,
                2e-3,
            )?;
            let got16 = attn::device_mma_sdpa(&qt, &kt, &vt, Some(scale), true)?
                .ok_or_else(|| anyhow::anyhow!("fused mma sdpa (bf16 out) declined {tag}"))?;
            c.cmp(
                &format!("mma_sdpa_{tag}_bf16_out_vs_f32"),
                &host_of(&got16)?,
                &want,
                1e-2,
            )?;
        }
        // Default dispatch: an unmasked SDPA must reach the fused kernel (its
        // output matches the direct call bit for bit) unless the context is
        // not bf16 math, where it must still match the f32 reference.
        {
            let (b, h, sq, sk, d) = (1usize, 2usize, 200usize, 300usize, 128usize);
            let q = c.rand(b * h * sq * d, 1.0);
            let kk = c.rand(b * h * sk * d, 1.0);
            let v = c.rand(b * h * sk * d, 1.0);
            let (qt, kt, vt) = (
                t(q, &[b, h, sq, d])?,
                t(kk, &[b, h, sk, d])?,
                t(v, &[b, h, sk, d])?,
            );
            let routed = sdpa::sdpa(&qt, &kt, &vt, &sdpa::Plan::dense(None))?;
            let direct = attn::device_mma_sdpa(&qt, &kt, &vt, None, false)?
                .ok_or_else(|| anyhow::anyhow!("fused mma sdpa declined"))?;
            let (routed, direct) = (host_of(&routed)?, host_of(&direct)?);
            let identical = routed == direct;
            let expect_fused = attn::mma_sdpa_default()
                && fastvideo_cudarc::rt::sdpa_rule::backend()
                    == fastvideo_cudarc::rt::sdpa_rule::Backend::Dense
                && !fastvideo_cudarc::rt::tensor::bf16_activations();
            c.report.check(
                "mma_sdpa_default_dispatch",
                !expect_fused || identical,
                json!({"fused_default": expect_fused, "identical": identical}),
                json!({"identical_when_default": true}),
            )?;
        }
        // Speed at the H3 video shape (38k tokens, d=128), 8 heads: fused
        // kernel vs the cuBLAS score-materialising path it replaces.
        {
            let (b, h, s, d) = (1usize, 8usize, 38_016usize, 128usize);
            let q = c.rand(b * h * s * d, 1.0);
            let kk = c.rand(b * h * s * d, 1.0);
            let v = c.rand(b * h * s * d, 1.0);
            let (qt, kt, vt) = (
                t(q, &[b, h, s, d])?,
                t(kk, &[b, h, s, d])?,
                t(v, &[b, h, s, d])?,
            );
            // Pre-cast so neither side pays a per-call f32->bf16 cast the
            // model would already have done in bf16-activation runs; the
            // cuBLAS path takes f32 operands as models hand them over.
            let (q16, k16, v16) = (
                qt.quantize_bf16()?,
                kt.quantize_bf16()?,
                vt.quantize_bf16()?,
            );
            let time = |f: &dyn Fn() -> anyhow::Result<()>| -> anyhow::Result<f64> {
                f()?;
                dev.synchronize()?;
                let mut times = Vec::new();
                for _ in 0..3 {
                    let t0 = std::time::Instant::now();
                    f()?;
                    dev.synchronize()?;
                    times.push(t0.elapsed().as_secs_f64());
                }
                times.sort_by(|a, b| a.total_cmp(b));
                Ok(times[1])
            };
            let fused_s = time(&|| {
                attn::device_mma_sdpa(&q16, &k16, &v16, None, false)?
                    .ok_or_else(|| anyhow::anyhow!("fused declined"))?;
                Ok(())
            })?;
            let fused_f32_in_s = time(&|| {
                attn::device_mma_sdpa(&qt, &kt, &vt, None, false)?
                    .ok_or_else(|| anyhow::anyhow!("fused declined"))?;
                Ok(())
            })?;
            let cublas_s = time(&|| {
                attn::device_dense_sdpa_with_budget(&qt, &kt, &vt, None, attn::DENSE_SCORE_BUDGET)?
                    .ok_or_else(|| anyhow::anyhow!("dense declined"))?;
                Ok(())
            })?;
            let flops = 4.0 * (h * s * s * d) as f64;
            c.report.note(
                format!("mma_sdpa_time_h{h}_t{s}_d{d}"),
                json!({
                    "fused_s": fused_s,
                    "fused_f32_inputs_s": fused_f32_in_s,
                    "cublas_dense_s": cublas_s,
                    "speedup": cublas_s / fused_s,
                    "fused_tflops": flops / fused_s / 1e12,
                }),
            );
        }
        Ok(())
    })?;

    // Phase 3b kernels vs the kernels they replace, then real-shape timings.
    group(&mut c, "attn2_parity", attn2::parity)?;
    group(&mut c, "attn_bench", attn2::bench)?;
    // sm_120 dense tuning (fwd3, cuDNN SDPA graphs) and the VSA stage breakdown.
    group(&mut c, "attn3_parity", attn3::parity)?;
    group(&mut c, "attn3_bench", attn3::bench)?;
    // The offline generator of the fixed dense-SDPA rule (rt::sdpa_rule).
    group(&mut c, "sdpa_rule", attn3::sdpa_rule)?;
    // Repeat runs of the order- or selection-sensitive kernels, bit for bit.
    group(&mut c, "determinism", determinism::run)?;
    group(&mut c, "moe_aot", moe_aot::run)?;
    group(&mut c, "attn_aot", attn_aot::run)?;
    group(&mut c, "vsa_stages", attn3::vsa_stages)?;
    group(&mut c, "attn_dc", attn2::dc_parity)?;
    group(&mut c, "vsa_dc", vsa_dc::run)?;
    // H3 video VAE ops at real shapes (opt-in: `--groups h3vae_bench`).
    group(&mut c, "h3vae_bench", h3vae::bench)?;

    // The conv rows' name prefix: with `cudnn-ref` the Tensor convs they run are
    // cuDNN's (the reference); in a served build they are the in-tree kernels.
    const CONV_REF: &str = if cfg!(feature = "cudnn-ref") {
        "cudnn_"
    } else {
        ""
    };
    group(&mut c, "conv", |c| {
        // conv2d (patch embed, VAE resample): pad/stride variants + bias.
        let (n, ci, h, w, co) = (2usize, 3usize, 17usize, 20usize, 6usize);
        let x = c.rand(n * ci * h * w, 1.0);
        let wt = c.rand(co * ci * 9, 0.2);
        let bias = c.rand(co, 0.1);
        let (xt, wtt, bt) = (
            t(x.clone(), &[n, ci, h, w])?,
            t(wt.clone(), &[co, ci, 3, 3])?,
            t(bias.clone(), &[co])?,
        );
        for (pad, stride) in [(0usize, 1usize), (1, 1), (1, 2)] {
            let got = xt.conv2d(&wtt, Some(&bt), pad, stride)?;
            let (want, _) = ref_conv3d(
                &x,
                &wt,
                Some(&bias),
                (n, ci, 1, h, w),
                (co, 1, 3, 3),
                (0, pad, pad),
                (1, stride, stride),
            );
            c.cmp(
                &format!("{CONV_REF}conv2d_p{pad}_s{stride}"),
                &host_of(&got)?,
                &want,
                gemm.max(op),
            )?;
        }
        // 1×1 conv2d → GEMM path.
        let w1 = c.rand(co * ci, 0.3);
        let got = xt.conv2d(&t(w1.clone(), &[co, ci, 1, 1])?, Some(&bt), 0, 1)?;
        let (want, _) = ref_conv3d(
            &x,
            &w1,
            Some(&bias),
            (n, ci, 1, h, w),
            (co, 1, 1, 1),
            (0, 0, 0),
            (1, 1, 1),
        );
        c.cmp("conv2d_1x1_gemm", &host_of(&got)?, &want, gemm.max(op))?;

        // 3-D: cuDNN N-D and temporal unfold, stride 1 and spatial stride 2.
        for (dims, stride) in [
            ((1usize, 4usize, 5usize, 9usize, 11usize), [1usize, 1, 1]),
            ((2, 3, 4, 10, 12), [1, 2, 2]),
        ] {
            let (n, ic, it, ih, iw) = dims;
            let oc = 5usize;
            let x = c.rand(n * ic * it * ih * iw, 1.0);
            let w = c.rand(oc * ic * 27, 0.2);
            let bias = c.rand(oc, 0.1);
            let (want, _) = ref_conv3d(
                &x,
                &w,
                Some(&bias),
                dims,
                (oc, 3, 3, 3),
                (0, 1, 1),
                (stride[0], stride[1], stride[2]),
            );
            let xt = t(x, &[n, ic, it, ih, iw])?;
            let wt = t(w, &[oc, ic, 3, 3, 3])?;
            let tag = format!("{n}x{ic}x{it}x{ih}x{iw}_s{}", stride[1]);
            let got = xt.conv3d(&wt, Some(&t(bias.clone(), &[oc])?), [0, 1, 1], stride)?;
            c.cmp(
                &format!("{CONV_REF}conv3d_{tag}"),
                &host_of(&got)?,
                &want,
                gemm.max(op),
            )?;
            #[cfg(feature = "cudnn-ref")]
            {
                let (x_dev, w_dev) = (xt.device_slice().unwrap(), wt.device_slice().unwrap());
                let (y, y_shape) =
                    conv::conv3d_unfold(x_dev, &xt.shape, w_dev, &wt.shape, [1, 1], stride)?;
                let got =
                    CudaTensor::from_device_slice(y, y_shape)?.add_bias(&t(bias, &[oc])?, 1)?;
                c.cmp(
                    &format!("unfold_conv3d_{tag}"),
                    &host_of(&got)?,
                    &want,
                    gemm.max(op),
                )?;
            }
        }
        // 1×1×1 conv3d → GEMM path.
        let (n, ic, tt, hh, ww, oc) = (1usize, 6usize, 3usize, 5usize, 7usize, 4usize);
        let x = c.rand(n * ic * tt * hh * ww, 1.0);
        let w = c.rand(oc * ic, 0.3);
        let got = t(x.clone(), &[n, ic, tt, hh, ww])?.conv3d(
            &t(w.clone(), &[oc, ic, 1, 1, 1])?,
            None,
            [0, 0, 0],
            [1, 1, 1],
        )?;
        let (want, _) = ref_conv3d(
            &x,
            &w,
            None,
            (n, ic, tt, hh, ww),
            (oc, 1, 1, 1),
            (0, 0, 0),
            (1, 1, 1),
        );
        c.cmp("conv3d_1x1x1_gemm", &host_of(&got)?, &want, gemm.max(op))?;

        // WO-3c: a k = s, pad 0 conv (a patch embed) is space-to-depth plus
        // the GEMM: Wan's 2x2 per frame (with an odd tail the conv drops) and
        // H3 vision's k = s = [2, 16, 16] from 3 channels, vs the f64 reference
        // at the GEMM's tolerance.
        {
            let (n, ci, h, w, co) = (2usize, 16usize, 13usize, 15usize, 64usize);
            let x = c.rand(n * ci * h * w, 1.0);
            let wt = c.rand(co * ci * 4, 0.2);
            let bias = c.rand(co, 0.1);
            let got = t(x.clone(), &[n, ci, h, w])?.conv2d(
                &t(wt.clone(), &[co, ci, 2, 2])?,
                Some(&t(bias.clone(), &[co])?),
                0,
                2,
            )?;
            let (want, _) = ref_conv3d(
                &x,
                &wt,
                Some(&bias),
                (n, ci, 1, h, w),
                (co, 1, 2, 2),
                (0, 0, 0),
                (1, 2, 2),
            );
            c.cmp("patch_conv_wan", &host_of(&got)?, &want, gemm.max(op))?;
        }
        {
            let (n, ci, tt, h, w, co) = (3usize, 3usize, 4usize, 32usize, 48usize, 96usize);
            let x = c.rand(n * ci * tt * h * w, 1.0);
            let wt = c.rand(co * ci * 2 * 16 * 16, 0.05);
            let bias = c.rand(co, 0.1);
            let got = t(x.clone(), &[n, ci, tt, h, w])?.conv3d(
                &t(wt.clone(), &[co, ci, 2, 16, 16])?,
                Some(&t(bias.clone(), &[co])?),
                [0, 0, 0],
                [2, 16, 16],
            )?;
            let (want, _) = ref_conv3d(
                &x,
                &wt,
                Some(&bias),
                (n, ci, tt, h, w),
                (co, 2, 16, 16),
                (0, 0, 0),
                (2, 16, 16),
            );
            c.cmp("patch_conv_h3", &host_of(&got)?, &want, gemm.max(op))?;
        }

        // WO-3c: the direct f32 kernel (`conv_direct`), device vs the f64
        // reference at the f32 tolerance: a dense 2-D conv with stride and
        // padding, a dilated one (the reference takes the zero-dilated
        // filter), grouped and depthwise 2-D convs (TAEHV, Sana) through
        // `conv2d_groups`, and the depthwise temporal / grouped strided 3-D
        // convs (Spark, encoders) through `conv3d_groups`.
        {
            let (n, ci, h, w, co) = (2usize, 5usize, 17usize, 20usize, 6usize);
            let x = c.rand(n * ci * h * w, 1.0);
            let wt = c.rand(co * ci * 9, 0.2);
            let (xt, wtt) = (
                t(x.clone(), &[n, ci, h, w])?,
                t(wt.clone(), &[co, ci, 3, 3])?,
            );
            for (name, pad, stride, dil) in [("s2_p1", 1usize, 2usize, 1usize), ("dil2", 2, 1, 2)] {
                let (y, shape) = fastvideo_cudarc::rt::conv_direct::conv_direct(
                    xt.device_slice().unwrap(),
                    &xt.shape,
                    wtt.device_slice().unwrap(),
                    &wtt.shape,
                    &[pad, pad],
                    &[stride, stride],
                    &[dil, dil],
                    1,
                )?;
                let got = CudaTensor::from_device_slice(y, shape)?;
                // A dilated 3x3 filter is a (2 dil + 1)^2 filter with zeros between the taps.
                let kd = 2 * dil + 1;
                let mut wd = vec![0f32; co * ci * kd * kd];
                for o in 0..co * ci {
                    for dy in 0..3 {
                        for dx in 0..3 {
                            wd[(o * kd + dy * dil) * kd + dx * dil] = wt[(o * 3 + dy) * 3 + dx];
                        }
                    }
                }
                let (want, _) = ref_conv3d(
                    &x,
                    &wd,
                    None,
                    (n, ci, 1, h, w),
                    (co, 1, kd, kd),
                    (0, pad, pad),
                    (1, stride, stride),
                );
                c.cmp(
                    &format!("conv_direct_2d_{name}"),
                    &host_of(&got)?,
                    &want,
                    op,
                )?;
            }
        }
        for (name, ci, co, groups, pad, stride, h, w) in [
            (
                "groups4", 8usize, 12usize, 4usize, 1usize, 1usize, 11usize, 13usize,
            ),
            ("depthwise_s2", 8, 8, 8, 1, 2, 11, 13),
        ] {
            let n = 2usize;
            let x = c.rand(n * ci * h * w, 1.0);
            let wt = c.rand(co * (ci / groups) * 9, 0.2);
            let bias = c.rand(co, 0.1);
            let got = t(x.clone(), &[n, ci, h, w])?.conv2d_groups(
                &t(wt.clone(), &[co, ci / groups, 3, 3])?,
                Some(&t(bias.clone(), &[co])?),
                pad,
                stride,
                groups,
            )?;
            let (want, _) = ref_conv3d_groups(
                &x,
                &wt,
                Some(&bias),
                (n, ci, 1, h, w),
                (co, 1, 3, 3),
                (0, pad, pad),
                (1, stride, stride),
                groups,
            );
            c.cmp(
                &format!("conv_direct_2d_{name}"),
                &host_of(&got)?,
                &want,
                op,
            )?;
        }
        for (name, ci, co, groups, k, pad, stride, dims) in [
            (
                "depthwise_t",
                6usize,
                6usize,
                6usize,
                [3usize, 1usize, 1usize],
                [1usize, 0usize, 0usize],
                [1usize, 1usize, 1usize],
                [1usize, 5usize, 4usize, 4usize],
            ),
            (
                "groups2_s2",
                8,
                4,
                2,
                [3, 3, 3],
                [0, 1, 1],
                [1, 2, 2],
                [1, 5, 8, 8],
            ),
        ] {
            let [n, tt, h, w] = dims;
            let x = c.rand(n * ci * tt * h * w, 1.0);
            let wt = c.rand(co * (ci / groups) * k[0] * k[1] * k[2], 0.2);
            let bias = c.rand(co, 0.1);
            let got = t(x.clone(), &[n, ci, tt, h, w])?.conv3d_groups(
                &t(wt.clone(), &[co, ci / groups, k[0], k[1], k[2]])?,
                Some(&t(bias.clone(), &[co])?),
                pad,
                stride,
                groups,
            )?;
            let (want, _) = ref_conv3d_groups(
                &x,
                &wt,
                Some(&bias),
                (n, ci, tt, h, w),
                (co, k[0], k[1], k[2]),
                (pad[0], pad[1], pad[2]),
                (stride[0], stride[1], stride[2]),
                groups,
            );
            c.cmp(
                &format!("conv_direct_3d_{name}"),
                &host_of(&got)?,
                &want,
                op,
            )?;
        }
        Ok(())
    })?;

    group(&mut c, "esrgan", |c| {
        use fastvideo_cudarc::rt::esrgan::{Esrgan, EsrganConfig};
        // The fused conv epilogue: bit-exact against its host twin.
        for (n, ch, inner) in [(2usize, 5usize, 7 * 9usize), (1, 64, 24 * 16), (3, 48, 33)] {
            let x = c.rand(n * ch * inner, 1.0);
            let bias = c.rand(ch, 0.5);
            let slope = c.rand(ch, 0.3);
            let mut dx = up(&x)?;
            ops::bias_prelu_inplace_device(&mut dx, &up(&bias)?, &up(&slope)?, inner)?;
            let mut want = x.clone();
            host::bias_prelu(&mut want, &bias, &slope, inner);
            c.cmp(
                &format!("bias_prelu_n{n}_c{ch}_i{inner}"),
                &down(&dx)?,
                &want,
                0.0,
            )?;
        }
        // The pack: pixel shuffle, residual, clamp, round (and the ×2 box).
        let dev = dev()?;
        for (frames, h, w, s, dn) in [
            (2usize, 7usize, 9usize, 4usize, 1usize),
            (2, 7, 9, 4, 2),
            (1, 5, 6, 2, 1),
            (3, 16, 24, 4, 4),
        ] {
            let y: Vec<f32> = c.rand(frames * 3 * s * s * h * w, 0.3);
            let base: Vec<u8> = c
                .rand(frames * h * w * 3, 1.0)
                .iter()
                .map(|v| ((v * 60.0 + 128.0).clamp(0.0, 255.0)) as u8)
                .collect();
            let dbase = dev.stream.memcpy_stod(&base)?;
            let got = ops::esrgan_pack_rgb8_device(&up(&y)?, &dbase, frames, h, w, s, dn)?;
            let want = host::esrgan_pack_rgb8(&y, &base, frames, h, w, s, dn);
            let mism = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            c.report.check(
                format!("esrgan_pack_f{frames}_{w}x{h}_s{s}_down{dn}"),
                got.len() == want.len() && mism == 0,
                json!({"mismatched_bytes": mism, "n": got.len(), "want_n": want.len()}),
                json!({"mismatched_bytes": 0}),
            )?;
        }
        // The whole network on the device (cuDNN convs, the epilogue, the
        // pack) against the f64 host reference: tiny synthetic weights at
        // every factor, then the real checkpoint when it is reachable.
        let bytes_check = |c: &mut Ctx<'_>,
                           name: String,
                           got: &[u8],
                           want: &[u8],
                           max_levels: i32| {
            let mut worst = 0i32;
            let mut mism = 0usize;
            for (a, b) in got.iter().zip(want) {
                let d = (i32::from(*a) - i32::from(*b)).abs();
                worst = worst.max(d);
                mism += usize::from(d != 0);
            }
            let frac = mism as f64 / want.len().max(1) as f64;
            c.report.check(
                name,
                got.len() == want.len() && worst <= max_levels && frac < 0.01,
                json!({"max_levels": worst, "mismatched_bytes": mism, "fraction": frac, "n": got.len()}),
                json!({"max_levels": max_levels, "fraction_max": 0.01}),
            )
        };
        let mut cfg = EsrganConfig::tiny();
        cfg.scale = 4;
        let tiny = Esrgan::synthetic(cfg, 21);
        let (frames, h, w) = (3usize, 12usize, 10usize);
        let rgb: Vec<u8> = c
            .rand(frames * h * w * 3, 1.0)
            .iter()
            .map(|v| ((v * 70.0 + 128.0).clamp(0.0, 255.0)) as u8)
            .collect();
        for factor in [4usize, 3, 2] {
            let mut got = Vec::new();
            tiny.upscale_rgb8(&rgb, frames, h, w, factor, &mut |_, _, x| {
                got.extend(x);
                Ok(())
            })?;
            let mut want = Vec::new();
            tiny.upscale_rgb8_cpu(&rgb, frames, h, w, factor, &mut |_, _, x| {
                want.extend(x);
                Ok(())
            })?;
            bytes_check(
                c,
                format!("esrgan_tiny_x{factor}_device_vs_host"),
                &got,
                &want,
                1,
            )?;
        }
        match fastvideo_cudarc::rt::esrgan::resolve_weights(None, None) {
            Ok(path) => {
                let real = Esrgan::load(&path)?;
                let (h, w) = (16usize, 24usize);
                let rgb: Vec<u8> = c
                    .rand(h * w * 3, 1.0)
                    .iter()
                    .map(|v| ((v * 70.0 + 128.0).clamp(0.0, 255.0)) as u8)
                    .collect();
                let (mut got, mut want) = (Vec::new(), Vec::new());
                real.upscale_rgb8(&rgb, 1, h, w, 4, &mut |_, _, x| {
                    got = x;
                    Ok(())
                })?;
                real.upscale_rgb8_cpu(&rgb, 1, h, w, 4, &mut |_, _, x| {
                    want = x;
                    Ok(())
                })?;
                bytes_check(c, "esrgan_real_x4_device_vs_host".into(), &got, &want, 1)?;
                // Timing at the fastwan-rs reference size: 81 frames 480×272 → 1920×1088
                // (its RTX 4090 number: 0.87 s wall, 285 ms GPU).
                let (frames, h, w) = (81usize, 272usize, 480usize);
                let clip: Vec<u8> = (0..frames * h * w * 3)
                    .map(|i| (i * 7919 % 251) as u8)
                    .collect();
                let mut bytes = 0usize;
                real.upscale_rgb8(&clip, frames, h, w, 4, &mut |_, _, x| {
                    bytes += x.len();
                    Ok(())
                })?;
                dev.synchronize()?;
                let timer = std::time::Instant::now();
                real.upscale_rgb8(&clip, frames, h, w, 4, &mut |_, _, _| Ok(()))?;
                dev.synchronize()?;
                let secs = timer.elapsed().as_secs_f64();
                c.report.note(
                    "esrgan_480x272x81_x4",
                    json!({"seconds": secs, "fps": frames as f64 / secs, "out": "1920x1088", "weights": path.display().to_string(), "bytes": bytes}),
                );
            }
            Err(e) => c
                .report
                .note("esrgan_real_weights", json!({"skipped": e.to_string()})),
        }
        Ok(())
    })?;

    #[cfg(feature = "cudnn-ref")]
    group(&mut c, "conv3d_bench", |c| {
        // VAE decoder shapes at 480p-class resolution: time both strategies.
        for (ch, t_in, hh, ww) in [
            (384usize, 3usize, 30usize, 52usize),
            (192, 6, 120, 208),
            (96, 6, 240, 416),
        ] {
            let x = t(c.rand(ch * t_in * hh * ww, 1.0), &[1, ch, t_in, hh, ww])?;
            let w = t(c.rand(ch * ch * 27, 0.02), &[ch, ch, 3, 3, 3])?;
            let (xd, wd) = (x.device_slice().unwrap(), w.device_slice().unwrap());
            let mut values = serde_json::Map::new();
            for backend in ["cudnn", "unfold"] {
                // One warm-up (plan build, allocator) then the timed call.
                let mut secs = 0.0;
                for iter in 0..2 {
                    device::synchronize()?;
                    let timer = std::time::Instant::now();
                    let y = if backend == "cudnn" {
                        conv::cudnn_conv(xd, &x.shape, wd, &w.shape, &[0, 1, 1], &[1, 1, 1])?.0
                    } else {
                        conv::conv3d_unfold(xd, &x.shape, wd, &w.shape, [1, 1], [1, 1, 1])?.0
                    };
                    device::synchronize()?;
                    if iter == 1 {
                        secs = timer.elapsed().as_secs_f64();
                    }
                    drop(y);
                }
                values.insert(format!("{backend}_seconds"), json!(secs));
            }
            c.report.note(
                format!("conv3d_bench_{ch}x{t_in}x{hh}x{ww}"),
                serde_json::Value::Object(values),
            );
        }
        Ok(())
    })?;
    #[cfg(not(feature = "cudnn-ref"))]
    group(&mut c, "conv3d_bench", |c| {
        c.report.note(
            "conv3d_bench_skipped",
            json!({"needs": "the cudnn-ref build (cargo feature `cudnn-ref`): the group times the in-tree conv routes against cuDNN"}),
        );
        Ok(())
    })?;

    // ADR-0024 step 3, WO-3a (docs/plan/2026-11-25-adr24-step3-wo.md): the two
    // cuDNN-free conv routes (R1 unfold + cuBLASLt, R2 implicit GEMM) against
    // cuDNN bf16 on the served shapes, as slabs the decoders really run
    // (chunked time, half width where a full stage would need > 100 M
    // inputs). Small shapes also meet the f64 host reference; every shape is
    // held to cuDNN bf16 by a device-side relative L1 (same operand rounding,
    // different summation order). Opt-in: `--groups conv_routes`.
    #[cfg(feature = "cudnn-ref")]
    group(&mut c, "conv_routes", |c| {
        struct Shape {
            tag: &'static str,
            ci: usize,
            co: usize,
            /// b, d, h, w (d = 1 with k[0] = 1 runs as a 4-D conv2d).
            dims: [usize; 4],
            k: [usize; 3],
            s: [usize; 3],
            p: [usize; 3],
            host_ref: bool,
        }
        let shapes = [
            Shape {
                tag: "small-3d",
                ci: 16,
                co: 24,
                dims: [1, 4, 9, 11],
                k: [3, 3, 3],
                s: [1, 1, 1],
                p: [0, 1, 1],
                host_ref: true,
            },
            Shape {
                tag: "small-3d-s2",
                ci: 16,
                co: 16,
                dims: [2, 5, 12, 14],
                k: [3, 3, 3],
                s: [1, 2, 2],
                p: [0, 1, 1],
                host_ref: true,
            },
            Shape {
                tag: "small-2d",
                ci: 32,
                co: 24,
                dims: [2, 1, 17, 20],
                k: [1, 3, 3],
                s: [1, 1, 1],
                p: [0, 1, 1],
                host_ref: true,
            },
            // WO-3b-iv B1: the 1x1x1 shortcut convs the Wan path now sends to
            // the implicit GEMM (one tap; K = C).
            Shape {
                tag: "small-1x1x1",
                ci: 64,
                co: 40,
                dims: [1, 2, 9, 12],
                k: [1, 1, 1],
                s: [1, 1, 1],
                p: [0, 0, 0],
                host_ref: true,
            },
            Shape {
                tag: "wan-shortcut-1x1x1",
                ci: 384,
                co: 192,
                dims: [2, 3, 60, 104],
                k: [1, 1, 1],
                s: [1, 1, 1],
                p: [0, 0, 0],
                host_ref: false,
            },
            Shape {
                tag: "small-timeconv",
                ci: 32,
                co: 64,
                dims: [1, 6, 5, 7],
                k: [3, 1, 1],
                s: [1, 1, 1],
                p: [0, 0, 0],
                host_ref: true,
            },
            Shape {
                tag: "small-nopad",
                ci: 24,
                co: 40,
                dims: [1, 5, 8, 9],
                k: [3, 3, 3],
                s: [1, 1, 1],
                p: [0, 0, 0],
                host_ref: true,
            },
            // conv3d_bench's shapes (Wan 2.1 at 480p-class), for continuity.
            Shape {
                tag: "bench-384x3x30x52",
                ci: 384,
                co: 384,
                dims: [1, 3, 30, 52],
                k: [3, 3, 3],
                s: [1, 1, 1],
                p: [0, 1, 1],
                host_ref: false,
            },
            Shape {
                tag: "bench-192x6x120x208",
                ci: 192,
                co: 192,
                dims: [1, 6, 120, 208],
                k: [3, 3, 3],
                s: [1, 1, 1],
                p: [0, 1, 1],
                host_ref: false,
            },
            Shape {
                tag: "bench-96x6x240x416",
                ci: 96,
                co: 96,
                dims: [1, 6, 240, 416],
                k: [3, 3, 3],
                s: [1, 1, 1],
                p: [0, 1, 1],
                host_ref: false,
            },
            // Wan 2.2 TI2V-5B decoder at 704p, 2-latent-frame chunks (4 frames in).
            Shape {
                tag: "wan22-1024-s1",
                ci: 1024,
                co: 1024,
                dims: [1, 4, 88, 160],
                k: [3, 3, 3],
                s: [1, 1, 1],
                p: [0, 1, 1],
                host_ref: false,
            },
            Shape {
                tag: "wan22-512-s2",
                ci: 512,
                co: 512,
                dims: [1, 4, 176, 320],
                k: [3, 3, 3],
                s: [1, 1, 1],
                p: [0, 1, 1],
                host_ref: false,
            },
            Shape {
                tag: "wan22-256-s3-halfw",
                ci: 256,
                co: 256,
                dims: [1, 4, 352, 320],
                k: [3, 3, 3],
                s: [1, 1, 1],
                p: [0, 1, 1],
                host_ref: false,
            },
            Shape {
                tag: "wan21-96-halfw",
                ci: 96,
                co: 96,
                dims: [1, 4, 480, 416],
                k: [3, 3, 3],
                s: [1, 1, 1],
                p: [0, 1, 1],
                host_ref: false,
            },
            Shape {
                tag: "wan-timeconv",
                ci: 1024,
                co: 2048,
                dims: [1, 4, 44, 80],
                k: [3, 1, 1],
                s: [1, 1, 1],
                p: [0, 0, 0],
                host_ref: false,
            },
            Shape {
                tag: "wan-resample2d",
                ci: 384,
                co: 192,
                dims: [8, 1, 120, 208],
                k: [1, 3, 3],
                s: [1, 1, 1],
                p: [0, 1, 1],
                host_ref: false,
            },
            // The Wan 2.2 decoder's 2-D resample convs at 704 x 1280 (the
            // gate's per-call log, `convgate-r2/12231e8-1130221143-610a`):
            // 1024 -> 1024 at 88 x 160 and 176 x 320, 512 -> 512 at 352 x 640;
            // plus a small N = 160 shape (partial N tiles) with a host reference.
            Shape {
                tag: "small-2d-n160",
                ci: 64,
                co: 160,
                dims: [2, 1, 9, 20],
                k: [1, 3, 3],
                s: [1, 1, 1],
                p: [0, 1, 1],
                host_ref: true,
            },
            Shape {
                tag: "wan22-resample2d-160",
                ci: 1024,
                co: 1024,
                dims: [4, 1, 88, 160],
                k: [1, 3, 3],
                s: [1, 1, 1],
                p: [0, 1, 1],
                host_ref: false,
            },
            Shape {
                tag: "wan22-resample2d-320",
                ci: 1024,
                co: 1024,
                dims: [8, 1, 176, 320],
                k: [1, 3, 3],
                s: [1, 1, 1],
                p: [0, 1, 1],
                host_ref: false,
            },
            Shape {
                tag: "wan22-resample2d-640",
                ci: 512,
                co: 512,
                dims: [4, 1, 352, 640],
                k: [1, 3, 3],
                s: [1, 1, 1],
                p: [0, 1, 1],
                host_ref: false,
            },
            // The LTX-2.5 1080p20s fast decode's three carrying classes (WO-3b-v
            // K0: 37 / 26 / 18 % of its conv time; one frame chunk of 14, the
            // ring's two context frames in D = 16 → OD = 14).
            Shape {
                tag: "ltx-dec-512",
                ci: 512,
                co: 512,
                dims: [1, 16, 56, 96],
                k: [3, 3, 3],
                s: [1, 1, 1],
                p: [0, 1, 1],
                host_ref: false,
            },
            Shape {
                tag: "ltx-dec-256",
                ci: 256,
                co: 256,
                dims: [1, 16, 56, 96],
                k: [3, 3, 3],
                s: [1, 1, 1],
                p: [0, 1, 1],
                host_ref: false,
            },
            Shape {
                tag: "ltx-dec-128",
                ci: 128,
                co: 128,
                dims: [1, 16, 112, 192],
                k: [3, 3, 3],
                s: [1, 1, 1],
                p: [0, 1, 1],
                host_ref: false,
            },
            // The decoders' output convs (WO-3b-v K2, the narrow-N tile):
            // Wan 2.2 256 -> 12 at 704p, LTX-2.5 128 -> 48 at the 1080p stage.
            Shape {
                tag: "wan-out-12",
                ci: 256,
                co: 12,
                dims: [1, 8, 352, 640],
                k: [3, 3, 3],
                s: [1, 1, 1],
                p: [0, 1, 1],
                host_ref: false,
            },
            Shape {
                tag: "ltx-out-48",
                ci: 128,
                co: 48,
                dims: [1, 16, 112, 192],
                k: [3, 3, 3],
                s: [1, 1, 1],
                p: [0, 1, 1],
                host_ref: false,
            },
            // LTX-2.5 fast decoder tiles (zero pad, replicate time padding done by the caller).
            Shape {
                tag: "ltx-1024",
                ci: 1024,
                co: 1024,
                dims: [1, 16, 24, 24],
                k: [3, 3, 3],
                s: [1, 1, 1],
                p: [0, 0, 0],
                host_ref: false,
            },
            Shape {
                tag: "ltx-up-4096",
                ci: 1024,
                co: 4096,
                dims: [1, 16, 24, 24],
                k: [3, 3, 3],
                s: [1, 1, 1],
                p: [0, 0, 0],
                host_ref: false,
            },
            Shape {
                tag: "ltx-256",
                ci: 256,
                co: 256,
                dims: [1, 8, 192, 192],
                k: [3, 3, 3],
                s: [1, 1, 1],
                p: [0, 0, 0],
                host_ref: false,
            },
            // I2V encoder downsample.
            Shape {
                tag: "enc-s2",
                ci: 512,
                co: 512,
                dims: [1, 4, 176, 320],
                k: [3, 3, 3],
                s: [1, 2, 2],
                p: [0, 1, 1],
                host_ref: false,
            },
        ];
        let iters = 20usize;
        for sh in &shapes {
            let [b, d, h, w] = sh.dims;
            let two_d = d == 1 && sh.k[0] == 1;
            let x_host = c.rand(b * sh.ci * d * h * w, 1.0);
            let w_host = c.rand(
                sh.co * sh.ci * sh.k[0] * sh.k[1] * sh.k[2],
                (2.0 / (sh.ci * sh.k[0] * sh.k[1] * sh.k[2]) as f32).sqrt(),
            );
            let (x_shape, w_shape, pad, stride): (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) =
                if two_d {
                    (
                        vec![b, sh.ci, h, w],
                        vec![sh.co, sh.ci, sh.k[1], sh.k[2]],
                        vec![sh.p[1], sh.p[2]],
                        vec![sh.s[1], sh.s[2]],
                    )
                } else {
                    (
                        vec![b, sh.ci, d, h, w],
                        vec![sh.co, sh.ci, sh.k[0], sh.k[1], sh.k[2]],
                        sh.p.to_vec(),
                        sh.s.to_vec(),
                    )
                };
            let xt = t(x_host.clone(), &x_shape)?;
            let wt = t(w_host.clone(), &w_shape)?;
            let (xd, wd) = (xt.device_slice().unwrap(), wt.device_slice().unwrap());
            // WO-3b-iv B1: a per-channel bias for the folded-bias route.
            let bias_host: Vec<f32> = (0..sh.co).map(|i| 0.25 + 0.5 * (i % 7) as f32).collect();
            let bias_t = t(bias_host.clone(), &[sh.co])?;
            let bias_ref = bias_t.device_slice().unwrap();
            type Run<'a> = Box<dyn Fn() -> anyhow::Result<(CudaSlice<f32>, Vec<usize>)> + 'a>;
            let (xs, ws, pd, st) = (&x_shape, &w_shape, &pad, &stride);
            let variant = |name: &'static str| -> Run<'_> {
                Box::new(move || {
                    let plan = conv::igemm_plan_with(xs, ws, pd, st, name)?;
                    Ok(conv::conv3d_igemm_with(xd, xs, wd, ws, pd, st, Some(plan))?)
                })
            };
            let mut routes: Vec<(String, Run<'_>)> = vec![
                (
                    "cudnn_bf16".into(),
                    Box::new(|| {
                        Ok(conv::cudnn_conv_bf16(
                            xd, &x_shape, wd, &w_shape, &pad, &stride,
                        )?)
                    }),
                ),
                (
                    "unfold_lt".into(),
                    Box::new(|| {
                        Ok(conv::conv3d_unfold_lt(
                            xd,
                            &x_shape,
                            wd,
                            &w_shape,
                            &pad,
                            &stride,
                            conv::CONV_UNFOLD_BUDGET_BYTES,
                        )?)
                    }),
                ),
                (
                    "igemm".into(),
                    Box::new(|| {
                        Ok(conv::conv3d_igemm(
                            xd, &x_shape, wd, &w_shape, &pad, &stride,
                        )?)
                    }),
                ),
            ];
            for v in conv::IGEMM_VARIANTS {
                routes.push((format!("igemm_{}", v.name), variant(v.name)));
            }
            // WO-3b-iv B1: the packed filter with the bias folded into the
            // output pass (compared against the reference plus the bias), and
            // the rank-4 conv through the kd = 1 case (the Tensor path's route).
            routes.push((
                "igemm_bias".into(),
                Box::new(move || {
                    let w16 = conv::igemm_prepack_weight(wd, ws)?;
                    Ok(conv::conv3d_igemm_prepacked(
                        xd,
                        xs,
                        &w16,
                        ws,
                        Some(bias_ref),
                        pd,
                        st,
                    )?)
                }),
            ));
            if two_d && conv::conv3d_backend() == "igemm" {
                // The Tensor path itself (`CudaTensor::conv2d_vae`) under
                // FASTVIDEO_CONV3D=igemm (the kd = 1 route); under any other
                // knob it is cuDNN f32, which the bf16 bound does not fit.
                let (xt_ref, wt_ref) = (&xt, &wt);
                routes.push((
                    "tensor_conv2d".into(),
                    Box::new(move || {
                        let y = xt_ref.conv2d_vae(wt_ref, None, pd[0], st[0])?;
                        let slice = y
                            .device_slice()
                            .ok_or_else(|| anyhow::anyhow!("tensor conv2d: no device result"))?
                            .clone();
                        Ok((slice, y.shape.clone()))
                    }),
                ));
            }
            if two_d {
                routes.push((
                    "igemm_2d_as_3d".into(),
                    Box::new(|| {
                        // The Tensor path's rank-5 `d = 1` geometry on the
                        // implicit GEMM itself (whatever the knob says).
                        let x5 = [xs[0], xs[1], 1, xs[2], xs[3]];
                        let w5 = [ws[0], ws[1], 1, ws[2], ws[3]];
                        let (y, y5) = conv::conv3d_igemm(
                            xd,
                            &x5,
                            wd,
                            &w5,
                            &[0, pd[0], pd[1]],
                            &[1, st[0], st[1]],
                        )?;
                        Ok((y, vec![y5[0], y5[1], y5[3], y5[4]]))
                    }),
                ));
            }
            // Reference output: cuDNN bf16 (kept on the device).
            let (y_ref, y_shape) = (routes[0].1)()?;
            let n_out: usize = y_shape.iter().product();
            // The folded-bias route's reference: cuDNN bf16 plus the bias.
            let y_ref_bias = CudaTensor::from_device_slice(y_ref.clone(), y_shape.clone())?
                .add_bias(&bias_t, 1)?;
            let y_ref_bias = y_ref_bias.device_slice().unwrap();
            let want_host = if sh.host_ref {
                let (want, _) = ref_conv3d(
                    &x_host,
                    &w_host,
                    None,
                    (b, sh.ci, d, h, w),
                    (sh.co, sh.k[0], sh.k[1], sh.k[2]),
                    (sh.p[0], sh.p[1], sh.p[2]),
                    (sh.s[0], sh.s[1], sh.s[2]),
                );
                Some(want)
            } else {
                None
            };
            let mut values = serde_json::Map::new();
            values.insert("x_shape".into(), json!(x_shape));
            values.insert("w_shape".into(), json!(w_shape));
            values.insert("y_shape".into(), json!(y_shape));
            values.insert(
                "gflop".into(),
                json!(2.0 * n_out as f64 * (sh.ci * sh.k[0] * sh.k[1] * sh.k[2]) as f64 / 1e9),
            );
            if let Ok(plan) = conv::igemm_plan(&x_shape, &w_shape, &pad, &stride) {
                values.insert("igemm_variant".into(), json!(plan.variant.name));
                values.insert("igemm_splits".into(), json!(plan.splits));
                if let Ok(e) = conv::igemm_tma_eligible_for(&x_shape, &w_shape, &pad, &stride) {
                    values.insert("igemm_tma_eligible".into(), json!(e));
                }
            }
            for v in conv::IGEMM_VARIANTS {
                if let Ok(plan) = conv::igemm_plan_with(&x_shape, &w_shape, &pad, &stride, v.name) {
                    values.insert(format!("igemm_{}_splits", v.name), json!(plan.splits));
                }
            }
            for (name, run) in &routes {
                let (y, shape) = match run() {
                    Ok(v) => v,
                    Err(e) => {
                        c.report.check(
                            &format!("conv_routes_{}_{name}", sh.tag),
                            false,
                            json!({"error": e.to_string()}),
                            json!({"runs": true}),
                        )?;
                        continue;
                    }
                };
                if shape != y_shape {
                    c.report.check(
                        &format!("conv_routes_{}_{name}", sh.tag),
                        false,
                        json!({"y_shape": shape}),
                        json!({"y_shape": y_shape}),
                    )?;
                    continue;
                }
                // The probes are timing only (wrong values by design).
                let probe = name.contains("probe");
                let biased = *name == "igemm_bias";
                if let (Some(want), false) = (want_host.as_ref(), probe) {
                    let want_b: Vec<f32>;
                    let want = if biased {
                        // NC(D)HW: the channel is the second dim.
                        let inner: usize = y_shape[2..].iter().product();
                        want_b = want
                            .iter()
                            .enumerate()
                            .map(|(i, v)| v + bias_host[(i / inner) % sh.co])
                            .collect();
                        &want_b
                    } else {
                        want
                    };
                    c.cmp(
                        &format!("conv_routes_{}_{name}_vs_host", sh.tag),
                        &down(&y)?,
                        want,
                        5e-3,
                    )?;
                }
                if *name != "cudnn_bf16" && !probe {
                    let reference = if biased { y_ref_bias } else { &y_ref };
                    let (num, den) = ops::abs_diff_sums_device(&y, reference)?;
                    let rel_l1 = if den > 0.0 { num / den } else { num };
                    c.report.check(
                        &format!("conv_routes_{}_{name}_vs_cudnn_bf16", sh.tag),
                        rel_l1.is_finite() && rel_l1 <= 2e-3,
                        json!({"rel_l1": rel_l1}),
                        json!({"rel_l1": 2e-3}),
                    )?;
                }
                drop(y);
                // Median of `iters` synchronized launches after three warm-ups.
                for _ in 0..3 {
                    drop(run()?);
                }
                device::synchronize()?;
                let mut secs = Vec::with_capacity(iters);
                for _ in 0..iters {
                    let timer = std::time::Instant::now();
                    let y = run()?;
                    device::synchronize()?;
                    secs.push(timer.elapsed().as_secs_f64());
                    drop(y);
                }
                secs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                values.insert(format!("{name}_ms"), json!(secs[secs.len() / 2] * 1e3));
                values.insert(format!("{name}_ms_min"), json!(secs[0] * 1e3));
            }
            drop(y_ref);
            if let (Some(base), Some(r1), Some(r2)) = (
                values.get("cudnn_bf16_ms").and_then(|v| v.as_f64()),
                values.get("unfold_lt_ms").and_then(|v| v.as_f64()),
                values.get("igemm_ms").and_then(|v| v.as_f64()),
            ) {
                values.insert("unfold_lt_x_cudnn".into(), json!(r1 / base));
                values.insert("igemm_x_cudnn".into(), json!(r2 / base));
            }
            c.report.note(
                format!("conv_routes_{}", sh.tag),
                serde_json::Value::Object(values),
            );
        }
        Ok(())
    })?;
    #[cfg(not(feature = "cudnn-ref"))]
    group(&mut c, "conv_routes", |c| {
        c.report.note(
            "conv_routes_skipped",
            json!({"needs": "the cudnn-ref build (cargo feature `cudnn-ref`): the group times the in-tree conv routes against cuDNN"}),
        );
        Ok(())
    })?;

    group(&mut c, "nvfp4_gemm", |c| {
        crate::nvfp4_bench::run(c.report, c.seed)
    })?;

    // The model-path NVFP4 linear (LTX-2 video FFN under FASTVIDEO_NVFP4).
    group(&mut c, "nvfp4_linear", |c| {
        crate::nvfp4_linear_check::run(c.report, c.seed)
    })?;

    // The sparse FP4 VSA attention for the H3 NVFP4 checkpoints (sm_120,
    // docs/ports/fasth3-sparse-fp4-attn.md).
    group(&mut c, "h3_fp4_attn", |c| {
        crate::kernels_fp4::run(c.report, c.seed)
    })?;

    // Reference FP8 recipes (W8A8 / MXFP8) and bf16 activations.
    group(&mut c, "fp8_recipes", |c| {
        crate::kernels_fp8::fp8_recipes(c.report, &mut c.seed)
    })?;
    group(&mut c, "bf16_act", |c| {
        crate::kernels_fp8::bf16_act(c.report, &mut c.seed)
    })?;
    group(&mut c, "bf16_attention_routes", |c| {
        crate::kernels_fp8::bf16_attention_routes(c.report, &mut c.seed)
    })?;

    // Phase 3c DiT block fusions: each fused kernel against its unfused op
    // chain, bit for bit, and timed at production shapes.
    group(&mut c, "dit_fusion", |c| {
        crate::kernels_fuse::dit_fusion(c.report, &mut c.seed)
    })?;

    // LTX-2 rotary tables built on the device vs the host build, bit for bit.
    group(&mut c, "ltx_rope", |c| {
        crate::kernels_fuse::ltx_rope(c.report)
    })?;

    // Wan DiT: the bf16 block chain (fused vs unfused, bit for bit) and the
    // block-causal flash attention of SF-Wan against sdpa_composed.
    group(&mut c, "wan_fusion", |c| {
        crate::kernels_wan::wan_fusion(c.report, &mut c.seed)
    })?;
    group(&mut c, "wan_causal_attn", |c| {
        crate::kernels_wan::wan_causal_attn(c.report, &mut c.seed)
    })?;
    // VDN-H3 (docs/ports/vdn-h3.md): the window flash kernel and every
    // linear-branch kernel against the host reference, the device branch
    // against the host branch, and one-layer timings at 480p / 768p 5 s.
    group(&mut c, "vdn", |c| {
        let (checks, times) = fastvideo_cudarc::h3::vdn::check::run(c.seed)?;
        for k in &checks {
            c.report.check(
                format!("vdn/{}", k.name),
                k.pass,
                json!({"rel_l2": k.rel_l2, "max_abs": k.max_abs, "note": k.note}),
                json!({"rel_l2_max": k.tol}),
            )?;
        }
        c.report.set("vdn_timings_ms", &times);
        Ok(())
    })?;
    // FP8 attention (opt-in, lossy): parity against the bf16 kernels and
    // timing at the H3 768p shapes.
    group(&mut c, "attn_fp8", |c| {
        crate::kernels_attn::attn_fp8_group(c.report, &mut c.seed)
    })?;
    group(&mut c, "attn_sage", |c| {
        crate::kernels_attn::attn_sage_group(c.report, &mut c.seed)
    })?;

    group(&mut c, "no_host_fallback", |c| {
        // With a device live, an op without a device path must error, not
        // silently compute on the CPU.
        let x = t(c.rand(16, 1.0), &[16])?;
        let refused = x.sqrt().is_err();
        c.report.check(
            "sqrt_refuses_host_compute",
            refused,
            json!({"refused": refused}),
            json!({}),
        )?;
        let a = t(c.rand(6, 1.0), &[2, 1, 3])?;
        let b = t(c.rand(4, 1.0), &[1, 4, 1])?;
        let refused = a.mul(&b).is_err();
        c.report.check(
            "generic_broadcast_refuses_host_compute",
            refused,
            json!({"refused": refused}),
            json!({}),
        )?;
        // Every dense-attention plan the families call (ADR-0015: one
        // `sdpa` entry, `sdpa_rule` the chooser) runs on the device: no host
        // fallback is counted and the output is device-resident, for f32 and
        // bf16 activations, self- and cross-attention, the fused head dims
        // and one the fused kernels decline (d = 80, the cuBLAS route). This
        // is what retiring the host attention backends rests on.
        use fastvideo_cudarc::rt::attn::{BlockCausal, VdnWindow};
        use fastvideo_cudarc::rt::sdpa::Plan;
        use fastvideo_cudarc::rt::stats;
        use fastvideo_cudarc::rt::tensor::with_bf16_act;
        for (b, h, sq, sk, d) in [
            (1usize, 4usize, 256usize, 256usize, 128usize),
            (1, 4, 256, 77, 128),
            (2, 2, 130, 130, 64),
            (1, 2, 96, 96, 80),
        ] {
            let q = t(c.rand(b * h * sq * d, 1.0), &[b, h, sq, d])?;
            let k = t(c.rand(b * h * sk * d, 1.0), &[b, h, sk, d])?;
            let v = t(c.rand(b * h * sk * d, 1.0), &[b, h, sk, d])?;
            let mask = t(vec![0.0; sq * sk], &[1, 1, sq, sk])?;
            let mut plans: Vec<(&str, Plan<'_>)> = vec![
                ("dense", Plan::dense(None)),
                ("dense_fp8_first", Plan::dense(None).fp8_first()),
                ("masked", Plan::masked(None, Some(&mask))),
                ("kv_window", Plan::kv_window()),
                ("kv_window_reference", Plan::kv_window_with(false)),
            ];
            if sq == sk {
                plans.push((
                    "block_causal",
                    Plan::block_causal(
                        None,
                        BlockCausal {
                            block_tokens: 64,
                            window: 0,
                            sink: 0,
                        },
                    ),
                ));
            }
            if sq == sk && d == 128 {
                plans.push((
                    "vdn_window",
                    Plan::vdn_window(
                        None,
                        VdnWindow {
                            video_start: 16,
                            frame_tokens: 16,
                            frames: 15,
                            chunk: 0,
                            radius: 1,
                        },
                    ),
                ));
            }
            for act16 in [false, true] {
                for (name, plan) in &plans {
                    let before = stats::snapshot();
                    let out = with_bf16_act(act16, || sdpa::sdpa(&q, &k, &v, plan));
                    let delta = stats::snapshot().since(&before);
                    let fallbacks = delta.total_fallbacks();
                    let (ran, on_device, error) = match &out {
                        Ok(o) => (true, o.is_device_fresh(), serde_json::Value::Null),
                        Err(e) => (false, false, json!(e.to_string())),
                    };
                    c.report.check(
                        format!(
                            "sdpa_{name}_{b}x{h}x{sq}x{sk}x{d}_act{}_on_device",
                            if act16 { 16 } else { 32 }
                        ),
                        ran && on_device && fallbacks == 0,
                        json!({
                            "ran": ran,
                            "on_device": on_device,
                            "host_fallbacks": fallbacks,
                            "fallback_ops": delta.host_fallbacks.keys().collect::<Vec<_>>(),
                            "d2h_count": delta.d2h_count,
                            "error": error,
                        }),
                        json!({"host_fallbacks": 0, "on_device": true}),
                    )?;
                }
            }
        }
        Ok(())
    })?;
    Ok(())
}

/// NVRTC compile of the kernel module for each architecture. Needs only
/// `libnvrtc` (no GPU, no driver), so it runs in CI or any Linux container.
pub fn nvrtc(report: &mut Report, archs: &[(i32, i32)]) -> StageResult<()> {
    for &(maj, min) in archs {
        let timer = std::time::Instant::now();
        let result = k::compile_ptx(maj, min);
        let secs = timer.elapsed().as_secs_f64();
        let (ok, err) = match &result {
            Ok(_) => (true, serde_json::Value::Null),
            Err(e) => (false, json!(e.to_string())),
        };
        report.check(
            format!("compile_sm{maj}{min}"),
            ok,
            json!({"seconds": secs, "error": err, "kernels": k::KERNEL_NAMES.len()}),
            json!({}),
        )?;
        // The LingBot MoE kernels as SASS for the real SM, the path
        // `ops::load_moe_kernels` takes first (`nvrtc_sass`): NVRTC's PTX is
        // newer than some pods' drivers can JIT.
        if let Some(arch) = fastvideo_cudarc::rt::nvrtc_sass::sass_arch(maj, min) {
            let timer = std::time::Instant::now();
            let opts = cudarc::nvrtc::CompileOptions {
                use_fast_math: Some(true),
                ftz: Some(true),
                ..Default::default()
            };
            let result = fastvideo_cudarc::rt::nvrtc_sass::compile_cubin(
                &ops::moe_kernel_src(),
                &opts,
                arch,
            );
            let secs = timer.elapsed().as_secs_f64();
            let (ok, detail) = match &result {
                // An ELF image, not PTX text.
                Ok(c) => (c.starts_with(b"\x7fELF"), json!({"bytes": c.len()})),
                Err(e) => (false, json!({"error": e})),
            };
            report.check(
                format!("moe_sass_{arch}"),
                ok,
                json!({"seconds": secs, "detail": detail}),
                json!({}),
            )?;
        }
    }
    Ok(())
}
