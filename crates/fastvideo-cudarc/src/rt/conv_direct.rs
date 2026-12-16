//! The convolutions that do not go through the implicit GEMM (ADR-0024 step
//! 3, WO-3c): direct f32 FMA kernels for the small, grouped, dilated and
//! transposed convolutions (`rt/kernels/conv_direct.cu`), the k = s patch
//! embeds as space-to-depth plus one cuBLAS GEMM, and the 1-D routing that
//! sends the wide dense audio convolutions to the implicit GEMM.
//!
//! Every entry takes the NC(D)HW f32 tensors the callers hold (rank 3, 4 or
//! 5: a 1-D conv is a 3-D one with `D = H = 1`, a 2-D one has `D = 1`) and
//! returns NC(D)HW f32 with the output shape. Bias is the caller's
//! (`CudaTensor::add_bias`), as it was with cuDNN.

#![cfg(feature = "cuda")]

use cudarc::driver::CudaSlice;

use super::device::{global_device, DeviceContext, DeviceError, Result};

/// Threads per block of the direct kernels (their `__launch_bounds__`).
const THREADS: u32 = 256;
/// Static-size dynamic shared memory needs no opt-in below this.
const SMEM_LIMIT: usize = 48 * 1024;

/// One convolution's geometry as a 3-D one, with the spatial axes of a
/// lower-rank call leading as size 1 (`d`, then `h`).
#[derive(Debug, Clone, Copy)]
struct Geom {
    b: usize,
    c: usize,
    n: usize,
    d: [usize; 3],
    k: [usize; 3],
    s: [usize; 3],
    p: [usize; 3],
    dil: [usize; 3],
    o: [usize; 3],
    groups: usize,
}

/// Right-align `v` (one entry per spatial axis of the call) in three slots.
fn lift(v: &[usize], fill: usize) -> [usize; 3] {
    let mut out = [fill; 3];
    out[3 - v.len()..].copy_from_slice(v);
    out
}

#[allow(clippy::too_many_arguments)]
fn geom(
    x: &CudaSlice<f32>,
    x_shape: &[usize],
    w: &CudaSlice<f32>,
    w_shape: &[usize],
    pad: &[usize],
    stride: &[usize],
    dilation: &[usize],
    groups: usize,
    transposed: bool,
    out_pad: &[usize],
) -> Result<Geom> {
    let rank = x_shape.len();
    let bad = |m: String| {
        DeviceError::Message(format!(
            "conv direct: {m} (x {x_shape:?} w {w_shape:?} pad {pad:?} stride {stride:?} dilation {dilation:?} groups {groups}{})",
            if transposed { " transposed" } else { "" }
        ))
    };
    if !(3..=5).contains(&rank)
        || w_shape.len() != rank
        || [pad.len(), stride.len(), dilation.len(), out_pad.len()]
            .iter()
            .any(|&l| l != rank - 2)
    {
        return Err(bad(
            "rank 3, 4 or 5 with one pad / stride / dilation per spatial axis".into(),
        ));
    }
    if x.len() != x_shape.iter().product::<usize>() || w.len() != w_shape.iter().product::<usize>()
    {
        return Err(bad(format!(
            "buffers hold {} and {} elements",
            x.len(),
            w.len()
        )));
    }
    let (b, c) = (x_shape[0], x_shape[1]);
    if groups == 0 || c % groups != 0 {
        return Err(bad("channels not divisible by groups".into()));
    }
    let n = if transposed {
        if w_shape[0] != c {
            return Err(bad(
                "transposed filter is [C_in, C_out / groups, k...]".into()
            ));
        }
        w_shape[1] * groups
    } else {
        if w_shape[1] * groups != c || w_shape[0] % groups != 0 {
            return Err(bad("filter is [C_out, C_in / groups, k...]".into()));
        }
        w_shape[0]
    };
    let d = lift(&x_shape[2..], 1);
    let k = lift(&w_shape[2..], 1);
    let s = lift(stride, 1);
    let p = lift(pad, 0);
    let dil = lift(dilation, 1);
    let op = lift(out_pad, 0);
    if s.contains(&0) || dil.contains(&0) || k.contains(&0) {
        return Err(bad("zero stride, dilation or kernel".into()));
    }
    let mut o = [0usize; 3];
    for i in 0..3 {
        let reach = dil[i] * (k[i] - 1) + 1;
        o[i] = if transposed {
            if d[i] == 0 {
                return Err(bad("empty input".into()));
            }
            let full = (d[i] - 1) * s[i] + reach + op[i];
            full.checked_sub(2 * p[i])
                .filter(|&v| v > 0)
                .ok_or_else(|| bad("padding leaves no output".into()))?
        } else {
            (d[i] + 2 * p[i])
                .checked_sub(reach)
                .map(|v| v / s[i] + 1)
                .ok_or_else(|| bad("kernel reach exceeds the padded input".into()))?
        };
    }
    if n > 65_535 || b > 65_535 {
        return Err(bad("more than 65535 output channels or batches".into()));
    }
    let too_big = |v: usize| v > i32::MAX as usize;
    if too_big(c) || too_big(n) || d.iter().chain(&o).any(|&v| too_big(v)) {
        return Err(bad("an extent exceeds i32".into()));
    }
    Ok(Geom {
        b,
        c,
        n,
        d,
        k,
        s,
        p,
        dil,
        o,
        groups,
    })
}

impl Geom {
    fn out_shape(&self, rank: usize) -> Vec<usize> {
        let mut shape = vec![self.b, self.n];
        shape.extend_from_slice(&self.o[3 - (rank - 2)..]);
        shape
    }

    fn pixels(&self) -> usize {
        self.o[0] * self.o[1] * self.o[2]
    }

    /// Floats of one output channel's filter.
    fn filter_len(&self) -> usize {
        self.c / self.groups * self.k[0] * self.k[1] * self.k[2]
    }
}

/// Launch one of the two direct kernels on `g`.
fn launch(
    dev: &DeviceContext,
    transposed: bool,
    g: &Geom,
    x: &CudaSlice<f32>,
    w: &CudaSlice<f32>,
) -> Result<CudaSlice<f32>> {
    let pixels = g.pixels();
    let mut y = unsafe { dev.stream.alloc::<f32>((g.b * g.n * pixels).max(1)) }?;
    if g.b == 0 || g.n == 0 || pixels == 0 {
        return Ok(y);
    }
    let smem = g.filter_len() * 4;
    let wsm = i32::from(smem <= SMEM_LIMIT);
    // Pixels on grid.x, channels/batch on grid.y/z (geom already bounds
    // those at 65535); validate pre-launch so any shape past a limit
    // refuses naming the op/shape/grid instead of CUDA_ERROR_INVALID_VALUE.
    let grid_dim = super::ops::checked_launch_grid(
        if transposed {
            "conv_transpose_direct_f32"
        } else {
            "conv_direct_f32"
        },
        &format!("out [{}, {}, {}, {}, {}]", g.b, g.n, g.o[0], g.o[1], g.o[2]),
        (
            super::ops::grid_tiles(pixels, THREADS as usize),
            g.n as u64,
            g.b as u64,
        ),
    )
    .map_err(DeviceError::Message)?;
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim,
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: if wsm == 1 { smem as u32 } else { 0 },
    };
    let i = |v: usize| v as i32;
    let (c, d, h, wd, n, od, oh, ow) = (
        i(g.c),
        i(g.d[0]),
        i(g.d[1]),
        i(g.d[2]),
        i(g.n),
        i(g.o[0]),
        i(g.o[1]),
        i(g.o[2]),
    );
    let (kd, kh, kw) = (i(g.k[0]), i(g.k[1]), i(g.k[2]));
    let (sd, sh, sw) = (i(g.s[0]), i(g.s[1]), i(g.s[2]));
    let (pd, ph, pw) = (i(g.p[0]), i(g.p[1]), i(g.p[2]));
    let (dd, dh, dw) = (i(g.dil[0]), i(g.dil[1]), i(g.dil[2]));
    let groups = i(g.groups);
    let func = if transposed {
        &dev.kernels.conv_transpose_direct_f32
    } else {
        &dev.kernels.conv_direct_f32
    };
    super::kernels::launch!(dev.stream, func, cfg;
        x, w, &mut y, &c, &d, &h, &wd, &n, &od, &oh, &ow,
        &kd, &kh, &kw, &sd, &sh, &sw, &pd, &ph, &pw, &dd, &dh, &dw, &groups, &wsm)?;
    Ok(y)
}

/// Direct N-D cross-correlation (PyTorch `Conv{1,2,3}d` semantics): `x`
/// `[n, c, (d,) (h,) l]`, `w` `[oc, c / groups, k...]`, symmetric zero `pad`,
/// `stride`, `dilation` and `groups`; f32 FMA, one output per thread. Returns
/// the output and its shape.
#[allow(clippy::too_many_arguments)]
pub fn conv_direct(
    x: &CudaSlice<f32>,
    x_shape: &[usize],
    w: &CudaSlice<f32>,
    w_shape: &[usize],
    pad: &[usize],
    stride: &[usize],
    dilation: &[usize],
    groups: usize,
) -> Result<(CudaSlice<f32>, Vec<usize>)> {
    let dev = global_device()
        .ok_or_else(|| DeviceError::Message("no global CUDA device context".into()))?;
    let zeros = vec![0; pad.len()];
    let g = geom(
        x, x_shape, w, w_shape, pad, stride, dilation, groups, false, &zeros,
    )?;
    super::conv::trace_conv_tag("direct", x_shape, w_shape, pad, stride, None);
    let y = launch(&dev, false, &g, x, w)?;
    Ok((y, g.out_shape(x_shape.len())))
}

/// Transposed N-D convolution (PyTorch `ConvTranspose{1,2,3}d` semantics):
/// `w` is `[c, oc / groups, k...]`, the output extent per axis
/// `(L - 1) * stride - 2 * pad + dilation * (k - 1) + out_pad + 1`. A gather
/// per output sample (no atomics): the same bits on every run.
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose_direct(
    x: &CudaSlice<f32>,
    x_shape: &[usize],
    w: &CudaSlice<f32>,
    w_shape: &[usize],
    pad: &[usize],
    stride: &[usize],
    dilation: &[usize],
    groups: usize,
    out_pad: &[usize],
) -> Result<(CudaSlice<f32>, Vec<usize>)> {
    let dev = global_device()
        .ok_or_else(|| DeviceError::Message("no global CUDA device context".into()))?;
    let g = geom(
        x, x_shape, w, w_shape, pad, stride, dilation, groups, true, out_pad,
    )?;
    let y = launch(&dev, true, &g, x, w)?;
    Ok((y, g.out_shape(x_shape.len())))
}

/// Whether a dense conv with these shapes is a patch embed: every kernel
/// extent equals its stride, no padding, so each output pixel reads a
/// disjoint block of the input and the conv is a GEMM.
pub fn is_patch_conv(w_shape: &[usize], pad: &[usize], stride: &[usize]) -> bool {
    let k = &w_shape[2..];
    k.len() == pad.len()
        && k.len() == stride.len()
        && pad.iter().all(|&p| p == 0)
        && k.iter().zip(stride).all(|(&k, &s)| k == s && k > 1)
}

/// A k = s, pad 0 conv (Wan `patch_embed`, H3 vision, CLIP / Synchformer
/// patch embeds) as space-to-depth (one permute kernel) plus the existing
/// shared-left GEMM (`W [oc, c*taps] @ X_b [c*taps, pixels]` per batch), the
/// 1×1 conv's route with the taps folded into K. Rank 4 or 5; input extents
/// that are not a multiple of the kernel lose their tail, as the conv does.
pub fn conv_patch_gemm(
    x: &CudaSlice<f32>,
    x_shape: &[usize],
    w: &CudaSlice<f32>,
    w_shape: &[usize],
) -> Result<(CudaSlice<f32>, Vec<usize>)> {
    let dev = global_device()
        .ok_or_else(|| DeviceError::Message("no global CUDA device context".into()))?;
    let rank = x_shape.len();
    let k = &w_shape[2..];
    if !(4..=5).contains(&rank) || w_shape.len() != rank || k.contains(&0) {
        return Err(DeviceError::Message(format!(
            "conv patch gemm: x {x_shape:?} w {w_shape:?}"
        )));
    }
    let zeros = vec![0; rank - 2];
    let ones = vec![1; rank - 2];
    let g = geom(x, x_shape, w, w_shape, &zeros, k, &ones, 1, false, &zeros)?;
    super::conv::trace_conv_tag("patch-gemm", x_shape, w_shape, &zeros, k, None);
    let taps = g.k[0] * g.k[1] * g.k[2];
    let kdim = g.c * taps;
    let pixels = g.pixels();
    let total = g.b * kdim * pixels;
    let mut s2d = unsafe { dev.stream.alloc::<f32>(total.max(1)) }?;
    let i = |v: usize| v as i32;
    let (c, d, h, wd) = (i(g.c), i(g.d[0]), i(g.d[1]), i(g.d[2]));
    let (kd, kh, kw) = (i(g.k[0]), i(g.k[1]), i(g.k[2]));
    let (od, oh, ow) = (i(g.o[0]), i(g.o[1]), i(g.o[2]));
    super::ops::checked_flat_launch(
        "conv_space_to_depth_f32",
        &format!("b={} kdim={kdim} pixels={pixels}", g.b),
        total,
    )
    .map_err(DeviceError::Message)?;
    let total_i = total as i64;
    super::kernels::launch!(dev.stream, &dev.kernels.conv_space_to_depth_f32, super::kernels::cfg_n(total);
        x, &mut s2d, &total_i, &c, &d, &h, &wd, &kd, &kh, &kw, &od, &oh, &ow)?;
    let mut y = unsafe { dev.stream.alloc::<f32>((g.b * g.n * pixels).max(1)) }?;
    super::device::matmul_shared_left(w, &s2d, &mut y, g.b, g.n, kdim, pixels)?;
    Ok((y, g.out_shape(rank)))
}

/// `FASTVIDEO_CONV1D`: where a dense (`groups = 1`) 1-D conv with
/// `C_in >= 256` runs: `igemm` (the implicit GEMM with `D = H = 1`: bf16
/// operands, f32 accumulate, tensor cores), `direct` (f32 FMA), or `auto`
/// (the default: `direct`). The audio gate of ADR-0024 WO-3c put the bf16
/// route at 31 dB (LTX-2.5 vocoder) and 53 dB (H3 audio VAE) SNR against
/// the f32 one, under the 60 dB the gate asks, for about 0.1 s a clip
/// (`docs/perf/2026-11-25-conv-routes.md` "WO-3c"), so `igemm` is opt-in
/// until an audio gate accepts bf16 operands. Narrower, grouped,
/// dilated-by-stride or pointwise 1-D convs never read it.
fn conv1d_choice() -> &'static str {
    static CHOICE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    CHOICE
        .get_or_init(|| super::envflag::string_flag("FASTVIDEO_CONV1D", "auto"))
        .as_str()
}

/// Whether [`conv1d`] sends a dense conv of `c` input channels to the
/// implicit GEMM (fv-gpucheck picks its tolerance from this).
pub fn conv1d_igemm_route(c: usize, groups: usize) -> bool {
    if groups != 1 || c < 256 || c % 8 != 0 {
        return false;
    }
    conv1d_choice() == "igemm"
}

/// The 1-D convolution's device route (`CudaTensor::conv1d`): a pointwise
/// dense conv is the shared-left GEMM, a wide dense one (`C_in >= 256`: the
/// vocoders' residual stacks) the implicit GEMM with `D = H = 1` per
/// [`conv1d_igemm_route`], everything else (depthwise anti-alias filters,
/// grouped and narrow convs, the STFT basis) [`conv_direct`]. `x`
/// `[n, c, l]`, `w` `[oc, c / groups, k]`.
#[allow(clippy::too_many_arguments)]
pub fn conv1d(
    x: &CudaSlice<f32>,
    x_shape: &[usize; 3],
    w: &CudaSlice<f32>,
    w_shape: &[usize; 3],
    pad: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
) -> Result<(CudaSlice<f32>, Vec<usize>)> {
    let [n, c, l] = *x_shape;
    let [oc, cg, k] = *w_shape;
    if k == 1 && pad == 0 && stride == 1 && groups == 1 && cg == c {
        let dev = global_device()
            .ok_or_else(|| DeviceError::Message("no global CUDA device context".into()))?;
        super::conv::trace_conv_tag("pointwise-gemm", x_shape, w_shape, &[0], &[1], None);
        let mut y = unsafe { dev.stream.alloc::<f32>((n * oc * l).max(1)) }?;
        super::device::matmul_shared_left(w, x, &mut y, n, oc, c, l)?;
        return Ok((y, vec![n, oc, l]));
    }
    if conv1d_igemm_route(c, groups) {
        let (y, ys) = super::conv::conv3d_igemm_dilated(
            x,
            &[n, c, 1, 1, l],
            w,
            &[oc, cg, 1, 1, k],
            &[0, 0, pad],
            &[1, 1, stride],
            &[1, 1, dilation],
        )?;
        return Ok((y, vec![ys[0], ys[1], ys[4]]));
    }
    conv_direct(
        x,
        x_shape,
        w,
        w_shape,
        &[pad],
        &[stride],
        &[dilation],
        groups,
    )
}
