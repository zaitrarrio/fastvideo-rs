//! Kernel wrappers: every NVRTC kernel as a device function, and its plain-Rust
//! twin in [`host`] (the CPU path and the reference `fv-gpucheck` compares
//! against). Device functions return fresh buffers (or update in place where
//! the name says so) and never read back to the host.

#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use cudarc::driver::CudaSlice;

#[cfg(feature = "cuda")]
use super::device::{self, DeviceContext};
#[cfg(feature = "cuda")]
use super::kernels::{cfg_n, cfg_rows, cfg_rows_with_row, launch};
#[cfg(feature = "cuda")]
use super::tensor::Result;
#[cfg(feature = "cuda")]
use super::tensor::TensorError;
#[cfg(feature = "cuda")]
use cudarc::driver::LaunchConfig;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElemBinary {
    Add,
    Mul,
    Sub,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElemUnary {
    Silu,
    GeluTanh,
    GeluErf,
}

/// `bcast_binary` op codes (see the kernel).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BcastOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
    RSub = 4,
    RDiv = 5,
}

impl BcastOp {
    pub fn apply(self, x: f32, y: f32) -> f32 {
        match self {
            BcastOp::Add => x + y,
            BcastOp::Sub => x - y,
            BcastOp::Mul => x * y,
            BcastOp::Div => x / y,
            BcastOp::RSub => y - x,
            BcastOp::RDiv => y / x,
        }
    }
}

// ---- launch-grid validation (host-testable, no CUDA feature needed) --------
//
// CUDA caps grid.x at 2^31 - 1 and grid.y / grid.z at 65535; a launch past
// either is `CUDA_ERROR_INVALID_VALUE` with no shape in the message. The
// Kandinsky 6 Hunyuan VAE decode hit exactly that: the conv output transpose
// put the spatial tiles on grid.y, and chunk 2's up_block2 upsampler output
// `[1, 256, 8, 480, 864]` needs ceil(3317760 / 32) = 103680 of them. Every
// launch on that path (conv transpose in/out, weight repack, the implicit
// GEMM, GroupNorm, pad, block copy, elementwise) now validates its grid
// before launching, naming the op, the shape, the grid and the limit. The
// pure helpers live here, outside the `cuda` gate, so host tests pin the
// shapes without a GPU; the device wrappers below and `rt::conv` call them.

/// CUDA's grid.x limit (2^31 - 1 blocks).
pub const CUDA_GRID_X_MAX: u64 = (1 << 31) - 1;
/// CUDA's grid.y and grid.z limit.
pub const CUDA_GRID_YZ_MAX: u64 = 65_535;
/// Threads per block of the flat one-thread-per-element kernels (`cfg_n`).
pub const FLAT_BLOCK_THREADS: u64 = 1024;

/// Validate a launch grid against CUDA's per-axis limits (and reject a zero
/// axis, which is equally `CUDA_ERROR_INVALID_VALUE`), returning it as the
/// `u32` triple `LaunchConfig` takes. `shape` is the caller's shape text
/// (e.g. `"[1, 256, 8, 480, 864]"` or `"n=849346560"`), carried into the
/// error so a refusal names what was being launched.
pub fn checked_launch_grid(
    op: &str,
    shape: &str,
    grid: (u64, u64, u64),
) -> std::result::Result<(u32, u32, u32), String> {
    let axes = [
        ("x", grid.0, CUDA_GRID_X_MAX),
        ("y", grid.1, CUDA_GRID_YZ_MAX),
        ("z", grid.2, CUDA_GRID_YZ_MAX),
    ];
    for (axis, dim, limit) in axes {
        if dim == 0 || dim > limit {
            return Err(format!(
                "{op}: launch grid ({}, {}, {}) for shape {shape} has grid.{axis}={dim}, \
                 outside CUDA's 1..={limit} limit; refusing to launch \
                 (the driver would return CUDA_ERROR_INVALID_VALUE)",
                grid.0, grid.1, grid.2
            ));
        }
    }
    Ok((grid.0 as u32, grid.1 as u32, grid.2 as u32))
}

/// `ceil(n / tile)` as a grid dimension, without the `.max(1)` that would
/// hide a zero extent from [`checked_launch_grid`]. A zero tile is a caller
/// bug and reports as an overflowing dimension, not a divide by zero.
pub fn grid_tiles(n: usize, tile: usize) -> u64 {
    if tile == 0 {
        return u64::MAX;
    }
    n.div_ceil(tile) as u64
}

/// The conv routes' tiled-transpose grid: spatial tiles on grid.x (the axis
/// with the 2^31 - 1 limit), channel tiles on grid.y, batch on grid.z.
/// `b` / `c` / `s` are the batch, channels and flattened spatial extent of
/// the `[b, c, s]` tensor being transposed; a zero extent is refused.
pub fn conv_transpose_grid(
    op: &str,
    b: usize,
    c: usize,
    s: usize,
) -> std::result::Result<(u32, u32, u32), String> {
    checked_launch_grid(
        op,
        &format!("[{b}, {c}, {s}] (batch, channels, spatial)"),
        (grid_tiles(s, 32), grid_tiles(c, 32), b as u64),
    )
}

/// Validate a flat one-thread-per-element launch (`cfg_n(n)`): the grid is
/// `ceil(n / 1024)` blocks on grid.x (one block for `n = 0`, whose kernel
/// returns immediately), and `n` itself must fit the `u32` `cfg_n` casts it
/// to — past that the cast truncates and the launch would silently cover
/// only part of the buffer.
pub fn checked_flat_launch(
    op: &str,
    shape: &str,
    n: usize,
) -> std::result::Result<(u32, u32, u32), String> {
    if n as u64 > u32::MAX as u64 {
        return Err(format!(
            "{op}: {n} elements for shape {shape} overflow the u32 element count \
             of the flat launch config (limit {}); refusing to launch a truncated grid",
            u32::MAX
        ));
    }
    let blocks = (n as u64).div_ceil(FLAT_BLOCK_THREADS).max(1);
    checked_launch_grid(op, shape, (blocks, 1, 1))
}

/// Checked element count of `shape` (a product that overflows `usize` is a
/// named refusal, not a wrapped allocation size).
pub fn checked_numel(op: &str, shape: &[usize]) -> std::result::Result<usize, String> {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            format!("{op}: element count of shape {shape:?} overflows usize; refusing to launch")
        })
}

#[cfg(test)]
mod launch_grid_tests {
    use super::{
        checked_flat_launch, checked_launch_grid, checked_numel, conv_transpose_grid,
        CUDA_GRID_X_MAX, CUDA_GRID_YZ_MAX,
    };

    /// Kandinsky 6 Hunyuan VAE decode, chunk 1 (latent frame 0 alone): the
    /// up_block2 upsampler output `[1, 256, 1, 480, 864]`, spatial
    /// s = 414720. This one launched fine even with spatial tiles on grid.y
    /// (12960 <= 65535), which is why the failure only appeared at chunk 2.
    #[test]
    fn kandinsky6_chunk1_transpose_grid_is_valid() {
        assert_eq!(
            conv_transpose_grid("conv_nhwc_to_nchw_f32", 1, 256, 414_720).unwrap(),
            (12_960, 8, 1)
        );
    }

    /// Chunk 2 (two latent frames): up_block2's upsampler output
    /// `[1, 256, 8, 480, 864]`, s = 3317760, needs 103680 spatial tiles —
    /// past grid.y's 65535 limit, inside grid.x's. The swapped grid is the
    /// fix; c = 128 (up_block3) and c = 3 (conv_out) at the same spatial
    /// extent recur on the same path and must also fit.
    #[test]
    fn kandinsky6_chunk2_transpose_grids_fit_on_grid_x() {
        let s = 8 * 480 * 864;
        assert_eq!(s, 3_317_760);
        assert_eq!(
            conv_transpose_grid("conv_nhwc_to_nchw_f32", 1, 256, s).unwrap(),
            (103_680, 8, 1)
        );
        assert_eq!(
            conv_transpose_grid("conv_nhwc_to_nchw_f32", 1, 128, s).unwrap(),
            (103_680, 4, 1)
        );
        assert_eq!(
            conv_transpose_grid("conv_nhwc_to_nchw_f32", 1, 3, s).unwrap(),
            (103_680, 1, 1)
        );
        // The input transpose of the same convs (route_x_nhwc) shares the
        // grid shape and stays valid at these extents.
        assert_eq!(
            conv_transpose_grid("conv_nchw_to_nhwc_bf16", 1, 256, s).unwrap(),
            (103_680, 8, 1)
        );
    }

    /// The pre-fix grid for chunk 2 — channel tiles on grid.x, spatial
    /// tiles on grid.y — is refused before launch, naming the op, shape,
    /// grid and the grid.y limit.
    #[test]
    fn old_spatial_on_grid_y_is_rejected_by_name() {
        let e = checked_launch_grid(
            "conv_nhwc_to_nchw_f32",
            "[1, 256, 3317760] (batch, channels, spatial)",
            (8, 103_680, 1),
        )
        .unwrap_err();
        assert!(e.contains("conv_nhwc_to_nchw_f32"), "{e}");
        assert!(e.contains("[1, 256, 3317760]"), "{e}");
        assert!(e.contains("(8, 103680, 1)"), "{e}");
        assert!(e.contains("grid.y=103680"), "{e}");
        assert!(e.contains("65535"), "{e}");
    }

    #[test]
    fn zero_and_overflowing_grids_are_rejected() {
        // Zero extents: batch, channels and spatial each refuse, not a
        // silently clamped grid of 1.
        for (b, c, s) in [(0, 256, 414_720), (1, 0, 414_720), (1, 256, 0)] {
            let e = conv_transpose_grid("conv_nhwc_to_nchw_f32", b, c, s).unwrap_err();
            assert!(e.contains("outside CUDA's 1..="), "{e}");
        }
        // Each axis at and past its limit.
        assert!(checked_launch_grid("op", "s", (CUDA_GRID_X_MAX, 1, 1)).is_ok());
        assert!(checked_launch_grid("op", "s", (1, CUDA_GRID_YZ_MAX, CUDA_GRID_YZ_MAX)).is_ok());
        for grid in [
            (CUDA_GRID_X_MAX + 1, 1, 1),
            (1, CUDA_GRID_YZ_MAX + 1, 1),
            (1, 1, CUDA_GRID_YZ_MAX + 1),
            (u64::MAX, 1, 1),
            (0, 1, 1),
            (1, 0, 1),
            (1, 1, 0),
        ] {
            assert!(checked_launch_grid("op", "s", grid).is_err(), "{grid:?}");
        }
        // A channel count past grid.y * 32 still refuses after the swap:
        // the validation is a bound, not a rubber stamp.
        assert!(conv_transpose_grid("op", 1, 65_536 * 32, 32).is_err());
        assert!(conv_transpose_grid("op", 65_536, 32, 32).is_err());
    }

    #[test]
    fn flat_launch_bounds() {
        // Chunk 2's elementwise / block-copy / pad / GroupNorm-apply size:
        // 256 * 3317760 elements over 1024-thread blocks.
        let n = 256 * 3_317_760;
        assert_eq!(
            checked_flat_launch("elem_binary", &format!("n={n}"), n).unwrap(),
            ((n as u64).div_ceil(1024) as u32, 1, 1)
        );
        // Empty is a valid one-block no-op launch; past u32 the flat config
        // would truncate, so it refuses by name instead.
        assert_eq!(
            checked_flat_launch("elem_binary", "n=0", 0).unwrap(),
            (1, 1, 1)
        );
        let e = checked_flat_launch("elem_binary", "huge", u32::MAX as usize + 1).unwrap_err();
        assert!(e.contains("overflow the u32 element count"), "{e}");
    }

    #[test]
    fn checked_numel_overflow() {
        assert_eq!(
            checked_numel("op", &[1, 256, 8, 480, 864]).unwrap(),
            849_346_560
        );
        assert_eq!(checked_numel("op", &[0, 256]).unwrap(), 0);
        let e = checked_numel("op", &[usize::MAX, 2]).unwrap_err();
        assert!(e.contains("overflows usize"), "{e}");
    }
}

#[cfg(feature = "cuda")]
fn err(e: impl std::fmt::Display) -> TensorError {
    TensorError::Message(e.to_string())
}

#[cfg(feature = "cuda")]
fn ctx() -> Result<Arc<DeviceContext>> {
    device::global_device()
        .ok_or_else(|| TensorError::Message("no global CUDA device context".into()))
}

/// Uninitialized device buffer. Every caller fully overwrites it.
#[cfg(feature = "cuda")]
pub fn alloc(n: usize) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    unsafe { dev.stream.alloc::<f32>(n) }.map_err(err)
}

#[cfg(feature = "cuda")]
fn check(what: &str, ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(TensorError::Message(format!(
            "{what}: buffer size mismatch"
        )))
    }
}

#[cfg(feature = "cuda")]
pub fn elem_binary_device(
    a: &CudaSlice<f32>,
    b: &CudaSlice<f32>,
    kind: ElemBinary,
) -> Result<CudaSlice<f32>> {
    check("elem_binary", a.len() == b.len())?;
    checked_flat_launch("elem_binary", &format!("n={}", a.len()), a.len()).map_err(err)?;
    let dev = ctx()?;
    let n = a.len() as i64;
    let mut out = alloc(a.len())?;
    let f = match kind {
        ElemBinary::Add => &dev.kernels.elem_add,
        ElemBinary::Mul => &dev.kernels.elem_mul,
        ElemBinary::Sub => &dev.kernels.elem_sub,
    };
    launch!(dev.stream, f, cfg_n(a.len()); a, b, &mut out, &n).map_err(err)?;
    Ok(out)
}

#[cfg(feature = "cuda")]
pub fn unary_device(a: &CudaSlice<f32>, kind: ElemUnary) -> Result<CudaSlice<f32>> {
    checked_flat_launch("unary", &format!("n={}", a.len()), a.len()).map_err(err)?;
    let dev = ctx()?;
    let n = a.len() as i64;
    let mut out = alloc(a.len())?;
    let f = match kind {
        ElemUnary::Silu => &dev.kernels.silu,
        ElemUnary::GeluTanh => &dev.kernels.gelu_tanh,
        ElemUnary::GeluErf => &dev.kernels.gelu_erf,
    };
    launch!(dev.stream, f, cfg_n(a.len()); a, &mut out, &n).map_err(err)?;
    Ok(out)
}

/// Last dim `(v, g)` → `v * silu(g)`. `x.len()` is `rows * 2 * half`.
#[cfg(feature = "cuda")]
pub fn swiglu_value_first_device(x: &CudaSlice<f32>, half: usize) -> Result<CudaSlice<f32>> {
    check("swiglu_value_first", half > 0 && x.len() % (2 * half) == 0)?;
    let dev = ctx()?;
    let n = x.len() / 2;
    let half_i = half as i64;
    let n_i = n as i64;
    let mut out = alloc(n)?;
    launch!(dev.stream, &dev.kernels.swiglu_value_first, cfg_n(n); x, &mut out, &half_i, &n_i)
        .map_err(err)?;
    Ok(out)
}

#[cfg(feature = "cuda")]
pub fn mul_scalar_device(a: &CudaSlice<f32>, s: f32) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    let n = a.len() as i64;
    let mut out = alloc(a.len())?;
    launch!(dev.stream, &dev.kernels.mul_scalar, cfg_n(a.len()); a, &s, &mut out, &n)
        .map_err(err)?;
    Ok(out)
}

#[cfg(feature = "cuda")]
pub fn add_scalar_device(a: &CudaSlice<f32>, s: f32) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    let n = a.len() as i64;
    let mut out = alloc(a.len())?;
    launch!(dev.stream, &dev.kernels.add_scalar, cfg_n(a.len()); a, &s, &mut out, &n)
        .map_err(err)?;
    Ok(out)
}

#[cfg(feature = "cuda")]
pub fn clamp_device(a: &CudaSlice<f32>, lo: f32, hi: f32) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    let n = a.len() as i64;
    let mut out = alloc(a.len())?;
    launch!(dev.stream, &dev.kernels.clamp_f, cfg_n(a.len()); a, &lo, &hi, &mut out, &n)
        .map_err(err)?;
    Ok(out)
}

#[cfg(feature = "cuda")]
pub fn fill_device(n: usize, v: f32) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    let n_i = n as i64;
    let mut out = alloc(n)?;
    launch!(dev.stream, &dev.kernels.fill_f, cfg_n(n); &mut out, &v, &n_i).map_err(err)?;
    Ok(out)
}

/// `Σ coef·x` over up to three buffers per launch (longer lists chain).
#[cfg(feature = "cuda")]
pub fn lincomb_device(terms: &[(f32, &CudaSlice<f32>)]) -> Result<CudaSlice<f32>> {
    let Some(&(_, first)) = terms.first() else {
        return Err(TensorError::Message("lincomb: no terms".into()));
    };
    let len = first.len();
    check("lincomb", terms.iter().all(|(_, t)| t.len() == len))?;
    let dev = ctx()?;
    let n = len as i64;
    let pick = |i: usize| -> (f32, &CudaSlice<f32>) {
        terms.get(i).map(|&(c, t)| (c, t)).unwrap_or((0.0, first))
    };
    let (a, x) = pick(0);
    let (b, y) = pick(1);
    let (c, z) = pick(2);
    let mut acc = alloc(len)?;
    launch!(dev.stream, &dev.kernels.lincomb3, cfg_n(len); x, y, z, &mut acc, &a, &b, &c, &n)
        .map_err(err)?;
    let mut i = 3;
    while i < terms.len() {
        let (b, y) = pick(i);
        let (c, z) = pick(i + 1);
        let mut next = alloc(len)?;
        let one = 1.0f32;
        launch!(dev.stream, &dev.kernels.lincomb3, cfg_n(len); &acc, y, z, &mut next, &one, &b, &c, &n).map_err(err)?;
        acc = next;
        i += 2;
    }
    Ok(acc)
}

/// One conditioned run of token rows for the in-place LTX latent step: rows
/// `start..start + len` run at timestep `mask·σ` and blend toward the clean
/// rows `clean_row..clean_row + len` of the concatenated clean latent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LtxCondSegment {
    pub start: usize,
    pub len: usize,
    pub mask: f32,
    pub clean_row: usize,
}

/// Which LTX sampler update [`ltx_latent_step_inplace_device`] (and its host
/// twin [`host::ltx_latent_step_inplace`]) runs; the kernel's `mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LtxStepMode {
    /// Euler from the velocity (`euler_update_cond`).
    Euler = 0,
    /// Euler through a given `x0` (`euler_from_x0`, the guided tail).
    EulerFromX0 = 1,
    /// Ancestral terminal step: store the blended `x0`.
    AncestralTerminal = 2,
    /// Ancestral with `eta ≤ 0`: store the stepped mix, no second blend.
    AncestralNoNoise = 3,
    /// Ancestral with `eta > 0`: noise mix, blended again, stored.
    AncestralNoise = 4,
}

/// The scalars of one in-place LTX latent step. The arithmetic is
/// `fastvideo_models::ltx2::schedule::ltx_euler_step_ref` /
/// `ltx_ancestral_step_ref` / `ltx_euler_from_x0_ref` element for element.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LtxStepParams {
    pub mode: LtxStepMode,
    pub sigma: f32,
    pub sigma_next: f32,
    /// The latent state is bf16 between updates (LTX-2.5): every store in
    /// the reference chain rounds to bf16. Without it the stores are the
    /// identity (the f32 lines).
    pub bf16_state: bool,
    /// `ancestral_coeffs_f32` as `(sample, denoised, factor, noise)`;
    /// zeros outside the ancestral modes.
    pub coeffs: [f32; 4],
}

impl LtxStepParams {
    pub fn euler(sigma: f32, sigma_next: f32, bf16_state: bool) -> Self {
        Self {
            mode: LtxStepMode::Euler,
            sigma,
            sigma_next,
            bf16_state,
            coeffs: [0.0; 4],
        }
    }

    pub fn euler_from_x0(sigma: f32, sigma_next: f32, bf16_state: bool) -> Self {
        Self {
            mode: LtxStepMode::EulerFromX0,
            ..Self::euler(sigma, sigma_next, bf16_state)
        }
    }

    /// The ancestral step at `sigma → sigma_next`; the second return is
    /// whether a noise draw is read (`eta > 0` on a non-terminal step).
    pub fn ancestral(
        sigma: f32,
        sigma_next: f32,
        eta: f32,
        s_noise: f32,
        bf16_state: bool,
    ) -> (Self, bool) {
        let coeffs =
            fastvideo_models::ltx2::schedule::ancestral_coeffs_f32(sigma, sigma_next, eta, s_noise);
        let (mode, coeffs, needs_noise) = match coeffs {
            None => (LtxStepMode::AncestralTerminal, [0.0; 4], false),
            Some(c) if eta <= 0.0 => (
                LtxStepMode::AncestralNoNoise,
                [c.sample, c.denoised, c.factor, c.noise],
                false,
            ),
            Some(c) => (
                LtxStepMode::AncestralNoise,
                [c.sample, c.denoised, c.factor, c.noise],
                true,
            ),
        };
        (
            Self {
                mode,
                sigma,
                sigma_next,
                bf16_state,
                coeffs,
            },
            needs_noise,
        )
    }
}

/// A device operand of the in-place LTX step, in its stored dtype.
#[cfg(feature = "cuda")]
pub enum LtxOperand<'a> {
    F32(&'a CudaSlice<f32>),
    Bf16(&'a CudaSlice<half::bf16>),
}

/// The latent buffer being updated, in its stored dtype.
#[cfg(feature = "cuda")]
pub enum LtxOperandMut<'a> {
    F32(&'a mut CudaSlice<f32>),
    Bf16(&'a mut CudaSlice<half::bf16>),
}

#[cfg(feature = "cuda")]
impl LtxOperand<'_> {
    fn len(&self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::Bf16(s) => s.len(),
        }
    }
    fn ptr(&self) -> u64 {
        match self {
            Self::F32(s) => super::quant::ptr(s),
            Self::Bf16(s) => super::quant::ptr(s),
        }
    }
    fn is16(&self) -> i32 {
        i32::from(matches!(self, Self::Bf16(_)))
    }
}

#[cfg(feature = "cuda")]
impl LtxOperandMut<'_> {
    fn len(&self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::Bf16(s) => s.len(),
        }
    }
    fn ptr(&mut self) -> u64 {
        match self {
            Self::F32(s) => super::quant::ptr_mut(s),
            Self::Bf16(s) => super::quant::ptr_mut(s),
        }
    }
    fn is16(&self) -> i32 {
        i32::from(matches!(self, Self::Bf16(_)))
    }
}

/// One LTX sampler update fused into a single pass over the latent buffer
/// `x` itself (`ltx_latent_step_inplace`): no latent allocation, the
/// velocity / noise / clean operands read in their stored dtype.
/// `segments` is the device segment table (`[start, len, mask, clean_row]`
/// f32 quadruples, sorted and disjoint) over token rows of `width`
/// elements, `clean` the concatenated clean latents in segment order;
/// both are read only when `n_segments > 0`. `noise` is read only in
/// [`LtxStepMode::AncestralNoise`]. Absent operands bind `v` as a
/// placeholder pointer the kernel never dereferences. Host twin:
/// [`host::ltx_latent_step_inplace`].
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn ltx_latent_step_inplace_device(
    x: LtxOperandMut<'_>,
    v: LtxOperand<'_>,
    noise: Option<LtxOperand<'_>>,
    clean: Option<LtxOperand<'_>>,
    segments: Option<&CudaSlice<f32>>,
    n_segments: usize,
    width: usize,
    params: LtxStepParams,
) -> Result<()> {
    let n = x.len();
    check(
        "ltx_latent_step_inplace",
        v.len() == n
            && width > 0
            && n % width == 0
            && noise.as_ref().is_none_or(|t| t.len() == n)
            && (n_segments == 0
                || (clean.is_some() && segments.is_some_and(|s| s.len() >= 4 * n_segments))),
    )?;
    let dev = ctx()?;
    let mut x = x;
    let (x_p, x16) = (x.ptr(), x.is16());
    let (v_p, v16) = (v.ptr(), v.is16());
    let (noise_p, noise16) = noise.as_ref().map_or((v_p, v16), |t| (t.ptr(), t.is16()));
    let (clean_p, clean16) = clean.as_ref().map_or((v_p, v16), |t| (t.ptr(), t.is16()));
    // The segment table binds `v`'s pointer when there are no segments;
    // the kernel's segment loop then runs zero times.
    let seg_p = segments.map_or(v_p, |s| super::quant::ptr(s));
    let (n_i, width_i, nseg_i) = (n as i64, width as i64, n_segments as i64);
    let (mode, bf16_state) = (params.mode as i32, i32::from(params.bf16_state));
    let (sigma, sigma_next) = (params.sigma, params.sigma_next);
    let [c_sample, c_denoised, c_factor, c_noise] = params.coeffs;
    launch!(dev.stream, &dev.kernels.ltx_latent_step_inplace, cfg_n(n);
        &x_p, &v_p, &noise_p, &clean_p, &seg_p, &n_i, &width_i, &nseg_i,
        &mode, &bf16_state, &x16, &v16, &noise16, &clean16,
        &sigma, &sigma_next, &c_sample, &c_denoised, &c_factor, &c_noise)
    .map_err(err)
}

#[cfg(feature = "cuda")]
pub fn bcast_binary_device(
    big: &CudaSlice<f32>,
    small: &CudaSlice<f32>,
    inner: usize,
    period: usize,
    op: BcastOp,
) -> Result<CudaSlice<f32>> {
    check(
        "bcast_binary",
        small.len() == period && inner > 0 && period > 0 && big.len() % (inner * period) == 0,
    )?;
    checked_flat_launch(
        "bcast_binary",
        &format!("n={} inner={inner} period={period}", big.len()),
        big.len(),
    )
    .map_err(err)?;
    let dev = ctx()?;
    let (n, inner_i, period_i, op_i) = (big.len() as i64, inner as i64, period as i64, op as i32);
    let mut out = alloc(big.len())?;
    launch!(dev.stream, &dev.kernels.bcast_binary, cfg_n(big.len()); big, small, &mut out, &n, &inner_i, &period_i, &op_i)
        .map_err(err)?;
    Ok(out)
}

/// `out[i] += bias[(i / inner) % bias.len()]` in place.
#[cfg(feature = "cuda")]
pub fn add_bias_inplace_device(
    out: &mut CudaSlice<f32>,
    bias: &CudaSlice<f32>,
    inner: usize,
) -> Result<()> {
    check(
        "add_bias",
        !bias.is_empty() && inner > 0 && out.len() % (inner * bias.len()) == 0,
    )?;
    let dev = ctx()?;
    let (n, inner_i, period) = (out.len() as i64, inner as i64, bias.len() as i64);
    let cfg = cfg_n(out.len());
    launch!(dev.stream, &dev.kernels.add_bias_inplace, cfg; out, bias, &n, &inner_i, &period)
        .map_err(err)
}

/// `x = gelu_tanh(x + bias[i % width])` in place.
#[cfg(feature = "cuda")]
pub fn bias_gelu_inplace_device(x: &mut CudaSlice<f32>, bias: &CudaSlice<f32>) -> Result<()> {
    check("bias_gelu", !bias.is_empty() && x.len() % bias.len() == 0)?;
    let dev = ctx()?;
    let (n, width) = (x.len() as i64, bias.len() as i64);
    let cfg = cfg_n(x.len());
    launch!(dev.stream, &dev.kernels.bias_gelu_inplace, cfg; x, bias, &n, &width).map_err(err)
}

/// f32 → bfloat16 (round to nearest).
#[cfg(feature = "cuda")]
pub fn cast_f32_bf16_device(a: &CudaSlice<f32>) -> Result<CudaSlice<half::bf16>> {
    let dev = ctx()?;
    let n = a.len() as i64;
    let mut out = unsafe { dev.stream.alloc::<half::bf16>(a.len().max(1)) }.map_err(err)?;
    launch!(dev.stream, &dev.kernels.cast_f32_bf16, cfg_n(a.len()); a, &mut out, &n)
        .map_err(err)?;
    Ok(out)
}

/// bfloat16 → f32 with optional `bias[i % bias.len()]` and GELU-tanh.
#[cfg(feature = "cuda")]
pub fn cast_bf16_f32_bias_act_device(
    a: &CudaSlice<half::bf16>,
    bias: Option<&CudaSlice<f32>>,
    gelu: bool,
) -> Result<CudaSlice<f32>> {
    if let Some(b) = bias {
        check(
            "cast_bf16_f32 bias",
            !b.is_empty() && a.len() % b.len() == 0,
        )?;
    }
    let dev = ctx()?;
    let mut out = alloc(a.len().max(1))?;
    let (n, width) = (a.len() as i64, bias.map_or(1, |b| b.len()) as i64);
    let (has_bias, act) = (i32::from(bias.is_some()), i32::from(gelu));
    // Without a bias the kernel never reads it, but still needs a pointer to bind.
    let placeholder;
    let bias_arg = match bias {
        Some(b) => b,
        None => {
            placeholder = alloc(1)?;
            &placeholder
        }
    };
    launch!(dev.stream, &dev.kernels.cast_bf16_f32_bias_act, cfg_n(a.len());
        a, bias_arg, &mut out, &n, &width, &has_bias, &act)
    .map_err(err)?;
    Ok(out)
}

/// A quantized linear's bf16 GEMM output → `bf16(bf16(y + bias))`, then
/// `bf16(gelu_tanh(·))` when `gelu`: one launch. Written as f32 (`Ok(Err)`)
/// or, with `out16`, as bf16 (`Ok(Ok)`). Host twin:
/// [`host::quant_linear_epilogue`].
#[cfg(feature = "cuda")]
pub fn quant_linear_epilogue_device(
    a: &CudaSlice<half::bf16>,
    bias: Option<&CudaSlice<f32>>,
    gelu: bool,
    out16: bool,
) -> Result<std::result::Result<CudaSlice<half::bf16>, CudaSlice<f32>>> {
    if let Some(b) = bias {
        check(
            "quant_linear_epilogue bias",
            !b.is_empty() && a.len() % b.len() == 0,
        )?;
    }
    let dev = ctx()?;
    let len = a.len().max(1);
    let (n, width) = (a.len() as i64, bias.map_or(1, |b| b.len()) as i64);
    let (has_bias, act, o16) = (i32::from(bias.is_some()), i32::from(gelu), i32::from(out16));
    // The unused output (and an absent bias) still bind a pointer.
    let placeholder = alloc(1)?;
    let bias_arg = bias.unwrap_or(&placeholder);
    if out16 {
        let mut out = unsafe { dev.stream.alloc::<half::bf16>(len) }.map_err(err)?;
        let mut dummy32 = alloc(1)?;
        launch!(dev.stream, &dev.kernels.quant_linear_epilogue, cfg_n(a.len());
            a, bias_arg, &mut dummy32, &mut out, &n, &width, &has_bias, &act, &o16)
        .map_err(err)?;
        Ok(Ok(out))
    } else {
        let mut out = alloc(len)?;
        let mut dummy16 = unsafe { dev.stream.alloc::<half::bf16>(1) }.map_err(err)?;
        launch!(dev.stream, &dev.kernels.quant_linear_epilogue, cfg_n(a.len());
            a, bias_arg, &mut out, &mut dummy16, &n, &width, &has_bias, &act, &o16)
        .map_err(err)?;
        Ok(Err(out))
    }
}

/// bfloat16 → f32 with no bias or activation (device twin of [`host::quantize_bf16`] inverse).
#[cfg(feature = "cuda")]
pub fn cast_bf16_f32_device(a: &CudaSlice<half::bf16>) -> Result<CudaSlice<f32>> {
    cast_bf16_f32_bias_act_device(a, None, false)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn residual_gate_add_e_device(
    h: &CudaSlice<f32>,
    a: &CudaSlice<f32>,
    e: &CudaSlice<f32>,
    batch: usize,
    seq: usize,
    dim: usize,
    e_rows: usize,
    slot: usize,
) -> Result<CudaSlice<f32>> {
    check(
        "residual_gate_add_e",
        h.len() == batch * seq * dim && a.len() == h.len() && e.len() == batch * e_rows * dim,
    )?;
    let dev = ctx()?;
    let (n, dim_i, seq_i, rows_i, slot_i) = (
        h.len() as i64,
        dim as i64,
        seq as i64,
        e_rows as i64,
        slot as i64,
    );
    let mut out = alloc(h.len())?;
    launch!(dev.stream, &dev.kernels.residual_gate_add_e, cfg_n(h.len()); h, a, e, &mut out, &n, &dim_i, &seq_i, &rows_i, &slot_i)
        .map_err(err)?;
    Ok(out)
}

#[cfg(feature = "cuda")]
pub fn softmax_last_device(a: &CudaSlice<f32>, width: usize) -> Result<CudaSlice<f32>> {
    check("softmax_last", width > 0 && a.len() % width == 0)?;
    let dev = ctx()?;
    let rows = a.len() / width;
    let (rows_i, width_i) = (rows as i32, width as i32);
    let mut out = alloc(a.len())?;
    launch!(dev.stream, &dev.kernels.softmax_last, cfg_rows(rows); a, &mut out, &rows_i, &width_i)
        .map_err(err)?;
    Ok(out)
}

/// [`softmax_last_device`] writing bfloat16 probabilities: half the bytes for
/// the attention `P@V` GEMM, and in fast mode the same math cuBLAS would do
/// internally anyway.
#[cfg(feature = "cuda")]
pub fn softmax_last_bf16_device(a: &CudaSlice<f32>, width: usize) -> Result<CudaSlice<half::bf16>> {
    check("softmax_last_bf16", width > 0 && a.len() % width == 0)?;
    let dev = ctx()?;
    let rows = a.len() / width;
    let (rows_i, width_i) = (rows as i32, width as i32);
    let mut out = unsafe { dev.stream.alloc::<half::bf16>(a.len().max(1)) }.map_err(err)?;
    launch!(dev.stream, &dev.kernels.softmax_last_bf16, cfg_rows(rows); a, &mut out, &rows_i, &width_i)
        .map_err(err)?;
    Ok(out)
}

#[cfg(feature = "cuda")]
pub fn rms_norm_last_device(
    a: &CudaSlice<f32>,
    weight: &CudaSlice<f32>,
    eps: f32,
) -> Result<CudaSlice<f32>> {
    let width = weight.len();
    check("rms_norm_last", width > 0 && a.len() % width == 0)?;
    let dev = ctx()?;
    let rows = a.len() / width;
    let (rows_i, width_i) = (rows as i32, width as i32);
    let mut out = alloc(a.len())?;
    launch!(dev.stream, &dev.kernels.rms_norm_last, cfg_rows(rows); a, weight, &mut out, &rows_i, &width_i, &eps)
        .map_err(err)?;
    Ok(out)
}

/// LayerNorm over the last dim; `weight`/`bias` both `None` for an unaffine norm.
#[cfg(feature = "cuda")]
pub fn layer_norm_last_device(
    a: &CudaSlice<f32>,
    affine: Option<(&CudaSlice<f32>, &CudaSlice<f32>)>,
    width: usize,
    eps: f32,
) -> Result<CudaSlice<f32>> {
    check("layer_norm_last", width > 0 && a.len() % width == 0)?;
    let dev = ctx()?;
    let rows = a.len() / width;
    let (rows_i, width_i) = (rows as i32, width as i32);
    let mut out = alloc(a.len())?;
    // Unaffine: the kernel never reads w/b, but still needs pointers to bind.
    let (w, b, has) = match affine {
        Some((w, b)) => (w, b, 1i32),
        None => (a, a, 0i32),
    };
    launch!(dev.stream, &dev.kernels.layer_norm_last, cfg_rows(rows); a, w, b, &mut out, &rows_i, &width_i, &eps, &has)
        .map_err(err)?;
    Ok(out)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn ln_adaln_e_device(
    x: &CudaSlice<f32>,
    e: &CudaSlice<f32>,
    batch: usize,
    seq: usize,
    dim: usize,
    e_rows: usize,
    scale_slot: usize,
    shift_slot: usize,
    eps: f32,
) -> Result<CudaSlice<f32>> {
    check(
        "ln_adaln_e",
        x.len() == batch * seq * dim && e.len() == batch * e_rows * dim,
    )?;
    let dev = ctx()?;
    let args = [
        batch as i32,
        seq as i32,
        dim as i32,
        e_rows as i32,
        scale_slot as i32,
        shift_slot as i32,
    ];
    let mut out = alloc(x.len())?;
    launch!(dev.stream, &dev.kernels.ln_adaln_e, cfg_rows(batch * seq);
        x, e, &mut out, &args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &eps)
    .map_err(err)?;
    Ok(out)
}

/// `rope_half(ln_adaln_e(x))` in one launch. `x` is BHSD; `e` is `[B, e_rows, D]`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn ln_adaln_e_rope_half_device(
    x: &CudaSlice<f32>,
    e: &CudaSlice<f32>,
    cos: &CudaSlice<f32>,
    sin: &CudaSlice<f32>,
    batch: usize,
    heads: usize,
    seq: usize,
    dim: usize,
    e_rows: usize,
    scale_slot: usize,
    shift_slot: usize,
    r: usize,
    eps: f32,
) -> Result<CudaSlice<f32>> {
    let tokens = batch * heads * seq;
    check(
        "ln_adaln_e_rope_half",
        x.len() == tokens * dim
            && e.len() == batch * e_rows * dim
            && cos.len() == seq * r
            && sin.len() == seq * r
            && r <= dim
            && r % 2 == 0,
    )?;
    let dev = ctx()?;
    let args = [
        batch as i32,
        heads as i32,
        seq as i32,
        dim as i32,
        e_rows as i32,
        scale_slot as i32,
        shift_slot as i32,
        r as i32,
    ];
    let mut out = alloc(x.len())?;
    launch!(
        dev.stream, &dev.kernels.ln_adaln_e_rope_half, cfg_rows_with_row(tokens, dim);
        x, e, cos, sin, &mut out,
        &args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7], &eps
    )
    .map_err(err)?;
    Ok(out)
}

/// q/k attention prep: RMSNorm over `heads*d`, optional RoPE, out in BHSD.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_bhsd_device(
    src: &CudaSlice<f32>,
    weight: &CudaSlice<f32>,
    rope: Option<(&CudaSlice<f32>, &CudaSlice<f32>)>,
    batch: usize,
    seq: usize,
    heads: usize,
    d: usize,
    src_width: usize,
    col_off: usize,
    eps: f32,
) -> Result<CudaSlice<f32>> {
    let width = heads * d;
    check(
        "qk_norm_rope_bhsd",
        src.len() == batch * seq * src_width
            && col_off + width <= src_width
            && weight.len() == width,
    )?;
    if let Some((c, s)) = rope {
        check(
            "qk_norm_rope_bhsd rope",
            c.len() == seq * d && s.len() == seq * d && d % 2 == 0,
        )?;
    }
    let dev = ctx()?;
    let (cos, sin, use_rope) = match rope {
        Some((c, s)) => (c, s, 1i32),
        None => (weight, weight, 0i32),
    };
    let args = [
        batch as i32,
        seq as i32,
        heads as i32,
        d as i32,
        src_width as i32,
        col_off as i32,
    ];
    let mut out = alloc(batch * heads * seq * d)?;
    launch!(dev.stream, &dev.kernels.qk_norm_rope_bhsd, cfg_rows(batch * seq);
        src, weight, cos, sin, &mut out, &args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &eps, &use_rope)
    .map_err(err)?;
    Ok(out)
}

#[cfg(feature = "cuda")]
pub fn split_heads_bhsd_device(
    src: &CudaSlice<f32>,
    batch: usize,
    seq: usize,
    heads: usize,
    d: usize,
    src_width: usize,
    col_off: usize,
) -> Result<CudaSlice<f32>> {
    check(
        "split_heads_bhsd",
        src.len() == batch * seq * src_width && col_off + heads * d <= src_width,
    )?;
    let dev = ctx()?;
    let n = batch * heads * seq * d;
    let a = [
        n as i64,
        seq as i64,
        heads as i64,
        d as i64,
        src_width as i64,
        col_off as i64,
    ];
    let mut out = alloc(n)?;
    launch!(dev.stream, &dev.kernels.split_heads_bhsd, cfg_n(n); src, &mut out, &a[0], &a[1], &a[2], &a[3], &a[4], &a[5])
        .map_err(err)?;
    Ok(out)
}

#[cfg(feature = "cuda")]
pub fn merge_heads_device(
    src: &CudaSlice<f32>,
    batch: usize,
    heads: usize,
    seq: usize,
    d: usize,
) -> Result<CudaSlice<f32>> {
    check("merge_heads", src.len() == batch * heads * seq * d)?;
    let dev = ctx()?;
    let n = src.len();
    let a = [n as i64, seq as i64, heads as i64, d as i64];
    let mut out = alloc(n)?;
    launch!(dev.stream, &dev.kernels.merge_heads, cfg_n(n); src, &mut out, &a[0], &a[1], &a[2], &a[3]).map_err(err)?;
    Ok(out)
}

/// Strides of the input axis feeding each output axis of `perm`.
pub fn permute_strides(in_shape: &[usize], perm: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let rank = in_shape.len();
    let mut in_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        in_strides[i] = in_strides[i + 1] * in_shape[i + 1];
    }
    let out_shape = perm.iter().map(|&p| in_shape[p]).collect();
    let mapped = perm.iter().map(|&p| in_strides[p]).collect();
    (out_shape, mapped)
}

/// One `gather_nd` launch of a [`permute_plan`]: a contiguous buffer read as
/// `in_shape` and written permuted by `perm` (rank ≤ 6, the kernel's limit).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PermuteStep {
    pub in_shape: Vec<usize>,
    pub perm: Vec<usize>,
}

impl PermuteStep {
    pub fn out_shape(&self) -> Vec<usize> {
        self.perm.iter().map(|&p| self.in_shape[p]).collect()
    }
}

/// Plan a permute of any rank as `gather_nd` steps (each rank ≤ 6).
///
/// Singleton axes are dropped and output axes that are consecutive input
/// axes merge into one axis, which collapses the patchify/unpatchify
/// permutes models actually use (e.g. Matrix-Game 3.0's rank-7
/// `[1, 48, 15, 22, 2, 40, 2] → [0, 2, 3, 5, 1, 4, 6]`) to a single
/// rank-5 gather. A permute that still exceeds rank 6 after collapsing is
/// decomposed into adjacent-axis swaps, each a rank-4 gather
/// (`[outer, x, y, inner] → [outer, y, x, inner]`); that path costs one
/// pass per inversion and exists for correctness, not speed. `perm` must
/// be a permutation of `0..in_shape.len()` (callers validate). The plan is
/// never empty: an all-singleton/scalar input plans a rank-1 copy.
pub fn permute_plan(in_shape: &[usize], perm: &[usize]) -> Vec<PermuteStep> {
    // Drop singleton input axes; `remap` is old axis -> kept axis.
    let mut remap = vec![usize::MAX; in_shape.len()];
    let mut kept = 0usize;
    for (axis, &size) in in_shape.iter().enumerate() {
        if size != 1 {
            remap[axis] = kept;
            kept += 1;
        }
    }
    if kept == 0 {
        return vec![PermuteStep {
            in_shape: vec![1],
            perm: vec![0],
        }];
    }
    // Group output axes that are consecutive kept input axes. A group is a
    // contiguous segment of the input: (first kept axis, axis count, size).
    let mut groups: Vec<(usize, usize, usize)> = Vec::new();
    for &axis in perm {
        if in_shape[axis] == 1 {
            continue;
        }
        let k = remap[axis];
        match groups.last_mut() {
            Some((first, len, size)) if k == *first + *len => {
                *len += 1;
                *size *= in_shape[axis];
            }
            _ => groups.push((k, 1, in_shape[axis])),
        }
    }
    // Collapsed input axes are the groups in input order; the collapsed
    // perm lists them in output order.
    let mut by_input: Vec<&(usize, usize, usize)> = groups.iter().collect();
    by_input.sort_by_key(|g| g.0);
    let collapsed_in: Vec<usize> = by_input.iter().map(|g| g.2).collect();
    let mut segment = vec![usize::MAX; kept];
    for (i, g) in by_input.iter().enumerate() {
        segment[g.0] = i;
    }
    let collapsed_perm: Vec<usize> = groups.iter().map(|g| segment[g.0]).collect();
    if groups.len() <= 6 {
        return vec![PermuteStep {
            in_shape: collapsed_in,
            perm: collapsed_perm,
        }];
    }
    // Adjacent-swap decomposition: bubble each wanted axis into place.
    let rank = collapsed_in.len();
    let mut cur_shape = collapsed_in;
    let mut order: Vec<usize> = (0..rank).collect();
    let mut steps = Vec::new();
    for i in 0..rank {
        let mut j = order
            .iter()
            .position(|&a| a == collapsed_perm[i])
            .expect("collapsed perm is a permutation");
        while j > i {
            let outer: usize = cur_shape[..j - 1].iter().product();
            let inner: usize = cur_shape[j + 1..].iter().product();
            steps.push(PermuteStep {
                in_shape: vec![outer, cur_shape[j - 1], cur_shape[j], inner],
                perm: vec![0, 2, 1, 3],
            });
            cur_shape.swap(j - 1, j);
            order.swap(j - 1, j);
            j -= 1;
        }
    }
    if steps.is_empty() {
        // Identity at rank > 6: still owes the caller a fresh buffer.
        steps.push(PermuteStep {
            in_shape: vec![cur_shape.iter().product()],
            perm: vec![0],
        });
    }
    steps
}

/// N-D permute of a contiguous buffer, any rank (see [`permute_plan`]).
#[cfg(feature = "cuda")]
pub fn gather_nd_device(
    src: &CudaSlice<f32>,
    in_shape: &[usize],
    perm: &[usize],
) -> Result<CudaSlice<f32>> {
    let rank = in_shape.len();
    let mut seen = vec![false; rank];
    let valid = perm.len() == rank
        && perm
            .iter()
            .all(|&p| p < rank && !std::mem::replace(&mut seen[p], true));
    check(
        "gather_nd",
        valid && src.len() == in_shape.iter().product::<usize>(),
    )?;
    checked_flat_launch(
        "gather_nd",
        &format!("{in_shape:?} perm {perm:?}"),
        src.len(),
    )
    .map_err(err)?;
    let dev = ctx()?;
    let n = src.len() as i64;
    let mut cur: Option<CudaSlice<f32>> = None;
    for step in permute_plan(in_shape, perm) {
        let (out_shape, strides) = permute_strides(&step.in_shape, &step.perm);
        let mut s = [1i64; 6];
        let mut t = [0i64; 6];
        for k in 0..step.in_shape.len() {
            s[k] = out_shape[k] as i64;
            t[k] = strides[k] as i64;
        }
        let rank_i = step.in_shape.len() as i32;
        let mut out = alloc(src.len())?;
        let input = cur.as_ref().unwrap_or(src);
        launch!(dev.stream, &dev.kernels.gather_nd, cfg_n(src.len());
            input, &mut out, &n, &rank_i, &s[0], &s[1], &s[2], &s[3], &s[4], &s[5], &t[0], &t[1], &t[2], &t[3], &t[4], &t[5])
        .map_err(err)?;
        cur = Some(out);
    }
    Ok(cur.expect("permute_plan is never empty"))
}

#[cfg(test)]
mod permute_plan_tests {
    use super::{host, permute_plan};

    /// Run the plan on the host twin of the kernel, step by step.
    fn run_plan(src: &[f32], in_shape: &[usize], perm: &[usize]) -> Vec<f32> {
        let mut cur = src.to_vec();
        for step in permute_plan(in_shape, perm) {
            assert!(step.in_shape.len() <= 6, "step rank: {step:?}");
            assert_eq!(step.in_shape.iter().product::<usize>(), src.len());
            cur = host::permute(&cur, &step.in_shape, &step.perm);
        }
        cur
    }

    fn check(in_shape: &[usize], perm: &[usize]) {
        let n: usize = in_shape.iter().product();
        let src: Vec<f32> = (0..n).map(|i| i as f32).collect();
        assert_eq!(
            run_plan(&src, in_shape, perm),
            host::permute(&src, in_shape, perm),
            "shape {in_shape:?} perm {perm:?}"
        );
    }

    #[test]
    fn matrixgame3_patch_fold_is_one_collapsed_gather() {
        // The exact GKE failure: rank 7, refused as a host fallback.
        let shape = [1, 48, 15, 22, 2, 40, 2];
        let perm = [0, 2, 3, 5, 1, 4, 6];
        let plan = permute_plan(&shape, &perm);
        assert_eq!(plan.len(), 1, "{plan:?}");
        assert_eq!(plan[0].in_shape, vec![48, 330, 2, 40, 2]);
        assert_eq!(plan[0].perm, vec![1, 3, 0, 2, 4]);
        assert_eq!(plan[0].out_shape(), vec![330, 40, 48, 2, 2]);
        check(&shape, &perm);
    }

    #[test]
    fn matrixgame3_unpatchify_is_one_collapsed_gather() {
        // mg3 head: [1, t, th, tw, c, ph, pw] -> [1, c, t, h, w] pre-reshape.
        check(&[1, 17, 22, 40, 48, 2, 2], &[0, 4, 1, 2, 5, 3, 6]);
        assert_eq!(
            permute_plan(&[1, 17, 22, 40, 48, 2, 2], &[0, 4, 1, 2, 5, 3, 6]).len(),
            1
        );
    }

    #[test]
    fn arbitrary_rank_via_adjacent_swaps() {
        // Nothing collapses: reverse perms at rank 7..=9, a rank-8
        // interleave (LTX-2 upsample geometry), identity at rank 8.
        check(&[2, 3, 2, 3, 2, 3, 2], &[6, 5, 4, 3, 2, 1, 0]);
        check(&[2, 2, 3, 2, 2, 3, 2, 2], &[7, 6, 5, 4, 3, 2, 1, 0]);
        check(&[2, 3, 2, 2, 3, 2, 2, 3, 2], &[8, 7, 6, 5, 4, 3, 2, 1, 0]);
        check(&[1, 3, 4, 5, 6, 2, 2, 2], &[0, 1, 5, 2, 6, 3, 7, 4]);
        check(&[2, 3, 2, 3, 2, 3, 2, 3], &[0, 1, 2, 3, 4, 5, 6, 7]);
        // Singletons sprinkled through a high-rank permute.
        check(&[1, 2, 1, 3, 1, 2, 3, 1, 2], &[8, 0, 6, 2, 4, 1, 7, 3, 5]);
        // Degenerate: scalar and all-singleton.
        check(&[], &[]);
        check(&[1, 1, 1], &[2, 0, 1]);
    }
}

/// Contiguous block copy: for each outer index copy `len` floats with strides.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn block_copy_device(
    input: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    outer: usize,
    len: usize,
    in_stride: usize,
    out_stride: usize,
    in_offset: usize,
    out_offset: usize,
) -> Result<()> {
    if outer == 0 || len == 0 {
        return Ok(());
    }
    check(
        "block_copy",
        (outer - 1) * in_stride + in_offset + len <= input.len()
            && (outer - 1) * out_stride + out_offset + len <= out.len(),
    )?;
    let total = checked_numel("block_copy", &[outer, len]).map_err(err)?;
    checked_flat_launch(
        "block_copy",
        &format!("outer={outer} len={len} in_stride={in_stride} out_stride={out_stride}"),
        total,
    )
    .map_err(err)?;
    let dev = ctx()?;
    let a = [
        outer as i64,
        len as i64,
        in_stride as i64,
        out_stride as i64,
        in_offset as i64,
        out_offset as i64,
    ];
    launch!(dev.stream, &dev.kernels.block_copy, cfg_n(total); input, out, &a[0], &a[1], &a[2], &a[3], &a[4], &a[5])
        .map_err(err)
}

/// Nearest integer upsample of `[nc, h, w]` planes by `(fy, fx)`.
#[cfg(feature = "cuda")]
pub fn upsample_nearest_device(
    src: &CudaSlice<f32>,
    nc: usize,
    h: usize,
    w: usize,
    fy: usize,
    fx: usize,
) -> Result<CudaSlice<f32>> {
    check("upsample_nearest", src.len() == nc * h * w)?;
    let dev = ctx()?;
    let n = nc * h * fy * w * fx;
    let a = [n as i64, h as i64, w as i64, fy as i64, fx as i64];
    let mut out = alloc(n)?;
    launch!(dev.stream, &dev.kernels.upsample_nearest, cfg_n(n); src, &mut out, &a[0], &a[1], &a[2], &a[3], &a[4])
        .map_err(err)?;
    Ok(out)
}

/// Channel-axis RMS for `[n, c, spatial]`.
#[cfg(feature = "cuda")]
pub fn rms_norm_channels_device(
    x: &CudaSlice<f32>,
    gamma: &CudaSlice<f32>,
    n: usize,
    c: usize,
    spatial: usize,
    eps: f32,
    silu: bool,
) -> Result<CudaSlice<f32>> {
    check(
        "rms_norm_channels",
        gamma.len() == c && x.len() == n * c * spatial,
    )?;
    let dev = ctx()?;
    let a = [n as i64, c as i64, spatial as i64];
    let mut out = alloc(x.len())?;
    let act = i32::from(silu);
    launch!(dev.stream, &dev.kernels.rms_norm_channels, cfg_n(n * spatial); x, gamma, &mut out, &a[0], &a[1], &a[2], &eps, &act)
        .map_err(err)?;
    Ok(out)
}

#[cfg(feature = "cuda")]
pub fn index_select_rows_device(
    table: &CudaSlice<f32>,
    d: usize,
    indices: &[u32],
) -> Result<CudaSlice<f32>> {
    check("index_select_rows", d > 0 && table.len() % d == 0)?;
    let idx = upload_row_indices(indices)?;
    index_select_rows_idx_device(table, d, &idx)
}

/// Upload row indices once for [`index_select_rows_idx_device`].
#[cfg(feature = "cuda")]
pub fn upload_row_indices(indices: &[u32]) -> Result<CudaSlice<u32>> {
    let dev = ctx()?;
    let idx = dev.stream.memcpy_stod(indices).map_err(err)?;
    super::stats::record_h2d(indices.len());
    Ok(idx)
}

/// `out[r, :] = table[idx[r], :]` with a resident index buffer (no upload).
#[cfg(feature = "cuda")]
pub fn index_select_rows_idx_device(
    table: &CudaSlice<f32>,
    d: usize,
    idx: &CudaSlice<u32>,
) -> Result<CudaSlice<f32>> {
    check("index_select_rows", d > 0 && table.len().is_multiple_of(d))?;
    let dev = ctx()?;
    let n = idx.len() * d;
    let (n_i, d_i) = (n as i64, d as i64);
    let mut out = alloc(n)?;
    launch!(dev.stream, &dev.kernels.index_select_rows, cfg_n(n); table, idx, &mut out, &n_i, &d_i)
        .map_err(err)?;
    Ok(out)
}

/// `(sum |a - b|, sum |b|)` accumulated in f64 on the device; only the two
/// scalars come back (TeaCache relative L1).
#[cfg(feature = "cuda")]
pub fn abs_diff_sums_device(a: &CudaSlice<f32>, b: &CudaSlice<f32>) -> Result<(f64, f64)> {
    check("abs_diff_sum", a.len() == b.len())?;
    let dev = ctx()?;
    let n = a.len() as i64;
    let threads = 256u32;
    let blocks = a.len().div_ceil(threads as usize).clamp(1, 1024) as u32;
    // One (diff, prev) pair per block, added here in block order: no
    // atomics, so the TeaCache distance is the same bits in every run.
    let mut out = dev
        .stream
        .alloc_zeros::<f64>(2 * blocks as usize)
        .map_err(err)?;
    let cfg = LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 2 * threads * 8,
    };
    launch!(dev.stream, &dev.kernels.abs_diff_sum, cfg; a, b, &mut out, &n).map_err(err)?;
    let host = dev.stream.memcpy_dtov(&out).map_err(err)?;
    super::stats::record_d2h(2 * blocks as usize);
    Ok(sum_pairs_in_order(&host))
}

/// `(Σ pair.0, Σ pair.1)` over `[x0, y0, x1, y1, …]`, left to right: the
/// fixed-order second pass of the per-block reductions above.
pub fn sum_pairs_in_order(pairs: &[f64]) -> (f64, f64) {
    pairs
        .as_chunks::<2>()
        .0
        .iter()
        .fold((0.0, 0.0), |(x, y), p| (x + p[0], y + p[1]))
}

// ---- Video Sparse Attention -------------------------------------------------

/// Device-side tiling geometry, uploaded once per latent grid and reused by
/// every VSA layer and step.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct VsaPlanDev {
    pub slot_src: CudaSlice<i32>,
    pub block_sizes: CudaSlice<i32>,
    pub num_tiles: usize,
    pub tile_elems: usize,
}

#[cfg(feature = "cuda")]
pub fn vsa_plan_upload(
    slot_src: &[i32],
    block_sizes: &[u32],
    tile_elems: usize,
) -> Result<VsaPlanDev> {
    let dev = ctx()?;
    let sizes: Vec<i32> = block_sizes.iter().map(|&n| n as i32).collect();
    let out = VsaPlanDev {
        slot_src: dev.stream.memcpy_stod(slot_src).map_err(err)?,
        block_sizes: dev.stream.memcpy_stod(&sizes).map_err(err)?,
        num_tiles: block_sizes.len(),
        tile_elems,
    };
    super::stats::record_h2d(slot_src.len() + sizes.len());
    Ok(out)
}

/// Per-tile means of a token-indexed `[bh, seq, dim]` tensor.
#[cfg(feature = "cuda")]
pub fn vsa_tile_mean_device(
    x: &CudaSlice<f32>,
    plan: &VsaPlanDev,
    bh: usize,
    seq: usize,
    dim: usize,
) -> Result<CudaSlice<f32>> {
    vsa_tile_mean_round_device(x, plan, bh, seq, dim, false)
}

/// [`vsa_tile_mean_device`]; `round16` pools each value rounded to bf16
/// first, as H3's upstream pools its bf16 q/k/v.
#[cfg(feature = "cuda")]
pub fn vsa_tile_mean_round_device(
    x: &CudaSlice<f32>,
    plan: &VsaPlanDev,
    bh: usize,
    seq: usize,
    dim: usize,
    round16: bool,
) -> Result<CudaSlice<f32>> {
    check("vsa_tile_mean", x.len() == bh * seq * dim && dim > 0)?;
    let dev = ctx()?;
    let mut out = alloc(bh * plan.num_tiles * dim)?;
    let cfg = LaunchConfig {
        grid_dim: (plan.num_tiles as u32, bh as u32, 1),
        block_dim: (dim.min(256) as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let (seq_i, dim_i) = (seq as i64, dim as i32);
    let (nt, te, r16) = (
        plan.num_tiles as i32,
        plan.tile_elems as i32,
        i32::from(round16),
    );
    launch!(dev.stream, &dev.kernels.vsa_tile_mean, cfg;
        x, &plan.slot_src, &plan.block_sizes, &mut out, &seq_i, &dim_i, &nt, &te, &r16)
    .map_err(err)?;
    Ok(out)
}

/// Top-k column indices per score row, `[rows, k]`.
#[cfg(feature = "cuda")]
pub fn vsa_topk_device(
    scores: &CudaSlice<f32>,
    rows: usize,
    n: usize,
    k: usize,
) -> Result<CudaSlice<u32>> {
    check(
        "vsa_topk",
        n > 0 && k > 0 && k <= n && scores.len() == rows * n,
    )?;
    let dev = ctx()?;
    let mut out = unsafe { dev.stream.alloc::<u32>((rows * k).max(1)) }.map_err(err)?;
    const THREADS: u32 = 256;
    // vsa_topk2 (radix select, row in shared memory, parallel ordered
    // compaction): the same indices in the same order.
    // FASTVIDEO_VSA_TOPK=v1 keeps the bisection kernel.
    if n <= 4096 && crate::rt::envflag::string_flag("FASTVIDEO_VSA_TOPK", "v2") != "v1" {
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let (rows_i, n_i, k_i) = (rows as i32, n as i32, k as i32);
        launch!(dev.stream, &dev.kernels.vsa_topk2, cfg; scores, &mut out, &rows_i, &n_i, &k_i)
            .map_err(err)?;
        return Ok(out);
    }
    let cfg = LaunchConfig {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: THREADS * std::mem::size_of::<i32>() as u32,
    };
    let (rows_i, n_i, k_i) = (rows as i32, n as i32, k as i32);
    launch!(dev.stream, &dev.kernels.vsa_topk, cfg; scores, &mut out, &rows_i, &n_i, &k_i)
        .map_err(err)?;
    Ok(out)
}

/// Gather the selected tiles' K/V rows into `[bh, group, topk*tile, dim]` bf16.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn vsa_gather_kv_device(
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    selected: &CudaSlice<u32>,
    plan: &VsaPlanDev,
    bh: usize,
    group: usize,
    seq: usize,
    dim: usize,
    topk: usize,
    q_base: usize,
) -> Result<(CudaSlice<half::bf16>, CudaSlice<half::bf16>)> {
    let dev = ctx()?;
    let len = topk * plan.tile_elems;
    let n = bh * group * len * dim;
    let mut kg = unsafe { dev.stream.alloc::<half::bf16>(n.max(1)) }.map_err(err)?;
    let mut vg = unsafe { dev.stream.alloc::<half::bf16>(n.max(1)) }.map_err(err)?;
    // One thread row per gathered slot; x covers dim.
    let rows_per_block = (256 / dim.min(128)).max(1);
    let cfg = LaunchConfig {
        grid_dim: (len.div_ceil(rows_per_block) as u32, group as u32, bh as u32),
        block_dim: (dim.min(128) as u32, rows_per_block as u32, 1),
        shared_mem_bytes: 0,
    };
    let (seq_i, dim_i) = (seq as i64, dim as i32);
    let (tk, te, qb, nt) = (
        topk as i32,
        plan.tile_elems as i32,
        q_base as i32,
        plan.num_tiles as i32,
    );
    launch!(dev.stream, &dev.kernels.vsa_gather_kv, cfg;
        k, v, selected, &plan.slot_src, &mut kg, &mut vg, &seq_i, &dim_i, &tk, &te, &qb, &nt)
    .map_err(err)?;
    Ok((kg, vg))
}

/// Gather a group of query tiles into `[bh, group, tile, dim]` bf16, in padded
/// slot order. Padding slots are zero; `vsa_combine` drops their outputs.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn vsa_gather_q_device(
    q: &CudaSlice<f32>,
    plan: &VsaPlanDev,
    bh: usize,
    group: usize,
    q_base: usize,
    seq: usize,
    dim: usize,
) -> Result<CudaSlice<half::bf16>> {
    let dev = ctx()?;
    let n = bh * group * plan.tile_elems * dim;
    let mut out = unsafe { dev.stream.alloc::<half::bf16>(n.max(1)) }.map_err(err)?;
    let rows_per_block = (256 / dim.min(128)).max(1);
    let cfg = LaunchConfig {
        grid_dim: (
            plan.tile_elems.div_ceil(rows_per_block) as u32,
            group as u32,
            bh as u32,
        ),
        block_dim: (dim.min(128) as u32, rows_per_block as u32, 1),
        shared_mem_bytes: 0,
    };
    let (seq_i, dim_i) = (seq as i64, dim as i32);
    let (te, qb) = (plan.tile_elems as i32, q_base as i32);
    launch!(dev.stream, &dev.kernels.vsa_gather_q, cfg;
        q, &plan.slot_src, &mut out, &seq_i, &dim_i, &te, &qb)
    .map_err(err)?;
    Ok(out)
}

/// `-inf` the score columns that fall on tile padding.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn vsa_mask_pad_device(
    scores: &mut CudaSlice<f32>,
    selected: &CudaSlice<u32>,
    plan: &VsaPlanDev,
    bh: usize,
    group: usize,
    rows_per_tile: usize,
    topk: usize,
    q_base: usize,
) -> Result<()> {
    let dev = ctx()?;
    let len = topk * plan.tile_elems;
    const THREADS: u32 = 128;
    let cfg = LaunchConfig {
        grid_dim: (
            len.div_ceil(THREADS as usize) as u32,
            group as u32,
            bh as u32,
        ),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let (rpt, tk, te) = (rows_per_tile as i32, topk as i32, plan.tile_elems as i32);
    let (qb, nt) = (q_base as i32, plan.num_tiles as i32);
    launch!(dev.stream, &dev.kernels.vsa_mask_pad, cfg;
        scores, selected, &plan.block_sizes, &rpt, &tk, &te, &qb, &nt)
    .map_err(err)?;
    Ok(())
}

/// Fused block-sparse attention over every query tile at once. Writes the fine
/// stage's output in padded slot order, `[bh, num_tiles, tile, dim]`, for
/// [`vsa_combine_device`] to scatter.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn vsa_fused_attn_device(
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    selected: &CudaSlice<u32>,
    plan: &VsaPlanDev,
    bh: usize,
    seq: usize,
    dim: usize,
    topk: usize,
    scale: f32,
) -> Result<CudaSlice<f32>> {
    const THREADS: u32 = 256;
    const HALF: usize = 32;
    // The kernel splits dim across 32 lanes with at most four each.
    check(
        "vsa_fused_attn dim",
        dim % 32 == 0 && dim / 32 <= 4 && dim > 0,
    )?;
    let dev = ctx()?;
    let nb = plan.num_tiles;
    let mut out = alloc(bh * nb * plan.tile_elems * dim)?;
    // Q tile + one K/V half tile in bf16, plus the probability tile in f32.
    let shared = (plan.tile_elems + 2 * HALF) * dim * 2 + plan.tile_elems * HALF * 4;
    let cfg = LaunchConfig {
        grid_dim: (nb as u32, bh as u32, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: shared as u32,
    };
    let (seq_i, dim_i) = (seq as i64, dim as i32);
    let (tk, nt) = (topk as i32, nb as i32);
    launch!(dev.stream, &dev.kernels.vsa_fused_attn, cfg;
        q, k, v, selected, &plan.slot_src, &plan.block_sizes, &mut out, &seq_i, &dim_i, &tk, &nt, &scale)
    .map_err(err)?;
    Ok(out)
}

/// The reference's `tile()`: one f32 `[bh, seq, dim]` tensor into
/// tile-contiguous bf16 `[bh, padded, dim]`, padding slots zeroed.
#[cfg(feature = "cuda")]
pub fn vsa_tile_qkv_device(
    x: &CudaSlice<f32>,
    plan: &VsaPlanDev,
    bh: usize,
    seq: usize,
    dim: usize,
) -> Result<CudaSlice<half::bf16>> {
    let dev = ctx()?;
    let padded = plan.num_tiles * plan.tile_elems;
    let total = bh * padded * dim;
    let mut out = unsafe { dev.stream.alloc::<half::bf16>(total.max(1)) }.map_err(err)?;
    let mut cfg = cfg_n(padded * dim);
    cfg.grid_dim.2 = bh as u32; // one z-slice per head; grid.x covers padded x dim
    let (seq_i, padded_i, dim_i) = (seq as i64, padded as i64, dim as i32);
    launch!(dev.stream, &dev.kernels.vsa_tile_qkv, cfg; x, &plan.slot_src, &mut out, &seq_i, &padded_i, &dim_i)
        .map_err(err)?;
    Ok(out)
}

/// Fine stage on tensor cores: tile Q/K/V once, then one CUDA block per query
/// tile streams its top-k key tiles through `mma.sync` with an online softmax
/// — the structure every reference block-sparse kernel uses. Output is f32 in
/// tile-slot order, the same contract as [`vsa_fused_attn_device`].
///
/// `q_base` / `q_tiles` restrict the grid to a slice of query tiles. H3 uses
/// this to skip prefix tiles that `vsa_h3_4_prefix_dense` overwrites. The
/// skipped slots stay zero so [`vsa_combine_device`] can still walk every tile.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn vsa_mma_attn_device(
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    selected: &CudaSlice<u32>,
    plan: &VsaPlanDev,
    bh: usize,
    seq: usize,
    dim: usize,
    topk: usize,
    scale: f32,
) -> Result<CudaSlice<f32>> {
    vsa_mma_attn_range_device(
        q,
        k,
        v,
        selected,
        plan,
        bh,
        seq,
        dim,
        topk,
        scale,
        0,
        plan.num_tiles,
    )
}

/// Like [`vsa_mma_attn_device`], but only query tiles `[q_base, q_base + q_tiles)`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn vsa_mma_attn_range_device(
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    selected: &CudaSlice<u32>,
    plan: &VsaPlanDev,
    bh: usize,
    seq: usize,
    dim: usize,
    topk: usize,
    scale: f32,
    q_base: usize,
    q_tiles: usize,
) -> Result<CudaSlice<f32>> {
    use crate::rt::stats::phase;
    let (qt, kt, vt) = phase("vsa_mma_tile", || {
        Ok::<_, TensorError>((
            vsa_tile_qkv_device(q, plan, bh, seq, dim)?,
            vsa_tile_qkv_device(k, plan, bh, seq, dim)?,
            vsa_tile_qkv_device(v, plan, bh, seq, dim)?,
        ))
    })?;
    vsa_mma_attn_tiled_device(
        &qt, &kt, &vt, selected, plan, bh, dim, topk, scale, q_base, q_tiles,
    )
}

/// [`vsa_tile_qkv_device`] on a bf16 `[bh, seq, dim]` tensor: the same bits
/// (the f32 kernel rounds to bf16, which bf16 input already is), 16 B per thread.
#[cfg(feature = "cuda")]
pub fn vsa_tile_qkv_bf16_device(
    x: &CudaSlice<half::bf16>,
    plan: &VsaPlanDev,
    bh: usize,
    seq: usize,
    dim: usize,
) -> Result<CudaSlice<half::bf16>> {
    check(
        "vsa_tile_qkv_b16 dim",
        dim % 8 == 0 && x.len() >= bh * seq * dim,
    )?;
    let dev = ctx()?;
    let padded = plan.num_tiles * plan.tile_elems;
    let total = bh * padded * dim;
    let mut out = unsafe { dev.stream.alloc::<half::bf16>(total.max(1)) }.map_err(err)?;
    let mut cfg = cfg_n(padded * dim / 8);
    cfg.grid_dim.2 = bh as u32;
    let (seq_i, padded_i, dim_i) = (seq as i64, padded as i64, dim as i32);
    launch!(dev.stream, &dev.kernels.vsa_tile_qkv_b16, cfg; x, &plan.slot_src, &mut out, &seq_i, &padded_i, &dim_i)
        .map_err(err)?;
    Ok(out)
}

/// [`vsa_tile_mean_round_device`] (`round16`) on a bf16 tensor: same bits.
#[cfg(feature = "cuda")]
pub fn vsa_tile_mean_bf16_device(
    x: &CudaSlice<half::bf16>,
    plan: &VsaPlanDev,
    bh: usize,
    seq: usize,
    dim: usize,
) -> Result<CudaSlice<f32>> {
    check("vsa_tile_mean_b16", x.len() >= bh * seq * dim && dim > 0)?;
    let dev = ctx()?;
    let mut out = alloc(bh * plan.num_tiles * dim)?;
    let cfg = LaunchConfig {
        grid_dim: (plan.num_tiles as u32, bh as u32, 1),
        block_dim: (dim.min(256) as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let (seq_i, dim_i) = (seq as i64, dim as i32);
    let (nt, te) = (plan.num_tiles as i32, plan.tile_elems as i32);
    launch!(dev.stream, &dev.kernels.vsa_tile_mean_b16, cfg;
        x, &plan.slot_src, &plan.block_sizes, &mut out, &seq_i, &dim_i, &nt, &te)
    .map_err(err)?;
    Ok(out)
}

/// [`vsa_combine_round_device`] (`round16`) with a bf16 gate: same bits.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn vsa_combine_gate16_device(
    sparse: &CudaSlice<f32>,
    coarse: &CudaSlice<f32>,
    gate: Option<&CudaSlice<half::bf16>>,
    plan: &VsaPlanDev,
    out: &mut CudaSlice<f32>,
    bh: usize,
    group: usize,
    q_base: usize,
    seq: usize,
    dim: usize,
) -> Result<()> {
    let dev = ctx()?;
    let rows_per_block = (256 / dim.min(128)).max(1);
    let cfg = LaunchConfig {
        grid_dim: (
            plan.tile_elems.div_ceil(rows_per_block) as u32,
            group as u32,
            bh as u32,
        ),
        block_dim: (dim.min(128) as u32, rows_per_block as u32, 1),
        shared_mem_bytes: 0,
    };
    let (seq_i, dim_i) = (seq as i64, dim as i32);
    let (te, qb, nt) = (plan.tile_elems as i32, q_base as i32, plan.num_tiles as i32);
    let placeholder;
    let gate_ref = match gate {
        Some(g) => g,
        None => {
            placeholder = unsafe { dev.stream.alloc::<half::bf16>(1) }.map_err(err)?;
            &placeholder
        }
    };
    let has_gate = i32::from(gate.is_some());
    launch!(dev.stream, &dev.kernels.vsa_combine_g16, cfg;
        sparse, coarse, gate_ref, &plan.slot_src, out, &seq_i, &dim_i, &te, &qb, &nt, &has_gate)
    .map_err(err)?;
    Ok(())
}

/// The fine stage of [`vsa_mma_attn_range_device`] on Q/K/V already tiled
/// (`[bh, num_tiles * 64, 128]` bf16, [`vsa_tile_qkv_device`] layout).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn vsa_mma_attn_tiled_device(
    qt: &CudaSlice<half::bf16>,
    kt: &CudaSlice<half::bf16>,
    vt: &CudaSlice<half::bf16>,
    selected: &CudaSlice<u32>,
    plan: &VsaPlanDev,
    bh: usize,
    dim: usize,
    topk: usize,
    scale: f32,
    q_base: usize,
    q_tiles: usize,
) -> Result<CudaSlice<f32>> {
    const THREADS: u32 = 128;
    const TILE: usize = 64;
    const DIM: usize = 128;
    // Fragment maps and the swizzle are written for Wan's geometry.
    check(
        "vsa_mma_attn geometry",
        dim == DIM && plan.tile_elems == TILE,
    )?;
    let dev = ctx()?;
    check("vsa_mma_attn needs sm80+", dev.sm_major >= 8)?;
    let nb = plan.num_tiles;
    let q_tiles = q_tiles.min(nb.saturating_sub(q_base));
    check(
        "vsa_mma_attn q range",
        q_tiles > 0 && q_base + q_tiles <= nb,
    )?;
    let padded = nb * TILE;

    // K[2] + V[2] tiles of 64x128 bf16: 64 KiB, plus two mbarriers on the TMA
    // path. Past the 48 KiB default, so the function has to opt in.
    let shared_mma = (4 * TILE * DIM * 2) as u32;
    let shared_tma = shared_mma + 32;
    opt_in_dynamic_shared(&dev.kernels.vsa_mma_attn, shared_mma)?;

    // Zero-fill so skipped prefix tiles stay a defined 0 for combine.
    let mut out = if q_base == 0 && q_tiles == nb {
        alloc(bh * padded * dim)?
    } else {
        fill_device(bh * padded * dim, 0.0)?
    };
    // 9.0 / 10.0: the datacenter KV-tile-list kernel (attn_dc.cu, WP-D);
    // `FASTVIDEO_VSA_KERNEL=tma2` (or mma / tma) keeps the mma.sync kernels.
    if crate::rt::attn_dc::vsa_enabled()
        && crate::rt::attn_dc::vsa_fine(
            qt,
            kt,
            vt,
            selected,
            plan,
            bh,
            topk,
            scale,
            q_base,
            q_tiles,
            crate::rt::attn_dc::VsaEpilogue::Sparse(&mut out),
        )?
    {
        log_vsa_dc_once();
        return Ok(out);
    }
    let (nt, tk, qb) = (nb as i32, topk as i32, q_base as i32);
    let scale_log2 = scale * std::f32::consts::LOG2_E;
    let want_tma = tma_requested(dev.sm_major);
    if want_tma {
        match encode_qkv_panels(qt, kt, vt, bh, padded) {
            Ok(maps) => {
                // The ring kernel keeps three 16 KB slots (48 KB + three
                // mbarriers): two CTAs per SM where the two-stage one fits one.
                let ring = vsa_ring_requested();
                let (func, shared) = if ring {
                    (
                        &dev.kernels.vsa_mma_attn_tma2,
                        (3 * TILE * DIM * 2 + 32) as u32,
                    )
                } else {
                    (&dev.kernels.vsa_mma_attn_tma, shared_tma)
                };
                opt_in_dynamic_shared(func, shared)?;
                static LOGGED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                crate::rt::log::info_once(
                    &LOGGED,
                    format_args!(
                        "vsa fine kernel: {} (sm{}, 128B swizzle)",
                        if ring { "Tma ring (3 slots)" } else { "Tma" },
                        dev.sm_major
                    ),
                );
                let cfg = LaunchConfig {
                    grid_dim: (q_tiles as u32, bh as u32, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: shared,
                };
                launch!(dev.stream, func, cfg;
                    &maps.tq0, &maps.tq1, &maps.tk0, &maps.tk1, &maps.tv0, &maps.tv1,
                    selected, &plan.block_sizes, &mut out, &nt, &tk, &scale_log2, &qb)
                .map_err(err)?;
                return Ok(out);
            }
            Err(e) => {
                static LOGGED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                crate::rt::log::info_once(
                    &LOGGED,
                    format_args!("vsa TMA encode failed, using cp.async: {e}"),
                );
            }
        }
    }
    let cfg = LaunchConfig {
        grid_dim: (q_tiles as u32, bh as u32, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: shared_mma,
    };
    launch!(dev.stream, &dev.kernels.vsa_mma_attn, cfg;
        qt, kt, vt, selected, &plan.block_sizes, &mut out, &nt, &tk, &scale_log2, &qb)
    .map_err(err)?;
    Ok(out)
}

/// One log line naming the datacenter VSA kernel (the `vsa fine kernel`
/// line the mma.sync path prints).
#[cfg(feature = "cuda")]
pub(crate) fn log_vsa_dc_once() {
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if let Some(k) = crate::rt::attn_dc::vsa() {
        crate::rt::log::info_once(
            &LOGGED,
            format_args!(
                "vsa fine kernel: dc KV-tile-list (sm{}, {}, {})",
                k.sm,
                if k.sm == 90 { "wgmma" } else { "tcgen05" },
                k.origin
            ),
        );
    }
}

#[cfg(feature = "cuda")]
fn tma_requested(sm_major: i32) -> bool {
    use crate::rt::envflag::string_flag;
    if string_flag("FASTVIDEO_VSA_TMA", "1") == "0" {
        return false;
    }
    let pick = fastvideo_models::techniques::kernels::choice(
        fastvideo_models::techniques::kernels::KernelOp::VsaAttention,
    );
    if pick == "mma" {
        return false; // explicit Ampere path for A/B
    }
    if pick == "tma" || pick == "tma2" {
        return sm_major >= 9;
    }
    sm_major >= 9
}

/// On the TMA path: `FASTVIDEO_VSA_KERNEL=tma2` takes the three-slot ring
/// kernel (`vsa_mma_attn_tma2`), `tma` the two-stage one; `auto` takes
/// [`vsa_ring_default`].
#[cfg(feature = "cuda")]
fn vsa_ring_requested() -> bool {
    match fastvideo_models::techniques::kernels::choice(
        fastvideo_models::techniques::kernels::KernelOp::VsaAttention,
    )
    .as_str()
    {
        "tma2" => true,
        "tma" => false,
        _ => vsa_ring_default(),
    }
}

/// Whether `auto` picks the three-slot ring VSA kernel: yes. It is
/// bit-identical to the two-stage kernel and 1.24x faster on RTX PRO 6000 at
/// the H3 768p grid (`attn_bench`). `FASTVIDEO_VSA_KERNEL=tma` restores it.
pub fn vsa_ring_default() -> bool {
    true
}

#[cfg(feature = "cuda")]
pub(crate) fn opt_in_dynamic_shared(
    func: &cudarc::driver::CudaFunction,
    shared: u32,
) -> Result<()> {
    use cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES;
    // Once per function per process. Two kernels, two Once locks.
    // set_attribute is idempotent; a failed first call is the one we surface.
    if let Err(e) = func.set_attribute(
        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        shared as i32,
    ) {
        return Err(TensorError::Message(format!(
            "vsa_mma_attn: dynamic shared opt-in failed: {e}"
        )));
    }
    Ok(())
}

/// 128-byte-aligned tensormap, passed by value (DeviceRepr) as a kernel arg.
#[cfg(feature = "cuda")]
#[repr(C, align(128))]
#[derive(Clone, Copy)]
pub(crate) struct FvTensorMap {
    opaque: [u64; 16],
}

#[cfg(feature = "cuda")]
unsafe impl cudarc::driver::DeviceRepr for FvTensorMap {}

#[cfg(feature = "cuda")]
struct QkvMaps {
    tq0: FvTensorMap,
    tq1: FvTensorMap,
    tk0: FvTensorMap,
    tk1: FvTensorMap,
    tv0: FvTensorMap,
    tv1: FvTensorMap,
}

#[cfg(feature = "cuda")]
fn encode_qkv_panels(
    q: &CudaSlice<half::bf16>,
    k: &CudaSlice<half::bf16>,
    v: &CudaSlice<half::bf16>,
    bh: usize,
    padded: usize,
) -> Result<QkvMaps> {
    use cudarc::driver::DevicePtr;
    let dev = ctx()?;
    let rows = (bh * padded) as u64;
    let (qp, _gq) = q.device_ptr(&dev.stream);
    let (kp, _gk) = k.device_ptr(&dev.stream);
    let (vp, _gv) = v.device_ptr(&dev.stream);
    Ok(QkvMaps {
        tq0: encode_bf16_panel(qp, rows, 0)?,
        tq1: encode_bf16_panel(qp, rows, 64)?,
        tk0: encode_bf16_panel(kp, rows, 0)?,
        tk1: encode_bf16_panel(kp, rows, 64)?,
        tv0: encode_bf16_panel(vp, rows, 0)?,
        tv1: encode_bf16_panel(vp, rows, 64)?,
    })
}

#[cfg(feature = "cuda")]
fn encode_bf16_panel(
    ptr: cudarc::driver::sys::CUdeviceptr,
    rows: u64,
    col0: u64,
) -> Result<FvTensorMap> {
    use cudarc::driver::sys::{
        self, CUtensorMapDataType, CUtensorMapFloatOOBfill, CUtensorMapInterleave,
        CUtensorMapL2promotion, CUtensorMapSwizzle,
    };
    check("tma panel rows", rows >= 64)?;
    let mut raw = std::mem::MaybeUninit::<sys::CUtensorMap>::zeroed();
    let addr = (ptr as u64 + col0 * 2) as *mut std::ffi::c_void;
    let global_dim = [64u64, rows];
    let global_strides = [256u64];
    let box_dim = [64u32, 64u32];
    let elem_strides = [1u32, 1u32];
    let st = unsafe {
        sys::cuTensorMapEncodeTiled(
            raw.as_mut_ptr(),
            CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
            2,
            addr,
            global_dim.as_ptr(),
            global_strides.as_ptr(),
            box_dim.as_ptr(),
            elem_strides.as_ptr(),
            CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
            CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
            CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    };
    if st != sys::CUresult::CUDA_SUCCESS {
        return Err(TensorError::Message(format!(
            "cuTensorMapEncodeTiled col{col0}: {st:?}"
        )));
    }
    let map = unsafe { raw.assume_init() };
    debug_assert_eq!(
        std::mem::size_of_val(&map),
        std::mem::size_of::<FvTensorMap>()
    );
    Ok(unsafe { std::mem::transmute_copy(&map) })
}

/// Scatter `coarse * gate + sparse` back into token order.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn vsa_combine_device(
    sparse: &CudaSlice<f32>,
    coarse: &CudaSlice<f32>,
    gate: Option<&CudaSlice<f32>>,
    plan: &VsaPlanDev,
    out: &mut CudaSlice<f32>,
    bh: usize,
    group: usize,
    q_base: usize,
    seq: usize,
    dim: usize,
) -> Result<()> {
    vsa_combine_round_device(
        sparse, coarse, gate, plan, out, bh, group, q_base, seq, dim, false,
    )
}

/// An uninitialised `u32` device buffer.
#[cfg(feature = "cuda")]
pub fn alloc_u32(n: usize) -> Result<CudaSlice<u32>> {
    let dev = ctx()?;
    unsafe { dev.stream.alloc::<u32>(n.max(1)) }.map_err(err)
}

/// VSA-H3's general plan: write `k` logical key tiles of every logical
/// query row into the physical (64-slot) selection lists, at logical column
/// `col_off` of `out_cols / ratio`. Logical tile `t` is physical tiles
/// `ratio * t .. ratio * t + ratio`; each logical query row fills its
/// `ratio` physical rows alike (upstream's tile-128 fallback). `sel`
/// `[rows_logical, k]` holds the tiles; `None` writes `base .. base + k`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn vsa_h3_expand(
    sel: Option<&CudaSlice<u32>>,
    out: &mut CudaSlice<u32>,
    rows_logical: usize,
    k: usize,
    base: usize,
    col_off: usize,
    out_cols: usize,
    ratio: usize,
) -> Result<()> {
    check(
        "vsa_h3_expand",
        ratio > 0
            && (col_off + k) * ratio <= out_cols
            && out.len() >= rows_logical * ratio * out_cols
            && sel.is_none_or(|s| s.len() >= rows_logical * k),
    )?;
    let total = rows_logical * ratio * k * ratio;
    if total == 0 {
        return Ok(());
    }
    let dev = ctx()?;
    let placeholder;
    let (sel_ref, has_sel) = match sel {
        Some(s) => (s, 1i32),
        None => {
            placeholder = alloc_u32(1)?;
            (&placeholder, 0i32)
        }
    };
    let (total_i, k_i, base_i, col_i, cols_i, r_i) = (
        total as i64,
        k as i32,
        base as i32,
        col_off as i32,
        out_cols as i32,
        ratio as i32,
    );
    launch!(dev.stream, &dev.kernels.vsa_h3_expand_sel, cfg_n(total);
        sel_ref, &has_sel, out, &total_i, &k_i, &base_i, &col_i, &cols_i, &r_i)
    .map_err(err)?;
    Ok(())
}

/// [`vsa_h3_expand`] of a top-k result (`Some`) or of `0 .. k` (`None`).
#[cfg(feature = "cuda")]
pub fn vsa_h3_expand_sel_device(
    sel: Option<&CudaSlice<u32>>,
    out: &mut CudaSlice<u32>,
    rows_logical: usize,
    k: usize,
    col_off: usize,
    out_cols: usize,
    ratio: usize,
) -> Result<()> {
    vsa_h3_expand(sel, out, rows_logical, k, 0, col_off, out_cols, ratio)
}

/// [`vsa_h3_expand`] of the whole tile range `start .. start + len`.
#[cfg(feature = "cuda")]
pub fn vsa_h3_expand_range_device(
    out: &mut CudaSlice<u32>,
    rows_logical: usize,
    start: usize,
    len: usize,
    col_off: usize,
    out_cols: usize,
    ratio: usize,
) -> Result<()> {
    vsa_h3_expand(
        None,
        out,
        rows_logical,
        len,
        start,
        col_off,
        out_cols,
        ratio,
    )
}

/// [`vsa_combine_device`]; `round16` combines with H3 upstream's bf16
/// rounding points.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn vsa_combine_round_device(
    sparse: &CudaSlice<f32>,
    coarse: &CudaSlice<f32>,
    gate: Option<&CudaSlice<f32>>,
    plan: &VsaPlanDev,
    out: &mut CudaSlice<f32>,
    bh: usize,
    group: usize,
    q_base: usize,
    seq: usize,
    dim: usize,
    round16: bool,
) -> Result<()> {
    let dev = ctx()?;
    let rows_per_block = (256 / dim.min(128)).max(1);
    let cfg = LaunchConfig {
        grid_dim: (
            plan.tile_elems.div_ceil(rows_per_block) as u32,
            group as u32,
            bh as u32,
        ),
        block_dim: (dim.min(128) as u32, rows_per_block as u32, 1),
        shared_mem_bytes: 0,
    };
    let (seq_i, dim_i) = (seq as i64, dim as i32);
    let (te, qb, nt) = (plan.tile_elems as i32, q_base as i32, plan.num_tiles as i32);
    // The kernel never reads a null gate, but a launch argument still needs a
    // pointer to bind, so pass a one-element placeholder.
    let placeholder;
    let gate_ref = match gate {
        Some(g) => g,
        None => {
            placeholder = alloc(1)?;
            &placeholder
        }
    };
    let (has_gate, r16) = (i32::from(gate.is_some()), i32::from(round16));
    launch!(dev.stream, &dev.kernels.vsa_combine, cfg;
        sparse, coarse, gate_ref, &plan.slot_src, out, &seq_i, &dim_i, &te, &qb, &nt, &has_gate, &r16)
    .map_err(err)?;
    Ok(())
}

/// Plain-Rust twins of the device kernels. These are the CPU path, so they
/// are written for clarity of the math first and then parallelized where the
/// result does not depend on evaluation order.
pub mod host {
    use rayon::prelude::*;

    use super::BcastOp;

    const PAR_MIN: usize = 1 << 15;

    pub fn map2(a: &[f32], b: &[f32], f: impl Fn(f32, f32) -> f32 + Sync) -> Vec<f32> {
        let mut out = vec![0.0; a.len()];
        if a.len() >= PAR_MIN {
            out.par_iter_mut()
                .zip(a.par_iter().zip(b.par_iter()))
                .for_each(|(o, (&x, &y))| *o = f(x, y));
        } else {
            out.iter_mut()
                .zip(a.iter().zip(b))
                .for_each(|(o, (&x, &y))| *o = f(x, y));
        }
        out
    }

    pub fn map1(a: &[f32], f: impl Fn(f32) -> f32 + Sync) -> Vec<f32> {
        if a.len() >= PAR_MIN {
            a.par_iter().map(|&x| f(x)).collect()
        } else {
            a.iter().map(|&x| f(x)).collect()
        }
    }

    /// Host oracle for bf16 storage: each f32 is rounded with `half::bf16` and widened back.
    pub fn quantize_bf16(x: &[f32]) -> Vec<f32> {
        map1(x, |v| half::bf16::from_f32(v).to_f32())
    }

    /// Twin of `ltx_latent_step_inplace`: one LTX sampler update in place
    /// over `x` (token rows of `width`), the arithmetic of
    /// `fastvideo_models::ltx2::schedule::ltx_euler_step_ref` /
    /// `ltx_ancestral_step_ref` / `ltx_euler_from_x0_ref` element for
    /// element. `clean` holds the segments' clean latents concatenated in
    /// segment order; it is read only on conditioned rows, `noise` only in
    /// [`super::LtxStepMode::AncestralNoise`].
    #[allow(clippy::too_many_arguments)]
    pub fn ltx_latent_step_inplace(
        x: &mut [f32],
        v: &[f32],
        noise: Option<&[f32]>,
        clean: Option<&[f32]>,
        segments: &[super::LtxCondSegment],
        width: usize,
        params: super::LtxStepParams,
    ) {
        use super::LtxStepMode;
        use fastvideo_models::ltx2::schedule::bf16_round;
        let store = |y: f32| if params.bf16_state { bf16_round(y) } else { y };
        let post = |y: f32, mask: f32, clean: f32| {
            if mask == 0.0 {
                clean
            } else {
                mask * y + (1.0 - mask) * clean
            }
        };
        let (sigma, sigma_next) = (params.sigma, params.sigma_next);
        let [c_sample, c_denoised, c_factor, c_noise] = params.coeffs;
        x.par_chunks_mut(width.max(1))
            .enumerate()
            .for_each(|(row, xs)| {
                let seg = segments
                    .iter()
                    .find(|s| row >= s.start && row < s.start + s.len);
                for (col, slot) in xs.iter_mut().enumerate() {
                    let i = row * width + col;
                    let cond = seg.map(|s| {
                        (
                            s.mask,
                            clean.expect("conditioned step needs clean latents")
                                [(s.clean_row + (row - s.start)) * width + col],
                        )
                    });
                    let x = store(*slot);
                    *slot = match params.mode {
                        LtxStepMode::EulerFromX0 => {
                            let vp = store((x - v[i]) / sigma);
                            store(x + vp * (sigma_next - sigma))
                        }
                        LtxStepMode::Euler if !params.bf16_state && cond.is_none() => {
                            x + v[i] * (sigma_next - sigma)
                        }
                        mode => {
                            let vv = store(v[i]);
                            let coeff = cond.map_or(sigma, |(mask, _)| mask * sigma);
                            let mut x0 = store(x - coeff * vv);
                            if let Some((mask, clean)) = cond {
                                x0 = post(x0, mask, clean);
                            }
                            match mode {
                                LtxStepMode::Euler => {
                                    let x0 = store(x0);
                                    let vp = store((x - x0) / sigma);
                                    store(x + vp * (sigma_next - sigma))
                                }
                                LtxStepMode::AncestralTerminal => store(x0),
                                LtxStepMode::AncestralNoNoise => {
                                    store(c_sample * x + c_denoised * x0)
                                }
                                LtxStepMode::AncestralNoise => {
                                    let eps = store(noise.expect("ancestral noise draw")[i]);
                                    let mixed =
                                        c_factor * (c_sample * x + c_denoised * x0) + eps * c_noise;
                                    let mixed = match cond {
                                        Some((mask, clean)) => post(mixed, mask, clean),
                                        None => mixed,
                                    };
                                    store(mixed)
                                }
                                LtxStepMode::EulerFromX0 => unreachable!("handled above"),
                            }
                        }
                    };
                }
            });
    }

    /// Twin of `quant_linear_epilogue`: `y` (bf16 values) `+ bias[i % width]`
    /// rounded to bf16, then GELU-tanh rounded to bf16.
    pub fn quant_linear_epilogue(y: &[f32], bias: Option<&[f32]>, gelu: bool) -> Vec<f32> {
        let r = |v: f32| half::bf16::from_f32(v).to_f32();
        y.iter()
            .enumerate()
            .map(|(i, &v)| {
                let v = match bias {
                    Some(b) => r(v + b[i % b.len()]),
                    None => v,
                };
                if gelu {
                    r(gelu_tanh(v))
                } else {
                    v
                }
            })
            .collect()
    }

    pub fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    /// Value-first SwiGLU over a packed `[rows, 2*half]` last dim.
    pub fn swiglu_value_first(x: &[f32], half: usize) -> Vec<f32> {
        let width = 2 * half;
        debug_assert!(half > 0 && x.len().is_multiple_of(width));
        let n = x.len() / 2;
        let mut out = vec![0.0; n];
        if n >= PAR_MIN {
            out.par_iter_mut().enumerate().for_each(|(i, o)| {
                let row = i / half;
                let col = i % half;
                *o = x[row * width + col] * silu(x[row * width + half + col]);
            });
        } else {
            for (i, o) in out.iter_mut().enumerate() {
                let row = i / half;
                let col = i % half;
                *o = x[row * width + col] * silu(x[row * width + half + col]);
            }
        }
        out
    }

    /// erf to double precision (W. J. Cody's rational approximations), since
    /// std has none and the host path is the reference the kernel is held to.
    // Cody's coefficients digit for digit, so they can be checked against the paper.
    #[allow(clippy::excessive_precision)]
    pub fn erf(x: f64) -> f64 {
        let ax = x.abs();
        let r = if ax < 0.5 {
            const A: [f64; 5] = [
                3.16112374387056560e0,
                1.13864154151050156e2,
                3.77485237685302021e2,
                3.20937758913846947e3,
                1.85777706184603153e-1,
            ];
            const B: [f64; 4] = [
                2.36012909523441209e1,
                2.44024637934444173e2,
                1.28261652607737228e3,
                2.84423683343917062e3,
            ];
            let y = ax * ax;
            let mut num = A[4] * y;
            let mut den = y;
            for i in 0..3 {
                num = (num + A[i]) * y;
                den = (den + B[i]) * y;
            }
            return x * (num + A[3]) / (den + B[3]);
        } else if ax < 4.0 {
            const C: [f64; 9] = [
                5.64188496988670089e-1,
                8.88314979438837594e0,
                6.61191906371416295e1,
                2.98635138197400131e2,
                8.81952221241769090e2,
                1.71204761263407058e3,
                2.05107837782607147e3,
                1.23033935479799725e3,
                2.15311535474403846e-8,
            ];
            const D: [f64; 8] = [
                1.57449261107098347e1,
                1.17693950891312499e2,
                5.37181101862009858e2,
                1.62138957456669019e3,
                3.29079923573345963e3,
                4.36261909014324716e3,
                3.43936767414372164e3,
                1.23033935480374942e3,
            ];
            let mut num = C[8] * ax;
            let mut den = ax;
            for i in 0..7 {
                num = (num + C[i]) * ax;
                den = (den + D[i]) * ax;
            }
            1.0 - (-ax * ax).exp() * (num + C[7]) / (den + D[7])
        } else {
            const P: [f64; 6] = [
                3.05326634961232344e-1,
                3.60344899949804439e-1,
                1.25781726111229246e-1,
                1.60837851487422766e-2,
                6.58749161529837803e-4,
                1.63153871373020978e-2,
            ];
            const Q: [f64; 5] = [
                2.56852019228982242e0,
                1.87295284992346725e0,
                5.27905102951428412e-1,
                6.05183413124413191e-2,
                2.33520497626869185e-3,
            ];
            let y = 1.0 / (ax * ax);
            let mut num = P[5] * y;
            let mut den = y;
            for i in 0..4 {
                num = (num + P[i]) * y;
                den = (den + Q[i]) * y;
            }
            let t = y * (num + P[4]) / (den + Q[4]);
            let t = (1.0 / std::f64::consts::PI.sqrt() - t) / ax;
            1.0 - (-ax * ax).exp() * t
        };
        if x < 0.0 {
            -r
        } else {
            r
        }
    }

    pub fn gelu_erf(x: f32) -> f32 {
        let x = f64::from(x);
        (0.5 * x * (1.0 + erf(x * std::f64::consts::FRAC_1_SQRT_2))) as f32
    }

    pub fn leaky_relu(x: f32, slope: f32) -> f32 {
        if x >= 0.0 {
            x
        } else {
            x * slope
        }
    }

    /// Twin of `bias_prelu_inplace`: `x = prelu(x + bias[c], slope[c])` over
    /// `[n, c, inner]`.
    pub fn bias_prelu(x: &mut [f32], bias: &[f32], slope: &[f32], inner: usize) {
        assert!(!bias.is_empty() && slope.len() == bias.len() && inner > 0);
        assert_eq!(x.len() % (inner * bias.len()), 0);
        x.par_chunks_mut(inner).enumerate().for_each(|(k, chunk)| {
            let c = k % bias.len();
            let (b, a) = (bias[c], slope[c]);
            for v in chunk {
                let y = *v + b;
                *v = if y >= 0.0 { y } else { y * a };
            }
        });
    }

    /// Twin of `esrgan_pack_rgb8` (bit-identical: every operation is exact in
    /// f64): pixel-shuffle `y` `[frames, 3·s², h, w]` by `s`, add the 8-bit
    /// input `base` `[frames, h, w, 3]` upsampled ×s (nearest), clamp,
    /// box-filter `down`×`down` blocks and round; `[frames, h·s/down, w·s/down, 3]`.
    pub fn esrgan_pack_rgb8(
        y: &[f32],
        base: &[u8],
        frames: usize,
        h: usize,
        w: usize,
        s: usize,
        down: usize,
    ) -> Vec<u8> {
        let plane = h * w;
        assert!(s > 0 && down > 0 && s.is_multiple_of(down));
        assert_eq!(y.len(), frames * 3 * s * s * plane);
        assert_eq!(base.len(), frames * plane * 3);
        let (oh, ow) = (h * s / down, w * s / down);
        let mut out = vec![0u8; frames * oh * ow * 3];
        out.par_chunks_mut(ow * 3).enumerate().for_each(|(row, o)| {
            let (f, oy) = (row / oh, row % oh);
            let yf = &y[f * 3 * s * s * plane..(f + 1) * 3 * s * s * plane];
            for ox in 0..ow {
                for c in 0..3 {
                    let mut acc = 0.0f64;
                    for dy in 0..down {
                        for dx in 0..down {
                            let (yy, xx) = (oy * down + dy, ox * down + dx);
                            let (sy, sx) = (yy / s, xx / s);
                            let ch = c * s * s + (yy % s) * s + xx % s;
                            let b = f64::from(base[((f * h + sy) * w + sx) * 3 + c]);
                            let v = f64::from(yf[ch * plane + sy * w + sx]) * 255.0 + b;
                            acc += v.clamp(0.0, 255.0);
                        }
                    }
                    o[ox * 3 + c] = (acc / (down * down) as f64 + 0.5) as u8;
                }
            }
        });
        out
    }

    /// `[N, C, L]`: `x + inv_beta[c] * sin^2(alpha[c] x)`.
    pub fn snake_beta(a: &[f32], alpha: &[f32], inv_beta: &[f32], c: usize, l: usize) -> Vec<f32> {
        a.par_iter()
            .enumerate()
            .map(|(i, &x)| {
                let ch = (i / l) % c;
                let sn = (alpha[ch] * x).sin();
                x + inv_beta[ch] * sn * sn
            })
            .collect()
    }

    /// rotate_half RoPE over channels `[0, r)` of `[B, H, S, D]`, `[S, R]` tables.
    pub fn rope_half(
        x: &[f32],
        cos: &[f32],
        sin: &[f32],
        s: usize,
        d: usize,
        r: usize,
    ) -> Vec<f32> {
        let half = r / 2;
        x.par_iter()
            .enumerate()
            .map(|(i, &v)| {
                let j = i % d;
                if j >= r {
                    return v;
                }
                let p = (i / d) % s;
                let other = if j < half { -x[i + half] } else { x[i - half] };
                v * cos[p * r + j] + other * sin[p * r + j]
            })
            .collect()
    }

    /// Flux2 pair-rotate: `xs` BSHD `[B,S,H,D]`, `cos`/`sin` `[S,D]`.
    /// Both tables use the even slot (Diffusers `repeat_interleave(2)`).
    pub fn apply_rotary_bshd(
        xs: &[f32],
        cos: &[f32],
        sin: &[f32],
        batch: usize,
        seq: usize,
        heads: usize,
        d: usize,
    ) -> Vec<f32> {
        let row = seq * heads * d;
        let mut out = vec![0.0f32; batch * row];
        out.par_chunks_mut(row.max(1))
            .enumerate()
            .for_each(|(b, plane)| {
                let src = &xs[b * row..];
                for t in 0..seq {
                    for h in 0..heads {
                        for i in 0..(d / 2) {
                            let base = ((t * heads + h) * d) + 2 * i;
                            let x1 = src[base];
                            let x2 = src[base + 1];
                            let cs = cos[t * d + 2 * i];
                            let sn = sin[t * d + 2 * i];
                            plane[base] = x1 * cs - x2 * sn;
                            plane[base + 1] = x1 * sn + x2 * cs;
                        }
                    }
                }
            });
        out
    }

    /// `[rows, cols]` weight → E4M3 codes and one scale per row (`amax / 448`,
    /// 1 for a dead row). Same arithmetic, in the same order, as the kernels.
    pub fn fp8_rows_quantize(w: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
        use fastvideo_ops::fp8;
        let scales: Vec<f32> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let amax = w[r * cols..(r + 1) * cols].iter().fold(0.0f32, |a, v| {
                    if v.abs() <= a {
                        a
                    } else {
                        v.abs()
                    }
                });
                // `amax * (1/448)`, as the kernel: see `fp8_row_scales`.
                if amax > 0.0 && amax.is_finite() {
                    amax * (1.0f32 / 448.0)
                } else {
                    1.0
                }
            })
            .collect();
        let q = w
            .par_iter()
            .enumerate()
            .map(|(i, &v)| fp8::f32_to_e4m3(v * (1.0 / scales[i / cols])))
            .collect();
        (q, scales)
    }

    /// Codes and per-row scales back to f32, rounded through bfloat16 as the
    /// device path does (the GEMM consumes a bf16 weight).
    pub fn fp8_rows_dequant(q: &[u8], scales: &[f32], cols: usize) -> Vec<f32> {
        use fastvideo_ops::fp8;
        q.par_iter()
            .enumerate()
            .map(|(i, &b)| half::bf16::from_f32(fp8::e4m3_to_f32(b) * scales[i / cols]).to_f32())
            .collect()
    }

    /// Pad the middle axis of `[outer, len, inner]`.
    pub fn pad_axis(
        x: &[f32],
        len: usize,
        inner: usize,
        left: usize,
        right: usize,
        mode: super::PadMode,
    ) -> Vec<f32> {
        let out_len = len + left + right;
        let total = x.len() / len * out_len;
        (0..total)
            .into_par_iter()
            .map(|i| {
                let o = (i / inner) % out_len;
                let src = o as isize - left as isize;
                let src = if src < 0 || src >= len as isize {
                    match mode {
                        super::PadMode::Zeros => return 0.0,
                        super::PadMode::Reflect => {
                            if src < 0 {
                                -src
                            } else {
                                2 * (len as isize - 1) - src
                            }
                        }
                        super::PadMode::Replicate => src.clamp(0, len as isize - 1),
                    }
                } else {
                    src
                } as usize;
                x[(i / (inner * out_len)) * len * inner + src * inner + i % inner]
            })
            .collect()
    }

    /// GroupNorm over `[N, C, spatial]`, statistics in f64.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm(
        x: &[f32],
        w: &[f32],
        b: &[f32],
        c: usize,
        spatial: usize,
        groups: usize,
        eps: f32,
        silu: bool,
    ) -> Vec<f32> {
        let cg = c / groups;
        let ge = cg * spatial;
        let mut out = vec![0f32; x.len()];
        out.par_chunks_mut(ge)
            .zip(x.par_chunks(ge))
            .enumerate()
            .for_each(|(gi, (o, g))| {
                let mean = g.iter().map(|v| f64::from(*v)).sum::<f64>() / ge as f64;
                let var = (g.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / ge as f64
                    - mean * mean)
                    .max(0.0);
                let inv = 1.0 / (var + f64::from(eps)).sqrt();
                let first = (gi % groups) * cg;
                for (j, (ov, xv)) in o.iter_mut().zip(g).enumerate() {
                    let ch = first + j / spatial;
                    let y = ((f64::from(*xv) - mean) * inv) as f32 * w[ch] + b[ch];
                    *ov = if silu { y / (1.0 + (-y).exp()) } else { y };
                }
            });
        out
    }

    /// 1-D cross-correlation, PyTorch `Conv1d` semantics. `x`: `[n, c, l]`,
    /// `w`: `[oc, c / groups, k]`. Returns the output and its length.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d(
        x: &[f32],
        (n, c, l): (usize, usize, usize),
        w: &[f32],
        (oc, k): (usize, usize),
        pad: usize,
        stride: usize,
        dilation: usize,
        groups: usize,
    ) -> (Vec<f32>, usize) {
        let (cg, og) = (c / groups, oc / groups);
        let lo = (l + 2 * pad - dilation * (k - 1) - 1) / stride + 1;
        let mut out = vec![0f32; n * oc * lo];
        out.par_chunks_mut(lo).enumerate().for_each(|(row, y)| {
            let (ni, o) = (row / oc, row % oc);
            let g = o / og;
            for (t, yt) in y.iter_mut().enumerate() {
                let mut acc = 0f64;
                for ci in 0..cg {
                    let xrow = &x[(ni * c + g * cg + ci) * l..][..l];
                    let wrow = &w[(o * cg + ci) * k..][..k];
                    for (kk, wv) in wrow.iter().enumerate() {
                        let pos = t * stride + kk * dilation;
                        if pos >= pad && pos - pad < l {
                            acc += f64::from(xrow[pos - pad]) * f64::from(*wv);
                        }
                    }
                }
                *yt = acc as f32;
            }
        });
        (out, lo)
    }

    /// 1-D transposed convolution, PyTorch `ConvTranspose1d` semantics. `x`:
    /// `[n, c, l]`, `w`: `[c, oc / groups, k]`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose1d(
        x: &[f32],
        (n, c, l): (usize, usize, usize),
        w: &[f32],
        (og, k): (usize, usize),
        pad: usize,
        stride: usize,
        dilation: usize,
        groups: usize,
        out_pad: usize,
    ) -> (Vec<f32>, usize) {
        let (cg, oc) = (c / groups, og * groups);
        let lo = (l - 1) * stride + dilation * (k - 1) + out_pad + 1 - 2 * pad;
        let mut out = vec![0f32; n * oc * lo];
        out.par_chunks_mut(lo).enumerate().for_each(|(row, y)| {
            let (ni, o) = (row / oc, row % oc);
            let (g, oi) = (o / og, o % og);
            for (t, yt) in y.iter_mut().enumerate() {
                let mut acc = 0f64;
                for kk in 0..k {
                    // Output t receives x[i] * w[kk] where t = i * stride - pad + kk * dilation.
                    let Some(num) = (t + pad).checked_sub(kk * dilation) else {
                        continue;
                    };
                    if num % stride != 0 || num / stride >= l {
                        continue;
                    }
                    let i = num / stride;
                    for ci in 0..cg {
                        let ch = g * cg + ci;
                        acc += f64::from(x[(ni * c + ch) * l + i])
                            * f64::from(w[(ch * og + oi) * k + kk]);
                    }
                }
                *yt = acc as f32;
            }
        });
        (out, lo)
    }

    /// `[B, Hkv, S, D]` → `[B, Hkv * rep, S, D]`; `inner = S * D`.
    pub fn repeat_kv(x: &[f32], hkv: usize, rep: usize, inner: usize) -> Vec<f32> {
        let total = x.len() * rep;
        (0..total)
            .into_par_iter()
            .map(|i| {
                let h = (i / inner) % (hkv * rep);
                let b = i / (inner * hkv * rep);
                x[(b * hkv + h / rep) * inner + i % inner]
            })
            .collect()
    }

    pub fn gelu_tanh(x: f32) -> f32 {
        let c = (2.0 / std::f32::consts::PI).sqrt();
        0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
    }

    pub fn lincomb(terms: &[(f32, &[f32])]) -> Vec<f32> {
        let len = terms.first().map(|t| t.1.len()).unwrap_or(0);
        let mut out = vec![0.0f32; len];
        let fill = |i: usize, o: &mut f32| {
            let mut acc = 0.0f32;
            for (c, t) in terms {
                acc += c * t[i];
            }
            *o = acc;
        };
        if len >= PAR_MIN {
            out.par_iter_mut().enumerate().for_each(|(i, o)| fill(i, o));
        } else {
            out.iter_mut().enumerate().for_each(|(i, o)| fill(i, o));
        }
        out
    }

    pub fn bcast_binary(
        big: &[f32],
        small: &[f32],
        inner: usize,
        period: usize,
        op: BcastOp,
    ) -> Vec<f32> {
        let mut out = vec![0.0; big.len()];
        let f = |i: usize, o: &mut f32| *o = op.apply(big[i], small[(i / inner) % period]);
        if big.len() >= PAR_MIN {
            out.par_iter_mut().enumerate().for_each(|(i, o)| f(i, o));
        } else {
            out.iter_mut().enumerate().for_each(|(i, o)| f(i, o));
        }
        out
    }

    pub fn softmax_last(x: &[f32], width: usize) -> Vec<f32> {
        let mut out = vec![0.0; x.len()];
        out.par_chunks_mut(width)
            .zip(x.par_chunks(width))
            .for_each(|(o, row)| {
                let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for (oi, &v) in o.iter_mut().zip(row) {
                    *oi = (v - m).exp();
                    sum += *oi;
                }
                let inv = 1.0 / sum;
                o.iter_mut().for_each(|v| *v *= inv);
            });
        out
    }

    pub fn rms_norm_last(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let width = w.len();
        let mut out = vec![0.0; x.len()];
        out.par_chunks_mut(width)
            .zip(x.par_chunks(width))
            .for_each(|(o, row)| {
                let ms = row.iter().map(|v| v * v).sum::<f32>() / width as f32;
                let inv = 1.0 / (ms + eps).sqrt();
                for i in 0..width {
                    o[i] = row[i] * inv * w[i];
                }
            });
        out
    }

    pub fn layer_norm_last(
        x: &[f32],
        width: usize,
        affine: Option<(&[f32], &[f32])>,
        eps: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0; x.len()];
        out.par_chunks_mut(width)
            .zip(x.par_chunks(width))
            .for_each(|(o, row)| {
                let mean = row.iter().sum::<f32>() / width as f32;
                let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
                let inv = 1.0 / (var + eps).sqrt();
                for i in 0..width {
                    let y = (row[i] - mean) * inv;
                    o[i] = match affine {
                        Some((w, b)) => y * w[i] + b[i],
                        None => y,
                    };
                }
            });
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ln_adaln_e(
        x: &[f32],
        e: &[f32],
        seq: usize,
        dim: usize,
        e_rows: usize,
        scale_slot: usize,
        shift_slot: usize,
        eps: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0; x.len()];
        out.par_chunks_mut(dim)
            .zip(x.par_chunks(dim))
            .enumerate()
            .for_each(|(row, (o, src))| {
                let b = row / seq;
                let sc = &e[(b * e_rows + scale_slot) * dim..][..dim];
                let sh = &e[(b * e_rows + shift_slot) * dim..][..dim];
                let mean = src.iter().sum::<f32>() / dim as f32;
                let var = src.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
                let inv = 1.0 / (var + eps).sqrt();
                for j in 0..dim {
                    o[j] = (src[j] - mean) * inv * (1.0 + sc[j]) + sh[j];
                }
            });
        out
    }

    /// `rope_half(ln_adaln_e(x))` for BHSD `x` and AdaLN table `[B, e_rows, D]`.
    #[allow(clippy::too_many_arguments)]
    pub fn ln_adaln_e_rope_half(
        x: &[f32],
        e: &[f32],
        cos: &[f32],
        sin: &[f32],
        heads: usize,
        seq: usize,
        dim: usize,
        e_rows: usize,
        scale_slot: usize,
        shift_slot: usize,
        r: usize,
        eps: f32,
    ) -> Vec<f32> {
        let adaln = ln_adaln_e(x, e, heads * seq, dim, e_rows, scale_slot, shift_slot, eps);
        rope_half(&adaln, cos, sin, seq, dim, r)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn residual_gate_add_e(
        h: &[f32],
        a: &[f32],
        e: &[f32],
        seq: usize,
        dim: usize,
        e_rows: usize,
        slot: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0; h.len()];
        out.par_chunks_mut(dim).enumerate().for_each(|(row, o)| {
            let g = &e[((row / seq) * e_rows + slot) * dim..][..dim];
            for j in 0..dim {
                o[j] = h[row * dim + j] + a[row * dim + j] * g[j];
            }
        });
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_bhsd(
        src: &[f32],
        w: &[f32],
        rope: Option<(&[f32], &[f32])>,
        batch: usize,
        seq: usize,
        heads: usize,
        d: usize,
        src_width: usize,
        col_off: usize,
        eps: f32,
    ) -> Vec<f32> {
        let width = heads * d;
        let mut out = vec![0.0f32; batch * heads * seq * d];
        // One output plane per (b, h); rows normalized independently.
        out.par_chunks_mut(seq * d)
            .enumerate()
            .for_each(|(bh, plane)| {
                let (b, h) = (bh / heads, bh % heads);
                for s in 0..seq {
                    let x = &src[(b * seq + s) * src_width + col_off..][..width];
                    let ms = x.iter().map(|v| v * v).sum::<f32>() / width as f32;
                    let inv = 1.0 / (ms + eps).sqrt();
                    let o = &mut plane[s * d..(s + 1) * d];
                    for p in 0..d {
                        let j = h * d + p;
                        o[p] = match rope {
                            None => x[j] * inv * w[j],
                            Some((cos, sin)) => {
                                let even = p - (p & 1);
                                let j0 = h * d + even;
                                let x1 = x[j0] * inv * w[j0];
                                let x2 = x[j0 + 1] * inv * w[j0 + 1];
                                let c = cos[s * d + even];
                                let sn = sin[s * d + even + 1];
                                if p & 1 == 1 {
                                    x1 * sn + x2 * c
                                } else {
                                    x1 * c - x2 * sn
                                }
                            }
                        };
                    }
                }
            });
        out
    }

    pub fn split_heads_bhsd(
        src: &[f32],
        batch: usize,
        seq: usize,
        heads: usize,
        d: usize,
        src_width: usize,
        col_off: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; batch * heads * seq * d];
        out.par_chunks_mut(seq * d)
            .enumerate()
            .for_each(|(bh, plane)| {
                let (b, h) = (bh / heads, bh % heads);
                for s in 0..seq {
                    let base = (b * seq + s) * src_width + col_off + h * d;
                    plane[s * d..(s + 1) * d].copy_from_slice(&src[base..base + d]);
                }
            });
        out
    }

    pub fn merge_heads(src: &[f32], batch: usize, heads: usize, seq: usize, d: usize) -> Vec<f32> {
        let hd = heads * d;
        let mut out = vec![0.0f32; batch * seq * hd];
        out.par_chunks_mut(hd).enumerate().for_each(|(row, o)| {
            let (b, s) = (row / seq, row % seq);
            for h in 0..heads {
                let base = ((b * heads + h) * seq + s) * d;
                o[h * d..(h + 1) * d].copy_from_slice(&src[base..base + d]);
            }
        });
        out
    }

    pub fn permute(src: &[f32], in_shape: &[usize], perm: &[usize]) -> Vec<f32> {
        let (out_shape, strides) = super::permute_strides(in_shape, perm);
        let rank = in_shape.len();
        let last = out_shape.last().copied().unwrap_or(1).max(1);
        let mut out = vec![0.0f32; src.len()];
        out.par_chunks_mut(last).enumerate().for_each(|(row, o)| {
            // Unravel the row index over all but the last output axis once.
            let mut rem = row;
            let mut base = 0usize;
            for k in (0..rank.saturating_sub(1)).rev() {
                base += (rem % out_shape[k]) * strides[k];
                rem /= out_shape[k];
            }
            let step = if rank == 0 { 0 } else { strides[rank - 1] };
            for (j, v) in o.iter_mut().enumerate() {
                *v = src[base + j * step];
            }
        });
        out
    }

    pub fn upsample_nearest(
        src: &[f32],
        nc: usize,
        h: usize,
        w: usize,
        fy: usize,
        fx: usize,
    ) -> Vec<f32> {
        let (oh, ow) = (h * fy, w * fx);
        let mut out = vec![0.0f32; nc * oh * ow];
        out.par_chunks_mut(oh * ow)
            .enumerate()
            .for_each(|(c, plane)| {
                for y in 0..oh {
                    let row = &src[(c * h + y / fy) * w..][..w];
                    for x in 0..ow {
                        plane[y * ow + x] = row[x / fx];
                    }
                }
            });
        out
    }

    pub fn rms_norm_channels(
        x: &[f32],
        gamma: &[f32],
        n: usize,
        c: usize,
        spatial: usize,
        eps: f32,
        silu: bool,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; x.len()];
        for ni in 0..n {
            let (inv_all, ()) = {
                let inv: Vec<f32> = (0..spatial)
                    .into_par_iter()
                    .map(|s| {
                        let acc: f32 = (0..c)
                            .map(|ci| x[(ni * c + ci) * spatial + s].powi(2))
                            .sum();
                        1.0 / (acc / c as f32 + eps).sqrt()
                    })
                    .collect();
                (inv, ())
            };
            out[ni * c * spatial..(ni + 1) * c * spatial]
                .par_chunks_mut(spatial)
                .enumerate()
                .for_each(|(ci, plane)| {
                    let src = &x[(ni * c + ci) * spatial..][..spatial];
                    for s in 0..spatial {
                        let v = src[s] * inv_all[s] * gamma[ci];
                        plane[s] = if silu { v / (1.0 + (-v).exp()) } else { v };
                    }
                });
        }
        out
    }

    /// Cross-correlation of `[n, c, h, w]` with `[oc, c, kh, kw]` (symmetric
    /// zero padding), one output plane per (batch, out-channel) in parallel.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d(
        x: &[f32],
        w: &[f32],
        n: usize,
        c: usize,
        h: usize,
        wd: usize,
        oc: usize,
        kh: usize,
        kw: usize,
        pad: [usize; 2],
        stride: [usize; 2],
    ) -> (Vec<f32>, usize, usize) {
        let oh = (h + 2 * pad[0] - kh) / stride[0] + 1;
        let ow = (wd + 2 * pad[1] - kw) / stride[1] + 1;
        let mut out = vec![0.0f32; n * oc * oh * ow];
        out.par_chunks_mut((oh * ow).max(1))
            .enumerate()
            .for_each(|(p, plane)| {
                let (ni, o) = (p / oc, p % oc);
                for y in 0..oh {
                    for xx in 0..ow {
                        let mut acc = 0.0f32;
                        for ci in 0..c {
                            for dy in 0..kh {
                                let iy = y * stride[0] + dy;
                                if iy < pad[0] || iy - pad[0] >= h {
                                    continue;
                                }
                                let iy = iy - pad[0];
                                for dx in 0..kw {
                                    let ix = xx * stride[1] + dx;
                                    if ix < pad[1] || ix - pad[1] >= wd {
                                        continue;
                                    }
                                    let ix = ix - pad[1];
                                    acc += x[((ni * c + ci) * h + iy) * wd + ix]
                                        * w[((o * c + ci) * kh + dy) * kw + dx];
                                }
                            }
                        }
                        plane[y * ow + xx] = acc;
                    }
                }
            });
        (out, oh, ow)
    }

    /// Temporal unfold `[n, c, t, h, w]` → `[n*ot, c*kt, h, w]`.
    #[allow(clippy::too_many_arguments)]
    pub fn temporal_unfold(
        x: &[f32],
        n: usize,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        kt: usize,
        st: usize,
    ) -> (Vec<f32>, usize) {
        let ot = (t - kt) / st + 1;
        let plane = h * w;
        let mut out = vec![0.0f32; n * ot * c * kt * plane];
        out.par_chunks_mut(plane).enumerate().for_each(|(p, o)| {
            let ck = p % (c * kt);
            let bo = p / (c * kt);
            let (cc, k) = (ck / kt, ck % kt);
            let (b, oi) = (bo / ot, bo % ot);
            let src = (((b * c + cc) * t + oi * st + k) * plane)..;
            o.copy_from_slice(&x[src][..plane]);
        });
        (out, ot)
    }
}

/// `tanh(x / s) * s` — TAEHV's soft limiter.
#[cfg(feature = "cuda")]
pub fn tanh_scaled_device(a: &CudaSlice<f32>, s: f32) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    let n = a.len() as i64;
    let sd = dev.stream.memcpy_stod(&[s]).map_err(err)?;
    let mut out = alloc(a.len())?;
    launch!(dev.stream, &dev.kernels.tanh_scaled, cfg_n(a.len()); a, &mut out, &sd, &n)
        .map_err(err)?;
    Ok(out)
}

// ---- decoder-only encoders and audio decoders ----------------------------

#[cfg(feature = "cuda")]
pub fn leaky_relu_device(a: &CudaSlice<f32>, slope: f32) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    let n = a.len() as i64;
    let mut out = alloc(a.len())?;
    launch!(dev.stream, &dev.kernels.leaky_relu, cfg_n(a.len()); a, &slope, &mut out, &n)
        .map_err(err)?;
    Ok(out)
}

/// `x + inv_beta[c] * sin^2(alpha[c] * x)` over `[N, C, L]`.
#[cfg(feature = "cuda")]
pub fn snake_beta_device(
    a: &CudaSlice<f32>,
    alpha: &CudaSlice<f32>,
    inv_beta: &CudaSlice<f32>,
    c: usize,
    l: usize,
) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    if alpha.len() != c || inv_beta.len() != c || c == 0 || l == 0 || a.len() % (c * l) != 0 {
        return Err(err(format!(
            "snake_beta: {} elements for [N, {c}, {l}] with {} alphas",
            a.len(),
            alpha.len()
        )));
    }
    let (n, c, l) = (a.len() as i64, c as i64, l as i64);
    let mut out = alloc(a.len())?;
    launch!(dev.stream, &dev.kernels.snake_beta, cfg_n(a.len()); a, alpha, inv_beta, &mut out, &c, &l, &n).map_err(err)?;
    Ok(out)
}

/// rotate_half RoPE over channels `[0, r)` of `[B, H, S, D]` with `[S, R]` tables.
#[cfg(feature = "cuda")]
pub fn rope_half_device(
    x: &CudaSlice<f32>,
    cos: &CudaSlice<f32>,
    sin: &CudaSlice<f32>,
    s: usize,
    d: usize,
    r: usize,
) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    if r == 0
        || r % 2 != 0
        || r > d
        || cos.len() != s * r
        || sin.len() != s * r
        || x.len() % (s * d) != 0
    {
        return Err(err(format!(
            "rope_half: x {} for S={s} D={d} R={r}, tables {}",
            x.len(),
            cos.len()
        )));
    }
    let (n, s, d, r) = (x.len() as i64, s as i64, d as i64, r as i64);
    let mut out = alloc(x.len())?;
    launch!(dev.stream, &dev.kernels.rope_half, cfg_n(x.len()); x, cos, sin, &mut out, &s, &d, &r, &n).map_err(err)?;
    Ok(out)
}

/// Flux2 pair-rotate: `xs` BSHD `[B,S,H,D]`, `cos`/`sin` `[S,D]`, even-slot tables.
#[cfg(feature = "cuda")]
pub fn apply_rotary_bshd_device(
    xs: &CudaSlice<f32>,
    cos: &CudaSlice<f32>,
    sin: &CudaSlice<f32>,
    batch: usize,
    seq: usize,
    heads: usize,
    d: usize,
) -> Result<CudaSlice<f32>> {
    check(
        "apply_rotary_bshd",
        xs.len() == batch * seq * heads * d
            && cos.len() == seq * d
            && sin.len() == seq * d
            && d % 2 == 0
            && heads > 0,
    )?;
    let n_pairs = batch * seq * heads * (d / 2);
    let a = [n_pairs as i64, seq as i64, heads as i64, d as i64];
    let mut out = alloc(xs.len())?;
    let dev = ctx()?;
    launch!(dev.stream, &dev.kernels.apply_rotary_bshd, cfg_n(n_pairs.max(1));
        xs, cos, sin, &mut out, &a[0], &a[1], &a[2], &a[3])
    .map_err(err)?;
    Ok(out)
}

/// `[B, Hkv, S, D]` → `[B, Hkv * rep, S, D]` (repeat_interleave on the head axis).
#[cfg(feature = "cuda")]
pub fn repeat_kv_device(
    x: &CudaSlice<f32>,
    hkv: usize,
    rep: usize,
    inner: usize,
) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    if hkv == 0 || rep == 0 || inner == 0 || x.len() % (hkv * inner) != 0 {
        return Err(err(format!(
            "repeat_kv: {} elements for Hkv={hkv} inner={inner}",
            x.len()
        )));
    }
    let total = x.len() * rep;
    let (n, hkv, rep, inner) = (total as i64, hkv as i64, rep as i64, inner as i64);
    let mut out = alloc(total)?;
    launch!(dev.stream, &dev.kernels.repeat_kv, cfg_n(total); x, &mut out, &hkv, &rep, &inner, &n)
        .map_err(err)?;
    Ok(out)
}

/// How [`pad_axis_device`] fills positions outside the input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadMode {
    Zeros = 0,
    /// Mirror without repeating the edge sample (`torch` `reflect`).
    Reflect = 1,
    /// Repeat the edge sample (`torch` `replicate`).
    Replicate = 2,
}

/// Pad the middle axis of `[outer, len, inner]`.
#[cfg(feature = "cuda")]
pub fn pad_axis_device(
    x: &CudaSlice<f32>,
    len: usize,
    inner: usize,
    left: usize,
    right: usize,
    mode: PadMode,
) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    if len == 0 || inner == 0 || x.len() % (len * inner) != 0 {
        return Err(err(format!(
            "pad_axis: {} elements for len={len} inner={inner}",
            x.len()
        )));
    }
    let out_len = len
        .checked_add(left)
        .and_then(|v| v.checked_add(right))
        .ok_or_else(|| {
            err(format!(
                "pad_axis: padded length overflows for len={len} left={left} right={right}"
            ))
        })?;
    let total = checked_numel("pad_axis", &[x.len() / len, out_len]).map_err(err)?;
    checked_flat_launch(
        "pad_axis",
        &format!(
            "[{}, {len}, {inner}] pad ({left}, {right})",
            x.len() / (len * inner)
        ),
        total,
    )
    .map_err(err)?;
    let (n, len, inner, left, out_len, mode) = (
        total as i64,
        len as i64,
        inner as i64,
        left as i64,
        out_len as i64,
        mode as i32,
    );
    let mut out = alloc(total)?;
    launch!(dev.stream, &dev.kernels.pad_axis, cfg_n(total); x, &mut out, &len, &inner, &left, &out_len, &mode, &n).map_err(err)?;
    Ok(out)
}

/// GroupNorm over `[N, C, spatial]` with `groups` groups, affine, optional SiLU.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn group_norm_device(
    x: &CudaSlice<f32>,
    w: &CudaSlice<f32>,
    b: &CudaSlice<f32>,
    n: usize,
    c: usize,
    spatial: usize,
    groups: usize,
    eps: f32,
    silu: bool,
) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    if groups == 0
        || c % groups != 0
        || x.len() != n * c * spatial
        || w.len() != c
        || b.len() != c
        || x.is_empty()
    {
        return Err(err(format!(
            "group_norm: {} elements for [{n}, {c}, {spatial}] in {groups} groups",
            x.len()
        )));
    }
    let cg = c / groups;
    let group_elems = checked_numel("group_norm", &[cg, spatial]).map_err(err)?;
    let shape = format!("[{n}, {c}, {spatial}] in {groups} groups");
    let stats_grid = checked_launch_grid(
        "group_norm_stats",
        &shape,
        (
            checked_numel("group_norm_stats", &[n, groups]).map_err(err)? as u64,
            1,
            1,
        ),
    )
    .map_err(err)?;
    checked_flat_launch("group_norm_apply", &shape, x.len()).map_err(err)?;
    let group_elems = group_elems as i64;
    let mut stats = dev.stream.alloc_zeros::<f64>(2 * n * groups).map_err(err)?;
    // A power-of-two block so the halving reduction is exact; small groups
    // (a late, narrow feature map) do not need 512 threads.
    let threads = if cg * spatial >= 512 {
        512
    } else {
        (cg * spatial).next_power_of_two().clamp(1, 512) as u32
    };
    let cfg = LaunchConfig {
        grid_dim: stats_grid,
        block_dim: (threads, 1, 1),
        shared_mem_bytes: threads * 16,
    };
    launch!(dev.stream, &dev.kernels.group_norm_stats, cfg; x, &mut stats, &group_elems)
        .map_err(err)?;
    let mut out = alloc(x.len())?;
    let (total, c, spatial, cg, silu) = (
        x.len() as i64,
        c as i64,
        spatial as i64,
        cg as i64,
        i32::from(silu),
    );
    launch!(dev.stream, &dev.kernels.group_norm_apply, cfg_n(x.len()); x, &stats, w, b, &mut out, &c, &spatial, &cg, &eps, &silu, &total)
        .map_err(err)?;
    Ok(out)
}

// ---- weight-only FP8 (per-row scales) -------------------------------------

/// `[rows, cols]` f32 weight → E4M3 codes and one dequantization scale per row.
#[cfg(feature = "cuda")]
pub fn fp8_rows_quantize_device(
    w: &CudaSlice<f32>,
    rows: usize,
    cols: usize,
) -> Result<(CudaSlice<u8>, CudaSlice<f32>)> {
    let dev = ctx()?;
    if rows == 0 || cols == 0 || w.len() != rows * cols {
        return Err(err(format!(
            "fp8_rows_quantize: {} elements for [{rows}, {cols}]",
            w.len()
        )));
    }
    let mut scales = alloc(rows)?;
    let threads = cols.next_power_of_two().clamp(1, 256) as u32;
    let cfg = LaunchConfig {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: threads * 4,
    };
    let c = cols as i64;
    launch!(dev.stream, &dev.kernels.fp8_row_scales, cfg; w, &mut scales, &c).map_err(err)?;
    let mut q = unsafe { dev.stream.alloc::<u8>(rows * cols) }.map_err(err)?;
    let n = (rows * cols) as i64;
    launch!(dev.stream, &dev.kernels.fp8_rows_quantize, cfg_n(rows * cols); w, &scales, &mut q, &c, &n).map_err(err)?;
    Ok((q, scales))
}

// ---- MLX affine (group-64 INT8/6/4) ---------------------------------------

/// `[rows, cols]` f32 → packed affine codes and per-group scales/biases.
#[cfg(feature = "cuda")]
pub fn affine_quantize_device(
    w: &CudaSlice<f32>,
    rows: usize,
    cols: usize,
    bits: u8,
    group: usize,
) -> Result<(CudaSlice<u8>, CudaSlice<f32>, CudaSlice<f32>)> {
    let dev = ctx()?;
    let ng = super::affine::n_groups(cols, group)?;
    let pb = super::affine::packed_bytes(cols, bits)?;
    if w.len() != rows * cols {
        return Err(err(format!(
            "affine_quantize: {} elements for [{rows}, {cols}]",
            w.len()
        )));
    }
    let mut q = unsafe { dev.stream.alloc::<u8>((rows * pb).max(1)) }.map_err(err)?;
    let mut scales = alloc(rows * ng)?;
    let mut biases = alloc(rows * ng)?;
    let n = (rows * ng) as i64;
    let (c, b, g) = (cols as i64, bits as i64, group as i64);
    launch!(dev.stream, &dev.kernels.affine_quantize, cfg_n(rows * ng); w, &mut q, &mut scales, &mut biases, &c, &b, &g, &n)
        .map_err(err)?;
    Ok((q, scales, biases))
}

/// Packed affine codes → f32 weight.
#[cfg(feature = "cuda")]
pub fn affine_dequant_device(
    q: &CudaSlice<u8>,
    scales: &CudaSlice<f32>,
    biases: &CudaSlice<f32>,
    cols: usize,
    bits: u8,
    group: usize,
) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    let pb = super::affine::packed_bytes(cols, bits)?;
    if pb == 0 || q.len() % pb != 0 {
        return Err(err(format!(
            "affine_dequant: {} packed bytes, {pb} per row",
            q.len()
        )));
    }
    let rows = q.len() / pb;
    let n = rows * cols;
    let mut out = alloc(n.max(1))?;
    let (c, b, g, nn) = (cols as i64, bits as i64, group as i64, n as i64);
    launch!(dev.stream, &dev.kernels.affine_dequant, cfg_n(n); q, scales, biases, &mut out, &c, &b, &g, &nn).map_err(err)?;
    Ok(out)
}

/// Fused `X[m,k] @ W[n,k]ᵀ` with in-tile affine dequant. Does not materialize W.
#[cfg(feature = "cuda")]
pub fn affine_gemm_device(
    x: &CudaSlice<f32>,
    q: &CudaSlice<u8>,
    scales: &CudaSlice<f32>,
    biases: &CudaSlice<f32>,
    m: usize,
    n: usize,
    k: usize,
    bits: u8,
    group: usize,
) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    if group == 0 || k % group != 0 {
        return Err(err(format!(
            "affine_gemm: k={k} not divisible by group {group}"
        )));
    }
    if x.len() != m * k {
        return Err(err(format!(
            "affine_gemm: {} activations for [{m}, {k}]",
            x.len()
        )));
    }
    let mut c = alloc((m * n).max(1))?;
    let cfg = LaunchConfig {
        grid_dim: (n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let (mm, nn, kk, b, g) = (m as i64, n as i64, k as i64, bits as i64, group as i64);
    launch!(
        dev.stream, &dev.kernels.affine_w16_gemm, cfg;
        x, q, scales, biases, &mut c, &mm, &nn, &kk, &b, &g
    )
    .map_err(err)?;
    Ok(c)
}

/// Packed W4A4 GEMM: uploads activation packs, dequants both sides in-tile.
#[cfg(feature = "cuda")]
pub fn nvfp4_gemm_device(
    a_packed: &[u8],
    a_scales: &[u8],
    a_decode: f32,
    w_packed: &CudaSlice<u8>,
    w_scales: &CudaSlice<u8>,
    w_decode: &CudaSlice<f32>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    if k == 0 || !k.is_multiple_of(16) {
        return Err(err(format!("nvfp4 gemm: k={k} is not a multiple of 16")));
    }
    if a_packed.len() != m * (k / 2) || a_scales.len() != m * (k / 16) {
        return Err(err(format!(
            "nvfp4 gemm: A pack {} / scales {} for [{m}, {k}]",
            a_packed.len(),
            a_scales.len()
        )));
    }
    let ap = dev.stream.memcpy_stod(a_packed).map_err(err)?;
    let ascales = dev.stream.memcpy_stod(a_scales).map_err(err)?;
    let mut c = alloc((m * n).max(1))?;
    let cfg = LaunchConfig {
        grid_dim: (n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let (mm, nn, kk) = (m as i64, n as i64, k as i64);
    launch!(
        dev.stream, &dev.kernels.nvfp4_w4a4_gemm, cfg;
        &ap, &ascales, w_packed, w_scales, w_decode, &mut c, &mm, &nn, &kk, &a_decode
    )
    .map_err(err)?;
    Ok(c)
}

/// Device reconstruct (quantize + dequant) for [`super::nvfp4::dequant_beforehand`].
/// `rule`: TransformerEngine static_6 / static_4 / FourOverSix MSE.
#[cfg(feature = "cuda")]
pub fn nvfp4_reconstruct_device(
    x: &CudaSlice<f32>,
    rows: usize,
    cols: usize,
    rule: fastvideo_models::nvfp4::ScaleRule,
) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    if cols == 0 || !cols.is_multiple_of(16) {
        return Err(err(format!(
            "nvfp4 reconstruct: cols {cols} is not a multiple of 16"
        )));
    }
    if x.len() != rows * cols {
        return Err(err(format!(
            "nvfp4 reconstruct: {} elements for [{rows}, {cols}]",
            x.len()
        )));
    }
    let n = x.len() as i64;
    let mut amax = dev.stream.alloc_zeros::<f32>(1).map_err(err)?;
    let blocks = x.len().div_ceil(256).clamp(1, 1024) as u32;
    let cfg_amax = LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 256 * 4,
    };
    launch!(dev.stream, &dev.kernels.amax_abs, cfg_amax; x, &mut amax, &n).map_err(err)?;
    let n_blocks = rows * (cols / 16);
    let mut out = alloc((rows * cols).max(1))?;
    let rule_i = match rule {
        fastvideo_models::nvfp4::ScaleRule::Static6 => 0i32,
        fastvideo_models::nvfp4::ScaleRule::Static4 => 1,
        fastvideo_models::nvfp4::ScaleRule::Mse => 2,
    };
    let (rr, cc) = (rows as i64, cols as i64);
    launch!(
        dev.stream, &dev.kernels.nvfp4_reconstruct, cfg_n(n_blocks.max(1));
        x, &mut out, &amax, &rr, &cc, &rule_i
    )
    .map_err(err)?;
    Ok(out)
}

/// Tile-IR W4A4 GEMM (oxide f32-out cubin). Default **off**
/// ([`fastvideo_models::nvfp4::ENV_OXIDE_GEMM`]). The kernel takes one
/// scalar `alpha`, so a weight whose rows carry different decode factors
/// (fused prefixes) is refused and the caller falls back. Feature `oxide`.
#[cfg(feature = "oxide")]
#[allow(clippy::too_many_arguments)]
pub fn nvfp4_oxide_gemm_device(
    a_packed: &[u8],
    a_scales: &[u8],
    a_decode: f32,
    w_packed: &CudaSlice<u8>,
    w_scales: &CudaSlice<u8>,
    w_decode: &CudaSlice<f32>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<CudaSlice<f32>> {
    use cudarc::driver::{DevicePtr, DevicePtrMut};
    if !fastvideo_models::nvfp4::oxide_gemm_enabled() {
        return Err(err("nvfp4 oxide gemm: FASTVIDEO_NVFP4_OXIDE_GEMM is off"));
    }
    let dev = ctx()?;
    let variants = super::nvfp4_gemm::oxide_variants("f32")?;
    let g = variants
        .iter()
        .find(|g| super::nvfp4_gemm::oxide_fits(g, m, n, k).is_ok())
        .ok_or_else(|| {
            err(format!(
                "nvfp4 oxide gemm: no f32 Tile-IR cubin for sm_{}{} fits m={m} n={n} k={k}",
                dev.sm_major, dev.sm_minor
            ))
        })?;
    if a_packed.len() != m * (k / 2) || a_scales.len() != m * (k / 16) {
        return Err(err(format!(
            "nvfp4 oxide gemm: A pack {} / scales {} for [{m}, {k}]",
            a_packed.len(),
            a_scales.len()
        )));
    }
    let decode = dev.stream.memcpy_dtov(w_decode).map_err(err)?;
    let w_dec = decode.first().copied().unwrap_or(0.0);
    if decode.len() != n || decode.iter().any(|&v| v != w_dec) {
        return Err(err(
            "nvfp4 oxide gemm: per-row weight decode factors differ",
        ));
    }
    let ap = dev.stream.memcpy_stod(a_packed).map_err(err)?;
    let ascales = dev.stream.memcpy_stod(a_scales).map_err(err)?;
    let mut c = alloc((m * n).max(1))?;
    {
        let (zp, _z) = c.device_ptr_mut(&dev.stream);
        let (xp, _x) = ap.device_ptr(&dev.stream);
        let (yp, _y) = w_packed.device_ptr(&dev.stream);
        let (xs, _xs) = ascales.device_ptr(&dev.stream);
        let (ys, _ys) = w_scales.device_ptr(&dev.stream);
        unsafe {
            super::nvfp4_gemm::oxide_gemm(g, zp, xp, yp, xs, ys, m, n, k, a_decode * w_dec)?;
        }
    }
    Ok(c)
}

/// Packed NVFP4 rows → FP32. `decode[row] = amax / (e2m1_max * e4m3_max)`.
#[cfg(feature = "cuda")]
pub fn nvfp4_kv_dequant_device(
    packed: &CudaSlice<u8>,
    scales: &CudaSlice<u8>,
    decode: &CudaSlice<f32>,
    rows: usize,
    cols: usize,
) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    if cols == 0 || !cols.is_multiple_of(16) {
        return Err(err(format!(
            "nvfp4 kv: cols {cols} is not a multiple of 16"
        )));
    }
    if packed.len() != rows * (cols / 2)
        || scales.len() != rows * (cols / 16)
        || decode.len() != rows
    {
        return Err(err(format!(
            "nvfp4 kv: pack {} scales {} decode {} for [{rows}, {cols}]",
            packed.len(),
            scales.len(),
            decode.len()
        )));
    }
    let mut out = alloc((rows * cols).max(1))?;
    let (rr, cc) = (rows as i64, cols as i64);
    launch!(
        dev.stream, &dev.kernels.nvfp4_kv_dequant, cfg_n(rows * cols);
        packed, scales, decode, &mut out, &rr, &cc
    )
    .map_err(err)?;
    Ok(out)
}

/// E4M3 codes with per-row scales → a bfloat16 weight, for the bf16 GEMM.
#[cfg(feature = "cuda")]
pub fn fp8_rows_dequant_bf16_device(
    q: &CudaSlice<u8>,
    scales: &CudaSlice<f32>,
    cols: usize,
) -> Result<CudaSlice<half::bf16>> {
    let dev = ctx()?;
    if cols == 0 || q.len() != scales.len() * cols {
        return Err(err(format!(
            "fp8_rows_dequant: {} codes for {} rows of {cols}",
            q.len(),
            scales.len()
        )));
    }
    let mut out = unsafe { dev.stream.alloc::<half::bf16>(q.len().max(1)) }.map_err(err)?;
    let (c, n) = (cols as i64, q.len() as i64);
    launch!(dev.stream, &dev.kernels.fp8_rows_dequant_bf16, cfg_n(q.len()); q, scales, &mut out, &c, &n).map_err(err)?;
    Ok(out)
}

// ---- frame output --------------------------------------------------------

/// `[frames, 3, h, w]` planar f32 → `[frames, h, w, 3]` interleaved u8 on the
/// device, then one copy down. `byte = trunc(clamp(x * a + b, 0, 255))`.
///
/// The host used to do this per pixel from a 4x larger f32 copy; on the device
/// it is one elementwise launch and the transfer is 3 bytes per pixel.
#[cfg(feature = "cuda")]
pub fn pack_rgb_u8_device(
    x: &CudaSlice<f32>,
    frames: usize,
    h: usize,
    w: usize,
    a: f32,
    b: f32,
) -> Result<Vec<u8>> {
    let dev = ctx()?;
    let pixels = frames * h * w;
    let out = pack_rgb_u8_launch_device(x, frames, h, w, a, b)?;
    let host = dev.stream.memcpy_dtov(&out).map_err(err)?;
    super::stats::record_d2h(pixels * 3 / 4);
    Ok(host)
}

/// [`pack_rgb_u8_device`] without the copy down: the packed bytes stay on the
/// device (queued on the compute stream) for a caller that moves them off the
/// decode thread's critical path.
#[cfg(feature = "cuda")]
pub fn pack_rgb_u8_launch_device(
    x: &CudaSlice<f32>,
    frames: usize,
    h: usize,
    w: usize,
    a: f32,
    b: f32,
) -> Result<CudaSlice<u8>> {
    let dev = ctx()?;
    let pixels = frames * h * w;
    if x.len() != pixels * 3 {
        return Err(err(format!(
            "pack_rgb_u8: {} elements is not [{frames}, 3, {h}, {w}]",
            x.len()
        )));
    }
    let mut out = unsafe { dev.stream.alloc::<u8>((pixels * 3).max(1)) }.map_err(err)?;
    let (fr, hh, ww) = (frames as i32, h as i32, w as i32);
    launch!(dev.stream, &dev.kernels.pack_rgb_u8, cfg_n(pixels); x, &mut out, &fr, &hh, &ww, &a, &b)
        .map_err(err)?;
    Ok(out)
}

// ---- the Real-ESRGAN compact upscaler (rt::esrgan) -------------------------

/// `x = prelu(x + bias[c], slope[c])` in place over `[n, c, inner]`: the
/// epilogue of the upscaler's convs. Twin: [`host::bias_prelu`].
#[cfg(feature = "cuda")]
pub fn bias_prelu_inplace_device(
    x: &mut CudaSlice<f32>,
    bias: &CudaSlice<f32>,
    slope: &CudaSlice<f32>,
    inner: usize,
) -> Result<()> {
    check(
        "bias_prelu",
        !bias.is_empty()
            && slope.len() == bias.len()
            && inner > 0
            && x.len().is_multiple_of(inner * bias.len()),
    )?;
    let dev = ctx()?;
    let (n, inner_i, period) = (x.len() as i64, inner as i64, bias.len() as i64);
    let cfg = cfg_n(x.len());
    launch!(dev.stream, &dev.kernels.bias_prelu_inplace, cfg; x, bias, slope, &n, &inner_i, &period)
        .map_err(err)
}

/// The upscaler's pixel shuffle, residual, clamp and rounding on the device
/// (see the kernel): `y` `[frames, 3·s², h, w]`, `base` the 8-bit input
/// `[frames, h, w, 3]`; interleaved RGB8 `[frames, h·s/down, w·s/down, 3]`
/// stays on the device. Twin: [`host::esrgan_pack_rgb8`].
#[cfg(feature = "cuda")]
pub fn esrgan_pack_rgb8_launch_device(
    y: &CudaSlice<f32>,
    base: &CudaSlice<u8>,
    frames: usize,
    h: usize,
    w: usize,
    s: usize,
    down: usize,
) -> Result<CudaSlice<u8>> {
    let plane = h * w;
    check(
        "esrgan_pack_rgb8",
        s > 0
            && down > 0
            && s.is_multiple_of(down)
            && y.len() == frames * 3 * s * s * plane
            && base.len() == frames * plane * 3,
    )?;
    let dev = ctx()?;
    let (oh, ow) = (h * s / down, w * s / down);
    let pixels = frames * oh * ow;
    let mut out = unsafe { dev.stream.alloc::<u8>((pixels * 3).max(1)) }.map_err(err)?;
    let a = [frames as i32, h as i32, w as i32, s as i32, down as i32];
    launch!(dev.stream, &dev.kernels.esrgan_pack_rgb8, cfg_n(pixels); y, base, &mut out, &a[0], &a[1], &a[2], &a[3], &a[4])
        .map_err(err)?;
    Ok(out)
}

/// [`esrgan_pack_rgb8_launch_device`] plus the one copy down.
#[cfg(feature = "cuda")]
pub fn esrgan_pack_rgb8_device(
    y: &CudaSlice<f32>,
    base: &CudaSlice<u8>,
    frames: usize,
    h: usize,
    w: usize,
    s: usize,
    down: usize,
) -> Result<Vec<u8>> {
    let dev = ctx()?;
    let out = esrgan_pack_rgb8_launch_device(y, base, frames, h, w, s, down)?;
    let host = dev.stream.memcpy_dtov(&out).map_err(err)?;
    super::stats::record_d2h(host.len() / 4);
    Ok(host)
}

// ---- FP8 E4M3 ------------------------------------------------------------

/// Dynamic per-tensor E4M3 quantization of an activation.
///
/// Returns the E4M3 bytes and a one-float device buffer holding the
/// dequantization `scale`, which is exactly what the GEMM's scale pointer
/// wants. Keeping the whole computation on the device means the amax never has
/// to come back to the host between the reduction and the matmul.
///
/// The scale is recomputed every call rather than calibrated once. That costs
/// one extra pass over the activation, and it is the conservative choice: a
/// stale calibration that under-estimates amax clips the tensor, and clipping
/// in a denoiser compounds across steps.
#[cfg(feature = "cuda")]
pub fn quantize_e4m3_device(a: &CudaSlice<f32>) -> Result<(CudaSlice<u8>, CudaSlice<f32>)> {
    let dev = ctx()?;
    let n = a.len() as i64;
    // amax_abs combines blocks with atomicMax, so the target must start at zero.
    let mut amax = dev.stream.alloc_zeros::<f32>(1).map_err(err)?;
    let blocks = a.len().div_ceil(256).clamp(1, 1024) as u32;
    let cfg = LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 256 * 4,
    };
    launch!(dev.stream, &dev.kernels.amax_abs, cfg; a, &mut amax, &n).map_err(err)?;

    let cfg1 = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };
    let (mut scale, mut inv) = (alloc(1)?, alloc(1)?);
    launch!(dev.stream, &dev.kernels.e4m3_scale_from_amax, cfg1; &amax, &mut scale, &mut inv)
        .map_err(err)?;

    let mut out = unsafe { dev.stream.alloc::<u8>(a.len().max(1)) }.map_err(err)?;
    launch!(dev.stream, &dev.kernels.quantize_e4m3, cfg_n(a.len()); a, &mut out, &inv, &n)
        .map_err(err)?;
    Ok((out, scale))
}

/// E4M3 bytes back to f32, for checking the quantizer against the host
/// reference in the kernels tier.
#[cfg(feature = "cuda")]
pub fn dequantize_e4m3_device(a: &CudaSlice<u8>, scale: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    let n = a.len() as i64;
    let mut out = alloc(a.len().max(1))?;
    launch!(dev.stream, &dev.kernels.dequantize_e4m3, cfg_n(a.len()); a, &mut out, scale, &n)
        .map_err(err)?;
    Ok(out)
}

#[cfg(test)]
mod tma_layout {
    /// Mirrors `mma_swz_tma` in kernels.cu: two 64-col 128B-swizzled panels.
    fn mma_swz_tma(row: u32, col: u32) -> u32 {
        let panel = col >> 6;
        let c = col & 63;
        panel * (64 * 128) + row * 128 + (((c >> 3) ^ (row & 7)) << 4) + ((c & 7) << 1)
    }

    #[test]
    fn tma_swizzle_spreads_an_8_row_ldmatrix_across_banks() {
        for col in [0u32, 8, 16, 32, 48, 64, 80, 112] {
            let banks: Vec<u32> = (0..8).map(|r| (mma_swz_tma(r, col) / 4) % 32).collect();
            assert!(
                banks.iter().any(|&b| b != banks[0]),
                "col {col} collapsed to one bank: {banks:?}"
            );
        }
    }

    #[test]
    fn tma_swizzle_panels_do_not_overlap() {
        assert!(mma_swz_tma(63, 63) < 64 * 128);
        assert_eq!(mma_swz_tma(0, 64), 64 * 128);
        assert!(mma_swz_tma(63, 127) < 2 * 64 * 128);
    }
}

#[cfg(test)]
mod sol_splits {
    use super::sol_splits_for;

    #[test]
    fn auto_never_splits_a_grid_that_fills_the_gpu() {
        // LTX 1080p 20 s / 4K / 512p and H3 768p on 188 SMs: many waves.
        for (nt, bh) in [(1945, 32), (2040, 32), (96, 32), (590, 56)] {
            assert_eq!(sol_splits_for(nt, bh, 188, "auto"), 1, "{nt}x{bh}");
        }
    }

    #[test]
    fn auto_splits_small_grids_within_route_groups() {
        // 256 blocks (4 route groups), one head: 256 CTAs << 4 * 188.
        assert_eq!(sol_splits_for(256, 1, 188, "auto"), 4);
        // Only two route groups: at most two splits.
        assert_eq!(sol_splits_for(100, 1, 188, "auto"), 2);
        // One route group: never split.
        assert_eq!(sol_splits_for(64, 1, 188, "auto"), 1);
        // Between one and two waves: two.
        assert_eq!(sol_splits_for(256, 2, 188, "auto"), 2);
    }

    #[test]
    fn explicit_splits_are_clamped_to_route_groups() {
        assert_eq!(sol_splits_for(1945, 32, 188, "4"), 4);
        assert_eq!(sol_splits_for(129, 1, 188, "4"), 2); // 3 groups -> 2
        assert_eq!(sol_splits_for(10, 1, 188, "2"), 1);
        assert_eq!(sol_splits_for(10, 1, 188, "1"), 1);
    }
}

#[cfg(test)]
mod swiglu {
    #[test]
    fn swiglu_value_first_is_v_times_silu_g() {
        let half = 4;
        let x: Vec<f32> = (0..2 * 2 * half)
            .map(|i| (i as f32 * 0.3 - 1.1).sin())
            .collect();
        let got = super::host::swiglu_value_first(&x, half);
        for i in 0..got.len() {
            let row = i / half;
            let col = i % half;
            let want = x[row * 2 * half + col] * super::host::silu(x[row * 2 * half + half + col]);
            assert!((got[i] - want).abs() < 1e-6, "i={i}");
        }
    }
}

// ==== region: sol ====
#[cfg(feature = "cuda")]
fn sol_reduce_threads(dim: usize) -> u32 {
    dim.max(1).next_power_of_two().clamp(32, 256) as u32
}

#[cfg(feature = "cuda")]
fn sol_partials_cfg(tokens: usize, bh: usize, dim: usize) -> LaunchConfig {
    let threads = sol_reduce_threads(dim);
    LaunchConfig {
        grid_dim: (tokens.max(1) as u32, bh.max(1) as u32, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: threads * std::mem::size_of::<f32>() as u32,
    }
}

/// Sum-pool per sequential 64-token block. Pair with [`vsa_tile_mean_device`].
#[cfg(feature = "cuda")]
pub fn sol_tile_sum_device(
    x: &CudaSlice<f32>,
    plan: &VsaPlanDev,
    bh: usize,
    seq: usize,
    dim: usize,
) -> Result<CudaSlice<f32>> {
    check("sol_tile_sum", x.len() == bh * seq * dim && dim > 0)?;
    let dev = ctx()?;
    let mut out = alloc(bh * plan.num_tiles * dim)?;
    let cfg = LaunchConfig {
        grid_dim: (plan.num_tiles as u32, bh as u32, 1),
        block_dim: (dim.min(256) as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let (seq_i, dim_i) = (seq as i64, dim as i32);
    let (nt, te) = (plan.num_tiles as i32, plan.tile_elems as i32);
    launch!(dev.stream, &dev.kernels.sol_tile_sum, cfg;
        x, &plan.slot_src, &plan.block_sizes, &mut out, &seq_i, &dim_i, &nt, &te)
    .map_err(err)?;
    Ok(out)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn sol_alloc_partials(
    bh: usize,
    tokens: usize,
    dim: usize,
) -> Result<(CudaSlice<f32>, CudaSlice<f32>, CudaSlice<f32>)> {
    Ok((
        fill_device(bh * tokens, f32::NEG_INFINITY)?,
        fill_device(bh * tokens, 0.0)?,
        fill_device(bh * tokens * dim, 0.0)?,
    ))
}

/// Head dim the fused Sol kernels are built for (`MMA_DIM`).
pub const SOL_HEAD_DIM: usize = 128;

/// bf16 operands and routing inputs written by the three Sol prep launches.
/// All buffers are per call and stay on the device.
#[cfg(feature = "cuda")]
pub struct SolPrepDev {
    /// `[bh, T, 128]` bf16 (RNE) copies of Q/K/V (f32 inputs only; for
    /// bf16 inputs these are 1-element dummies and the inputs are used).
    pub qb: CudaSlice<half::bf16>,
    pub kb: CudaSlice<half::bf16>,
    pub vb: CudaSlice<half::bf16>,
    /// `[bh, NT, 128]` bf16 pooled keys (mean over live rows) / values (sum).
    pub kc: CudaSlice<half::bf16>,
    pub vc: CudaSlice<half::bf16>,
    /// `[bh, 2, 128]` f32 `(mu, var)` of the Kc rows.
    pub kstat: CudaSlice<f32>,
    /// `[bh, 128, 128]` bf16 `bf16(KcᵀKc)/NT`, `thresh_type=exact` only.
    pub km: Option<CudaSlice<half::bf16>>,
    /// `[bh, NT]` f32 routing thresholds (log2-score units).
    pub thr: CudaSlice<f32>,
    pub bh: usize,
    pub tokens: usize,
    pub nt: usize,
}

/// Fused forward outputs. `out` is f32 BHSD `[bh, T, 128]`.
#[cfg(feature = "cuda")]
pub struct SolFwdDev {
    pub out: CudaSlice<f32>,
    /// `[bh, T]` natural-log LSE when requested.
    pub lse: Option<CudaSlice<f32>>,
    /// `[bh, NT, 2 * G]` route ballots (bit `b` of word `2g + w` = KV block
    /// `64g + 32w + b` exact) when requested.
    pub route: Option<CudaSlice<u32>>,
}

#[cfg(feature = "cuda")]
fn sol_geometry(what: &str, len: usize, bh: usize, tokens: usize, dim: usize) -> Result<()> {
    check(what, len == bh * tokens * dim && tokens > 0 && bh > 0)?;
    if dim != SOL_HEAD_DIM {
        return Err(TensorError::Message(format!(
            "{what}: the fused Sol kernel needs head_dim {SOL_HEAD_DIM}, got {dim}"
        )));
    }
    if bh > 65_535 {
        return Err(TensorError::Message(format!(
            "{what}: batch*heads {bh} exceeds the grid-y limit"
        )));
    }
    Ok(())
}

/// Sol prep: `sol_prep_kv` (K/V → bf16 + Kc/Vc), `sol_prep_kstats`
/// (+ `sol_prep_kgram` for exact thresholds) and `sol_prep_q` (Q → bf16 +
/// thresholds). Three or four launches, each reading its f32 source once.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn sol_prep_device(
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    bh: usize,
    tokens: usize,
    dim: usize,
    tau: f32,
    scale: f32,
    thresh: fastvideo_models::sol_attn::SolThresh,
) -> Result<SolPrepDev> {
    for (name, x) in [("sol_prep q", q), ("sol_prep k", k), ("sol_prep v", v)] {
        sol_geometry(name, x.len(), bh, tokens, dim)?;
    }
    let p = super::quant::ptr;
    sol_prep_raw(p(q), p(k), p(v), false, bh, tokens, dim, tau, scale, thresh)
}

/// [`sol_prep_device`] on bf16 q/k/v (bf16 activations): the prep kernels
/// read the bf16 bits directly — rounding a bf16 value is the identity, so
/// the result is the f32 path's bit for bit, without widening copies.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn sol_prep_device_bf16(
    q: &CudaSlice<half::bf16>,
    k: &CudaSlice<half::bf16>,
    v: &CudaSlice<half::bf16>,
    bh: usize,
    tokens: usize,
    dim: usize,
    tau: f32,
    scale: f32,
    thresh: fastvideo_models::sol_attn::SolThresh,
) -> Result<SolPrepDev> {
    for (name, n) in [
        ("sol_prep q", q.len()),
        ("sol_prep k", k.len()),
        ("sol_prep v", v.len()),
    ] {
        sol_geometry(name, n, bh, tokens, dim)?;
    }
    let p = super::quant::ptr;
    sol_prep_raw(p(q), p(k), p(v), true, bh, tokens, dim, tau, scale, thresh)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn sol_prep_raw(
    q: u64,
    k: u64,
    v: u64,
    in16: bool,
    bh: usize,
    tokens: usize,
    dim: usize,
    tau: f32,
    scale: f32,
    thresh: fastvideo_models::sol_attn::SolThresh,
) -> Result<SolPrepDev> {
    use fastvideo_models::sol_attn::{num_blocks, SolThresh, LOG2_E};
    let in16_i = i32::from(in16);
    let dev = ctx()?;
    let nt = num_blocks(tokens);
    let n_tok = bh * tokens * dim;
    let n_blk = bh * nt * dim;
    let bf = |n: usize| unsafe { dev.stream.alloc::<half::bf16>(n.max(1)) }.map_err(err);
    // bf16 inputs are read in place by the forward: no copies (1-element
    // dummies keep the kernel arguments valid; the kernels skip the writes).
    let n_copy = if in16 { 1 } else { n_tok };
    let (mut qb, mut kb, mut vb) = (bf(n_copy)?, bf(n_copy)?, bf(n_copy)?);
    let (mut kc, mut vc) = (bf(n_blk)?, bf(n_blk)?);
    let mut kstat = alloc(bh * 2 * dim)?;
    let mut thr = alloc(bh * nt)?;
    let (t_i, nt_i) = (tokens as i32, nt as i32);
    let per_block = LaunchConfig {
        grid_dim: (nt as u32, bh as u32, 1),
        block_dim: (SOL_HEAD_DIM as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    launch!(dev.stream, &dev.kernels.sol_prep_kv, per_block;
        &k, &v, &mut kb, &mut vb, &mut kc, &mut vc, &t_i, &nt_i, &in16_i)
    .map_err(err)?;
    let per_head = LaunchConfig {
        grid_dim: (bh as u32, 1, 1),
        block_dim: (SOL_HEAD_DIM as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    launch!(dev.stream, &dev.kernels.sol_prep_kstats, per_head; &kc, &mut kstat, &nt_i)
        .map_err(err)?;
    let exact = thresh == SolThresh::Exact;
    let km = if exact {
        let mut km = bf(bh * dim * dim)?;
        let cfg = LaunchConfig {
            grid_dim: (bh as u32, (SOL_HEAD_DIM / 16) as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        launch!(dev.stream, &dev.kernels.sol_prep_kgram, cfg; &kc, &mut km, &nt_i).map_err(err)?;
        Some(km)
    } else {
        None
    };
    // cudarc cannot pass a null pointer: diag mode hands P3 a 1-element dummy.
    let km_dummy;
    let km_arg = match &km {
        Some(m) => m,
        None => {
            km_dummy = bf(1)?;
            &km_dummy
        }
    };
    let sl2 = scale * LOG2_E;
    let exact_i = i32::from(exact);
    launch!(dev.stream, &dev.kernels.sol_prep_q, per_block;
        &q, &mut qb, &kstat, km_arg, &mut thr, &t_i, &nt_i, &tau, &sl2, &exact_i, &in16_i)
    .map_err(err)?;
    Ok(SolPrepDev {
        qb,
        kb,
        vb,
        kc,
        vc,
        kstat,
        km,
        thr,
        bh,
        tokens,
        nt,
    })
}

/// Which fused Sol forward kernel runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolKernel {
    /// `sol_mma_fwd`: four MMA warps that also issue every cp.async and
    /// meet at CTA barriers (the CuTe sm120 skeleton, sm80+).
    V1,
    /// `sol_mma_fwd_x4`: V1 with ldmatrix.x4 feeding two mmas per load.
    /// Bit-identical to V1.
    X4,
    /// `sol_mma_fwd_x4f`: X4 with `ex2.approx.ftz` for exp2, the CuTe
    /// kernel's `cute.math.exp2(fastmath=True)`. Within exp2's 2 ulp of V1.
    X4f,
    /// `sol_mma_fwd2`: one cp.async producer warp + four MMA warps over
    /// mbarriers, optional KV splits (sm90+). Bit-identical to V1 at one
    /// split.
    Ws,
}

/// `FASTVIDEO_SOL_KERNEL=v1|ws|auto`. `auto` takes [`sol_ws_default`] on
/// sm90+ and V1 below (the producer/consumer mbarriers need sm90).
#[cfg(feature = "cuda")]
pub fn sol_kernel_choice(sm_major: i32) -> SolKernel {
    // The kernel seam (`[kernels] sol_attention`, else `FASTVIDEO_SOL_KERNEL`).
    match fastvideo_models::techniques::kernels::choice(
        fastvideo_models::techniques::kernels::KernelOp::SolAttention,
    )
    .as_str()
    {
        "v1" => SolKernel::V1,
        "x4" => SolKernel::X4,
        "x4f" => SolKernel::X4f,
        "ws" if sm_major >= 9 => SolKernel::Ws,
        _ if sm_major >= 9 && sol_ws_default() => SolKernel::Ws,
        _ => sol_default_kernel(),
    }
}

/// The `auto` kernel: X4f. Bit-identical to V1 on every `attn2_parity`
/// case and 7-8% faster on RTX PRO 6000 (LTX-2.5 1080p 20 s stage 2, tau
/// 1.0: 136.9 vs 147.8 ms; sol-engine's CuTe kernel 135.5 ms).
/// `FASTVIDEO_SOL_KERNEL=v1` restores the original.
pub fn sol_default_kernel() -> SolKernel {
    SolKernel::X4f
}

/// Whether `auto` picks the warp-specialised kernel.
pub fn sol_ws_default() -> bool {
    false
}

/// KV splits for an `nt` x `bh` grid on `sms` SMs: `env` is
/// `FASTVIDEO_SOL_SPLITS` (1, 2 or 4) or `auto`. Auto splits only when the
/// unsplit grid is under two waves of two CTAs per SM, i.e. when the grid
/// alone cannot fill the GPU (sol-engine's own `auto` splits only on sm90
/// and only at >= 64k tokens, `sol_attn_backend.py:94-106`). Each split
/// needs at least one 64-block route group; splits are 1, 2 or 4.
pub fn sol_splits_for(nt: usize, bh: usize, sms: usize, env: &str) -> usize {
    let groups = nt.div_ceil(fastvideo_models::sol_attn::ROUTE_GROUP).max(1);
    let want = match env {
        "1" => 1,
        "2" => 2,
        "4" => 4,
        _ => {
            let ctas = nt * bh;
            let fill = 4 * sms.max(1);
            if ctas >= fill {
                1
            } else if ctas * 2 >= fill {
                2
            } else {
                4
            }
        }
    };
    match want.min(groups) {
        0 | 1 => 1,
        2 | 3 => 2,
        _ => 4,
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn sm_count(dev: &super::device::DeviceContext) -> usize {
    use cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT;
    dev.ctx
        .attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        .map(|n| n.max(1) as usize)
        .unwrap_or(1)
}

/// Output of [`sol_fwd_core`]: f32 or bf16 BHSD `[bh, T, 128]`.
#[cfg(feature = "cuda")]
pub enum SolOut {
    F32(CudaSlice<f32>),
    Bf16(CudaSlice<half::bf16>),
}

/// Explicit kernel / split choice (`None` = the env / auto policy).
#[derive(Clone, Copy, Debug, Default)]
pub struct SolFwdPick {
    pub kernel: Option<SolKernel>,
    pub splits: Option<usize>,
}

/// Forward outputs of [`sol_fwd_core`]: output, optional LSE and route ballots.
#[cfg(feature = "cuda")]
pub type SolCoreOut = (SolOut, Option<CudaSlice<f32>>, Option<CudaSlice<u32>>);

/// One fused Sol forward on bf16 operands `qb`/`kb`/`vb` (the prep's copies,
/// or the caller's own bf16 buffers) and the prep's pooled blocks and
/// thresholds. `sink_blocks` is the single sink KV-block range `[lo, hi)`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn sol_fwd_core(
    qb: &CudaSlice<half::bf16>,
    kb: &CudaSlice<half::bf16>,
    vb: &CudaSlice<half::bf16>,
    prep: &SolPrepDev,
    scale: f32,
    sink_blocks: (usize, usize),
    out_bf16: bool,
    want_lse: bool,
    want_route: bool,
    pick: SolFwdPick,
) -> Result<SolCoreOut> {
    use fastvideo_models::sol_attn::{LOG2_E, ROUTE_GROUP};
    let dev = ctx()?;
    check("sol_mma_fwd needs sm80+ (bf16 mma.sync)", dev.sm_major >= 8)?;
    let (bh, tokens, nt) = (prep.bh, prep.tokens, prep.nt);
    let groups = nt.div_ceil(ROUTE_GROUP);
    let n_out = bh * tokens * SOL_HEAD_DIM;
    let mut out = alloc(if out_bf16 { 1 } else { n_out })?;
    let mut out16 = unsafe {
        dev.stream
            .alloc::<half::bf16>(if out_bf16 { n_out } else { 1 })
    }
    .map_err(err)?;
    let mut lse = alloc(if want_lse { bh * tokens } else { 1 })?;
    let mut route = unsafe {
        dev.stream
            .alloc::<u32>(if want_route { bh * nt * 2 * groups } else { 1 })
    }
    .map_err(err)?;
    let (lo, hi) = if sink_blocks.0 < sink_blocks.1 {
        (sink_blocks.0.min(nt), sink_blocks.1.min(nt))
    } else {
        (nt, nt)
    };
    let kernel = match pick.kernel {
        Some(SolKernel::Ws) if dev.sm_major >= 9 => SolKernel::Ws,
        Some(SolKernel::Ws) => SolKernel::V1,
        Some(k) => k,
        None => sol_kernel_choice(dev.sm_major),
    };
    let (is16, has_lse, has_dbg) = (
        i32::from(out_bf16),
        i32::from(want_lse),
        i32::from(want_route),
    );
    let (t_i, nt_i, lo_i, hi_i) = (tokens as i32, nt as i32, lo as i32, hi as i32);
    let sl2 = scale * LOG2_E;
    match kernel {
        SolKernel::V1 | SolKernel::X4 | SolKernel::X4f => {
            let func = match kernel {
                SolKernel::X4 => &dev.kernels.sol_mma_fwd_x4,
                SolKernel::X4f => &dev.kernels.sol_mma_fwd_x4f,
                _ => &dev.kernels.sol_mma_fwd,
            };
            let cfg = LaunchConfig {
                grid_dim: (nt as u32, bh as u32, 1),
                block_dim: (128, 1, 1),
                // Static shared memory (34.4 KB): two CTAs per SM, no opt-in.
                shared_mem_bytes: 0,
            };
            launch!(dev.stream, func, cfg;
                qb, kb, vb, &prep.kc, &prep.vc, &prep.thr,
                &mut out, &mut out16, &is16, &mut lse, &has_lse, &mut route, &has_dbg,
                &t_i, &nt_i, &lo_i, &hi_i, &sl2)
            .map_err(err)?;
        }
        SolKernel::Ws => {
            let env = crate::rt::envflag::string_flag("FASTVIDEO_SOL_SPLITS", "auto");
            let splits = match pick.splits {
                Some(s) => sol_splits_for(nt, bh, 1, &s.to_string()),
                None => sol_splits_for(nt, bh, sm_count(&dev), &env),
            };
            let rows = bh * tokens;
            let (mut part_o, mut part_lse) = if splits > 1 {
                (alloc(splits * rows * SOL_HEAD_DIM)?, alloc(splits * rows)?)
            } else {
                (alloc(1)?, alloc(1)?)
            };
            let cfg = LaunchConfig {
                grid_dim: (nt as u32, bh as u32, splits as u32),
                // Four MMA warps + one cp.async producer warp; 34.4 KB static.
                block_dim: (160, 1, 1),
                shared_mem_bytes: 0,
            };
            let splits_i = splits as i32;
            launch!(dev.stream, &dev.kernels.sol_mma_fwd2, cfg;
                qb, kb, vb, &prep.kc, &prep.vc, &prep.thr,
                &mut out, &mut out16, &is16, &mut lse, &has_lse, &mut route, &has_dbg,
                &t_i, &nt_i, &lo_i, &hi_i, &sl2, &splits_i, &mut part_o, &mut part_lse)
            .map_err(err)?;
            if splits > 1 {
                let cfg = LaunchConfig {
                    grid_dim: (rows.div_ceil(4) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                let rows_i = rows as i64;
                launch!(dev.stream, &dev.kernels.sol_split_combine, cfg;
                    &part_o, &part_lse, &splits_i, &rows_i,
                    &mut out, &mut out16, &is16, &mut lse, &has_lse)
                .map_err(err)?;
            }
        }
    }
    let o = if out_bf16 {
        SolOut::Bf16(out16)
    } else {
        SolOut::F32(out)
    };
    Ok((o, want_lse.then_some(lse), want_route.then_some(route)))
}

/// Fused Sol forward on the prep's bf16 copies (`sol_mma_fwd` or
/// `sol_mma_fwd2`, see [`sol_kernel_choice`]): one CTA per (64-query tile,
/// head). `sink_blocks` is the single sink KV-block range `[lo, hi)` (empty
/// when `lo >= hi`), see [`fastvideo_models::sol_attn::sink_blocks`].
#[cfg(feature = "cuda")]
pub fn sol_fwd_device(
    prep: &SolPrepDev,
    scale: f32,
    sink_blocks: (usize, usize),
    want_lse: bool,
    want_route: bool,
) -> Result<SolFwdDev> {
    sol_fwd_device_pick(
        prep,
        scale,
        sink_blocks,
        want_lse,
        want_route,
        SolFwdPick::default(),
    )
}

/// [`sol_fwd_device`] with an explicit kernel / split choice.
#[cfg(feature = "cuda")]
pub fn sol_fwd_device_pick(
    prep: &SolPrepDev,
    scale: f32,
    sink_blocks: (usize, usize),
    want_lse: bool,
    want_route: bool,
    pick: SolFwdPick,
) -> Result<SolFwdDev> {
    let (o, lse, route) = sol_fwd_core(
        &prep.qb,
        &prep.kb,
        &prep.vb,
        prep,
        scale,
        sink_blocks,
        false,
        want_lse,
        want_route,
        pick,
    )?;
    let SolOut::F32(out) = o else {
        return Err(TensorError::Message(
            "sol_fwd: expected an f32 output".into(),
        ));
    };
    Ok(SolFwdDev { out, lse, route })
}

/// Fused Sol-Attn on f32 BHSD `[bh, T, 128]` q/k/v: prep + forward,
/// four (five for exact thresholds) launches, no host traffic.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn sol_fused_device(
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    bh: usize,
    tokens: usize,
    dim: usize,
    p: &fastvideo_models::sol_attn::SolParams,
) -> Result<CudaSlice<f32>> {
    use fastvideo_models::sol_attn::sink_blocks;
    let dev = ctx()?;
    check(
        "sol-attn device path needs sm80+ (bf16 mma.sync)",
        dev.sm_major >= 8,
    )?;
    let prep = sol_prep_device(q, k, v, bh, tokens, dim, p.tau, p.scale, p.thresh)?;
    let sinks = sink_blocks(tokens, p.sink_start, p.sink_tokens);
    Ok(sol_fwd_device(&prep, p.scale, sinks, false, false)?.out)
}

/// Fused Sol-Attn on bf16 BHSD q/k/v with a bf16 output: the prep reads the
/// bf16 buffers without copying them (rounding bf16 is the identity), the
/// forward reads q/k/v in place and stores bf16 (RNE).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn sol_fused_device_bf16(
    q: &CudaSlice<half::bf16>,
    k: &CudaSlice<half::bf16>,
    v: &CudaSlice<half::bf16>,
    bh: usize,
    tokens: usize,
    dim: usize,
    p: &fastvideo_models::sol_attn::SolParams,
) -> Result<CudaSlice<half::bf16>> {
    sol_fused_device_bf16_pick(q, k, v, bh, tokens, dim, p, SolFwdPick::default())
}

/// [`sol_fused_device_bf16`] with an explicit kernel / split choice.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn sol_fused_device_bf16_pick(
    q: &CudaSlice<half::bf16>,
    k: &CudaSlice<half::bf16>,
    v: &CudaSlice<half::bf16>,
    bh: usize,
    tokens: usize,
    dim: usize,
    p: &fastvideo_models::sol_attn::SolParams,
    pick: SolFwdPick,
) -> Result<CudaSlice<half::bf16>> {
    use fastvideo_models::sol_attn::sink_blocks;
    let dev = ctx()?;
    check(
        "sol-attn device path needs sm80+ (bf16 mma.sync)",
        dev.sm_major >= 8,
    )?;
    let prep = sol_prep_device_bf16(q, k, v, bh, tokens, dim, p.tau, p.scale, p.thresh)?;
    let sinks = sink_blocks(tokens, p.sink_start, p.sink_tokens);
    let (o, _, _) = sol_fwd_core(q, k, v, &prep, p.scale, sinks, true, false, false, pick)?;
    match o {
        SolOut::Bf16(out) => Ok(out),
        SolOut::F32(_) => Err(TensorError::Message(
            "sol_fwd: expected a bf16 output".into(),
        )),
    }
}

/// Sol-Attn on device through the fused kernel (diag thresholds).
///
/// `sinks` are Python-style `(sink_start, sink_tokens)` spans (`None` start
/// = suffix). The kernel, like the reference, takes ONE contiguous sink
/// range: several spans are accepted only when their KV-block ranges merge
/// into one ([`fastvideo_models::sol_attn::merge_sink_spans`]); otherwise
/// this returns an error rather than change which blocks are exact.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn sol_attn_device(
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    batch: usize,
    heads: usize,
    tokens: usize,
    dim: usize,
    tau: f32,
    scale: f32,
    sinks: &[(Option<usize>, usize)],
) -> Result<CudaSlice<f32>> {
    use fastvideo_models::sol_attn::{merge_sink_spans, SolParams};
    let spans: Vec<(usize, usize)> = sinks
        .iter()
        .map(|&(start, len)| (start.unwrap_or(tokens.saturating_sub(len)), len))
        .collect();
    let (sink_start, sink_tokens) =
        merge_sink_spans(tokens, &spans).map_err(TensorError::Message)?;
    let p = SolParams {
        sink_start,
        sink_tokens,
        ..SolParams::diag(tau, scale)
    };
    sol_fused_device(q, k, v, batch * heads, tokens, dim, &p)
}

/// The previous multi-launch Sol pipeline (pool → f32 route GEMM → exact
/// lists → fine/coarse partials → LSE merge). Not used by any model: kept
/// only so a GPU regression test can exercise `sol_mma_attn_partials` /
/// `sol_lse_merge` after the m-units and m/l-store fixes. Needs a host-built
/// plan upload per call; use [`sol_attn_device`].
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn sol_attn_multipass_device(
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    batch: usize,
    heads: usize,
    tokens: usize,
    dim: usize,
    tau: f32,
    scale: f32,
    sinks: &[(Option<usize>, usize)],
) -> Result<CudaSlice<f32>> {
    use fastvideo_models::sol_attn::{sink_block_flags, LOG2_E};
    let bh = batch * heads;
    let n = tokens.div_ceil(fastvideo_models::sol_attn::BLOCK_SIZE);
    let (slot_src, block_sizes) = super::sol_ops::sequential_plan(tokens);
    let plan = vsa_plan_upload(
        &slot_src,
        &block_sizes,
        fastvideo_models::sol_attn::BLOCK_SIZE,
    )?;
    let kc = vsa_tile_mean_device(k, &plan, bh, tokens, dim)?;
    let vc = sol_tile_sum_device(v, &plan, bh, tokens, dim)?;
    let q_bar = vsa_tile_mean_device(q, &plan, bh, tokens, dim)?;
    let log2_scale = scale * LOG2_E;
    let mut scores = alloc(bh * tokens * n)?;
    super::device::matmul_linear_wt_strided_batched_f32(
        q,
        &kc,
        &mut scores,
        bh,
        tokens,
        dim,
        n,
        log2_scale,
    )
    .map_err(err)?;
    let thresh = sol_diag_threshold_device(&q_bar, &kc, bh, n, dim, tau, scale)?;
    let flags = sink_block_flags(tokens, sinks);
    let lists = sol_exact_lists_device(&scores, &thresh, &flags, &plan, bh, tokens, n)?;
    let (fine_m, fine_l, fine_acc) =
        sol_fine_or_mma(q, k, v, &lists, &plan, bh, tokens, dim, n, n, log2_scale, 1)?;
    let (coarse_m, coarse_l, coarse_acc) = sol_coarse_partials_device(
        q, &kc, &vc, &lists, &plan, bh, tokens, dim, n, n, log2_scale, 1,
    )?;
    sol_lse_merge_device(
        &coarse_m,
        &coarse_l,
        &coarse_acc,
        &fine_m,
        &fine_l,
        &fine_acc,
        bh * tokens,
        dim,
        1,
    )
}

/// PISA on device: top-k of pooled scores, remainder + first-order term.
///
/// Head dim 128 on sm80+ (every PISA model: Wan 5B / A14B, LTX-2.3,
/// LingBot) runs the fused tensor-core route ([`pisa_fused_device`]);
/// anything else, or `FASTVIDEO_PISA_KERNEL=legacy`, the multi-launch
/// scalar route ([`pisa_attn_device_legacy`]).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn pisa_attn_device(
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    batch: usize,
    heads: usize,
    tokens: usize,
    dim: usize,
    sparsity: f64,
    scale: f32,
) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    let legacy = crate::rt::envflag::string_flag("FASTVIDEO_PISA_KERNEL", "fused") == "legacy";
    if !legacy && dim == SOL_HEAD_DIM && dev.sm_major >= 8 && batch * heads <= 65_535 {
        return pisa_fused_device(q, k, v, batch * heads, tokens, dim, sparsity, scale);
    }
    pisa_attn_device_legacy(q, k, v, batch, heads, tokens, dim, sparsity, scale)
}

/// Fused PISA (head dim 128, sm80+): the selection is the f32 score route
/// of [`fastvideo_models::pisa_attn::score_route_mask`] (pooled means,
/// `q_bar @ k_bar^T * scale`, top-`keep` per query block) packed into a
/// bitmap; `pisa_h_partial` / `pisa_h_reduce` build H_bar; then one
/// `pisa_mma_fwd` CTA per (64-query tile, head) runs the Sol mainloop on
/// bf16 operands (exact selected blocks, zeroth-order remainder, first-order
/// tail term). No host traffic but the block plan, no `[bh, T, dim]` f32
/// partials.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn pisa_fused_device(
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    bh: usize,
    tokens: usize,
    dim: usize,
    sparsity: f64,
    scale: f32,
) -> Result<CudaSlice<f32>> {
    use fastvideo_models::pisa_attn::keep_for_sparsity;
    use fastvideo_models::sol_attn::{num_blocks, SolThresh, LOG2_E, ROUTE_GROUP};
    for (name, x) in [("pisa q", q), ("pisa k", k), ("pisa v", v)] {
        sol_geometry(name, x.len(), bh, tokens, dim)?;
    }
    let dev = ctx()?;
    let n = num_blocks(tokens);
    let keep = keep_for_sparsity(n, sparsity).max(1);
    let words = 2 * n.div_ceil(ROUTE_GROUP);
    // Selection: f32 pooled means and scores, as the host oracle.
    let (slot_src, block_sizes) = super::sol_ops::sequential_plan(tokens);
    let plan = vsa_plan_upload(
        &slot_src,
        &block_sizes,
        fastvideo_models::sol_attn::BLOCK_SIZE,
    )?;
    let q_bar = vsa_tile_mean_device(q, &plan, bh, tokens, dim)?;
    let kc = vsa_tile_mean_device(k, &plan, bh, tokens, dim)?;
    let mut scores = alloc(bh * n * n)?;
    super::device::matmul_linear_wt_strided_batched_f32(
        &q_bar,
        &kc,
        &mut scores,
        bh,
        n,
        dim,
        n,
        scale,
    )
    .map_err(err)?;
    drop(q_bar);
    let lists = vsa_topk_device(&scores, bh * n, n, keep)?;
    drop(scores);
    let mut sel = dev.stream.alloc_zeros::<u32>(bh * n * words).map_err(err)?;
    let (rows_i, keep_i, words_i) = ((bh * n) as i64, keep as i32, words as i32);
    let cfg = LaunchConfig {
        grid_dim: ((bh * n) as u32, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    launch!(dev.stream, &dev.kernels.pisa_sel_bits, cfg;
        &lists, &mut sel, &rows_i, &keep_i, &words_i)
    .map_err(err)?;
    drop(lists);
    // H_bar (f32 partials over 16-block chunks, reduced in order, bf16).
    const H_BLOCKS: usize = 16;
    let chunks = n.div_ceil(H_BLOCKS);
    let mut part = alloc(bh * chunks * SOL_HEAD_DIM * SOL_HEAD_DIM)?;
    let (seq_i, n_i, chunks_i) = (tokens as i64, n as i32, chunks as i32);
    let cfg = LaunchConfig {
        grid_dim: (chunks as u32, bh as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    launch!(dev.stream, &dev.kernels.pisa_h_partial, cfg;
        k, v, &kc, &mut part, &seq_i, &n_i, &chunks_i)
    .map_err(err)?;
    drop(kc);
    let mut hbar = unsafe {
        dev.stream
            .alloc::<half::bf16>(bh * SOL_HEAD_DIM * SOL_HEAD_DIM)
    }
    .map_err(err)?;
    let cfg = LaunchConfig {
        grid_dim: ((SOL_HEAD_DIM * SOL_HEAD_DIM / 256) as u32, bh as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    launch!(dev.stream, &dev.kernels.pisa_h_reduce, cfg; &part, &mut hbar, &chunks_i, &n_i)
        .map_err(err)?;
    drop(part);
    // bf16 operands + pooled Kc (mean) / Vc (sum); the thresholds are unused.
    let prep = sol_prep_device(q, k, v, bh, tokens, dim, 0.0, scale, SolThresh::Diag)?;
    let mut out = alloc(bh * tokens * SOL_HEAD_DIM)?;
    let mut out16 = unsafe { dev.stream.alloc::<half::bf16>(1) }.map_err(err)?;
    let (is16, t_i, nt_i) = (0i32, tokens as i32, n as i32);
    let sl2 = scale * LOG2_E;
    let fo = pisa_first_order_weight(scale);
    let cfg = LaunchConfig {
        grid_dim: (n as u32, bh as u32, 1),
        block_dim: (128, 1, 1),
        // Static shared memory (the Sol forward's 34.4 KB): two CTAs per SM.
        shared_mem_bytes: 0,
    };
    launch!(dev.stream, &dev.kernels.pisa_mma_fwd, cfg;
        &prep.qb, &prep.kb, &prep.vb, &prep.kc, &prep.vc, &sel, &hbar,
        &mut out, &mut out16, &is16, &t_i, &nt_i, &sl2, &fo)
    .map_err(err)?;
    Ok(out)
}

/// Weight of PISA's first-order term: the softmax scale (the Taylor step of
/// the logit `scale * q.k`), or 0 with `FASTVIDEO_PISA_FIRST_ORDER=0`
/// (zeroth-order remainder only, `pisa_attn_head_zeroth`).
#[cfg(feature = "cuda")]
fn pisa_first_order_weight(scale: f32) -> f32 {
    if crate::rt::envflag::string_flag("FASTVIDEO_PISA_FIRST_ORDER", "1") == "0" {
        0.0
    } else {
        scale
    }
}

/// The multi-launch PISA route (scalar fine / coarse partials, one CTA per
/// query token): the fallback for head dims other than 128 and pre-sm80
/// GPUs. Tens of times slower than [`pisa_fused_device`] at video lengths.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn pisa_attn_device_legacy(
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    batch: usize,
    heads: usize,
    tokens: usize,
    dim: usize,
    sparsity: f64,
    scale: f32,
) -> Result<CudaSlice<f32>> {
    use fastvideo_models::pisa_attn::keep_for_sparsity;
    let bh = batch * heads;
    let n = tokens.div_ceil(fastvideo_models::sol_attn::BLOCK_SIZE);
    let keep = keep_for_sparsity(n, sparsity).max(1);
    let (slot_src, block_sizes) = super::sol_ops::sequential_plan(tokens);
    let plan = vsa_plan_upload(
        &slot_src,
        &block_sizes,
        fastvideo_models::sol_attn::BLOCK_SIZE,
    )?;
    let q_bar = vsa_tile_mean_device(q, &plan, bh, tokens, dim)?;
    let kc = vsa_tile_mean_device(k, &plan, bh, tokens, dim)?;
    let vc = sol_tile_sum_device(v, &plan, bh, tokens, dim)?;
    let mut scores = alloc(bh * n * n)?;
    super::device::matmul_linear_wt_strided_batched_f32(
        &q_bar,
        &kc,
        &mut scores,
        bh,
        n,
        dim,
        n,
        scale,
    )
    .map_err(err)?;
    let lists = vsa_topk_device(&scores, bh * n, n, keep)?;
    let (fine_m, fine_l, fine_acc) =
        sol_fine_partials_device(q, k, v, &lists, bh, tokens, dim, n, keep, 64, 64, scale, 0)?;
    let mut coarse_tail = fill_device(bh * tokens, 0.0)?;
    let (coarse_m, coarse_l, coarse_acc) = sol_coarse_partials_tail_device(
        q,
        &kc,
        &vc,
        &lists,
        &plan,
        bh,
        tokens,
        dim,
        n,
        keep,
        scale,
        0,
        Some(&mut coarse_tail),
    )?;
    let (m, l, mut acc) = sol_lse_combine_device(
        &coarse_m,
        &coarse_l,
        &coarse_acc,
        &fine_m,
        &fine_l,
        &fine_acc,
        bh * tokens,
        dim,
        0,
    )?;
    let h = sol_global_h_bar_device(k, v, &kc, bh, tokens, dim, n, 64)?;
    // The first-order weight is the remainder's UNWEIGHTED probability mass
    // (the oracle's `tail`), not its len(j)-weighted softmax sum.
    sol_pisa_first_order_device(
        q,
        &h,
        &coarse_m,
        &coarse_tail,
        &m,
        &mut acc,
        bh,
        tokens,
        dim,
        pisa_first_order_weight(scale),
    )?;
    sol_normalize_partials_device(&l, &acc, bh * tokens, dim)
}

/// SLA sparse branch (top-k exact blocks, `blk_k == 64`).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn sla_sparse_device(
    q: &CudaSlice<f32>,
    k_score: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    batch: usize,
    heads: usize,
    tokens: usize,
    dim: usize,
    cfg: &super::sla::SlaConfig,
) -> Result<CudaSlice<f32>> {
    let bh = batch * heads;
    let nq = tokens.div_ceil(cfg.blk_q);
    let nk = tokens.div_ceil(cfg.blk_k);
    let topk = ((cfg.topk_ratio * nk as f32).round() as usize).clamp(1, nk.max(1));
    let scale = (dim as f32).sqrt().recip();
    let (q_src, q_sz) = block_plan(tokens, cfg.blk_q);
    let (k_src, k_sz) = block_plan(tokens, cfg.blk_k);
    let q_plan = vsa_plan_upload(&q_src, &q_sz, cfg.blk_q)?;
    let k_plan = vsa_plan_upload(&k_src, &k_sz, cfg.blk_k)?;
    let qc = vsa_tile_mean_device(q, &q_plan, bh, tokens, dim)?;
    let kc = vsa_tile_mean_device(k_score, &k_plan, bh, tokens, dim)?;
    let mut scores = alloc(bh * nq * nk)?;
    super::device::matmul_linear_wt_strided_batched_f32(
        &qc,
        &kc,
        &mut scores,
        bh,
        nq,
        dim,
        nk,
        1.0,
    )
    .map_err(err)?;
    let lists = vsa_topk_device(&scores, bh * nq, nk, topk)?;
    let (m, l, acc) = sol_fine_partials_device(
        q,
        k,
        v,
        &lists,
        bh,
        tokens,
        dim,
        nq,
        topk,
        cfg.blk_q as i32,
        cfg.blk_k as i32,
        scale,
        0,
    )?;
    let _ = m;
    sol_normalize_partials_device(&l, &acc, bh * tokens, dim)
}

#[cfg(feature = "cuda")]
fn block_plan(tokens: usize, blk: usize) -> (Vec<i32>, Vec<u32>) {
    let n = tokens.div_ceil(blk);
    let mut slot_src = vec![-1i32; n * blk];
    let mut sizes = vec![0u32; n];
    for b in 0..n {
        let start = b * blk;
        let len = tokens.saturating_sub(start).min(blk);
        sizes[b] = len as u32;
        for j in 0..len {
            slot_src[b * blk + j] = (start + j) as i32;
        }
    }
    (slot_src, sizes)
}

#[cfg(feature = "cuda")]
fn sol_diag_threshold_device(
    q_bar: &CudaSlice<f32>,
    kc: &CudaSlice<f32>,
    bh: usize,
    n: usize,
    dim: usize,
    tau: f32,
    scale: f32,
) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    let mut out = alloc(bh * n)?;
    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: (bh.max(1) as u32, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: (2 * dim.max(1) * std::mem::size_of::<f32>()) as u32,
    };
    let (n_i, dim_i) = (n as i32, dim as i32);
    launch!(dev.stream, &dev.kernels.sol_diag_threshold, cfg;
        q_bar, kc, &mut out, &n_i, &dim_i, &tau, &scale)
    .map_err(err)?;
    Ok(out)
}

#[cfg(feature = "cuda")]
fn sol_exact_lists_device(
    scores: &CudaSlice<f32>,
    thresh: &CudaSlice<f32>,
    sink_flags: &[bool],
    plan: &VsaPlanDev,
    bh: usize,
    tokens: usize,
    n: usize,
) -> Result<CudaSlice<u32>> {
    let dev = ctx()?;
    let flags: Vec<i32> = sink_flags.iter().map(|&b| i32::from(b)).collect();
    let flags_d = dev.stream.memcpy_stod(&flags).map_err(err)?;
    super::stats::record_h2d(flags.len());
    let mut lists = unsafe { dev.stream.alloc::<u32>((bh * n * n).max(1)) }.map_err(err)?;
    let cfg = LaunchConfig {
        grid_dim: (n.max(1) as u32, bh.max(1) as u32, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };
    let (tok_i, n_i) = (tokens as i32, n as i32);
    launch!(dev.stream, &dev.kernels.sol_exact_lists, cfg;
        scores, thresh, &flags_d, &plan.block_sizes, &mut lists, &tok_i, &n_i)
    .map_err(err)?;
    Ok(lists)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn sol_fine_or_mma(
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    lists: &CudaSlice<u32>,
    plan: &VsaPlanDev,
    bh: usize,
    tokens: usize,
    dim: usize,
    nq: usize,
    max_keep: usize,
    scale: f32,
    log2_space: i32,
) -> Result<(CudaSlice<f32>, CudaSlice<f32>, CudaSlice<f32>)> {
    let dev = ctx()?;
    if dim == 128 && plan.tile_elems == 64 && dev.sm_major >= 8 && log2_space == 1 {
        if let Ok(p) =
            sol_mma_partials_device(q, k, v, lists, plan, bh, tokens, dim, max_keep, scale)
        {
            return Ok(p);
        }
    }
    sol_fine_partials_device(
        q, k, v, lists, bh, tokens, dim, nq, max_keep, 64, 64, scale, log2_space,
    )
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn sol_fine_partials_device(
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    lists: &CudaSlice<u32>,
    bh: usize,
    tokens: usize,
    dim: usize,
    nq: usize,
    max_keep: usize,
    blk_q: i32,
    blk_k: i32,
    scale: f32,
    log2_space: i32,
) -> Result<(CudaSlice<f32>, CudaSlice<f32>, CudaSlice<f32>)> {
    let dev = ctx()?;
    let (mut m, mut l, mut acc) = sol_alloc_partials(bh, tokens, dim)?;
    let cfg = sol_partials_cfg(tokens, bh, dim);
    let (seq_i, dim_i, nq_i, mk_i) = (tokens as i64, dim as i32, nq as i32, max_keep as i32);
    launch!(dev.stream, &dev.kernels.sol_fine_partials, cfg;
        q, k, v, lists, &mut m, &mut l, &mut acc,
        &seq_i, &dim_i, &nq_i, &mk_i, &blk_q, &blk_k, &scale, &log2_space)
    .map_err(err)?;
    Ok((m, l, acc))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn sol_coarse_partials_device(
    q: &CudaSlice<f32>,
    kc: &CudaSlice<f32>,
    vc: &CudaSlice<f32>,
    lists: &CudaSlice<u32>,
    plan: &VsaPlanDev,
    bh: usize,
    tokens: usize,
    dim: usize,
    n: usize,
    max_keep: usize,
    scale: f32,
    log2_space: i32,
) -> Result<(CudaSlice<f32>, CudaSlice<f32>, CudaSlice<f32>)> {
    sol_coarse_partials_tail_device(
        q, kc, vc, lists, plan, bh, tokens, dim, n, max_keep, scale, log2_space, None,
    )
}

/// [`sol_coarse_partials_device`]; `tail` (`[bh, T]`) also receives each
/// row's unweighted remainder probability sum, in the row's `m` units.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn sol_coarse_partials_tail_device(
    q: &CudaSlice<f32>,
    kc: &CudaSlice<f32>,
    vc: &CudaSlice<f32>,
    lists: &CudaSlice<u32>,
    plan: &VsaPlanDev,
    bh: usize,
    tokens: usize,
    dim: usize,
    n: usize,
    max_keep: usize,
    scale: f32,
    log2_space: i32,
    tail: Option<&mut CudaSlice<f32>>,
) -> Result<(CudaSlice<f32>, CudaSlice<f32>, CudaSlice<f32>)> {
    let dev = ctx()?;
    let (mut m, mut l, mut acc) = sol_alloc_partials(bh, tokens, dim)?;
    let cfg = sol_partials_cfg(tokens, bh, dim);
    let (seq_i, dim_i, n_i, mk_i) = (tokens as i64, dim as i32, n as i32, max_keep as i32);
    let mut dummy;
    let (tail, has_tail) = match tail {
        Some(t) => (t, 1i32),
        None => {
            dummy = alloc(1)?;
            (&mut dummy, 0i32)
        }
    };
    launch!(dev.stream, &dev.kernels.sol_coarse_partials, cfg;
        q, kc, vc, lists, &plan.block_sizes, &mut m, &mut l, &mut acc, tail, &has_tail,
        &seq_i, &dim_i, &n_i, &mk_i, &scale, &log2_space)
    .map_err(err)?;
    Ok((m, l, acc))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn sol_lse_merge_device(
    m1: &CudaSlice<f32>,
    l1: &CudaSlice<f32>,
    acc1: &CudaSlice<f32>,
    m2: &CudaSlice<f32>,
    l2: &CudaSlice<f32>,
    acc2: &CudaSlice<f32>,
    rows: usize,
    dim: usize,
    log2_space: i32,
) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    let mut out = alloc(rows * dim)?;
    let cfg = LaunchConfig {
        grid_dim: (rows.max(1) as u32, 1, 1),
        block_dim: (dim.max(1) as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let (rows_i, dim_i) = (rows as i64, dim as i32);
    launch!(dev.stream, &dev.kernels.sol_lse_merge, cfg;
        m1, l1, acc1, m2, l2, acc2, &mut out, &rows_i, &dim_i, &log2_space)
    .map_err(err)?;
    Ok(out)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn sol_lse_combine_device(
    m1: &CudaSlice<f32>,
    l1: &CudaSlice<f32>,
    acc1: &CudaSlice<f32>,
    m2: &CudaSlice<f32>,
    l2: &CudaSlice<f32>,
    acc2: &CudaSlice<f32>,
    rows: usize,
    dim: usize,
    log2_space: i32,
) -> Result<(CudaSlice<f32>, CudaSlice<f32>, CudaSlice<f32>)> {
    let dev = ctx()?;
    let mut m = alloc(rows)?;
    let mut l = alloc(rows)?;
    let mut acc = alloc(rows * dim)?;
    let cfg = LaunchConfig {
        grid_dim: (rows.max(1) as u32, 1, 1),
        block_dim: (dim.max(1) as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let (rows_i, dim_i) = (rows as i64, dim as i32);
    launch!(dev.stream, &dev.kernels.sol_lse_combine, cfg;
        m1, l1, acc1, m2, l2, acc2, &mut m, &mut l, &mut acc, &rows_i, &dim_i, &log2_space)
    .map_err(err)?;
    Ok((m, l, acc))
}

#[cfg(feature = "cuda")]
fn sol_normalize_partials_device(
    l: &CudaSlice<f32>,
    acc: &CudaSlice<f32>,
    rows: usize,
    dim: usize,
) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    let mut out = alloc(rows * dim)?;
    let cfg = LaunchConfig {
        grid_dim: (rows.max(1) as u32, 1, 1),
        block_dim: (dim.max(1) as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let (rows_i, dim_i) = (rows as i64, dim as i32);
    launch!(dev.stream, &dev.kernels.sol_normalize_partials, cfg;
        l, acc, &mut out, &rows_i, &dim_i)
    .map_err(err)?;
    Ok(out)
}

#[cfg(feature = "cuda")]
fn sol_global_h_bar_device(
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    kc: &CudaSlice<f32>,
    bh: usize,
    tokens: usize,
    dim: usize,
    n: usize,
    tile: i32,
) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    let cells = dim * dim;
    let mut h = alloc(bh * cells)?;
    const THREADS: u32 = 128;
    let cfg = LaunchConfig {
        grid_dim: (bh.max(1) as u32, cells.div_ceil(THREADS as usize) as u32, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let (seq_i, dim_i, n_i) = (tokens as i64, dim as i32, n as i32);
    launch!(dev.stream, &dev.kernels.sol_global_h_bar, cfg;
        k, v, kc, &mut h, &seq_i, &dim_i, &n_i, &tile)
    .map_err(err)?;
    Ok(h)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn sol_pisa_first_order_device(
    q: &CudaSlice<f32>,
    h: &CudaSlice<f32>,
    coarse_m: &CudaSlice<f32>,
    coarse_l: &CudaSlice<f32>,
    merged_m: &CudaSlice<f32>,
    acc: &mut CudaSlice<f32>,
    bh: usize,
    tokens: usize,
    dim: usize,
    fo: f32,
) -> Result<()> {
    let dev = ctx()?;
    let cfg = LaunchConfig {
        grid_dim: (tokens.max(1) as u32, bh.max(1) as u32, 1),
        block_dim: (dim.max(1) as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let (seq_i, dim_i) = (tokens as i64, dim as i32);
    launch!(dev.stream, &dev.kernels.sol_pisa_first_order, cfg;
        q, h, coarse_m, coarse_l, merged_m, acc, &seq_i, &dim_i, &fo)
    .map_err(err)?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn sol_mma_partials_device(
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    lists: &CudaSlice<u32>,
    plan: &VsaPlanDev,
    bh: usize,
    tokens: usize,
    dim: usize,
    topk: usize,
    scale_log2: f32,
) -> Result<(CudaSlice<f32>, CudaSlice<f32>, CudaSlice<f32>)> {
    const THREADS: u32 = 128;
    const TILE: usize = 64;
    const DIM: usize = 128;
    check("sol_mma geometry", dim == DIM && plan.tile_elems == TILE)?;
    let dev = ctx()?;
    check("sol_mma needs sm80+", dev.sm_major >= 8)?;
    let qt = vsa_tile_qkv_device(q, plan, bh, tokens, dim)?;
    let kt = vsa_tile_qkv_device(k, plan, bh, tokens, dim)?;
    let vt = vsa_tile_qkv_device(v, plan, bh, tokens, dim)?;
    let shared = (4 * TILE * DIM * 2) as u32;
    opt_in_dynamic_shared(&dev.kernels.sol_mma_attn_partials, shared)?;
    let (mut m, mut l, mut acc) = sol_alloc_partials(bh, tokens, dim)?;
    let cfg = LaunchConfig {
        grid_dim: (plan.num_tiles as u32, bh as u32, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: shared,
    };
    let (nt, tk, qb, seq_i) = (plan.num_tiles as i32, topk as i32, 0i32, tokens as i64);
    launch!(dev.stream, &dev.kernels.sol_mma_attn_partials, cfg;
        &qt, &kt, &vt, lists, &plan.block_sizes, &plan.slot_src,
        &mut m, &mut l, &mut acc, &nt, &tk, &scale_log2, &qb, &seq_i)
    .map_err(err)?;
    Ok((m, l, acc))
}
// ==== end region: sol ====

// ==== region: moe ====

/// Real-interleaved RoPE matching `fastvideo_models::cosmos::apply_rope_real`.
pub fn rope_real_host(
    x: &[f32],
    cos: &[f32],
    sin: &[f32],
    batch: usize,
    heads: usize,
    seq: usize,
    dim: usize,
) -> Vec<f32> {
    fastvideo_models::cosmos::apply_rope_real(x, cos, sin, batch, heads, seq, dim)
}

/// Per-row top-k. Ties keep the earlier expert. `norm` L1-normalizes the k values.
pub fn topk_last_host(scores: &[f32], width: usize, k: usize, norm: bool) -> (Vec<u32>, Vec<f32>) {
    assert!(width > 0 && k > 0 && k <= width && scores.len().is_multiple_of(width));
    let rows = scores.len() / width;
    let mut idx = vec![0u32; rows * k];
    let mut val = vec![0f32; rows * k];
    for row in 0..rows {
        let src = &scores[row * width..][..width];
        let oi = &mut idx[row * k..][..k];
        let ov = &mut val[row * k..][..k];
        ov.fill(f32::NEG_INFINITY);
        oi.fill(0);
        for (e, &v) in src.iter().enumerate() {
            let mut slot = k;
            for t in 0..k {
                if v > ov[t] {
                    slot = t;
                    break;
                }
            }
            if slot == k {
                continue;
            }
            for t in (slot + 1..k).rev() {
                ov[t] = ov[t - 1];
                oi[t] = oi[t - 1];
            }
            ov[slot] = v;
            oi[slot] = e as u32;
        }
        if norm {
            let z = ov.iter().sum::<f32>().max(1e-20);
            for w in ov.iter_mut() {
                *w /= z;
            }
        }
    }
    (idx, val)
}

/// `out[idx[r], :] += src[r, :] * weight[r]`.
pub fn scatter_add_rows_host(
    base: &[f32],
    src: &[f32],
    idx: &[u32],
    weights: &[f32],
    d: usize,
) -> Vec<f32> {
    let mut out = base.to_vec();
    for (r, (&i, &w)) in idx.iter().zip(weights).enumerate() {
        let dst = (i as usize) * d;
        let s = r * d;
        for j in 0..d {
            out[dst + j] += src[s + j] * w;
        }
    }
    out
}

/// The MoE region of the kernel source (`rt/kernels/moe.cu`) as its own NVRTC
/// source (LingBot MoE), sliced from the concatenated string as before the split.
/// `build.rs` writes the same bytes to `$OUT_DIR/moe_aot.cu` for the
/// ahead-of-time cubins ([`moe_aot::AOT_MOE`], ADR-0024 step 1a); the
/// `moe_aot_source_is_moe_kernel_src` test keeps the two equal.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub fn moe_kernel_src() -> String {
    const ALL: &str = super::kernel_src::KERNEL_SRC;
    let start = ALL
        .find("// ==== region: moe ====")
        .expect("kernels.cu moe region");
    let end = ALL
        .find("// ==== end region: moe ====")
        .expect("kernels.cu moe end");
    format!(
        "#ifndef IDX\n#define IDX() ((long)blockIdx.x * (long)blockDim.x + (long)threadIdx.x)\n#endif\n{}",
        &ALL[start..end]
    )
}

/// The MoE module compiled ahead of time by `build.rs` with libnvrtc and the
/// runtime's own option strings ([`super::moe_nvrtc_opts`];
/// FVID-2026-11-12-moe-aot-build-time-nvrtc): `(sm, cubin, ptx)` per SM in
/// `FV_CUBIN_SMS`, empty when the build had no CUDA toolkit.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) mod moe_aot {
    include!(concat!(env!("OUT_DIR"), "/aot_moe.rs"));
}

#[cfg(test)]
mod moe_aot_tests {
    /// nvcc's MoE input (`$OUT_DIR/moe_aot.cu`) is the NVRTC string byte for
    /// byte, so the embedded cubins compile what NVRTC compiles. Embedded at
    /// compile time: CI runs test binaries where `OUT_DIR` does not exist.
    #[test]
    fn moe_aot_source_is_moe_kernel_src() {
        let bytes: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/moe_aot.cu"));
        assert_eq!(bytes, super::moe_kernel_src().as_bytes());
    }

    /// When nvcc ran, every SM of `FV_CUBIN_SMS` has an ELF cubin and PTX;
    /// without nvcc the table is empty (NVRTC at run time).
    #[test]
    fn moe_aot_table_covers_every_built_sm() {
        use super::moe_aot::{AOT_MOE, AOT_MOE_BUILT, AOT_MOE_SMS};
        if !AOT_MOE_BUILT {
            assert!(AOT_MOE.is_empty());
            return;
        }
        assert!(!AOT_MOE_SMS.is_empty());
        for sm in AOT_MOE_SMS {
            assert!(
                AOT_MOE.iter().any(|(s, cubin, ptx)| s == sm
                    && cubin.starts_with(b"\x7fELF")
                    && ptx.contains(&format!(".target sm_{sm}"))),
                "AOT_MOE has no cubin + PTX for sm_{sm}"
            );
        }
        assert_eq!(AOT_MOE.len(), AOT_MOE_SMS.len());
    }

    /// The embedded cubins are compiled with the strings the run-time NVRTC
    /// path passes, so both builds are the same compiler on the same input.
    #[cfg(feature = "cuda")]
    #[test]
    fn moe_nvrtc_options_match_runtime() {
        use crate::rt::moe_nvrtc_opts::MOE_NVRTC_OPTIONS;
        for arch in ["sm_120", "compute_90"] {
            let mut want: Vec<String> = MOE_NVRTC_OPTIONS.iter().map(|s| s.to_string()).collect();
            want.push(format!("--gpu-architecture={arch}"));
            assert_eq!(
                crate::rt::nvrtc_sass::option_strings(&super::moe_compile_options(), arch),
                want
            );
        }
    }
}

/// Which build of the MoE module this thread's [`moe_kernels`] loads.
/// `Auto` is the served order: embedded cubin, then embedded PTX, then NVRTC
/// (`FASTVIDEO_KERNELS=nvrtc` skips the embedded ones). `Embedded` and
/// `Nvrtc` pin one build: fv-gpucheck's `moe_aot` group compares them.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeSource {
    Auto,
    Embedded,
    Nvrtc,
}

#[cfg(feature = "cuda")]
thread_local! {
    static MOE_SOURCE: std::cell::Cell<MoeSource> = const { std::cell::Cell::new(MoeSource::Auto) };
    static MOE_CELL: std::cell::RefCell<Option<std::rc::Rc<MoeKernels>>> =
        const { std::cell::RefCell::new(None) };
}

/// Pin the MoE module build for this thread and drop the loaded one, so the
/// next MoE op loads from `source`.
#[cfg(feature = "cuda")]
pub fn set_moe_source(source: MoeSource) {
    MOE_SOURCE.with(|s| s.set(source));
    MOE_CELL.with(|c| *c.borrow_mut() = None);
}

/// Where this thread's MoE module came from (`cubin sm120 nvrtc 13.4`,
/// `ptx compute90 nvrtc 13.4`,
/// or the `nvrtc_sass` origin), loading it if needed.
#[cfg(feature = "cuda")]
pub fn moe_kernels_origin() -> Result<String> {
    Ok(moe_kernels()?.origin.clone())
}

#[cfg(feature = "cuda")]
struct MoeKernels {
    _module: std::sync::Arc<cudarc::driver::CudaModule>,
    origin: String,
    rope_real: cudarc::driver::CudaFunction,
    sigmoid_f: cudarc::driver::CudaFunction,
    copy_f: cudarc::driver::CudaFunction,
    topk_last: cudarc::driver::CudaFunction,
    scatter_add_rows: cudarc::driver::CudaFunction,
    moe_group_topk: cudarc::driver::CudaFunction,
    moe_combine: cudarc::driver::CudaFunction,
}

#[cfg(feature = "cuda")]
fn moe_kernels() -> Result<std::rc::Rc<MoeKernels>> {
    MOE_CELL.with(|c| {
        if let Some(k) = c.borrow().as_ref() {
            return Ok(k.clone());
        }
        let loaded = load_moe_kernels()?;
        *c.borrow_mut() = Some(loaded.clone());
        Ok(loaded)
    })
}

/// The embedded MoE module for the live device: its own SM's cubin, else the
/// newest same-major PTX at or below it (the order of `attn_fp8`).
#[cfg(feature = "cuda")]
fn load_moe_embedded(
    dev: &DeviceContext,
) -> Result<Option<(Arc<cudarc::driver::CudaModule>, String)>> {
    let want = (dev.sm_major * 10 + dev.sm_minor) as u32;
    if let Some((_, cubin, _)) = moe_aot::AOT_MOE.iter().find(|(sm, _, _)| *sm == want) {
        let path =
            std::env::temp_dir().join(format!("fv-moe-{}-sm{want}.cubin", std::process::id()));
        std::fs::write(&path, cubin).map_err(err)?;
        let loaded = dev.ctx.load_module(cudarc::nvrtc::Ptx::from_file(&path));
        let _ = std::fs::remove_file(&path);
        return Ok(Some((
            loaded.map_err(err)?,
            format!("cubin sm{want} nvrtc {}", moe_aot::AOT_MOE_NVRTC),
        )));
    }
    if let Some((sm, _, ptx)) = moe_aot::AOT_MOE
        .iter()
        .filter(|(sm, _, _)| sm / 10 == want / 10 && *sm <= want)
        .max_by_key(|(sm, _, _)| *sm)
    {
        let module = dev
            .ctx
            .load_module(cudarc::nvrtc::Ptx::from_src(*ptx))
            .map_err(err)?;
        return Ok(Some((
            module,
            format!("ptx compute{sm} nvrtc {}", moe_aot::AOT_MOE_NVRTC),
        )));
    }
    Ok(None)
}

/// The MoE module's run-time NVRTC options. They expand to
/// [`super::moe_nvrtc_opts::MOE_NVRTC_OPTIONS`], which `build.rs` uses for the
/// embedded cubins (`moe_nvrtc_options_match_runtime`).
#[cfg(feature = "cuda")]
fn moe_compile_options() -> cudarc::nvrtc::CompileOptions {
    cudarc::nvrtc::CompileOptions {
        use_fast_math: Some(true),
        ftz: Some(true),
        ..Default::default()
    }
}

#[cfg(feature = "cuda")]
fn load_moe_kernels() -> Result<std::rc::Rc<MoeKernels>> {
    let dev = ctx()?;
    let source = MOE_SOURCE.with(|s| s.get());
    let embedded = match source {
        MoeSource::Nvrtc => None,
        MoeSource::Auto if super::envflag::string_flag("FASTVIDEO_KERNELS", "auto") == "nvrtc" => {
            None
        }
        MoeSource::Auto => load_moe_embedded(&dev)?,
        MoeSource::Embedded => Some(load_moe_embedded(&dev)?.ok_or_else(|| {
            let built: Vec<u32> = moe_aot::AOT_MOE.iter().map(|(sm, _, _)| *sm).collect();
            err(format!(
                "moe kernels: no embedded cubin or PTX for sm_{}{} (built for {built:?})",
                dev.sm_major, dev.sm_minor
            ))
        })?),
    };
    let (module, origin) = match embedded {
        Some(m) => m,
        None => {
            let src = moe_kernel_src();
            let opts = moe_compile_options();
            // SASS for the device's own SM, not PTX: the image's NVRTC writes PTX
            // newer than a pod's driver may JIT (CUDA_ERROR_UNSUPPORTED_PTX_VERSION,
            // sol-bench phase B LingBot); see `nvrtc_sass`.
            let (module, origin) = super::nvrtc_sass::load_for_device(
                &dev.ctx,
                dev.sm_major,
                dev.sm_minor,
                &src,
                &opts,
                "moe",
            )
            .map_err(|e| err(format!("moe kernels: {e}")))?;
            (module, origin.to_string())
        }
    };
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    super::log::info_once(&SAID, format_args!("moe kernels: {origin}"));
    Ok(std::rc::Rc::new(MoeKernels {
        rope_real: module.load_function("rope_real").map_err(err)?,
        sigmoid_f: module.load_function("sigmoid_f").map_err(err)?,
        copy_f: module.load_function("copy_f").map_err(err)?,
        topk_last: module.load_function("topk_last").map_err(err)?,
        scatter_add_rows: module.load_function("scatter_add_rows").map_err(err)?,
        moe_group_topk: module.load_function("moe_group_topk").map_err(err)?,
        moe_combine: module.load_function("moe_combine").map_err(err)?,
        origin,
        _module: module,
    }))
}

/// Real-interleaved RoPE over `[B, H, S, D]` with `[S, D]` tables.
#[cfg(feature = "cuda")]
pub fn rope_real_device(
    x: &CudaSlice<f32>,
    cos: &CudaSlice<f32>,
    sin: &CudaSlice<f32>,
    s: usize,
    d: usize,
) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    if d == 0 || d % 2 != 0 || cos.len() != s * d || sin.len() != s * d || x.len() % (s * d) != 0 {
        return Err(err(format!(
            "rope_real: x {} for S={s} D={d}, tables {}",
            x.len(),
            cos.len()
        )));
    }
    let fns = moe_kernels()?;
    let (n, s_i, d_i) = (x.len() as i64, s as i64, d as i64);
    let mut out = alloc(x.len())?;
    launch!(dev.stream, &fns.rope_real, cfg_n(x.len()); x, cos, sin, &mut out, &s_i, &d_i, &n)
        .map_err(err)?;
    Ok(out)
}

#[cfg(feature = "cuda")]
pub fn sigmoid_device(a: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
    let dev = ctx()?;
    let fns = moe_kernels()?;
    let n = a.len() as i64;
    let mut out = alloc(a.len().max(1))?;
    launch!(dev.stream, &fns.sigmoid_f, cfg_n(a.len()); a, &mut out, &n).map_err(err)?;
    Ok(out)
}

/// Device top-k; copies the small index/value tables back for host grouping.
#[cfg(feature = "cuda")]
pub fn topk_last_device(
    scores: &CudaSlice<f32>,
    width: usize,
    k: usize,
    norm: bool,
) -> Result<(Vec<u32>, Vec<f32>)> {
    check(
        "topk_last",
        width > 0 && k > 0 && k <= width && scores.len() % width == 0,
    )?;
    let dev = ctx()?;
    let fns = moe_kernels()?;
    let rows = scores.len() / width;
    let (rows_i, width_i, k_i, norm_i) = (rows as i32, width as i32, k as i32, i32::from(norm));
    let mut idx = unsafe { dev.stream.alloc::<u32>(rows * k) }.map_err(err)?;
    let mut val = alloc(rows * k)?;
    let cfg = LaunchConfig {
        grid_dim: (rows.max(1) as u32, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };
    launch!(dev.stream, &fns.topk_last, cfg; scores, &mut idx, &mut val, &rows_i, &width_i, &k_i, &norm_i)
        .map_err(err)?;
    let idx_h = dev.stream.memcpy_dtov(&idx).map_err(err)?;
    let val_h = dev.stream.memcpy_dtov(&val).map_err(err)?;
    super::stats::record_d2h(idx_h.len() + val_h.len());
    Ok((idx_h, val_h))
}

/// Copy `base` then `out[idx[r], :] += src[r, :] * weight[r]`. The add is a
/// plain read-modify-write, not atomic: `idx` must not repeat, or the rows
/// that share an index race.
#[cfg(feature = "cuda")]
pub fn scatter_add_rows_device(
    base: &CudaSlice<f32>,
    src: &CudaSlice<f32>,
    idx: &[u32],
    weights: &[f32],
    d: usize,
) -> Result<CudaSlice<f32>> {
    check(
        "scatter_add_rows",
        d > 0 && base.len() % d == 0 && src.len() == idx.len() * d && idx.len() == weights.len(),
    )?;
    let dev = ctx()?;
    let fns = moe_kernels()?;
    let mut out = alloc(base.len())?;
    let n_base = base.len() as i64;
    launch!(dev.stream, &fns.copy_f, cfg_n(base.len()); base, &mut out, &n_base).map_err(err)?;
    if !idx.is_empty() {
        let idx_d = dev.stream.memcpy_stod(idx).map_err(err)?;
        let w_d = dev.stream.memcpy_stod(weights).map_err(err)?;
        super::stats::record_h2d(idx.len() + weights.len());
        let (n, d_i) = (idx.len() as i64, d as i64);
        launch!(dev.stream, &fns.scatter_add_rows, cfg_n(src.len()); src, &idx_d, &w_d, &mut out, &n, &d_i)
            .map_err(err)?;
    }
    Ok(out)
}

/// Parameters of [`moe_group_topk_device`] (mirrors
/// `fastvideo_models::lingbot::RouterSpec`).
#[derive(Debug, Clone, Copy)]
pub struct GroupTopk {
    pub experts: usize,
    pub top_k: usize,
    /// `<= 1`: plain top-k.
    pub n_group: usize,
    pub topk_group: usize,
    pub softmax: bool,
    pub norm: bool,
    pub scale: f32,
    pub round_bf16: bool,
}

/// Group-limited router on device logits `[rows, experts]`; copies the
/// `[rows, k]` index / weight tables back for host dispatch.
#[cfg(feature = "cuda")]
pub fn moe_group_topk_device(
    logits: &CudaSlice<f32>,
    bias: &CudaSlice<f32>,
    p: GroupTopk,
) -> Result<(Vec<u32>, Vec<f32>)> {
    check(
        "moe_group_topk",
        p.experts > 0
            && p.experts <= 256
            && p.top_k > 0
            && p.top_k <= p.experts
            && p.n_group <= 64
            && bias.len() == p.experts
            && logits.len() % p.experts == 0,
    )?;
    let dev = ctx()?;
    let fns = moe_kernels()?;
    let rows = logits.len() / p.experts;
    let k = p.top_k;
    let mut idx = unsafe { dev.stream.alloc::<u32>((rows * k).max(1)) }.map_err(err)?;
    let mut val = alloc((rows * k).max(1))?;
    let (rows_i, e_i, k_i) = (rows as i32, p.experts as i32, k as i32);
    let (g_i, tg_i) = (p.n_group as i32, p.topk_group as i32);
    let (sm_i, norm_i, r16_i) = (
        i32::from(p.softmax),
        i32::from(p.norm),
        i32::from(p.round_bf16),
    );
    let scale = p.scale;
    if rows > 0 {
        launch!(dev.stream, &fns.moe_group_topk, cfg_n(rows);
            logits, bias, &mut idx, &mut val, &rows_i, &e_i, &k_i, &g_i, &tg_i,
            &sm_i, &norm_i, &scale, &r16_i)
        .map_err(err)?;
    }
    let mut idx_h = dev.stream.memcpy_dtov(&idx).map_err(err)?;
    let mut val_h = dev.stream.memcpy_dtov(&val).map_err(err)?;
    idx_h.truncate(rows * k);
    val_h.truncate(rows * k);
    super::stats::record_d2h(idx_h.len() + val_h.len());
    Ok((idx_h, val_h))
}

/// `out[t, :] = Σ_s w[t·k+s] · ys[pos[t·k+s], :]` for `n` tokens.
pub fn moe_combine_host(
    ys: &[f32],
    pos: &[u32],
    w: &[f32],
    n: usize,
    k: usize,
    d: usize,
) -> Vec<f32> {
    use rayon::prelude::*;
    let mut out = vec![0f32; n * d];
    out.par_chunks_mut(d.max(1))
        .enumerate()
        .for_each(|(t, row)| {
            for s in 0..k {
                let r = t * k + s;
                let src = &ys[pos[r] as usize * d..][..d];
                let wr = w[r];
                for (o, &v) in row.iter_mut().zip(src) {
                    *o += wr * v;
                }
            }
        });
    out
}

#[cfg(feature = "cuda")]
pub fn moe_combine_device(
    ys: &CudaSlice<f32>,
    pos: &[u32],
    w: &[f32],
    n: usize,
    k: usize,
    d: usize,
) -> Result<CudaSlice<f32>> {
    check(
        "moe_combine",
        d > 0 && pos.len() == n * k && w.len() == n * k && ys.len() % d == 0,
    )?;
    let dev = ctx()?;
    let fns = moe_kernels()?;
    let mut out = alloc((n * d).max(1))?;
    if n == 0 {
        return Ok(out);
    }
    let pos_d = dev.stream.memcpy_stod(pos).map_err(err)?;
    let w_d = dev.stream.memcpy_stod(w).map_err(err)?;
    super::stats::record_h2d(pos.len() + w.len());
    let (n_i, k_i, d_i) = (n as i64, k as i64, d as i64);
    launch!(dev.stream, &fns.moe_combine, cfg_n(n * d); ys, &pos_d, &w_d, &mut out, &n_i, &k_i, &d_i)
        .map_err(err)?;
    Ok(out)
}

#[cfg(test)]
mod moe {
    #[test]
    fn topk_last_keeps_earlier_ties_and_norms() {
        let scores = vec![0.2, 0.5, 0.5, 0.1];
        let (idx, val) = super::topk_last_host(&scores, 4, 2, true);
        assert_eq!(idx, vec![1, 2]);
        let z = 0.5 + 0.5;
        assert!((val[0] - 0.5 / z).abs() < 1e-6);
        assert!((val[1] - 0.5 / z).abs() < 1e-6);
    }

    #[test]
    fn scatter_add_rows_accumulates_weighted_rows() {
        let base = vec![1.0, 0.0, 0.0, 0.0];
        let src = vec![2.0, 3.0];
        let got = super::scatter_add_rows_host(&base, &src, &[1], &[0.5], 2);
        assert_eq!(got, vec![1.0, 0.0, 1.0, 1.5]);
    }

    #[test]
    fn rope_real_host_matches_cosmos() {
        let (b, h, s, d) = (1usize, 2, 3, 4);
        let x: Vec<f32> = (0..b * h * s * d).map(|i| i as f32 * 0.1).collect();
        let cos: Vec<f32> = (0..s * d).map(|i| (i as f32 * 0.2).cos()).collect();
        let sin: Vec<f32> = (0..s * d).map(|i| (i as f32 * 0.2).sin()).collect();
        let got = super::rope_real_host(&x, &cos, &sin, b, h, s, d);
        let want = fastvideo_models::cosmos::apply_rope_real(&x, &cos, &sin, b, h, s, d);
        assert_eq!(got, want);
    }
}
// ==== end region: moe ====

// ==== region: ltx2 (FBCache distance, midpoint prune) ====
// Wrappers for the kernels at the end of kernels.cu. Appended as one block.

/// `(Σ|a − b|, Σ|b|)` over two equal-length buffers, accumulated in f64 on the
/// device; 16 bytes come back.
#[cfg(feature = "cuda")]
pub fn ltx_abs_diff_sums_device(a: &CudaSlice<f32>, b: &CudaSlice<f32>) -> Result<(f64, f64)> {
    check("ltx_abs_diff_sums", a.len() == b.len())?;
    let dev = ctx()?;
    if a.is_empty() {
        return Ok((0.0, 0.0));
    }
    let n = a.len() as i64;
    let blocks = a.len().div_ceil(256).clamp(1, 4096) as u32;
    // One pair per block, added on the host in block order (no atomics).
    let mut out = dev
        .stream
        .alloc_zeros::<f64>(2 * blocks as usize)
        .map_err(err)?;
    let cfg = LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    launch!(dev.stream, &dev.kernels.ltx_abs_diff_sums, cfg; a, b, &mut out, &n).map_err(err)?;
    let host = dev.stream.memcpy_dtov(&out).map_err(err)?;
    super::stats::record_d2h(4 * blocks as usize);
    Ok(sum_pairs_in_order(&host))
}

/// Per-row `Σ x²` of a `[rows, d]` buffer.
#[cfg(feature = "cuda")]
pub fn ltx_row_sumsq_device(x: &CudaSlice<f32>, rows: usize, d: usize) -> Result<CudaSlice<f32>> {
    check("ltx_row_sumsq", d > 0 && x.len() == rows * d)?;
    let dev = ctx()?;
    let mut out = alloc(rows.max(1))?;
    let (rows_i, d_i) = (rows as i64, d as i64);
    let cfg = LaunchConfig {
        grid_dim: (rows.max(1) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    launch!(dev.stream, &dev.kernels.ltx_row_sumsq, cfg; x, &mut out, &rows_i, &d_i)
        .map_err(err)?;
    Ok(out)
}

/// [`index_select_rows_device`] with the indices already on the device.
#[cfg(feature = "cuda")]
pub fn index_select_rows_dev_idx(
    table: &CudaSlice<f32>,
    d: usize,
    idx: &CudaSlice<u32>,
) -> Result<CudaSlice<f32>> {
    check("index_select_rows", d > 0 && table.len().is_multiple_of(d))?;
    let dev = ctx()?;
    let n = idx.len() * d;
    let (n_i, d_i) = (n as i64, d as i64);
    let mut out = alloc(n.max(1))?;
    launch!(dev.stream, &dev.kernels.index_select_rows, cfg_n(n); table, idx, &mut out, &n_i, &d_i)
        .map_err(err)?;
    Ok(out)
}

/// A copy of `base` with rows `idx[j]` replaced by `src[j]`.
#[cfg(feature = "cuda")]
pub fn ltx_index_copy_rows_device(
    base: &CudaSlice<f32>,
    src: &CudaSlice<f32>,
    idx: &CudaSlice<u32>,
    d: usize,
) -> Result<CudaSlice<f32>> {
    check(
        "ltx_index_copy_rows",
        d > 0 && base.len().is_multiple_of(d) && src.len() == idx.len() * d,
    )?;
    let dev = ctx()?;
    let mut out = dev.stream.clone_dtod(base).map_err(err)?;
    if !src.is_empty() {
        let (n, d_i) = (src.len() as i64, d as i64);
        launch!(dev.stream, &dev.kernels.ltx_index_copy_rows, cfg_n(src.len()); src, idx, &mut out, &n, &d_i)
            .map_err(err)?;
    }
    Ok(out)
}

/// Rows of a head-major `[heads · tokens, D]` rotary table for kept tokens
/// `idx`: `h · tokens + idx[j]`, head by head.
#[cfg(feature = "cuda")]
pub fn ltx_rope_rows_device(
    idx: &CudaSlice<u32>,
    heads: usize,
    tokens: usize,
) -> Result<CudaSlice<u32>> {
    let dev = ctx()?;
    let n = idx.len() * heads;
    let mut rows = unsafe { dev.stream.alloc::<u32>(n.max(1)) }.map_err(err)?;
    let (k, h, t) = (idx.len() as i64, heads as i64, tokens as i64);
    launch!(dev.stream, &dev.kernels.ltx_rope_rows, cfg_n(n); idx, &mut rows, &k, &h, &t)
        .map_err(err)?;
    Ok(rows)
}

/// A split rotary table in `rope_half`'s layout (`[heads · tokens, 2 · half]`
/// cos and sin) gathered on the device from its factored form: `index`
/// `[tokens, axes]` value rows into `lut_cos` / `lut_sin` `[values, n]`.
/// Only the factored form crosses the bus, and the result has its bits.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn ltx_split_rope_device(
    index: &[u32],
    lut_cos: &[f32],
    lut_sin: &[f32],
    heads: usize,
    tokens: usize,
    half: usize,
    axes: usize,
    pad: usize,
    n: usize,
) -> Result<(CudaSlice<f32>, CudaSlice<f32>)> {
    if index.len() != tokens * axes || lut_cos.len() != lut_sin.len() || n == 0 {
        return Err(TensorError::Message(format!(
            "ltx split rope: {} indices for {tokens}x{axes}, {} / {} values of {n}",
            index.len(),
            lut_cos.len(),
            lut_sin.len()
        )));
    }
    let dev = ctx()?;
    let total = heads * tokens * 2 * half;
    let upload = |v: &[f32]| -> Result<CudaSlice<f32>> {
        let s = dev.stream.memcpy_stod(v).map_err(err)?;
        super::stats::record_h2d(v.len());
        Ok(s)
    };
    let idx = dev.stream.memcpy_stod(index).map_err(err)?;
    super::stats::record_h2d(index.len());
    let (lc, ls) = (upload(lut_cos)?, upload(lut_sin)?);
    let mut cos = unsafe { dev.stream.alloc::<f32>(total.max(1)) }.map_err(err)?;
    let mut sin = unsafe { dev.stream.alloc::<f32>(total.max(1)) }.map_err(err)?;
    let (h, t, r, a, p, nn) = (
        heads as i64,
        tokens as i64,
        half as i64,
        axes as i64,
        pad as i64,
        n as i64,
    );
    launch!(dev.stream, &dev.kernels.ltx_split_rope, cfg_n(total);
        &idx, &lc, &ls, &mut cos, &mut sin, &h, &t, &r, &a, &p, &nn)
    .map_err(err)?;
    Ok((cos, sin))
}
// ==== endregion: ltx2 ====

// ==== region: h3 video vae (ViT decoder glue around bf16 GEMMs) ====
// Wrappers for the `h3v_*` kernels at the end of kernels.cu; their plain-Rust
// twins are in [`h3v_host`].

#[cfg(feature = "cuda")]
fn alloc_bf16(n: usize) -> Result<CudaSlice<half::bf16>> {
    let dev = ctx()?;
    unsafe { dev.stream.alloc::<half::bf16>(n.max(1)) }.map_err(err)
}

/// Grid for the `h3v_*` kernels that cover a row with `grid.x` and stride over
/// `rows` with `grid.y`.
#[cfg(feature = "cuda")]
fn cfg_cols_rows(cols: usize, rows: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (
            cols.div_ceil(256).max(1) as u32,
            rows.clamp(1, 65_535) as u32,
            1,
        ),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// The updated f32 rows (with an update) and their bf16 RMSNorm (with a norm).
#[cfg(feature = "cuda")]
pub type H3vResidualNorm = (Option<CudaSlice<f32>>, Option<CudaSlice<half::bf16>>);

/// A ViT residual row step on `x` `[rows, width]`: with `update = (upd, bias,
/// scale)`, `x + (upd + bias) * scale` (returned as the new f32 rows); with
/// `norm = w`, `bf16(RMSNorm(x') * w)` of the resulting rows.
#[cfg(feature = "cuda")]
pub fn h3v_residual_norm_bf16_device(
    x: &CudaSlice<f32>,
    width: usize,
    update: Option<(&CudaSlice<half::bf16>, &CudaSlice<f32>, &CudaSlice<f32>)>,
    norm: Option<&CudaSlice<f32>>,
    eps: f32,
) -> Result<H3vResidualNorm> {
    check(
        "h3v_residual_norm",
        width > 0 && x.len().is_multiple_of(width),
    )?;
    if let Some((upd, bias, scale)) = update {
        check(
            "h3v_residual_norm update",
            // `>=`: an MXFP8 GEMM output carries zero pad rows past `rows`.
            upd.len() >= x.len() && bias.len() == width && scale.len() == width,
        )?;
    }
    if let Some(w) = norm {
        check("h3v_residual_norm weight", w.len() == width)?;
    }
    let dev = ctx()?;
    let rows = x.len() / width;
    let f32_dummy = alloc(1)?;
    let bf16_dummy = alloc_bf16(1)?;
    let (upd, bias, scale) = match update {
        Some(u) => u,
        None => (&bf16_dummy, &f32_dummy, &f32_dummy),
    };
    let w = norm.unwrap_or(&f32_dummy);
    let mut x_out = if update.is_some() {
        alloc(x.len())?
    } else {
        alloc(1)?
    };
    let mut n_out = if norm.is_some() {
        alloc_bf16(x.len())?
    } else {
        alloc_bf16(1)?
    };
    let (rows_i, width_i) = (rows as i32, width as i32);
    let (has_upd, has_norm) = (i32::from(update.is_some()), i32::from(norm.is_some()));
    launch!(dev.stream, &dev.kernels.h3v_residual_norm_bf16, cfg_rows(rows);
        x, upd, bias, scale, w, &mut x_out, &mut n_out, &rows_i, &width_i, &eps, &has_upd, &has_norm)
    .map_err(err)?;
    Ok((
        update.is_some().then_some(x_out),
        norm.is_some().then_some(n_out),
    ))
}

/// Fused-QKV GEMM output `[batch*seq, 3*heads*d]` (bf16, bias not yet added)
/// to BHSD bf16 `[q, k, v]`: q and k per-head RMSNorm (no weight) then
/// rotate_half RoPE on `[0, r)` with `cos`/`sin` `[seq, r]`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn h3v_qkv_heads_bf16_device(
    qkv: &CudaSlice<half::bf16>,
    bias: &CudaSlice<f32>,
    cos: &CudaSlice<f32>,
    sin: &CudaSlice<f32>,
    batch: usize,
    seq: usize,
    heads: usize,
    d: usize,
    r: usize,
    eps: f32,
) -> Result<[CudaSlice<half::bf16>; 3]> {
    h3v_qkv_heads_bf16_device_with(false, qkv, bias, cos, sin, batch, seq, heads, d, r, eps)
}

/// [`h3v_qkv_heads_bf16_device`]; `vec` runs `h3v_qkv_heads_bf16_v` (one
/// wide load per lane, bit-identical output).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn h3v_qkv_heads_bf16_device_with(
    vec: bool,
    qkv: &CudaSlice<half::bf16>,
    bias: &CudaSlice<f32>,
    cos: &CudaSlice<f32>,
    sin: &CudaSlice<f32>,
    batch: usize,
    seq: usize,
    heads: usize,
    d: usize,
    r: usize,
    eps: f32,
) -> Result<[CudaSlice<half::bf16>; 3]> {
    let rows = batch * seq;
    let inner = heads * d;
    check(
        "h3v_qkv_heads",
        d > 0
            && d.is_multiple_of(32)
            && d <= 128
            && r <= d
            && r.is_multiple_of(2)
            && qkv.len() >= rows * 3 * inner
            && bias.len() == 3 * inner
            && cos.len() == seq * r
            && sin.len() == seq * r
            && rows <= i32::MAX as usize,
    )?;
    let dev = ctx()?;
    let [mut q, mut k, mut v] = [
        alloc_bf16(rows * inner)?,
        alloc_bf16(rows * inner)?,
        alloc_bf16(rows * inner)?,
    ];
    let items = rows * heads * 3;
    let cfg = LaunchConfig {
        grid_dim: (items.div_ceil(8).max(1) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let a = [rows, seq, heads, d, r].map(|v| v as i32);
    let func = if vec {
        &dev.kernels.h3v_qkv_heads_bf16_v
    } else {
        &dev.kernels.h3v_qkv_heads_bf16
    };
    launch!(dev.stream, func, cfg;
        qkv, bias, cos, sin, &mut q, &mut k, &mut v, &a[0], &a[1], &a[2], &a[3], &a[4], &eps)
    .map_err(err)?;
    Ok([q, k, v])
}

/// BHSD bf16 `[batch, heads, seq, d]` → `[batch, seq, heads*d]` bf16.
#[cfg(feature = "cuda")]
pub fn h3v_merge_heads_bf16_device(
    src: &CudaSlice<half::bf16>,
    batch: usize,
    heads: usize,
    seq: usize,
    d: usize,
) -> Result<CudaSlice<half::bf16>> {
    h3v_merge_heads_bf16_device_with(false, src, batch, heads, seq, d)
}

/// [`h3v_merge_heads_bf16_device`]; `vec` (needs `d % 8 == 0`) runs
/// `h3v_merge_heads_bf16_v`, 16-byte copies of the same values.
#[cfg(feature = "cuda")]
pub fn h3v_merge_heads_bf16_device_with(
    vec: bool,
    src: &CudaSlice<half::bf16>,
    batch: usize,
    heads: usize,
    seq: usize,
    d: usize,
) -> Result<CudaSlice<half::bf16>> {
    let rows = batch * seq;
    check(
        "h3v_merge_heads",
        src.len() == rows * heads * d && rows <= i32::MAX as usize,
    )?;
    let dev = ctx()?;
    let mut out = alloc_bf16(src.len())?;
    let a = [rows, seq, heads, d].map(|v| v as i32);
    if vec && d.is_multiple_of(8) {
        launch!(dev.stream, &dev.kernels.h3v_merge_heads_bf16_v, cfg_n(src.len() / 8);
            src, &mut out, &a[0], &a[1], &a[2], &a[3])
        .map_err(err)?;
    } else {
        launch!(dev.stream, &dev.kernels.h3v_merge_heads_bf16, cfg_cols_rows(heads * d, rows);
            src, &mut out, &a[0], &a[1], &a[2], &a[3])
        .map_err(err)?;
    }
    Ok(out)
}

/// Value-first SwiGLU on a bf16 GEMM output `[rows, 2*half]` plus its bias
/// `[2*half]`: bf16 `[rows, half]`.
#[cfg(feature = "cuda")]
pub fn h3v_swiglu_bf16_device(
    x: &CudaSlice<half::bf16>,
    bias: &CudaSlice<f32>,
    half: usize,
) -> Result<CudaSlice<half::bf16>> {
    check("h3v_swiglu", half > 0 && x.len().is_multiple_of(2 * half))?;
    h3v_swiglu_bf16_device_with(false, x, bias, half, x.len() / (2 * half))
}

/// [`h3v_swiglu_bf16_device`] on the first `rows` rows of `x` (an MXFP8
/// GEMM output may carry pad rows past them); `vec` (needs `half` even) runs
/// `h3v_swiglu_bf16_v`, two columns per thread with the same arithmetic.
#[cfg(feature = "cuda")]
pub fn h3v_swiglu_bf16_device_with(
    vec: bool,
    x: &CudaSlice<half::bf16>,
    bias: &CudaSlice<f32>,
    half: usize,
    rows: usize,
) -> Result<CudaSlice<half::bf16>> {
    check(
        "h3v_swiglu",
        half > 0 && x.len() >= rows * 2 * half && bias.len() == 2 * half,
    )?;
    check("h3v_swiglu rows", rows <= i32::MAX as usize)?;
    let dev = ctx()?;
    let mut out = alloc_bf16(rows * half)?;
    let (rows_i, half_i) = (rows as i32, half as i32);
    if vec && half.is_multiple_of(2) {
        launch!(dev.stream, &dev.kernels.h3v_swiglu_bf16_v, cfg_cols_rows(half / 2, rows);
            x, bias, &mut out, &rows_i, &half_i)
        .map_err(err)?;
    } else {
        launch!(dev.stream, &dev.kernels.h3v_swiglu_bf16, cfg_cols_rows(half, rows);
            x, bias, &mut out, &rows_i, &half_i)
        .map_err(err)?;
    }
    Ok(out)
}

// ---- MXFP8 producers (FASTVIDEO_H3_VAE_MXFP8) -----------------------------
// Each writes the bf16 value its h3v_* twin writes, block-quantized straight
// into the next GEMM's MXFP8 operand (`out`, from `MxAct::alloc(rows, k)`:
// pad rows and scales start zero).

#[cfg(feature = "cuda")]
fn mx_check(what: &str, out: &super::quant::MxAct, rows: usize, k: usize) -> Result<()> {
    check(
        what,
        out.rows == rows && out.k == k && k.is_multiple_of(32) && rows <= i32::MAX as usize,
    )
}

/// [`h3v_residual_norm_bf16_device`] with the norm always on and written as
/// MXFP8 into `out`; returns the updated f32 rows when `update` is given.
#[cfg(feature = "cuda")]
pub fn h3v_residual_norm_mx_device(
    x: &CudaSlice<f32>,
    width: usize,
    update: Option<(&CudaSlice<half::bf16>, &CudaSlice<f32>, &CudaSlice<f32>)>,
    norm: &CudaSlice<f32>,
    eps: f32,
    out: &mut super::quant::MxAct,
) -> Result<Option<CudaSlice<f32>>> {
    check(
        "h3v_residual_norm_mx",
        width > 0 && x.len().is_multiple_of(width) && norm.len() == width,
    )?;
    let rows = x.len() / width;
    mx_check("h3v_residual_norm_mx out", out, rows, width)?;
    if let Some((upd, bias, scale)) = update {
        check(
            "h3v_residual_norm_mx update",
            upd.len() >= x.len() && bias.len() == width && scale.len() == width,
        )?;
    }
    let dev = ctx()?;
    let f32_dummy = alloc(1)?;
    let bf16_dummy = alloc_bf16(1)?;
    let (upd, bias, scale) = match update {
        Some(u) => u,
        None => (&bf16_dummy, &f32_dummy, &f32_dummy),
    };
    let mut x_out = if update.is_some() {
        alloc(x.len())?
    } else {
        alloc(1)?
    };
    let (rows_i, width_i, has_upd) = (rows as i32, width as i32, i32::from(update.is_some()));
    launch!(dev.stream, &dev.kernels.h3v_residual_norm_mx, cfg_rows(rows);
        x, upd, bias, scale, norm, &mut x_out, &mut out.q, &mut out.s,
        &rows_i, &width_i, &eps, &has_upd)
    .map_err(err)?;
    Ok(update.is_some().then_some(x_out))
}

/// [`h3v_merge_heads_bf16_device`] written as MXFP8 into `out`.
#[cfg(feature = "cuda")]
pub fn h3v_merge_heads_mx_device(
    src: &CudaSlice<half::bf16>,
    batch: usize,
    heads: usize,
    seq: usize,
    d: usize,
    out: &mut super::quant::MxAct,
) -> Result<()> {
    let rows = batch * seq;
    check("h3v_merge_heads_mx", src.len() == rows * heads * d)?;
    mx_check("h3v_merge_heads_mx out", out, rows, heads * d)?;
    let dev = ctx()?;
    let a = [rows, seq, heads, d].map(|v| v as i32);
    launch!(dev.stream, &dev.kernels.h3v_merge_heads_mx, cfg_cols_rows(heads * d, rows);
        src, &mut out.q, &mut out.s, &a[0], &a[1], &a[2], &a[3])
    .map_err(err)
}

/// [`h3v_swiglu_bf16_device`] on the first `out.rows` rows of `x`, written
/// as MXFP8 into `out`.
#[cfg(feature = "cuda")]
pub fn h3v_swiglu_mx_device(
    x: &CudaSlice<half::bf16>,
    bias: &CudaSlice<f32>,
    half: usize,
    out: &mut super::quant::MxAct,
) -> Result<()> {
    let rows = out.rows;
    check(
        "h3v_swiglu_mx",
        half > 0 && x.len() >= rows * 2 * half && bias.len() == 2 * half,
    )?;
    mx_check("h3v_swiglu_mx out", out, rows, half)?;
    let dev = ctx()?;
    let (rows_i, half_i) = (rows as i32, half as i32);
    launch!(dev.stream, &dev.kernels.h3v_swiglu_mx, cfg_cols_rows(half, rows);
        x, bias, &mut out.q, &mut out.s, &rows_i, &half_i)
    .map_err(err)
}

/// Plain-Rust twins of the `h3v_*` kernels (what `fv-gpucheck kernels`
/// compares them with). bf16 values travel as [`half::bf16`].
pub mod h3v_host {
    use half::bf16;

    /// See [`super::h3v_residual_norm_bf16_device`].
    pub fn residual_norm(
        x: &[f32],
        width: usize,
        update: Option<(&[bf16], &[f32], &[f32])>,
        norm: Option<&[f32]>,
        eps: f32,
    ) -> (Vec<f32>, Option<Vec<bf16>>) {
        let x: Vec<f32> = match update {
            Some((upd, bias, scale)) => x
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let j = i % width;
                    v + (upd[i].to_f32() + bias[j]) * scale[j]
                })
                .collect(),
            None => x.to_vec(),
        };
        let normed = norm.map(|w| {
            let mut out = Vec::with_capacity(x.len());
            for row in x.chunks(width) {
                let ms = row.iter().map(|v| v * v).sum::<f32>() / width as f32;
                let inv = 1.0 / (ms + eps).sqrt();
                out.extend(
                    row.iter()
                        .zip(w)
                        .map(|(&v, &wj)| bf16::from_f32(v * inv * wj)),
                );
            }
            out
        });
        (x, normed)
    }

    /// See [`super::h3v_qkv_heads_bf16_device`]; returns `[q, k, v]`, BHSD.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_heads(
        qkv: &[bf16],
        bias: &[f32],
        cos: &[f32],
        sin: &[f32],
        batch: usize,
        seq: usize,
        heads: usize,
        d: usize,
        r: usize,
        eps: f32,
    ) -> [Vec<bf16>; 3] {
        let inner = heads * d;
        let mut out: [Vec<bf16>; 3] =
            std::array::from_fn(|_| vec![bf16::ZERO; batch * seq * inner]);
        let half = r / 2;
        for (which, dst) in out.iter_mut().enumerate() {
            for b in 0..batch {
                for s in 0..seq {
                    let row = b * seq + s;
                    for h in 0..heads {
                        let col0 = which * inner + h * d;
                        let vals: Vec<f32> = (0..d)
                            .map(|c| qkv[row * 3 * inner + col0 + c].to_f32() + bias[col0 + c])
                            .collect();
                        let o = ((b * heads + h) * seq + s) * d;
                        if which == 2 {
                            for c in 0..d {
                                dst[o + c] = bf16::from_f32(vals[c]);
                            }
                            continue;
                        }
                        let ms = vals.iter().map(|v| v * v).sum::<f32>() / d as f32;
                        let inv = 1.0 / (ms + eps).sqrt();
                        let n: Vec<f32> = vals.iter().map(|v| v * inv).collect();
                        for c in 0..d {
                            let y = if c < r {
                                let other = if c < half { -n[c + half] } else { n[c - half] };
                                n[c] * cos[s * r + c] + other * sin[s * r + c]
                            } else {
                                n[c]
                            };
                            dst[o + c] = bf16::from_f32(y);
                        }
                    }
                }
            }
        }
        out
    }

    /// See [`super::h3v_merge_heads_bf16_device`].
    pub fn merge_heads(
        src: &[bf16],
        batch: usize,
        heads: usize,
        seq: usize,
        d: usize,
    ) -> Vec<bf16> {
        let mut out = vec![bf16::ZERO; src.len()];
        for b in 0..batch {
            for s in 0..seq {
                for h in 0..heads {
                    for p in 0..d {
                        out[((b * seq + s) * heads + h) * d + p] =
                            src[((b * heads + h) * seq + s) * d + p];
                    }
                }
            }
        }
        out
    }

    /// See [`super::h3v_swiglu_bf16_device`].
    pub fn swiglu(x: &[bf16], bias: &[f32], half: usize) -> Vec<bf16> {
        x.chunks(2 * half)
            .flat_map(|row| {
                (0..half).map(move |c| {
                    let v = row[c].to_f32() + bias[c];
                    let g = row[half + c].to_f32() + bias[half + c];
                    bf16::from_f32(v * (g / (1.0 + (-g).exp())))
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod h3v_tests {
    use super::h3v_host;
    use crate::rt::tensor::CudaTensor;
    use half::bf16;

    fn seeded(n: usize, k: f32) -> Vec<f32> {
        (0..n).map(|i| (i as f32 * k).sin() * 1.3).collect()
    }

    fn bf16_round(v: &[f32]) -> Vec<f32> {
        v.iter().map(|&x| bf16::from_f32(x).to_f32()).collect()
    }

    fn close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            // One bf16 ulp: reduction order may flip a rounding.
            assert!(
                (g - w).abs() <= 1e-2 * w.abs().max(1e-2),
                "{what}[{i}]: {g} vs {w}"
            );
        }
    }

    /// The twins compute what the unfused tensor ops of the H3 ViT compute
    /// (bias, per-head RMSNorm, rope_half, BHSD, SwiGLU, residual + RMSNorm),
    /// rounded to bf16 where the next GEMM would round it.
    #[test]
    fn host_twins_match_the_unfused_ops() {
        let (batch, seq, heads, d, r) = (2usize, 5usize, 2usize, 32usize, 12usize);
        let (rows, inner) = (batch * seq, heads * d);
        let qkv: Vec<bf16> = seeded(rows * 3 * inner, 0.37)
            .iter()
            .map(|&x| bf16::from_f32(x))
            .collect();
        let bias = seeded(3 * inner, 0.11);
        let (cos, sin) = (seeded(seq * r, 0.23), seeded(seq * r, 0.29));
        let got = h3v_host::qkv_heads(&qkv, &bias, &cos, &sin, batch, seq, heads, d, r, 1e-5);
        let packed = CudaTensor::from_vec(
            qkv.iter()
                .enumerate()
                .map(|(i, v)| v.to_f32() + bias[i % (3 * inner)])
                .collect(),
            vec![batch, seq, 3 * inner],
        )
        .unwrap();
        let (ct, st) = (
            CudaTensor::from_vec(cos, vec![seq, r]).unwrap(),
            CudaTensor::from_vec(sin, vec![seq, r]).unwrap(),
        );
        let unit = CudaTensor::from_vec(vec![1.0; d], vec![d]).unwrap();
        for (which, want) in got.iter().enumerate() {
            let t = packed
                .narrow(2, which * inner, inner)
                .unwrap()
                .reshape(vec![batch, seq, heads, d])
                .unwrap();
            let t = if which < 2 {
                t.rms_norm(&unit, 1e-5)
                    .unwrap()
                    .transpose(1, 2)
                    .unwrap()
                    .rope_half(&ct, &st)
                    .unwrap()
            } else {
                t.transpose(1, 2).unwrap()
            };
            let want_f: Vec<f32> = want.iter().map(|v| v.to_f32()).collect();
            close(
                &want_f,
                &bf16_round(&t.host_cow().unwrap()),
                &format!("qkv {which}"),
            );
        }

        let half = 7usize;
        let ff: Vec<bf16> = seeded(rows * 2 * half, 0.53)
            .iter()
            .map(|&x| bf16::from_f32(x))
            .collect();
        let ff_bias = seeded(2 * half, 0.17);
        let h = CudaTensor::from_vec(
            ff.iter()
                .enumerate()
                .map(|(i, v)| v.to_f32() + ff_bias[i % (2 * half)])
                .collect(),
            vec![rows, 2 * half],
        )
        .unwrap();
        let want = h
            .narrow(1, 0, half)
            .unwrap()
            .mul(&h.narrow(1, half, half).unwrap().silu())
            .unwrap();
        let got: Vec<f32> = h3v_host::swiglu(&ff, &ff_bias, half)
            .iter()
            .map(|v| v.to_f32())
            .collect();
        close(&got, &bf16_round(&want.host_cow().unwrap()), "swiglu");

        let width = 16usize;
        let x = seeded(rows * width, 0.07);
        let upd: Vec<bf16> = seeded(rows * width, 0.41)
            .iter()
            .map(|&x| bf16::from_f32(x))
            .collect();
        let (b, s, w) = (seeded(width, 0.3), seeded(width, 0.5), seeded(width, 0.7));
        let (got_x, got_n) =
            h3v_host::residual_norm(&x, width, Some((&upd, &b, &s)), Some(&w), 1e-5);
        let xt = CudaTensor::from_vec(x, vec![rows, width]).unwrap();
        let a = CudaTensor::from_vec(
            upd.iter()
                .enumerate()
                .map(|(i, v)| v.to_f32() + b[i % width])
                .collect(),
            vec![rows, width],
        )
        .unwrap();
        let st = CudaTensor::from_vec(s, vec![width]).unwrap();
        let want_x = xt.add(&a.mul(&st).unwrap()).unwrap();
        close(&got_x, &want_x.host_cow().unwrap(), "residual");
        let wt = CudaTensor::from_vec(w, vec![width]).unwrap();
        let want_n = want_x.rms_norm(&wt, 1e-5).unwrap();
        let got_n: Vec<f32> = got_n.unwrap().iter().map(|v| v.to_f32()).collect();
        close(&got_n, &bf16_round(&want_n.host_cow().unwrap()), "norm");

        let bhsd: Vec<bf16> = seeded(rows * inner, 0.19)
            .iter()
            .map(|&x| bf16::from_f32(x))
            .collect();
        let merged = h3v_host::merge_heads(&bhsd, batch, heads, seq, d);
        let t = CudaTensor::from_vec(
            bhsd.iter().map(|v| v.to_f32()).collect(),
            vec![batch, heads, seq, d],
        )
        .unwrap()
        .transpose(1, 2)
        .unwrap();
        let merged: Vec<f32> = merged.iter().map(|v| v.to_f32()).collect();
        assert_eq!(merged, t.host_cow().unwrap().into_owned());
    }
}
// ==== endregion: h3 video vae ====

/// The base of a weight [`lora_fuse_bf16_device`] merges into.
#[cfg(feature = "cuda")]
pub enum LoraBase<'a> {
    /// bf16 as on disk (widened exactly).
    Bf16(&'a CudaSlice<half::bf16>),
    /// f32 as on disk.
    F32(&'a CudaSlice<f32>),
    /// A `.set_weight` replacement: `w = values * scale`.
    Replacement(&'a CudaSlice<f32>, f32),
}

/// `(A [rank, cols], B [rows, rank], multiplier)` of a low-rank pair.
#[cfg(feature = "cuda")]
pub struct LoraPairDev<'a> {
    pub a: &'a CudaSlice<f32>,
    pub b: &'a CudaSlice<f32>,
    pub rank: usize,
    pub multiplier: f32,
}

/// One adapter merge on the device into `out` (`rows x cols` bf16): the host
/// merge's arithmetic element for element (see `lora_fuse_bf16` in
/// kernels.cu), so the bits equal the host path's.
#[cfg(feature = "cuda")]
pub fn lora_fuse_bf16_device(
    base: LoraBase<'_>,
    pair: Option<LoraPairDev<'_>>,
    diff: Option<(&CudaSlice<f32>, f32)>,
    out: &mut cudarc::driver::CudaViewMut<'_, half::bf16>,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let n = rows * cols;
    check("lora_fuse out", out.len() == n)?;
    let dev = ctx()?;
    // Unused inputs still need a pointer to bind.
    let dummy16 = unsafe { dev.stream.alloc::<half::bf16>(1) }.map_err(err)?;
    let dummy32 = unsafe { dev.stream.alloc::<f32>(1) }.map_err(err)?;
    let (base16, base32, mode, rscale) = match base {
        LoraBase::Bf16(w) => {
            check("lora_fuse base", w.len() == n)?;
            (w, &dummy32, 0i32, 1.0f32)
        }
        LoraBase::F32(w) => {
            check("lora_fuse base", w.len() == n)?;
            (&dummy16, w, 1, 1.0)
        }
        LoraBase::Replacement(w, s) => {
            check("lora_fuse replacement", w.len() == n)?;
            (&dummy16, w, 2, s)
        }
    };
    let (a, b, rank, mult, has_pair) = match &pair {
        Some(p) => {
            check(
                "lora_fuse pair",
                p.rank > 0 && p.a.len() == p.rank * cols && p.b.len() == rows * p.rank,
            )?;
            (p.a, p.b, p.rank as i32, p.multiplier, 1i32)
        }
        None => (&dummy32, &dummy32, 0, 0.0, 0),
    };
    let (d, dscale, has_diff) = match diff {
        Some((d, s)) => {
            check("lora_fuse diff", d.len() == n)?;
            (d, s, 1i32)
        }
        None => (&dummy32, 0.0f32, 0),
    };
    let (rows_i, cols_i) = (rows as i64, cols as i64);
    launch!(dev.stream, &dev.kernels.lora_fuse_bf16, cfg_n(n);
        base16, base32, &mode, &rscale, a, b, &rank, &mult, &has_pair, d, &dscale, &has_diff,
        out, &rows_i, &cols_i)
    .map_err(err)?;
    Ok(())
}
