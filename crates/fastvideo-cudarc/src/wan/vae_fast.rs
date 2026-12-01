//! The Wan VAE decoder channels-last: bf16 `[t, h, w, c]` activations between
//! the implicit-GEMM convs (ADR-0024 step 3, WO-3b-iv B2).
//!
//! The NCDHW f32 decoder in [`super`] builds every causal conv's input by
//! `cat` of the feat cache and `pad_zeros` of the time padding, casts it to
//! bf16 for the kernel and the output back, and splits the big stages into
//! 4 GB pieces by `narrow` + `cat`: increment A's trace put those copies at
//! 32 % of the Wan 2.2 decode, as much as the convs themselves
//! (`docs/perf/2026-11-25-conv-routes.md`). Here, as in `ltx2/vae_fast.rs`:
//!
//! * every conv site reads one bf16 `[2 + t, h, w, c]` ring ([`device::Act`]):
//!   its two history frames (`CACHE_T`: zeros on the first chunk, the last
//!   two input frames of the previous chunk after, [`ring`]) ahead of the
//!   chunk's frames, so the conv takes a view and no copy exists but the
//!   two-frame history save;
//! * the convs run on the NDHWC entry `conv3d_igemm_nhwc_bf16` (the TMA
//!   kernel where the geometry allows, the base kernel elsewhere), the 2-D
//!   upsampler convs as `kd = 1`, on the filters packed once as the kernel's
//!   `[N, kd, kh, kw, c]` (`CausalConv3d::packed_filter`,
//!   `Resample::packed_filter`); a conv's output frames are chunked by
//!   [`ring::launch_frames`] instead of the 4 GB split;
//! * the glue is the `wan_*` kernels of `wan/kernels/vae_fast.cu`: the bias,
//!   residual add, per-pixel RMS norm with gamma and SiLU in one pass
//!   (`wan_rms_silu_nhwc`, writing the hidden state and the next ring's
//!   interior), the upsamplers' gathers, Wan 2.2's `DupUp3D` shortcut, the
//!   output's unpatchify and clamp as f32 `[f, 3, H, W]` frames;
//! * the mid attention block (latent resolution) runs the existing f32
//!   `AttentionBlock::forward` between two layout conversions.
//!
//! The pass is the default wherever the implicit GEMM is the served conv
//! route (`FASTVIDEO_CONV3D=auto` on sm_90+, or `igemm`); owner decision
//! 2026-12-01 on the oracle gate (63.97 dB against the Diffusers reference,
//! `docs/perf/2026-11-25-conv-routes.md` "The Wan 2.2 oracle").
//! `FASTVIDEO_WAN_VAE_FAST=0` keeps the f32 NCDHW decoder; so does any conv
//! route other than the implicit GEMM.

use super::CACHE_T;

/// `wan_rms_silu_nhwc` flags (must match `vae_fast.cu`).
pub mod flags {
    pub const Y: i32 = 1;
    pub const BIAS: i32 = 2;
    pub const READ_X: i32 = 4;
    pub const WRITE_X: i32 = 8;
    pub const WRITE_P: i32 = 16;
    pub const SILU: i32 = 32;
}

/// `FASTVIDEO_WAN_VAE_FAST`: the channels-last decoder pass (where the
/// implicit GEMM is the served conv route); default on, `0` turns it off.
pub fn enabled() -> bool {
    static ON: crate::rt::envflag::CachedBool = crate::rt::envflag::CachedBool::new();
    ON.get_or_init(|| crate::rt::envflag::bool_flag("FASTVIDEO_WAN_VAE_FAST", true))
}

/// Plain-Rust twins of the `wan_*` kernels (what their checks compare them
/// with). bf16 values travel as [`half::bf16`]; the arithmetic is the
/// kernels' f32 arithmetic, rounded where they store.
pub mod host {
    use half::bf16;

    fn r(v: f32) -> bf16 {
        bf16::from_f32(v)
    }

    /// See `wan_rms_silu_nhwc` over `pixels` pixels of `c` channels: `y` the
    /// conv output (`Y`), `bias` (`BIAS`), `x` the hidden state read
    /// (`READ_X`) and written (`WRITE_X`), `p` the norm output (`WRITE_P`,
    /// SiLU under `SILU`).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_silu(
        y: Option<&[bf16]>,
        bias: Option<&[f32]>,
        gamma: &[f32],
        x: &mut [bf16],
        p: &mut [bf16],
        pixels: usize,
        c: usize,
        eps: f32,
        flags: i32,
    ) {
        use super::flags as f;
        let mut v = vec![0f32; c];
        for q in 0..pixels {
            let off = q * c;
            for (ch, vv) in v.iter_mut().enumerate() {
                let mut a = 0.0f32;
                if flags & f::Y != 0 {
                    a = y.expect("y")[off + ch].to_f32();
                    if flags & f::BIAS != 0 {
                        a += bias.expect("bias")[ch];
                    }
                }
                if flags & f::READ_X != 0 {
                    a += x[off + ch].to_f32();
                }
                if flags & f::WRITE_X != 0 {
                    x[off + ch] = r(a);
                    a = x[off + ch].to_f32();
                }
                *vv = a;
            }
            if flags & f::WRITE_P == 0 {
                continue;
            }
            let ss: f32 = v.iter().map(|a| a * a).sum();
            let inv = 1.0 / (ss / c as f32 + eps).sqrt();
            for (ch, a) in v.iter().enumerate() {
                let mut n = a * inv * gamma[ch];
                if flags & f::SILU != 0 {
                    n /= 1.0 + (-n).exp();
                }
                p[off + ch] = r(n);
            }
        }
    }

    /// See `wan_ncdhw_to_nhwc_bf16`: f32 `[c, t, p]` → bf16 `[t, p, c]`.
    pub fn ncdhw_to_nhwc(x: &[f32], c: usize, t: usize, p: usize) -> Vec<bf16> {
        let mut out = vec![bf16::ZERO; c * t * p];
        for tt in 0..t {
            for q in 0..p {
                for ch in 0..c {
                    out[(tt * p + q) * c + ch] = r(x[(ch * t + tt) * p + q]);
                }
            }
        }
        out
    }

    /// See `wan_nhwc_to_ncdhw_f32`: bf16 `[t, p, c]` → f32 `[c, t, p]`.
    pub fn nhwc_to_ncdhw(x: &[bf16], c: usize, t: usize, p: usize) -> Vec<f32> {
        let mut out = vec![0f32; c * t * p];
        for ch in 0..c {
            for tt in 0..t {
                for q in 0..p {
                    out[(ch * t + tt) * p + q] = x[(tt * p + q) * c + ch].to_f32();
                }
            }
        }
        out
    }

    /// See `wan_upsample_nhwc`: `inp` `[t_in, h, w, ft * c]` (+ `bias`) →
    /// `[t_in * ft, 2h, 2w, c]`, nearest in space, channel halves to frames.
    pub fn upsample(
        inp: &[bf16],
        bias: Option<&[f32]>,
        t_in: usize,
        h: usize,
        w: usize,
        c: usize,
        ft: usize,
    ) -> Vec<bf16> {
        let (hh, ww) = (2 * h, 2 * w);
        let mut out = vec![bf16::ZERO; t_in * ft * hh * ww * c];
        for to in 0..t_in * ft {
            let (ti, j) = (to / ft, to % ft);
            for ho in 0..hh {
                for wo in 0..ww {
                    for ch in 0..c {
                        let ci = j * c + ch;
                        let mut v = inp[((ti * h + ho / 2) * w + wo / 2) * ft * c + ci].to_f32();
                        if let Some(b) = bias {
                            v += b[ci];
                        }
                        out[((to * hh + ho) * ww + wo) * c + ch] = r(v);
                    }
                }
            }
        }
        out
    }

    /// See `wan_dup_up_nhwc` (`vae22::dup_up` on NHWC): `x` `[t, h, w, c]` →
    /// `[t * ft - drop, h * fs, w * fs, out_c]`.
    #[allow(clippy::too_many_arguments)]
    pub fn dup_up(
        x: &[bf16],
        t: usize,
        h: usize,
        w: usize,
        c: usize,
        out_c: usize,
        ft: usize,
        fs: usize,
        drop: usize,
    ) -> Vec<bf16> {
        let f = ft * fs * fs;
        let rep = out_c * f / c;
        let (hh, ww) = (h * fs, w * fs);
        let t_out = t * ft - drop;
        let mut out = vec![bf16::ZERO; t_out * hh * ww * out_c];
        for fo in 0..t_out {
            let (ti, a) = ((fo + drop) / ft, (fo + drop) % ft);
            for ho in 0..hh {
                for wo in 0..ww {
                    for o in 0..out_c {
                        let (hi, p, wi, q) = (ho / fs, ho % fs, wo / fs, wo % fs);
                        let ci = (o * f + (a * fs + p) * fs + q) / rep;
                        out[((fo * hh + ho) * ww + wo) * out_c + o] =
                            x[((ti * h + hi) * w + wi) * c + ci];
                    }
                }
            }
        }
        out
    }

    /// See `wan_out_frames_f32`: `y` `[t, h, w, co * p * p]` + `bias`,
    /// unpatchified and clamped, as f32 `[t, co, h * p, w * p]`.
    pub fn out_frames(
        y: &[bf16],
        bias: &[f32],
        t: usize,
        h: usize,
        w: usize,
        co: usize,
        p: usize,
    ) -> Vec<f32> {
        let (hh, ww) = (h * p, w * p);
        let mut out = vec![0f32; t * co * hh * ww];
        for f in 0..t {
            for ch in 0..co {
                for ho in 0..hh {
                    for wo in 0..ww {
                        let (hi, ph, wi, pw) = (ho / p, ho % p, wo / p, wo % p);
                        let cy = (ch * p + pw) * p + ph;
                        let v = y[((f * h + hi) * w + wi) * co * p * p + cy].to_f32() + bias[cy];
                        out[((f * co + ch) * hh + ho) * ww + wo] = v.clamp(-1.0, 1.0);
                    }
                }
            }
        }
        out
    }
}

/// The frame-ring bookkeeping, apart from the device so it can be checked
/// against the feat cache's rules (`conv_cached`, `Resample::forward`).
pub mod ring {
    /// History frames ahead of a chunk in a causal conv's ring (`CACHE_T`).
    pub const HIST: usize = super::CACHE_T;

    /// A conv site's history between chunks: nothing yet (the first chunk
    /// reads zeros), the temporal upsampler's first-pass sentinel (`Rep`: the
    /// time conv skipped, the next chunk reads zeros), or the last two input
    /// frames of the previous chunk.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum Slot<F> {
        Empty,
        Rep,
        Frames(F),
    }

    impl<F> Slot<F> {
        /// What fills the ring's history frames: `Some(frames)` or zeros.
        pub fn history(&self) -> Option<&F> {
            match self {
                Slot::Frames(f) => Some(f),
                _ => None,
            }
        }

        /// The temporal upsampler's rule: the first chunk (an empty slot)
        /// skips the time conv and the doubling and leaves the sentinel.
        pub fn time_conv_runs(&self) -> bool {
            !matches!(self, Slot::Empty)
        }
    }

    /// The ring frame where the next history starts after a chunk of `n`
    /// frames: the last two frames of `[h0, h1, x0, .., x(n-1)]` are
    /// `n..n + 2` (`[h1, x0]` for a one-frame chunk, the last two chunk
    /// frames otherwise: `conv_cached`'s rule).
    pub const fn history_src(n: usize) -> usize {
        n
    }

    /// The view a `kd`-tap conv reads for output frames `t0..t0 + nt` of a
    /// ring with `hist` history frames: `(first ring frame, frames)`; `None`
    /// when the ring holds too little history.
    pub const fn conv_view(hist: usize, kd: usize, t0: usize, nt: usize) -> Option<(usize, usize)> {
        let need = kd - 1;
        if hist < need {
            return None;
        }
        Some((hist - need + t0, nt + need))
    }

    /// Bytes of bf16 conv input or output per launch, at most.
    pub const LAUNCH_BYTES: usize = 1 << 30;

    /// Output frames per conv launch over `p` pixels: the whole chunk `t`
    /// when a launch's wider side (`cin` / `cout` bf16 frames) stays under
    /// [`LAUNCH_BYTES`], fewer otherwise (the 4 GB split's replacement).
    pub fn launch_frames(p: usize, cin: usize, cout: usize, t: usize) -> usize {
        let by_bytes = LAUNCH_BYTES / (2 * p * cin.max(cout)).max(1);
        by_bytes.clamp(1, t.max(1))
    }

    /// `t` frames in the fewest chunks of at most `max` frames, as even as
    /// possible: `(first, len)` each (the LTX pass's rule).
    pub fn balanced(t: usize, max: usize) -> Vec<(usize, usize)> {
        if t == 0 {
            return Vec::new();
        }
        let n = t.div_ceil(max.max(1));
        let (base, extra) = (t / n, t % n);
        let mut out = Vec::with_capacity(n);
        let mut at = 0;
        for i in 0..n {
            let len = base + usize::from(i < extra);
            out.push((at, len));
            at += len;
        }
        out
    }

    /// History frames a block's hidden state carries: two when its own
    /// upsampler's time conv reads it (`Upsample3d`), else what the block it
    /// flows into unchanged (no upsampler) needs.
    pub fn block_hist(temporal: &[bool], has_up: &[bool], bi: usize) -> usize {
        if bi >= has_up.len() {
            return 0;
        }
        if has_up[bi] {
            if temporal[bi] {
                HIST
            } else {
                0
            }
        } else {
            block_hist(temporal, has_up, bi + 1)
        }
    }
}

#[cfg(feature = "cuda")]
pub(super) use device::{active, decode_chunk};
#[cfg(feature = "cuda")]
pub use device::{
    launch_dup_up, launch_ncdhw_to_nhwc, launch_nhwc_to_ncdhw, launch_out_frames, launch_rms_silu,
    launch_upsample, State,
};

#[cfg(feature = "cuda")]
mod device {
    use std::sync::Arc;

    use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
    use half::bf16;

    use super::super::{
        AttentionBlock, CausalConv3d, Decoder, Resample, ResampleMode, ResidualBlock,
    };
    use super::flags;
    use super::ring::{self, Slot, HIST};
    use crate::rt::device::{global_device, DeviceContext};
    use crate::rt::tensor::{CudaTensor, Result, TensorError};

    fn msg(s: impl Into<String>) -> TensorError {
        TensorError::Message(s.into())
    }

    fn err(e: impl std::fmt::Display) -> TensorError {
        TensorError::Message(e.to_string())
    }

    fn ctx() -> Result<Arc<DeviceContext>> {
        global_device().ok_or_else(|| msg("wan vae fast: no CUDA device"))
    }

    fn ptr<T>(dev: &DeviceContext, s: &CudaSlice<T>) -> u64 {
        let (p, _g) = s.device_ptr(&dev.stream);
        p
    }

    fn ptr_mut<T>(dev: &DeviceContext, s: &mut CudaSlice<T>) -> u64 {
        let (p, _g) = s.device_ptr_mut(&dev.stream);
        p
    }

    /// One thread per element; an error, not a silent truncation, past the
    /// grid's 32-bit element count (a large `FASTVIDEO_VAE_CHUNK` at 1080p).
    fn cfg_n(n: usize) -> Result<LaunchConfig> {
        let n = u32::try_from(n.max(1)).map_err(|_| {
            msg(format!(
                "wan vae fast: {n} elements in one launch, more than u32"
            ))
        })?;
        Ok(LaunchConfig::for_num_elems(n))
    }

    /// A pinned f32 weight's device address.
    fn f32_ptr(dev: &DeviceContext, t: &CudaTensor, what: &str) -> Result<u64> {
        t.device_slice()
            .map(|s| ptr(dev, s))
            .ok_or_else(|| msg(format!("wan vae fast: {what} not on the device")))
    }

    // ---- kernel launchers (raw device addresses) ----------------------------

    /// `wan_rms_silu_nhwc` over `pixels` pixels; `y`, `x`, `p` point at the
    /// chunk's first frame (a 0 address is unread / unwritten).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rms_silu(
        dev: &DeviceContext,
        y: u64,
        bias: u64,
        gamma: u64,
        x: u64,
        p: u64,
        pixels: usize,
        c: usize,
        eps: f32,
        fl: i32,
    ) -> Result<()> {
        if c == 0 || !c.is_multiple_of(4) || c > 1024 {
            return Err(msg(format!("wan_rms_silu_nhwc: {c} channels")));
        }
        let blocks = u32::try_from(pixels.div_ceil(8).max(1))
            .map_err(|_| msg(format!("wan_rms_silu_nhwc: {pixels} pixels in one launch")))?;
        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (n_i, c_i) = (pixels as i64, c as i32);
        crate::rt::stats::record_launch();
        let mut b = dev.stream.launch_builder(&dev.kernels.wan_rms_silu_nhwc);
        b.arg(&y)
            .arg(&bias)
            .arg(&gamma)
            .arg(&x)
            .arg(&p)
            .arg(&n_i)
            .arg(&c_i)
            .arg(&eps)
            .arg(&fl);
        unsafe { b.launch(cfg) }.map(|_| ()).map_err(err)
    }

    /// `wan_ncdhw_to_nhwc_bf16`: f32 `[c, t, p]` → bf16 `[t, p, c]`.
    pub fn launch_ncdhw_to_nhwc(
        dev: &DeviceContext,
        x: u64,
        out: u64,
        c: usize,
        t: usize,
        p: usize,
    ) -> Result<()> {
        let (c_i, t_i, p_i) = (c as i64, t as i64, p as i64);
        crate::rt::stats::record_launch();
        let mut b = dev
            .stream
            .launch_builder(&dev.kernels.wan_ncdhw_to_nhwc_bf16);
        b.arg(&x).arg(&out).arg(&c_i).arg(&t_i).arg(&p_i);
        unsafe { b.launch(cfg_n(c * t * p)?) }
            .map(|_| ())
            .map_err(err)
    }

    /// `wan_nhwc_to_ncdhw_f32`: bf16 `[t, p, c]` → f32 `[c, t, p]`.
    pub fn launch_nhwc_to_ncdhw(
        dev: &DeviceContext,
        x: u64,
        out: u64,
        c: usize,
        t: usize,
        p: usize,
    ) -> Result<()> {
        let (c_i, t_i, p_i) = (c as i64, t as i64, p as i64);
        crate::rt::stats::record_launch();
        let mut b = dev
            .stream
            .launch_builder(&dev.kernels.wan_nhwc_to_ncdhw_f32);
        b.arg(&x).arg(&out).arg(&c_i).arg(&t_i).arg(&p_i);
        unsafe { b.launch(cfg_n(c * t * p)?) }
            .map(|_| ())
            .map_err(err)
    }

    /// `wan_upsample_nhwc`: `[t_in, h, w, ft * c]` (+ bias when nonzero) →
    /// `[t_in * ft, 2h, 2w, c]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_upsample(
        dev: &DeviceContext,
        inp: u64,
        bias: u64,
        out: u64,
        t_in: usize,
        h: usize,
        w: usize,
        c: usize,
        ft: usize,
    ) -> Result<()> {
        let (t_i, h_i, w_i, c_i) = (t_in as i64, h as i64, w as i64, c as i64);
        let (ft_i, has) = (ft as i32, i32::from(bias != 0));
        crate::rt::stats::record_launch();
        let mut b = dev.stream.launch_builder(&dev.kernels.wan_upsample_nhwc);
        b.arg(&inp)
            .arg(&bias)
            .arg(&out)
            .arg(&t_i)
            .arg(&h_i)
            .arg(&w_i)
            .arg(&c_i)
            .arg(&ft_i)
            .arg(&has);
        unsafe { b.launch(cfg_n(t_in * ft * 4 * h * w * c)?) }
            .map(|_| ())
            .map_err(err)
    }

    /// `wan_dup_up_nhwc`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dup_up(
        dev: &DeviceContext,
        x: u64,
        out: u64,
        t: usize,
        h: usize,
        w: usize,
        c: usize,
        out_c: usize,
        ft: usize,
        fs: usize,
        drop: usize,
    ) -> Result<()> {
        let a = [t, h, w, c, out_c].map(|v| v as i64);
        let b3 = [ft, fs, drop].map(|v| v as i32);
        let n = (t * ft - drop) * h * fs * w * fs * out_c;
        crate::rt::stats::record_launch();
        let mut b = dev.stream.launch_builder(&dev.kernels.wan_dup_up_nhwc);
        b.arg(&x).arg(&out);
        for v in &a {
            b.arg(v);
        }
        for v in &b3 {
            b.arg(v);
        }
        unsafe { b.launch(cfg_n(n)?) }.map(|_| ()).map_err(err)
    }

    /// `wan_out_frames_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_out_frames(
        dev: &DeviceContext,
        y: u64,
        bias: u64,
        out: u64,
        t: usize,
        h: usize,
        w: usize,
        co: usize,
        p: usize,
    ) -> Result<()> {
        let a = [t, h, w, co].map(|v| v as i64);
        let p_i = p as i32;
        crate::rt::stats::record_launch();
        let mut b = dev.stream.launch_builder(&dev.kernels.wan_out_frames_f32);
        b.arg(&y).arg(&bias).arg(&out);
        for v in &a {
            b.arg(v);
        }
        b.arg(&p_i);
        unsafe { b.launch(cfg_n(t * co * h * p * w * p)?) }
            .map(|_| ())
            .map_err(err)
    }

    // ---- activations ----------------------------------------------------------

    /// A bf16 activation `[hist + t, h, w, c]`: frames `hist..` are the
    /// chunk, the `hist` frames before them a conv site's history.
    pub(super) struct Act {
        buf: CudaSlice<bf16>,
        hist: usize,
        t: usize,
        h: usize,
        w: usize,
        c: usize,
        /// Holds Wan 2.2's `DupUp3D` shortcut, which the upsampler conv's
        /// output pass adds to.
        has_dup: bool,
    }

    impl Act {
        fn new(
            dev: &DeviceContext,
            hist: usize,
            t: usize,
            h: usize,
            w: usize,
            c: usize,
        ) -> Result<Self> {
            let buf = unsafe { dev.stream.alloc::<bf16>(((hist + t) * h * w * c).max(1)) }
                .map_err(err)?;
            Ok(Self {
                buf,
                hist,
                t,
                h,
                w,
                c,
                has_dup: false,
            })
        }

        fn p(&self) -> usize {
            self.h * self.w
        }

        /// Bytes per frame.
        fn frame_bytes(&self) -> u64 {
            (self.p() * self.c * 2) as u64
        }

        /// The address of chunk frame `t` (ring frame `hist + t`).
        fn frame(&mut self, dev: &DeviceContext, t: usize) -> u64 {
            ptr_mut(dev, &mut self.buf) + (self.hist + t) as u64 * self.frame_bytes()
        }
    }

    /// The conv sites' histories across chunks, in reservation order (every
    /// chunk reserves the same sites in the same order, as `FeatCache`).
    pub struct State {
        slots: Vec<Slot<CudaSlice<bf16>>>,
        idx: usize,
    }

    impl Default for State {
        fn default() -> Self {
            Self::new()
        }
    }

    impl State {
        pub fn new() -> Self {
            Self {
                slots: Vec::new(),
                idx: 0,
            }
        }

        fn begin(&mut self) {
            self.idx = 0;
        }

        fn reserve(&mut self) -> usize {
            let i = self.idx;
            if i >= self.slots.len() {
                self.slots.push(Slot::Empty);
            }
            self.idx += 1;
            i
        }

        /// Site `i`'s history into `act`'s history frames (zeros when none).
        fn fill(&self, dev: &DeviceContext, i: usize, act: &mut Act) -> Result<()> {
            let n = HIST * act.p() * act.c;
            if act.hist != HIST {
                return Err(msg("wan vae fast: a ring without history"));
            }
            let mut dst = act.buf.slice_mut(0..n);
            match self.slots[i].history() {
                Some(f) => {
                    if f.len() != n {
                        return Err(msg(format!(
                            "wan vae fast: site {i} history {} elements, the ring wants {n}",
                            f.len()
                        )));
                    }
                    dev.stream.memcpy_dtod(f, &mut dst).map_err(err)
                }
                None => dev.stream.memset_zeros(&mut dst).map_err(err),
            }
        }

        /// Site `i`'s history after the chunk: the last two frames of the
        /// ring's input (`ring::history_src`), a two-frame copy.
        fn save(&mut self, dev: &DeviceContext, i: usize, act: &Act) -> Result<()> {
            let fr = act.p() * act.c;
            let at = ring::history_src(act.t) * fr;
            let src = act.buf.slice(at..at + HIST * fr);
            let mut keep = unsafe { dev.stream.alloc::<bf16>(HIST * fr) }.map_err(err)?;
            dev.stream.memcpy_dtod(&src, &mut keep).map_err(err)?;
            self.slots[i] = Slot::Frames(keep);
            Ok(())
        }
    }

    /// A conv site's ring for one chunk: history filled on `open`, saved on
    /// `close`.
    struct Ring {
        act: Act,
        site: usize,
    }

    fn open(
        dev: &DeviceContext,
        st: &mut State,
        t: usize,
        h: usize,
        w: usize,
        c: usize,
    ) -> Result<Ring> {
        let mut act = Act::new(dev, HIST, t, h, w, c)?;
        let site = st.reserve();
        st.fill(dev, site, &mut act)?;
        Ok(Ring { act, site })
    }

    fn close(dev: &DeviceContext, st: &mut State, ring: Ring) -> Result<()> {
        st.save(dev, ring.site, &ring.act)
    }

    // ---- convs ------------------------------------------------------------------

    /// A conv as the NDHWC entry runs it: the packed `[N, kd, kh, kw, c]`
    /// bf16 filter, the bias address, the geometry.
    struct Conv<'a> {
        w: &'a CudaSlice<bf16>,
        bias: u64,
        cin: usize,
        cout: usize,
        k: [usize; 3],
        pad: [usize; 3],
    }

    fn conv_ref<'a>(dev: &DeviceContext, c: &'a CausalConv3d) -> Result<Conv<'a>> {
        let w = c
            .packed_filter()?
            .ok_or_else(|| msg("wan vae fast: conv weight not on the device"))?;
        let s = &c.weight.shape;
        Ok(Conv {
            w,
            bias: f32_ptr(dev, &c.bias, "conv bias")?,
            cin: s[1],
            cout: s[0],
            k: [s[2], s[3], s[4]],
            pad: c.pad,
        })
    }

    fn conv2d_ref<'a>(dev: &DeviceContext, r: &'a Resample) -> Result<Conv<'a>> {
        let w = r
            .packed_filter()?
            .ok_or_else(|| msg("wan vae fast: upsampler conv weight not on the device"))?;
        let s = &r.conv_w.shape;
        Ok(Conv {
            w,
            bias: f32_ptr(dev, &r.conv_b, "upsampler conv bias")?,
            cin: s[1],
            cout: s[0],
            k: [1, s[2], s[3]],
            pad: [0, 1, 1],
        })
    }

    /// Run `conv` over every chunk frame of `x`, in launches of at most
    /// [`ring::launch_frames`] output frames, handing each launch's
    /// `[nt, h, w, cout]` bf16 output (no bias) to `then(dev, y, t0, nt)`.
    fn conv_pass(
        dev: &DeviceContext,
        conv: &Conv,
        x: &Act,
        mut then: impl FnMut(&DeviceContext, u64, usize, usize) -> Result<()>,
    ) -> Result<()> {
        if x.c != conv.cin {
            return Err(msg(format!(
                "wan vae fast conv: {} channels in, the filter wants {}",
                x.c, conv.cin
            )));
        }
        let p = x.p();
        let plan = ring::balanced(x.t, ring::launch_frames(p, conv.cin, conv.cout, x.t));
        let biggest = plan.iter().map(|c| c.1).max().unwrap_or(0);
        let mut y =
            unsafe { dev.stream.alloc::<bf16>((biggest * p * conv.cout).max(1)) }.map_err(err)?;
        let [kd, kh, kw] = conv.k;
        for (t0, nt) in plan {
            let (first, frames) = ring::conv_view(x.hist, kd, t0, nt)
                .ok_or_else(|| msg("wan vae fast conv: the ring holds too little history"))?;
            let xv = x
                .buf
                .slice(first * p * conv.cin..(first + frames) * p * conv.cin);
            let shape = crate::rt::conv::conv3d_igemm_nhwc_bf16(
                dev,
                &xv,
                conv.w,
                &mut y.slice_mut(0..nt * p * conv.cout),
                &[1, conv.cin, frames, x.h, x.w],
                &[conv.cout, conv.cin, kd, kh, kw],
                &[0, conv.pad[1], conv.pad[2]],
                &[1, 1, 1],
            )
            .map_err(err)?;
            if shape[2..] != [nt, x.h, x.w] {
                return Err(msg(format!(
                    "wan vae fast conv: output {shape:?} for {nt} frames of {}x{}",
                    x.h, x.w
                )));
            }
            let yp = ptr(dev, &y);
            then(dev, yp, t0, nt)?;
        }
        Ok(())
    }

    // ---- the decoder ------------------------------------------------------------

    /// One up block of either decoder.
    struct BlockRef<'a> {
        resnets: &'a [ResidualBlock],
        up: Option<&'a Resample>,
        /// Wan 2.2's `DupUp3D(.., out_c, ft, 2)` shortcut.
        dup: Option<(usize, usize)>,
    }

    /// Either decoder's parts in decode order.
    struct DecRef<'a> {
        conv_in: &'a CausalConv3d,
        mid_res0: &'a ResidualBlock,
        mid_attn: &'a AttentionBlock,
        mid_res1: &'a ResidualBlock,
        blocks: Vec<BlockRef<'a>>,
        norm_out: &'a CudaTensor,
        conv_out: &'a CausalConv3d,
    }

    impl<'a> DecRef<'a> {
        fn new(dec: &'a Decoder) -> Self {
            match dec {
                Decoder::V21(d) => Self {
                    conv_in: &d.conv_in,
                    mid_res0: &d.mid_res0,
                    mid_attn: &d.mid_attn,
                    mid_res1: &d.mid_res1,
                    blocks: d
                        .up_blocks
                        .iter()
                        .map(|b| BlockRef {
                            resnets: &b.resnets,
                            up: b.upsample.as_ref(),
                            dup: None,
                        })
                        .collect(),
                    norm_out: &d.norm_out,
                    conv_out: &d.conv_out,
                },
                Decoder::V22(d) => Self {
                    conv_in: &d.conv_in,
                    mid_res0: &d.mid_res0,
                    mid_attn: &d.mid_attn,
                    mid_res1: &d.mid_res1,
                    blocks: d
                        .blocks
                        .iter()
                        .map(|b| BlockRef {
                            resnets: &b.resnets,
                            up: b.up.as_ref(),
                            dup: b.shortcut,
                        })
                        .collect(),
                    norm_out: &d.norm_out,
                    conv_out: &d.conv_out,
                },
            }
        }

        /// History frames the hidden state entering block `bi` carries.
        fn block_hist(&self, bi: usize) -> usize {
            let temporal: Vec<bool> = self
                .blocks
                .iter()
                .map(|b| {
                    b.up.is_some_and(|u| matches!(u.mode, ResampleMode::Upsample3d))
                })
                .collect();
            let has_up: Vec<bool> = self.blocks.iter().map(|b| b.up.is_some()).collect();
            ring::block_hist(&temporal, &has_up, bi)
        }
    }

    /// Why the channels-last pass cannot run this decoder, if it can't.
    pub(in crate::wan::vae) fn unsupported(dec: &Decoder) -> Option<String> {
        let g = DecRef::new(dec);
        let conv = |c: &CausalConv3d, what: &str| -> Option<String> {
            let s = &c.weight.shape;
            if s.len() != 5 || c.stride != [1, 1, 1] {
                return Some(format!("{what}: weight {s:?} stride {:?}", c.stride));
            }
            if !s[1].is_multiple_of(8) {
                return Some(format!("{what}: {} input channels", s[1]));
            }
            if s[3] != 2 * c.pad[1] + 1 || s[4] != 2 * c.pad[2] + 1 {
                return Some(format!("{what}: {s:?} is not a same-size conv"));
            }
            if s[2] != 1 && s[2] != HIST + 1 {
                return Some(format!("{what}: {} time taps", s[2]));
            }
            None
        };
        let normed = |c: usize, what: &str| -> Option<String> {
            (!c.is_multiple_of(4) || c > 1024).then(|| format!("{what}: {c} channels"))
        };
        let resnet = |r: &ResidualBlock, what: &str| -> Option<String> {
            conv(&r.conv1, what)
                .or_else(|| conv(&r.conv2, what))
                .or_else(|| r.shortcut.as_ref().and_then(|s| conv(s, what)))
                .or_else(|| normed(r.conv1.weight.shape[1], what))
                .or_else(|| normed(r.conv1.weight.shape[0], what))
        };
        if let Some(w) = conv(g.conv_in, "conv_in").or_else(|| conv(g.conv_out, "conv_out")) {
            return Some(w);
        }
        for (r, what) in [(g.mid_res0, "mid resnet 0"), (g.mid_res1, "mid resnet 1")] {
            if let Some(w) = resnet(r, what) {
                return Some(w);
            }
        }
        if g.blocks.is_empty() {
            return Some("no up blocks".into());
        }
        for (bi, b) in g.blocks.iter().enumerate() {
            if b.resnets.is_empty() {
                return Some(format!("block {bi} without resnets"));
            }
            for r in b.resnets {
                if let Some(w) = resnet(r, &format!("block {bi}")) {
                    return Some(w);
                }
            }
            if let Some(up) = b.up {
                let s = &up.conv_w.shape;
                if s.len() != 4 || s[2] != 3 || s[3] != 3 || !s[1].is_multiple_of(8) {
                    return Some(format!("block {bi}: upsampler conv {s:?}"));
                }
                // Its output pass (bias, the DupUp3D add) is the norm kernel.
                if let Some(w) = normed(s[0], &format!("block {bi} upsampler conv")) {
                    return Some(w);
                }
                match (up.mode, &up.time_conv) {
                    (ResampleMode::Upsample3d, Some(tc)) => {
                        if let Some(w) = conv(tc, &format!("block {bi} time conv")) {
                            return Some(w);
                        }
                        if tc.weight.shape[0] != 2 * tc.weight.shape[1] {
                            return Some(format!("block {bi}: time conv {:?}", tc.weight.shape));
                        }
                    }
                    (ResampleMode::Upsample3d, None) => {
                        return Some(format!(
                            "block {bi}: temporal upsampler without a time conv"
                        ))
                    }
                    (ResampleMode::Upsample2d, _) => {}
                }
                if let Some((out_c, ft)) = b.dup {
                    let in_c = b.resnets[0].conv1.weight.shape[1];
                    if out_c != s[0] || !(out_c * ft * 4).is_multiple_of(in_c) {
                        return Some(format!("block {bi}: DupUp3D {in_c} -> {out_c} x {ft}"));
                    }
                }
            } else if bi + 1 != g.blocks.len() {
                // Handled (the hidden state flows on), never seen in Wan.
                crate::rt::log::debug(format_args!("wan vae fast: block {bi} has no upsampler"));
            }
        }
        if let Some(w) = normed(g.conv_out.weight.shape[1], "norm_out") {
            return Some(w);
        }
        None
    }

    /// Whether the pass runs this decoder: the knob (on unless
    /// `FASTVIDEO_WAN_VAE_FAST=0`), the implicit GEMM as the served conv
    /// route, a device, and a supported graph; the decision is logged once
    /// per process.
    pub(in crate::wan::vae) fn active(dec: &Decoder) -> bool {
        if !super::enabled() {
            return false;
        }
        static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let why = if !crate::rt::conv::igemm_served_here() {
            Some("the implicit GEMM is not the served conv route (FASTVIDEO_CONV3D)".to_string())
        } else if global_device().is_none() {
            Some("no CUDA device".to_string())
        } else {
            unsupported(dec)
        };
        match why {
            None => {
                crate::rt::log::info_once(
                    &LOGGED,
                    format_args!(
                        "wan vae: channels-last bf16 decoder pass (FASTVIDEO_WAN_VAE_FAST, on by default)"
                    ),
                );
                true
            }
            Some(w) => {
                crate::rt::log::info_once(
                    &LOGGED,
                    format_args!(
                        "wan vae: f32 NCDHW decoder (the channels-last pass is not taken: {w})"
                    ),
                );
                false
            }
        }
    }

    /// `rms_norm_channels`'s epsilon (`rms_video`).
    const EPS: f32 = 1e-12;

    /// silu(norm(x)) over the whole chunk of `x` into `p`'s interior.
    fn norm_pass(dev: &DeviceContext, x: &mut Act, p: &mut Act, gamma: u64) -> Result<()> {
        if x.t != p.t || x.p() != p.p() || x.c != p.c {
            return Err(msg("wan vae fast: norm pass shapes"));
        }
        let (xp, pp) = (x.frame(dev, 0), p.frame(dev, 0));
        launch_rms_silu(
            dev,
            0,
            0,
            gamma,
            xp,
            pp,
            x.t * x.p(),
            x.c,
            EPS,
            flags::READ_X | flags::WRITE_P | flags::SILU,
        )
    }

    /// One residual block on the hidden state `hs` (updated in place, or
    /// replaced through the shortcut conv), `p1` holding `silu(norm1(hs))`;
    /// `next` is the following norm (its gamma, its ring) folded into conv2's
    /// output pass. Returns the block's output.
    fn resnet(
        dev: &DeviceContext,
        st: &mut State,
        r: &ResidualBlock,
        mut hs: Act,
        p1: Ring,
        next: Option<(u64, &mut Act)>,
        out_hist: usize,
    ) -> Result<Act> {
        let (n, h, w) = (hs.t, hs.h, hs.w);
        let c1 = conv_ref(dev, &r.conv1)?;
        let c2 = conv_ref(dev, &r.conv2)?;
        let cout = c1.cout;
        if let Some(sc) = &r.shortcut {
            let sc = conv_ref(dev, sc)?;
            let mut nhs = Act::new(dev, out_hist, n, h, w, cout)?;
            let (x0, xs) = (nhs.frame(dev, 0), nhs.frame_bytes());
            let p = hs.p();
            conv_pass(dev, &sc, &hs, |dev, y, t0, nt| {
                launch_rms_silu(
                    dev,
                    y,
                    sc.bias,
                    0,
                    x0 + t0 as u64 * xs,
                    0,
                    nt * p,
                    cout,
                    EPS,
                    flags::Y | flags::BIAS | flags::WRITE_X,
                )
            })?;
            hs = nhs;
        } else if hs.c != cout {
            return Err(msg(format!(
                "wan vae fast: resnet {} -> {cout} channels without a shortcut",
                hs.c
            )));
        } else if hs.hist < out_hist {
            return Err(msg("wan vae fast: the hidden state carries no history"));
        }
        let mut p2 = open(dev, st, n, h, w, cout)?;
        let g2 = f32_ptr(dev, &r.norm2, "norm2 gamma")?;
        let (p20, p2s) = (p2.act.frame(dev, 0), p2.act.frame_bytes());
        let p = hs.p();
        conv_pass(dev, &c1, &p1.act, |dev, y, t0, nt| {
            launch_rms_silu(
                dev,
                y,
                c1.bias,
                g2,
                0,
                p20 + t0 as u64 * p2s,
                nt * p,
                cout,
                EPS,
                flags::Y | flags::BIAS | flags::WRITE_P | flags::SILU,
            )
        })?;
        close(dev, st, p1)?;
        let (x0, xs) = (hs.frame(dev, 0), hs.frame_bytes());
        let (gn, pn, ps, fl) = match next {
            Some((g, ring)) => (
                g,
                ring.frame(dev, 0),
                ring.frame_bytes(),
                flags::Y
                    | flags::BIAS
                    | flags::READ_X
                    | flags::WRITE_X
                    | flags::WRITE_P
                    | flags::SILU,
            ),
            None => (
                0,
                0,
                0,
                flags::Y | flags::BIAS | flags::READ_X | flags::WRITE_X,
            ),
        };
        conv_pass(dev, &c2, &p2.act, |dev, y, t0, nt| {
            launch_rms_silu(
                dev,
                y,
                c2.bias,
                gn,
                x0 + t0 as u64 * xs,
                pn + t0 as u64 * ps,
                nt * p,
                cout,
                EPS,
                fl,
            )
        })?;
        close(dev, st, p2)?;
        Ok(hs)
    }

    /// The mid attention block on `hs` in place: f32 NCDHW round trip around
    /// the existing `AttentionBlock::forward`.
    fn attention(dev: &DeviceContext, attn: &AttentionBlock, hs: &mut Act) -> Result<()> {
        let (c, t, p) = (hs.c, hs.t, hs.p());
        let mut f = unsafe { dev.stream.alloc::<f32>((c * t * p).max(1)) }.map_err(err)?;
        let fp = ptr_mut(dev, &mut f);
        launch_nhwc_to_ncdhw(dev, hs.frame(dev, 0), fp, c, t, p)?;
        let x = CudaTensor::from_dev_result(f, vec![1, c, t, hs.h, hs.w])?;
        let y = attn.forward(&x)?;
        let yd = y
            .dev()?
            .ok_or_else(|| msg("wan vae fast: attention output not on the device"))?;
        launch_ncdhw_to_nhwc(dev, ptr(dev, &yd), hs.frame(dev, 0), c, t, p)
    }

    /// The block's upsampler on its output `hs`: Upsample3d's time conv (the
    /// first chunk skips it and the doubling, leaving the `Rep` sentinel),
    /// the gather into the 3x3 conv's input, the conv with its bias into the
    /// next block's hidden state (`dup`, Wan 2.2's shortcut already in it, or a
    /// new buffer with `next_hist` history frames).
    fn upsample(
        dev: &DeviceContext,
        st: &mut State,
        up: &Resample,
        mut hs: Act,
        next_hist: usize,
        dup: Option<Act>,
    ) -> Result<Act> {
        let (n, h, w, c) = (hs.t, hs.h, hs.w, hs.c);
        let (hh, ww) = (2 * h, 2 * w);
        let ring2 = match up.mode {
            ResampleMode::Upsample3d => {
                let tc = up
                    .time_conv
                    .as_ref()
                    .ok_or_else(|| msg("wan vae fast: no time conv"))?;
                let site = st.reserve();
                if !st.slots[site].time_conv_runs() {
                    st.slots[site] = Slot::Rep;
                    let mut r = Act::new(dev, 0, n, hh, ww, c)?;
                    launch_upsample(dev, hs.frame(dev, 0), 0, r.frame(dev, 0), n, h, w, c, 1)?;
                    r
                } else {
                    if hs.hist != HIST {
                        return Err(msg(
                            "wan vae fast: the time conv's input carries no history",
                        ));
                    }
                    st.fill(dev, site, &mut hs)?;
                    let tc = conv_ref(dev, tc)?;
                    if tc.cout != 2 * c {
                        return Err(msg("wan vae fast: time conv width"));
                    }
                    let mut r = Act::new(dev, 0, 2 * n, hh, ww, c)?;
                    let (r0, rs) = (r.frame(dev, 0), r.frame_bytes());
                    conv_pass(dev, &tc, &hs, |dev, y, t0, nt| {
                        launch_upsample(dev, y, tc.bias, r0 + 2 * t0 as u64 * rs, nt, h, w, c, 2)
                    })?;
                    st.save(dev, site, &hs)?;
                    r
                }
            }
            ResampleMode::Upsample2d => {
                let mut r = Act::new(dev, 0, n, hh, ww, c)?;
                launch_upsample(dev, hs.frame(dev, 0), 0, r.frame(dev, 0), n, h, w, c, 1)?;
                r
            }
        };
        drop(hs);
        let conv = conv2d_ref(dev, up)?;
        let mut out = match dup {
            Some(d) => {
                if d.t != ring2.t || d.h != hh || d.w != ww || d.c != conv.cout {
                    return Err(msg("wan vae fast: DupUp3D shape"));
                }
                d
            }
            None => Act::new(dev, next_hist, ring2.t, hh, ww, conv.cout)?,
        };
        let fl =
            flags::Y | flags::BIAS | flags::WRITE_X | if out.has_dup { flags::READ_X } else { 0 };
        let (x0, xs) = (out.frame(dev, 0), out.frame_bytes());
        let p = ring2.p();
        let cout = conv.cout;
        conv_pass(dev, &conv, &ring2, |dev, y, t0, nt| {
            launch_rms_silu(
                dev,
                y,
                conv.bias,
                0,
                x0 + t0 as u64 * xs,
                0,
                nt * p,
                cout,
                EPS,
                fl,
            )
        })?;
        Ok(out)
    }

    /// One decode pass over the latent chunk `z` (`[1, zc, n, h, w]` f32, post
    /// `post_quant_conv`): the clamped f32 `[frames, 3, H, W]` output.
    /// `first` is the first chunk (the `DupUp3D` frame drop); `patch` Wan 2.2's
    /// `patch_size` (1 for Wan 2.1).
    pub(in crate::wan::vae) fn decode_chunk(
        dec: &Decoder,
        z: &CudaTensor,
        st: &mut State,
        first: bool,
        patch: usize,
    ) -> Result<CudaTensor> {
        let dev = ctx()?;
        let g = DecRef::new(dec);
        let [1, zc, n, h, w] = z.shape[..] else {
            return Err(msg(format!("wan vae fast: latents {:?}", z.shape)));
        };
        let zd = z
            .dev()?
            .ok_or_else(|| msg("wan vae fast: latents not on the device"))?;
        st.begin();

        // conv_in into the mid hidden state, its bias and the first mid
        // resnet's norm in the output pass.
        let mut ring = open(&dev, st, n, h, w, zc)?;
        launch_ncdhw_to_nhwc(&dev, ptr(&dev, &zd), ring.act.frame(&dev, 0), zc, n, h * w)?;
        drop(zd);
        let cin = conv_ref(&dev, g.conv_in)?;
        let c0 = cin.cout;
        let mut hs = Act::new(&dev, g.block_hist(0), n, h, w, c0)?;
        let mut p1 = open(&dev, st, n, h, w, c0)?;
        {
            let g1 = f32_ptr(&dev, &g.mid_res0.norm1, "norm1 gamma")?;
            let (x0, xs) = (hs.frame(&dev, 0), hs.frame_bytes());
            let (p0, ps) = (p1.act.frame(&dev, 0), p1.act.frame_bytes());
            let p = h * w;
            conv_pass(&dev, &cin, &ring.act, |dev, y, t0, nt| {
                launch_rms_silu(
                    dev,
                    y,
                    cin.bias,
                    g1,
                    x0 + t0 as u64 * xs,
                    p0 + t0 as u64 * ps,
                    nt * p,
                    c0,
                    EPS,
                    flags::Y | flags::BIAS | flags::WRITE_X | flags::WRITE_P | flags::SILU,
                )
            })?;
        }
        close(&dev, st, ring)?;

        // The mid block.
        hs = resnet(&dev, st, g.mid_res0, hs, p1, None, g.block_hist(0))?;
        attention(&dev, g.mid_attn, &mut hs)?;
        let mut p1 = open(&dev, st, n, h, w, c0)?;
        norm_pass(
            &dev,
            &mut hs,
            &mut p1.act,
            f32_ptr(&dev, &g.mid_res1.norm1, "norm1 gamma")?,
        )?;
        let first_block = &g.blocks[0];
        let mut nxt = open(
            &dev,
            st,
            n,
            h,
            w,
            first_block.resnets[0].conv1.weight.shape[1],
        )?;
        let gn = f32_ptr(&dev, &first_block.resnets[0].norm1, "norm1 gamma")?;
        hs = resnet(
            &dev,
            st,
            g.mid_res1,
            hs,
            p1,
            Some((gn, &mut nxt.act)),
            g.block_hist(0),
        )?;
        let mut p1 = Some(nxt);

        // The up blocks.
        for (bi, block) in g.blocks.iter().enumerate() {
            let my_hist = g.block_hist(bi);
            let next_hist = g.block_hist(bi + 1);
            // Wan 2.2's shortcut of the block input, before the resnets update
            // it in place: into the next block's hidden state.
            let mut dup = match (block.dup, block.up) {
                (Some((out_c, ft)), Some(up)) => {
                    let drop = if first { ft - 1 } else { 0 };
                    let t_out = hs.t * ft - drop;
                    let mut d = Act::new(&dev, next_hist, t_out, 2 * hs.h, 2 * hs.w, out_c)?;
                    d.has_dup = true;
                    launch_dup_up(
                        &dev,
                        hs.frame(&dev, 0),
                        d.frame(&dev, 0),
                        hs.t,
                        hs.h,
                        hs.w,
                        hs.c,
                        out_c,
                        ft,
                        2,
                        drop,
                    )?;
                    if up.conv_w.shape[0] != out_c {
                        return Err(msg("wan vae fast: DupUp3D width"));
                    }
                    Some(d)
                }
                _ => None,
            };
            let nres = block.resnets.len();
            for (ri, r) in block.resnets.iter().enumerate() {
                let last = ri + 1 == nres;
                // The norm that follows this resnet, folded into its conv2 pass.
                let follow: Option<&CudaTensor> = if !last {
                    Some(&block.resnets[ri + 1].norm1)
                } else if block.up.is_some() {
                    None
                } else if let Some(nb) = g.blocks.get(bi + 1) {
                    Some(&nb.resnets[0].norm1)
                } else {
                    Some(g.norm_out)
                };
                let cout = r.conv1.weight.shape[0];
                let (t, hh, ww) = (hs.t, hs.h, hs.w);
                let mut nxt = match follow {
                    Some(_) => Some(open(&dev, st, t, hh, ww, cout)?),
                    None => None,
                };
                let next = match (follow, nxt.as_mut()) {
                    (Some(gamma), Some(rg)) => {
                        Some((f32_ptr(&dev, gamma, "norm gamma")?, &mut rg.act))
                    }
                    _ => None,
                };
                let cur = p1
                    .take()
                    .ok_or_else(|| msg("wan vae fast: no norm ring for the resnet"))?;
                hs = resnet(&dev, st, r, hs, cur, next, my_hist)?;
                p1 = nxt;
            }
            if let Some(up) = block.up {
                hs = upsample(&dev, st, up, hs, next_hist, dup.take())?;
                let gamma = match g.blocks.get(bi + 1) {
                    Some(nb) => &nb.resnets[0].norm1,
                    None => g.norm_out,
                };
                let mut rg = open(&dev, st, hs.t, hs.h, hs.w, hs.c)?;
                norm_pass(
                    &dev,
                    &mut hs,
                    &mut rg.act,
                    f32_ptr(&dev, gamma, "norm gamma")?,
                )?;
                p1 = Some(rg);
            }
        }
        drop(hs);

        // conv_out on silu(norm_out(hs)), its bias, unpatchify and clamp into
        // f32 frames.
        let ring = p1
            .take()
            .ok_or_else(|| msg("wan vae fast: no ring for conv_out"))?;
        let conv = conv_ref(&dev, g.conv_out)?;
        let co = conv.cout / (patch * patch);
        if co * patch * patch != conv.cout {
            return Err(msg(format!(
                "wan vae fast: conv_out {} channels for patch {patch}",
                conv.cout
            )));
        }
        let (t, hh, ww) = (ring.act.t, ring.act.h, ring.act.w);
        let (hp, wp) = (hh * patch, ww * patch);
        let mut out = unsafe { dev.stream.alloc::<f32>((t * co * hp * wp).max(1)) }.map_err(err)?;
        let (o0, os) = (ptr_mut(&dev, &mut out), (co * hp * wp * 4) as u64);
        conv_pass(&dev, &conv, &ring.act, |dev, y, t0, nt| {
            launch_out_frames(
                dev,
                y,
                conv.bias,
                o0 + t0 as u64 * os,
                nt,
                hh,
                ww,
                co,
                patch,
            )
        })?;
        close(&dev, st, ring)?;
        CudaTensor::from_dev_result(out, vec![t, co, hp, wp])
    }
}

#[cfg(test)]
mod tests {
    use super::host;
    use super::ring::{self, Slot};
    use crate::rt::tensor::CudaTensor;
    use half::bf16;

    fn ramp(n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 7919) % 97) as f32 * scale - 1.5)
            .collect()
    }

    fn bf(v: &[f32]) -> Vec<bf16> {
        v.iter().map(|&x| bf16::from_f32(x)).collect()
    }

    fn tof(v: &[bf16]) -> Vec<f32> {
        v.iter().map(|x| x.to_f32()).collect()
    }

    fn close(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(
                (x - y).abs() <= tol * (1.0 + y.abs()),
                "element {i}: {x} vs {y}"
            );
        }
    }

    /// The norm twin against the f32 decoder's `rms_norm_channels_act` on the
    /// same values (NCDHW there, NHWC here): bias, residual, gamma, SiLU.
    #[test]
    fn rms_silu_matches_the_f32_norm() {
        use super::flags as f;
        let (t, h, w, c) = (2usize, 3usize, 2usize, 8usize);
        let p = h * w;
        let y = bf(&ramp(t * p * c, 0.05));
        let bias = ramp(c, 0.01);
        let x0 = bf(&ramp(t * p * c, 0.03));
        let gamma: Vec<f32> = (0..c).map(|i| 0.5 + i as f32 * 0.1).collect();
        // The kernel: x <- bf16(y + bias + x); p <- silu(rms(x) * gamma).
        let mut x = x0.clone();
        let mut pp = vec![bf16::ZERO; t * p * c];
        host::rms_silu(
            Some(&y),
            Some(&bias),
            &gamma,
            &mut x,
            &mut pp,
            t * p,
            c,
            1e-12,
            f::Y | f::BIAS | f::READ_X | f::WRITE_X | f::WRITE_P | f::SILU,
        );
        // The reference on the rounded hidden state, channel-first.
        let xr: Vec<f32> = tof(&x);
        let mut want_x = vec![0f32; t * p * c];
        for i in 0..t * p {
            for ch in 0..c {
                want_x[i * c + ch] =
                    bf16::from_f32(y[i * c + ch].to_f32() + bias[ch] + x0[i * c + ch].to_f32())
                        .to_f32();
            }
        }
        assert_eq!(xr, want_x);
        let ncdhw = host::nhwc_to_ncdhw(&x, c, t, p);
        let xt = CudaTensor::from_vec(ncdhw, vec![1, c, t, h, w]).unwrap();
        let gt = CudaTensor::from_vec(gamma.clone(), vec![c]).unwrap();
        let want = xt.rms_norm_channels_act(&gt, 1e-12, true).unwrap();
        let want = host::ncdhw_to_nhwc(&want.host_cow().unwrap(), c, t, p);
        close(&tof(&pp), &tof(&want), 1e-2);
        // Without SiLU: `rms_video`.
        let mut pn = vec![bf16::ZERO; t * p * c];
        host::rms_silu(
            None,
            None,
            &gamma,
            &mut x,
            &mut pn,
            t * p,
            c,
            1e-12,
            f::READ_X | f::WRITE_P,
        );
        let want = xt.rms_norm_channels_act(&gt, 1e-12, false).unwrap();
        let want = host::ncdhw_to_nhwc(&want.host_cow().unwrap(), c, t, p);
        close(&tof(&pn), &tof(&want), 1e-2);
        // Bias only (an upsampler conv's output pass) leaves p alone.
        let mut xb = vec![bf16::ZERO; t * p * c];
        let mut pb = vec![bf16::ONE; t * p * c];
        host::rms_silu(
            Some(&y),
            Some(&bias),
            &gamma,
            &mut xb,
            &mut pb,
            t * p,
            c,
            1e-12,
            f::Y | f::BIAS | f::WRITE_X,
        );
        assert!(pb.iter().all(|&v| v == bf16::ONE));
        assert_eq!(xb[5], bf16::from_f32(y[5].to_f32() + bias[5]));
    }

    #[test]
    fn layout_conversions_round_trip() {
        let (c, t, p) = (3usize, 2usize, 5usize);
        let x = ramp(c * t * p, 0.1);
        let nhwc = host::ncdhw_to_nhwc(&x, c, t, p);
        // Channel-innermost: pixel 0 of frame 0 holds x[ch, 0, 0].
        for ch in 0..c {
            assert_eq!(nhwc[ch], bf16::from_f32(x[ch * t * p]));
        }
        assert_eq!(
            nhwc[(1 * p + 2) * c + 1],
            bf16::from_f32(x[(1 * t + 1) * p + 2])
        );
        let back = host::nhwc_to_ncdhw(&nhwc, c, t, p);
        assert_eq!(back, tof(&bf(&x)));
    }

    /// The upsample gather against `double_time` + `upsample_nearest2d` of the
    /// f32 decoder.
    #[test]
    fn upsample_matches_double_time_and_nearest() {
        let (t, h, w, c) = (2usize, 2usize, 3usize, 4usize);
        let p = h * w;
        let y = bf(&ramp(t * p * 2 * c, 0.1));
        let bias = ramp(2 * c, 0.02);
        let got = host::upsample(&y, Some(&bias), t, h, w, c, 2);
        // Reference: NCDHW [1, 2c, t, h, w] + bias, double_time, nearest 2x.
        let mut yf = host::nhwc_to_ncdhw(&y, 2 * c, t, p);
        for ch in 0..2 * c {
            for i in 0..t * p {
                yf[ch * t * p + i] += bias[ch];
            }
        }
        let yt = CudaTensor::from_vec(yf, vec![1, 2 * c, t, h, w]).unwrap();
        let d = super::super::double_time(yt).unwrap();
        assert_eq!(d.shape, vec![1, c, 2 * t, h, w]);
        let d2 = d
            .permute(&[0, 2, 1, 3, 4])
            .unwrap()
            .reshape(vec![2 * t, c, h, w])
            .unwrap()
            .upsample_nearest2d(2 * h, 2 * w)
            .unwrap()
            .reshape(vec![1, 2 * t, c, 2 * h, 2 * w])
            .unwrap()
            .permute(&[0, 2, 1, 3, 4])
            .unwrap();
        let want = host::ncdhw_to_nhwc(&d2.host_cow().unwrap(), c, 2 * t, 4 * p);
        assert_eq!(got, want);
        // ft = 1 without bias: plain nearest 2x.
        let x = bf(&ramp(t * p * c, 0.1));
        let g1 = host::upsample(&x, None, t, h, w, c, 1);
        assert_eq!(g1.len(), t * 4 * p * c);
        assert_eq!(
            g1[((1 * 2 * h + 3) * 2 * w + 5) * c + 2],
            x[((1 * h + 1) * w + 2) * c + 2]
        );
    }

    /// The DupUp3D gather against `vae22::dup_up`, both chunk kinds.
    #[test]
    fn dup_up_matches_the_tensor_op() {
        let (t, h, w, c, out_c) = (2usize, 2usize, 3usize, 8usize, 4usize);
        let x = bf(&ramp(t * h * w * c, 0.1));
        for (ft, first) in [(2usize, false), (2, true), (1, false)] {
            let drop = if first { ft - 1 } else { 0 };
            let got = host::dup_up(&x, t, h, w, c, out_c, ft, 2, drop);
            let xt =
                CudaTensor::from_vec(host::nhwc_to_ncdhw(&x, c, t, h * w), vec![1, c, t, h, w])
                    .unwrap();
            let want = super::super::super::vae22::dup_up(&xt, out_c, ft, 2, first).unwrap();
            let t_out = t * ft - drop;
            assert_eq!(want.shape, vec![1, out_c, t_out, 2 * h, 2 * w]);
            let want = host::ncdhw_to_nhwc(&want.host_cow().unwrap(), out_c, t_out, 4 * h * w);
            assert_eq!(got, want, "ft {ft} first {first}");
        }
    }

    /// The output kernel against `unpatchify` + the clamp, patch 2 and 1.
    #[test]
    fn out_frames_match_unpatchify_and_clamp() {
        let (t, h, w, co) = (2usize, 2usize, 3usize, 3usize);
        for p in [2usize, 1] {
            let cp = co * p * p;
            let y = bf(&ramp(t * h * w * cp, 0.04));
            let bias = ramp(cp, 0.02);
            let got = host::out_frames(&y, &bias, t, h, w, co, p);
            let mut yf = host::nhwc_to_ncdhw(&y, cp, t, h * w);
            for ch in 0..cp {
                for i in 0..t * h * w {
                    yf[ch * t * h * w + i] += bias[ch];
                }
            }
            let yt = CudaTensor::from_vec(yf, vec![1, cp, t, h, w]).unwrap();
            let want = super::super::super::vae22::unpatchify(&yt, p)
                .unwrap()
                .clamp(-1.0, 1.0);
            assert_eq!(want.shape, vec![1, co, t, h * p, w * p]);
            // [1, co, t, H, W] → [t, co, H, W].
            let want = want
                .reshape(vec![co, t, h * p * w * p])
                .unwrap()
                .permute(&[1, 0, 2])
                .unwrap();
            let want = want.host_cow().unwrap();
            assert!(got.iter().all(|v| (-1.0..=1.0).contains(v)));
            assert!(
                got.iter().any(|&v| v == 1.0 || v == -1.0),
                "the ramp reaches the clamp"
            );
            close(&got, &want, 1e-6);
        }
    }

    // ---- the ring bookkeeping against the feat cache's rules ----------------

    /// Frame ids: a conv input is `[2 history frames, chunk]`; `0` is a zero
    /// frame.
    type Frame = u32;

    /// `conv_cached` / `CausalConv3d::forward_with_cache` on frame ids: the
    /// cache keeps the chunk's last two frames (the previous cache's last
    /// frame first when the chunk has one), the conv reads `cat(cache, x)`
    /// zero-padded in front to two frames.
    fn feat_cache_inputs(chunks: &[Vec<Frame>]) -> Vec<Vec<Frame>> {
        let mut prev: Option<Vec<Frame>> = None;
        let mut inputs = Vec::new();
        for x in chunks {
            let mut input = Vec::new();
            let mut pad = 2usize;
            if let Some(c) = &prev {
                input.extend_from_slice(c);
                pad = pad.saturating_sub(c.len());
            }
            let mut padded = vec![0; pad];
            padded.extend(input);
            padded.extend_from_slice(x);
            inputs.push(padded);
            let mut cache: Vec<Frame> = x[x.len().saturating_sub(2)..].to_vec();
            if cache.len() < 2 {
                if let Some(c) = &prev {
                    cache.insert(0, *c.last().unwrap());
                }
            }
            prev = Some(cache);
        }
        inputs
    }

    /// The ring: history (zeros when none) ahead of the chunk; the next
    /// history is ring frames `history_src(n)..+2`.
    fn ring_inputs(chunks: &[Vec<Frame>]) -> Vec<Vec<Frame>> {
        let mut slot: Slot<[Frame; 2]> = Slot::Empty;
        let mut inputs = Vec::new();
        for x in chunks {
            let mut r: Vec<Frame> = slot.history().copied().unwrap_or([0, 0]).to_vec();
            r.extend_from_slice(x);
            let at = ring::history_src(x.len());
            slot = Slot::Frames([r[at], r[at + 1]]);
            inputs.push(r);
        }
        inputs
    }

    #[test]
    fn ring_history_is_the_feat_cache() {
        let mut id = 1u32;
        let mut chunks = Vec::new();
        for n in [1usize, 2, 2, 1, 3, 1, 1, 2] {
            chunks.push(
                (0..n)
                    .map(|_| {
                        id += 1;
                        id
                    })
                    .collect::<Vec<_>>(),
            );
        }
        let want = feat_cache_inputs(&chunks);
        let got = ring_inputs(&chunks);
        assert_eq!(got, want);
        // The first chunk (one frame) reads two zero frames; the second
        // `[0, f]`: the zero padding survives one chunk, as in Diffusers.
        assert_eq!(got[0], vec![0, 0, 2]);
        assert_eq!(got[1][..2], [0, 2]);
    }

    /// `Resample::forward`'s temporal upsampler on frame ids: the first pass
    /// sets `Rep` and runs nothing; the next reads zero history (the first
    /// chunk's frame never enters the time conv's history); after, the chunk's
    /// last two input frames, the previous cache's last frame first for a
    /// one-frame chunk.
    fn resample_cache_inputs(chunks: &[Vec<Frame>]) -> Vec<Option<Vec<Frame>>> {
        #[derive(Clone)]
        enum C {
            Empty,
            Rep,
            T(Vec<Frame>),
        }
        let mut slot = C::Empty;
        let mut out = Vec::new();
        for x in chunks {
            match slot.clone() {
                C::Empty => {
                    slot = C::Rep;
                    out.push(None);
                }
                C::Rep | C::T(_) => {
                    let mut cache: Vec<Frame> = x[x.len().saturating_sub(2)..].to_vec();
                    if cache.len() < 2 {
                        if let C::T(prev) = &slot {
                            cache.insert(0, *prev.last().unwrap());
                        }
                    }
                    let mut input = Vec::new();
                    let mut pad = 2usize;
                    if let C::T(prev) = &slot {
                        input.extend_from_slice(prev);
                        pad = pad.saturating_sub(prev.len());
                    }
                    let mut padded = vec![0; pad];
                    padded.extend(input);
                    padded.extend_from_slice(x);
                    out.push(Some(padded));
                    slot = C::T(cache);
                }
            }
        }
        out
    }

    fn ring_time_conv_inputs(chunks: &[Vec<Frame>]) -> Vec<Option<Vec<Frame>>> {
        let mut slot: Slot<[Frame; 2]> = Slot::Empty;
        let mut out = Vec::new();
        for x in chunks {
            if !slot.time_conv_runs() {
                slot = Slot::Rep;
                out.push(None);
                continue;
            }
            let mut r: Vec<Frame> = slot.history().copied().unwrap_or([0, 0]).to_vec();
            r.extend_from_slice(x);
            let at = ring::history_src(x.len());
            slot = Slot::Frames([r[at], r[at + 1]]);
            out.push(Some(r));
        }
        out
    }

    #[test]
    fn ring_time_conv_follows_the_rep_sentinel() {
        let mut id = 1u32;
        let mut chunks = Vec::new();
        for n in [1usize, 1, 2, 1, 3, 1, 1] {
            chunks.push(
                (0..n)
                    .map(|_| {
                        id += 1;
                        id
                    })
                    .collect::<Vec<_>>(),
            );
        }
        let want = resample_cache_inputs(&chunks);
        let got = ring_time_conv_inputs(&chunks);
        assert_eq!(got, want);
        assert_eq!(got[0], None, "the first chunk skips the time conv");
        assert_eq!(
            got[1],
            Some(vec![0, 0, 3]),
            "zero history after the sentinel"
        );
        assert_eq!(got[2], Some(vec![0, 3, 4, 5]));
        assert_eq!(got[3], Some(vec![4, 5, 6]));
    }

    #[test]
    fn conv_view_and_chunking() {
        // A 3-tap conv on a ring with two history frames: output frames
        // t0..t0+nt read ring frames t0..t0+nt+2.
        assert_eq!(ring::conv_view(2, 3, 0, 4), Some((0, 6)));
        assert_eq!(ring::conv_view(2, 3, 3, 2), Some((3, 4)));
        // A 1-tap conv skips the history.
        assert_eq!(ring::conv_view(2, 1, 1, 2), Some((3, 2)));
        assert_eq!(ring::conv_view(0, 1, 1, 2), Some((1, 2)));
        assert_eq!(ring::conv_view(0, 3, 0, 1), None);
        // balanced: even chunks, covering t in order.
        assert_eq!(ring::balanced(8, 3), vec![(0, 3), (3, 3), (6, 2)]);
        assert_eq!(ring::balanced(5, 8), vec![(0, 5)]);
        assert_eq!(ring::balanced(0, 8), Vec::<(usize, usize)>::new());
        for t in 1..20 {
            for m in 1..8 {
                let plan = ring::balanced(t, m);
                let mut at = 0;
                for (a, n) in &plan {
                    assert_eq!(*a, at);
                    assert!(*n >= 1 && *n <= m);
                    at += n;
                }
                assert_eq!(at, t);
                let (lo, hi) = (
                    plan.iter().map(|c| c.1).min().unwrap(),
                    plan.iter().map(|c| c.1).max().unwrap(),
                );
                assert!(hi - lo <= 1, "t {t} max {m}: {plan:?}");
            }
        }
        // launch_frames: the whole chunk under the byte cap, fewer over it.
        assert_eq!(ring::launch_frames(16, 8, 8, 4), 4);
        let p = 704 * 1280;
        assert_eq!(ring::launch_frames(p, 256, 256, 8), 2);
        assert_eq!(ring::launch_frames(p, 256, 256, 1), 1);
        assert_eq!(ring::launch_frames(1 << 40, 1024, 1024, 8), 1);
    }

    #[test]
    fn block_history_follows_the_temporal_upsamplers() {
        // Wan 2.1 / 2.2: blocks 0 and 1 upsample in time, block 2 in space,
        // block 3 not at all.
        let temporal = [true, true, false, false];
        let has_up = [true, true, true, false];
        assert_eq!(ring::block_hist(&temporal, &has_up, 0), 2);
        assert_eq!(ring::block_hist(&temporal, &has_up, 1), 2);
        assert_eq!(ring::block_hist(&temporal, &has_up, 2), 0);
        assert_eq!(ring::block_hist(&temporal, &has_up, 3), 0);
        assert_eq!(ring::block_hist(&temporal, &has_up, 4), 0);
        // A block without an upsampler hands its hidden state to the next
        // block, which may need the history.
        assert_eq!(ring::block_hist(&[false, true], &[false, true], 0), 2);
    }
}
