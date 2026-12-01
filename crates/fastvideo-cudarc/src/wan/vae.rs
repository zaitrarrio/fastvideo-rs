//! Wan VAE decode with Diffusers/Wan feat-cache (`CACHE_T=2`, Rep sentinel).

use crate::rt::sdpa::{sdpa, Plan};
use fastvideo_models::wan::WanVaeConfig;

use super::tensor::{CudaTensor, Result, TensorError};
use super::weights::{self, WeightMap};

pub(super) const CACHE_T: usize = 2;

/// The channels-last bf16 decoder pass (WO-3b-iv B2): the default where the
/// implicit GEMM is the served conv route, `FASTVIDEO_WAN_VAE_FAST=0` turns it
/// off. A child module so it reads the decoder's
/// weights in place.
#[path = "vae_fast.rs"]
pub mod fast;

/// Weights live on the device (a no-op on CPU runs). An upload failure here is
/// fatal: there is no host path to continue on.
pub(super) fn pinned(mut t: CudaTensor) -> CudaTensor {
    t.pin_device().expect("upload VAE weight to device");
    t
}

/// A `[c, 1, 1(, 1)]` gamma as a pinned `[c]` vector.
pub(super) fn gamma(map: &WeightMap, key: &str, shape: &[usize]) -> Result<CudaTensor> {
    Ok(pinned(
        weights::cuda_tensor_shaped(map, key, shape)?.reshape(vec![shape[0]])?,
    ))
}

#[derive(Clone)]
pub(super) enum CacheSlot {
    Empty,
    Rep,
    Tensor(CudaTensor),
}

pub(super) struct FeatCache {
    pub(super) slots: Vec<CacheSlot>,
    idx: usize,
}

impl FeatCache {
    pub(super) fn new() -> Self {
        Self {
            slots: Vec::new(),
            idx: 0,
        }
    }

    pub(super) fn begin_pass(&mut self) {
        self.idx = 0;
    }

    pub(super) fn reserve(&mut self) -> usize {
        let i = self.idx;
        if i >= self.slots.len() {
            self.slots.push(CacheSlot::Empty);
        }
        self.idx += 1;
        i
    }
}

pub(super) fn last_frames(x: &CudaTensor, n: usize) -> Result<CudaTensor> {
    let t = x.dim(2)?;
    let take = t.min(n);
    x.narrow(2, t - take, take)
}

#[derive(Debug, Clone)]
pub(super) struct CausalConv3d {
    weight: CudaTensor, // [out, in, kt, kh, kw]
    bias: CudaTensor,
    stride: [usize; 3],
    pad: [usize; 3],
    /// The implicit GEMM's bf16 `[N, K]` filter, packed on first use
    /// (`FASTVIDEO_CONV3D=igemm`; WO-3b-iv B1: once per model, not per call).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    packed: std::sync::Arc<std::sync::OnceLock<PackedFilter>>,
}

/// [`CausalConv3d::packed`]: the bf16 filter the implicit GEMM reads.
#[cfg(feature = "cuda")]
struct PackedFilter(cudarc::driver::CudaSlice<half::bf16>);

/// Without the `cuda` feature there is no implicit GEMM; the slot stays empty.
#[cfg(not(feature = "cuda"))]
#[derive(Debug)]
struct PackedFilter;

#[cfg(feature = "cuda")]
impl std::fmt::Debug for PackedFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PackedFilter({} bf16)", self.0.len())
    }
}

impl CausalConv3d {
    pub(super) fn zeros(
        in_c: usize,
        out_c: usize,
        kernel: [usize; 3],
        stride: [usize; 3],
        pad: [usize; 3],
    ) -> Self {
        Self {
            weight: pinned(CudaTensor::zeros(&[
                out_c, in_c, kernel[0], kernel[1], kernel[2],
            ])),
            bias: pinned(CudaTensor::zeros(&[out_c])),
            stride,
            pad,
            packed: Default::default(),
        }
    }

    pub(super) fn load(
        map: &WeightMap,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        kernel: [usize; 3],
        stride: [usize; 3],
        pad: [usize; 3],
    ) -> Result<Self> {
        Ok(Self {
            weight: pinned(weights::cuda_tensor_shaped(
                map,
                &weights::join_key(prefix, "weight"),
                &[out_c, in_c, kernel[0], kernel[1], kernel[2]],
            )?),
            bias: pinned(weights::cuda_tensor_shaped(
                map,
                &weights::join_key(prefix, "bias"),
                &[out_c],
            )?),
            stride,
            pad,
            packed: Default::default(),
        })
    }

    /// The conv on the implicit GEMM with this filter packed once and the
    /// bias folded into the output pass (`FASTVIDEO_CONV3D=igemm`); `None`
    /// when the knob is not `igemm` or a buffer is not on the device, and the
    /// caller takes the Tensor route.
    #[cfg(not(feature = "cuda"))]
    fn igemm(&self, _x: &CudaTensor) -> Result<Option<CudaTensor>> {
        Ok(None)
    }

    /// The implicit GEMM's bf16 `[N, K]` filter (`[N, kd, kh, kw, c]`: the
    /// NDHWC filter the channels-last entry reads too), packed on first use;
    /// `None` when the weight is not on the device.
    #[cfg(feature = "cuda")]
    pub(super) fn packed_filter(&self) -> Result<Option<&cudarc::driver::CudaSlice<half::bf16>>> {
        packed_filter(&self.packed, &self.weight)
    }

    /// See the `cuda` build's [`CausalConv3d::igemm`].
    #[cfg(feature = "cuda")]
    fn igemm(&self, x: &CudaTensor) -> Result<Option<CudaTensor>> {
        // The kernel wants C_in a multiple of 8 (every Wan VAE conv but the
        // encoder's 3-channel input: the Tensor route and `conv3d`'s `auto`
        // send that one to the direct f32 kernel).
        if !crate::rt::conv::igemm_served_here() || self.weight.shape[1] % 8 != 0 {
            return Ok(None);
        }
        let (Some(xd), Some(bd)) = (x.dev()?, self.bias.dev()?) else {
            return Ok(None);
        };
        let Some(packed) = self.packed_filter()? else {
            return Ok(None);
        };
        let fused = crate::rt::conv::conv_bias_fused_enabled();
        let (y, shape) = crate::rt::conv::conv3d_igemm_prepacked(
            &xd,
            &x.shape,
            packed,
            &self.weight.shape,
            fused.then_some(&bd),
            &[0, self.pad[1], self.pad[2]],
            &self.stride,
        )
        .map_err(|e| TensorError::Message(e.to_string()))?;
        let y = CudaTensor::from_dev_result(y, shape)?;
        if fused {
            Ok(Some(y))
        } else {
            Ok(Some(y.add_bias(&self.bias, 1)?))
        }
    }

    pub(super) fn forward(&self, xs: &CudaTensor) -> Result<CudaTensor> {
        self.forward_with_cache(xs, None)
    }

    /// Causal time padding (`2*pad_t` frames in front, filled from the feat
    /// cache first), symmetric spatial padding inside the conv.
    pub(super) fn forward_with_cache(
        &self,
        xs: &CudaTensor,
        cache_x: Option<&CudaTensor>,
    ) -> Result<CudaTensor> {
        let mut x = xs.clone();
        let mut pad_t = 2 * self.pad[0];
        if let Some(c) = cache_x {
            if pad_t > 0 {
                x = CudaTensor::cat(&[c, &x], 2)?;
                pad_t = pad_t.saturating_sub(c.dim(2)?);
            }
        }
        if pad_t > 0 {
            x = x.pad_zeros(2, pad_t, 0)?;
        }
        let conv = |x: &CudaTensor| {
            if let Some(y) = self.igemm(x)? {
                return Ok(y);
            }
            x.conv3d(
                &self.weight,
                Some(&self.bias),
                [0, self.pad[1], self.pad[2]],
                self.stride,
            )
        };
        // cuDNN refuses a tensor past 4 GB (CUDNN_STATUS_NOT_SUPPORTED: the
        // Wan 2.2 decoder's last stage at 704x1280 with two latent frames per
        // pass is 4.6 GB). Split the output frames so no input or output
        // piece crosses CONV_SPLIT_ELEMS; each piece reads its `kt - 1`
        // frames of context, so the result is the same conv.
        let (kt, st) = (self.weight.shape[2], self.stride[0].max(1));
        let t = x.dim(2)?;
        let hw = x.dim(3)? * x.dim(4)?;
        let widest = x.dim(1)?.max(self.weight.shape[0]);
        if st != 1 || t < kt || widest * t * hw <= CONV_SPLIT_ELEMS {
            return conv(&x);
        }
        let out_t = t - kt + 1;
        let per = (CONV_SPLIT_ELEMS / (widest * hw))
            .saturating_sub(kt - 1)
            .max(1);
        let mut pieces = Vec::new();
        let mut o = 0;
        while o < out_t {
            let n = per.min(out_t - o);
            pieces.push(conv(&x.narrow(2, o, n + kt - 1)?)?);
            o += n;
        }
        let refs: Vec<&CudaTensor> = pieces.iter().collect();
        CudaTensor::cat(&refs, 2)
    }
}

/// [`CausalConv3d::packed`] / [`Resample::packed`]: the `[oc, ic, (kd,) kh,
/// kw]` f32 filter as the implicit GEMM's bf16 `[N, K]`, packed once.
#[cfg(feature = "cuda")]
fn packed_filter<'a>(
    slot: &'a std::sync::OnceLock<PackedFilter>,
    weight: &CudaTensor,
) -> Result<Option<&'a cudarc::driver::CudaSlice<half::bf16>>> {
    if let Some(p) = slot.get() {
        return Ok(Some(&p.0));
    }
    let Some(wd) = weight.dev()? else {
        return Ok(None);
    };
    let p = crate::rt::conv::igemm_prepack_weight(&wd, &weight.shape)
        .map_err(|e| TensorError::Message(e.to_string()))?;
    let _ = slot.set(PackedFilter(p));
    Ok(slot.get().map(|p| &p.0))
}

/// Largest conv input or output (elements) handed to cuDNN in one call:
/// 2 GB of f32, half its 4 GB limit.
pub(super) const CONV_SPLIT_ELEMS: usize = 1 << 29;

pub(super) fn conv_cached(
    conv: &CausalConv3d,
    x: &CudaTensor,
    cache: Option<&mut FeatCache>,
) -> Result<CudaTensor> {
    let Some(cache) = cache else {
        return conv.forward(x);
    };
    let i = cache.reserve();
    let prev = match cache.slots.get(i) {
        Some(CacheSlot::Tensor(t)) => Some(t.clone()),
        _ => None,
    };
    let mut cache_x = last_frames(x, CACHE_T)?;
    if cache_x.dim(2)? < CACHE_T {
        if let Some(prev) = &prev {
            let last = prev.narrow(2, prev.dim(2)? - 1, 1)?;
            cache_x = CudaTensor::cat(&[&last, &cache_x], 2)?;
        }
    }
    let y = conv.forward_with_cache(x, prev.as_ref())?;
    cache.slots[i] = CacheSlot::Tensor(cache_x);
    Ok(y)
}

pub(super) fn double_time(x: CudaTensor) -> Result<CudaTensor> {
    let (b, c2, t, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3], x.shape[4]);
    let c = c2 / 2;
    x.reshape(vec![b, 2, c, t, h, w])?
        .permute(&[0, 2, 3, 1, 4, 5])?
        .reshape(vec![b, c, t * 2, h, w])
}

fn rms_video(xs: &CudaTensor, gamma: &CudaTensor) -> Result<CudaTensor> {
    // Channel-first RMS over dim 1 (`F.normalize * sqrt(C) * gamma`).
    xs.rms_norm_channels(gamma, 1e-12)
}

/// `rms_video` with SiLU folded in, which is how the decoder always uses it.
pub(super) fn rms_silu_video(xs: &CudaTensor, gamma: &CudaTensor) -> Result<CudaTensor> {
    xs.rms_norm_channels_act(gamma, 1e-12, true)
}

#[derive(Debug, Clone)]
pub(super) struct ResidualBlock {
    norm1: CudaTensor,
    conv1: CausalConv3d,
    norm2: CudaTensor,
    conv2: CausalConv3d,
    shortcut: Option<CausalConv3d>,
}

impl ResidualBlock {
    pub(super) fn zeros(in_dim: usize, out_dim: usize) -> Self {
        let shortcut = if in_dim != out_dim {
            Some(CausalConv3d::zeros(
                in_dim,
                out_dim,
                [1, 1, 1],
                [1, 1, 1],
                [0, 0, 0],
            ))
        } else {
            None
        };
        Self {
            norm1: pinned(CudaTensor::ones(&[in_dim])),
            conv1: CausalConv3d::zeros(in_dim, out_dim, [3, 3, 3], [1, 1, 1], [1, 1, 1]),
            norm2: pinned(CudaTensor::ones(&[out_dim])),
            conv2: CausalConv3d::zeros(out_dim, out_dim, [3, 3, 3], [1, 1, 1], [1, 1, 1]),
            shortcut,
        }
    }

    pub(super) fn load(
        map: &WeightMap,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Self> {
        let shortcut = if in_dim != out_dim {
            Some(CausalConv3d::load(
                map,
                &weights::join_key(prefix, "conv_shortcut"),
                in_dim,
                out_dim,
                [1, 1, 1],
                [1, 1, 1],
                [0, 0, 0],
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1: gamma(
                map,
                &weights::join_key(prefix, "norm1.gamma"),
                &[in_dim, 1, 1, 1],
            )?,
            conv1: CausalConv3d::load(
                map,
                &weights::join_key(prefix, "conv1"),
                in_dim,
                out_dim,
                [3, 3, 3],
                [1, 1, 1],
                [1, 1, 1],
            )?,
            norm2: gamma(
                map,
                &weights::join_key(prefix, "norm2.gamma"),
                &[out_dim, 1, 1, 1],
            )?,
            conv2: CausalConv3d::load(
                map,
                &weights::join_key(prefix, "conv2"),
                out_dim,
                out_dim,
                [3, 3, 3],
                [1, 1, 1],
                [1, 1, 1],
            )?,
            shortcut,
        })
    }

    pub(super) fn forward(
        &self,
        xs: &CudaTensor,
        mut cache: Option<&mut FeatCache>,
    ) -> Result<CudaTensor> {
        let mut x = rms_silu_video(xs, &self.norm1)?;
        x = conv_cached(&self.conv1, &x, cache.as_deref_mut())?;
        x = rms_silu_video(&x, &self.norm2)?;
        x = conv_cached(&self.conv2, &x, cache)?;
        match &self.shortcut {
            Some(sc) => Ok(sc.forward(xs)?.add(&x)?),
            None => xs.add(&x),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct AttentionBlock {
    norm: CudaTensor,
    qkv: CudaTensor, // [3c, c, 1, 1]
    qkv_bias: CudaTensor,
    proj: CudaTensor,
    proj_bias: CudaTensor,
}

impl AttentionBlock {
    pub(super) fn zeros(dim: usize) -> Self {
        Self {
            norm: pinned(CudaTensor::ones(&[dim])),
            qkv: pinned(CudaTensor::zeros(&[dim * 3, dim, 1, 1])),
            qkv_bias: pinned(CudaTensor::zeros(&[dim * 3])),
            proj: pinned(CudaTensor::zeros(&[dim, dim, 1, 1])),
            proj_bias: pinned(CudaTensor::zeros(&[dim])),
        }
    }

    pub(super) fn load(map: &WeightMap, prefix: &str, dim: usize) -> Result<Self> {
        let key = |name: &str| weights::join_key(prefix, name);
        Ok(Self {
            norm: gamma(map, &key("norm.gamma"), &[dim, 1, 1])?,
            qkv: pinned(weights::cuda_tensor_shaped(
                map,
                &key("to_qkv.weight"),
                &[dim * 3, dim, 1, 1],
            )?),
            qkv_bias: pinned(weights::cuda_tensor_shaped(
                map,
                &key("to_qkv.bias"),
                &[dim * 3],
            )?),
            proj: pinned(weights::cuda_tensor_shaped(
                map,
                &key("proj.weight"),
                &[dim, dim, 1, 1],
            )?),
            proj_bias: pinned(weights::cuda_tensor_shaped(map, &key("proj.bias"), &[dim])?),
        })
    }

    /// Per-frame single-head attention over `h*w` tokens, identity residual.
    /// Accepts `[b, c, t, h, w]` or `[b, c, h, w]`.
    pub(super) fn forward(&self, xs: &CudaTensor) -> Result<CudaTensor> {
        let (b, c) = (xs.shape[0], xs.shape[1]);
        let (t, h, w) = match xs.shape[..] {
            [_, _, t, h, w] => (t, h, w),
            [_, _, h, w] => (1, h, w),
            _ => {
                return Err(TensorError::Message(format!(
                    "attention block input {:?}",
                    xs.shape
                )))
            }
        };
        let frames = if xs.rank() == 5 {
            xs.permute(&[0, 2, 1, 3, 4])?
                .reshape(vec![b * t, c, h, w])?
        } else {
            xs.clone()
        };
        let x = rms_video(&frames, &self.norm)?;
        let hw = h * w;
        // [bt, 3c, h, w] → [bt, hw, 3c]; q/k/v are its column blocks.
        let qkv = x
            .conv2d(&self.qkv, Some(&self.qkv_bias), 0, 1)?
            .reshape(vec![b * t, c * 3, hw])?
            .permute(&[0, 2, 1])?;
        let q = qkv.split_heads_bhsd(0, 1, c)?;
        let k = qkv.split_heads_bhsd(c, 1, c)?;
        let v = qkv.split_heads_bhsd(2 * c, 1, c)?;
        let attn = sdpa(&q, &k, &v, &Plan::dense(None))?
            .reshape(vec![b * t, hw, c])?
            .permute(&[0, 2, 1])?
            .reshape(vec![b * t, c, h, w])?;
        let y = attn.conv2d(&self.proj, Some(&self.proj_bias), 0, 1)?;
        let y = if xs.rank() == 5 {
            y.reshape(vec![b, t, c, h, w])?.permute(&[0, 2, 1, 3, 4])?
        } else {
            y
        };
        xs.add(&y)
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum ResampleMode {
    Upsample2d,
    Upsample3d,
}

#[derive(Debug, Clone)]
pub(super) struct Resample {
    mode: ResampleMode,
    conv_w: CudaTensor,
    conv_b: CudaTensor,
    time_conv: Option<CausalConv3d>,
    /// The spatial conv's filter as the implicit GEMM's bf16 `[N, K]`
    /// (`[N, kh, kw, c]`), packed on first use by the channels-last pass.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    packed: std::sync::Arc<std::sync::OnceLock<PackedFilter>>,
}

impl Resample {
    /// `out`: the spatial conv's width (Wan 2.1 `dim / 2`, Wan 2.2's residual
    /// up blocks `dim`).
    pub(super) fn zeros(dim: usize, out: usize, mode: ResampleMode) -> Self {
        let time_conv = match mode {
            ResampleMode::Upsample2d => None,
            ResampleMode::Upsample3d => Some(CausalConv3d::zeros(
                dim,
                dim * 2,
                [3, 1, 1],
                [1, 1, 1],
                [1, 0, 0],
            )),
        };
        Self {
            mode,
            conv_w: pinned(CudaTensor::zeros(&[out, dim, 3, 3])),
            conv_b: pinned(CudaTensor::zeros(&[out])),
            time_conv,
            packed: Default::default(),
        }
    }

    pub(super) fn load(
        map: &WeightMap,
        prefix: &str,
        dim: usize,
        out: usize,
        mode: ResampleMode,
    ) -> Result<Self> {
        let time_conv = match mode {
            ResampleMode::Upsample2d => None,
            ResampleMode::Upsample3d => Some(CausalConv3d::load(
                map,
                &weights::join_key(prefix, "time_conv"),
                dim,
                dim * 2,
                [3, 1, 1],
                [1, 1, 1],
                [1, 0, 0],
            )?),
        };
        Ok(Self {
            mode,
            conv_w: pinned(weights::cuda_tensor_shaped(
                map,
                &weights::join_key(prefix, "resample.1.weight"),
                &[out, dim, 3, 3],
            )?),
            conv_b: pinned(weights::cuda_tensor_shaped(
                map,
                &weights::join_key(prefix, "resample.1.bias"),
                &[out],
            )?),
            time_conv,
            packed: Default::default(),
        })
    }

    /// The spatial 3x3 conv's packed filter (see [`CausalConv3d::packed_filter`]).
    #[cfg(feature = "cuda")]
    pub(super) fn packed_filter(&self) -> Result<Option<&cudarc::driver::CudaSlice<half::bf16>>> {
        packed_filter(&self.packed, &self.conv_w)
    }

    pub(super) fn forward(
        &self,
        xs: &CudaTensor,
        cache: Option<&mut FeatCache>,
    ) -> Result<CudaTensor> {
        let mut x = xs.clone();
        if matches!(self.mode, ResampleMode::Upsample3d) {
            if let Some(tc) = &self.time_conv {
                if let Some(cache) = cache {
                    let i = cache.reserve();
                    let slot = cache.slots.get(i).cloned().unwrap_or(CacheSlot::Empty);
                    match slot {
                        CacheSlot::Empty => {
                            cache.slots[i] = CacheSlot::Rep;
                        }
                        CacheSlot::Rep | CacheSlot::Tensor(_) => {
                            let mut cache_x = last_frames(&x, CACHE_T)?;
                            if cache_x.dim(2)? < CACHE_T {
                                if let CacheSlot::Tensor(prev) = &slot {
                                    let last = prev.narrow(2, prev.dim(2)? - 1, 1)?;
                                    cache_x = CudaTensor::cat(&[&last, &cache_x], 2)?;
                                }
                            }
                            let cache_arg = match &slot {
                                CacheSlot::Tensor(t) => Some(t.clone()),
                                _ => None,
                            };
                            x = tc.forward_with_cache(&x, cache_arg.as_ref())?;
                            cache.slots[i] = CacheSlot::Tensor(cache_x);
                            x = double_time(x)?;
                        }
                    }
                } else {
                    x = tc.forward(&x)?;
                    x = double_time(x)?;
                }
            }
        }
        let (b, c, t, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3], x.shape[4]);
        let x2 = x.permute(&[0, 2, 1, 3, 4])?.reshape(vec![b * t, c, h, w])?;
        // Frame by frame through the upsample + conv when the upsampled
        // batch would pass cuDNN's 4 GB tensor limit (see CONV_SPLIT_ELEMS).
        let per_frame = c.max(self.conv_w.shape[0]) * h * w * 4;
        let step = (CONV_SPLIT_ELEMS / per_frame.max(1)).max(1);
        let mut pieces = Vec::new();
        let mut i = 0;
        while i < b * t {
            let n = step.min(b * t - i);
            let xi = if n == b * t {
                x2.clone()
            } else {
                x2.narrow(0, i, n)?
            };
            let up = xi.upsample_nearest2d(h * 2, w * 2)?;
            pieces.push(up.conv2d_vae(&self.conv_w, Some(&self.conv_b), 1, 1)?);
            i += n;
        }
        let y = if pieces.len() == 1 {
            pieces.pop().expect("one piece")
        } else {
            let refs: Vec<&CudaTensor> = pieces.iter().collect();
            CudaTensor::cat(&refs, 0)?
        };
        let oc = y.shape[1];
        y.reshape(vec![b, t, oc, h * 2, w * 2])?
            .permute(&[0, 2, 1, 3, 4])
    }
}

#[derive(Debug, Clone)]
struct UpBlock {
    resnets: Vec<ResidualBlock>,
    upsample: Option<Resample>,
}

impl UpBlock {
    fn zeros(in_dim: usize, out_dim: usize, n_res: usize, upsample: Option<ResampleMode>) -> Self {
        let mut resnets = Vec::new();
        let mut current = in_dim;
        for _ in 0..=n_res {
            resnets.push(ResidualBlock::zeros(current, out_dim));
            current = out_dim;
        }
        let upsample = upsample.map(|mode| Resample::zeros(out_dim, out_dim / 2, mode));
        Self { resnets, upsample }
    }

    fn load(
        map: &WeightMap,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        n_res: usize,
        upsample: Option<ResampleMode>,
    ) -> Result<Self> {
        let mut resnets = Vec::new();
        let mut current = in_dim;
        for i in 0..=n_res {
            resnets.push(ResidualBlock::load(
                map,
                &weights::join_key(prefix, &format!("resnets.{i}")),
                current,
                out_dim,
            )?);
            current = out_dim;
        }
        let upsample = match upsample {
            Some(mode) => Some(Resample::load(
                map,
                &weights::join_key(prefix, "upsamplers.0"),
                out_dim,
                out_dim / 2,
                mode,
            )?),
            None => None,
        };
        Ok(Self { resnets, upsample })
    }

    fn forward(&self, mut xs: CudaTensor, mut cache: Option<&mut FeatCache>) -> Result<CudaTensor> {
        for r in &self.resnets {
            xs = r.forward(&xs, cache.as_deref_mut())?;
        }
        if let Some(up) = &self.upsample {
            xs = up.forward(&xs, cache)?;
        }
        Ok(xs)
    }
}

#[derive(Debug, Clone)]
pub struct WanDecoder {
    conv_in: CausalConv3d,
    mid_res0: ResidualBlock,
    mid_attn: AttentionBlock,
    mid_res1: ResidualBlock,
    up_blocks: Vec<UpBlock>,
    norm_out: CudaTensor,
    conv_out: CausalConv3d,
}

impl WanDecoder {
    pub fn zeros(cfg: &WanVaeConfig) -> Self {
        let mut dims: Vec<usize> = vec![cfg.decoder_base_dim * *cfg.dim_mult.last().unwrap()];
        for u in cfg.dim_mult.iter().rev() {
            dims.push(cfg.decoder_base_dim * *u);
        }
        let conv_in = CausalConv3d::zeros(cfg.z_dim, dims[0], [3, 3, 3], [1, 1, 1], [1, 1, 1]);
        let mid_res0 = ResidualBlock::zeros(dims[0], dims[0]);
        let mid_attn = AttentionBlock::zeros(dims[0]);
        let mid_res1 = ResidualBlock::zeros(dims[0], dims[0]);
        let mut up_blocks = Vec::new();
        for i in 0..dims.len() - 1 {
            let mut in_dim = dims[i];
            let out_dim = dims[i + 1];
            if i > 0 {
                in_dim /= 2;
            }
            let up_flag = i != cfg.dim_mult.len() - 1;
            let mode = if !up_flag {
                None
            } else if cfg.temporal_upsample.get(i).copied().unwrap_or(false) {
                Some(ResampleMode::Upsample3d)
            } else {
                Some(ResampleMode::Upsample2d)
            };
            up_blocks.push(UpBlock::zeros(in_dim, out_dim, cfg.num_res_blocks, mode));
        }
        let out_dim = *dims.last().unwrap();
        Self {
            conv_in,
            mid_res0,
            mid_attn,
            mid_res1,
            up_blocks,
            norm_out: pinned(CudaTensor::ones(&[out_dim])),
            conv_out: CausalConv3d::zeros(out_dim, 3, [3, 3, 3], [1, 1, 1], [1, 1, 1]),
        }
    }

    pub fn load(map: &WeightMap, prefix: &str, cfg: &WanVaeConfig) -> Result<Self> {
        let mut dims: Vec<usize> = vec![cfg.decoder_base_dim * *cfg.dim_mult.last().unwrap()];
        for u in cfg.dim_mult.iter().rev() {
            dims.push(cfg.decoder_base_dim * *u);
        }
        let conv_in = CausalConv3d::load(
            map,
            &weights::join_key(prefix, "conv_in"),
            cfg.z_dim,
            dims[0],
            [3, 3, 3],
            [1, 1, 1],
            [1, 1, 1],
        )?;
        let mid_res0 = ResidualBlock::load(
            map,
            &weights::join_key(prefix, "mid_block.resnets.0"),
            dims[0],
            dims[0],
        )?;
        let mid_attn = AttentionBlock::load(
            map,
            &weights::join_key(prefix, "mid_block.attentions.0"),
            dims[0],
        )?;
        let mid_res1 = ResidualBlock::load(
            map,
            &weights::join_key(prefix, "mid_block.resnets.1"),
            dims[0],
            dims[0],
        )?;
        let mut up_blocks = Vec::new();
        for i in 0..dims.len() - 1 {
            let mut in_dim = dims[i];
            let out_dim = dims[i + 1];
            if i > 0 {
                in_dim /= 2;
            }
            let up_flag = i != cfg.dim_mult.len() - 1;
            let mode = if !up_flag {
                None
            } else if cfg.temporal_upsample.get(i).copied().unwrap_or(false) {
                Some(ResampleMode::Upsample3d)
            } else {
                Some(ResampleMode::Upsample2d)
            };
            up_blocks.push(UpBlock::load(
                map,
                &weights::join_key(prefix, &format!("up_blocks.{i}")),
                in_dim,
                out_dim,
                cfg.num_res_blocks,
                mode,
            )?);
        }
        let out_dim = *dims.last().unwrap();
        Ok(Self {
            conv_in,
            mid_res0,
            mid_attn,
            mid_res1,
            up_blocks,
            norm_out: gamma(
                map,
                &weights::join_key(prefix, "norm_out.gamma"),
                &[out_dim, 1, 1, 1],
            )?,
            conv_out: CausalConv3d::load(
                map,
                &weights::join_key(prefix, "conv_out"),
                out_dim,
                3,
                [3, 3, 3],
                [1, 1, 1],
                [1, 1, 1],
            )?,
        })
    }

    fn forward(&self, zs: &CudaTensor, mut cache: Option<&mut FeatCache>) -> Result<CudaTensor> {
        let mut x = conv_cached(&self.conv_in, zs, cache.as_deref_mut())?;
        x = self.mid_res0.forward(&x, cache.as_deref_mut())?;
        x = self.mid_attn.forward(&x)?;
        x = self.mid_res1.forward(&x, cache.as_deref_mut())?;
        for up in &self.up_blocks {
            x = up.forward(x, cache.as_deref_mut())?;
        }
        x = rms_silu_video(&x, &self.norm_out)?;
        x = conv_cached(&self.conv_out, &x, cache)?;
        Ok(x.clamp(-1.0, 1.0))
    }
}

#[derive(Debug, Clone)]
struct EncoderDownsample {
    spatial_w: CudaTensor,
    spatial_b: CudaTensor,
    time_conv: Option<CausalConv3d>,
}

impl EncoderDownsample {
    fn load_2d(map: &WeightMap, prefix: &str, channels: usize) -> Result<Self> {
        Ok(Self {
            spatial_w: pinned(weights::cuda_tensor_shaped(
                map,
                &weights::join_key(prefix, "resample.1.weight"),
                &[channels, channels, 3, 3],
            )?),
            spatial_b: pinned(weights::cuda_tensor_shaped(
                map,
                &weights::join_key(prefix, "resample.1.bias"),
                &[channels],
            )?),
            time_conv: None,
        })
    }

    fn load_3d(map: &WeightMap, prefix: &str, channels: usize) -> Result<Self> {
        Ok(Self {
            spatial_w: pinned(weights::cuda_tensor_shaped(
                map,
                &weights::join_key(prefix, "resample.1.weight"),
                &[channels, channels, 3, 3],
            )?),
            spatial_b: pinned(weights::cuda_tensor_shaped(
                map,
                &weights::join_key(prefix, "resample.1.bias"),
                &[channels],
            )?),
            time_conv: Some(CausalConv3d::load(
                map,
                &weights::join_key(prefix, "time_conv"),
                channels,
                channels,
                [3, 1, 1],
                [2, 1, 1],
                [1, 0, 0],
            )?),
        })
    }

    fn forward(&self, xs: &CudaTensor) -> Result<CudaTensor> {
        let mut x = xs.clone();
        if let Some(tc) = &self.time_conv {
            x = tc.forward(&x)?;
        }
        let (b, c, t, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3], x.shape[4]);
        let x2 = x.permute(&[0, 2, 1, 3, 4])?.reshape(vec![b * t, c, h, w])?;
        let y = x2.conv2d(&self.spatial_w, Some(&self.spatial_b), 1, 2)?;
        let (_n, oc, hh, ww) = (y.shape[0], y.shape[1], y.shape[2], y.shape[3]);
        y.reshape(vec![b, t, oc, hh, ww])?.permute(&[0, 2, 1, 3, 4])
    }
}

// One per model block, built once; boxing the large variant would only add an
// indirection on the forward path.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
enum EncoderStage {
    Res(ResidualBlock),
    Down(EncoderDownsample),
}

#[derive(Debug, Clone)]
struct WanEncoder {
    conv_in: CausalConv3d,
    blocks: Vec<EncoderStage>,
    mid_res0: ResidualBlock,
    mid_attn: AttentionBlock,
    mid_res1: ResidualBlock,
    norm_out: CudaTensor,
    conv_out: CausalConv3d,
    quant: CausalConv3d,
}

impl WanEncoder {
    fn load_wan_2_1(map: &WeightMap) -> Result<Self> {
        let d = "encoder";
        let mut blocks = Vec::new();
        blocks.push(EncoderStage::Res(ResidualBlock::load(
            map,
            &format!("{d}.down_blocks.0"),
            96,
            96,
        )?));
        blocks.push(EncoderStage::Res(ResidualBlock::load(
            map,
            &format!("{d}.down_blocks.1"),
            96,
            96,
        )?));
        blocks.push(EncoderStage::Down(EncoderDownsample::load_2d(
            map,
            &format!("{d}.down_blocks.2"),
            96,
        )?));
        blocks.push(EncoderStage::Res(ResidualBlock::load(
            map,
            &format!("{d}.down_blocks.3"),
            96,
            192,
        )?));
        blocks.push(EncoderStage::Res(ResidualBlock::load(
            map,
            &format!("{d}.down_blocks.4"),
            192,
            192,
        )?));
        blocks.push(EncoderStage::Down(EncoderDownsample::load_3d(
            map,
            &format!("{d}.down_blocks.5"),
            192,
        )?));
        blocks.push(EncoderStage::Res(ResidualBlock::load(
            map,
            &format!("{d}.down_blocks.6"),
            192,
            384,
        )?));
        blocks.push(EncoderStage::Res(ResidualBlock::load(
            map,
            &format!("{d}.down_blocks.7"),
            384,
            384,
        )?));
        blocks.push(EncoderStage::Down(EncoderDownsample::load_3d(
            map,
            &format!("{d}.down_blocks.8"),
            384,
        )?));
        blocks.push(EncoderStage::Res(ResidualBlock::load(
            map,
            &format!("{d}.down_blocks.9"),
            384,
            384,
        )?));
        blocks.push(EncoderStage::Res(ResidualBlock::load(
            map,
            &format!("{d}.down_blocks.10"),
            384,
            384,
        )?));
        let mid = format!("{d}.mid_block");
        Ok(Self {
            conv_in: CausalConv3d::load(
                map,
                &format!("{d}.conv_in"),
                3,
                96,
                [3, 3, 3],
                [1, 1, 1],
                [1, 1, 1],
            )?,
            blocks,
            mid_res0: ResidualBlock::load(map, &format!("{mid}.resnets.0"), 384, 384)?,
            mid_attn: AttentionBlock::load(map, &format!("{mid}.attentions.0"), 384)?,
            mid_res1: ResidualBlock::load(map, &format!("{mid}.resnets.1"), 384, 384)?,
            norm_out: gamma(map, &format!("{d}.norm_out.gamma"), &[384, 1, 1, 1])?,
            conv_out: CausalConv3d::load(
                map,
                &format!("{d}.conv_out"),
                384,
                32,
                [3, 3, 3],
                [1, 1, 1],
                [1, 1, 1],
            )?,
            quant: CausalConv3d::load(map, "quant_conv", 32, 32, [1, 1, 1], [1, 1, 1], [0, 0, 0])?,
        })
    }

    fn forward(&self, xs: &CudaTensor) -> Result<CudaTensor> {
        let mut x = self.conv_in.forward(xs)?;
        for block in &self.blocks {
            x = match block {
                EncoderStage::Res(r) => r.forward(&x, None)?,
                EncoderStage::Down(d) => d.forward(&x)?,
            };
        }
        x = self.mid_res0.forward(&x, None)?;
        x = self.mid_attn.forward(&x)?;
        x = self.mid_res1.forward(&x, None)?;
        x = rms_silu_video(&x, &self.norm_out)?;
        x = self.conv_out.forward(&x)?;
        x = self.quant.forward(&x)?;
        let chunks = x.chunk(2, 1)?;
        Ok(chunks[0].clone())
    }
}

/// The decoder half: the Wan 2.1 graph, or Wan 2.2's residual one
/// (`super::vae22`), which writes patchified channels.
#[derive(Debug, Clone)]
enum Decoder {
    V21(WanDecoder),
    V22(super::vae22::Decoder22),
}

#[derive(Debug, Clone)]
enum Encoder {
    V21(WanEncoder),
    V22(super::vae22::Encoder22),
}

#[derive(Debug, Clone)]
pub struct AutoencoderKlWan {
    pub cfg: WanVaeConfig,
    post_quant: CausalConv3d,
    decoder: Decoder,
    encoder: Option<Encoder>,
}

impl AutoencoderKlWan {
    /// A 48-channel config built from the Wan 2.1 preset (`z_dim = 48` alone)
    /// means the Wan 2.2 VAE: the 2.1 graph cannot carry 48 channels.
    fn resolve(cfg: WanVaeConfig) -> WanVaeConfig {
        if cfg.z_dim == 48 && !cfg.is_residual && cfg.patch_size <= 1 {
            WanVaeConfig {
                load_encoder: cfg.load_encoder,
                ..WanVaeConfig::wan_2_2()
            }
        } else {
            cfg
        }
    }

    pub fn zeros(cfg: WanVaeConfig) -> Self {
        let (decoder, encoder) = if cfg.is_residual {
            (
                Decoder::V22(super::vae22::Decoder22::zeros(&cfg)),
                cfg.load_encoder
                    .then(|| Encoder::V22(super::vae22::Encoder22::zeros(&cfg))),
            )
        } else {
            (Decoder::V21(WanDecoder::zeros(&cfg)), None)
        };
        Self {
            post_quant: CausalConv3d::zeros(cfg.z_dim, cfg.z_dim, [1, 1, 1], [1, 1, 1], [0, 0, 0]),
            decoder,
            encoder,
            cfg,
        }
    }

    pub fn load(cfg: WanVaeConfig, map: &WeightMap) -> Result<Self> {
        Self::from_map(cfg, map)
    }

    pub fn from_map(cfg: WanVaeConfig, map: &WeightMap) -> Result<Self> {
        let cfg = Self::resolve(cfg);
        let encoder = if cfg.load_encoder {
            let enc = if cfg.is_residual {
                super::vae22::Encoder22::load(map, &cfg).map(Encoder::V22)
            } else {
                WanEncoder::load_wan_2_1(map).map(Encoder::V21)
            };
            match enc {
                Ok(enc) => Some(enc),
                Err(e) => {
                    eprintln!("warn: VAE encoder not loaded ({e}); I2V encode unavailable");
                    None
                }
            }
        } else {
            None
        };
        let decoder = if cfg.is_residual {
            Decoder::V22(super::vae22::Decoder22::load(map, &cfg)?)
        } else {
            Decoder::V21(WanDecoder::load(map, "decoder", &cfg)?)
        };
        Ok(Self {
            post_quant: CausalConv3d::load(
                map,
                "post_quant_conv",
                cfg.z_dim,
                cfg.z_dim,
                [1, 1, 1],
                [1, 1, 1],
                [0, 0, 0],
            )?,
            decoder,
            encoder,
            cfg,
        })
    }

    /// Per-channel `(mean, std)` as `[1, C, 1, 1, 1]` for latents with `c`
    /// channels (the config's `latents_mean` / `latents_std`).
    fn stats(&self, c: usize) -> Result<(CudaTensor, CudaTensor)> {
        let (m, s) = (&self.cfg.latents_mean, &self.cfg.latents_std);
        if m.len() < c || s.len() < c {
            return Err(TensorError::Message(format!(
                "VAE latent stats have {} channels, latents {c}",
                m.len()
            )));
        }
        Ok((
            CudaTensor::from_vec(m[..c].to_vec(), vec![1, c, 1, 1, 1])?,
            CudaTensor::from_vec(s[..c].to_vec(), vec![1, c, 1, 1, 1])?,
        ))
    }

    /// DiT space → VAE space: `z · std + mean`.
    pub fn scale_latents(&self, latents: &CudaTensor) -> Result<CudaTensor> {
        let (mean, std) = self.stats(latents.dim(1)?)?;
        latents.mul(&std)?.add(&mean)
    }

    /// VAE space → DiT space: `(z − mean) / std`.
    pub fn normalize_latents(&self, latents: &CudaTensor) -> Result<CudaTensor> {
        let (mean, std) = self.stats(latents.dim(1)?)?;
        latents.sub(&mean)?.div(&std)
    }

    /// Pixels per latent cell (Wan 2.1: 8, Wan 2.2: 16).
    pub fn spatial_compression(&self) -> usize {
        self.cfg.spatial_compression()
    }

    /// `[1, 3, F, H, W]` in `[-1, 1]` → the posterior mean (VAE space).
    ///
    /// The VAE runs f32 activations (FastVideo's `vae_precision` is fp32),
    /// whatever the DiT's `FASTVIDEO_BF16_ACT` default.
    pub fn encode_video(&self, video: &CudaTensor) -> Result<CudaTensor> {
        let enc = self
            .encoder
            .as_ref()
            .ok_or_else(|| TensorError::Message("VAE encoder not loaded".into()))?;
        super::tensor::with_bf16_act(false, || {
            let v = video.to_f32_act()?;
            match enc {
                Encoder::V21(e) => e.forward(&v),
                Encoder::V22(e) => e.encode(&v),
            }
        })
    }

    pub fn decode(&self, latents: &CudaTensor) -> Result<CudaTensor> {
        self.decode_streaming(latents, &mut |_, _| Ok(()))
    }

    /// `decode`, handing each chunk's finished frames to `sink(frame_offset,
    /// frames)` — `[frames, 3, H, W]`, in order — while the next chunk decodes.
    ///
    /// Always f32 activations (FastVideo's `vae_precision` is fp32): the
    /// DiT's bf16-activation default must not reach the decoder.
    pub fn decode_streaming(
        &self,
        latents: &CudaTensor,
        sink: &mut dyn FnMut(usize, &CudaTensor) -> Result<()>,
    ) -> Result<CudaTensor> {
        super::tensor::with_bf16_act(false, || {
            self.decode_streaming_f32(&latents.to_f32_act()?, sink)
        })
    }

    fn decode_streaming_f32(
        &self,
        latents: &CudaTensor,
        sink: &mut dyn FnMut(usize, &CudaTensor) -> Result<()>,
    ) -> Result<CudaTensor> {
        let z = self.post_quant.forward(latents)?;
        #[cfg(feature = "cuda")]
        if fast::active(&self.decoder) {
            return self.decode_streaming_fast(&z, sink);
        }
        let t = z.dim(2)?;
        let mut cache = FeatCache::new();
        let mut frames = Vec::with_capacity(t);
        // Latent frame 0 must be its own pass: the temporal upsamplers detect
        // the first pass through an empty cache slot and skip doubling, which
        // is what makes the output 4n+1 frames rather than 4n. From frame 1 on,
        // a chunk is equivalent to the same frames one at a time — that is
        // exactly what the causal conv cache guarantees — and larger chunks
        // give the GPU more to do per launch.
        //
        // `FASTVIDEO_VAE_CHUNK` trades memory for utilization: every extra
        // latent frame in a chunk multiplies the decoder's activations.
        // Default 2: 18.5% off the 8 s clip's decode (docs/MILESTONES.md,
        // 2026-09-18); 4 ran out of memory on a 24 GB card. 1 is the old
        // one-frame-per-pass decode.
        let chunk = super::envflag::usize_flag("FASTVIDEO_VAE_CHUNK", 2).max(1);
        let mut i = 0usize;
        let mut emitted = 0usize;
        while i < t {
            let n = if i == 0 { 1 } else { chunk.min(t - i) };
            cache.begin_pass();
            let zi = z.narrow(2, i, n)?;
            let piece = match &self.decoder {
                Decoder::V21(d) => d.forward(&zi, Some(&mut cache))?,
                // Wan 2.2: 12 patchified channels → RGB at 2× (Diffusers
                // `unpatchify`, then the clamp; both per frame).
                Decoder::V22(d) => super::vae22::unpatchify(
                    &d.forward(&zi, Some(&mut cache), i == 0)?,
                    self.cfg.patch_size,
                )?
                .clamp(-1.0, 1.0),
            };
            // [1, 3, f, H, W] → [f, 3, H, W] for the sink; a small copy next to
            // the decode that produced it.
            let (f, hh, ww) = (piece.shape[2], piece.shape[3], piece.shape[4]);
            let by_frame = piece.reshape(vec![3, f, hh, ww])?.permute(&[1, 0, 2, 3])?;
            sink(emitted, &by_frame)?;
            emitted += f;
            frames.push(piece);
            i += n;
        }
        let refs: Vec<&CudaTensor> = frames.iter().collect();
        CudaTensor::cat(&refs, 2)
    }

    /// [`decode_streaming_f32`](Self::decode_streaming_f32) on the
    /// channels-last bf16 pass (`fast`): the same chunking (latent frame 0
    /// alone, then `FASTVIDEO_VAE_CHUNK`), each chunk's `[f, 3, H, W]` f32
    /// frames to the sink as the kernel wrote them, the `[1, 3, F, H, W]`
    /// tensor assembled at the end.
    #[cfg(feature = "cuda")]
    fn decode_streaming_fast(
        &self,
        z: &CudaTensor,
        sink: &mut dyn FnMut(usize, &CudaTensor) -> Result<()>,
    ) -> Result<CudaTensor> {
        let t = z.dim(2)?;
        let chunk = super::envflag::usize_flag("FASTVIDEO_VAE_CHUNK", 2).max(1);
        let mut state = fast::State::new();
        let mut frames = Vec::with_capacity(t);
        let mut i = 0usize;
        let mut emitted = 0usize;
        while i < t {
            let n = if i == 0 { 1 } else { chunk.min(t - i) };
            let zi = z.narrow(2, i, n)?;
            let piece = fast::decode_chunk(
                &self.decoder,
                &zi,
                &mut state,
                i == 0,
                self.cfg.patch_size.max(1),
            )?;
            sink(emitted, &piece)?;
            emitted += piece.shape[0];
            frames.push(piece);
            i += n;
        }
        let refs: Vec<&CudaTensor> = frames.iter().collect();
        let all = CudaTensor::cat(&refs, 0)?;
        let [f, c, hh, ww] = all.shape[..] else {
            return Err(TensorError::Message(format!(
                "fast decode: {:?}",
                all.shape
            )));
        };
        all.permute(&[1, 0, 2, 3])?.reshape(vec![1, c, f, hh, ww])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastvideo_models::wan::WanVaeConfig;

    #[test]
    fn rms_video_4d_and_5d_shapes() {
        // 5D path (B, C, T, H, W) — primary decode input.
        let xs5 = CudaTensor::zeros(&[1, 4, 3, 2, 2]);
        let gamma = CudaTensor::ones(&[4]);
        let out5 = rms_video(&xs5, &gamma).expect("5D rms_video");
        assert_eq!(out5.shape, vec![1, 4, 3, 2, 2]);

        // 4D path (B, C, H, W) — used by tiny unit tests / mid-block inputs.
        let xs4 = CudaTensor::zeros(&[1, 4, 2, 2]);
        let out4 = rms_video(&xs4, &gamma).expect("4D rms_video");
        assert_eq!(out4.shape, vec![1, 4, 2, 2]);

        // 3D path: even smaller degenerate rank should not panic.
        let xs3 = CudaTensor::zeros(&[1, 4, 2]);
        let out3 = rms_video(&xs3, &gamma).expect("3D rms_video");
        assert_eq!(out3.shape, vec![1, 4, 2]);
    }

    /// Chunking the decode must not change the output's shape, and above all
    /// must not change the frame count: latent frame 0 is the only pass that
    /// skips temporal doubling, so folding it into a chunk would silently turn
    /// 4n+1 frames into 4n.
    #[test]
    fn decode_chunking_keeps_the_frame_count() {
        let cfg = WanVaeConfig {
            base_dim: 8,
            z_dim: 4,
            dim_mult: vec![1, 2, 2],
            num_res_blocks: 1,
            temporal_upsample: vec![true, true],
            load_encoder: false,
            decoder_base_dim: 8,
            is_residual: false,
            patch_size: 1,
            latents_mean: vec![0.0; 4],
            latents_std: vec![1.0; 4],
        };
        let vae = AutoencoderKlWan::zeros(cfg);
        let latent_frames = 5;
        let z = CudaTensor::zeros(&[1, 4, latent_frames, 2, 2]);
        let prev = fastvideo_models::settings::env_var("FASTVIDEO_VAE_CHUNK").ok();

        let mut shapes = Vec::new();
        for chunk in ["1", "2", "4", "16"] {
            std::env::set_var("FASTVIDEO_VAE_CHUNK", chunk);
            shapes.push(vae.decode(&z).expect("decode").shape.clone());
        }
        match prev {
            Some(v) => std::env::set_var("FASTVIDEO_VAE_CHUNK", v),
            None => std::env::remove_var("FASTVIDEO_VAE_CHUNK"),
        }

        // 4 * (5 - 1) + 1 = 17 output frames, whatever the chunk size.
        assert_eq!(
            shapes[0][2],
            4 * (latent_frames - 1) + 1,
            "unchunked frame count"
        );
        for (i, shape) in shapes.iter().enumerate() {
            assert_eq!(shape, &shapes[0], "chunk size {i} changed the output shape");
        }
    }

    #[test]
    fn attention_block_4d_and_5d() {
        // Tiny VAE config so we don't blow up memory.
        let cfg = WanVaeConfig {
            base_dim: 8,
            z_dim: 4,
            dim_mult: vec![1, 2, 2],
            num_res_blocks: 1,
            temporal_upsample: vec![true, true],
            load_encoder: false,
            decoder_base_dim: 8,
            is_residual: false,
            patch_size: 1,
            latents_mean: vec![0.0; 4],
            latents_std: vec![1.0; 4],
        };
        let vae = AutoencoderKlWan::zeros(cfg);

        // 5D decode — normal latent tensor.
        let z5 = CudaTensor::zeros(&[1, 4, 3, 2, 2]);
        let _ = vae.decode(&z5).expect("5D decode");

        // 4D latent (B, C, H, W): exercises AttentionBlock.forward 4D-safe path.
        let attn = AttentionBlock::zeros(8);
        let x4 = CudaTensor::zeros(&[1, 8, 2, 2]);
        let _ = attn.forward(&x4).expect("4D attention");
    }
}
