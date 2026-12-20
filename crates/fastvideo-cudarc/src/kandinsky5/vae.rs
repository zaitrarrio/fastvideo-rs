//! Classic HunyuanVideo VAE (16-ch) used by Kandinsky 5.
//!
//! Diffusers `AutoencoderKLHunyuanVideo`: GroupNorm ResNets, nearest causal
//! upsample, mid-block causal attention. Spec: docs/ports/kandinsky5.md.
//!
//! Decode follows Diffusers' default semantics, which are NOT a
//! full-clip pass: `AutoencoderKLHunyuanVideo` hardcodes
//! `use_framewise_decoding = True`, so any clip longer than
//! `tile_sample_min_num_frames / temporal_compression` (16/4 = 4 latent
//! frames) goes through `_temporal_tiled_decode` — overlapping tiles of
//! 5 latent frames at stride 3, each tile decoded fresh (GroupNorm
//! statistics, causal-conv replicate padding, mid-block attention and
//! the first-frame upsample treatment are all per tile), the first
//! pixel frame of later tiles dropped, 4-frame `blend_t` overlap, then
//! trim to 4n+1. The Kandinsky 6 pipeline does not disable this, so
//! matching it is what makes the oracle decode-isolation arm a
//! like-for-like comparison. (An earlier audit claimed upstream decodes
//! the full clip in one pass; that was wrong — spatial tiling is
//! opt-in, temporal framewise decoding is not.)
//!
//! Setting `FASTVIDEO_VAE_CHUNK` selects the streaming alternative
//! instead: latent frame 0 alone, then that many frames per pass, exact
//! for the causal convs (each keeps its last `pad_t` input frames,
//! Wan-VAE feat-cache style) and for the mid-block attention (queries
//! attend the cached K/V history plus their own frame prefix, never a
//! `[S, S]` mask), with GroupNorm statistics per chunk. That is the
//! lower-memory path (Kandinsky 6 chunk 2 peaks at a 256-ch x 8-frame
//! late-stage tensor, 3.4 GB f32, vs 7.2 GB for a 17-frame tile) and
//! the A/B arm against the tiled default; it is also the fallback when
//! a tile's peak stage would exceed the memory cap below. Either way
//! the full clip is never materialized (256-ch x 121 frames at 480x864
//! is 51 GB f32, and a materialized causal attention mask at sequence
//! 31*60*108 = 200,880 would be 161 GB — the original GKE OOM).

use crate::rt::nn;
use crate::rt::ops::PadMode;
use crate::rt::sdpa::{sdpa, Plan};
use crate::rt::tensor::{CudaTensor, Result, TensorError};
use crate::rt::weights::{self, WeightMap};

fn msg(s: impl Into<String>) -> TensorError {
    TensorError::Message(s.into())
}

fn pinned(mut t: CudaTensor) -> Result<CudaTensor> {
    t.pin_device()?;
    Ok(t)
}

/// Per-decode streaming state for temporally chunked decode: one cache
/// slot per causal conv (its last `pad_t` input frames) and per mid-block
/// attention (its K/V history), reserved in call order each pass, plus
/// whether this pass is the first (temporal upsamplers do not double the
/// first frame). A single-pass decode is one pass with empty slots.
#[derive(Default)]
struct DecodeState {
    conv_slots: Vec<Option<CudaTensor>>,
    conv_idx: usize,
    attn_slots: Vec<Option<(CudaTensor, CudaTensor)>>,
    attn_idx: usize,
    first: bool,
}

impl DecodeState {
    fn begin_pass(&mut self, first: bool) {
        self.conv_idx = 0;
        self.attn_idx = 0;
        self.first = first;
    }

    fn conv_slot(&mut self) -> usize {
        let i = self.conv_idx;
        if i >= self.conv_slots.len() {
            self.conv_slots.push(None);
        }
        self.conv_idx += 1;
        i
    }

    fn attn_slot(&mut self) -> usize {
        let i = self.attn_idx;
        if i >= self.attn_slots.len() {
            self.attn_slots.push(None);
        }
        self.attn_idx += 1;
        i
    }
}

/// Nearest-neighbour repeat along `dim` by `factor`, on device (cat of
/// the unsqueezed tensor with itself, then merge the axes). Replaces a
/// host roundtrip that materialized the whole upsampled tensor in RAM
/// (51 GB at Kandinsky 6 geometry) before uploading it.
fn repeat_dim(x: &CudaTensor, dim: usize, factor: usize) -> Result<CudaTensor> {
    if factor <= 1 {
        return Ok(x.clone());
    }
    let u = x.unsqueeze(dim + 1)?;
    let refs: Vec<&CudaTensor> = vec![&u; factor];
    let cat = CudaTensor::cat(&refs, dim + 1)?;
    let mut shape = x.shape.clone();
    shape[dim] *= factor;
    cat.reshape(shape)
}

/// Latent → pixel frame counts for the causal VAE.
pub fn pixel_frames(latent_frames: usize, temporal_compression: usize) -> usize {
    if latent_frames == 0 {
        return 0;
    }
    1 + (latent_frames - 1) * temporal_compression
}

pub fn latent_frames(pixel_frames: usize, temporal_compression: usize) -> usize {
    if pixel_frames == 0 {
        return 0;
    }
    1 + (pixel_frames - 1).div_ceil(temporal_compression)
}

pub fn latent_hw(pixel: usize, spatial_compression: usize) -> usize {
    pixel.div_ceil(spatial_compression)
}

/// Diffusers `AutoencoderKLHunyuanVideo` temporal-tile defaults, in
/// pixel frames: tiles span `tile_sample_min_num_frames` (16) at stride
/// `tile_sample_stride_num_frames` (12), so at temporal compression 4 a
/// tile is 16/4 + 1 = 5 latent frames, stride 3, blend 4 pixel frames.
const TILE_SAMPLE_MIN_FRAMES: usize = 16;
const TILE_SAMPLE_STRIDE_FRAMES: usize = 12;
/// Cap on a tile's peak-stage element count (2^31 f32 = 8 GiB for one
/// tensor). Kandinsky 6 (256 ch x 17 f x 480x864 = 1.80e9) and
/// Kandinsky 5 (256 x 17 x 640x640 = 1.78e9) fit; larger frames fall
/// back to streaming chunks rather than risking the OOM tiling avoids.
const TILE_PEAK_ELEMS_CAP: usize = 1 << 31;

/// One temporal tile: latent `start..start + len`, contributing the
/// first `append` pixel frames of its (blended) decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TileSpan {
    start: usize,
    len: usize,
    append: usize,
}

/// The `_temporal_tiled_decode` tile layout for `t` latent frames.
/// Later tiles lose their first decoded pixel frame upstream
/// (`decoded[:, :, 1:]`), so a trailing 1-frame tile contributes
/// nothing and is omitted; appends are stride+1 for the first tile,
/// stride after, and the caller trims the concatenation to 4n+1.
fn tile_plan(t: usize, temporal_compression: usize) -> Option<Vec<TileSpan>> {
    if temporal_compression == 0
        || !TILE_SAMPLE_MIN_FRAMES.is_multiple_of(temporal_compression)
        || !TILE_SAMPLE_STRIDE_FRAMES.is_multiple_of(temporal_compression)
    {
        return None;
    }
    let tile_latent = TILE_SAMPLE_MIN_FRAMES / temporal_compression + 1;
    let stride_latent = TILE_SAMPLE_STRIDE_FRAMES / temporal_compression;
    if stride_latent == 0 || t <= TILE_SAMPLE_MIN_FRAMES / temporal_compression {
        return None;
    }
    let mut spans = Vec::new();
    let mut start = 0;
    while start < t {
        let len = tile_latent.min(t - start);
        if start == 0 || len > 1 {
            spans.push(TileSpan {
                start,
                len,
                append: if start == 0 {
                    TILE_SAMPLE_STRIDE_FRAMES + 1
                } else {
                    TILE_SAMPLE_STRIDE_FRAMES
                },
            });
        }
        start += stride_latent;
    }
    Some(spans)
}

/// Diffusers `blend_t`: linearly blend the first `blend_extent` frames
/// of `b` with the last `blend_extent` frames of `a`, frame `i` taking
/// `a * (1 - i/extent) + b * (i/extent)`. Tensors are `[B, C, T, H, W]`.
fn blend_t(a: &CudaTensor, b: &CudaTensor, blend_extent: usize) -> Result<CudaTensor> {
    let extent = blend_extent.min(a.dim(2)?).min(b.dim(2)?);
    if extent == 0 {
        return Ok(b.clone());
    }
    let a_tail = a.narrow(2, a.dim(2)? - extent, extent)?;
    let mut pieces = Vec::with_capacity(extent + 1);
    for i in 0..extent {
        let w_b = i as f32 / extent as f32;
        let blended = a_tail
            .narrow(2, i, 1)?
            .mul_scalar(1.0 - w_b)
            .add(&b.narrow(2, i, 1)?.mul_scalar(w_b))?;
        pieces.push(blended);
    }
    if b.dim(2)? > extent {
        pieces.push(b.narrow(2, extent, b.dim(2)? - extent)?);
    }
    let refs: Vec<&CudaTensor> = pieces.iter().collect();
    CudaTensor::cat(&refs, 2)
}

#[derive(Debug, Clone)]
pub struct HunyuanVideo16VaeConfig {
    pub out_channels: usize,
    pub latent_channels: usize,
    pub block_out_channels: [usize; 4],
    pub layers_per_block: usize,
    pub norm_num_groups: usize,
    pub spatial_compression_ratio: usize,
    pub temporal_compression_ratio: usize,
    pub scaling_factor: f32,
    pub mid_block_add_attention: bool,
}

impl HunyuanVideo16VaeConfig {
    pub fn default_hunyuan() -> Self {
        Self {
            out_channels: 3,
            latent_channels: 16,
            block_out_channels: [128, 256, 512, 512],
            layers_per_block: 2,
            norm_num_groups: 32,
            spatial_compression_ratio: 8,
            temporal_compression_ratio: 4,
            scaling_factor: 0.476986,
            mid_block_add_attention: true,
        }
    }
}

/// Causal 3-D conv: replicate-pad then unpadded `conv3d`.
struct CausalConv3d {
    weight: CudaTensor, // [out, in, kt, kh, kw]
    bias: CudaTensor,
    pad_t: usize,
    pad_h: usize,
    pad_w: usize,
}

impl CausalConv3d {
    fn zeros(in_c: usize, out_c: usize, k: usize) -> Result<Self> {
        Ok(Self {
            weight: pinned(CudaTensor::zeros(&[out_c, in_c, k, k, k]))?,
            bias: pinned(CudaTensor::zeros(&[out_c]))?,
            pad_t: k.saturating_sub(1),
            pad_h: k / 2,
            pad_w: k / 2,
        })
    }

    fn load(map: &WeightMap, prefix: &str, in_c: usize, out_c: usize, k: usize) -> Result<Self> {
        Ok(Self {
            weight: pinned(weights::cuda_tensor_shaped(
                map,
                &weights::join_key(prefix, "conv.weight"),
                &[out_c, in_c, k, k, k],
            )?)?,
            bias: pinned(weights::cuda_tensor_shaped(
                map,
                &weights::join_key(prefix, "conv.bias"),
                &[out_c],
            )?)?,
            pad_t: k.saturating_sub(1),
            pad_h: k / 2,
            pad_w: k / 2,
        })
    }

    fn forward(&self, x: &CudaTensor, state: &mut DecodeState) -> Result<CudaTensor> {
        // Temporal causal pad: the cached tail of the previous chunk when
        // streaming, replicate-pad of frame 0 on the first pass (exactly
        // the unchunked semantics either way).
        let mut h = if self.pad_t > 0 {
            let slot = state.conv_slot();
            let prev = state.conv_slots[slot].take();
            let eff = match &prev {
                Some(p) => CudaTensor::cat(&[p, x], 2)?,
                None => x.pad(2, self.pad_t, 0, PadMode::Replicate)?,
            };
            let t = eff.dim(2)?;
            state.conv_slots[slot] = Some(eff.narrow(2, t - self.pad_t, self.pad_t)?);
            eff
        } else {
            x.clone()
        };
        if self.pad_w > 0 {
            h = h.pad(4, self.pad_w, self.pad_w, PadMode::Replicate)?;
        }
        if self.pad_h > 0 {
            h = h.pad(3, self.pad_h, self.pad_h, PadMode::Replicate)?;
        }
        h.conv3d(&self.weight, Some(&self.bias), [0, 0, 0], [1, 1, 1])
    }
}

struct Conv1x1 {
    weight: CudaTensor,
    bias: CudaTensor,
}

impl Conv1x1 {
    fn zeros(in_c: usize, out_c: usize) -> Result<Self> {
        Ok(Self {
            weight: pinned(CudaTensor::zeros(&[out_c, in_c, 1, 1, 1]))?,
            bias: pinned(CudaTensor::zeros(&[out_c]))?,
        })
    }

    fn load(map: &WeightMap, prefix: &str, in_c: usize, out_c: usize) -> Result<Self> {
        Ok(Self {
            weight: pinned(weights::cuda_tensor_shaped(
                map,
                &weights::join_key(prefix, "weight"),
                &[out_c, in_c, 1, 1, 1],
            )?)?,
            bias: pinned(weights::cuda_tensor_shaped(
                map,
                &weights::join_key(prefix, "bias"),
                &[out_c],
            )?)?,
        })
    }

    fn forward(&self, x: &CudaTensor) -> Result<CudaTensor> {
        x.conv3d(&self.weight, Some(&self.bias), [0, 0, 0], [1, 1, 1])
    }
}

struct GroupNormAffine {
    weight: CudaTensor,
    bias: CudaTensor,
    groups: usize,
    eps: f32,
}

impl GroupNormAffine {
    fn zeros(c: usize, groups: usize) -> Result<Self> {
        Ok(Self {
            weight: pinned(CudaTensor::ones(&[c]))?,
            bias: pinned(CudaTensor::zeros(&[c]))?,
            groups,
            eps: 1e-6,
        })
    }

    fn load(map: &WeightMap, prefix: &str, c: usize, groups: usize) -> Result<Self> {
        Ok(Self {
            weight: pinned(weights::cuda_tensor_shaped(
                map,
                &weights::join_key(prefix, "weight"),
                &[c],
            )?)?,
            bias: pinned(weights::cuda_tensor_shaped(
                map,
                &weights::join_key(prefix, "bias"),
                &[c],
            )?)?,
            groups,
            eps: 1e-6,
        })
    }

    fn forward(&self, x: &CudaTensor, silu: bool) -> Result<CudaTensor> {
        x.group_norm(self.groups, &self.weight, &self.bias, self.eps, silu)
    }
}

struct ResnetBlock {
    norm1: GroupNormAffine,
    conv1: CausalConv3d,
    norm2: GroupNormAffine,
    conv2: CausalConv3d,
    shortcut: Option<CausalConv3d>,
}

impl ResnetBlock {
    fn zeros(in_c: usize, out_c: usize, groups: usize) -> Result<Self> {
        Ok(Self {
            norm1: GroupNormAffine::zeros(in_c, groups.min(in_c).max(1))?,
            conv1: CausalConv3d::zeros(in_c, out_c, 3)?,
            norm2: GroupNormAffine::zeros(out_c, groups.min(out_c).max(1))?,
            conv2: CausalConv3d::zeros(out_c, out_c, 3)?,
            shortcut: if in_c != out_c {
                Some(CausalConv3d::zeros(in_c, out_c, 1)?)
            } else {
                None
            },
        })
    }

    fn load(
        map: &WeightMap,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        groups: usize,
    ) -> Result<Self> {
        let key = |n: &str| weights::join_key(prefix, n);
        Ok(Self {
            norm1: GroupNormAffine::load(map, &key("norm1"), in_c, groups.min(in_c).max(1))?,
            conv1: CausalConv3d::load(map, &key("conv1"), in_c, out_c, 3)?,
            norm2: GroupNormAffine::load(map, &key("norm2"), out_c, groups.min(out_c).max(1))?,
            conv2: CausalConv3d::load(map, &key("conv2"), out_c, out_c, 3)?,
            shortcut: if in_c != out_c {
                Some(CausalConv3d::load(
                    map,
                    &key("conv_shortcut"),
                    in_c,
                    out_c,
                    1,
                )?)
            } else {
                None
            },
        })
    }

    fn forward(&self, x: &CudaTensor, state: &mut DecodeState) -> Result<CudaTensor> {
        let mut h = self.norm1.forward(x, true)?;
        h = self.conv1.forward(&h, state)?;
        h = self.norm2.forward(&h, true)?;
        h = self.conv2.forward(&h, state)?;
        let residual = match &self.shortcut {
            Some(s) => s.forward(x, state)?,
            None => x.clone(),
        };
        h.add(&residual)
    }
}

/// Diffusers mid-block Attention (`_from_deprecated_attn_block`).
struct AttnBlock {
    group_norm: GroupNormAffine,
    to_q: nn::Linear,
    to_k: nn::Linear,
    to_v: nn::Linear,
    to_out: nn::Linear,
    channels: usize,
}

impl AttnBlock {
    fn zeros(c: usize, groups: usize) -> Result<Self> {
        let w = |rows: usize| -> Result<nn::Linear> {
            nn::Linear::from_tensors(
                CudaTensor::zeros(&[rows, c]),
                Some(CudaTensor::zeros(&[rows])),
            )
        };
        Ok(Self {
            group_norm: GroupNormAffine::zeros(c, groups.min(c).max(1))?,
            to_q: w(c)?,
            to_k: w(c)?,
            to_v: w(c)?,
            to_out: w(c)?,
            channels: c,
        })
    }

    fn load(map: &WeightMap, prefix: &str, c: usize, groups: usize) -> Result<Self> {
        let key = |n: &str| weights::join_key(prefix, n);
        Ok(Self {
            group_norm: GroupNormAffine::load(map, &key("group_norm"), c, groups.min(c).max(1))?,
            to_q: nn::Linear::load(map, &key("to_q"), c, c, true)?,
            to_k: nn::Linear::load(map, &key("to_k"), c, c, true)?,
            to_v: nn::Linear::load(map, &key("to_v"), c, c, true)?,
            to_out: nn::Linear::load(map, &key("to_out.0"), c, c, true)?,
            channels: c,
        })
    }

    fn forward(&self, x: &CudaTensor, state: &mut DecodeState) -> Result<CudaTensor> {
        let [b, c, t, h, w] = match x.shape[..] {
            [b, c, t, h, w] => [b, c, t, h, w],
            _ => return Err(msg("attn: want 5D")),
        };
        if c != self.channels {
            return Err(msg(format!("attn channels {c} vs {}", self.channels)));
        }
        let n_hw = h * w;
        let seq = t * n_hw;
        // [B,C,T,H,W] → [B, S, C]
        let flat = x.permute(&[0, 2, 3, 4, 1])?.reshape(vec![b, seq, c])?;
        let residual = flat.clone();
        // group_norm over channels: [B,C,S]
        let n = flat.permute(&[0, 2, 1])?;
        let n = self.group_norm.forward(&n, false)?;
        let n = n.permute(&[0, 2, 1])?;
        // Single head [B,1,S,C].
        let q = self.to_q.forward(&n)?.unsqueeze(1)?;
        let k = self.to_k.forward(&n)?.unsqueeze(1)?;
        let v = self.to_v.forward(&n)?.unsqueeze(1)?;
        // Frame-causal attention without a [S, S] mask: frame f's queries
        // attend the cached K/V history (previous chunks) plus this
        // chunk's frames 0..=f. The old materialized mask + composed
        // scores were seq^2 f32 each — 161 GB at Kandinsky 6 geometry
        // (seq = 31*60*108 = 200,880), the GKE decode OOM. Dense SDPA
        // chunks its score buffer, so peak scores stay bounded.
        let slot = state.attn_slot();
        let hist = state.attn_slots[slot].take();
        let mut outs = Vec::with_capacity(t);
        for f in 0..t {
            let qf = q.narrow(2, f * n_hw, n_hw)?;
            let (keys, vals) = if f + 1 == t && hist.is_none() {
                (k.clone(), v.clone())
            } else {
                let kp = k.narrow(2, 0, (f + 1) * n_hw)?;
                let vp = v.narrow(2, 0, (f + 1) * n_hw)?;
                match &hist {
                    Some((hk, hv)) => (
                        CudaTensor::cat(&[hk, &kp], 2)?,
                        CudaTensor::cat(&[hv, &vp], 2)?,
                    ),
                    None => (kp, vp),
                }
            };
            outs.push(sdpa(&qf, &keys, &vals, &Plan::dense(None))?);
        }
        state.attn_slots[slot] = Some(match hist {
            Some((hk, hv)) => (
                CudaTensor::cat(&[&hk, &k], 2)?,
                CudaTensor::cat(&[&hv, &v], 2)?,
            ),
            None => (k, v),
        });
        let attn = if outs.len() == 1 {
            outs.pop().expect("one frame")
        } else {
            let refs: Vec<&CudaTensor> = outs.iter().collect();
            CudaTensor::cat(&refs, 2)?
        };
        let out = attn.squeeze(1)?;
        let out = self.to_out.forward(&out)?.add(&residual)?;
        out.reshape(vec![b, t, h, w, c])?.permute(&[0, 4, 1, 2, 3])
    }
}

struct MidBlock {
    resnets: Vec<ResnetBlock>,
    attns: Vec<Option<AttnBlock>>,
}

impl MidBlock {
    fn zeros(c: usize, groups: usize, add_attn: bool) -> Result<Self> {
        Ok(Self {
            resnets: vec![
                ResnetBlock::zeros(c, c, groups)?,
                ResnetBlock::zeros(c, c, groups)?,
            ],
            attns: vec![if add_attn {
                Some(AttnBlock::zeros(c, groups)?)
            } else {
                None
            }],
        })
    }

    fn load(
        map: &WeightMap,
        prefix: &str,
        c: usize,
        groups: usize,
        add_attn: bool,
    ) -> Result<Self> {
        Ok(Self {
            resnets: vec![
                ResnetBlock::load(map, &format!("{prefix}.resnets.0"), c, c, groups)?,
                ResnetBlock::load(map, &format!("{prefix}.resnets.1"), c, c, groups)?,
            ],
            attns: vec![if add_attn {
                Some(AttnBlock::load(
                    map,
                    &format!("{prefix}.attentions.0"),
                    c,
                    groups,
                )?)
            } else {
                None
            }],
        })
    }

    fn forward(&self, x: &CudaTensor, state: &mut DecodeState) -> Result<CudaTensor> {
        let mut h = self.resnets[0].forward(x, state)?;
        for (attn, res) in self.attns.iter().zip(self.resnets.iter().skip(1)) {
            if let Some(a) = attn {
                h = a.forward(&h, state)?;
            }
            h = res.forward(&h, state)?;
        }
        Ok(h)
    }
}

/// Nearest upsample on `[B,C,T,H,W]` with integer factors `(ft,fh,fw)`,
/// as device repeats (no host roundtrip of the upsampled tensor).
fn upsample_nearest5d(x: &CudaTensor, ft: usize, fh: usize, fw: usize) -> Result<CudaTensor> {
    if x.rank() != 5 {
        return Err(msg("upsample_nearest5d: want 5D"));
    }
    let y = repeat_dim(x, 2, ft)?;
    let y = repeat_dim(&y, 3, fh)?;
    repeat_dim(&y, 4, fw)
}

struct Upsample {
    conv: CausalConv3d,
    scale_t: usize,
    scale_h: usize,
    scale_w: usize,
}

impl Upsample {
    fn zeros(c: usize, scale: (usize, usize, usize)) -> Result<Self> {
        Ok(Self {
            conv: CausalConv3d::zeros(c, c, 3)?,
            scale_t: scale.0,
            scale_h: scale.1,
            scale_w: scale.2,
        })
    }

    fn load(map: &WeightMap, prefix: &str, c: usize, scale: (usize, usize, usize)) -> Result<Self> {
        Ok(Self {
            conv: CausalConv3d::load(map, &weights::join_key(prefix, "conv"), c, c, 3)?,
            scale_t: scale.0,
            scale_h: scale.1,
            scale_w: scale.2,
        })
    }

    fn forward(&self, x: &CudaTensor, state: &mut DecodeState) -> Result<CudaTensor> {
        let t = match x.shape[..] {
            [_, _, t, _, _] => t,
            _ => return Err(msg("upsample: want 5D")),
        };
        // The clip's first frame is spatial-only upsampled (temporal
        // doubling starts from frame 1, giving 4n+1 frames); later
        // chunks double every frame they carry.
        let h = if state.first {
            let first = x.narrow(2, 0, 1)?;
            let first = upsample_nearest5d(&first, 1, self.scale_h, self.scale_w)?;
            if t > 1 {
                let rest = x.narrow(2, 1, t - 1)?;
                let rest = upsample_nearest5d(&rest, self.scale_t, self.scale_h, self.scale_w)?;
                CudaTensor::cat(&[&first, &rest], 2)?
            } else {
                first
            }
        } else {
            upsample_nearest5d(x, self.scale_t, self.scale_h, self.scale_w)?
        };
        self.conv.forward(&h, state)
    }
}

struct UpBlock {
    resnets: Vec<ResnetBlock>,
    upsample: Option<Upsample>,
}

impl UpBlock {
    fn zeros(
        in_c: usize,
        out_c: usize,
        num_layers: usize,
        groups: usize,
        scale: Option<(usize, usize, usize)>,
    ) -> Result<Self> {
        let mut resnets = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let ic = if i == 0 { in_c } else { out_c };
            resnets.push(ResnetBlock::zeros(ic, out_c, groups)?);
        }
        let upsample = match scale {
            Some(s) if s != (1, 1, 1) => Some(Upsample::zeros(out_c, s)?),
            _ => None,
        };
        Ok(Self { resnets, upsample })
    }

    fn load(
        map: &WeightMap,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        num_layers: usize,
        groups: usize,
        scale: Option<(usize, usize, usize)>,
    ) -> Result<Self> {
        let mut resnets = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let ic = if i == 0 { in_c } else { out_c };
            resnets.push(ResnetBlock::load(
                map,
                &format!("{prefix}.resnets.{i}"),
                ic,
                out_c,
                groups,
            )?);
        }
        let upsample = match scale {
            Some(s) if s != (1, 1, 1) => Some(Upsample::load(
                map,
                &format!("{prefix}.upsamplers.0"),
                out_c,
                s,
            )?),
            _ => None,
        };
        Ok(Self { resnets, upsample })
    }

    fn forward(&self, x: &CudaTensor, state: &mut DecodeState) -> Result<CudaTensor> {
        let mut h = x.clone();
        for r in &self.resnets {
            h = r.forward(&h, state)?;
        }
        if let Some(up) = &self.upsample {
            h = up.forward(&h, state)?;
        }
        Ok(h)
    }
}

/// Decoder half of `AutoencoderKLHunyuanVideo` (classic 16-ch).
pub struct HunyuanVideo16Vae {
    pub cfg: HunyuanVideo16VaeConfig,
    post_quant: Conv1x1,
    conv_in: CausalConv3d,
    mid: MidBlock,
    up_blocks: Vec<UpBlock>,
    norm_out: GroupNormAffine,
    conv_out: CausalConv3d,
    ready: bool,
}

impl HunyuanVideo16Vae {
    pub fn from_config(cfg: HunyuanVideo16VaeConfig) -> Self {
        Self {
            ready: false,
            post_quant: Conv1x1::zeros(1, 1).expect("placeholder"),
            conv_in: CausalConv3d::zeros(1, 1, 1).expect("placeholder"),
            mid: MidBlock::zeros(1, 1, false).expect("placeholder"),
            up_blocks: Vec::new(),
            norm_out: GroupNormAffine::zeros(1, 1).expect("placeholder"),
            conv_out: CausalConv3d::zeros(1, 1, 1).expect("placeholder"),
            cfg,
        }
    }

    /// Tiny decoder for host unit tests (full 8×/4× compression, small channels).
    pub fn zeros_tiny() -> Result<Self> {
        let cfg = HunyuanVideo16VaeConfig {
            out_channels: 3,
            latent_channels: 4,
            block_out_channels: [8, 8, 8, 8],
            layers_per_block: 1,
            norm_num_groups: 4,
            spatial_compression_ratio: 8,
            temporal_compression_ratio: 4,
            scaling_factor: 1.0,
            mid_block_add_attention: true,
        };
        Self::build(&cfg, None)
    }

    pub fn load(map: &WeightMap, cfg: HunyuanVideo16VaeConfig) -> Result<Self> {
        Self::build(&cfg, Some(map))
    }

    pub fn scaling_factor(&self) -> f32 {
        self.cfg.scaling_factor
    }

    fn build(cfg: &HunyuanVideo16VaeConfig, map: Option<&WeightMap>) -> Result<Self> {
        let dec: Vec<usize> = cfg.block_out_channels.iter().copied().rev().collect();
        let latent = cfg.latent_channels;
        let layers = cfg.layers_per_block + 1;
        let groups = cfg.norm_num_groups;
        let log_s = (cfg.spatial_compression_ratio as f64).log2() as usize;
        let log_t = (cfg.temporal_compression_ratio as f64).log2() as usize;
        let n_blocks = dec.len();

        let post_quant = match map {
            Some(m) => Conv1x1::load(m, "post_quant_conv", latent, latent)?,
            None => Conv1x1::zeros(latent, latent)?,
        };
        let conv_in = match map {
            Some(m) => CausalConv3d::load(m, "decoder.conv_in", latent, dec[0], 3)?,
            None => CausalConv3d::zeros(latent, dec[0], 3)?,
        };
        let mid = match map {
            Some(m) => MidBlock::load(
                m,
                "decoder.mid_block",
                dec[0],
                groups,
                cfg.mid_block_add_attention,
            )?,
            None => MidBlock::zeros(dec[0], groups, cfg.mid_block_add_attention)?,
        };

        let mut up_blocks = Vec::new();
        let mut prev = dec[0];
        for i in 0..n_blocks {
            let out_c = dec[i];
            let is_final = i + 1 == n_blocks;
            let add_spatial = i < log_s;
            let add_time = i >= n_blocks.saturating_sub(1 + log_t) && !is_final;
            let scale = if add_spatial || add_time {
                Some((
                    if add_time { 2 } else { 1 },
                    if add_spatial { 2 } else { 1 },
                    if add_spatial { 2 } else { 1 },
                ))
            } else {
                None
            };
            let block = match map {
                Some(m) => UpBlock::load(
                    m,
                    &format!("decoder.up_blocks.{i}"),
                    prev,
                    out_c,
                    layers,
                    groups,
                    scale,
                )?,
                None => UpBlock::zeros(prev, out_c, layers, groups, scale)?,
            };
            prev = out_c;
            up_blocks.push(block);
        }

        let last = *dec.last().unwrap();
        let (norm_out, conv_out) = match map {
            Some(m) => (
                GroupNormAffine::load(m, "decoder.conv_norm_out", last, groups.min(last).max(1))?,
                CausalConv3d::load(m, "decoder.conv_out", last, cfg.out_channels, 3)?,
            ),
            None => (
                GroupNormAffine::zeros(last, groups.min(last).max(1))?,
                CausalConv3d::zeros(last, cfg.out_channels, 3)?,
            ),
        };

        Ok(Self {
            cfg: cfg.clone(),
            post_quant,
            conv_in,
            mid,
            up_blocks,
            norm_out,
            conv_out,
            ready: true,
        })
    }

    /// `latents` `[B, C, T, H, W]` → RGB `[B, 3, Tf, Hf, Wf]`.
    ///
    /// Default is Diffusers' framewise temporal tiling (see the module
    /// doc) for clips over 4 latent frames whose tile peak stage fits
    /// [`TILE_PEAK_ELEMS_CAP`]. Setting `FASTVIDEO_VAE_CHUNK` in the
    /// environment selects streaming chunks of that many latent frames
    /// instead (lower memory, exact conv/attention history, per-chunk
    /// GroupNorm); clips of at most 4 latent frames decode in one
    /// pass, as upstream.
    pub fn decode(&self, latents: &CudaTensor) -> Result<CudaTensor> {
        let env_chunk_set = fastvideo_models::settings::is_set("FASTVIDEO_VAE_CHUNK");
        if !env_chunk_set {
            if let [b, _c, t, h, w] = latents.shape[..] {
                if self.tile_fits(b, t, h, w) {
                    return self.decode_tiled(latents);
                }
            }
        }
        self.decode_with(latents, None)
    }

    /// Whether the upstream temporal-tile layout applies to this clip
    /// and its peak stage (the widest full-resolution up-block output,
    /// `block_out_channels[1]` at 17 pixel frames per tile) fits the
    /// memory cap.
    fn tile_fits(&self, b: usize, t: usize, h: usize, w: usize) -> bool {
        if tile_plan(t, self.cfg.temporal_compression_ratio).is_none() {
            return false;
        }
        let peak_c = self
            .cfg
            .block_out_channels
            .get(1)
            .copied()
            .unwrap_or_else(|| *self.cfg.block_out_channels.first().unwrap_or(&0));
        let tile_pixel_frames = pixel_frames(
            TILE_SAMPLE_MIN_FRAMES / self.cfg.temporal_compression_ratio + 1,
            self.cfg.temporal_compression_ratio,
        );
        let peak_elems = (b * peak_c)
            .saturating_mul(tile_pixel_frames)
            .saturating_mul(h * self.cfg.spatial_compression_ratio)
            .saturating_mul(w * self.cfg.spatial_compression_ratio);
        peak_elems <= TILE_PEAK_ELEMS_CAP
    }

    /// Diffusers `_temporal_tiled_decode`: overlapping 5-latent-frame
    /// tiles at stride 3, each decoded with fresh state (per-tile
    /// GroupNorm, replicate causal padding, attention and first-frame
    /// upsample), later tiles' first pixel frame dropped, 4-frame
    /// `blend_t` against the previous tile, appends concatenated and
    /// trimmed to the 4n+1 output count. Spatial tiling
    /// (`enable_tiling`) is not reproduced; upstream leaves it off by
    /// default and the Kandinsky 6 pipeline never enables it.
    fn decode_tiled(&self, latents: &CudaTensor) -> Result<CudaTensor> {
        if !self.ready || self.up_blocks.is_empty() {
            return Err(msg(
                "HunyuanVideo-16 VAE: call load() or zeros_tiny() before decode",
            ));
        }
        let [_b, c, t, _h, _w] = match latents.shape[..] {
            [b, c, t, h, w] => [b, c, t, h, w],
            _ => {
                return Err(msg(format!(
                    "hunyuan16 vae: latents {:?} want [B,C,T,H,W]",
                    latents.shape
                )))
            }
        };
        if c != self.cfg.latent_channels {
            return Err(msg(format!(
                "hunyuan16 vae: channels {c} vs {}",
                self.cfg.latent_channels
            )));
        }
        let spans = tile_plan(t, self.cfg.temporal_compression_ratio)
            .ok_or_else(|| msg(format!("hunyuan16 vae: no tile plan for {t} latent frames")))?;
        crate::rt::log::info(format_args!(
            "hunyuan16 vae decode: latents {:?} temporal tiles={} \
             (Diffusers framewise default)",
            latents.shape,
            spans.len()
        ));
        let mut row = Vec::with_capacity(spans.len());
        for span in &spans {
            let mut state = DecodeState::default();
            state.begin_pass(true);
            let decoded =
                self.decode_pass(&latents.narrow(2, span.start, span.len)?, &mut state)?;
            let decoded = if span.start > 0 {
                decoded.narrow(2, 1, decoded.dim(2)? - 1)?
            } else {
                decoded
            };
            row.push(decoded);
        }
        let blend = TILE_SAMPLE_MIN_FRAMES - TILE_SAMPLE_STRIDE_FRAMES;
        let mut pieces = Vec::with_capacity(spans.len());
        for (i, (span, tile)) in spans.iter().zip(row.iter()).enumerate() {
            let tile = if i > 0 {
                blend_t(&row[i - 1], tile, blend)?
            } else {
                tile.clone()
            };
            pieces.push(tile.narrow(2, 0, span.append.min(tile.dim(2)?))?);
        }
        let refs: Vec<&CudaTensor> = pieces.iter().collect();
        let out = CudaTensor::cat(&refs, 2)?;
        out.narrow(2, 0, pixel_frames(t, self.cfg.temporal_compression_ratio))
    }

    /// [`Self::decode`] with the chunk size forced (`Some(n)` always
    /// chunks; tests).
    fn decode_with(&self, latents: &CudaTensor, force_chunk: Option<usize>) -> Result<CudaTensor> {
        if !self.ready || self.up_blocks.is_empty() {
            return Err(msg(
                "HunyuanVideo-16 VAE: call load() or zeros_tiny() before decode",
            ));
        }
        let [b, c, t, h, w] = match latents.shape[..] {
            [b, c, t, h, w] => [b, c, t, h, w],
            _ => {
                return Err(msg(format!(
                    "hunyuan16 vae: latents {:?} want [B,C,T,H,W]",
                    latents.shape
                )))
            }
        };
        if c != self.cfg.latent_channels {
            return Err(msg(format!(
                "hunyuan16 vae: channels {c} vs {}",
                self.cfg.latent_channels
            )));
        }
        let chunk = force_chunk
            .unwrap_or_else(|| crate::rt::envflag::usize_flag("FASTVIDEO_VAE_CHUNK", 2))
            .max(1);
        // Peak unchunked tensor estimate: the last up-block's channels
        // over the full output grid (the block before it is 2x that).
        let last_c = *self.cfg.block_out_channels.first().unwrap_or(&0);
        let peak_elems = (b * last_c)
            .saturating_mul(pixel_frames(t, self.cfg.temporal_compression_ratio))
            .saturating_mul(h * self.cfg.spatial_compression_ratio)
            .saturating_mul(w * self.cfg.spatial_compression_ratio);
        let chunked = t > 1 && (force_chunk.is_some() || peak_elems > 64 * 1024 * 1024);
        crate::rt::log::info(format_args!(
            "hunyuan16 vae decode: latents {:?} chunked={chunked} chunk={chunk} \
             (unchunked peak stage ~{:.2} GiB f32)",
            latents.shape,
            (2 * peak_elems * 4) as f64 / (1u64 << 30) as f64
        ));
        let mut state = DecodeState::default();
        if !chunked {
            state.begin_pass(true);
            return self.decode_pass(latents, &mut state);
        }
        let mut pieces = Vec::new();
        let mut i = 0usize;
        while i < t {
            let n = if i == 0 { 1 } else { chunk.min(t - i) };
            state.begin_pass(i == 0);
            pieces.push(self.decode_pass(&latents.narrow(2, i, n)?, &mut state)?);
            i += n;
        }
        let refs: Vec<&CudaTensor> = pieces.iter().collect();
        CudaTensor::cat(&refs, 2)
    }

    fn decode_pass(&self, latents: &CudaTensor, state: &mut DecodeState) -> Result<CudaTensor> {
        // Stage logs: a decode failure's log tail must name the stage
        // that stopped (the fe5741f GKE failure surfaced only as the
        // first mid-block sdpa line, with every later stage silent).
        crate::rt::log::info(format_args!(
            "hunyuan16 vae decode pass: latents {:?} first={}",
            latents.shape, state.first
        ));
        let mut hs = self.post_quant.forward(latents)?;
        hs = self.conv_in.forward(&hs, state)?;
        hs = self.mid.forward(&hs, state)?;
        crate::rt::log::info(format_args!(
            "hunyuan16 vae decode: mid done {:?}",
            hs.shape
        ));
        for (i, block) in self.up_blocks.iter().enumerate() {
            hs = block.forward(&hs, state)?;
            crate::rt::log::info(format_args!(
                "hunyuan16 vae decode: up_block {i} done {:?}",
                hs.shape
            ));
        }
        hs = self.norm_out.forward(&hs, true)?;
        let out = self.conv_out.forward(&hs, state)?;
        crate::rt::log::info(format_args!(
            "hunyuan16 vae decode pass done: {:?}",
            out.shape
        ));
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults() {
        let c = HunyuanVideo16VaeConfig::default_hunyuan();
        assert_eq!(c.latent_channels, 16);
        assert_eq!(c.spatial_compression_ratio, 8);
        assert_eq!(c.temporal_compression_ratio, 4);
    }

    #[test]
    fn frame_math() {
        assert_eq!(latent_frames(121, 4), 31);
        assert_eq!(pixel_frames(31, 4), 121);
        assert_eq!(latent_hw(512, 8), 64);
    }

    #[test]
    fn tiny_decode_shapes() {
        let vae = HunyuanVideo16Vae::zeros_tiny().unwrap();
        // T=2,H=1,W=1 → temporal×4 spatial×8 → T=5, H=8, W=8
        let lat = CudaTensor::zeros(&[1, 4, 2, 1, 1]);
        let out = vae.decode(&lat).unwrap();
        assert_eq!(out.shape, vec![1, 3, pixel_frames(2, 4), 8, 8]);
    }

    fn pattern(n: usize, seed: f32) -> Vec<f32> {
        (0..n).map(|i| ((i as f32 * seed).sin()) * 0.3).collect()
    }

    #[test]
    fn repeat_dim_is_nearest() {
        let x = CudaTensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![1, 1, 1, 2, 2]).unwrap();
        let y = upsample_nearest5d(&x, 2, 2, 3).unwrap();
        assert_eq!(y.shape, vec![1, 1, 2, 4, 6]);
        let frame = [
            1.0, 1.0, 1.0, 2.0, 2.0, 2.0, //
            1.0, 1.0, 1.0, 2.0, 2.0, 2.0, //
            3.0, 3.0, 3.0, 4.0, 4.0, 4.0, //
            3.0, 3.0, 3.0, 4.0, 4.0, 4.0,
        ];
        let want: Vec<f32> = frame.iter().chain(frame.iter()).copied().collect();
        assert_eq!(y.host_cow().unwrap().as_ref(), want.as_slice());
    }

    /// The causal-conv cache must make chunked passes bit-identical to
    /// the unchunked conv (including chunks shorter than the pad).
    #[test]
    fn causal_conv_cache_matches_unchunked() {
        let (cin, cout, t, h, w) = (3usize, 5usize, 6usize, 4usize, 4usize);
        let conv = CausalConv3d {
            weight: CudaTensor::from_vec(pattern(cout * cin * 27, 0.37), vec![cout, cin, 3, 3, 3])
                .unwrap(),
            bias: CudaTensor::from_vec(pattern(cout, 1.1), vec![cout]).unwrap(),
            pad_t: 2,
            pad_h: 1,
            pad_w: 1,
        };
        let x =
            CudaTensor::from_vec(pattern(cin * t * h * w, 0.53), vec![1, cin, t, h, w]).unwrap();
        let mut state = DecodeState::default();
        state.begin_pass(true);
        let whole = conv.forward(&x, &mut state).unwrap();

        let mut state = DecodeState::default();
        let mut pieces = Vec::new();
        let mut i = 0;
        for n in [1usize, 1, 2, 2] {
            state.begin_pass(i == 0);
            pieces.push(
                conv.forward(&x.narrow(2, i, n).unwrap(), &mut state)
                    .unwrap(),
            );
            i += n;
        }
        let refs: Vec<&CudaTensor> = pieces.iter().collect();
        let chunked = CudaTensor::cat(&refs, 2).unwrap();
        assert_eq!(chunked.shape, whole.shape);
        assert_eq!(
            chunked.host_cow().unwrap().as_ref(),
            whole.host_cow().unwrap().as_ref()
        );
    }

    /// Frame-causal attention (per-frame query slices, no [S,S] mask)
    /// must match the old masked-SDPA computation, and a second chunk
    /// must actually attend the cached history.
    #[test]
    fn attn_frame_causal_matches_masked_reference() {
        let c = 8usize;
        let lin = |seed: f32| {
            nn::Linear::from_tensors(
                CudaTensor::from_vec(pattern(c * c, seed), vec![c, c]).unwrap(),
                Some(CudaTensor::from_vec(pattern(c, seed + 1.0), vec![c]).unwrap()),
            )
            .unwrap()
        };
        let attn = AttnBlock {
            group_norm: GroupNormAffine::zeros(c, 2).unwrap(),
            to_q: lin(0.31),
            to_k: lin(0.47),
            to_v: lin(0.59),
            to_out: lin(0.71),
            channels: c,
        };
        let (t, h, w) = (3usize, 2usize, 3usize);
        let x = CudaTensor::from_vec(pattern(c * t * h * w, 0.83), vec![1, c, t, h, w]).unwrap();

        // Reference: the pre-fix masked SDPA over the whole sequence.
        let n_hw = h * w;
        let seq = t * n_hw;
        let flat = x
            .permute(&[0, 2, 3, 4, 1])
            .unwrap()
            .reshape(vec![1, seq, c])
            .unwrap();
        let residual = flat.clone();
        let n = flat.permute(&[0, 2, 1]).unwrap();
        let n = attn
            .group_norm
            .forward(&n, false)
            .unwrap()
            .permute(&[0, 2, 1])
            .unwrap();
        let q = attn.to_q.forward(&n).unwrap().unsqueeze(1).unwrap();
        let k = attn.to_k.forward(&n).unwrap().unsqueeze(1).unwrap();
        let v = attn.to_v.forward(&n).unwrap().unsqueeze(1).unwrap();
        let mut m = vec![f32::NEG_INFINITY; seq * seq];
        for i in 0..seq {
            for j in 0..(i / n_hw + 1) * n_hw {
                m[i * seq + j] = 0.0;
            }
        }
        let mask = CudaTensor::from_vec(m, vec![1, 1, seq, seq]).unwrap();
        let want = sdpa(&q, &k, &v, &Plan::masked(None, Some(&mask)))
            .unwrap()
            .squeeze(1)
            .unwrap();
        let want = attn
            .to_out
            .forward(&want)
            .unwrap()
            .add(&residual)
            .unwrap()
            .reshape(vec![1, t, h, w, c])
            .unwrap()
            .permute(&[0, 4, 1, 2, 3])
            .unwrap();

        let mut state = DecodeState::default();
        state.begin_pass(true);
        let got = attn.forward(&x, &mut state).unwrap();
        assert_eq!(got.shape, want.shape);
        for (g, wv) in got
            .host_cow()
            .unwrap()
            .iter()
            .zip(want.host_cow().unwrap().iter())
        {
            assert!((g - wv).abs() < 1e-5, "{g} vs {wv}");
        }

        // History: frame 3 alone with the cached history differs from
        // frame 3 alone with a fresh state (it attends frames 0..=3,
        // not just itself). GroupNorm is per pass in both, so the only
        // difference is the key set.
        let x3 = CudaTensor::from_vec(pattern(c * h * w, 1.97), vec![1, c, 1, h, w]).unwrap();
        state.begin_pass(false);
        let with_hist = attn.forward(&x3, &mut state).unwrap();
        let mut fresh = DecodeState::default();
        fresh.begin_pass(true);
        let without_hist = attn.forward(&x3, &mut fresh).unwrap();
        assert_ne!(
            with_hist.host_cow().unwrap().as_ref(),
            without_hist.host_cow().unwrap().as_ref()
        );
    }

    /// Forced chunking keeps the 4n+1 frame count at any chunk size.
    #[test]
    fn chunked_decode_keeps_frame_count() {
        let vae = HunyuanVideo16Vae::zeros_tiny().unwrap();
        let lat = CudaTensor::zeros(&[1, 4, 5, 2, 3]);
        for chunk in [1usize, 2, 3] {
            let out = vae.decode_with(&lat, Some(chunk)).unwrap();
            assert_eq!(
                out.shape,
                vec![1, 3, pixel_frames(5, 4), 16, 24],
                "chunk {chunk}"
            );
        }
    }

    /// Diffusers `_temporal_tiled_decode` layout: 5-latent-frame tiles
    /// at stride 3 once the clip exceeds 4 latent frames, appends
    /// 13 then 12, trailing 1-frame tile dropped, trim to 4n+1.
    #[test]
    fn tile_plan_matches_diffusers_framewise_decode() {
        assert_eq!(tile_plan(4, 4), None, "4 latent frames: single pass");
        let spans = tile_plan(31, 4).unwrap();
        let starts: Vec<usize> = spans.iter().map(|s| s.start).collect();
        assert_eq!(starts, vec![0, 3, 6, 9, 12, 15, 18, 21, 24, 27]);
        assert!(spans[..9].iter().all(|s| s.len == 5));
        assert_eq!(spans[9].len, 4, "last kept tile is latent 27..31");
        let appends: Vec<usize> = spans.iter().map(|s| s.append).collect();
        assert_eq!(appends, vec![13, 12, 12, 12, 12, 12, 12, 12, 12, 12]);
        assert_eq!(appends.iter().sum::<usize>(), pixel_frames(31, 4));
        // Boundary lengths: appends always cover the trimmed output.
        for t in 5..=40usize {
            let spans = tile_plan(t, 4).unwrap();
            let covered: usize = spans.iter().map(|s| s.append).sum();
            assert!(covered >= pixel_frames(t, 4), "t={t}");
            assert_eq!(spans[0].start, 0);
            assert!(spans.iter().all(|s| s.start + s.len <= t), "t={t}");
        }
    }

    /// `blend_t` weights: frame i of b's head takes a's tail frame at
    /// (1 - i/extent), b at i/extent; the rest of b is untouched.
    #[test]
    fn blend_t_weights_match_diffusers() {
        let a = CudaTensor::from_vec(vec![10.0, 20.0, 30.0, 40.0], vec![1, 1, 4, 1, 1]).unwrap();
        let b =
            CudaTensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![1, 1, 6, 1, 1]).unwrap();
        let out = blend_t(&a, &b, 4).unwrap();
        // i=0: 10*1+1*0; i=1: 20*.75+2*.25; i=2: 30*.5+3*.5;
        // i=3: 40*.25+4*.75; tail verbatim.
        assert_eq!(
            out.host_cow().unwrap().as_ref(),
            [10.0, 15.5, 16.5, 13.0, 5.0, 6.0].as_slice()
        );
    }

    /// GroupNorm statistics are over the whole pass tensor: the same
    /// frame normalized inside a 2-frame chunk vs alone gets different
    /// mean/var (the streaming-chunk deviation), and both match the
    /// hand-computed biased-variance formula with eps=1e-6.
    #[test]
    fn group_norm_stats_are_per_pass() {
        let gn = GroupNormAffine::zeros(2, 1).unwrap();
        // [1, 2, 2, 1, 1]: channel-major values.
        let x = CudaTensor::from_vec(vec![1.0, 3.0, 10.0, 14.0], vec![1, 2, 2, 1, 1]).unwrap();
        let whole = gn.forward(&x, false).unwrap();
        let mean = 7.0f64;
        let var = ((1.0 - mean).powi(2)
            + (3.0 - mean).powi(2)
            + (10.0 - mean).powi(2)
            + (14.0 - mean).powi(2))
            / 4.0;
        let inv = 1.0 / (var + 1e-6).sqrt();
        for (g, v) in whole
            .host_cow()
            .unwrap()
            .iter()
            .zip([1.0f64, 3.0, 10.0, 14.0])
        {
            assert!((f64::from(*g) - (v - mean) * inv).abs() < 1e-6);
        }
        // First latent frame alone: values [1, 10], mean 5.5.
        let first = gn.forward(&x.narrow(2, 0, 1).unwrap(), false).unwrap();
        let var1 = ((1.0 - 5.5f64).powi(2) + (10.0 - 5.5f64).powi(2)) / 2.0;
        let inv1 = 1.0 / (var1 + 1e-6).sqrt();
        assert!((f64::from(first.host_cow().unwrap()[0]) - (1.0 - 5.5) * inv1).abs() < 1e-6);
        assert_ne!(
            first.host_cow().unwrap()[0],
            whole.host_cow().unwrap()[0],
            "per-chunk stats must actually move the value"
        );
    }

    /// Tiny VAE with patterned (nonzero) weights, for decode-context
    /// comparisons the zero-weight fixture cannot distinguish.
    fn patterned_tiny() -> HunyuanVideo16Vae {
        let cfg = HunyuanVideo16VaeConfig {
            out_channels: 3,
            latent_channels: 4,
            block_out_channels: [8, 8, 8, 8],
            layers_per_block: 1,
            norm_num_groups: 4,
            spatial_compression_ratio: 8,
            temporal_compression_ratio: 4,
            scaling_factor: 1.0,
            mid_block_add_attention: true,
        };
        let mut entries: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut seed = 0.13f32;
        let mut push = |entries: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
                        key: String,
                        shape: Vec<usize>,
                        scale: f32,
                        base: f32| {
            seed += 0.071;
            let n: usize = shape.iter().product();
            let vals = (0..n)
                .map(|i| base + ((i as f32 * seed).sin()) * scale)
                .collect();
            entries.push((key, shape, vals));
        };
        let conv = |entries: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
                    push: &mut dyn FnMut(
            &mut Vec<(String, Vec<usize>, Vec<f32>)>,
            String,
            Vec<usize>,
            f32,
            f32,
        ),
                    prefix: &str,
                    in_c: usize,
                    out_c: usize,
                    k: usize| {
            push(
                entries,
                format!("{prefix}.conv.weight"),
                vec![out_c, in_c, k, k, k],
                0.03,
                0.0,
            );
            push(
                entries,
                format!("{prefix}.conv.bias"),
                vec![out_c],
                0.05,
                0.0,
            );
        };
        let norm = |entries: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
                    push: &mut dyn FnMut(
            &mut Vec<(String, Vec<usize>, Vec<f32>)>,
            String,
            Vec<usize>,
            f32,
            f32,
        ),
                    prefix: &str,
                    c: usize| {
            push(entries, format!("{prefix}.weight"), vec![c], 0.1, 1.0);
            push(entries, format!("{prefix}.bias"), vec![c], 0.05, 0.0);
        };
        let resnet = |entries: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
                      push: &mut dyn FnMut(
            &mut Vec<(String, Vec<usize>, Vec<f32>)>,
            String,
            Vec<usize>,
            f32,
            f32,
        ),
                      prefix: &str| {
            norm(entries, push, &format!("{prefix}.norm1"), 8);
            conv(entries, push, &format!("{prefix}.conv1"), 8, 8, 3);
            norm(entries, push, &format!("{prefix}.norm2"), 8);
            conv(entries, push, &format!("{prefix}.conv2"), 8, 8, 3);
        };
        push(
            &mut entries,
            "post_quant_conv.weight".into(),
            vec![4, 4, 1, 1, 1],
            0.2,
            0.0,
        );
        push(
            &mut entries,
            "post_quant_conv.bias".into(),
            vec![4],
            0.05,
            0.0,
        );
        conv(&mut entries, &mut push, "decoder.conv_in", 4, 8, 3);
        resnet(&mut entries, &mut push, "decoder.mid_block.resnets.0");
        norm(
            &mut entries,
            &mut push,
            "decoder.mid_block.attentions.0.group_norm",
            8,
        );
        for name in ["to_q", "to_k", "to_v", "to_out.0"] {
            push(
                &mut entries,
                format!("decoder.mid_block.attentions.0.{name}.weight"),
                vec![8, 8],
                0.1,
                0.0,
            );
            push(
                &mut entries,
                format!("decoder.mid_block.attentions.0.{name}.bias"),
                vec![8],
                0.05,
                0.0,
            );
        }
        resnet(&mut entries, &mut push, "decoder.mid_block.resnets.1");
        for block in 0..4 {
            for layer in 0..2 {
                resnet(
                    &mut entries,
                    &mut push,
                    &format!("decoder.up_blocks.{block}.resnets.{layer}"),
                );
            }
            if block < 3 {
                conv(
                    &mut entries,
                    &mut push,
                    &format!("decoder.up_blocks.{block}.upsamplers.0.conv"),
                    8,
                    8,
                    3,
                );
            }
        }
        norm(&mut entries, &mut push, "decoder.conv_norm_out", 8);
        conv(&mut entries, &mut push, "decoder.conv_out", 8, 3, 3);
        let map = WeightMap::from_f32_tensors(entries);
        HunyuanVideo16Vae::load(&map, cfg).unwrap()
    }

    fn max_diff(a: &CudaTensor, b: &CudaTensor) -> f32 {
        assert_eq!(a.shape, b.shape);
        a.host_cow()
            .unwrap()
            .iter()
            .zip(b.host_cow().unwrap().iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// Tiled decode is exactly the upstream composition (fresh tile
    /// passes, drop, blend, append, trim) and is a genuinely different
    /// decode context from both streaming chunk 2 (the phase-6 path)
    /// and a single full-clip pass: GroupNorm/attention/conv context
    /// all differ, so the three must not coincide on patterned weights.
    #[test]
    fn tiled_decode_matches_upstream_composition_and_differs_from_chunked() {
        let vae = patterned_tiny();
        let t = 9usize;
        let lat = CudaTensor::from_vec(pattern(4 * t * 2 * 2, 0.41), vec![1, 4, t, 2, 2]).unwrap();
        let tiled = vae.decode_tiled(&lat).unwrap();
        assert_eq!(tiled.shape, vec![1, 3, pixel_frames(t, 4), 16, 16]);

        // Manual upstream composition.
        let spans = tile_plan(t, 4).unwrap();
        let mut row = Vec::new();
        for span in &spans {
            let mut state = DecodeState::default();
            state.begin_pass(true);
            let decoded = vae
                .decode_pass(&lat.narrow(2, span.start, span.len).unwrap(), &mut state)
                .unwrap();
            row.push(if span.start > 0 {
                decoded.narrow(2, 1, decoded.dim(2).unwrap() - 1).unwrap()
            } else {
                decoded
            });
        }
        let mut pieces = Vec::new();
        for (i, (span, tile)) in spans.iter().zip(row.iter()).enumerate() {
            let tile = if i > 0 {
                blend_t(&row[i - 1], tile, 4).unwrap()
            } else {
                tile.clone()
            };
            pieces.push(
                tile.narrow(2, 0, span.append.min(tile.dim(2).unwrap()))
                    .unwrap(),
            );
        }
        let refs: Vec<&CudaTensor> = pieces.iter().collect();
        let manual = CudaTensor::cat(&refs, 2)
            .unwrap()
            .narrow(2, 0, pixel_frames(t, 4))
            .unwrap();
        assert_eq!(max_diff(&tiled, &manual), 0.0);

        let chunked = vae.decode_with(&lat, Some(2)).unwrap();
        assert!(
            max_diff(&tiled, &chunked) > 1e-4,
            "tile vs streaming chunk-2 contexts must differ"
        );
        let mut state = DecodeState::default();
        state.begin_pass(true);
        let single = vae.decode_pass(&lat, &mut state).unwrap();
        assert!(
            max_diff(&tiled, &single) > 1e-4,
            "tile vs full-clip contexts must differ"
        );
    }

    /// Tiled decode keeps the 4n+1 count across the tile boundary
    /// lengths, including the trailing-1-frame-tile case (t=7, 31).
    #[test]
    fn tiled_decode_keeps_frame_count() {
        let vae = HunyuanVideo16Vae::zeros_tiny().unwrap();
        for t in [5usize, 6, 7, 9, 31] {
            let lat = CudaTensor::zeros(&[1, 4, t, 1, 1]);
            let out = vae.decode_tiled(&lat).unwrap();
            assert_eq!(out.shape, vec![1, 3, pixel_frames(t, 4), 8, 8], "t={t}");
        }
    }
}
