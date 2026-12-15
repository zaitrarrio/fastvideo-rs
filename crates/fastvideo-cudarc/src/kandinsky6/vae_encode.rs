//! HunyuanVideo VAE encoder half (`AutoencoderKLHunyuanVideo.encode`)
//! for the I2VA reference frame. The decoder half is reused from
//! `kandinsky5::HunyuanVideo16Vae`; this module is the mirror the K5
//! port never needed: causal conv_in, four down blocks (2 resnets
//! each, causal stride conv downsamplers — spatial on blocks 0..2,
//! temporal on blocks 1..2 for the 8x/4x ratios), mid block with
//! causal-frame attention, norm/silu/conv_out to `2 * latent_channels`,
//! then `quant_conv` (1x1). The posterior is sampled
//! (`DiagonalGaussianDistribution.sample`, as Diffusers
//! `retrieve_latents` does) with the caller's RNG; logvar is clamped
//! to [-30, 20] exactly as upstream.
//!
//! Keys are the Diffusers `encoder.*` / `quant_conv.*` names in the
//! bundle's `vae/` safetensors (same file the decoder loads from).

use rand::Rng;
use rand_distr::{Distribution, StandardNormal};

use crate::kandinsky5::HunyuanVideo16VaeConfig;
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

/// Causal 3-D conv with optional stride: replicate-pad
/// (t: k-1 before, h/w: k/2 each side) then conv3d. The downsampler
/// is this with kernel 3 and stride (st, sh, sw); upstream passes
/// `padding=0` to the inner Conv3d and relies on the causal pad.
struct CausalConv3d {
    weight: CudaTensor,
    bias: CudaTensor,
    kernel: usize,
    stride: [usize; 3],
}

impl CausalConv3d {
    fn zeros(in_c: usize, out_c: usize, kernel: usize, stride: [usize; 3]) -> Result<Self> {
        Ok(Self {
            weight: pinned(CudaTensor::zeros(&[out_c, in_c, kernel, kernel, kernel]))?,
            bias: pinned(CudaTensor::zeros(&[out_c]))?,
            kernel,
            stride,
        })
    }

    fn load(
        map: &WeightMap,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        kernel: usize,
        stride: [usize; 3],
    ) -> Result<Self> {
        Ok(Self {
            weight: pinned(weights::cuda_tensor_shaped(
                map,
                &weights::join_key(prefix, "conv.weight"),
                &[out_c, in_c, kernel, kernel, kernel],
            )?)?,
            bias: pinned(weights::cuda_tensor_shaped(
                map,
                &weights::join_key(prefix, "conv.bias"),
                &[out_c],
            )?)?,
            kernel,
            stride,
        })
    }

    fn forward(&self, x: &CudaTensor) -> Result<CudaTensor> {
        let mut h = x.clone();
        let pad_hw = self.kernel / 2;
        if pad_hw > 0 {
            h = h.pad(4, pad_hw, pad_hw, PadMode::Replicate)?;
            h = h.pad(3, pad_hw, pad_hw, PadMode::Replicate)?;
        }
        if self.kernel > 1 {
            h = h.pad(2, self.kernel - 1, 0, PadMode::Replicate)?;
        }
        h.conv3d(&self.weight, Some(&self.bias), [0, 0, 0], self.stride)
    }
}

/// 1x1x1 conv (`quant_conv`, plain `nn.Conv3d` key layout).
struct Conv1x1 {
    weight: CudaTensor,
    bias: CudaTensor,
}

impl Conv1x1 {
    fn zeros(c: usize) -> Result<Self> {
        Ok(Self {
            weight: pinned(CudaTensor::zeros(&[c, c, 1, 1, 1]))?,
            bias: pinned(CudaTensor::zeros(&[c]))?,
        })
    }

    fn load(map: &WeightMap, prefix: &str, c: usize) -> Result<Self> {
        Ok(Self {
            weight: pinned(weights::cuda_tensor_shaped(
                map,
                &weights::join_key(prefix, "weight"),
                &[c, c, 1, 1, 1],
            )?)?,
            bias: pinned(weights::cuda_tensor_shaped(
                map,
                &weights::join_key(prefix, "bias"),
                &[c],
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
}

impl GroupNormAffine {
    fn zeros(c: usize, groups: usize) -> Result<Self> {
        Ok(Self {
            weight: pinned(CudaTensor::ones(&[c]))?,
            bias: pinned(CudaTensor::zeros(&[c]))?,
            groups,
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
        })
    }

    fn forward(&self, x: &CudaTensor, silu: bool) -> Result<CudaTensor> {
        x.group_norm(self.groups, &self.weight, &self.bias, 1e-6, silu)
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
            conv1: CausalConv3d::zeros(in_c, out_c, 3, [1, 1, 1])?,
            norm2: GroupNormAffine::zeros(out_c, groups.min(out_c).max(1))?,
            conv2: CausalConv3d::zeros(out_c, out_c, 3, [1, 1, 1])?,
            shortcut: if in_c != out_c {
                Some(CausalConv3d::zeros(in_c, out_c, 1, [1, 1, 1])?)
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
            conv1: CausalConv3d::load(map, &key("conv1"), in_c, out_c, 3, [1, 1, 1])?,
            norm2: GroupNormAffine::load(map, &key("norm2"), out_c, groups.min(out_c).max(1))?,
            conv2: CausalConv3d::load(map, &key("conv2"), out_c, out_c, 3, [1, 1, 1])?,
            shortcut: if in_c != out_c {
                Some(CausalConv3d::load(
                    map,
                    &key("conv_shortcut"),
                    in_c,
                    out_c,
                    1,
                    [1, 1, 1],
                )?)
            } else {
                None
            },
        })
    }

    fn forward(&self, x: &CudaTensor) -> Result<CudaTensor> {
        let mut h = self.norm1.forward(x, true)?;
        h = self.conv1.forward(&h)?;
        h = self.norm2.forward(&h, true)?;
        h = self.conv2.forward(&h)?;
        let residual = match &self.shortcut {
            Some(s) => s.forward(x)?,
            None => x.clone(),
        };
        h.add(&residual)
    }
}

/// Mid-block single-head attention with causal frame mask (same shape
/// as the decoder's, `attention_head_dim == channels`).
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

    fn forward(&self, x: &CudaTensor) -> Result<CudaTensor> {
        let [b, c, t, h, w] = match x.shape[..] {
            [b, c, t, h, w] => [b, c, t, h, w],
            _ => return Err(msg("k6 vae attn: want 5D")),
        };
        if c != self.channels {
            return Err(msg(format!(
                "k6 vae attn channels {c} vs {}",
                self.channels
            )));
        }
        let n_hw = h * w;
        let seq = t * n_hw;
        let flat = x.permute(&[0, 2, 3, 4, 1])?.reshape(vec![b, seq, c])?;
        let residual = flat.clone();
        let n = flat.permute(&[0, 2, 1])?;
        let n = self.group_norm.forward(&n, false)?.permute(&[0, 2, 1])?;
        let q = self.to_q.forward(&n)?.unsqueeze(1)?;
        let k = self.to_k.forward(&n)?.unsqueeze(1)?;
        let v = self.to_v.forward(&n)?.unsqueeze(1)?;
        let mask = causal_frame_mask(t, n_hw)?;
        let attn = sdpa(&q, &k, &v, &Plan::masked(None, Some(&mask)))?;
        let out = self.to_out.forward(&attn.squeeze(1)?)?.add(&residual)?;
        out.reshape(vec![b, t, h, w, c])?.permute(&[0, 4, 1, 2, 3])
    }
}

fn causal_frame_mask(n_frame: usize, n_hw: usize) -> Result<CudaTensor> {
    let seq = n_frame * n_hw;
    let mut m = vec![f32::NEG_INFINITY; seq * seq];
    for i in 0..seq {
        let end = (i / n_hw + 1) * n_hw;
        for j in 0..end {
            m[i * seq + j] = 0.0;
        }
    }
    CudaTensor::from_vec(m, vec![1, 1, seq, seq])?.to_device()
}

struct MidBlock {
    resnet0: ResnetBlock,
    attn: Option<AttnBlock>,
    resnet1: ResnetBlock,
}

impl MidBlock {
    fn zeros(c: usize, groups: usize, add_attn: bool) -> Result<Self> {
        Ok(Self {
            resnet0: ResnetBlock::zeros(c, c, groups)?,
            attn: if add_attn {
                Some(AttnBlock::zeros(c, groups)?)
            } else {
                None
            },
            resnet1: ResnetBlock::zeros(c, c, groups)?,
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
            resnet0: ResnetBlock::load(map, &format!("{prefix}.resnets.0"), c, c, groups)?,
            attn: if add_attn {
                Some(AttnBlock::load(
                    map,
                    &format!("{prefix}.attentions.0"),
                    c,
                    groups,
                )?)
            } else {
                None
            },
            resnet1: ResnetBlock::load(map, &format!("{prefix}.resnets.1"), c, c, groups)?,
        })
    }

    fn forward(&self, x: &CudaTensor) -> Result<CudaTensor> {
        let mut h = self.resnet0.forward(x)?;
        if let Some(a) = &self.attn {
            h = a.forward(&h)?;
        }
        self.resnet1.forward(&h)
    }
}

struct DownBlock {
    resnets: Vec<ResnetBlock>,
    downsample: Option<CausalConv3d>,
}

impl DownBlock {
    fn forward(&self, x: &CudaTensor) -> Result<CudaTensor> {
        let mut h = x.clone();
        for r in &self.resnets {
            h = r.forward(&h)?;
        }
        match &self.downsample {
            Some(d) => d.forward(&h),
            None => Ok(h),
        }
    }
}

/// Encoder half of `AutoencoderKLHunyuanVideo` (classic 16-ch).
pub struct HunyuanVideo16VaeEncoder {
    pub cfg: HunyuanVideo16VaeConfig,
    conv_in: CausalConv3d,
    down_blocks: Vec<DownBlock>,
    mid: MidBlock,
    norm_out: GroupNormAffine,
    conv_out: CausalConv3d,
    quant_conv: Conv1x1,
}

impl HunyuanVideo16VaeEncoder {
    pub fn load(map: &WeightMap, cfg: HunyuanVideo16VaeConfig) -> Result<Self> {
        Self::build(&cfg, Some(map))
    }

    /// Tiny encoder for host unit tests (full 8x/4x compression,
    /// small channels; mirrors the decoder's `zeros_tiny` config).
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

    fn build(cfg: &HunyuanVideo16VaeConfig, map: Option<&WeightMap>) -> Result<Self> {
        let blocks = cfg.block_out_channels;
        let groups = cfg.norm_num_groups;
        let log_s = (cfg.spatial_compression_ratio as f64).log2() as usize;
        let log_t = (cfg.temporal_compression_ratio as f64).log2() as usize;
        let n_blocks = blocks.len();

        let conv_in = match map {
            Some(m) => CausalConv3d::load(
                m,
                "encoder.conv_in",
                cfg.out_channels,
                blocks[0],
                3,
                [1, 1, 1],
            )?,
            None => CausalConv3d::zeros(cfg.out_channels, blocks[0], 3, [1, 1, 1])?,
        };
        let mut down_blocks = Vec::new();
        let mut prev = blocks[0];
        for i in 0..n_blocks {
            let out_c = blocks[i];
            let is_final = i + 1 == n_blocks;
            // temporal_compression_ratio == 4 schedule (upstream).
            let add_spatial = i < log_s;
            let add_time = i >= n_blocks.saturating_sub(1 + log_t) && !is_final;
            let stride = [
                if add_time { 2 } else { 1 },
                if add_spatial { 2 } else { 1 },
                if add_spatial { 2 } else { 1 },
            ];
            let mut resnets = Vec::new();
            for j in 0..cfg.layers_per_block {
                let in_c = if j == 0 { prev } else { out_c };
                let prefix = format!("encoder.down_blocks.{i}.resnets.{j}");
                resnets.push(match map {
                    Some(m) => ResnetBlock::load(m, &prefix, in_c, out_c, groups)?,
                    None => ResnetBlock::zeros(in_c, out_c, groups)?,
                });
            }
            let downsample = if add_spatial || add_time {
                let prefix = format!("encoder.down_blocks.{i}.downsamplers.0.conv");
                Some(match map {
                    Some(m) => CausalConv3d::load(m, &prefix, out_c, out_c, 3, stride)?,
                    None => CausalConv3d::zeros(out_c, out_c, 3, stride)?,
                })
            } else {
                None
            };
            down_blocks.push(DownBlock {
                resnets,
                downsample,
            });
            prev = out_c;
        }
        let last = *blocks.last().unwrap();
        let mid = match map {
            Some(m) => MidBlock::load(
                m,
                "encoder.mid_block",
                last,
                groups,
                cfg.mid_block_add_attention,
            )?,
            None => MidBlock::zeros(last, groups, cfg.mid_block_add_attention)?,
        };
        let (norm_out, conv_out, quant_conv) = match map {
            Some(m) => (
                GroupNormAffine::load(m, "encoder.conv_norm_out", last, groups.min(last).max(1))?,
                CausalConv3d::load(
                    m,
                    "encoder.conv_out",
                    last,
                    2 * cfg.latent_channels,
                    3,
                    [1, 1, 1],
                )?,
                Conv1x1::load(m, "quant_conv", 2 * cfg.latent_channels)?,
            ),
            None => (
                GroupNormAffine::zeros(last, groups.min(last).max(1))?,
                CausalConv3d::zeros(last, 2 * cfg.latent_channels, 3, [1, 1, 1])?,
                Conv1x1::zeros(2 * cfg.latent_channels)?,
            ),
        };
        Ok(Self {
            cfg: cfg.clone(),
            conv_in,
            down_blocks,
            mid,
            norm_out,
            conv_out,
            quant_conv,
        })
    }

    /// Raw posterior parameters `[B, 2*C, T', H', W']` (mean | logvar).
    pub fn encode_moments(&self, pixels: &CudaTensor) -> Result<CudaTensor> {
        let [_, c, _, _, _] = match pixels.shape[..] {
            [b, c, t, h, w] => [b, c, t, h, w],
            _ => {
                return Err(msg(format!(
                    "k6 vae encode: pixels {:?} want [B,3,T,H,W]",
                    pixels.shape
                )))
            }
        };
        if c != self.cfg.out_channels {
            return Err(msg(format!(
                "k6 vae encode: channels {c} vs {}",
                self.cfg.out_channels
            )));
        }
        let mut h = self.conv_in.forward(pixels)?;
        for block in &self.down_blocks {
            h = block.forward(&h)?;
        }
        h = self.mid.forward(&h)?;
        h = self.norm_out.forward(&h, true)?;
        h = self.conv_out.forward(&h)?;
        self.quant_conv.forward(&h)
    }

    /// Sampled latent `[B, C, T', H', W']` (unscaled; the pipeline
    /// applies `scaling_factor`, as upstream `encode_image` does).
    pub fn encode_sample<R: Rng>(&self, pixels: &CudaTensor, rng: &mut R) -> Result<CudaTensor> {
        let moments = self.encode_moments(pixels)?;
        let [b, two_c, t, h, w] = match moments.shape[..] {
            [b, c, t, h, w] => [b, c, t, h, w],
            _ => return Err(msg("k6 vae encode: moments shape")),
        };
        let c = self.cfg.latent_channels;
        if two_c != 2 * c {
            return Err(msg(format!(
                "k6 vae encode: moments channels {two_c} vs {}",
                2 * c
            )));
        }
        let host = moments.host_cow()?;
        let plane = t * h * w;
        let mut out = vec![0f32; b * c * plane];
        for bi in 0..b {
            for ci in 0..c {
                let mean_off = (bi * two_c + ci) * plane;
                let logvar_off = (bi * two_c + c + ci) * plane;
                let dst = (bi * c + ci) * plane;
                for i in 0..plane {
                    let logvar = host[logvar_off + i].clamp(-30.0, 20.0);
                    let std = (0.5 * logvar).exp();
                    let z: f32 = StandardNormal.sample(rng);
                    out[dst + i] = host[mean_off + i] + std * z;
                }
            }
        }
        CudaTensor::from_vec(out, vec![b, c, t, h, w])?.to_device()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn tiny_encode_shapes() {
        let enc = HunyuanVideo16VaeEncoder::zeros_tiny().unwrap();
        // Single frame 64x64 -> latent 1 frame, 8x8, 4ch (8x spatial;
        // temporal downsamplers keep T=1 via the causal pad).
        let px = CudaTensor::zeros(&[1, 3, 1, 64, 64]);
        let moments = enc.encode_moments(&px).unwrap();
        assert_eq!(moments.shape, vec![1, 8, 1, 8, 8]);
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let z = enc.encode_sample(&px, &mut rng).unwrap();
        assert_eq!(z.shape, vec![1, 4, 1, 8, 8]);
        // 5 frames -> 2 latent frames (4x temporal, causal).
        let px5 = CudaTensor::zeros(&[1, 3, 5, 64, 64]);
        let z5 = enc.encode_sample(&px5, &mut rng).unwrap();
        assert_eq!(z5.shape, vec![1, 4, 2, 8, 8]);
    }
}
