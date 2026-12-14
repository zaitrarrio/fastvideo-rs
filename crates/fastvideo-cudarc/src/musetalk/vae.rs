//! SD-VAE-ft-mse (`AutoencoderKL`, diffusers 0.30.2) encode + decode.
//!
//! Config: block_out [128, 256, 512, 512], layers_per_block 2 (decoder
//! up blocks have 3), GN32, SiLU, latent 4, scaling factor 0.18215.
//! Encoder downsamples use diffusers `Downsample2D(padding=0)`:
//! asymmetric `(0,1,0,1)` pad + stride-2 conv (layers.rs). Decoder
//! upsamples are nearest x2 + 3x3 conv. Mid blocks are
//! ResNet -> single-head spatial attention -> ResNet.
//!
//! **Deviation (documented, deliberate):** upstream inference encodes with
//! `latent_dist.sample()` (stochastic); this port uses the distribution
//! **mode** (mean), as upstream's own training/eval helper does, for
//! determinism and parity fixtures. Keys verbatim: `encoder.*`,
//! `decoder.*`, `quant_conv.*`, `post_quant_conv.*`.

use super::layers::{msg, Conv2d, GroupNorm, ResnetBlock2d, SpatialAttention};
use crate::rt::tensor::{CudaTensor, Result};
use crate::rt::weights::WeightMap;

pub const SCALING_FACTOR: f32 = 0.18215;
const CHANS: [usize; 4] = [128, 256, 512, 512];
const GROUPS: usize = 32;
const EPS: f32 = 1e-6; // VAE ResnetBlock2D resnet_eps

struct MidBlock {
    res0: ResnetBlock2d,
    attn: SpatialAttention,
    res1: ResnetBlock2d,
}

impl MidBlock {
    fn load(map: &WeightMap, prefix: &str, channels: usize) -> Result<Self> {
        Ok(Self {
            res0: ResnetBlock2d::load(
                map,
                &format!("{prefix}.resnets.0"),
                channels,
                channels,
                GROUPS,
                EPS,
                None,
            )?,
            attn: SpatialAttention::load(map, &format!("{prefix}.attentions.0"), channels)?,
            res1: ResnetBlock2d::load(
                map,
                &format!("{prefix}.resnets.1"),
                channels,
                channels,
                GROUPS,
                EPS,
                None,
            )?,
        })
    }

    fn forward(&self, xs: &CudaTensor) -> Result<CudaTensor> {
        let x = self.res0.forward(xs, None)?;
        let x = self.attn.forward(&x)?;
        self.res1.forward(&x, None)
    }
}

struct DownBlock {
    resnets: Vec<ResnetBlock2d>,
    downsample: Option<Conv2d>,
}

struct UpBlock {
    resnets: Vec<ResnetBlock2d>,
    upsample: Option<Conv2d>,
}

pub struct SdVae {
    // encoder
    enc_conv_in: Conv2d,
    enc_downs: Vec<DownBlock>,
    enc_mid: MidBlock,
    enc_norm_out: GroupNorm,
    enc_conv_out: Conv2d,
    quant_conv: Conv2d,
    // decoder
    post_quant_conv: Conv2d,
    dec_conv_in: Conv2d,
    dec_mid: MidBlock,
    dec_ups: Vec<UpBlock>,
    dec_norm_out: GroupNorm,
    dec_conv_out: Conv2d,
}

impl SdVae {
    pub fn load(map: &WeightMap) -> Result<Self> {
        if !map.contains("encoder.conv_in.weight") || !map.contains("decoder.conv_in.weight") {
            return Err(msg(
                "MuseTalk vae: encoder.conv_in.weight / decoder.conv_in.weight missing",
            ));
        }
        let mut enc_downs = Vec::with_capacity(4);
        let mut prev = CHANS[0];
        for (i, &ch) in CHANS.iter().enumerate() {
            let mut resnets = Vec::with_capacity(2);
            let mut cur = prev;
            for j in 0..2 {
                resnets.push(ResnetBlock2d::load(
                    map,
                    &format!("encoder.down_blocks.{i}.resnets.{j}"),
                    cur,
                    ch,
                    GROUPS,
                    EPS,
                    None,
                )?);
                cur = ch;
            }
            let downsample = if i + 1 < CHANS.len() {
                Some(Conv2d::load(
                    map,
                    &format!("encoder.down_blocks.{i}.downsamplers.0.conv"),
                    ch,
                    ch,
                    3,
                    2,
                    0, // padding=0 => asymmetric pad in forward_vae_downsample
                    true,
                )?)
            } else {
                None
            };
            enc_downs.push(DownBlock {
                resnets,
                downsample,
            });
            prev = ch;
        }
        let reversed: Vec<usize> = CHANS.iter().rev().copied().collect();
        let mut dec_ups = Vec::with_capacity(4);
        let mut prev = reversed[0];
        for (i, &ch) in reversed.iter().enumerate() {
            let mut resnets = Vec::with_capacity(3);
            let mut cur = prev;
            for j in 0..3 {
                resnets.push(ResnetBlock2d::load(
                    map,
                    &format!("decoder.up_blocks.{i}.resnets.{j}"),
                    cur,
                    ch,
                    GROUPS,
                    EPS,
                    None,
                )?);
                cur = ch;
            }
            let upsample = if i + 1 < reversed.len() {
                Some(Conv2d::load(
                    map,
                    &format!("decoder.up_blocks.{i}.upsamplers.0.conv"),
                    ch,
                    ch,
                    3,
                    1,
                    1,
                    true,
                )?)
            } else {
                None
            };
            dec_ups.push(UpBlock { resnets, upsample });
            prev = ch;
        }
        Ok(Self {
            enc_conv_in: Conv2d::load(map, "encoder.conv_in", 3, CHANS[0], 3, 1, 1, true)?,
            enc_downs,
            enc_mid: MidBlock::load(map, "encoder.mid_block", CHANS[3])?,
            enc_norm_out: GroupNorm::load(map, "encoder.conv_norm_out", CHANS[3], GROUPS, EPS)?,
            enc_conv_out: Conv2d::load(map, "encoder.conv_out", CHANS[3], 8, 3, 1, 1, true)?,
            quant_conv: Conv2d::load(map, "quant_conv", 8, 8, 1, 1, 0, true)?,
            post_quant_conv: Conv2d::load(map, "post_quant_conv", 4, 4, 1, 1, 0, true)?,
            dec_conv_in: Conv2d::load(map, "decoder.conv_in", 4, CHANS[3], 3, 1, 1, true)?,
            dec_mid: MidBlock::load(map, "decoder.mid_block", CHANS[3])?,
            dec_ups,
            dec_norm_out: GroupNorm::load(map, "decoder.conv_norm_out", CHANS[0], GROUPS, EPS)?,
            dec_conv_out: Conv2d::load(map, "decoder.conv_out", CHANS[0], 3, 3, 1, 1, true)?,
        })
    }

    /// `[B, 3, 256, 256]` in `[-1, 1]` -> scaled latent mode
    /// `[B, 4, 32, 32]` (`0.18215 * mean`; see module deviation note).
    pub fn encode_mode(&self, xs: &CudaTensor) -> Result<CudaTensor> {
        let [_, c, h, w] = xs.shape[..] else {
            return Err(msg(format!("vae encode {:?}", xs.shape)));
        };
        if c != 3 || h % 8 != 0 || w % 8 != 0 {
            return Err(msg(format!(
                "vae encode wants [B,3,H,W] with H,W divisible by 8, got {:?}",
                xs.shape
            )));
        }
        let mut x = self.enc_conv_in.forward(xs)?;
        for block in &self.enc_downs {
            for res in &block.resnets {
                x = res.forward(&x, None)?;
            }
            if let Some(down) = &block.downsample {
                x = down.forward_vae_downsample(&x)?;
            }
        }
        x = self.enc_mid.forward(&x)?;
        x = self.enc_norm_out.forward(&x, true)?;
        x = self.enc_conv_out.forward(&x)?;
        let moments = self.quant_conv.forward(&x)?; // [B, 8, H/8, W/8] mean||logvar
        let mean = moments.narrow(1, 0, 4)?;
        Ok(mean.mul_scalar(SCALING_FACTOR))
    }

    /// Scaled latent `[B, 4, 32, 32]` -> `[B, 3, 256, 256]` raw decoder
    /// output (caller maps `(x/2 + 0.5).clamp(0,1) * 255`, as upstream).
    pub fn decode(&self, latents: &CudaTensor) -> Result<CudaTensor> {
        let [_, c, _, _] = latents.shape[..] else {
            return Err(msg(format!("vae decode {:?}", latents.shape)));
        };
        if c != 4 {
            return Err(msg(format!(
                "vae decode wants 4 channels, got {:?}",
                latents.shape
            )));
        }
        let x = latents.mul_scalar(1.0 / SCALING_FACTOR);
        let mut x = self.post_quant_conv.forward(&x)?;
        x = self.dec_conv_in.forward(&x)?;
        x = self.dec_mid.forward(&x)?;
        for block in &self.dec_ups {
            for res in &block.resnets {
                x = res.forward(&x, None)?;
            }
            if let Some(up) = &block.upsample {
                let (h, w) = (x.shape[2], x.shape[3]);
                x = up.forward(&x.upsample_nearest2d(h * 2, w * 2)?)?;
            }
        }
        x = self.dec_norm_out.forward(&x, true)?;
        self.dec_conv_out.forward(&x)
    }
}
