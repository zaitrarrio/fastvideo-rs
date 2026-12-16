//! MuseTalk UNet: diffusers `UNet2DConditionModel` as configured by
//! `musetalkV15/musetalk.json`, single step at t=0.
//!
//! in 8 / out 4, block_out [320, 640, 1280, 1280], layers_per_block 2,
//! down [CrossAttn x3, Down], up [Up, CrossAttn x3], cross_attention_dim
//! 384 (the audio tokens), attention_head_dim 8 with num_attention_heads
//! unset => **8 heads at every level** (diffusers default; head_dim
//! 40/80/160/160), transformer_layers_per_block 1, use_linear_projection
//! false (1x1 conv proj_in/out), only_cross_attention false (self-attn +
//! cross-attn), norm GN32 eps 1e-5, downsample_padding 1 (symmetric —
//! unlike the VAE encoder), flip_sin_to_cos, freq_shift 0.
//!
//! Audio enters only through the 16 BasicTransformerBlocks' cross-
//! attention (attn2 K/V project 384 -> dim). There is no scheduler, no
//! CFG: the output is the predicted clean latent directly.

use super::audio::AUDIO_DIM;
use super::layers::{attention, linear, msg, Conv2d, GroupNorm, LayerNorm, ResnetBlock2d};
use crate::rt::nn::Linear;
use crate::rt::tensor::{CudaTensor, Result};
use crate::rt::weights::WeightMap;

const CHANS: [usize; 4] = [320, 640, 1280, 1280];
const HEADS: usize = 8;
const GROUPS: usize = 32;
const EPS: f32 = 1e-5;
const TEMB_DIM: usize = 1280; // 320 * 4

/// diffusers `Attention` (attn1 self / attn2 cross): to_q/k/v are
/// bias-free, to_out.0 biased (bias=false in musetalk.json; verified
/// against the checkpoint keys on the first fetch, 2026-12-13).
/// K/V input dim is `cross_dim` (dim for self, 384 for cross).
struct Attention {
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
}

impl Attention {
    fn load(map: &WeightMap, prefix: &str, dim: usize, cross_dim: usize) -> Result<Self> {
        Ok(Self {
            to_q: linear(map, &format!("{prefix}.to_q"), dim, dim, false)?,
            to_k: linear(map, &format!("{prefix}.to_k"), cross_dim, dim, false)?,
            to_v: linear(map, &format!("{prefix}.to_v"), cross_dim, dim, false)?,
            to_out: linear(map, &format!("{prefix}.to_out.0"), dim, dim, true)?,
        })
    }

    fn forward(&self, xs: &CudaTensor, context: &CudaTensor) -> Result<CudaTensor> {
        let q = self.to_q.forward(xs)?;
        let k = self.to_k.forward(context)?;
        let v = self.to_v.forward(context)?;
        let o = attention(&q, &k, &v, HEADS)?;
        self.to_out.forward(&o)
    }
}

/// diffusers `BasicTransformerBlock`: pre-LN self-attn, pre-LN cross-attn
/// (audio context), pre-LN GEGLU FF (dim -> 8*dim proj, exact-GELU gated
/// halves -> 4*dim -> dim; activation_fn "geglu", not the approximate one).
struct BasicTransformerBlock {
    norm1: LayerNorm,
    attn1: Attention,
    norm2: LayerNorm,
    attn2: Attention,
    norm3: LayerNorm,
    ff_proj: Linear, // ff.net.0.proj
    ff_out: Linear,  // ff.net.2
    dim: usize,
}

impl BasicTransformerBlock {
    fn load(map: &WeightMap, prefix: &str, dim: usize) -> Result<Self> {
        Ok(Self {
            norm1: LayerNorm::load(map, &format!("{prefix}.norm1"), dim, 1e-5)?,
            attn1: Attention::load(map, &format!("{prefix}.attn1"), dim, dim)?,
            norm2: LayerNorm::load(map, &format!("{prefix}.norm2"), dim, 1e-5)?,
            attn2: Attention::load(map, &format!("{prefix}.attn2"), dim, AUDIO_DIM)?,
            norm3: LayerNorm::load(map, &format!("{prefix}.norm3"), dim, 1e-5)?,
            ff_proj: linear(map, &format!("{prefix}.ff.net.0.proj"), dim, 8 * dim, true)?,
            ff_out: linear(map, &format!("{prefix}.ff.net.2"), 4 * dim, dim, true)?,
            dim,
        })
    }

    fn forward(&self, xs: &CudaTensor, context: &CudaTensor) -> Result<CudaTensor> {
        let h = self.norm1.forward(xs)?;
        let xs = xs.add(&self.attn1.forward(&h, &h)?)?;
        let h = self.norm2.forward(&xs)?;
        let xs = xs.add(&self.attn2.forward(&h, context)?)?;
        let h = self.norm3.forward(&xs)?;
        let h = self.ff_proj.forward(&h)?;
        // GEGLU: chunk last dim into (value, gate) halves in diffusers'
        // order: hidden, gate = chunk(2); gelu(gate) * hidden.
        // diffusers GEGLU.forward: `hidden_states, gate = proj.chunk(2)`,
        // returns `hidden_states * gelu(gate)`. First half is the value.
        let value = h.narrow(2, 0, 4 * self.dim)?;
        let gate = h.narrow(2, 4 * self.dim, 4 * self.dim)?.gelu_erf();
        let h = self.ff_out.forward(&value.mul(&gate)?)?;
        xs.add(&h)
    }
}

/// diffusers `Transformer2DModel` (one BasicTransformerBlock):
/// GN(32, eps 1e-6) -> proj_in 1x1 conv -> sequence -> block -> proj_out
/// 1x1 conv -> residual.
struct Transformer2d {
    norm: GroupNorm,
    proj_in: Conv2d,
    block: BasicTransformerBlock,
    proj_out: Conv2d,
}

impl Transformer2d {
    fn load(map: &WeightMap, prefix: &str, dim: usize) -> Result<Self> {
        Ok(Self {
            norm: GroupNorm::load(map, &format!("{prefix}.norm"), dim, GROUPS, 1e-6)?,
            proj_in: Conv2d::load(map, &format!("{prefix}.proj_in"), dim, dim, 1, 1, 0, true)?,
            block: BasicTransformerBlock::load(
                map,
                &format!("{prefix}.transformer_blocks.0"),
                dim,
            )?,
            proj_out: Conv2d::load(map, &format!("{prefix}.proj_out"), dim, dim, 1, 1, 0, true)?,
        })
    }

    fn forward(&self, xs: &CudaTensor, context: &CudaTensor) -> Result<CudaTensor> {
        let [b, c, h, w] = xs.shape[..] else {
            return Err(msg(format!("transformer2d {:?}", xs.shape)));
        };
        let x = self.norm.forward(xs, false)?;
        let x = self.proj_in.forward(&x)?;
        let seq = x.reshape(vec![b, c, h * w])?.transpose(1, 2)?;
        let seq = self.block.forward(&seq, context)?;
        let x = seq.transpose(1, 2)?.reshape(vec![b, c, h, w])?;
        let x = self.proj_out.forward(&x)?;
        xs.add(&x)
    }
}

struct DownBlock {
    resnets: Vec<ResnetBlock2d>,
    attns: Vec<Option<Transformer2d>>,
    downsample: Option<Conv2d>,
}

struct UpBlock {
    resnets: Vec<ResnetBlock2d>,
    attns: Vec<Option<Transformer2d>>,
    upsample: Option<Conv2d>,
}

pub struct MuseTalkUnet {
    conv_in: Conv2d,
    /// Timestep embedding at t=0 after the MLP, host `[1280]`.
    temb: Vec<f32>,
    downs: Vec<DownBlock>,
    mid_res0: ResnetBlock2d,
    mid_attn: Transformer2d,
    mid_res1: ResnetBlock2d,
    ups: Vec<UpBlock>,
    conv_norm_out: GroupNorm,
    conv_out: Conv2d,
}

/// diffusers `get_timestep_embedding(t=0, dim=320, flip_sin_to_cos=True,
/// freq_shift=0)` then `time_embedding` MLP (Linear, SiLU, Linear).
/// At t=0 the embedding is [cos(0).., sin(0)..] = [1; 160] ++ [0; 160];
/// computed through the general formula anyway so the fold is auditable.
fn timestep_embedding_t0(map: &WeightMap) -> Result<Vec<f32>> {
    let dim = CHANS[0];
    let half = dim / 2;
    let mut emb = vec![0.0f32; dim];
    for i in 0..half {
        let freq = (-(10000f64.ln()) * i as f64 / half as f64).exp();
        let arg = 0.0f64 * freq;
        emb[i] = arg.cos() as f32; // flip_sin_to_cos: cos half first
        emb[half + i] = arg.sin() as f32;
    }
    let l1 = linear(map, "time_embedding.linear_1", dim, TEMB_DIM, true)?;
    let l2 = linear(map, "time_embedding.linear_2", TEMB_DIM, TEMB_DIM, true)?;
    let x = CudaTensor::from_vec(emb, vec![1, dim])?;
    let y = l2.forward(&l1.forward(&x)?.silu())?;
    Ok(y.host_cow()?.into_owned())
}

impl MuseTalkUnet {
    pub fn load(map: &WeightMap) -> Result<Self> {
        if !map.contains("conv_in.weight") {
            return Err(msg("MuseTalk unet: conv_in.weight missing"));
        }
        // Cross-attention placement: down 0-2, mid, up 1-3 (SPEC table).
        let down_cross = [true, true, true, false];
        let up_cross = [false, true, true, true];
        let mut downs = Vec::with_capacity(4);
        // Skip-channel stack, simulated exactly as forward pushes it:
        // conv_in output, then each down resnet output and downsample.
        let mut skips: Vec<usize> = vec![CHANS[0]];
        let mut prev = CHANS[0];
        for (i, &ch) in CHANS.iter().enumerate() {
            let mut resnets = Vec::with_capacity(2);
            let mut attns = Vec::with_capacity(2);
            let mut cur = prev;
            for j in 0..2 {
                resnets.push(ResnetBlock2d::load(
                    map,
                    &format!("down_blocks.{i}.resnets.{j}"),
                    cur,
                    ch,
                    GROUPS,
                    EPS,
                    Some(TEMB_DIM),
                )?);
                attns.push(if down_cross[i] {
                    Some(Transformer2d::load(
                        map,
                        &format!("down_blocks.{i}.attentions.{j}"),
                        ch,
                    )?)
                } else {
                    None
                });
                cur = ch;
                skips.push(ch);
            }
            let downsample = if i + 1 < CHANS.len() {
                skips.push(ch);
                Some(Conv2d::load(
                    map,
                    &format!("down_blocks.{i}.downsamplers.0.conv"),
                    ch,
                    ch,
                    3,
                    2,
                    1, // downsample_padding=1, symmetric
                    true,
                )?)
            } else {
                None
            };
            downs.push(DownBlock {
                resnets,
                attns,
                downsample,
            });
            prev = ch;
        }
        let reversed: Vec<usize> = CHANS.iter().rev().copied().collect();
        let mut ups = Vec::with_capacity(4);
        let mut prev = reversed[0];
        for (i, &ch) in reversed.iter().enumerate() {
            let mut resnets = Vec::with_capacity(3);
            let mut attns = Vec::with_capacity(3);
            for j in 0..3 {
                let skip_ch = skips
                    .pop()
                    .ok_or_else(|| msg("unet skip stack underflow"))?;
                resnets.push(ResnetBlock2d::load(
                    map,
                    &format!("up_blocks.{i}.resnets.{j}"),
                    prev + skip_ch,
                    ch,
                    GROUPS,
                    EPS,
                    Some(TEMB_DIM),
                )?);
                attns.push(if up_cross[i] {
                    Some(Transformer2d::load(
                        map,
                        &format!("up_blocks.{i}.attentions.{j}"),
                        ch,
                    )?)
                } else {
                    None
                });
                prev = ch;
            }
            let upsample = if i + 1 < reversed.len() {
                Some(Conv2d::load(
                    map,
                    &format!("up_blocks.{i}.upsamplers.0.conv"),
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
            ups.push(UpBlock {
                resnets,
                attns,
                upsample,
            });
        }
        if !skips.is_empty() {
            return Err(msg(format!("unet skip stack leftover {skips:?}")));
        }
        Ok(Self {
            conv_in: Conv2d::load(map, "conv_in", 8, CHANS[0], 3, 1, 1, true)?,
            temb: timestep_embedding_t0(map)?,
            downs,
            mid_res0: ResnetBlock2d::load(
                map,
                "mid_block.resnets.0",
                CHANS[3],
                CHANS[3],
                GROUPS,
                EPS,
                Some(TEMB_DIM),
            )?,
            mid_attn: Transformer2d::load(map, "mid_block.attentions.0", CHANS[3])?,
            mid_res1: ResnetBlock2d::load(
                map,
                "mid_block.resnets.1",
                CHANS[3],
                CHANS[3],
                GROUPS,
                EPS,
                Some(TEMB_DIM),
            )?,
            ups,
            conv_norm_out: GroupNorm::load(map, "conv_norm_out", CHANS[0], GROUPS, EPS)?,
            conv_out: Conv2d::load(map, "conv_out", CHANS[0], 4, 3, 1, 1, true)?,
        })
    }

    /// `[B, 8, 32, 32]` latent (masked ++ reference) + audio context
    /// `[B, 50, 384]` (PE already added) -> predicted latent `[B, 4, 32, 32]`.
    pub fn forward(&self, latents: &CudaTensor, context: &CudaTensor) -> Result<CudaTensor> {
        let [b, c, h, w] = latents.shape[..] else {
            return Err(msg(format!("unet latents {:?}", latents.shape)));
        };
        if c != 8
            || context.shape.len() != 3
            || context.shape[0] != b
            || context.shape[2] != AUDIO_DIM
        {
            return Err(msg(format!(
                "unet shapes latents {:?} context {:?}",
                latents.shape, context.shape
            )));
        }
        if h % 8 != 0 || w % 8 != 0 {
            return Err(msg(format!("unet latent grid {h}x{w} not divisible by 8")));
        }
        let temb = Some(self.temb.as_slice());
        let mut x = self.conv_in.forward(latents)?;
        let mut skips: Vec<CudaTensor> = vec![x.clone()];
        for block in &self.downs {
            for (res, attn) in block.resnets.iter().zip(&block.attns) {
                x = res.forward(&x, temb)?;
                if let Some(attn) = attn {
                    x = attn.forward(&x, context)?;
                }
                skips.push(x.clone());
            }
            if let Some(down) = &block.downsample {
                x = down.forward(&x)?;
                skips.push(x.clone());
            }
        }
        x = self.mid_res0.forward(&x, temb)?;
        x = self.mid_attn.forward(&x, context)?;
        x = self.mid_res1.forward(&x, temb)?;
        for block in &self.ups {
            for (res, attn) in block.resnets.iter().zip(&block.attns) {
                let skip = skips
                    .pop()
                    .ok_or_else(|| msg("unet skip stack underflow"))?;
                if skip.shape[2..] != x.shape[2..] {
                    return Err(msg(format!(
                        "unet skip spatial {:?} vs {:?}",
                        skip.shape, x.shape
                    )));
                }
                x = CudaTensor::cat(&[&x, &skip], 1)?;
                x = res.forward(&x, temb)?;
                if let Some(attn) = attn {
                    x = attn.forward(&x, context)?;
                }
            }
            if let Some(up) = &block.upsample {
                let (hh, ww) = (x.shape[2], x.shape[3]);
                x = up.forward(&x.upsample_nearest2d(hh * 2, ww * 2)?)?;
            }
        }
        if !skips.is_empty() {
            return Err(msg("unet skip stack leftover"));
        }
        x = self.conv_norm_out.forward(&x, true)?;
        self.conv_out.forward(&x)
    }
}
