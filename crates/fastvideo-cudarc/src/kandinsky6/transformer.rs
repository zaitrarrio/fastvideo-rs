//! Kandinsky 6 CrossDiT forward (Diffusers `Kandinsky6Transformer3DModel`,
//! v0.43.0 semantics; spec docs/ports/kandinsky6.md).
//!
//! Two streams (video `model_dim`, audio `model_dim_a`), each with its
//! own text branch (Qwen tokens + CLIP pooled into the timestep
//! embedding) and 9-param AdaLN modulation, fused per block with
//! bidirectional cross-modal attention. Released-checkpoint flags are
//! honoured exactly: `ca_rope` (cross-modal q/k carry their own
//! stream's RoPE), `cross_gates` (gate width is the *other* stream's
//! dim and the two gates swap on application), `fix_modulation`
//! (va modulation reads the video time embedding, av the audio one).
//!
//! Order inside a fused block (upstream, load-bearing): video
//! self-attn, video text cross-attn *computed but not yet applied*,
//! audio self-attn, audio text cross-attn applied, video text
//! cross-attn applied, cross-modal attention both ways with KV taken
//! from the pre-text-residual modulated states (`vis_pre_ca` /
//! `aud_pre_ca`), then each stream's feed-forward.
//!
//! Attention is dense (`Plan::dense`, the default; no VSA variant is
//! wired — any sparse variant would be opt-in and labelled lossy).
//! Text padding: when `text_attend` is a true-prefix mask the text
//! sequence is trimmed to its valid length, which is exact under the
//! upstream boolean mask (pad keys contribute nothing; per-token ops
//! are unaffected) and avoids a materialized `[50220, 1024]` mask.
//! A non-prefix mask falls back to an additive masked SDPA.
//!
//! Precision: activations run through the repo's usual Linear/SDPA
//! routes; timestep + modulation projections are pinned to the f32
//! island (upstream `_keep_in_fp32_modules = ["time_embeddings",
//! "modulation"]`, and the checkpoint stores them F32). LayerNorm eps
//! is the PyTorch default 1e-5 (the Diffusers modules pass no eps);
//! q/k RMSNorm eps 1e-6. Both are oracle-parity check items on GKE.

use fastvideo_models::kandinsky6::rope::{rope_1d_cos_sin, rope_3d_cos_sin};
use fastvideo_models::kandinsky6::{expected_transformer_tensors, Kandinsky6TransformerConfig};

use crate::rt::nn::Linear;
use crate::rt::sdpa::{sdpa, Plan};
use crate::rt::tensor::{CudaTensor, Result, TensorError};
use crate::rt::weights::{self, WeightMap};

const LN_EPS: f32 = 1e-5;
const RMS_EPS: f32 = 1e-6;

fn msg(s: impl Into<String>) -> TensorError {
    TensorError::Message(s.into())
}

fn pinned(mut t: CudaTensor) -> Result<CudaTensor> {
    t.pin_device()?;
    Ok(t)
}

/// `normed * (scale + 1) + shift`, scale/shift `[B, D]` broadcast over seq.
fn scale_shift(x: &CudaTensor, scale: &CudaTensor, shift: &CudaTensor) -> Result<CudaTensor> {
    let scale = scale.unsqueeze(1)?;
    let shift = shift.unsqueeze(1)?;
    x.mul(&scale.try_add_scalar(1.0)?)?.add(&shift)
}

/// `x + gate * y`, gate `[B, D]` broadcast over seq.
fn gated(x: &CudaTensor, y: &CudaTensor, gate: &CudaTensor) -> Result<CudaTensor> {
    x.add(&y.mul(&gate.unsqueeze(1)?)?)
}

/// Split a `[B, n * width]` modulation output into `n` `[B, width]` parts.
fn split_params(mods: &CudaTensor, widths: &[usize]) -> Result<Vec<CudaTensor>> {
    let total: usize = widths.iter().sum();
    if mods.shape.len() != 2 || mods.shape[1] != total {
        return Err(msg(format!(
            "k6 modulation split: {:?} vs widths {widths:?}",
            mods.shape
        )));
    }
    let mut out = Vec::with_capacity(widths.len());
    let mut start = 0;
    for &w in widths {
        out.push(mods.narrow(1, start, w)?);
        start += w;
    }
    Ok(out)
}

/// Cos/sin RoPE table pair, `[seq, head_dim]` each, device-pinned.
struct Rope {
    cos: CudaTensor,
    sin: CudaTensor,
    seq: usize,
    head_dim: usize,
}

impl Rope {
    fn new(cos: Vec<f32>, sin: Vec<f32>, seq: usize, head_dim: usize) -> Result<Self> {
        Ok(Self {
            cos: pinned(CudaTensor::from_vec(cos, vec![seq, head_dim])?)?,
            sin: pinned(CudaTensor::from_vec(sin, vec![seq, head_dim])?)?,
            seq,
            head_dim,
        })
    }
}

/// `Kandinsky6Attention`: q from `dim`, k/v from `kv_dim`, out to `dim`.
struct Attn {
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    out: Linear,
    q_norm: CudaTensor,
    k_norm: CudaTensor,
    heads: usize,
    head_dim: usize,
}

impl Attn {
    fn zeros(dim: usize, kv_dim: usize, head_dim: usize) -> Result<Self> {
        Ok(Self {
            to_q: Linear::zeros(dim, dim, true),
            to_k: Linear::zeros(kv_dim, dim, true),
            to_v: Linear::zeros(kv_dim, dim, true),
            out: Linear::zeros(dim, dim, true),
            q_norm: pinned(CudaTensor::ones(&[head_dim]))?,
            k_norm: pinned(CudaTensor::ones(&[head_dim]))?,
            heads: dim / head_dim,
            head_dim,
        })
    }

    fn load(
        map: &WeightMap,
        prefix: &str,
        dim: usize,
        kv_dim: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let key = |n: &str| weights::join_key(prefix, n);
        Ok(Self {
            to_q: Linear::load_q4_sim(map, &key("to_query"), dim, dim, true)?,
            to_k: Linear::load_q4_sim(map, &key("to_key"), kv_dim, dim, true)?,
            to_v: Linear::load_q4_sim(map, &key("to_value"), kv_dim, dim, true)?,
            out: Linear::load_q4_sim(map, &key("out_layer"), dim, dim, true)?,
            q_norm: pinned(weights::cuda_tensor_shaped(
                map,
                &key("query_norm.weight"),
                &[head_dim],
            )?)?,
            k_norm: pinned(weights::cuda_tensor_shaped(
                map,
                &key("key_norm.weight"),
                &[head_dim],
            )?)?,
            heads: dim / head_dim,
            head_dim,
        })
    }

    /// `hidden` `[B,S,D]`; `encoder` `[B,Sk,kv_dim]` for cross-attention
    /// (self-attention when `None`). RoPE tables are per-sequence.
    fn forward(
        &self,
        hidden: &CudaTensor,
        encoder: Option<&CudaTensor>,
        rope_q: Option<&Rope>,
        rope_kv: Option<&Rope>,
        mask: Option<&CudaTensor>,
    ) -> Result<CudaTensor> {
        let [b, s, _] = match hidden.shape[..] {
            [b, s, d] => [b, s, d],
            _ => return Err(msg(format!("k6 attn: {:?}", hidden.shape))),
        };
        let kv_src = encoder.unwrap_or(hidden);
        let ks = kv_src.shape[1];
        let q = self.to_q.forward(hidden)?;
        let k = self.to_k.forward(kv_src)?;
        let v = self.to_v.forward(kv_src)?;
        // [B,S,H,D] with per-head RMSNorm, then RoPE (BSHD pair-rotate).
        let split = |x: &CudaTensor, seq: usize, norm: &CudaTensor| -> Result<CudaTensor> {
            let x = x.reshape(vec![b, seq, self.heads, self.head_dim])?;
            x.rms_norm(norm, RMS_EPS)
        };
        let mut q = split(&q, s, &self.q_norm)?;
        let mut k = split(&k, ks, &self.k_norm)?;
        let v = v.reshape(vec![b, ks, self.heads, self.head_dim])?;
        if let Some(r) = rope_q {
            if r.seq != s || r.head_dim != self.head_dim {
                return Err(msg(format!("k6 attn rope_q seq {} vs {s}", r.seq)));
            }
            q = q.apply_rotary_bshd(&r.cos, &r.sin)?;
        }
        if let Some(r) = rope_kv {
            if r.seq != ks || r.head_dim != self.head_dim {
                return Err(msg(format!("k6 attn rope_kv seq {} vs {ks}", r.seq)));
            }
            k = k.apply_rotary_bshd(&r.cos, &r.sin)?;
        }
        let to_bhsd = |x: &CudaTensor, seq: usize| -> Result<CudaTensor> {
            x.permute(&[0, 2, 1, 3])?
                .reshape(vec![b, self.heads, seq, self.head_dim])
        };
        let attn = sdpa(
            &to_bhsd(&q, s)?,
            &to_bhsd(&k, ks)?,
            &to_bhsd(&v, ks)?,
            &Plan::masked(None, mask),
        )?;
        self.out.forward(&attn.merge_heads()?)
    }
}

/// Diffusers `FeedForward` GELU variant: `net.0.proj` + `net.2`, bias-free.
struct FeedForward {
    inn: Linear,
    out: Linear,
}

impl FeedForward {
    fn zeros(dim: usize, ff: usize) -> Self {
        Self {
            inn: Linear::zeros(dim, ff, false),
            out: Linear::zeros(ff, dim, false),
        }
    }

    fn load(map: &WeightMap, prefix: &str, dim: usize, ff: usize) -> Result<Self> {
        Ok(Self {
            inn: Linear::load_q4_sim(
                map,
                &weights::join_key(prefix, "net.0.proj"),
                dim,
                ff,
                false,
            )?,
            out: Linear::load_q4_sim(map, &weights::join_key(prefix, "net.2"), ff, dim, false)?,
        })
    }

    fn forward(&self, x: &CudaTensor) -> Result<CudaTensor> {
        self.out.forward(&self.inn.forward(x)?.gelu_erf())
    }
}

/// `Kandinsky6Modulation`: SiLU + Linear(time_dim, out_width), f32 island.
struct Modulation {
    out: Linear,
    out_width: usize,
}

impl Modulation {
    fn zeros(time_dim: usize, out_width: usize) -> Self {
        let mut out = Linear::zeros(time_dim, out_width, true);
        out.set_f32_island();
        Self { out, out_width }
    }

    fn load(map: &WeightMap, prefix: &str, time_dim: usize, out_width: usize) -> Result<Self> {
        let mut out = Linear::load(
            map,
            &weights::join_key(prefix, "out_layer"),
            time_dim,
            out_width,
            true,
        )?;
        out.set_f32_island();
        Ok(Self { out, out_width })
    }

    fn forward(&self, t: &CudaTensor) -> Result<CudaTensor> {
        let y = self.out.forward(&t.silu())?;
        if y.shape.last().copied() != Some(self.out_width) {
            return Err(msg(format!("k6 modulation width {:?}", y.shape)));
        }
        Ok(y)
    }
}

/// `Kandinsky6TextEmbeddings`: Linear + affine LayerNorm (also used for
/// the pooled embedding and the audio latent embedding).
struct Embed {
    inn: Linear,
    norm_w: CudaTensor,
    norm_b: CudaTensor,
}

impl Embed {
    fn zeros(in_dim: usize, dim: usize) -> Result<Self> {
        Ok(Self {
            inn: Linear::zeros(in_dim, dim, true),
            norm_w: pinned(CudaTensor::ones(&[dim]))?,
            norm_b: pinned(CudaTensor::zeros(&[dim]))?,
        })
    }

    fn load(map: &WeightMap, prefix: &str, in_dim: usize, dim: usize) -> Result<Self> {
        let key = |n: &str| weights::join_key(prefix, n);
        Ok(Self {
            inn: Linear::load(map, &key("in_layer"), in_dim, dim, true)?,
            norm_w: pinned(weights::cuda_tensor_shaped(
                map,
                &key("norm.weight"),
                &[dim],
            )?)?,
            norm_b: pinned(weights::cuda_tensor_shaped(map, &key("norm.bias"), &[dim])?)?,
        })
    }

    fn forward(&self, x: &CudaTensor) -> Result<CudaTensor> {
        self.inn
            .forward(x)?
            .layer_norm(LN_EPS, Some(&self.norm_w), Some(&self.norm_b))
    }
}

/// One stream's text branch: timestep embedder + text/pooled embeds +
/// `num_text_blocks` encoder blocks.
struct TextBranch {
    time_1: Linear,
    time_2: Linear,
    text_embed: Embed,
    pooled_embed: Embed,
    blocks: Vec<TextBlock>,
    model_dim: usize,
}

struct TextBlock {
    mod_: Modulation,
    attn: Attn,
    ff: FeedForward,
    dim: usize,
}

impl TextBlock {
    fn zeros(dim: usize, time_dim: usize, ff: usize, head_dim: usize) -> Result<Self> {
        Ok(Self {
            mod_: Modulation::zeros(time_dim, 6 * dim),
            attn: Attn::zeros(dim, dim, head_dim)?,
            ff: FeedForward::zeros(dim, ff),
            dim,
        })
    }

    fn load(
        map: &WeightMap,
        prefix: &str,
        dim: usize,
        time_dim: usize,
        ff: usize,
        head_dim: usize,
    ) -> Result<Self> {
        Ok(Self {
            mod_: Modulation::load(map, &format!("{prefix}.text_modulation"), time_dim, 6 * dim)?,
            attn: Attn::load(map, &format!("{prefix}.attn"), dim, dim, head_dim)?,
            ff: FeedForward::load(map, &format!("{prefix}.feed_forward"), dim, ff)?,
            dim,
        })
    }

    fn forward(
        &self,
        x: &CudaTensor,
        time: &CudaTensor,
        rope: &Rope,
        mask: Option<&CudaTensor>,
    ) -> Result<CudaTensor> {
        let p = split_params(&self.mod_.forward(time)?, &[self.dim; 6])?;
        // (shift, scale, gate) x (self-attn, ff)
        let n = x.layer_norm(LN_EPS, None, None)?;
        let out = self.attn.forward(
            &scale_shift(&n, &p[1], &p[0])?,
            None,
            Some(rope),
            Some(rope),
            mask,
        )?;
        let x = gated(x, &out, &p[2])?;
        let n = x.layer_norm(LN_EPS, None, None)?;
        let out = self.ff.forward(&scale_shift(&n, &p[4], &p[3])?)?;
        gated(&x, &out, &p[5])
    }
}

impl TextBranch {
    fn zeros(
        model_dim: usize,
        time_dim: usize,
        ff: usize,
        head_dim: usize,
        in_text_dim: usize,
        in_text_dim2: usize,
        num_blocks: usize,
    ) -> Result<Self> {
        let mut time_1 = Linear::zeros(model_dim, time_dim, true);
        let mut time_2 = Linear::zeros(time_dim, time_dim, true);
        time_1.set_f32_island();
        time_2.set_f32_island();
        Ok(Self {
            time_1,
            time_2,
            text_embed: Embed::zeros(in_text_dim, model_dim)?,
            pooled_embed: Embed::zeros(in_text_dim2, time_dim)?,
            blocks: (0..num_blocks)
                .map(|_| TextBlock::zeros(model_dim, time_dim, ff, head_dim))
                .collect::<Result<Vec<_>>>()?,
            model_dim,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        map: &WeightMap,
        prefix: &str,
        model_dim: usize,
        time_dim: usize,
        ff: usize,
        head_dim: usize,
        in_text_dim: usize,
        in_text_dim2: usize,
        num_blocks: usize,
    ) -> Result<Self> {
        let mut time_1 = Linear::load(
            map,
            &format!("{prefix}_time_embeddings.timestep_embedder.linear_1"),
            model_dim,
            time_dim,
            true,
        )?;
        let mut time_2 = Linear::load(
            map,
            &format!("{prefix}_time_embeddings.timestep_embedder.linear_2"),
            time_dim,
            time_dim,
            true,
        )?;
        time_1.set_f32_island();
        time_2.set_f32_island();
        Ok(Self {
            time_1,
            time_2,
            text_embed: Embed::load(
                map,
                &format!("{prefix}_text_embeddings"),
                in_text_dim,
                model_dim,
            )?,
            pooled_embed: Embed::load(
                map,
                &format!("{prefix}_pooled_text_embeddings"),
                in_text_dim2,
                time_dim,
            )?,
            blocks: (0..num_blocks)
                .map(|i| {
                    TextBlock::load(
                        map,
                        &format!("{prefix}_text_transformer_blocks.{i}"),
                        model_dim,
                        time_dim,
                        ff,
                        head_dim,
                    )
                })
                .collect::<Result<Vec<_>>>()?,
            model_dim,
        })
    }

    /// Returns `(text_embed [B,S,dim], time_embed [B,time_dim])`.
    fn forward(
        &self,
        text: &CudaTensor,
        pooled: &CudaTensor,
        timestep: f32,
        rope: &Rope,
        mask: Option<&CudaTensor>,
    ) -> Result<(CudaTensor, CudaTensor)> {
        let temb = sinusoid_timestep(timestep, self.model_dim);
        let temb = CudaTensor::from_vec(temb, vec![1, self.model_dim])?.to_device()?;
        let time = self
            .time_2
            .forward(&self.time_1.forward(&temb)?.silu())?
            .add(&self.pooled_embed.forward(pooled)?)?;
        let mut x = self.text_embed.forward(text)?;
        for block in &self.blocks {
            x = block.forward(&x, &time, rope, mask)?;
        }
        Ok((x, time))
    }
}

/// One stream's decoder container inside a fused block.
struct DecBlock {
    mod_: Modulation,
    self_attn: Attn,
    cross_attn: Attn,
    ff: FeedForward,
}

impl DecBlock {
    fn zeros(dim: usize, time_dim: usize, ff: usize, head_dim: usize) -> Result<Self> {
        Ok(Self {
            mod_: Modulation::zeros(time_dim, 9 * dim),
            self_attn: Attn::zeros(dim, dim, head_dim)?,
            cross_attn: Attn::zeros(dim, dim, head_dim)?,
            ff: FeedForward::zeros(dim, ff),
        })
    }

    fn load(
        map: &WeightMap,
        prefix: &str,
        dim: usize,
        time_dim: usize,
        ff: usize,
        head_dim: usize,
    ) -> Result<Self> {
        Ok(Self {
            mod_: Modulation::load(
                map,
                &format!("{prefix}.visual_modulation"),
                time_dim,
                9 * dim,
            )?,
            self_attn: Attn::load(map, &format!("{prefix}.self_attention"), dim, dim, head_dim)?,
            cross_attn: Attn::load(
                map,
                &format!("{prefix}.cross_attention"),
                dim,
                dim,
                head_dim,
            )?,
            ff: FeedForward::load(map, &format!("{prefix}.feed_forward"), dim, ff)?,
        })
    }
}

/// `Kandinsky6FusedTransformerDecoderBlock`.
struct FusedBlock {
    video: DecBlock,
    audio: DecBlock,
    va_attn: Attn,
    av_attn: Attn,
    va_mod: Modulation,
    av_mod: Modulation,
}

impl FusedBlock {
    fn zeros(cfg: &Kandinsky6TransformerConfig) -> Result<Self> {
        let (md, md_a) = (cfg.model_dim, cfg.model_dim_a);
        let (va_w, av_w) = cross_mod_widths(cfg);
        Ok(Self {
            video: DecBlock::zeros(md, cfg.time_dim, cfg.ff_dim, cfg.head_dim())?,
            audio: DecBlock::zeros(md_a, cfg.time_dim_a, cfg.ff_dim_a, cfg.head_dim_a())?,
            va_attn: Attn::zeros(md, md_a, cfg.head_dim())?,
            av_attn: Attn::zeros(md_a, md, cfg.head_dim_a())?,
            va_mod: Modulation::zeros(cfg.time_dim, va_w),
            av_mod: Modulation::zeros(cfg.time_dim_a, av_w),
        })
    }

    fn load(map: &WeightMap, prefix: &str, cfg: &Kandinsky6TransformerConfig) -> Result<Self> {
        let (md, md_a) = (cfg.model_dim, cfg.model_dim_a);
        let (va_w, av_w) = cross_mod_widths(cfg);
        Ok(Self {
            video: DecBlock::load(
                map,
                &format!("{prefix}.video_dec_block"),
                md,
                cfg.time_dim,
                cfg.ff_dim,
                cfg.head_dim(),
            )?,
            audio: DecBlock::load(
                map,
                &format!("{prefix}.audio_dec_block"),
                md_a,
                cfg.time_dim_a,
                cfg.ff_dim_a,
                cfg.head_dim_a(),
            )?,
            va_attn: Attn::load(
                map,
                &format!("{prefix}.va_cross_attention"),
                md,
                md_a,
                cfg.head_dim(),
            )?,
            av_attn: Attn::load(
                map,
                &format!("{prefix}.av_cross_attention"),
                md_a,
                md,
                cfg.head_dim_a(),
            )?,
            va_mod: Modulation::load(map, &format!("{prefix}.va_modulation"), cfg.time_dim, va_w)?,
            av_mod: Modulation::load(
                map,
                &format!("{prefix}.av_modulation"),
                cfg.time_dim_a,
                av_w,
            )?,
        })
    }
}

fn cross_mod_widths(cfg: &Kandinsky6TransformerConfig) -> (usize, usize) {
    if cfg.cross_gates {
        (
            2 * cfg.model_dim + cfg.model_dim_a,
            2 * cfg.model_dim_a + cfg.model_dim,
        )
    } else {
        (3 * cfg.model_dim, 3 * cfg.model_dim_a)
    }
}

/// Diffusers `Timesteps(flip_sin_to_cos=True, downscale_freq_shift=0)`:
/// `[cos(t*freq) | sin(t*freq)]`, `freq_i = exp(-ln(10000)*i/half)`.
fn sinusoid_timestep(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0f32; dim];
    for i in 0..half {
        let freq = (-(10000f64).ln() * i as f64 / half as f64).exp() as f32;
        let arg = t * freq;
        out[i] = arg.cos();
        out[half + i] = arg.sin();
    }
    out
}

/// One CrossDiT evaluation (batch 1).
pub struct CrossDiTInput<'a> {
    /// Packed visual latents `[1, T, H, W, 2*C+1]` (channel-last).
    pub visual: &'a CudaTensor,
    /// Audio latents `[1, L, in_audio_dim]`.
    pub audio: &'a CudaTensor,
    /// Qwen token embeds `[1, S, in_text_dim]`.
    pub text: &'a CudaTensor,
    /// Boolean padding mask over `S` (`true` = real token), if padded.
    pub text_attend: Option<&'a [bool]>,
    /// CLIP pooled `[1, in_text_dim2]`.
    pub pooled: &'a CudaTensor,
    /// Diffusion timestep on the `[0, 1000]` scale.
    pub timestep: f32,
    /// Per-latent-frame rotary temporal positions (I2VA tail reuses 0).
    /// Defaults to `arange(T)`.
    pub visual_temporal_positions: Option<&'a [i64]>,
    /// Per-latent-frame token type ids (0 generated, 1 reference tail).
    pub visual_token_type_ids: Option<&'a [i64]>,
}

/// The Kandinsky 6 CrossDiT (Lite distilled shape by default).
pub struct Kandinsky6Transformer {
    cfg: Kandinsky6TransformerConfig,
    visual_in: Linear,
    token_type_embed: Option<CudaTensor>,
    out_mod: Modulation,
    out_linear: Linear,
    audio_embed: Embed,
    audio_out_mod: Modulation,
    audio_out_linear: Linear,
    video_text: TextBranch,
    audio_text: TextBranch,
    blocks: Vec<FusedBlock>,
}

impl Kandinsky6Transformer {
    pub fn zeros(cfg: Kandinsky6TransformerConfig) -> Result<Self> {
        cfg.validate().map_err(msg)?;
        let patch = cfg.patch_volume();
        Ok(Self {
            visual_in: Linear::zeros(patch * cfg.visual_embed_in_dim(), cfg.model_dim, true),
            token_type_embed: if cfg.visual_token_type_num_embeddings > 0 {
                Some(pinned(CudaTensor::zeros(&[
                    cfg.visual_token_type_num_embeddings,
                    cfg.model_dim,
                ]))?)
            } else {
                None
            },
            out_mod: Modulation::zeros(cfg.time_dim, 2 * cfg.model_dim),
            out_linear: Linear::zeros(cfg.model_dim, patch * cfg.out_visual_dim, true),
            audio_embed: Embed::zeros(cfg.in_audio_dim, cfg.model_dim_a)?,
            audio_out_mod: Modulation::zeros(cfg.time_dim_a, 2 * cfg.model_dim_a),
            audio_out_linear: Linear::zeros(cfg.model_dim_a, cfg.out_audio_dim, true),
            video_text: TextBranch::zeros(
                cfg.model_dim,
                cfg.time_dim,
                cfg.ff_dim,
                cfg.head_dim(),
                cfg.in_text_dim,
                cfg.in_text_dim2,
                cfg.num_text_blocks,
            )?,
            audio_text: TextBranch::zeros(
                cfg.model_dim_a,
                cfg.time_dim_a,
                cfg.ff_dim_a,
                cfg.head_dim_a(),
                cfg.in_text_dim,
                cfg.in_text_dim2,
                cfg.num_text_blocks,
            )?,
            blocks: (0..cfg.num_visual_blocks)
                .map(|_| FusedBlock::zeros(&cfg))
                .collect::<Result<Vec<_>>>()?,
            cfg,
        })
    }

    /// Load from a Diffusers `transformer/` dir. The key set is diffed
    /// against the generated expected table first: a missing, extra, or
    /// mis-shaped tensor fails the load naming the first differences,
    /// rather than silently running a partially-random DiT.
    pub fn load(cfg: Kandinsky6TransformerConfig, map: &WeightMap) -> Result<Self> {
        cfg.validate().map_err(msg)?;
        validate_key_table(&cfg, map)?;
        let patch = cfg.patch_volume();
        Ok(Self {
            visual_in: Linear::load(
                map,
                "visual_embeddings.in_layer",
                patch * cfg.visual_embed_in_dim(),
                cfg.model_dim,
                true,
            )?,
            token_type_embed: if cfg.visual_token_type_num_embeddings > 0 {
                Some(pinned(weights::cuda_tensor_shaped(
                    map,
                    "visual_token_type_embeddings.weight",
                    &[cfg.visual_token_type_num_embeddings, cfg.model_dim],
                )?)?)
            } else {
                None
            },
            out_mod: Modulation::load(
                map,
                "out_layer.modulation",
                cfg.time_dim,
                2 * cfg.model_dim,
            )?,
            out_linear: Linear::load(
                map,
                "out_layer.out_layer",
                cfg.model_dim,
                patch * cfg.out_visual_dim,
                true,
            )?,
            audio_embed: Embed::load(map, "audio_embeddings", cfg.in_audio_dim, cfg.model_dim_a)?,
            audio_out_mod: Modulation::load(
                map,
                "audio_out_layer.modulation",
                cfg.time_dim_a,
                2 * cfg.model_dim_a,
            )?,
            audio_out_linear: Linear::load(
                map,
                "audio_out_layer.out_layer",
                cfg.model_dim_a,
                cfg.out_audio_dim,
                true,
            )?,
            video_text: TextBranch::load(
                map,
                "video",
                cfg.model_dim,
                cfg.time_dim,
                cfg.ff_dim,
                cfg.head_dim(),
                cfg.in_text_dim,
                cfg.in_text_dim2,
                cfg.num_text_blocks,
            )?,
            audio_text: TextBranch::load(
                map,
                "audio",
                cfg.model_dim_a,
                cfg.time_dim_a,
                cfg.ff_dim_a,
                cfg.head_dim_a(),
                cfg.in_text_dim,
                cfg.in_text_dim2,
                cfg.num_text_blocks,
            )?,
            blocks: (0..cfg.num_visual_blocks)
                .map(|i| FusedBlock::load(map, &format!("visual_transformer_blocks.{i}"), &cfg))
                .collect::<Result<Vec<_>>>()?,
            cfg,
        })
    }

    pub fn config(&self) -> &Kandinsky6TransformerConfig {
        &self.cfg
    }

    /// `(visual_out [1,T,H,W,out_visual_dim], audio_out [1,L,out_audio_dim])`.
    pub fn forward(&self, input: &CrossDiTInput<'_>) -> Result<(CudaTensor, CudaTensor)> {
        let cfg = &self.cfg;
        let [b, t, h, w, c] = match input.visual.shape[..] {
            [b, t, h, w, c] => [b, t, h, w, c],
            _ => {
                return Err(msg(format!(
                    "k6: visual {:?} want [B,T,H,W,C]",
                    input.visual.shape
                )))
            }
        };
        if b != 1 {
            return Err(msg(format!("k6: batch {b} (only batch 1 is wired)")));
        }
        if c != cfg.visual_embed_in_dim() {
            return Err(msg(format!(
                "k6: visual channels {c} vs {}",
                cfg.visual_embed_in_dim()
            )));
        }
        let [pt, ph, pw] = cfg.patch_size;
        if t % pt != 0 || h % ph != 0 || w % pw != 0 {
            return Err(msg(format!(
                "k6: grid {t}x{h}x{w} not divisible by patch {pt}x{ph}x{pw}"
            )));
        }
        let (tp, hp, wp) = (t / pt, h / ph, w / pw);
        let audio_len = match input.audio.shape[..] {
            [1, l, ac] if ac == cfg.in_audio_dim => l,
            _ => {
                return Err(msg(format!(
                    "k6: audio {:?} want [1,L,{}]",
                    input.audio.shape, cfg.in_audio_dim
                )))
            }
        };

        // Text: trim a true-prefix padding mask (exact), else masked SDPA.
        let (text, text_mask) = prepare_text(input.text, input.text_attend)?;
        let text_seq = text.shape[1];
        let text_positions: Vec<i64> = (0..text_seq as i64).collect();
        let (cos, sin) = rope_1d_cos_sin(cfg.head_dim(), &text_positions, 1.0);
        let video_text_rope = Rope::new(cos, sin, text_seq, cfg.head_dim())?;
        let (cos, sin) = rope_1d_cos_sin(cfg.head_dim_a(), &text_positions, 1.0);
        let audio_text_rope = Rope::new(cos, sin, text_seq, cfg.head_dim_a())?;
        let (text_v, time_v) = self.video_text.forward(
            &text,
            input.pooled,
            input.timestep,
            &video_text_rope,
            text_mask.as_ref(),
        )?;
        let (text_a, time_a) = self.audio_text.forward(
            &text,
            input.pooled,
            input.timestep,
            &audio_text_rope,
            text_mask.as_ref(),
        )?;

        // Patchify video: [1,T,H,W,C] -> [1, Tp*Hp*Wp, model_dim].
        let x = input
            .visual
            .reshape(vec![b, tp, pt, hp, ph, wp, pw, c])?
            .permute(&[0, 1, 3, 5, 2, 4, 6, 7])?
            .reshape(vec![b, tp * hp * wp, pt * ph * pw * c])?;
        let mut vis = self.visual_in.forward(&x)?;
        if let Some(ids) = input.visual_token_type_ids {
            let embed = self.token_type_embed.as_ref().ok_or_else(|| {
                msg("k6: visual_token_type_ids given but checkpoint has no token-type embeddings")
            })?;
            if ids.len() != t {
                return Err(msg(format!(
                    "k6: token type ids {} vs latent frames {t}",
                    ids.len()
                )));
            }
            // One type vector per latent frame, broadcast over its tokens.
            // patch_t == 1 on released checkpoints, so frame == grid row.
            if pt != 1 {
                return Err(msg("k6: token types require patch_t == 1"));
            }
            let idx: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
            let rows = embed.embedding_rows(&idx)?; // [T, D]
            let per_frame = hp * wp;
            let expand: Vec<usize> = (0..tp)
                .flat_map(|f| std::iter::repeat_n(f, per_frame))
                .collect();
            let types = rows.index_select_rows(&expand)?.unsqueeze(0)?;
            vis = vis.add(&types)?;
        }
        let t_positions: Vec<i64> = match input.visual_temporal_positions {
            Some(p) => {
                if p.len() != tp {
                    return Err(msg(format!(
                        "k6: temporal positions {} vs patch frames {tp}",
                        p.len()
                    )));
                }
                p.to_vec()
            }
            None => (0..tp as i64).collect(),
        };
        let (cos, sin) = rope_3d_cos_sin(cfg.axes_dims, &t_positions, hp, wp, cfg.scale_factor);
        let vis_rope = Rope::new(cos, sin, tp * hp * wp, cfg.head_dim())?;
        let audio_positions: Vec<i64> = (0..audio_len as i64).collect();
        let (cos, sin) =
            rope_1d_cos_sin(cfg.head_dim_a(), &audio_positions, cfg.audio_freqs_scaling);
        let aud_rope = Rope::new(cos, sin, audio_len, cfg.head_dim_a())?;
        let mut aud = self.audio_embed.forward(input.audio)?;

        for block in &self.blocks {
            let (v, a) = self.fused_block(
                block,
                vis,
                aud,
                &text_v,
                &text_a,
                &time_v,
                &time_a,
                &vis_rope,
                &aud_rope,
                text_mask.as_ref(),
            )?;
            vis = v;
            aud = a;
        }

        // Video head: 2-param AdaLN, unpatchify to [1,T,H,W,out_c].
        let p = split_params(&self.out_mod.forward(&time_v)?, &[cfg.model_dim; 2])?;
        let n = vis.layer_norm(LN_EPS, None, None)?;
        let tokens = self.out_linear.forward(&scale_shift(&n, &p[1], &p[0])?)?;
        let oc = cfg.out_visual_dim;
        let video_out = tokens
            .reshape(vec![b, tp, hp, wp, oc, pt, ph, pw])?
            .permute(&[0, 1, 5, 2, 6, 3, 7, 4])?
            .reshape(vec![b, t, h, w, oc])?;

        // Audio head: 2-param AdaLN, then a second (unmodulated) norm —
        // the reference double-norm the released weights were trained with.
        let p = split_params(&self.audio_out_mod.forward(&time_a)?, &[cfg.model_dim_a; 2])?;
        let n = aud.layer_norm(LN_EPS, None, None)?;
        let x = scale_shift(&n, &p[1], &p[0])?.layer_norm(LN_EPS, None, None)?;
        let audio_out = self.audio_out_linear.forward(&x)?;
        Ok((video_out, audio_out))
    }

    #[allow(clippy::too_many_arguments)]
    fn fused_block(
        &self,
        block: &FusedBlock,
        vis: CudaTensor,
        aud: CudaTensor,
        text_v: &CudaTensor,
        text_a: &CudaTensor,
        time_v: &CudaTensor,
        time_a: &CudaTensor,
        vis_rope: &Rope,
        aud_rope: &Rope,
        text_mask: Option<&CudaTensor>,
    ) -> Result<(CudaTensor, CudaTensor)> {
        let cfg = &self.cfg;
        let (md, md_a) = (cfg.model_dim, cfg.model_dim_a);

        // Video: self-attn applied; text cross-attn computed, held.
        let pv = split_params(&block.video.mod_.forward(time_v)?, &[md; 9])?;
        let n = vis.layer_norm(LN_EPS, None, None)?;
        let out = block.video.self_attn.forward(
            &scale_shift(&n, &pv[1], &pv[0])?,
            None,
            Some(vis_rope),
            Some(vis_rope),
            None,
        )?;
        let vis = gated(&vis, &out, &pv[2])?;
        let n = vis.layer_norm(LN_EPS, None, None)?;
        let vis_pre_ca = scale_shift(&n, &pv[4], &pv[3])?;
        let vis_out_t =
            block
                .video
                .cross_attn
                .forward(&vis_pre_ca, Some(text_v), None, None, text_mask)?;

        // Audio: self-attn, then text cross-attn applied immediately.
        let pa = split_params(&block.audio.mod_.forward(time_a)?, &[md_a; 9])?;
        let n = aud.layer_norm(LN_EPS, None, None)?;
        let out = block.audio.self_attn.forward(
            &scale_shift(&n, &pa[1], &pa[0])?,
            None,
            Some(aud_rope),
            Some(aud_rope),
            None,
        )?;
        let aud = gated(&aud, &out, &pa[2])?;
        let n = aud.layer_norm(LN_EPS, None, None)?;
        let aud_pre_ca = scale_shift(&n, &pa[4], &pa[3])?;
        let aud_out_t =
            block
                .audio
                .cross_attn
                .forward(&aud_pre_ca, Some(text_a), None, None, text_mask)?;
        let aud = gated(&aud, &aud_out_t, &pa[5])?;

        // Cross-modal. fix_modulation: va reads video time, av audio
        // time (unfixed swaps them).
        let (t_va, t_av) = if cfg.fix_modulation {
            (time_v, time_a)
        } else {
            (time_a, time_v)
        };
        let va_widths: &[usize] = if cfg.cross_gates {
            &[md, md, md_a]
        } else {
            &[md, md, md]
        };
        let av_widths: &[usize] = if cfg.cross_gates {
            &[md_a, md_a, md]
        } else {
            &[md_a, md_a, md_a]
        };
        let va = split_params(&block.va_mod.forward(t_va)?, va_widths)?;
        let av = split_params(&block.av_mod.forward(t_av)?, av_widths)?;

        // Video text residual lands before cross-modal exchange.
        let vis = gated(&vis, &vis_out_t, &pv[5])?;
        let n = vis.layer_norm(LN_EPS, None, None)?;
        let vis_for_va = scale_shift(&n, &va[1], &va[0])?;
        let n = aud.layer_norm(LN_EPS, None, None)?;
        let aud_for_av = scale_shift(&n, &av[1], &av[0])?;
        let (rq_v, rk_a) = if cfg.ca_rope {
            (Some(vis_rope), Some(aud_rope))
        } else {
            (None, None)
        };
        let vis_from_aud =
            block
                .va_attn
                .forward(&vis_for_va, Some(&aud_pre_ca), rq_v, rk_a, None)?;
        let aud_from_vis =
            block
                .av_attn
                .forward(&aud_for_av, Some(&vis_pre_ca), rk_a, rq_v, None)?;
        // cross_gates: each stream's residual gate is the *other*
        // modulation's gate slice (sized to this stream).
        let (gate_vis, gate_aud) = if cfg.cross_gates {
            (&av[2], &va[2])
        } else {
            (&va[2], &av[2])
        };
        let vis = gated(&vis, &vis_from_aud, gate_vis)?;
        let aud = gated(&aud, &aud_from_vis, gate_aud)?;

        // Feed-forwards.
        let n = vis.layer_norm(LN_EPS, None, None)?;
        let out = block.video.ff.forward(&scale_shift(&n, &pv[7], &pv[6])?)?;
        let vis = gated(&vis, &out, &pv[8])?;
        let n = aud.layer_norm(LN_EPS, None, None)?;
        let out = block.audio.ff.forward(&scale_shift(&n, &pa[7], &pa[6])?)?;
        let aud = gated(&aud, &out, &pa[8])?;
        Ok((vis, aud))
    }
}

/// Trim a true-prefix padding mask; build an additive mask otherwise.
fn prepare_text(
    text: &CudaTensor,
    attend: Option<&[bool]>,
) -> Result<(CudaTensor, Option<CudaTensor>)> {
    let seq = match text.shape[..] {
        [1, s, _] => s,
        _ => return Err(msg(format!("k6: text {:?} want [1,S,D]", text.shape))),
    };
    let Some(attend) = attend else {
        return Ok((text.clone(), None));
    };
    if attend.len() != seq {
        return Err(msg(format!(
            "k6: text_attend {} vs text seq {seq}",
            attend.len()
        )));
    }
    let valid = attend.iter().take_while(|&&a| a).count();
    if attend[valid..].iter().all(|&a| !a) {
        // True-prefix (possibly all-true / all-false).
        if valid == 0 {
            return Err(msg("k6: text_attend masks every token"));
        }
        if valid == seq {
            return Ok((text.clone(), None));
        }
        return Ok((text.narrow(1, 0, valid)?, None));
    }
    // Non-prefix: additive [1,1,1,seq] key mask (broadcast over queries).
    let mask: Vec<f32> = attend
        .iter()
        .map(|&a| if a { 0.0 } else { f32::NEG_INFINITY })
        .collect();
    Ok((
        text.clone(),
        Some(CudaTensor::from_vec(mask, vec![1, 1, 1, seq])?.to_device()?),
    ))
}

/// Diff the checkpoint's key/shape set against the generated table.
fn validate_key_table(cfg: &Kandinsky6TransformerConfig, map: &WeightMap) -> Result<()> {
    let expected = expected_transformer_tensors(cfg);
    let mut problems: Vec<String> = Vec::new();
    for t in &expected {
        match map.shape(&t.key) {
            Some(shape) if shape == t.shape => {}
            Some(shape) => problems.push(format!("{}: shape {shape:?} want {:?}", t.key, t.shape)),
            None => problems.push(format!("{}: missing", t.key)),
        }
        if problems.len() >= 8 {
            break;
        }
    }
    if problems.is_empty() {
        let want: std::collections::HashSet<&str> =
            expected.iter().map(|t| t.key.as_str()).collect();
        let mut all_keys = map.raw_keys();
        if let Some(lazy) = map.lazy() {
            all_keys.extend(lazy.keys().map(str::to_owned));
        }
        let extra: Vec<String> = all_keys
            .into_iter()
            .filter(|k| !want.contains(k.as_str()))
            .take(8)
            .collect();
        if !extra.is_empty() {
            problems.push(format!("unexpected tensors: {}", extra.join(", ")));
        }
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(msg(format!(
            "k6 transformer checkpoint does not match the expected key table \
             ({} tensors):\n{}",
            expected.len(),
            problems.join("\n")
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_input<'a>(
        visual: &'a CudaTensor,
        audio: &'a CudaTensor,
        text: &'a CudaTensor,
        pooled: &'a CudaTensor,
    ) -> CrossDiTInput<'a> {
        CrossDiTInput {
            visual,
            audio,
            text,
            text_attend: None,
            pooled,
            timestep: 500.0,
            visual_temporal_positions: None,
            visual_token_type_ids: None,
        }
    }

    #[test]
    fn tiny_forward_shapes() {
        let cfg = Kandinsky6TransformerConfig::tiny();
        let dit = Kandinsky6Transformer::zeros(cfg.clone()).unwrap();
        // visual_embed_in_dim = 2*4+1 = 9; out widened 40 / audio 40.
        let visual = CudaTensor::zeros(&[1, 2, 4, 6, cfg.visual_embed_in_dim()]);
        let audio = CudaTensor::zeros(&[1, 5, cfg.in_audio_dim]);
        let text = CudaTensor::zeros(&[1, 7, cfg.in_text_dim]);
        let pooled = CudaTensor::zeros(&[1, cfg.in_text_dim2]);
        let (v, a) = dit
            .forward(&tiny_input(&visual, &audio, &text, &pooled))
            .unwrap();
        assert_eq!(v.shape, vec![1, 2, 4, 6, cfg.out_visual_dim]);
        assert_eq!(a.shape, vec![1, 5, cfg.out_audio_dim]);
    }

    #[test]
    fn tiny_forward_i2va_tail_and_padding_mask() {
        let cfg = Kandinsky6TransformerConfig::tiny();
        let dit = Kandinsky6Transformer::zeros(cfg.clone()).unwrap();
        // 3 latent frames (2 generated + reference tail at pos 0, type 1).
        let visual = CudaTensor::zeros(&[1, 3, 4, 4, cfg.visual_embed_in_dim()]);
        let audio = CudaTensor::zeros(&[1, 4, cfg.in_audio_dim]);
        let text = CudaTensor::zeros(&[1, 6, cfg.in_text_dim]);
        let pooled = CudaTensor::zeros(&[1, cfg.in_text_dim2]);
        let attend = [true, true, true, false, false, false];
        let mut input = tiny_input(&visual, &audio, &text, &pooled);
        input.text_attend = Some(&attend);
        input.visual_temporal_positions = Some(&[0, 1, 0]);
        input.visual_token_type_ids = Some(&[0, 0, 1]);
        let (v, a) = dit.forward(&input).unwrap();
        assert_eq!(v.shape, vec![1, 3, 4, 4, cfg.out_visual_dim]);
        assert_eq!(a.shape, vec![1, 4, cfg.out_audio_dim]);
        // Non-prefix mask takes the masked-SDPA path.
        let attend2 = [true, false, true, false, false, false];
        input.text_attend = Some(&attend2);
        let (v2, _) = dit.forward(&input).unwrap();
        assert_eq!(v2.shape, v.shape);
    }

    #[test]
    fn tiny_forward_rejects_bad_channels() {
        let cfg = Kandinsky6TransformerConfig::tiny();
        let dit = Kandinsky6Transformer::zeros(cfg.clone()).unwrap();
        let visual = CudaTensor::zeros(&[1, 1, 2, 2, cfg.in_visual_dim]);
        let audio = CudaTensor::zeros(&[1, 2, cfg.in_audio_dim]);
        let text = CudaTensor::zeros(&[1, 3, cfg.in_text_dim]);
        let pooled = CudaTensor::zeros(&[1, cfg.in_text_dim2]);
        assert!(dit
            .forward(&tiny_input(&visual, &audio, &text, &pooled))
            .is_err());
    }

    #[test]
    fn key_table_validation_names_missing() {
        let cfg = Kandinsky6TransformerConfig::tiny();
        let map = WeightMap::from_f32_tensors(Vec::new());
        let err = validate_key_table(&cfg, &map).unwrap_err();
        assert!(err.to_string().contains("missing"), "{err}");
    }
}
