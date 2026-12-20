//! Small building blocks shared by the MuseTalk modules (all device ops,
//! host fallback through `CudaTensor` exactly as in `mmaudio::layers`).
//!
//! Weight keys are the upstream state_dict keys verbatim (see
//! `docs/ports/musetalk.md` / the fetch script): diffusers naming for the
//! UNet and SD-VAE, `encoder.*` for Whisper-tiny, `cp.*`/`ffm.*`/`conv_out.*`
//! for BiSeNet. Nothing is renamed at load; a missing or mis-shaped key is a
//! loud error from `cuda_tensor_shaped`, never a silent zero.

use crate::rt::nn::Linear;
use crate::rt::sdpa::{sdpa, Plan};
use crate::rt::tensor::{CudaTensor, Result, TensorError};
use crate::rt::weights::{cuda_tensor_shaped, join_key, WeightMap};

pub(crate) fn msg(s: impl Into<String>) -> TensorError {
    TensorError::Message(s.into())
}

/// A weight kept on the device only (mmaudio::layers::pinned).
pub(crate) fn pinned(data: Vec<f32>, shape: Vec<usize>) -> Result<CudaTensor> {
    let mut t = CudaTensor::from_vec(data, shape)?;
    t.pin_device()?;
    Ok(t)
}

pub(crate) fn host_values(map: &WeightMap, key: &str, shape: &[usize]) -> Result<Vec<f32>> {
    Ok(cuda_tensor_shaped(map, key, shape)?
        .host_cow()?
        .into_owned())
}

pub(crate) fn weight(map: &WeightMap, key: &str, shape: &[usize]) -> Result<CudaTensor> {
    pinned(host_values(map, key, shape)?, shape.to_vec())
}

pub(crate) fn linear(
    map: &WeightMap,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    bias: bool,
) -> Result<Linear> {
    Linear::load(map, prefix, in_dim, out_dim, bias)
}

pub(crate) fn relu(x: &CudaTensor) -> CudaTensor {
    // rt::taehv's relu: clamp is the device unary for it.
    x.clamp(0.0, f32::INFINITY)
}

/// `nn.Conv2d`, square kernel, symmetric padding. `bias` states what the
/// checkpoint must contain: a missing expected bias is an error, and an
/// unexpected one is not read (BiSeNet convs are bias-free upstream).
pub(crate) struct Conv2d {
    pub weight: CudaTensor,
    pub bias: Option<CudaTensor>,
    pub stride: usize,
    pub padding: usize,
}

impl Conv2d {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        map: &WeightMap,
        prefix: &str,
        cin: usize,
        cout: usize,
        k: usize,
        stride: usize,
        padding: usize,
        bias: bool,
    ) -> Result<Self> {
        Ok(Self {
            weight: weight(map, &join_key(prefix, "weight"), &[cout, cin, k, k])?,
            bias: if bias {
                Some(weight(map, &join_key(prefix, "bias"), &[cout])?)
            } else {
                None
            },
            stride,
            padding,
        })
    }

    #[cfg(test)]
    pub fn zeros(cin: usize, cout: usize, k: usize, stride: usize, padding: usize) -> Self {
        Self {
            weight: pinned(vec![0.0; cout * cin * k * k], vec![cout, cin, k, k]).expect("conv w"),
            bias: Some(pinned(vec![0.0; cout], vec![cout]).expect("conv b")),
            stride,
            padding,
        }
    }

    #[cfg(test)]
    pub fn from_host(
        w: Vec<f32>,
        b: Option<Vec<f32>>,
        cin: usize,
        cout: usize,
        k: usize,
        stride: usize,
        padding: usize,
    ) -> Result<Self> {
        Ok(Self {
            weight: pinned(w, vec![cout, cin, k, k])?,
            bias: match b {
                Some(b) => Some(pinned(b, vec![cout])?),
                None => None,
            },
            stride,
            padding,
        })
    }

    pub fn forward(&self, xs: &CudaTensor) -> Result<CudaTensor> {
        xs.conv2d(&self.weight, self.bias.as_ref(), self.padding, self.stride)
    }

    /// diffusers `Downsample2D(padding=0)` (the SD-VAE encoder): asymmetric
    /// zero pad `(0, 1, 0, 1)` (right/bottom only), then a stride-2 conv
    /// with no padding. NOT the UNet's `downsample_padding=1` symmetric pad.
    /// The stored `padding` must be 0 for this entry point.
    pub fn forward_vae_downsample(&self, xs: &CudaTensor) -> Result<CudaTensor> {
        if self.padding != 0 || self.stride != 2 {
            return Err(msg("vae downsample conv must be stride 2, padding 0"));
        }
        let x = xs.pad_zeros(2, 0, 1)?.pad_zeros(3, 0, 1)?;
        x.conv2d(&self.weight, self.bias.as_ref(), 0, 2)
    }
}

/// `nn.Conv1d` (Whisper stem), `[N, C, L] -> [N, C_out, L']`.
pub(crate) struct Conv1d {
    pub weight: CudaTensor,
    pub bias: Option<CudaTensor>,
    pub stride: usize,
    pub padding: usize,
}

impl Conv1d {
    pub fn load(
        map: &WeightMap,
        prefix: &str,
        cin: usize,
        cout: usize,
        k: usize,
        stride: usize,
        padding: usize,
    ) -> Result<Self> {
        Ok(Self {
            weight: weight(map, &join_key(prefix, "weight"), &[cout, cin, k])?,
            bias: Some(weight(map, &join_key(prefix, "bias"), &[cout])?),
            stride,
            padding,
        })
    }

    pub fn forward(&self, xs: &CudaTensor) -> Result<CudaTensor> {
        xs.conv1d(
            &self.weight,
            self.bias.as_ref(),
            self.padding,
            self.stride,
            1,
            1,
        )
    }
}

/// GroupNorm over NCHW via the rt kernel (groups/eps/affine as diffusers).
pub(crate) struct GroupNorm {
    pub weight: CudaTensor,
    pub bias: CudaTensor,
    pub groups: usize,
    pub eps: f32,
}

impl GroupNorm {
    pub fn load(
        map: &WeightMap,
        prefix: &str,
        channels: usize,
        groups: usize,
        eps: f32,
    ) -> Result<Self> {
        if !channels.is_multiple_of(groups) {
            return Err(msg(format!(
                "group_norm {prefix}: {channels} channels in {groups} groups"
            )));
        }
        Ok(Self {
            weight: weight(map, &join_key(prefix, "weight"), &[channels])?,
            bias: weight(map, &join_key(prefix, "bias"), &[channels])?,
            groups,
            eps,
        })
    }

    #[cfg(test)]
    pub fn zeros(channels: usize, groups: usize, eps: f32) -> Self {
        Self {
            weight: pinned(vec![1.0; channels], vec![channels]).expect("gn w"),
            bias: pinned(vec![0.0; channels], vec![channels]).expect("gn b"),
            groups,
            eps,
        }
    }

    /// `silu` folds the activation that follows every ResNet norm here.
    pub fn forward(&self, xs: &CudaTensor, silu: bool) -> Result<CudaTensor> {
        xs.group_norm(self.groups, &self.weight, &self.bias, self.eps, silu)
    }
}

/// LayerNorm over the last dim (transformer blocks, Whisper).
pub(crate) struct LayerNorm {
    pub weight: CudaTensor,
    pub bias: CudaTensor,
    pub eps: f32,
}

impl LayerNorm {
    pub fn load(map: &WeightMap, prefix: &str, dim: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: weight(map, &join_key(prefix, "weight"), &[dim])?,
            bias: weight(map, &join_key(prefix, "bias"), &[dim])?,
            eps,
        })
    }

    pub fn forward(&self, xs: &CudaTensor) -> Result<CudaTensor> {
        xs.layer_norm(self.eps, Some(&self.weight), Some(&self.bias))
    }
}

/// Eval-mode BatchNorm2d folded to a per-channel scale/shift at load:
/// `y = x * (w / sqrt(var + eps)) + (b - mean * w / sqrt(var + eps))`,
/// eps = 1e-5 (PyTorch default; BiSeNet/ResNet18 do not override it).
/// `num_batches_tracked` in the checkpoint is not read.
pub(crate) struct BatchNorm {
    scale: CudaTensor, // [1, C, 1, 1]
    shift: CudaTensor, // [1, C, 1, 1]
}

impl BatchNorm {
    pub fn load(map: &WeightMap, prefix: &str, channels: usize) -> Result<Self> {
        let w = host_values(map, &join_key(prefix, "weight"), &[channels])?;
        let b = host_values(map, &join_key(prefix, "bias"), &[channels])?;
        let mean = host_values(map, &join_key(prefix, "running_mean"), &[channels])?;
        let var = host_values(map, &join_key(prefix, "running_var"), &[channels])?;
        let mut scale = Vec::with_capacity(channels);
        let mut shift = Vec::with_capacity(channels);
        for c in 0..channels {
            let s = w[c] / (var[c] + 1e-5).sqrt();
            scale.push(s);
            shift.push(b[c] - mean[c] * s);
        }
        Ok(Self {
            scale: pinned(scale, vec![1, channels, 1, 1])?,
            shift: pinned(shift, vec![1, channels, 1, 1])?,
        })
    }

    pub fn forward(&self, xs: &CudaTensor) -> Result<CudaTensor> {
        xs.mul(&self.scale)?.add(&self.shift)
    }
}

/// diffusers `ResnetBlock2D`: GN-SiLU-conv, optional timestep projection
/// added, GN-SiLU-conv, 1x1 shortcut when channels change. Used by the
/// UNet (eps 1e-5, with `time_emb_proj`) and the SD-VAE (eps 1e-6, without).
pub(crate) struct ResnetBlock2d {
    norm1: GroupNorm,
    conv1: Conv2d,
    time_emb_proj: Option<Linear>,
    norm2: GroupNorm,
    conv2: Conv2d,
    skip: Option<Conv2d>,
}

impl ResnetBlock2d {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        map: &WeightMap,
        prefix: &str,
        cin: usize,
        cout: usize,
        groups: usize,
        eps: f32,
        temb_dim: Option<usize>,
    ) -> Result<Self> {
        Ok(Self {
            norm1: GroupNorm::load(map, &join_key(prefix, "norm1"), cin, groups, eps)?,
            conv1: Conv2d::load(map, &join_key(prefix, "conv1"), cin, cout, 3, 1, 1, true)?,
            time_emb_proj: match temb_dim {
                Some(d) => Some(linear(
                    map,
                    &join_key(prefix, "time_emb_proj"),
                    d,
                    cout,
                    true,
                )?),
                None => None,
            },
            norm2: GroupNorm::load(map, &join_key(prefix, "norm2"), cout, groups, eps)?,
            conv2: Conv2d::load(map, &join_key(prefix, "conv2"), cout, cout, 3, 1, 1, true)?,
            skip: if cin != cout {
                Some(Conv2d::load(
                    map,
                    &join_key(prefix, "conv_shortcut"),
                    cin,
                    cout,
                    1,
                    1,
                    0,
                    true,
                )?)
            } else {
                None
            },
        })
    }

    #[cfg(test)]
    pub fn zeros(cin: usize, cout: usize, groups: usize, eps: f32) -> Self {
        Self {
            norm1: GroupNorm::zeros(cin, groups, eps),
            conv1: Conv2d::zeros(cin, cout, 3, 1, 1),
            time_emb_proj: None,
            norm2: GroupNorm::zeros(cout, groups, eps),
            conv2: Conv2d::zeros(cout, cout, 3, 1, 1),
            skip: (cin != cout).then(|| Conv2d::zeros(cin, cout, 1, 1, 0)),
        }
    }

    /// `temb` is the host timestep embedding `[temb_dim]` for t=0 (the same
    /// for every batch row; MuseTalk runs a single step at t=0). It is
    /// SiLU'd, projected, and broadcast over the batch, as diffusers does:
    /// `hidden + time_emb_proj(silu(temb))[:, :, None, None]`.
    pub fn forward(&self, xs: &CudaTensor, temb: Option<&[f32]>) -> Result<CudaTensor> {
        let mut h = self.conv1.forward(&self.norm1.forward(xs, true)?)?;
        match (&self.time_emb_proj, temb) {
            (Some(proj), Some(t)) => {
                let b = xs.shape[0];
                let cout = h.shape[1];
                let mut rows = Vec::with_capacity(b * t.len());
                for _ in 0..b {
                    rows.extend_from_slice(t);
                }
                let t = CudaTensor::from_vec(rows, vec![b, t.len()])?.silu();
                let t = proj.forward(&t)?.reshape(vec![b, cout, 1, 1])?;
                h = h.add(&t)?;
            }
            (None, None) => {}
            _ => return Err(msg("resnet temb presence does not match its weights")),
        }
        let h = self.conv2.forward(&self.norm2.forward(&h, true)?)?;
        match &self.skip {
            Some(c) => c.forward(xs)?.add(&h),
            None => xs.add(&h),
        }
    }
}

/// Scaled dot-product attention over sequence tensors: q `[B, Sq, D]`,
/// k/v `[B, Sk, Dkv]` with `Dkv` split into `heads` (D must equal Dkv in
/// every MuseTalk use; cross-attention projects 384 -> D first).
/// Scale is the rt default `1/sqrt(head_dim)`, as diffusers/Whisper.
pub(crate) fn attention(
    q: &CudaTensor,
    k: &CudaTensor,
    v: &CudaTensor,
    heads: usize,
) -> Result<CudaTensor> {
    let [b, sq, d] = q.shape[..] else {
        return Err(msg(format!("attention q {:?}", q.shape)));
    };
    let [bk, sk, dk] = k.shape[..] else {
        return Err(msg(format!("attention k {:?}", k.shape)));
    };
    if bk != b || dk != d || v.shape != [b, sk, d] || d % heads != 0 {
        return Err(msg(format!(
            "attention shapes q {:?} k {:?} v {:?} heads {heads}",
            q.shape, k.shape, v.shape
        )));
    }
    let hd = d / heads;
    let split = |x: &CudaTensor, s: usize| -> Result<CudaTensor> {
        x.reshape(vec![b, s, heads, hd])?.permute(&[0, 2, 1, 3])
    };
    let o = sdpa(
        &split(q, sq)?,
        &split(k, sk)?,
        &split(v, sk)?,
        &Plan::dense(None),
    )?;
    o.permute(&[0, 2, 1, 3])?.reshape(vec![b, sq, d])
}

/// diffusers VAE mid-block `AttentionBlock`: GN(32, eps 1e-6) -> single-head
/// self-attention over spatial positions, residual. Checkpoint keys are
/// the old diffusers naming query/key/value/proj_attn (verified against
/// sd-vae-ft-mse on the first fetch, 2026-12-13), not to_q/to_out.0.
/// Mirrors `flux2::vae::SpatialAttention` (private there, copied here).
pub(crate) struct SpatialAttention {
    norm: GroupNorm,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
}

impl SpatialAttention {
    pub fn load(map: &WeightMap, prefix: &str, channels: usize) -> Result<Self> {
        Ok(Self {
            norm: GroupNorm::load(
                map,
                &join_key(prefix, "group_norm"),
                channels,
                32.min(channels),
                1e-6,
            )?,
            to_q: linear(map, &join_key(prefix, "query"), channels, channels, true)?,
            to_k: linear(map, &join_key(prefix, "key"), channels, channels, true)?,
            to_v: linear(map, &join_key(prefix, "value"), channels, channels, true)?,
            to_out: linear(
                map,
                &join_key(prefix, "proj_attn"),
                channels,
                channels,
                true,
            )?,
        })
    }

    pub fn forward(&self, xs: &CudaTensor) -> Result<CudaTensor> {
        let [b, c, h, w] = xs.shape[..] else {
            return Err(msg(format!("spatial attention {:?}", xs.shape)));
        };
        let n = self.norm.forward(xs, false)?;
        let seq = n.reshape(vec![b, c, h * w])?.transpose(1, 2)?;
        let q = self.to_q.forward(&seq)?;
        let k = self.to_k.forward(&seq)?;
        let v = self.to_v.forward(&seq)?;
        let out = attention(&q, &k, &v, 1)?;
        let out = self
            .to_out
            .forward(&out)?
            .transpose(1, 2)?
            .reshape(vec![b, c, h, w])?;
        xs.add(&out)
    }
}

/// Global average pool `[B, C, H, W] -> [B, C, 1, 1]` on the host (no rt
/// pool op exists; BiSeNet's ARM/FFM pools are <= 512x16x16, and the
/// result feeds a 1x1 conv). Documented host trip, not a silent fallback
/// for a device op that exists.
pub(crate) fn global_avg_pool(xs: &CudaTensor) -> Result<CudaTensor> {
    let [b, c, h, w] = xs.shape[..] else {
        return Err(msg(format!("global_avg_pool {:?}", xs.shape)));
    };
    let host = xs.host_cow()?;
    let hw = h * w;
    let mut out = vec![0.0f32; b * c];
    for (i, o) in out.iter_mut().enumerate() {
        *o = host[i * hw..(i + 1) * hw].iter().sum::<f32>() / hw as f32;
    }
    CudaTensor::from_vec(out, vec![b, c, 1, 1])
}

/// `F.max_pool2d(kernel=3, stride=2, padding=1)` on the host (BiSeNet
/// ResNet18 stem; no rt pool op). Padding cells never win the max.
pub(crate) fn max_pool3_stride2(xs: &CudaTensor) -> Result<CudaTensor> {
    let [b, c, h, w] = xs.shape[..] else {
        return Err(msg(format!("max_pool {:?}", xs.shape)));
    };
    let (oh, ow) = (h.div_ceil(2), w.div_ceil(2));
    let host = xs.host_cow()?;
    let mut out = vec![f32::NEG_INFINITY; b * c * oh * ow];
    for bc in 0..b * c {
        let src = &host[bc * h * w..(bc + 1) * h * w];
        let dst = &mut out[bc * oh * ow..(bc + 1) * oh * ow];
        for oy in 0..oh {
            for ox in 0..ow {
                let mut m = f32::NEG_INFINITY;
                for dy in 0..3isize {
                    let y = oy as isize * 2 + dy - 1;
                    if y < 0 || y >= h as isize {
                        continue;
                    }
                    for dx in 0..3isize {
                        let x = ox as isize * 2 + dx - 1;
                        if x < 0 || x >= w as isize {
                            continue;
                        }
                        m = m.max(src[y as usize * w + x as usize]);
                    }
                }
                dst[oy * ow + ox] = m;
            }
        }
    }
    CudaTensor::from_vec(out, vec![b, c, oh, ow])
}
