//! Whisper-tiny encoder (HF `WhisperModel.encoder`, transformers 4.39.2),
//! encoder only: conv stem, learned positions, 4 pre-LN layers, final LN.
//!
//! MuseTalk uses **all five** hidden states (upstream
//! `output_hidden_states=True`, stacked on dim 2): the embedding output,
//! the outputs of layers 0-2 as-is, and layer 3's output after the final
//! LayerNorm. That is HF's exact append order and is load-bearing.
//!
//! Keys are verbatim `encoder.*` from the WhisperModel state_dict (the
//! fetch script slices the encoder out of `whisper/pytorch_model.bin` and
//! keeps the prefix). A prefix-less map (`conv1.weight`, ...) is also
//! accepted, detected once at load. `encoder.embed_positions.weight` is
//! `[1500, 384]`; `self_attn.k_proj` has **no bias** (HF WhisperAttention),
//! q/v/out do. Activations are exact GELU (`F.gelu`, config `gelu`).

use super::audio::{AUDIO_DIM, HIDDEN_LAYERS, MEL_BINS, MEL_FRAMES};
use super::layers::{attention, linear, msg, weight, Conv1d, LayerNorm};
use crate::rt::nn::Linear;
use crate::rt::tensor::{CudaTensor, Result};
use crate::rt::weights::WeightMap;

const D: usize = AUDIO_DIM; // 384
const HEADS: usize = 6;
const LAYERS: usize = 4;
const FFN: usize = 1536;
const POSITIONS: usize = 1500;

struct EncoderLayer {
    self_attn_layer_norm: LayerNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    final_layer_norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

impl EncoderLayer {
    fn load(map: &WeightMap, prefix: &str) -> Result<Self> {
        Ok(Self {
            self_attn_layer_norm: LayerNorm::load(
                map,
                &format!("{prefix}.self_attn_layer_norm"),
                D,
                1e-5,
            )?,
            q_proj: linear(map, &format!("{prefix}.self_attn.q_proj"), D, D, true)?,
            // HF WhisperAttention: k_proj bias=False.
            k_proj: linear(map, &format!("{prefix}.self_attn.k_proj"), D, D, false)?,
            v_proj: linear(map, &format!("{prefix}.self_attn.v_proj"), D, D, true)?,
            out_proj: linear(map, &format!("{prefix}.self_attn.out_proj"), D, D, true)?,
            final_layer_norm: LayerNorm::load(map, &format!("{prefix}.final_layer_norm"), D, 1e-5)?,
            fc1: linear(map, &format!("{prefix}.fc1"), D, FFN, true)?,
            fc2: linear(map, &format!("{prefix}.fc2"), FFN, D, true)?,
        })
    }

    fn forward(&self, xs: &CudaTensor) -> Result<CudaTensor> {
        let h = self.self_attn_layer_norm.forward(xs)?;
        let q = self.q_proj.forward(&h)?;
        let k = self.k_proj.forward(&h)?;
        let v = self.v_proj.forward(&h)?;
        let attn = attention(&q, &k, &v, HEADS)?;
        let xs = xs.add(&self.out_proj.forward(&attn)?)?;
        let h = self.final_layer_norm.forward(&xs)?;
        let h = self.fc2.forward(&self.fc1.forward(&h)?.gelu_erf())?;
        xs.add(&h)
    }
}

pub struct WhisperEncoder {
    conv1: Conv1d,
    conv2: Conv1d,
    embed_positions: CudaTensor, // [1, 1500, 384]
    layers: Vec<EncoderLayer>,
    layer_norm: LayerNorm,
}

impl WhisperEncoder {
    pub fn load(map: &WeightMap) -> Result<Self> {
        // Verbatim `encoder.*` preferred; prefix-less slice accepted.
        let p = if map.contains("encoder.conv1.weight") {
            "encoder."
        } else if map.contains("conv1.weight") {
            ""
        } else {
            return Err(msg(
                "MuseTalk whisper: neither encoder.conv1.weight nor conv1.weight present",
            ));
        };
        let pos = weight(map, &format!("{p}embed_positions.weight"), &[POSITIONS, D])?
            .reshape(vec![1, POSITIONS, D])?;
        Ok(Self {
            conv1: Conv1d::load(map, &format!("{p}conv1"), MEL_BINS, D, 3, 1, 1)?,
            conv2: Conv1d::load(map, &format!("{p}conv2"), D, D, 3, 2, 1)?,
            embed_positions: pos,
            layers: (0..LAYERS)
                .map(|i| EncoderLayer::load(map, &format!("{p}layers.{i}")))
                .collect::<Result<Vec<_>>>()?,
            layer_norm: LayerNorm::load(map, &format!("{p}layer_norm"), D, 1e-5)?,
        })
    }

    /// One 30 s mel segment `[80 * 3000]` -> stacked hidden states
    /// `[1500, 5, 384]` flattened (position-major, then layer), on host.
    /// The caller trims/concatenates segments (audio.rs windowing).
    pub fn encode_segment(&self, mel: &[f32]) -> Result<Vec<f32>> {
        if mel.len() != MEL_BINS * MEL_FRAMES {
            return Err(msg(format!(
                "MuseTalk whisper: mel {} values, want {}",
                mel.len(),
                MEL_BINS * MEL_FRAMES
            )));
        }
        let x = CudaTensor::from_vec(mel.to_vec(), vec![1, MEL_BINS, MEL_FRAMES])?;
        let x = self.conv1.forward(&x)?.gelu_erf();
        let x = self.conv2.forward(&x)?.gelu_erf(); // [1, 384, 1500]
        if x.shape != [1, D, POSITIONS] {
            return Err(msg(format!("MuseTalk whisper stem {:?}", x.shape)));
        }
        let mut h = x.transpose(1, 2)?.add(&self.embed_positions)?;
        // HF append order: embedding, L0, L1, L2 outputs, then final-LN(L3).
        let mut stack = vec![0.0f32; POSITIONS * HIDDEN_LAYERS * D];
        let mut put = |layer: usize, t: &CudaTensor| -> Result<()> {
            let host = t.host_cow()?;
            for pos in 0..POSITIONS {
                let dst = (pos * HIDDEN_LAYERS + layer) * D;
                stack[dst..dst + D].copy_from_slice(&host[pos * D..(pos + 1) * D]);
            }
            Ok(())
        };
        put(0, &h)?;
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h)?;
            if i + 1 < LAYERS {
                put(i + 1, &h)?;
            }
        }
        let h = self.layer_norm.forward(&h)?;
        put(HIDDEN_LAYERS - 1, &h)?;
        Ok(stack)
    }
}
