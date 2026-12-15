//! Kandinsky 6 dual text encode: Qwen2.5-VL last layer + CLIP-L pooled.
//!
//! Diffusers `Kandinsky6TI2VAPipeline._get_prompt_embeds`: the prompt
//! is wrapped in the fixed K6 template (verbatim in
//! `fastvideo_models::kandinsky6::plan`, "promt" typo included),
//! tokenized padded to `MAX_SEQUENCE_LENGTH + QWEN_CROP_START`
//! (1024 + 129), run through Qwen2.5-VL, and the **last** hidden layer
//! (`hidden_states[-1]`, i.e. after the final norm — tap `num_layers`
//! in `crate::llm` numbering) is cropped from token 129. The boolean
//! padding mask over the cropped span rides along for the DiT.
//!
//! This differs from the Kandinsky 5 / HunyuanVideo 1.5 path on all
//! three axes (template, tap, padding), so it is its own encode entry
//! reusing the same `crate::llm` decoder and CLIP tower. The bundle's
//! `text_encoder/` is the full `Qwen2_5_VLForConditionalGeneration`
//! checkpoint; both key layouts (`model.language_model.*` and the
//! text-only `model.*`) are probed, as in `crate::text_encode`.
//! Vision-tower tensors in the checkpoint are simply never read
//! (text-only conditioning; `expand_prompts` is out of scope).

use std::path::Path;

use fastvideo_models::kandinsky5::tokenize_clip_at;
use fastvideo_models::kandinsky6::plan::{
    tokenize_qwen_k6, CLIP_MAX_LENGTH, MAX_SEQUENCE_LENGTH, QWEN_CROP_START,
};

use crate::kandinsky5::clip_text::{ClipTextConfig, ClipTextModel};
use crate::llm::{self, DecoderConfig};
use crate::rt::tensor::{CudaTensor, Result, TensorError};
use crate::rt::weights::WeightMap;

fn msg(s: impl Into<String>) -> TensorError {
    TensorError::Message(s.into())
}

/// Dual conditioning for one prompt.
#[derive(Debug)]
pub struct Kandinsky6TextConditioning {
    /// Qwen last-layer embeds `[1, MAX_SEQUENCE_LENGTH, 3584]`.
    pub qwen: CudaTensor,
    /// Padding mask over the Qwen span (`true` = real token).
    pub qwen_attend: Vec<bool>,
    /// CLIP pooled `[1, 768]`.
    pub clip_pooled: CudaTensor,
}

/// Qwen config with the checkpoint's key layout probed.
fn qwen_cfg_for(map: &WeightMap) -> DecoderConfig {
    let mut cfg = DecoderConfig::qwen25_vl_7b_text();
    if map.contains("model.language_model.embed_tokens.weight") {
        cfg.layer_prefix = "model.language_model.layers".into();
        cfg.embed_key = "model.language_model.embed_tokens.weight".into();
        cfg.final_norm_key = "model.language_model.norm.weight".into();
    }
    cfg
}

/// Encode one prompt from the bundle root (`tokenizer/` +
/// `text_encoder/` + `tokenizer_2/` + `text_encoder_2/`).
pub fn encode_prompt(root: &Path, prompt: &str) -> Result<Kandinsky6TextConditioning> {
    let (ids, attend) = tokenize_qwen_k6(root, prompt).map_err(msg)?;
    let map = WeightMap::open(&root.join("text_encoder")).map_err(|e| msg(e.to_string()))?;
    let cfg = qwen_cfg_for(&map);
    // Last hidden layer = tap num_layers (post final norm).
    let tap = cfg.num_layers();
    let positions: Vec<u32> = (0..ids.len() as u32).collect();
    let mut taps = llm::hidden_states(&map, &cfg, &ids, &positions, &attend, &[tap])?;
    let hidden = taps
        .pop()
        .ok_or_else(|| msg("k6 qwen: decoder returned no hidden state"))?;
    let seq = hidden.shape.get(1).copied().unwrap_or(0);
    if seq != ids.len() {
        return Err(msg(format!(
            "k6 qwen: hidden seq {seq} vs ids {}",
            ids.len()
        )));
    }
    let qwen = hidden.narrow(1, QWEN_CROP_START, MAX_SEQUENCE_LENGTH)?;
    let qwen_attend = attend[QWEN_CROP_START..].to_vec();
    debug_assert_eq!(qwen_attend.len(), MAX_SEQUENCE_LENGTH);

    // CLIP pooled (required: no silent zeros when the tower is staged).
    let clip_cfg = ClipTextConfig::vit_l_14();
    let clip_ids = tokenize_clip_at(root, "tokenizer_2", prompt, CLIP_MAX_LENGTH).map_err(msg)?;
    let clip_map = WeightMap::open(&root.join("text_encoder_2")).map_err(|e| msg(e.to_string()))?;
    let clip = ClipTextModel::load(&clip_map, clip_cfg)?;
    let clip_pooled = clip.encode_pooled(&clip_ids)?;

    Ok(Kandinsky6TextConditioning {
        qwen,
        qwen_attend,
        clip_pooled,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_and_length_constants() {
        assert_eq!(QWEN_CROP_START, 129);
        assert_eq!(MAX_SEQUENCE_LENGTH, 1024);
        assert_eq!(CLIP_MAX_LENGTH, 77);
    }

    #[test]
    fn missing_tokenizer_errors() {
        let err = tokenize_qwen_k6(Path::new("/nonexistent-kandinsky6"), "a cat").unwrap_err();
        assert!(err.to_string().contains("tokenizer.json"), "{err}");
    }
}
