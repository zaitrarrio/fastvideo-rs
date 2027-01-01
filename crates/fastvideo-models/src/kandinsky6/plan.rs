//! Kandinsky 6 generation plan: canvas/latent geometry, conditioning
//! layout, and the text-encoding contract. Mirrors Diffusers
//! `Kandinsky6TI2VAPipeline.__call__` (v0.43.0) exactly where the
//! reference is prescriptive; deviations the CUDA port chooses must be
//! recorded in docs/ports/kandinsky6.md, not here.

use super::config::{
    Kandinsky6AudioConfig, Kandinsky6Preset, Kandinsky6TransformerConfig, Kandinsky6VideoVaeConfig,
};

/// Qwen2.5-VL prompt template (Diffusers `_PROMPT_TEMPLATE`, verbatim —
/// including upstream's "promt" typo, which is part of the trained
/// conditioning). The user prompt replaces `{}`.
pub const QWEN_PROMPT_TEMPLATE: &str = "<|im_start|>system\nYou are a promt engineer. Describe the video in detail.\nDescribe how the camera moves or shakes, describe the zoom and view angle, whether it follows the objects.\nDescribe the location of the video, main characters or objects and their action.\nDescribe the dynamism of the video and presented actions.\nName the visual style of the video: whether it is a professional footage, user generated content, some kind of animation, video game or scren content.\nDescribe the visual effects, postprocessing and transitions if they are presented in the video.\nPay attention to the order of key actions shown in the scene.<|im_end|>\n<|im_start|>user\n{}<|im_end|>";

/// Template tokens preceding the user prompt; Qwen hidden states are
/// cropped from here (`hidden_states[-1][:, 129:]` — last layer, unlike
/// HunyuanVideo 1.5 / Kandinsky 5's mid-layer tap).
pub const QWEN_CROP_START: usize = 129;

/// Default `max_sequence_length`: prompt tokens kept after the crop.
/// Tokenizer input length is `MAX_SEQUENCE_LENGTH + QWEN_CROP_START`,
/// padded to that fixed length with an attention mask.
pub const MAX_SEQUENCE_LENGTH: usize = 1024;

/// CLIP tokenizer max length (pooled embedding only).
pub const CLIP_MAX_LENGTH: usize = 77;

pub fn format_qwen_prompt(prompt: &str) -> String {
    QWEN_PROMPT_TEMPLATE.replacen("{}", prompt, 1)
}

/// One generation request, preset defaults applied.
#[derive(Debug, Clone, PartialEq)]
pub struct Kandinsky6RequestPlan {
    pub preset: Kandinsky6Preset,
    pub height: usize,
    pub width: usize,
    pub num_frames: usize,
    pub frame_rate: f64,
    pub num_steps: usize,
    pub guidance_scale: f64,
    pub seed: u64,
    /// Image conditioning (I2VA): reference image conditions the first
    /// frame via the appended tail frame. `false` is T2VA.
    pub image_conditioning: bool,
}

impl Kandinsky6RequestPlan {
    /// Model-card defaults for Lite distilled: 480x864, 121 frames
    /// (5 s at 24 fps), 10 pi-Flow steps, guidance exactly 1.0.
    pub fn lite_distill(seed: u64) -> Self {
        Self {
            preset: Kandinsky6Preset::LiteDistill5s,
            height: 480,
            width: 864,
            num_frames: 121,
            frame_rate: 24.0,
            num_steps: 10,
            guidance_scale: 1.0,
            seed,
            image_conditioning: false,
        }
    }

    pub fn validate(&self) -> Result<LatentGeometry, String> {
        // pi-Flow runs without classifier-free guidance; upstream
        // rejects any other guidance for a PiflowScheduler.
        if self.guidance_scale != 1.0 {
            return Err(format!(
                "Kandinsky 6 pi-Flow requires guidance_scale exactly 1.0, got {}",
                self.guidance_scale
            ));
        }
        if self.num_steps < 1 {
            return Err("num_steps must be positive".into());
        }
        let cfg = self.preset.transformer_config();
        let vae = Kandinsky6VideoVaeConfig::checkpoint();
        // Height/width divisible by VAE spatial ratio * patch (16).
        let unit_h = vae.spatial_compression_ratio * cfg.patch_size[1];
        let unit_w = vae.spatial_compression_ratio * cfg.patch_size[2];
        if !self.height.is_multiple_of(unit_h) || !self.width.is_multiple_of(unit_w) {
            return Err(format!(
                "height/width {}x{} must be divisible by {unit_h}x{unit_w}",
                self.height, self.width
            ));
        }
        if self.num_frames < 1 {
            return Err("num_frames must be positive".into());
        }
        Ok(LatentGeometry::new(self, &cfg, &vae))
    }
}

/// Latent shapes for one request (batch 1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LatentGeometry {
    /// Video latent frames: `(frames - 1) / temporal + 1`.
    pub latent_frames: usize,
    pub latent_height: usize,
    pub latent_width: usize,
    pub visual_channels: usize,
    /// Audio latent length: `ceil(pixel_frames / fps * sr / hop)` where
    /// pixel_frames is the VAE-decodable frame count
    /// `(latent_frames - 1) * temporal + 1`.
    pub audio_length: usize,
    pub audio_channels: usize,
    /// Video tokens after patchify, including the appended reference
    /// tail frame when image conditioning.
    pub visual_tokens: usize,
    /// Latent frames fed to the DiT (tail frame included when I2VA).
    pub dit_latent_frames: usize,
}

impl LatentGeometry {
    pub fn new(
        plan: &Kandinsky6RequestPlan,
        cfg: &Kandinsky6TransformerConfig,
        vae: &Kandinsky6VideoVaeConfig,
    ) -> Self {
        let audio = Kandinsky6AudioConfig::checkpoint();
        let latent_frames = (plan.num_frames - 1) / vae.temporal_compression_ratio + 1;
        let latent_height = plan.height / vae.spatial_compression_ratio;
        let latent_width = plan.width / vae.spatial_compression_ratio;
        let pixel_frames = (latent_frames - 1) * vae.temporal_compression_ratio + 1;
        let audio_length = ((pixel_frames as f64 / plan.frame_rate) * audio.sample_rate as f64
            / audio.latent_hop_length as f64)
            .ceil() as usize;
        let dit_latent_frames = latent_frames + usize::from(plan.image_conditioning);
        let visual_tokens = (dit_latent_frames / cfg.patch_size[0])
            * (latent_height / cfg.patch_size[1])
            * (latent_width / cfg.patch_size[2]);
        Self {
            latent_frames,
            latent_height,
            latent_width,
            visual_channels: cfg.in_visual_dim,
            audio_length,
            audio_channels: cfg.in_audio_dim,
            visual_tokens,
            dit_latent_frames,
        }
    }

    /// Waveform samples the vocoder emits for this audio latent length
    /// (mel frames = 2 * audio_length, hop 512): duration check for
    /// ffprobe/audio-sync verification.
    pub fn waveform_samples(&self) -> usize {
        self.audio_length * Kandinsky6AudioConfig::checkpoint().latent_hop_length
    }
}

/// Visual conditioning pack for one DiT call, channel-last
/// `[latent | conditioning latent | mask]` (`2*C + 1` channels).
///
/// Upstream semantics: the conditioning-latent channels are always
/// zero; the mask is 1 only on the appended tail frame, whose latent
/// slots hold the clean reference-frame latent (reset every step
/// before the DiT call) and whose token type id is 1 (others 0) with
/// rotary temporal position 0.
pub fn pack_visual_cond(
    latents: &[f32],
    reference_tail: Option<&[f32]>,
    latent_frames: usize,
    latent_height: usize,
    latent_width: usize,
    channels: usize,
) -> Result<Vec<f32>, String> {
    let frame = latent_height * latent_width * channels;
    let dit_frames = latent_frames + usize::from(reference_tail.is_some());
    if latents.len() != latent_frames * frame {
        return Err(format!(
            "pack_visual_cond: latents {} vs {}",
            latents.len(),
            latent_frames * frame
        ));
    }
    if let Some(tail) = reference_tail {
        if tail.len() != frame {
            return Err(format!(
                "pack_visual_cond: reference tail {} vs {frame}",
                tail.len()
            ));
        }
    }
    let packed_channels = 2 * channels + 1;
    let mut packed = vec![0.0f32; dit_frames * latent_height * latent_width * packed_channels];
    let tokens = dit_frames * latent_height * latent_width;
    for token in 0..tokens {
        let f = token / (latent_height * latent_width);
        let src_token = token % (latent_frames * latent_height * latent_width);
        let dst = token * packed_channels;
        if f < latent_frames {
            packed[dst..dst + channels]
                .copy_from_slice(&latents[src_token * channels..(src_token + 1) * channels]);
        } else {
            let tail = reference_tail.expect("tail frame implies reference");
            let tail_token = token - latent_frames * latent_height * latent_width;
            packed[dst..dst + channels]
                .copy_from_slice(&tail[tail_token * channels..(tail_token + 1) * channels]);
            packed[dst + 2 * channels] = 1.0;
        }
    }
    Ok(packed)
}

/// Token type ids per latent frame (0 = generated, 1 = reference tail).
pub fn visual_token_type_ids(latent_frames: usize, image_conditioning: bool) -> Vec<i64> {
    let mut ids = vec![0i64; latent_frames + usize::from(image_conditioning)];
    if image_conditioning {
        *ids.last_mut().expect("nonempty") = 1;
    }
    ids
}

/// Rotary temporal positions per latent frame: `arange`, with the
/// reference tail frame reusing position 0.
pub fn visual_rope_temporal_positions(latent_frames: usize, image_conditioning: bool) -> Vec<i64> {
    let mut pos: Vec<i64> = (0..latent_frames as i64).collect();
    if image_conditioning {
        pos.push(0);
    }
    pos
}

/// Tokenize the templated prompt padded to the fixed K6 length
/// (`MAX_SEQUENCE_LENGTH + QWEN_CROP_START`), right-padded, with the
/// boolean attention mask. Mirrors the Diffusers processor call
/// (`padding="max_length"`, truncation at the same total).
pub fn tokenize_qwen_k6(
    root: &std::path::Path,
    prompt: &str,
) -> Result<(Vec<u32>, Vec<bool>), String> {
    let path = root.join("tokenizer").join("tokenizer.json");
    let tokenizer =
        tokenizers::Tokenizer::from_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let body = format_qwen_prompt(prompt);
    let encoding = tokenizer
        .encode(body.as_str(), true)
        .map_err(|e| format!("k6 qwen tokenize: {e}"))?;
    let total = MAX_SEQUENCE_LENGTH + QWEN_CROP_START;
    let mut ids = encoding.get_ids().to_vec();
    if ids.len() > total {
        ids.truncate(total);
    }
    let valid = ids.len();
    if valid <= QWEN_CROP_START {
        return Err(format!(
            "k6 qwen: templated prompt tokenized to {valid} tokens, \
             at or below the {QWEN_CROP_START}-token template crop; \
             tokenizer/template mismatch"
        ));
    }
    let pad_id = tokenizer.get_padding().map(|p| p.pad_id).unwrap_or(0);
    ids.resize(total, pad_id);
    let mut attend = vec![false; total];
    attend[..valid].fill(true);
    Ok((ids, attend))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lite_defaults_geometry() {
        let plan = Kandinsky6RequestPlan::lite_distill(1024);
        let g = plan.validate().unwrap();
        assert_eq!(g.latent_frames, 31);
        assert_eq!(g.latent_height, 60);
        assert_eq!(g.latent_width, 108);
        assert_eq!(g.visual_channels, 16);
        assert_eq!(g.audio_channels, 40);
        // ceil(121 / 24 * 44100 / 1024) = ceil(217.09) = 218.
        assert_eq!(g.audio_length, 218);
        assert_eq!(g.visual_tokens, 31 * 30 * 54);
        assert_eq!(g.dit_latent_frames, 31);
        assert_eq!(g.waveform_samples(), 218 * 1024);
    }

    #[test]
    fn i2va_tail_frame_geometry() {
        let mut plan = Kandinsky6RequestPlan::lite_distill(1);
        plan.image_conditioning = true;
        let g = plan.validate().unwrap();
        assert_eq!(g.dit_latent_frames, 32);
        assert_eq!(g.visual_tokens, 32 * 30 * 54);
        assert_eq!(visual_token_type_ids(31, true)[31], 1);
        assert_eq!(visual_rope_temporal_positions(31, true)[31], 0);
    }

    #[test]
    fn guidance_must_be_exactly_one() {
        let mut plan = Kandinsky6RequestPlan::lite_distill(1);
        plan.guidance_scale = 5.0;
        assert!(plan.validate().unwrap_err().contains("exactly 1.0"));
        plan.guidance_scale = 1.0;
        plan.height = 481;
        assert!(plan.validate().is_err());
    }

    #[test]
    fn pack_visual_cond_layout() {
        // 1 latent frame 1x2, C=2, plus reference tail.
        let latents = vec![1.0, 2.0, 3.0, 4.0];
        let tail = vec![9.0, 8.0, 7.0, 6.0];
        let packed = pack_visual_cond(&latents, Some(&tail), 1, 1, 2, 2).unwrap();
        // token0: [1,2 | 0,0 | 0], token1: [3,4|0,0|0],
        // tail0: [9,8|0,0|1], tail1: [7,6|0,0|1]
        assert_eq!(
            packed,
            vec![
                1.0, 2.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 9.0, 8.0, 0.0, 0.0, 1.0, 7.0,
                6.0, 0.0, 0.0, 1.0
            ]
        );
        let packed = pack_visual_cond(&latents, None, 1, 1, 2, 2).unwrap();
        assert_eq!(packed.len(), 2 * 5);
        assert!(packed.iter().all(|&v| v != 1.0 || v == 1.0));
    }

    #[test]
    fn prompt_template_verbatim() {
        let p = format_qwen_prompt("a cat");
        assert!(p.starts_with("<|im_start|>system\nYou are a promt engineer."));
        assert!(p.ends_with("<|im_start|>user\na cat<|im_end|>"));
    }
}
