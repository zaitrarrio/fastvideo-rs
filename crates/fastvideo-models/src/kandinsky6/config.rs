//! Kandinsky 6.0 host configs. Spec: docs/ports/kandinsky6.md.
//!
//! Values are the checkpoint's own `transformer/config.json` /
//! `scheduler/scheduler_config.json` (Lite distilled, Hub revision
//! `4c487e8b4aeeb9059e5a77905aa2ddb59ec28f81`, read 2026-12-14), not the
//! Diffusers class defaults (which describe the Pro shape).

use serde::Deserialize;

/// Hub recipe. Only Lite pi-Flow distilled is registered in this lane;
/// Pro / base flow-matching / VSR are follow-ons (the config struct is
/// already shape-generic so they land as new presets, not new code).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kandinsky6Preset {
    LiteDistill5s,
}

impl Kandinsky6Preset {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LiteDistill5s => "k6_lite_distill_5s",
        }
    }

    pub fn hub_id(self) -> &'static str {
        match self {
            Self::LiteDistill5s => "kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers",
        }
    }

    /// DiT parameter count, DiT-only (text encoders / VAEs excluded, per
    /// the reporting rule). HF safetensors metadata for the Lite
    /// distilled transformer: 3,165,348,624 BF16 + 12,639,488 F32.
    pub fn dit_params(self) -> u64 {
        match self {
            Self::LiteDistill5s => 3_177_988_112,
        }
    }

    pub fn transformer_config(self) -> Kandinsky6TransformerConfig {
        match self {
            Self::LiteDistill5s => Kandinsky6TransformerConfig::lite_distill(),
        }
    }

    pub fn piflow_config(self) -> super::piflow::PiflowConfig {
        match self {
            Self::LiteDistill5s => super::piflow::PiflowConfig::lite_distill(),
        }
    }
}

/// `Kandinsky6Transformer3DModel` config (CrossDiT: video + audio streams).
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Kandinsky6TransformerConfig {
    pub in_visual_dim: usize,
    pub out_visual_dim: usize,
    pub in_text_dim: usize,
    pub in_text_dim2: usize,
    pub time_dim: usize,
    pub patch_size: [usize; 3],
    pub model_dim: usize,
    pub ff_dim: usize,
    pub num_text_blocks: usize,
    pub num_visual_blocks: usize,
    pub axes_dims: [usize; 3],
    pub visual_cond: bool,
    pub in_audio_dim: usize,
    pub out_audio_dim: usize,
    pub model_dim_a: usize,
    pub time_dim_a: usize,
    pub ff_dim_a: usize,
    pub axes_dims_a: [usize; 3],
    pub audio_freqs_scaling: f64,
    pub scale_factor: [f64; 3],
    pub text_token_padding: bool,
    pub ca_rope: bool,
    pub cross_gates: bool,
    pub fix_modulation: bool,
    pub visual_token_type_num_embeddings: usize,
    #[serde(default)]
    pub is_multimodal: bool,
}

impl Kandinsky6TransformerConfig {
    /// Lite pi-Flow distilled `transformer/config.json`, verbatim.
    pub fn lite_distill() -> Self {
        Self {
            in_visual_dim: 16,
            out_visual_dim: 160,
            in_text_dim: 3584,
            in_text_dim2: 768,
            time_dim: 512,
            patch_size: [1, 2, 2],
            model_dim: 1792,
            ff_dim: 7168,
            num_text_blocks: 2,
            num_visual_blocks: 32,
            axes_dims: [16, 24, 24],
            visual_cond: true,
            in_audio_dim: 40,
            out_audio_dim: 400,
            model_dim_a: 896,
            time_dim_a: 512,
            ff_dim_a: 3584,
            axes_dims_a: [16, 24, 24],
            audio_freqs_scaling: 0.144,
            scale_factor: [1.0, 2.0, 2.0],
            text_token_padding: true,
            ca_rope: true,
            cross_gates: true,
            fix_modulation: true,
            visual_token_type_num_embeddings: 2,
            is_multimodal: true,
        }
    }

    /// Tiny CrossDiT for host unit tests: same flag set and pi-Flow
    /// grid widening as Lite distilled, small widths. Video heads
    /// 32/16=2, audio heads 16/16=1.
    pub fn tiny() -> Self {
        Self {
            in_visual_dim: 4,
            out_visual_dim: 40,
            in_text_dim: 16,
            in_text_dim2: 8,
            time_dim: 16,
            patch_size: [1, 2, 2],
            model_dim: 32,
            ff_dim: 64,
            num_text_blocks: 1,
            num_visual_blocks: 2,
            axes_dims: [4, 4, 8],
            visual_cond: true,
            in_audio_dim: 4,
            out_audio_dim: 40,
            model_dim_a: 16,
            time_dim_a: 16,
            ff_dim_a: 32,
            axes_dims_a: [4, 4, 8],
            audio_freqs_scaling: 0.144,
            scale_factor: [1.0, 2.0, 2.0],
            text_token_padding: true,
            ca_rope: true,
            cross_gates: true,
            fix_modulation: true,
            visual_token_type_num_embeddings: 2,
            is_multimodal: true,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.axes_dims.iter().sum()
    }

    pub fn head_dim_a(&self) -> usize {
        self.axes_dims_a.iter().sum()
    }

    pub fn num_heads(&self) -> usize {
        self.model_dim / self.head_dim()
    }

    pub fn num_heads_a(&self) -> usize {
        self.model_dim_a / self.head_dim_a()
    }

    /// Channel count fed to `visual_embeddings`: with `visual_cond` the
    /// pipeline packs `[latent | conditioning latent | mask]`, i.e.
    /// `2 * in_visual_dim + 1` (the conditioning latent is always zero in
    /// the Diffusers pipeline; the reference frame rides as an appended
    /// tail frame instead).
    pub fn visual_embed_in_dim(&self) -> usize {
        if self.visual_cond {
            2 * self.in_visual_dim + 1
        } else {
            self.in_visual_dim
        }
    }

    pub fn patch_volume(&self) -> usize {
        self.patch_size.iter().product()
    }

    /// pi-Flow grid width implied by the widened output heads:
    /// `out_visual_dim / in_visual_dim` must equal
    /// `out_audio_dim / in_audio_dim` (160/16 = 400/40 = 10 for Lite
    /// distilled). `None` for a base (non-distilled) head.
    pub fn n_grid(&self) -> Option<usize> {
        if self.in_visual_dim == 0 || self.in_audio_dim == 0 {
            return None;
        }
        let v = self.out_visual_dim / self.in_visual_dim;
        let a = self.out_audio_dim / self.in_audio_dim;
        if v > 1
            && v == a
            && self.out_visual_dim.is_multiple_of(self.in_visual_dim)
            && self.out_audio_dim.is_multiple_of(self.in_audio_dim)
        {
            Some(v)
        } else {
            None
        }
    }

    /// Structural invariants the CUDA port may assume. Returns the first
    /// violation as a message.
    pub fn validate(&self) -> Result<(), String> {
        if !self.model_dim.is_multiple_of(self.head_dim()) {
            return Err(format!(
                "model_dim {} not divisible by head_dim {}",
                self.model_dim,
                self.head_dim()
            ));
        }
        if !self.model_dim_a.is_multiple_of(self.head_dim_a()) {
            return Err(format!(
                "model_dim_a {} not divisible by head_dim_a {}",
                self.model_dim_a,
                self.head_dim_a()
            ));
        }
        if self.head_dim() != self.head_dim_a() {
            // Cross-modal attention shares one head_dim in the reference
            // (va/av projections are sized by the query stream's head_dim
            // and RoPE tables are per-stream but equal-width).
            return Err(format!(
                "video head_dim {} != audio head_dim {}",
                self.head_dim(),
                self.head_dim_a()
            ));
        }
        Ok(())
    }
}

/// HunyuanVideo VAE (`vae/config.json`): 16 latent channels, spatial 8x,
/// temporal 4x. The same classic HunyuanVideo VAE the Kandinsky 5 port
/// decodes with (`fastvideo_cudarc::kandinsky5::HunyuanVideo16Vae`).
#[derive(Debug, Clone, PartialEq)]
pub struct Kandinsky6VideoVaeConfig {
    pub latent_channels: usize,
    pub spatial_compression_ratio: usize,
    pub temporal_compression_ratio: usize,
    pub scaling_factor: f64,
    pub block_out_channels: [usize; 4],
}

impl Kandinsky6VideoVaeConfig {
    pub fn checkpoint() -> Self {
        Self {
            latent_channels: 16,
            spatial_compression_ratio: 8,
            temporal_compression_ratio: 4,
            scaling_factor: 0.476986,
            block_out_channels: [128, 256, 512, 512],
        }
    }
}

/// MMAudio-style audio VAE + BigVGAN vocoder (`audio_vae/config.json`,
/// `vocoder/config.json`): 44.1 kHz, latent hop 1024 samples
/// (`hop_length 512 * 2` in Diffusers `MMAudioVAE`), mel 128 bands.
#[derive(Debug, Clone, PartialEq)]
pub struct Kandinsky6AudioConfig {
    pub sample_rate: usize,
    pub latent_hop_length: usize,
    pub downsample_factor: usize,
    pub scaling_factor: f64,
    pub num_mels: usize,
    pub vocoder_upsample_initial_channel: usize,
    pub vocoder_upsample_rates: [usize; 6],
    pub vocoder_upsample_kernel_sizes: [usize; 6],
    pub vocoder_resblock_kernel_sizes: [usize; 3],
}

impl Kandinsky6AudioConfig {
    pub fn checkpoint() -> Self {
        Self {
            sample_rate: 44_100,
            latent_hop_length: 1024,
            downsample_factor: 1024,
            scaling_factor: 0.417,
            num_mels: 128,
            vocoder_upsample_initial_channel: 1536,
            vocoder_upsample_rates: [8, 4, 2, 2, 2, 2],
            vocoder_upsample_kernel_sizes: [16, 8, 4, 4, 4, 4],
            vocoder_resblock_kernel_sizes: [3, 7, 11],
        }
    }

    /// Vocoder total upsampling: mel frame -> waveform samples.
    pub fn vocoder_upsample_total(&self) -> usize {
        self.vocoder_upsample_rates.iter().product()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lite_distill_dims() {
        let c = Kandinsky6TransformerConfig::lite_distill();
        c.validate().unwrap();
        assert_eq!(c.model_dim, 1792);
        assert_eq!(c.model_dim_a, 896);
        assert_eq!(c.num_visual_blocks, 32);
        assert_eq!(c.num_text_blocks, 2);
        assert_eq!(c.head_dim(), 64);
        assert_eq!(c.num_heads(), 28);
        assert_eq!(c.num_heads_a(), 14);
        assert_eq!(c.visual_embed_in_dim(), 33);
        assert_eq!(c.n_grid(), Some(10));
        assert_eq!(c.out_visual_dim, 16 * 10);
        assert_eq!(c.out_audio_dim, 40 * 10);
    }

    #[test]
    fn audio_upsample_is_hop() {
        // BigVGAN rates product (512) is the mel hop; the latent hop is
        // twice that (VAE downsamples mel by 2).
        let a = Kandinsky6AudioConfig::checkpoint();
        assert_eq!(a.vocoder_upsample_total(), 512);
        assert_eq!(a.latent_hop_length, 2 * a.vocoder_upsample_total());
    }
}
