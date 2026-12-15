//! Kandinsky 6 audio decode wiring: Diffusers-layout MMAudio VAE
//! (`audio_vae/`) + BigVGAN vocoder (`vocoder/`), reusing the MMAudio
//! port's decoder/vocoder graphs.
//!
//! The vocoder checkpoint is plain `nn.Conv1d` weights under the same
//! key names the native BigVGAN loader already reads
//! (`conv_pre`, `ups.{i}.0`, `resblocks.*`, `activation_post`,
//! `conv_post`; no weight-norm parametrization), so `BigVgan::load`
//! applies unchanged. The audio VAE needs the Diffusers variant
//! (`MmAudioVaeDecoder::load_diffusers`): `vae.decoder.*` keys and
//! pre-normalized weights.
//!
//! License: audio VAE/vocoder provenance is unresolved — treated as
//! CC BY-NC 4.0, research/non-commercial only, no commercial-serving
//! claim (docs/ports/kandinsky6-integration.md).

use std::path::Path;

use fastvideo_models::kandinsky6::Kandinsky6AudioConfig;
use fastvideo_models::mmaudio::{BigVganConfig, MmAudioVaeConfig};

use crate::mmaudio::bigvgan::BigVgan;
use crate::mmaudio::vae::MmAudioVaeDecoder;
use crate::rt::tensor::{CudaTensor, Result, TensorError};
use crate::rt::weights::WeightMap;

fn msg(s: impl Into<String>) -> TensorError {
    TensorError::Message(s.into())
}

/// Audio VAE + vocoder pair for one bundle.
pub struct Kandinsky6AudioDecoder {
    vae: MmAudioVaeDecoder,
    vocoder: BigVgan,
    cfg: Kandinsky6AudioConfig,
}

impl Kandinsky6AudioDecoder {
    /// Load `audio_vae/` + `vocoder/` from the bundle root.
    pub fn load(root: &Path) -> Result<Self> {
        let cfg = Kandinsky6AudioConfig::checkpoint();
        let vae_map = WeightMap::open(&root.join("audio_vae")).map_err(|e| msg(e.to_string()))?;
        let vae = MmAudioVaeDecoder::load_diffusers(MmAudioVaeConfig::vae_44k(), &vae_map)?;
        let voc_map = WeightMap::open(&root.join("vocoder")).map_err(|e| msg(e.to_string()))?;
        let vocoder = BigVgan::load(BigVganConfig::v2_44k_128band_512x(), &voc_map)?;
        Ok(Self { vae, vocoder, cfg })
    }

    pub fn sample_rate(&self) -> usize {
        self.cfg.sample_rate
    }

    /// DiT audio latents `[1, L, 40]` (channel-last, scaled) to a mono
    /// waveform `[1, L * 1024]` at 44.1 kHz. Mirrors upstream:
    /// latents / scaling_factor (0.417) -> VAE decode to mel
    /// `[1, 128, 2L]` -> vocoder.
    pub fn decode(&self, audio_latents: &CudaTensor) -> Result<CudaTensor> {
        let [b, l, c] = match audio_latents.shape[..] {
            [b, l, c] => [b, l, c],
            _ => {
                return Err(msg(format!(
                    "k6 audio: latents {:?} want [B,L,40]",
                    audio_latents.shape
                )))
            }
        };
        if c != 40 {
            return Err(msg(format!("k6 audio: latent channels {c} vs 40")));
        }
        // [B,L,C] -> [B,C,L], unscale.
        let z = audio_latents
            .permute(&[0, 2, 1])?
            .reshape(vec![b, c, l])?
            .try_mul_scalar(1.0 / self.cfg.scaling_factor as f32)?;
        let mel = self.vae.decode(&z)?;
        if mel.shape != [b, self.cfg.num_mels, 2 * l] {
            return Err(msg(format!(
                "k6 audio: mel {:?} want [{b}, {}, {}]",
                mel.shape,
                self.cfg.num_mels,
                2 * l
            )));
        }
        let wave = self.vocoder.forward(&mel)?;
        let want = l * self.cfg.latent_hop_length;
        if wave.shape != [b, want] {
            return Err(msg(format!(
                "k6 audio: waveform {:?} want [{b}, {want}]",
                wave.shape
            )));
        }
        Ok(wave)
    }
}
