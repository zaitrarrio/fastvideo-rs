//! Kandinsky 6 Lite pi-Flow pipeline: Qwen2.5-VL + CLIP pooled →
//! CrossDiT pi-Flow denoise (10 steps, guidance 1.0) → HunyuanVideo
//! VAE video decode + MMAudio VAE/BigVGAN audio decode. I2VA encodes
//! the reference image with the Hunyuan VAE encoder and rides it as
//! the masked tail frame. Spec: docs/ports/kandinsky6.md.
//!
//! Host/device split: latents and the pi-Flow policy live on the host
//! (f32, `fastvideo_models::kandinsky6::piflow`); each step packs the
//! visual conditioning, runs one CrossDiT forward on device, and
//! steps both schedulers. Outputs are `frame_%05d.png` plus
//! `audio.wav` (mono 44.1 kHz) in the output dir; the family layer
//! muxes mp4 from those when asked.
//!
//! License: the audio VAE/vocoder weights' provenance is unresolved
//! and treated as CC BY-NC 4.0 — no commercial-serving claim
//! (docs/ports/kandinsky6-integration.md).
//!
//! Oracle parity (`docs/ports/kandinsky6-oracle.md`): with
//! `FASTVIDEO_DUMP_DIR` set, the text conditioning, reference tail,
//! initial latents, first-step velocities and final latents are dumped
//! as `k6_*` raw-f32 tensors; with `FASTVIDEO_INJECT_DIR` set, the
//! initial latents / reference tail (and, unless
//! `FASTVIDEO_INJECT_TEXT=0`, the text conditioning) are read back from
//! a reference run's dumps instead of the RNG / VAE encode, so the
//! Diffusers oracle and this pipeline denoise from identical inputs
//! (torch's Philox draws are not reproduced).

use std::path::{Path, PathBuf};

use fastvideo_models::kandinsky6::plan::{
    pack_visual_cond, visual_rope_temporal_positions, visual_token_type_ids,
};
use fastvideo_models::kandinsky6::{
    validate_checkpoint, CheckpointReport, Kandinsky6Preset, Kandinsky6RequestPlan, LatentGeometry,
    PiflowScheduler,
};
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

use crate::kandinsky5::{HunyuanVideo16Vae, HunyuanVideo16VaeConfig};
use crate::rt::tensor::CudaTensor;
use crate::rt::weights::WeightMap;
use crate::wan::pipeline::{frames_to_rgb8, write_wav, PipelineError, Result};

use super::audio::Kandinsky6AudioDecoder;
use super::text;
use super::transformer::{CrossDiTInput, Kandinsky6Transformer};
use super::vae_encode::HunyuanVideo16VaeEncoder;

fn msg(s: impl Into<String>) -> PipelineError {
    PipelineError::Message(s.into())
}

#[derive(Debug, Clone)]
pub struct Kandinsky6Request {
    pub prompt: String,
    pub seed: u64,
    pub height: usize,
    pub width: usize,
    pub num_frames: usize,
    pub frame_rate: f64,
    pub num_steps: usize,
    pub guidance_scale: f64,
    pub preset: Kandinsky6Preset,
    /// Reference image for I2VA; `None` is T2VA.
    pub image_path: Option<PathBuf>,
}

impl Kandinsky6Request {
    pub fn lite_distill_5s(prompt: impl Into<String>, seed: u64) -> Self {
        let plan = Kandinsky6RequestPlan::lite_distill(seed);
        Self {
            prompt: prompt.into(),
            seed,
            height: plan.height,
            width: plan.width,
            num_frames: plan.num_frames,
            frame_rate: plan.frame_rate,
            num_steps: plan.num_steps,
            guidance_scale: plan.guidance_scale,
            preset: plan.preset,
            image_path: None,
        }
    }

    pub fn plan(&self) -> Kandinsky6RequestPlan {
        Kandinsky6RequestPlan {
            preset: self.preset,
            height: self.height,
            width: self.width,
            num_frames: self.num_frames,
            frame_rate: self.frame_rate,
            num_steps: self.num_steps,
            guidance_scale: self.guidance_scale,
            seed: self.seed,
            image_conditioning: self.image_path.is_some(),
        }
    }

    pub fn validate(&self) -> Result<LatentGeometry> {
        self.plan().validate().map_err(msg)
    }
}

pub struct Kandinsky6Pipeline {
    pub root: PathBuf,
    pub preset: Kandinsky6Preset,
    pub report: CheckpointReport,
}

impl Kandinsky6Pipeline {
    /// Open a staged Diffusers bundle: validates every component
    /// config against the Lite distilled port. Weight files may be
    /// absent (config-only staging); `generate` checks completeness.
    pub fn open(root: impl Into<PathBuf>, preset: Kandinsky6Preset) -> Result<Self> {
        let root = root.into();
        let report = validate_checkpoint(&root);
        if !report.configs_ok() {
            return Err(msg(format!(
                "Kandinsky 6 checkpoint at {} does not match the Lite distilled port:\n{}",
                root.display(),
                report.problems.join("\n")
            )));
        }
        Ok(Self {
            root,
            preset,
            report,
        })
    }

    /// A fresh pi-Flow scheduler for `steps` (video and audio each get
    /// their own instance, as upstream deep-copies per modality).
    pub fn schedule(&self, steps: usize) -> Result<PiflowScheduler> {
        let mut sched = PiflowScheduler::new(self.preset.piflow_config()).map_err(msg)?;
        sched.set_timesteps(steps).map_err(msg)?;
        Ok(sched)
    }

    pub fn generate(&self, request: &Kandinsky6Request, out_dir: &Path) -> Result<()> {
        let geometry = request.validate()?;
        if !self.report.weights_complete() {
            return Err(msg(format!(
                "Kandinsky 6: weights incomplete under {} (missing: {}; size mismatches: {})",
                self.root.display(),
                self.report.missing_weight_files.join(", "),
                self.report.size_mismatches.join(", ")
            )));
        }
        let cfg = self.preset.transformer_config();
        let vae_cfg = HunyuanVideo16VaeConfig::default_hunyuan();
        let (lf, lh, lw) = (
            geometry.latent_frames,
            geometry.latent_height,
            geometry.latent_width,
        );
        let channels = cfg.in_visual_dim;
        let mut rng = rand::rngs::StdRng::seed_from_u64(request.seed);

        // 1. Text conditioning (Qwen streamed layer-by-layer, then dropped).
        let mut cond =
            text::encode_prompt(&self.root, &request.prompt).map_err(|e| msg(e.to_string()))?;
        // Oracle: dump ours before any injection (text-encoder parity),
        // then optionally take the reference's conditioning. The padding
        // mask stays ours: same prompt + tokenizer, so it is identical.
        crate::rt::dump::tensor("k6_text_hidden", &cond.qwen).map_err(|e| msg(e.to_string()))?;
        crate::rt::dump::tensor("k6_pooled", &cond.clip_pooled).map_err(|e| msg(e.to_string()))?;
        if crate::rt::inject::text_enabled() {
            if let Some(v) =
                crate::rt::inject::load_numel("k6_text_hidden", cond.qwen.shape.iter().product())
                    .map_err(|e| msg(e.to_string()))?
            {
                cond.qwen = CudaTensor::from_vec(v, cond.qwen.shape.clone())?.to_device()?;
            }
            if let Some(v) =
                crate::rt::inject::load_numel("k6_pooled", cond.clip_pooled.shape.iter().product())
                    .map_err(|e| msg(e.to_string()))?
            {
                cond.clip_pooled =
                    CudaTensor::from_vec(v, cond.clip_pooled.shape.clone())?.to_device()?;
            }
        }
        crate::rt::log::info(format_args!(
            "kandinsky6: text conditioning done (qwen {:?}, clip {:?}); \
             latents {lf}x{lh}x{lw}x{channels}, audio {}x{}",
            cond.qwen.shape, cond.clip_pooled.shape, geometry.audio_length, cfg.in_audio_dim
        ));

        // 2. I2VA reference frame: VAE-encode (posterior sample, drawn
        //    before the latent noise as upstream's generator order),
        //    scaled by the VAE scaling factor, channel-last tail.
        // Oracle: an injected reference tail replaces the VAE encode
        // (and its posterior-sample RNG draw) wholesale.
        let injected_tail = if request.image_path.is_some() {
            crate::rt::inject::load_numel("k6_reference_tail", lh * lw * channels)
                .map_err(|e| msg(e.to_string()))?
        } else {
            None
        };
        let reference_tail: Option<Vec<f32>> = match (&request.image_path, injected_tail) {
            (_, Some(tail)) => Some(tail),
            (Some(path), None) => {
                let pixels = load_reference_image(path, request.height, request.width)?;
                let vae_map =
                    WeightMap::open(&self.root.join("vae")).map_err(|e| msg(e.to_string()))?;
                let encoder = HunyuanVideo16VaeEncoder::load(&vae_map, vae_cfg.clone())
                    .map_err(|e| msg(e.to_string()))?;
                let z = encoder
                    .encode_sample(&pixels, &mut rng)
                    .map_err(|e| msg(e.to_string()))?;
                // [1,C,1,lh,lw] -> channel-last [lh,lw,C], scaled.
                let host = z.host_cow()?;
                let plane = lh * lw;
                if z.shape != [1, channels, 1, lh, lw] {
                    return Err(msg(format!(
                        "k6 i2va: encoded reference {:?} want [1,{channels},1,{lh},{lw}]",
                        z.shape
                    )));
                }
                let mut tail = vec![0f32; plane * channels];
                for c in 0..channels {
                    for i in 0..plane {
                        tail[i * channels + c] = host[c * plane + i] * vae_cfg.scaling_factor;
                    }
                }
                Some(tail)
            }
            (None, None) => None,
        };
        if let Some(tail) = &reference_tail {
            crate::rt::dump::host("k6_reference_tail", &[lh, lw, channels], tail)
                .map_err(|e| msg(e.to_string()))?;
        }

        // 3. Initial latents (unit normal; pi-Flow sigma_0 = 1). The
        //    tail frame is part of the stepped sample upstream and is
        //    reset to the clean reference before every DiT call.
        let dit_frames = geometry.dit_latent_frames;
        let mut video_latents: Vec<f32> = match crate::rt::inject::load_numel(
            "k6_video_step00_in",
            dit_frames * lh * lw * channels,
        )
        .map_err(|e| msg(e.to_string()))?
        {
            Some(v) => v,
            None => (0..dit_frames * lh * lw * channels)
                .map(|_| StandardNormal.sample(&mut rng))
                .collect(),
        };
        if let Some(tail) = &reference_tail {
            let frame = lh * lw * channels;
            video_latents[lf * frame..].copy_from_slice(tail);
        }
        let mut audio_latents: Vec<f32> = match crate::rt::inject::load_numel(
            "k6_audio_step00_in",
            geometry.audio_length * cfg.in_audio_dim,
        )
        .map_err(|e| msg(e.to_string()))?
        {
            Some(v) => v,
            None => (0..geometry.audio_length * cfg.in_audio_dim)
                .map(|_| StandardNormal.sample(&mut rng))
                .collect(),
        };
        crate::rt::dump::host(
            "k6_video_step00_in",
            &[dit_frames, lh, lw, channels],
            &video_latents,
        )
        .map_err(|e| msg(e.to_string()))?;
        crate::rt::dump::host(
            "k6_audio_step00_in",
            &[geometry.audio_length, cfg.in_audio_dim],
            &audio_latents,
        )
        .map_err(|e| msg(e.to_string()))?;

        // 4. Denoise.
        let dit_map =
            WeightMap::open(&self.root.join("transformer")).map_err(|e| msg(e.to_string()))?;
        let dit =
            Kandinsky6Transformer::load(cfg.clone(), &dit_map).map_err(|e| msg(e.to_string()))?;
        let mut video_sched = self.schedule(request.num_steps)?;
        let mut audio_sched = self.schedule(request.num_steps)?;
        let timesteps = video_sched.timesteps().to_vec();
        let token_type_ids = visual_token_type_ids(lf, reference_tail.is_some());
        let temporal_positions = visual_rope_temporal_positions(lf, reference_tail.is_some());
        crate::rt::log::info(format_args!(
            "kandinsky6: DiT loaded; {} pi-Flow steps, {} visual tokens",
            timesteps.len(),
            dit_frames * (lh / cfg.patch_size[1]) * (lw / cfg.patch_size[2])
        ));
        for (step, &t) in timesteps.iter().enumerate() {
            crate::rt::log::info(format_args!(
                "kandinsky6: denoise step {}/{}, t={t}",
                step + 1,
                timesteps.len()
            ));
            let frame = lh * lw * channels;
            let packed = pack_visual_cond(
                &video_latents[..lf * frame],
                reference_tail.as_deref(),
                lf,
                lh,
                lw,
                channels,
            )
            .map_err(msg)?;
            let visual = CudaTensor::from_vec(
                packed,
                vec![1, dit_frames, lh, lw, cfg.visual_embed_in_dim()],
            )?
            .to_device()?;
            let audio = CudaTensor::from_vec(
                audio_latents.clone(),
                vec![1, geometry.audio_length, cfg.in_audio_dim],
            )?
            .to_device()?;
            let (video_pred, audio_pred) = dit
                .forward(&CrossDiTInput {
                    visual: &visual,
                    audio: &audio,
                    text: &cond.qwen,
                    text_attend: Some(&cond.qwen_attend),
                    pooled: &cond.clip_pooled,
                    timestep: t,
                    visual_temporal_positions: Some(&temporal_positions),
                    visual_token_type_ids: Some(&token_type_ids),
                })
                .map_err(|e| msg(e.to_string()))?;
            if step == 0 {
                crate::rt::dump::tensor("k6_video_step00_velocity", &video_pred)
                    .map_err(|e| msg(e.to_string()))?;
                crate::rt::dump::tensor("k6_audio_step00_velocity", &audio_pred)
                    .map_err(|e| msg(e.to_string()))?;
            }
            let (next_video, next_audio) = piflow_step_pair(
                &mut video_sched,
                &mut audio_sched,
                &video_pred.host_cow()?,
                &video_latents,
                &[dit_frames, lh, lw, channels],
                &audio_pred.host_cow()?,
                &audio_latents,
                &[geometry.audio_length, cfg.in_audio_dim],
            )?;
            video_latents = next_video;
            audio_latents = next_audio;
        }
        drop(dit);
        // Phase boundary: return the denoise pool before the VAE's
        // differently-shaped peak (48 GiB cards OOM otherwise).
        crate::rt::device::trim_memory_pool();
        crate::rt::dump::host(
            "k6_video_final",
            &[lf, lh, lw, channels],
            &video_latents[..lf * lh * lw * channels],
        )
        .map_err(|e| msg(e.to_string()))?;
        crate::rt::dump::host(
            "k6_audio_final",
            &[geometry.audio_length, cfg.in_audio_dim],
            &audio_latents,
        )
        .map_err(|e| msg(e.to_string()))?;
        crate::rt::log::info(format_args!("kandinsky6: denoise done; VAE decode"));

        // 5. Decode video (drop the tail frame first).
        let frame = lh * lw * channels;
        let main = &video_latents[..lf * frame];
        let mut cthw = vec![0f32; channels * lf * lh * lw];
        for ti in 0..lf {
            for yi in 0..lh {
                for xi in 0..lw {
                    for c in 0..channels {
                        let src = ((ti * lh + yi) * lw + xi) * channels + c;
                        let dst = c * (lf * lh * lw) + ti * (lh * lw) + yi * lw + xi;
                        cthw[dst] = main[src];
                    }
                }
            }
        }
        let vae_map = WeightMap::open(&self.root.join("vae")).map_err(|e| msg(e.to_string()))?;
        let vae =
            HunyuanVideo16Vae::load(&vae_map, vae_cfg.clone()).map_err(|e| msg(e.to_string()))?;
        let latents = CudaTensor::from_vec(cthw, vec![1, channels, lf, lh, lw])?.to_device()?;
        let scaled = latents.try_mul_scalar(1.0 / vae.scaling_factor())?;
        let pixels = vae.decode(&scaled).map_err(|e| msg(e.to_string()))?;
        let [_, _, tf, hf, wf] = match pixels.shape[..] {
            [1, 3, tf, hf, wf] => [1, 3, tf, hf, wf],
            _ => {
                return Err(msg(format!(
                    "k6 decode shape {:?} want [1,3,T,H,W]",
                    pixels.shape
                )))
            }
        };
        let by_frame = pixels_by_frame(&pixels, tf, hf, wf)?;
        let rgb = frames_to_rgb8(&by_frame)?;
        std::fs::create_dir_all(out_dir).map_err(|e| msg(e.to_string()))?;
        for i in 0..tf {
            let path = out_dir.join(format!("frame_{i:05}.png"));
            let off = i * 3 * hf * wf;
            image::save_buffer(
                &path,
                &rgb[off..off + 3 * hf * wf],
                wf as u32,
                hf as u32,
                image::ColorType::Rgb8,
            )
            .map_err(|e| msg(e.to_string()))?;
        }
        drop(vae);
        crate::rt::log::info(format_args!(
            "kandinsky6: video decode done ({tf} frames {wf}x{hf}); audio decode"
        ));

        // 6. Decode audio to a mono 44.1 kHz wav.
        let audio_decoder =
            Kandinsky6AudioDecoder::load(&self.root).map_err(|e| msg(e.to_string()))?;
        let audio_tensor = CudaTensor::from_vec(
            audio_latents,
            vec![1, geometry.audio_length, cfg.in_audio_dim],
        )?
        .to_device()?;
        let wave = audio_decoder
            .decode(&audio_tensor)
            .map_err(|e| msg(e.to_string()))?;
        let samples = wave.host_cow()?;
        write_wav(
            &out_dir.join("audio.wav"),
            &samples,
            1,
            audio_decoder.sample_rate() as u32,
        )?;
        Ok(())
    }
}

/// VAE decode output `[1, 3, T, H, W]` → `[T, 3, H, W]` for
/// `frames_to_rgb8`. Decode storage is channel-major (all frames of
/// R, then G, then B), so a bare reshape to `[T, 3, H, W]` — which is
/// metadata-only — would scramble frames into channels; the permute
/// does the real transpose.
fn pixels_by_frame(pixels: &CudaTensor, tf: usize, hf: usize, wf: usize) -> Result<CudaTensor> {
    Ok(pixels
        .reshape(vec![3, tf, hf, wf])?
        .permute(&[1, 0, 2, 3])?)
}

/// Diffusers `ImageProcessor._resize_and_crop` geometry: resize so the
/// image covers `width x height` (the short side lands exactly on the
/// canvas, the long side is integer-floored), then center-crop.
/// Returns `(resized_w, resized_h, crop_x, crop_y)`.
fn resize_crop_geometry(iw: u32, ih: u32, width: u32, height: u32) -> (u32, u32, u32, u32) {
    // ratio = width/height vs src_ratio = iw/ih, compared exactly.
    let (rw, rh) = if u64::from(width) * u64::from(ih) > u64::from(iw) * u64::from(height) {
        (width, ih * width / iw)
    } else {
        (iw * height / ih, height)
    };
    let (rw, rh) = (rw.max(width), rh.max(height));
    (rw, rh, (rw - width) / 2, (rh - height) / 2)
}

/// Load a reference image, resize-to-cover + center-crop to
/// `height x width` (Diffusers `VideoProcessor.preprocess` with
/// `resize_mode="crop"`: PIL Lanczos resampling, the processor's
/// default `resample="lanczos"`), normalize to [-1, 1], as
/// `[1,3,1,H,W]`. Triangle/bilinear here softened the conditioning
/// frame relative to upstream — an I2VA quality deviation.
fn load_reference_image(path: &Path, height: usize, width: usize) -> Result<CudaTensor> {
    let img = image::open(path)
        .map_err(|e| msg(format!("k6 i2va: {}: {e}", path.display())))?
        .to_rgb8();
    let (rw, rh, x0, y0) =
        resize_crop_geometry(img.width(), img.height(), width as u32, height as u32);
    let resized = image::imageops::resize(&img, rw, rh, image::imageops::FilterType::Lanczos3);
    let cropped =
        image::imageops::crop_imm(&resized, x0, y0, width as u32, height as u32).to_image();
    let mut data = vec![0f32; 3 * height * width];
    for (x, y, px) in cropped.enumerate_pixels() {
        for c in 0..3 {
            data[c * height * width + y as usize * width + x as usize] = px[c] as f32 / 127.5 - 1.0;
        }
    }
    Ok(CudaTensor::from_vec(data, vec![1, 3, 1, height, width])?.to_device()?)
}

/// Step the video and audio pi-Flow schedulers together over flat
/// channel-last latents — the host denoise update the CUDA pipeline
/// calls per DiT evaluation (and the oracle comparison point against
/// Diffusers `PiflowScheduler.step`).
#[allow(clippy::too_many_arguments)]
pub fn piflow_step_pair(
    video_sched: &mut PiflowScheduler,
    audio_sched: &mut PiflowScheduler,
    video_pred: &[f32],
    video_latents: &[f32],
    video_shape: &[usize],
    audio_pred: &[f32],
    audio_latents: &[f32],
    audio_shape: &[usize],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let video = video_sched
        .step(video_pred, video_latents, video_shape)
        .map_err(msg)?;
    let audio = audio_sched
        .step(audio_pred, audio_latents, audio_shape)
        .map_err(msg)?;
    Ok((video, audio))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_defaults_validate() {
        let req = Kandinsky6Request::lite_distill_5s("a cat", 1024);
        let g = req.validate().unwrap();
        assert_eq!(g.audio_length, 218);
        let mut bad = req.clone();
        bad.guidance_scale = 5.0;
        assert!(bad.validate().is_err());
    }

    /// Decode output is channel-major `[1,3,T,H,W]`; each output
    /// frame must hold that frame's R, G, B planes. Values encode
    /// (channel, frame, pixel) as c*100 + t*10 + p, so a bare
    /// metadata-only reshape to [T,3,H,W] (which would read frame 0
    /// as R0,R1,G0) fails this test.
    #[test]
    fn pixels_by_frame_unscrambles_channel_major_decode() {
        let (tf, hf, wf) = (3usize, 2usize, 2usize);
        let plane = hf * wf;
        let mut data = vec![0f32; 3 * tf * plane];
        for c in 0..3 {
            for t in 0..tf {
                for p in 0..plane {
                    data[(c * tf + t) * plane + p] = (c * 100 + t * 10 + p) as f32;
                }
            }
        }
        let pixels = CudaTensor::from_vec(data, vec![1, 3, tf, hf, wf]).unwrap();
        let by_frame = pixels_by_frame(&pixels, tf, hf, wf).unwrap();
        assert_eq!(by_frame.shape, vec![tf, 3, hf, wf]);
        let host = by_frame.host_cow().unwrap();
        for t in 0..tf {
            for c in 0..3 {
                for p in 0..plane {
                    assert_eq!(
                        host[(t * 3 + c) * plane + p],
                        (c * 100 + t * 10 + p) as f32,
                        "frame {t} channel {c} pixel {p}"
                    );
                }
            }
        }
    }

    #[test]
    fn resize_crop_geometry_matches_upstream() {
        // Canvas 864x480 (ratio 1.8). Square source: height lands on
        // canvas, width = 1024*480/1024 = 480 < 864, so the other
        // branch: width on canvas, height = 1024*864/1024 = 864.
        assert_eq!(
            resize_crop_geometry(1024, 1024, 864, 480),
            (864, 864, 0, 192)
        );
        // Wide source 1920x800 (ratio 2.4 > 1.8): height on canvas,
        // width floored 1920*480/800 = 1152, crop x = 144.
        assert_eq!(
            resize_crop_geometry(1920, 800, 864, 480),
            (1152, 480, 144, 0)
        );
        // Exact canvas aspect: identity.
        assert_eq!(resize_crop_geometry(1728, 960, 864, 480), (864, 480, 0, 0));
        // Floor, not round: 1000x333 -> height branch? 864*333=287712
        // vs 1000*480=480000, so width = 1000*480/333 = 1441 (floor).
        assert_eq!(
            resize_crop_geometry(1000, 333, 864, 480),
            (1441, 480, 288, 0)
        );
    }

    #[test]
    fn open_rejects_missing_bundle() {
        let err =
            Kandinsky6Pipeline::open("/nonexistent-kandinsky6", Kandinsky6Preset::LiteDistill5s)
                .err()
                .expect("must fail");
        assert!(err.to_string().contains("does not match"), "{err}");
    }
}
