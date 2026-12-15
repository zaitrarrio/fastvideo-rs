// SPDX-License-Identifier: AGPL-3.0-or-later
//! DWD UltraFrame's two-stage text-to-video-and-audio run (the node pack's
//! `example_workflows/01_…json`) on fastvideo-rs's H3 pipeline:
//!
//! * Stage 1 at the low canvas: target video rows start at `σ0·ε`, audio at
//!   `σa0·ε` (ComfyUI's noise scaling of an empty latent), Euler over `[σ0 …
//!   σ_{split−1}, 0]` (the sampler's denoised output).
//! * The video latent goes through MiniMax-H3's latent upscaler (whole clip,
//!   one pass, ComfyUI's `MiniMaxH3LatentUpscaler`) to the high canvas; the
//!   audio passes through. Both are re-noised with a fresh draw (seed + 1):
//!   `(1 − σ)·z + σ·ε` at `σ_split` (audio at its own sigma).
//! * Stage 2 at the high canvas: Euler over `sigmas[split..]`; at its last
//!   forward the DiT's final hidden states of the target video (the last
//!   block's output) go through [`DwdHead`] at the video's clock. The audio
//!   latents are decoded by the audio VAE.
//!
//! The DiT is loaded once with the mode's joint ladder
//! ([`Mode::joint_schedule`]): forward `i` of the whole run reads AdaLN row
//! `i`. No video VAE runs: the pixels come from the head.

use std::path::Path;
use std::time::Instant;

use fastvideo_cudarc::h3::pipeline::{
    load_audio_decoder, seeded_noise, unpatchify_rows, H3Parts, H3Pipeline,
};
use fastvideo_cudarc::h3::spark::Upscaler;
use fastvideo_cudarc::h3::transformer::{AttnMode, DeviceLayout};
use fastvideo_cudarc::rt::tensor::CudaTensor;
use fastvideo_cudarc::rt::weights::WeightMap;
use fastvideo_models::h3::config::{H3Geometry, H3_AUDIO_CHANNELS};
use fastvideo_models::h3::packing::{patchify, H3PackedLayout};
use fastvideo_models::h3::spark::{author_node_input, author_node_output};

use crate::head::{DwdHead, Frames};
use crate::sampler::{audio_sigma, Mode, SHIFT_AUDIO, SHIFT_VIDEO};
use crate::{msg, Result};

/// One UltraFrame clip.
#[derive(Debug, Clone)]
pub struct Job {
    pub prompt: String,
    /// Stage-1 canvas `(width, height)`.
    pub low: (usize, usize),
    /// Output canvas `(width, height)`.
    pub high: (usize, usize),
    /// `17k + 5` frames (`H3Geometry`'s rule).
    pub frames: usize,
    pub seed: u64,
}

/// Seconds per phase.
#[derive(Debug, Clone, Default)]
pub struct Timings {
    pub text_s: f64,
    pub stage1_s: f64,
    pub upscale_s: f64,
    pub stage2_s: f64,
    pub head_s: f64,
    pub audio_s: f64,
}

/// Frames in `[0, 1]` and interleaved stereo audio.
pub struct Clip {
    pub frames: Frames,
    pub audio: Vec<f32>,
    pub sample_rate: u32,
    pub timings: Timings,
    /// With `FASTVIDEO_DWD_VAE=1`: stage 2's final latents through the base
    /// video VAE (a diagnostic beside the head's pixels).
    pub vae_frames: Option<Frames>,
}

pub struct UltraFrame {
    /// The converted DiT (loaded with [`Mode::joint_schedule`]), its text
    /// path and audio VAE.
    pub pipe: H3Pipeline,
    pub head: DwdHead,
    pub upscaler: Upscaler,
    pub mode: Mode,
    /// The curve-form AdaLN table `[grid, rank]` (the head's clock input).
    curve: (Vec<f32>, usize, usize),
}

/// `r·x + (1 − r)·x0` with `x0 = x + σ·v`, `r = σ' / σ`: one Euler step of
/// the flow from `σ` to `σ'` (`σ' = 0` gives `x0`).
fn euler(x: &CudaTensor, v: &CudaTensor, s: f32, s_next: f32) -> Result<CudaTensor> {
    let x0 = CudaTensor::lincomb(&[(1.0, x), (s, v)])?;
    if s_next == 0.0 {
        return Ok(x0);
    }
    let r = s_next / s;
    CudaTensor::lincomb(&[(r, x), (1.0 - r, &x0)])
}

/// `a·base + b·noise` on host rows.
fn blend(base: Option<&[f32]>, a: f32, noise: &[f32], b: f32) -> Vec<f32> {
    match base {
        Some(z) => z.iter().zip(noise).map(|(&z, &e)| a * z + b * e).collect(),
        None => noise.iter().map(|&e| b * e).collect(),
    }
}

fn tensor(v: Vec<f32>, shape: Vec<usize>) -> Result<CudaTensor> {
    CudaTensor::from_vec(v, shape)?.to_device()
}

impl UltraFrame {
    /// `pipe` must have been loaded with `mode.joint_schedule()` as its
    /// schedule ([`fastvideo_cudarc::h3::pipeline::H3PipelineOptions::schedule`])
    /// from a tree [`crate::convert`] wrote; `adapter` is the DWD file (its
    /// head), `upscaler` MiniMax-H3's `LatentResizer3D` file.
    pub fn new(
        pipe: H3Pipeline,
        transformer_dir: &Path,
        adapter: &Path,
        upscaler: &Path,
        mode: Mode,
    ) -> Result<Self> {
        let want = mode.joint_schedule()?;
        if *pipe.parts().schedule != want {
            return Err(msg(format!(
                "the DiT was loaded with another ladder than DWD's {} mode",
                mode.name
            )));
        }
        let cfg = pipe.parts().cfg.clone();
        let dit = WeightMap::open(transformer_dir)?;
        let (shape, table) = dit.get_f32(fastvideo_cudarc::h3::transformer::ADALN_CURVE_KEY)?;
        let [grid, width] = shape[..] else {
            return Err(msg(format!("adaln_t_table is {shape:?}")));
        };
        drop(dit);
        let amap = WeightMap::open_files(&[adapter.to_path_buf()])?;
        let head = DwdHead::load(&amap, cfg.final_norm_eps as f32)?;
        if head.hidden != cfg.hidden_size || head.t_dim != width {
            return Err(msg(format!(
                "DWD head for width {} / rank {}, the DiT is {} / {width}",
                head.hidden, head.t_dim, cfg.hidden_size
            )));
        }
        let upscaler = Upscaler::load(upscaler)?;
        Ok(Self {
            pipe,
            head,
            upscaler,
            mode,
            curve: (table, grid, width),
        })
    }

    /// The head's AdaLN input at video clock `t` (`1 − σ`).
    pub fn t_emb(&self, t: f32) -> Vec<f32> {
        let (table, grid, width) = (&self.curve.0, self.curve.1, self.curve.2);
        fastvideo_cudarc::h3::transformer::curve_lerp(table, grid, width, &[t]).remove(0)
    }

    /// Run `job`.
    pub fn run(&self, job: &Job) -> Result<Clip> {
        let parts = self.pipe.parts();
        let cfg = parts.cfg;
        let mut tm = Timings::default();
        let sigmas = self.mode.sigmas();
        let split = self.mode.split;
        let a_sig: Vec<f32> = sigmas
            .iter()
            .map(|&s| audio_sigma(s, SHIFT_VIDEO, SHIFT_AUDIO))
            .collect();

        let t0 = Instant::now();
        let (text, text_len) = self
            .pipe
            .refined_text(&job.prompt)
            .map_err(|e| msg(e.to_string()))?;
        tm.text_s = t0.elapsed().as_secs_f64();

        // Stage 1.
        let t0 = Instant::now();
        let g1 = H3Geometry::new(job.low.1, job.low.0, job.frames).map_err(msg)?;
        let (vn, an) = seeded_noise(cfg, &g1, job.seed).map_err(msg)?;
        let vp = vn.len() / g1.video_rows();
        let mut video = tensor(blend(None, 0.0, &vn, sigmas[0]), vec![g1.video_rows(), vp])?;
        let mut audio = tensor(
            blend(None, 0.0, &an, a_sig[0]),
            vec![g1.audio_rows(), cfg.audio_in_channels],
        )?;
        let layout = DeviceLayout::new(
            cfg,
            H3PackedLayout::from_geometry(&g1, text_len).map_err(msg)?,
        )?;
        for step in 0..split {
            let (s_next, a_next) = if step + 1 == split {
                (0.0, 0.0)
            } else {
                (sigmas[step + 1], a_sig[step + 1])
            };
            let (v, a) = self.forward(&parts, step, &video, &audio, &text, &layout, None)?;
            video = euler(&video, &v, sigmas[step], s_next)?;
            audio = euler(&audio, &a, a_sig[step], a_next)?;
        }
        drop(layout);
        tm.stage1_s = t0.elapsed().as_secs_f64();

        // Upscale and re-noise.
        let t0 = Instant::now();
        let g2 = H3Geometry::new(job.high.1, job.high.0, job.frames).map_err(msg)?;
        let up = self.upscale(cfg, &video, &g1, &g2)?;
        drop(video);
        tm.upscale_s = t0.elapsed().as_secs_f64();
        let (vn2, an2) = seeded_noise(cfg, &g2, job.seed.wrapping_add(1)).map_err(msg)?;
        let (s, sa) = (sigmas[split], a_sig[split]);
        let mut video = tensor(
            blend(Some(&up), 1.0 - s, &vn2, s),
            vec![g2.video_rows(), vp],
        )?;
        let a1 = audio.host_cow()?.into_owned();
        if a1.len() != an2.len() {
            return Err(msg("the stages' audio lengths differ"));
        }
        let mut audio = tensor(
            blend(Some(&a1), 1.0 - sa, &an2, sa),
            vec![g2.audio_rows(), cfg.audio_in_channels],
        )?;

        // Stage 2, the head at its last forward.
        let t0 = Instant::now();
        let packed = H3PackedLayout::from_geometry(&g2, text_len).map_err(msg)?;
        let vrange = (packed.video.start, packed.video.len);
        let grid = packed.token_grid;
        let layout = DeviceLayout::new(cfg, packed)?;
        let steps = sigmas.len() - 1;
        let mut hidden: Option<CudaTensor> = None;
        for step in split..steps {
            let last = step + 1 == steps;
            let (v, a) = self.forward(
                &parts,
                step,
                &video,
                &audio,
                &text,
                &layout,
                last.then_some(&mut hidden),
            )?;
            video = euler(&video, &v, sigmas[step], sigmas[step + 1])?;
            audio = euler(&audio, &a, a_sig[step], a_sig[step + 1])?;
        }
        drop(layout);
        tm.stage2_s = t0.elapsed().as_secs_f64();
        let vae_frames =
            if fastvideo_models::settings::env_var("FASTVIDEO_DWD_VAE").is_ok_and(|v| v == "1") {
                Some(self.vae_frames(cfg, &video, &g2)?)
            } else {
                None
            };
        drop(video);
        let hidden = hidden.ok_or_else(|| msg("the DiT's last block was not observed"))?;
        let rows = hidden
            .reshape(vec![hidden.numel() / cfg.hidden_size, cfg.hidden_size])?
            .narrow(0, vrange.0, vrange.1)?;
        drop(hidden);

        let t0 = Instant::now();
        let t_emb = self.t_emb(1.0 - sigmas[steps - 1]);
        let frames = self.head.decode(&rows, grid, &t_emb)?;
        drop(rows);
        tm.head_s = t0.elapsed().as_secs_f64();

        let t0 = Instant::now();
        let streamed;
        let decoder = match parts.audio_vae {
            Some(d) => d,
            None => {
                streamed =
                    load_audio_decoder(&parts.audio_vae_dir).map_err(|e| msg(e.to_string()))?;
                &streamed
            }
        };
        let sample_rate = decoder.config().sampling_rate as u32;
        let wave = decoder
            .decode_rows(&audio, H3_AUDIO_CHANNELS)?
            .host_cow()?
            .into_owned();
        let audio = fastvideo_cudarc::wan::pipeline::interleave_audio(&wave, H3_AUDIO_CHANNELS)
            .map_err(|e| msg(e.to_string()))?;
        tm.audio_s = t0.elapsed().as_secs_f64();
        Ok(Clip {
            frames,
            audio,
            sample_rate,
            timings: tm,
            vae_frames,
        })
    }

    /// One forward at joint step `step`; with `observe`, the last block's
    /// output is kept there.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        parts: &H3Parts<'_>,
        step: usize,
        video: &CudaTensor,
        audio: &CudaTensor,
        text: &CudaTensor,
        layout: &DeviceLayout,
        observe: Option<&mut Option<CudaTensor>>,
    ) -> Result<(CudaTensor, CudaTensor)> {
        let last = format!("block_{}", parts.cfg.num_layers - 1);
        match observe {
            None => parts.model.forward(
                step,
                video,
                audio,
                text,
                layout,
                AttnMode::Dense,
                None,
                None,
                None,
            ),
            Some(slot) => {
                let mut keep = |name: &str, x: &CudaTensor| -> Result<()> {
                    if name == last {
                        *slot = Some(x.clone());
                    }
                    Ok(())
                };
                parts.model.forward(
                    step,
                    video,
                    audio,
                    text,
                    layout,
                    AttnMode::Dense,
                    Some(&mut keep),
                    None,
                    None,
                )
            }
        }
    }

    /// Video rows on `g` through the pipeline's video VAE, `[0, 1]` frames.
    fn vae_frames(
        &self,
        cfg: &fastvideo_models::h3::config::H3TransformerConfig,
        video: &CudaTensor,
        g: &H3Geometry,
    ) -> Result<Frames> {
        let lat = unpatchify_rows(video, cfg.in_channels, g.token_grid, cfg.patch_size)?;
        let mut chunks: Vec<(usize, Vec<f32>, [usize; 4])> = Vec::new();
        self.pipe
            .decode_latents(&lat, &mut |offset, f: &CudaTensor| {
                let s = [f.shape[0], f.shape[1], f.shape[2], f.shape[3]];
                chunks.push((offset, f.host_cow()?.into_owned(), s));
                Ok(())
            })
            .map_err(|e| msg(e.to_string()))?;
        let (h, w) = chunks
            .first()
            .map(|c| (c.2[2], c.2[3]))
            .ok_or_else(|| msg("the VAE decoded no frames"))?;
        let total: usize = chunks.iter().map(|c| c.2[0]).sum();
        let plane = h * w;
        let mut data = vec![0f32; 3 * total * plane];
        for (offset, v, [n, _, _, _]) in &chunks {
            for k in 0..*n {
                for c in 0..3 {
                    let src = &v[(k * 3 + c) * plane..][..plane];
                    let dst = &mut data[(c * total + offset + k) * plane..][..plane];
                    for (d, &x) in dst.iter_mut().zip(src) {
                        *d = (x + 1.0) * 0.5;
                    }
                }
            }
        }
        Ok(Frames {
            c: 3,
            f: total,
            h,
            w,
            data,
        })
    }

    /// Stage 1's video rows on `g1` → normalized latents upscaled to `g2`,
    /// as host patch rows (ComfyUI's `MiniMaxH3LatentUpscaler`: the latent
    /// normalized a second time with the VAE's statistics around the network,
    /// `scale = (W'/W + H'/H) / 2`).
    fn upscale(
        &self,
        cfg: &fastvideo_models::h3::config::H3TransformerConfig,
        video: &CudaTensor,
        g1: &H3Geometry,
        g2: &H3Geometry,
    ) -> Result<Vec<f32>> {
        let c = cfg.in_channels;
        let lat = unpatchify_rows(video, c, g1.token_grid, cfg.patch_size)?;
        let shape1 = [1, c, g1.latent_frames, g1.latent_height, g1.latent_width];
        let x = author_node_input(&lat.host_cow()?, shape1).map_err(msg)?;
        let x = tensor(x, shape1.to_vec())?;
        let scale = (g2.latent_width as f32 / g1.latent_width as f32
            + g2.latent_height as f32 / g1.latent_height as f32)
            / 2.0;
        let target = [g2.latent_frames, g2.latent_height, g2.latent_width];
        let up = self.upscaler.forward_whole(&x, scale, target)?;
        let shape2 = [1, c, target[0], target[1], target[2]];
        if up.shape != shape2 {
            return Err(msg(format!(
                "upscaler gave {:?}, expected {shape2:?}",
                up.shape
            )));
        }
        let z = author_node_output(&up.host_cow()?, shape2).map_err(msg)?;
        patchify(&z, [c, target[0], target[1], target[2]], cfg.patch_size).map_err(msg)
    }
}
