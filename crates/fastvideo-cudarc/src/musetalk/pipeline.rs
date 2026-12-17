//! MuseTalk v1.5 dub pipeline: speech WAV + face video + explicit face
//! bboxes -> lip-synced mp4 with the speech muxed as AAC.
//!
//! Flow (upstream `scripts/inference.py` v1.5): audio windows from
//! Whisper-tiny hidden states; per source frame, anisotropic 256 crop,
//! VAE-encode masked (lower half -1) and full, concat `[8, 32, 32]`;
//! UNet single step t=0 with the `[50, 384]` audio context; VAE decode;
//! BiSeNet jaw-mask blend into the original frame. Output frame count is
//! audio-driven (`floor(duration * fps)`); source frames ping-pong cycle
//! (forward+reverse) when the clip is shorter, as upstream.
//!
//! **Face detection is not in v1.** There is no DWPose/S3FD/YuNet port
//! here: the caller supplies bboxes (per output frame, per source frame,
//! or one broadcast box). An empty bbox list is a loud error, never a
//! silent pass-through. This is the flagged quality/parity gap: bbox
//! accuracy drives mouth openness upstream, so boxes should come from an
//! upstream-style landmark extent (jaw min/max x, chin y, mirrored top,
//! +10px below chin) computed offline.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::audio;
use super::bisenet::BiSeNet;
use super::blend::{self, Bbox};
use super::unet::MuseTalkUnet;
use super::vae::SdVae;
use super::whisper::WhisperEncoder;
use crate::mmaudio::VideoFrames;
use crate::rt::tensor::{with_bf16_act, CudaTensor};
use crate::rt::weights::WeightMap;
use crate::wan::pipeline::{PipelineError, Result};

fn msg(s: impl Into<String>) -> PipelineError {
    PipelineError::Message(s.into())
}

fn sync() -> Result<()> {
    crate::rt::device::synchronize().map_err(|e| msg(e.to_string()))
}

#[derive(Debug, Clone)]
pub struct MuseTalkRequest {
    /// Source face video (mp4/mov/...; decoded with ffmpeg rgb24).
    pub video: PathBuf,
    /// Speech WAV (16-bit PCM / float; resampled to 16 kHz mono).
    pub audio: PathBuf,
    /// Face bboxes `[x1, y1, x2, y2]`: one per output frame, one per
    /// source frame (mapped through the same resample/ping-pong as the
    /// frames), or a single box broadcast to every frame. Empty is an
    /// error: v1 has no face detector (see module docs).
    pub bboxes: Vec<Bbox>,
    /// Output frame rate. Upstream is trained/recommended at 25; other
    /// rates shift the audio-window stride exactly as upstream's formula.
    pub fps: u32,
}

#[derive(Debug, Clone)]
pub struct MuseTalkOutput {
    /// Lip-synced mp4 with speech AAC muxed (generate) — the sidecar
    /// instead replaces its input mp4 in place.
    pub mp4: PathBuf,
    /// Output frames written (audio-driven).
    pub frames: usize,
    /// Crop + VAE encode of distinct source faces.
    pub face_s: f64,
    /// WAV decode/resample + mel + Whisper encoder + windowing.
    pub audio_s: f64,
    /// UNet steps + VAE decode.
    pub unet_s: f64,
    /// BiSeNet parse + mask + composite.
    pub blend_s: f64,
}

/// Weights layout: `<root>/safetensors/{unet,vae,whisper,bisenet}.safetensors`,
/// keys verbatim upstream (see each module). Converted by the fetch script.
pub struct MuseTalkPaths {
    pub root: PathBuf,
}

impl MuseTalkPaths {
    fn map(&self, name: &str) -> Result<WeightMap> {
        let p = self
            .root
            .join("safetensors")
            .join(format!("{name}.safetensors"));
        if !p.is_file() {
            return Err(msg(format!("MuseTalk: missing {}", p.display())));
        }
        WeightMap::open_files(&[p]).map_err(|e| msg(e.to_string()))
    }
}

pub struct MuseTalkPipeline {
    pub paths: MuseTalkPaths,
    whisper: WhisperEncoder,
    vae: SdVae,
    unet: MuseTalkUnet,
    bisenet: BiSeNet,
}

/// Resolve bboxes to one per output frame. `source_index[i]` is the source
/// frame output frame `i` shows. Accepted lengths: 1 (broadcast),
/// `num_frames` (per output), `source_len` (per source). Anything else,
/// including empty, is a loud error.
pub(crate) fn broadcast_bboxes(
    bboxes: &[Bbox],
    num_frames: usize,
    source_len: usize,
    source_index: &[usize],
) -> Result<Vec<Bbox>> {
    match bboxes.len() {
        0 => Err(msg(
            "MuseTalk: no face bboxes supplied and v1 has no face detector; \
             supply per-frame bboxes (FASTVIDEO_MUSETALK_BBOX for the sidecar)",
        )),
        1 => Ok(vec![bboxes[0]; num_frames]),
        n if n == num_frames => Ok(bboxes.to_vec()),
        n if n == source_len => Ok(source_index.iter().map(|&i| bboxes[i]).collect()),
        n => Err(msg(format!(
            "MuseTalk: {n} bboxes for {num_frames} output / {source_len} source frames; \
             want 1, {num_frames}, or {source_len}"
        ))),
    }
}

/// Ping-pong source index for output frame `i`: source time `i / fps`
/// mapped onto the forward+reverse cycle of the source clip (upstream
/// `frames + frames[::-1]` modulo, generalized to a source rate that may
/// differ from the output rate by nearest-frame sampling in time).
pub(crate) fn source_index(i: usize, fps: u32, src_fps: f64, src_len: usize) -> usize {
    if src_len <= 1 {
        return 0;
    }
    let pos = i as f64 * src_fps / f64::from(fps);
    let period = 2.0 * (src_len - 1) as f64;
    let mut p = pos % period;
    if p > (src_len - 1) as f64 {
        p = period - p;
    }
    (p.round() as usize).min(src_len - 1)
}

impl MuseTalkPipeline {
    /// `MUSETALK_MODEL_PATH` wins over `explicit` (mmaudio precedent).
    pub fn resolve_root(explicit: impl Into<PathBuf>) -> PathBuf {
        std::env::var_os("MUSETALK_MODEL_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|| explicit.into())
    }

    pub fn load(root: &Path) -> Result<Self> {
        let paths = MuseTalkPaths {
            root: root.to_path_buf(),
        };
        let whisper = WhisperEncoder::load(&paths.map("whisper")?)?;
        let vae = SdVae::load(&paths.map("vae")?)?;
        let unet = MuseTalkUnet::load(&paths.map("unet")?)?;
        let bisenet = BiSeNet::load(&paths.map("bisenet")?)?;
        Ok(Self {
            paths,
            whisper,
            vae,
            unet,
            bisenet,
        })
    }

    /// Dub `req.video` with `req.audio`; writes
    /// `<video-stem>.lipsync.mp4` beside the input, speech muxed as AAC.
    /// Precision: f32 activations (bf16-act override off for the whole
    /// call), weights upcast from the safetensors dtype; `Linear` may
    /// still take the house bf16 GEMM route on a bf16 device context.
    /// Upstream defaults to fp32 and offers fp16; f32 is the parity path.
    pub fn generate(&self, req: &MuseTalkRequest) -> Result<MuseTalkOutput> {
        let out = req.video.with_extension("lipsync.mp4");
        self.generate_impl(req, &out, true)
    }

    /// `mux_audio=false` writes a silent mp4 at `out` (the sidecar muxes
    /// and renames over its input itself).
    pub(crate) fn generate_impl(
        &self,
        req: &MuseTalkRequest,
        out: &Path,
        mux_audio: bool,
    ) -> Result<MuseTalkOutput> {
        with_bf16_act(false, || self.generate_inner(req, out, mux_audio))
    }

    fn generate_inner(
        &self,
        req: &MuseTalkRequest,
        out: &Path,
        mux_audio: bool,
    ) -> Result<MuseTalkOutput> {
        if req.fps == 0 {
            return Err(msg("MuseTalk: fps must be > 0"));
        }
        if !req.video.is_file() {
            return Err(msg(format!(
                "MuseTalk: video {} not found",
                req.video.display()
            )));
        }
        if !req.audio.is_file() {
            return Err(msg(format!(
                "MuseTalk: audio {} not found",
                req.audio.display()
            )));
        }
        if req.bboxes.is_empty() {
            return Err(msg(
                "MuseTalk: no face bboxes supplied and v1 has no face detector; \
                 supply per-frame bboxes (FASTVIDEO_MUSETALK_BBOX for the sidecar)",
            ));
        }

        // ---- audio: wav -> mel segments -> whisper hidden -> windows
        let t = Instant::now();
        let samples = audio::read_wav_16k(&req.audio)?;
        let num_frames = audio::num_frames_for(samples.len(), req.fps);
        if num_frames == 0 {
            return Err(msg(format!(
                "MuseTalk: audio {} too short for one frame at {} fps",
                req.audio.display(),
                req.fps
            )));
        }
        let positions_want = audio::actual_positions(samples.len());
        let mut hidden: Vec<f32> = Vec::new();
        let mut positions = 0usize;
        for segment in samples.chunks(audio::SEGMENT_SAMPLES) {
            let mel = audio::log_mel_segment(segment);
            let stack = self.whisper.encode_segment(&mel)?;
            // Trim the final segment's 30 s padding as upstream does.
            let take = (positions_want - positions).min(1500);
            let per_pos = audio::HIDDEN_LAYERS * audio::AUDIO_DIM;
            hidden.extend_from_slice(&stack[..take * per_pos]);
            positions += take;
            if positions >= positions_want {
                break;
            }
        }
        if positions != positions_want {
            return Err(msg(format!(
                "MuseTalk: whisper positions {positions} != {positions_want}"
            )));
        }
        let mut windows = audio::audio_windows(&hidden, positions, num_frames, req.fps)?;
        audio::add_positional_encoding(&mut windows, num_frames);
        sync()?;
        let audio_s = t.elapsed().as_secs_f64();

        // ---- video frames + bbox resolution
        let video = VideoFrames::from_file(&req.video)?;
        if video.frames.is_empty() {
            return Err(msg(format!(
                "MuseTalk: no frames decoded from {}",
                req.video.display()
            )));
        }
        let (width, height) = (video.width, video.height);
        let src_fps = if video.times.len() > 1 && video.times[1] > video.times[0] {
            1.0 / (video.times[1] - video.times[0])
        } else {
            f64::from(req.fps)
        };
        let src_index: Vec<usize> = (0..num_frames)
            .map(|i| source_index(i, req.fps, src_fps, video.frames.len()))
            .collect();
        let bboxes = broadcast_bboxes(&req.bboxes, num_frames, video.frames.len(), &src_index)?;
        let bboxes: Vec<Bbox> = bboxes
            .iter()
            .map(|&b| blend::clamp_bbox(b, width, height))
            .collect::<Result<Vec<_>>>()?;

        // ---- face latents, cached per (source frame, bbox)
        let t = Instant::now();
        let mut latent_cache: HashMap<(usize, Bbox), CudaTensor> = HashMap::new();
        let mut keys: Vec<(usize, Bbox)> = Vec::new();
        for i in 0..num_frames {
            let key = (src_index[i], bboxes[i]);
            if !latent_cache.contains_key(&key) && !keys.contains(&key) {
                keys.push(key);
            }
        }
        for chunk in keys.chunks(8) {
            let b = chunk.len();
            let mut masked = vec![0.0f32; b * 3 * 256 * 256];
            let mut full = vec![0.0f32; b * 3 * 256 * 256];
            for (bi, &(src, bbox)) in chunk.iter().enumerate() {
                let crop = blend::face_crop_256(&video.frames[src], width, bbox);
                for c in 0..3 {
                    for y in 0..256 {
                        for x in 0..256 {
                            let v = f32::from(crop[(y * 256 + x) * 3 + c]) / 255.0;
                            let norm = (v - 0.5) / 0.5;
                            let dst = ((bi * 3 + c) * 256 + y) * 256 + x;
                            full[dst] = norm;
                            // Lower half masked to 0 before normalize => -1.
                            masked[dst] = if y < 128 { norm } else { -1.0 };
                        }
                    }
                }
            }
            let masked = CudaTensor::from_vec(masked, vec![b, 3, 256, 256])?;
            let full = CudaTensor::from_vec(full, vec![b, 3, 256, 256])?;
            let masked_lat = self.vae.encode_mode(&masked)?;
            let ref_lat = self.vae.encode_mode(&full)?;
            let joined = CudaTensor::cat(&[&masked_lat, &ref_lat], 1)?; // [B,8,32,32]
            for (bi, &key) in chunk.iter().enumerate() {
                latent_cache.insert(key, joined.narrow(0, bi, 1)?);
            }
        }
        sync()?;
        let face_s = t.elapsed().as_secs_f64();

        // ---- UNet + decode in batches of 8 (upstream default)
        let t = Instant::now();
        let mut generated: Vec<Vec<u8>> = Vec::with_capacity(num_frames);
        let per_frame = audio::TOKENS_PER_FRAME * audio::AUDIO_DIM;
        for start in (0..num_frames).step_by(8) {
            let b = (num_frames - start).min(8);
            let latents: Vec<&CudaTensor> = (0..b)
                .map(|j| &latent_cache[&(src_index[start + j], bboxes[start + j])])
                .collect();
            let latents = CudaTensor::cat(&latents, 0)?;
            let context = CudaTensor::from_vec(
                windows[start * per_frame..(start + b) * per_frame].to_vec(),
                vec![b, audio::TOKENS_PER_FRAME, audio::AUDIO_DIM],
            )?;
            let pred = self.unet.forward(&latents, &context)?;
            let img = self.vae.decode(&pred)?; // [B,3,256,256]
            let host = img.host_cow()?;
            for bi in 0..b {
                let mut frame = vec![0u8; 256 * 256 * 3];
                for c in 0..3 {
                    for i in 0..256 * 256 {
                        let v = host[((bi * 3 + c) * 256 * 256) + i];
                        frame[i * 3 + c] = ((v / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                    }
                }
                generated.push(frame);
            }
        }
        sync()?;
        let unet_s = t.elapsed().as_secs_f64();

        // ---- BiSeNet jaw-mask blend, mask cached per (source, bbox)
        let t = Instant::now();
        let mut mask_cache: HashMap<(usize, Bbox), (Vec<u8>, Bbox, usize)> = HashMap::new();
        let mut out_frames: Vec<Vec<u8>> = Vec::with_capacity(num_frames);
        for i in 0..num_frames {
            let key = (src_index[i], bboxes[i]);
            if let std::collections::hash_map::Entry::Vacant(slot) = mask_cache.entry(key) {
                let crop_box = blend::expanded_crop_box(bboxes[i]);
                let expanded =
                    blend::expanded_crop(&video.frames[src_index[i]], width, height, crop_box);
                let (cw, ch) = (
                    (crop_box[2] - crop_box[0]) as usize,
                    (crop_box[3] - crop_box[1]) as usize,
                );
                let input = blend::parse_input(&expanded, cw, ch);
                let input = CudaTensor::from_vec(input, vec![1, 3, 512, 512])?;
                let logits = self.bisenet.forward_logits(&input)?;
                let parse = blend::parse_argmax_512(&logits);
                let (mask, crop_box, crop_w, _) = blend::blend_mask(
                    &video.frames[src_index[i]],
                    width,
                    height,
                    bboxes[i],
                    &parse,
                );
                slot.insert((mask, crop_box, crop_w));
            }
            let (mask, crop_box, crop_w) = &mask_cache[&key];
            out_frames.push(blend::composite(
                &video.frames[src_index[i]],
                width,
                bboxes[i],
                &generated[i],
                mask,
                *crop_box,
                *crop_w,
            ));
        }
        sync()?;
        let blend_s = t.elapsed().as_secs_f64();

        write_mp4(out, &out_frames, width, height, req.fps)?;
        if mux_audio {
            super::sidecar::mux(out, &req.audio)?;
        }
        Ok(MuseTalkOutput {
            mp4: out.to_path_buf(),
            frames: num_frames,
            face_s,
            audio_s,
            unet_s,
            blend_s,
        })
    }
}

/// Encode rgb24 frames to mp4 (libx264, yuv420p, crf 18 — upstream's
/// assembly settings), padding odd dimensions up to even for yuv420p.
pub(crate) fn write_mp4(
    out: &Path,
    frames: &[Vec<u8>],
    width: usize,
    height: usize,
    fps: u32,
) -> Result<()> {
    let mut child = std::process::Command::new("ffmpeg")
        .args([
            "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
        ])
        .arg(format!("{width}x{height}"))
        .args(["-r", &fps.to_string(), "-i", "-", "-an", "-c:v", "libx264"])
        .args([
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
        ])
        .arg(out)
        .stdin(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| msg(format!("ffmpeg encode spawn: {e}")))?;
    {
        let stdin = child.stdin.as_mut().ok_or_else(|| msg("ffmpeg stdin"))?;
        for frame in frames {
            stdin
                .write_all(frame)
                .map_err(|e| msg(format!("ffmpeg encode write: {e}")))?;
        }
    }
    let status = child
        .wait()
        .map_err(|e| msg(format!("ffmpeg encode wait: {e}")))?;
    if !status.success() {
        return Err(msg(format!("ffmpeg encode failed: {status}")));
    }
    Ok(())
}
