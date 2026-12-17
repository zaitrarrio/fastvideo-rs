//! Host audio front-end: WAV decode, resample to 16 kHz, Whisper log-mel,
//! per-frame audio windows, and the sinusoidal positional encoding.
//!
//! Upstream (`musetalk/utils/audio_processor.py`): `librosa.load(sr=16000)`
//! (mono, resampled), non-overlapping 30 s segments, HF
//! `WhisperFeatureExtractor` log-mel `[80, 3000]`, Whisper-tiny encoder
//! hidden states stacked `[T50, 5, 384]`, then `get_whisper_chunk` windows
//! of 10 whisper frames per video frame, rearranged time-major to
//! `[frames, 50, 384]`, plus `PositionalEncoding(384)`.
//!
//! Deviations, documented: the resampler is a windowed-sinc (Hann, 16
//! zero-crossings) rather than librosa/soxr, and the mel filterbank is
//! regenerated from the Slaney formula librosa/HF use rather than read from
//! `preprocessor_config.json`. Both are parity-fixture items (mel tolerance
//! in the port doc); neither is a silent approximation of a different
//! quantity.

use std::path::Path;

use rayon::prelude::*;

use crate::wan::pipeline::{PipelineError, Result};

fn msg(s: impl Into<String>) -> PipelineError {
    PipelineError::Message(s.into())
}

pub const SAMPLE_RATE: u32 = 16_000;
pub const SEGMENT_SAMPLES: usize = 30 * SAMPLE_RATE as usize; // 480_000
pub const MEL_BINS: usize = 80;
pub const MEL_FRAMES: usize = 3_000;
pub const N_FFT: usize = 400;
pub const HOP: usize = 160;
/// Whisper encoder positions per second (3000 mel / 2, over 30 s).
pub const AUDIO_FPS: f64 = 50.0;
/// Hidden layers stacked per position (embedding + 4 encoder layers, the
/// last after the final LayerNorm; see whisper.rs).
pub const HIDDEN_LAYERS: usize = 5;
pub const AUDIO_DIM: usize = 384;
/// Whisper frames per video-frame window: `2 * (left + right + 1)`, 2/2.
pub const WINDOW_FRAMES: usize = 10;
/// Tokens per video frame after the time-major rearrange: 10 * 5.
pub const TOKENS_PER_FRAME: usize = WINDOW_FRAMES * HIDDEN_LAYERS;

// ---------------------------------------------------------------- WAV read

pub struct WavData {
    /// Mono samples in `[-1, 1]` (channels averaged, as librosa downmixes).
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

/// Read a WAV file (16/24/32-bit PCM or 32/64-bit float, incl.
/// WAVE_FORMAT_EXTENSIBLE). Anything else is a loud error naming the file;
/// there is no ffmpeg fallback here because the contract input is a WAV
/// (the sidecar's speech file). Convert other containers before calling.
pub fn read_wav(path: &Path) -> Result<WavData> {
    let bytes = std::fs::read(path).map_err(|e| {
        msg(format!(
            "MuseTalk: cannot read audio {}: {e}",
            path.display()
        ))
    })?;
    parse_wav_bytes(&bytes).map_err(|e| msg(format!("MuseTalk: {}: {e}", path.display())))
}

pub(crate) fn parse_wav_bytes(bytes: &[u8]) -> std::result::Result<WavData, String> {
    let u16le = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]);
    let u32le = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }
    let mut fmt: Option<(u16, u16, u32, u16)> = None; // format, channels, rate, bits
    let mut data: Option<&[u8]> = None;
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32le(&bytes[pos + 4..pos + 8]) as usize;
        let body = bytes
            .get(pos + 8..pos + 8 + size)
            .ok_or("truncated chunk")?;
        match id {
            b"fmt " => {
                if body.len() < 16 {
                    return Err("short fmt chunk".into());
                }
                let mut format = u16le(&body[0..2]);
                if format == 0xFFFE {
                    // WAVE_FORMAT_EXTENSIBLE: SubFormat GUID starts at 24,
                    // its first u16 is the real format tag.
                    if body.len() < 26 {
                        return Err("short extensible fmt chunk".into());
                    }
                    format = u16le(&body[24..26]);
                }
                fmt = Some((
                    format,
                    u16le(&body[2..4]),
                    u32le(&body[4..8]),
                    u16le(&body[14..16]),
                ));
            }
            b"data" => data = Some(body),
            _ => {}
        }
        pos += 8 + size + (size % 2);
    }
    let (format, channels, sample_rate, bits) = fmt.ok_or("missing fmt chunk")?;
    let data = data.ok_or("missing data chunk")?;
    if channels == 0 || sample_rate == 0 {
        return Err(format!("bad channels/rate {channels}/{sample_rate}"));
    }
    let bytes_per = (bits as usize).div_ceil(8);
    if bytes_per == 0 {
        return Err("zero bits per sample".into());
    }
    let frame_bytes = bytes_per * channels as usize;
    let n_frames = data.len() / frame_bytes;
    if n_frames == 0 {
        return Err("empty audio".into());
    }
    let mut samples = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let mut acc = 0.0f32;
        for ch in 0..channels as usize {
            let s = &data[f * frame_bytes + ch * bytes_per..][..bytes_per];
            let v = match (format, bits) {
                (1, 16) => f32::from(i16::from_le_bytes([s[0], s[1]])) / 32768.0,
                (1, 24) => {
                    let v = i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8;
                    v as f32 / 8_388_608.0
                }
                (1, 32) => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0,
                (1, 8) => (f32::from(s[0]) - 128.0) / 128.0,
                (3, 32) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                (3, 64) => f64::from_le_bytes(s[..8].try_into().unwrap()) as f32,
                _ => return Err(format!("unsupported WAV format {format} / {bits} bits")),
            };
            acc += v;
        }
        samples.push(acc / channels as f32);
    }
    Ok(WavData {
        samples,
        sample_rate,
    })
}

/// Windowed-sinc resample (Hann window, 16 zero crossings of the sinc,
/// cutoff at the lower Nyquist). Identity when rates match. This replaces
/// librosa's soxr resampler; the mel fixture bounds the difference.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = f64::from(from) / f64::from(to); // input samples per output
    let cutoff = (1.0 / ratio).min(1.0); // in units of input Nyquist/2... see below
                                         // Kernel half-width in input samples: 16 zero crossings at `cutoff`.
    let half = (16.0 / cutoff).ceil() as isize;
    let n_out = (samples.len() as f64 / ratio).floor() as usize;
    let mut out = vec![0.0f32; n_out];
    out.par_iter_mut().enumerate().for_each(|(i, o)| {
        let center = i as f64 * ratio;
        let lo = (center as isize - half).max(0);
        let hi = ((center as isize + half + 1) as usize).min(samples.len()) as isize;
        let (mut acc, mut norm) = (0.0f64, 0.0f64);
        for j in lo..hi {
            let x = (j as f64 - center) * cutoff;
            let sinc = if x.abs() < 1e-9 {
                1.0
            } else {
                (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
            };
            let t = (j as f64 - center) / half as f64;
            let hann = 0.5 + 0.5 * (std::f64::consts::PI * t).cos();
            let w = sinc * hann;
            acc += w * f64::from(samples[j as usize]);
            norm += w;
        }
        *o = if norm.abs() > 1e-12 {
            (acc / norm) as f32
        } else {
            0.0
        };
    });
    out
}

/// WAV file -> mono 16 kHz samples (upstream `librosa.load(sr=16000)`).
pub fn read_wav_16k(path: &Path) -> Result<Vec<f32>> {
    let wav = read_wav(path)?;
    Ok(resample(&wav.samples, wav.sample_rate, SAMPLE_RATE))
}

// ---------------------------------------------------------------- log-mel

fn hz_to_mel_slaney(hz: f64) -> f64 {
    // librosa.filters.mel, htk=False: linear below 1 kHz, log above.
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp; // 15
    let logstep = (6.4f64).ln() / 27.0;
    if hz < min_log_hz {
        hz / f_sp
    } else {
        min_log_mel + (hz / min_log_hz).ln() / logstep
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if mel < min_log_mel {
        mel * f_sp
    } else {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    }
}

/// Slaney mel filterbank `[80, 201]`, area-normalized (`norm='slaney'`),
/// fmin 0, fmax 8000 — the matrix HF embeds in `preprocessor_config.json`
/// (generated there by the same librosa formula).
pub fn mel_filterbank() -> Vec<f32> {
    let n_bins = N_FFT / 2 + 1;
    let mel_lo = hz_to_mel_slaney(0.0);
    let mel_hi = hz_to_mel_slaney(8000.0);
    let points: Vec<f64> = (0..MEL_BINS + 2)
        .map(|i| mel_to_hz_slaney(mel_lo + (mel_hi - mel_lo) * i as f64 / (MEL_BINS + 1) as f64))
        .collect();
    let mut fb = vec![0.0f32; MEL_BINS * n_bins];
    for m in 0..MEL_BINS {
        let (lo, ctr, hi) = (points[m], points[m + 1], points[m + 2]);
        let enorm = 2.0 / (hi - lo);
        for k in 0..n_bins {
            let f = k as f64 * f64::from(SAMPLE_RATE) / N_FFT as f64;
            let up = (f - lo) / (ctr - lo);
            let down = (hi - f) / (hi - ctr);
            fb[m * n_bins + k] = (up.min(down).max(0.0) * enorm) as f32;
        }
    }
    fb
}

fn reflect_index(i: isize, n: usize) -> usize {
    // np.pad(mode="reflect") / torch stft center padding: mirror without
    // repeating the endpoint. n >= 2 assumed (segments are 480k, padded).
    let period = 2 * n as isize - 2;
    let mut i = i % period;
    if i < 0 {
        i += period;
    }
    if i >= n as isize {
        i = period - i;
    }
    i as usize
}

/// Whisper log-mel for one 30 s segment: `[80 * 3000]` row-major
/// (mel-major, as HF `input_features[0]`). Shorter input is zero-padded to
/// 30 s first (HF pads/truncates to `n_samples`); longer is truncated.
/// Recipe: reflect-pad 200 each side (torch.stft center=True), periodic
/// Hann(400), hop 160, power spectrum, Slaney mel, `log10(clamp(.,1e-10))`,
/// floor at `max - 8`, `(x + 4) / 4`, last STFT frame dropped (3001->3000).
///
/// The DFT is a direct 201x400 matvec per frame with a precomputed trig
/// table, rayon over frames: ~240M MAC per segment, correct by
/// construction and host-testable against the silence/sine fixtures.
pub fn log_mel_segment(segment: &[f32]) -> Vec<f32> {
    let mut wave = vec![0.0f32; SEGMENT_SAMPLES];
    let take = segment.len().min(SEGMENT_SAMPLES);
    wave[..take].copy_from_slice(&segment[..take]);
    let fb = mel_filterbank();
    let n_bins = N_FFT / 2 + 1;
    // Periodic Hann (torch.hann_window default periodic=True).
    let window: Vec<f32> = (0..N_FFT)
        .map(|n| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * n as f32 / N_FFT as f32).cos())
        .collect();
    // Trig tables [bin, n].
    let mut cos_t = vec![0.0f32; n_bins * N_FFT];
    let mut sin_t = vec![0.0f32; n_bins * N_FFT];
    for k in 0..n_bins {
        for n in 0..N_FFT {
            let a = -2.0 * std::f32::consts::PI * (k * n) as f32 / N_FFT as f32;
            cos_t[k * N_FFT + n] = a.cos();
            sin_t[k * N_FFT + n] = a.sin();
        }
    }
    // Power spectrogram per frame, then mel projection, frame-major first.
    let mut mel_t = vec![0.0f32; MEL_FRAMES * MEL_BINS];
    mel_t
        .par_chunks_mut(MEL_BINS)
        .enumerate()
        .for_each(|(t, row)| {
            let start = t as isize * HOP as isize - (N_FFT / 2) as isize;
            let mut frame = [0.0f32; N_FFT];
            for (n, f) in frame.iter_mut().enumerate() {
                let idx = reflect_index(start + n as isize, SEGMENT_SAMPLES);
                *f = wave[idx] * window[n];
            }
            let mut power = [0.0f32; 201];
            for k in 0..n_bins {
                let (mut re, mut im) = (0.0f32, 0.0f32);
                let (ct, st) = (
                    &cos_t[k * N_FFT..(k + 1) * N_FFT],
                    &sin_t[k * N_FFT..(k + 1) * N_FFT],
                );
                for n in 0..N_FFT {
                    re += frame[n] * ct[n];
                    im += frame[n] * st[n];
                }
                power[k] = re * re + im * im;
            }
            for m in 0..MEL_BINS {
                let f = &fb[m * n_bins..(m + 1) * n_bins];
                row[m] = f.iter().zip(&power).map(|(a, b)| a * b).sum();
            }
        });
    // log10, dynamic-range floor, affine; transpose to [80, 3000].
    let mut log_mel = vec![0.0f32; MEL_BINS * MEL_FRAMES];
    let mut max_v = f32::NEG_INFINITY;
    for (t, row) in mel_t.as_chunks::<MEL_BINS>().0.iter().enumerate() {
        for (m, &v) in row.iter().enumerate() {
            let l = v.max(1e-10).log10();
            log_mel[m * MEL_FRAMES + t] = l;
            max_v = max_v.max(l);
        }
    }
    let floor = max_v - 8.0;
    for v in &mut log_mel {
        *v = (v.max(floor) + 4.0) / 4.0;
    }
    log_mel
}

// ------------------------------------------------------------- windowing

/// Output frame count for `n_samples` at 16 kHz: `floor(duration * fps)`
/// (upstream `get_whisper_chunk`). Zero is an error at the call site.
pub fn num_frames_for(n_samples: usize, fps: u32) -> usize {
    (n_samples as f64 / f64::from(SAMPLE_RATE) * f64::from(fps)).floor() as usize
}

/// Whisper positions kept after trimming 30 s padding:
/// `floor(duration * 50)`.
pub fn actual_positions(n_samples: usize) -> usize {
    (n_samples as f64 / f64::from(SAMPLE_RATE) * AUDIO_FPS).floor() as usize
}

/// Per-frame audio windows from the stacked hidden states.
/// `hidden` is `[positions, 5, 384]` flattened (position-major, then
/// layer), already trimmed to `actual_positions`. Returns
/// `[num_frames, 50, 384]` flattened, token index `t * 5 + layer`
/// (upstream rearrange `'b c h w -> b (c h) w'`), zero-padded at the edges
/// exactly as upstream pads: left `ceil(50/fps) * 2` whisper frames, right
/// `ceil(50/fps) * 3 * 2` (slack). A window that would run past even the
/// padded sequence is a loud error, not a clamp.
pub fn audio_windows(
    hidden: &[f32],
    positions: usize,
    num_frames: usize,
    fps: u32,
) -> Result<Vec<f32>> {
    if fps == 0 {
        return Err(msg("MuseTalk: fps must be > 0"));
    }
    let per_pos = HIDDEN_LAYERS * AUDIO_DIM;
    if hidden.len() != positions * per_pos {
        return Err(msg(format!(
            "MuseTalk: hidden {} values for {positions} positions",
            hidden.len()
        )));
    }
    let mult = AUDIO_FPS / f64::from(fps);
    let pad_unit = mult.ceil() as usize;
    let left_pad = pad_unit * 2;
    let right_pad = pad_unit * 3 * 2;
    let padded_len = left_pad + positions + right_pad;
    let mut out = vec![0.0f32; num_frames * TOKENS_PER_FRAME * AUDIO_DIM];
    for frame in 0..num_frames {
        let audio_index = (frame as f64 * mult).floor() as usize;
        if audio_index + WINDOW_FRAMES > padded_len {
            return Err(msg(format!(
                "MuseTalk: audio window for frame {frame} [{audio_index}, {}) past padded {padded_len}",
                audio_index + WINDOW_FRAMES
            )));
        }
        for t in 0..WINDOW_FRAMES {
            let padded_pos = audio_index + t;
            if padded_pos < left_pad || padded_pos >= left_pad + positions {
                continue; // zero token (still receives PE later, as upstream)
            }
            let src = (padded_pos - left_pad) * per_pos;
            let dst = (frame * TOKENS_PER_FRAME + t * HIDDEN_LAYERS) * AUDIO_DIM;
            out[dst..dst + per_pos].copy_from_slice(&hidden[src..src + per_pos]);
        }
    }
    Ok(out)
}

/// Add upstream `PositionalEncoding(384)` in place to `[frames, 50, 384]`:
/// `PE[pos, 2j] = sin(pos / 10000^(2j/384))`, `PE[pos, 2j+1] = cos(...)`.
pub fn add_positional_encoding(windows: &mut [f32], num_frames: usize) {
    let d = AUDIO_DIM;
    let mut pe = vec![0.0f32; TOKENS_PER_FRAME * d];
    for pos in 0..TOKENS_PER_FRAME {
        for j in 0..d / 2 {
            let div = (-(10000f64.ln()) * (2 * j) as f64 / d as f64).exp();
            pe[pos * d + 2 * j] = (pos as f64 * div).sin() as f32;
            pe[pos * d + 2 * j + 1] = (pos as f64 * div).cos() as f32;
        }
    }
    for frame in 0..num_frames {
        let base = frame * TOKENS_PER_FRAME * d;
        for (v, p) in windows[base..base + TOKENS_PER_FRAME * d]
            .iter_mut()
            .zip(&pe)
        {
            *v += p;
        }
    }
}
