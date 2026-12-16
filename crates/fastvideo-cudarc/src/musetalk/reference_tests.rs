//! Host tests for the MuseTalk front-end and geometry: no GPU, no weights,
//! CI-runnable (the `CudaTensor` host fallback covers the tiny conv/resnet
//! checks). Stage parity against upstream fixtures is a pod gate
//! (`FV_MUSETALK_FIXTURES`, see the port doc) and is not faked here.

use super::audio;
use super::blend;
use super::layers::{Conv2d, ResnetBlock2d};
use super::pipeline::{broadcast_bboxes, source_index};
use super::sidecar::parse_bboxes;
use crate::rt::tensor::CudaTensor;

fn wav_bytes(samples: &[i16], rate: u32, channels: u16) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut b = Vec::new();
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data_len).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&channels.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
    b.extend_from_slice(&(channels * 2).to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        b.extend_from_slice(&s.to_le_bytes());
    }
    b
}

#[test]
fn wav_parse_mono_and_stereo_downmix() {
    let mono = audio::parse_wav_bytes(&wav_bytes(&[0, 16384, -32768], 16_000, 1)).unwrap();
    assert_eq!(mono.sample_rate, 16_000);
    assert_eq!(mono.samples, vec![0.0, 0.5, -1.0]);
    // Interleaved stereo frames (L, R): (1, 0) -> 0.5, (-1, 1) -> 0.
    let stereo = audio::parse_wav_bytes(&wav_bytes(&[32767, 0, -32768, 32767], 44_100, 2)).unwrap();
    assert_eq!(stereo.samples.len(), 2);
    assert!((stereo.samples[0] - 0.5).abs() < 0.001);
    assert!(stereo.samples[1].abs() < 0.001);
    assert!(audio::parse_wav_bytes(b"not a wav").is_err());
}

#[test]
fn resample_identity_and_length() {
    let x: Vec<f32> = (0..48_000).map(|i| (i as f32 * 0.01).sin()).collect();
    assert_eq!(audio::resample(&x, 16_000, 16_000), x);
    let y = audio::resample(&x, 48_000, 16_000);
    assert_eq!(y.len(), 16_000);
    assert!(y.iter().all(|v| v.abs() <= 1.01));
}

#[test]
fn mel_silence_is_floor_and_shape() {
    let mel = audio::log_mel_segment(&vec![0.0; audio::SEGMENT_SAMPLES]);
    assert_eq!(mel.len(), audio::MEL_BINS * audio::MEL_FRAMES);
    // log10(1e-10) = -10, floor max-8 = -18, (-10 + 4) / 4 = -1.5.
    assert!(mel.iter().all(|&v| (v + 1.5).abs() < 1e-6), "silence mel");
}

#[test]
fn mel_sine_peaks_above_silence() {
    let seg: Vec<f32> = (0..audio::SEGMENT_SAMPLES)
        .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin())
        .collect();
    let mel = audio::log_mel_segment(&seg);
    let max = mel.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    assert!(max > 0.0, "440 Hz mel max {max}");
    // Energy concentrates in low mel bins for 440 Hz.
    let bin_energy = |m: usize| -> f32 {
        mel[m * audio::MEL_FRAMES..(m + 1) * audio::MEL_FRAMES]
            .iter()
            .sum()
    };
    let low: f32 = (0..20).map(bin_energy).sum();
    let high: f32 = (60..80).map(bin_energy).sum();
    assert!(low > high, "low {low} vs high {high}");
}

#[test]
fn mel_filterbank_rows_normalized() {
    let fb = audio::mel_filterbank();
    assert_eq!(fb.len(), 80 * 201);
    assert!(fb.iter().all(|&v| v >= 0.0));
    // Every filter has a peak; low filters are narrower/taller (Slaney area).
    for m in 0..80 {
        let peak = fb[m * 201..(m + 1) * 201]
            .iter()
            .fold(0.0f32, |a, &b| a.max(b));
        assert!(peak > 0.0, "filter {m} empty");
    }
}

#[test]
fn audio_windows_padding_and_token_order() {
    // 100 positions, value encodes (pos, layer) in channel 0.
    let positions = 100;
    let per_pos = audio::HIDDEN_LAYERS * audio::AUDIO_DIM;
    let mut hidden = vec![0.0f32; positions * per_pos];
    for pos in 0..positions {
        for layer in 0..audio::HIDDEN_LAYERS {
            hidden[(pos * audio::HIDDEN_LAYERS + layer) * audio::AUDIO_DIM] =
                (pos * 10 + layer) as f32;
        }
    }
    // fps 25: multiplier 2, left pad 4, window = positions [2i-4, 2i+6).
    let w = audio::audio_windows(&hidden, positions, 4, 25).unwrap();
    let tok = |frame: usize, t: usize, layer: usize| -> f32 {
        w[((frame * audio::TOKENS_PER_FRAME) + t * audio::HIDDEN_LAYERS + layer) * audio::AUDIO_DIM]
    };
    // Frame 0: first 4 whisper frames are zero padding.
    for t in 0..4 {
        assert_eq!(tok(0, t, 0), 0.0, "pad t={t}");
    }
    // Frame 0, t=4 is position 0; token order is time-major then layer.
    assert_eq!(tok(0, 4, 0), 0.0);
    assert_eq!(tok(0, 4, 3), 3.0);
    assert_eq!(tok(0, 5, 0), 10.0);
    // Frame 2 starts at position 0 (2*2-4): t=0 -> pos 0, t=9 -> pos 9.
    assert_eq!(tok(2, 0, 1), 1.0);
    assert_eq!(tok(2, 9, 4), 94.0);
    assert!(audio::audio_windows(&hidden, positions, 4, 0).is_err());
}

#[test]
fn positional_encoding_values() {
    let mut w = vec![0.0f32; audio::TOKENS_PER_FRAME * audio::AUDIO_DIM];
    audio::add_positional_encoding(&mut w, 1);
    let d = audio::AUDIO_DIM;
    // pos 0: sin(0)=0 on even, cos(0)=1 on odd.
    assert_eq!(w[0], 0.0);
    assert_eq!(w[1], 1.0);
    // pos 1, dim 0: sin(1); dim 2: sin(10000^(-2/384)).
    assert!((w[d] - 1.0f32.sin()).abs() < 1e-6);
    let div = (-(10000f64.ln()) * 2.0 / 384.0).exp();
    assert!((f64::from(w[d + 2]) - div.sin()).abs() < 1e-6);
}

#[test]
fn frame_counts() {
    assert_eq!(audio::num_frames_for(160_000, 25), 250); // 10 s
    assert_eq!(audio::num_frames_for(161_792, 25), 252); // oracle fixture
    assert_eq!(audio::actual_positions(161_792), 505);
}

#[test]
fn bbox_broadcast_rules() {
    let one = vec![[1, 2, 30, 40]];
    assert_eq!(broadcast_bboxes(&one, 5, 9, &[0; 5]).unwrap().len(), 5);
    let per_out: Vec<_> = (0..5).map(|i| [i, 0, 10, 10]).collect();
    assert_eq!(broadcast_bboxes(&per_out, 5, 9, &[0; 5]).unwrap(), per_out);
    let per_src: Vec<_> = (0..9).map(|i| [i * 2, 0, 10, 10]).collect();
    let mapped = broadcast_bboxes(&per_src, 3, 9, &[8, 0, 4]).unwrap();
    assert_eq!(mapped[0][0], 16);
    assert_eq!(mapped[2][0], 8);
    assert!(broadcast_bboxes(&[], 5, 9, &[0; 5]).is_err());
    assert!(broadcast_bboxes(&per_out, 7, 9, &[0; 7]).is_err());
}

#[test]
fn bbox_env_parsing() {
    assert_eq!(
        parse_bboxes("221,276,464,524").unwrap(),
        vec![[221, 276, 464, 524]]
    );
    assert_eq!(parse_bboxes(" 1, 2, 3, 4 ").unwrap(), vec![[1, 2, 3, 4]]);
    assert!(parse_bboxes("nope").is_err());
    assert!(parse_bboxes("1,2,3").is_err());
}

#[test]
fn source_index_ping_pong() {
    // 25 fps in/out, 5 source frames: 0 1 2 3 4 3 2 1 0 1 ...
    let idx: Vec<usize> = (0..10).map(|i| source_index(i, 25, 25.0, 5)).collect();
    assert_eq!(idx, vec![0, 1, 2, 3, 4, 3, 2, 1, 0, 1]);
    assert_eq!(source_index(100, 25, 25.0, 1), 0);
}

#[test]
fn expanded_crop_geometry() {
    // Oracle frame0 bbox; center (342, 400), s = int(248/2*1.5) = 186.
    assert_eq!(
        blend::expanded_crop_box([221, 276, 464, 524]),
        [342 - 186, 400 - 186, 342 + 186, 400 + 186]
    );
    assert_eq!(blend::blur_kernel_size(372), 19); // int(0.05*372//2*2)+1
    assert_eq!(blend::blur_kernel_size(100), 5);
}

#[test]
fn jaw_mask_nose_excluded_mouth_included() {
    let mut parse = vec![0u8; 512 * 512];
    // Skin block center, nose patch inside it, mouth patch below.
    for y in 200..360 {
        for x in 180..340 {
            parse[y * 512 + x] = 1;
        }
    }
    for y in 240..270 {
        for x in 245..270 {
            parse[y * 512 + x] = 10; // nose
        }
    }
    for y in 320..340 {
        for x in 240..280 {
            parse[y * 512 + x] = 11; // mouth
        }
    }
    let mask = blend::jaw_mask_512(&parse);
    assert_eq!(mask[255 * 512 + 257], 0, "nose excluded");
    assert_eq!(mask[330 * 512 + 260], 255, "mouth included");
    assert_eq!(mask[300 * 512 + 260], 255, "skin included");
    assert_eq!(mask[10 * 512 + 10], 0, "background excluded");
    // Dilation grows skin downward (cone+tail points down): a point just
    // below the skin block on the centerline is covered.
    assert_eq!(mask[365 * 512 + 260], 255, "dilated below chin");
}

#[test]
fn cone_and_cheek_kernels() {
    let cone = blend::cone_kernel();
    assert_eq!(cone.len(), 33);
    assert!(cone[..10].iter().all(|r| r.iter().all(|&c| !c)));
    assert_eq!(cone[20].iter().filter(|&&c| c).count(), 21);
    assert_eq!(cone[32].iter().filter(|&&c| c).count(), 21);
    let cheek = blend::cheek_kernel();
    assert_eq!(cheek.len(), 3);
    assert_eq!(cheek[1].iter().filter(|&&c| c).count(), 35);
    assert_eq!(cheek[0].iter().filter(|&&c| c).count(), 1);
    assert!(cheek[0][17]);
}

#[test]
fn gaussian_blur_preserves_constant() {
    let mask = vec![200u8; 64 * 64];
    let blurred = blend::gaussian_blur(&mask, 64, 64, 9);
    assert!(blurred.iter().all(|&v| v == 200));
}

#[test]
fn clamp_bbox_rejects_degenerate() {
    assert_eq!(
        blend::clamp_bbox([-5, 0, 100, 100], 704, 1216).unwrap(),
        [0, 0, 100, 100]
    );
    assert!(blend::clamp_bbox([10, 10, 12, 12], 704, 1216).is_err());
    assert!(blend::clamp_bbox([0, 0, 0, 0], 704, 1216).is_err());
}

#[test]
fn conv2d_matches_naive() {
    // 1->2 channels, 3x3, pad 1, on a 4x4 ramp; naive cross-correlation.
    let x: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let w: Vec<f32> = (0..18).map(|i| (i as f32 - 9.0) * 0.1).collect();
    let conv = Conv2d::from_host(w.clone(), Some(vec![0.5, -0.5]), 1, 2, 3, 1, 1).unwrap();
    let input = CudaTensor::from_vec(x.clone(), vec![1, 1, 4, 4]).unwrap();
    let out = conv.forward(&input).unwrap();
    assert_eq!(out.shape, vec![1, 2, 4, 4]);
    let got = out.host_cow().unwrap();
    for oc in 0..2 {
        for oy in 0..4isize {
            for ox in 0..4isize {
                let mut acc = [0.5f32, -0.5][oc];
                for ky in 0..3isize {
                    for kx in 0..3isize {
                        let (iy, ix) = (oy + ky - 1, ox + kx - 1);
                        if (0..4).contains(&iy) && (0..4).contains(&ix) {
                            acc += x[iy as usize * 4 + ix as usize]
                                * w[((oc * 3 + ky as usize) * 3) + kx as usize];
                        }
                    }
                }
                let g = got[(oc * 4 + oy as usize) * 4 + ox as usize];
                assert!((g - acc).abs() < 1e-4, "oc{oc} {oy},{ox}: {g} vs {acc}");
            }
        }
    }
}

#[test]
fn resnet_zero_weights_is_identity() {
    // GN(1,0) -> SiLU -> zero conv -> ... -> zero conv; residual = input.
    let block = ResnetBlock2d::zeros(32, 32, 32, 1e-6);
    let x: Vec<f32> = (0..32 * 4 * 4).map(|i| (i as f32 % 7.0) - 3.0).collect();
    let input = CudaTensor::from_vec(x.clone(), vec![1, 32, 4, 4]).unwrap();
    let out = block.forward(&input, None).unwrap();
    assert_eq!(out.host_cow().unwrap().as_ref(), x.as_slice());
}
