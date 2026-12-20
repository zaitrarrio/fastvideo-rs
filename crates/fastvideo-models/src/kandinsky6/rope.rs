//! Kandinsky 6 RoPE cos/sin tables (Diffusers `Kandinsky6RoPE1D/3D`).
//!
//! Adjacent-pair rotation: channel pair `(2i, 2i+1)` rotates by angle
//! `i`. Tables are `[seq, head_dim]` with each angle duplicated across
//! its pair, matching `CudaTensor::apply_rotary_bshd` (which reads the
//! even slot of each pair). Frequencies are
//! `exp(-ln(10000) * i / (dim/2))` per axis (`get_freqs(dim/2)`).
//!
//! - Text: 1-D over `head_dim`, positions `arange`, no scaling.
//! - Audio: 1-D over `head_dim_a`, frequencies multiplied by
//!   `audio_freqs_scaling` (0.144 on the Lite checkpoint).
//! - Video: 3-D over `axes_dims` (t, h, w); each axis's angles are
//!   *divided* by `scale_factor` (1, 2, 2), and the temporal position
//!   list is explicit so the I2VA reference tail frame can reuse
//!   position 0.

fn freqs(dim_half: usize) -> Vec<f64> {
    (0..dim_half)
        .map(|i| (-10000f64.ln() * i as f64 / dim_half as f64).exp())
        .collect()
}

fn push_pair(cos: &mut Vec<f32>, sin: &mut Vec<f32>, angle: f64) {
    let (c, s) = ((angle.cos()) as f32, (angle.sin()) as f32);
    cos.extend_from_slice(&[c, c]);
    sin.extend_from_slice(&[s, s]);
}

/// 1-D table for `positions` over the full `head_dim`.
/// Returns `(cos, sin)`, each `[positions.len(), head_dim]` flat.
pub fn rope_1d_cos_sin(
    head_dim: usize,
    positions: &[i64],
    freqs_scaling: f64,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let f = freqs(half);
    let mut cos = Vec::with_capacity(positions.len() * head_dim);
    let mut sin = Vec::with_capacity(positions.len() * head_dim);
    for &p in positions {
        for &fi in &f {
            push_pair(&mut cos, &mut sin, p as f64 * fi * freqs_scaling);
        }
    }
    (cos, sin)
}

/// 3-D video table over the patchified grid. `t_positions` has one
/// entry per latent frame (patch_t is 1 on the released checkpoints,
/// so frame index == token-grid index); `height`/`width` are the
/// patchified grid sizes. Token order is `(t, h, w)` row-major,
/// matching the flattened visual tokens. Returns `(cos, sin)`, each
/// `[t * height * width, head_dim]` flat.
pub fn rope_3d_cos_sin(
    axes_dims: [usize; 3],
    t_positions: &[i64],
    height: usize,
    width: usize,
    scale_factor: [f64; 3],
) -> (Vec<f32>, Vec<f32>) {
    let head_dim: usize = axes_dims.iter().sum();
    let ft = freqs(axes_dims[0] / 2);
    let fh = freqs(axes_dims[1] / 2);
    let fw = freqs(axes_dims[2] / 2);
    let seq = t_positions.len() * height * width;
    let mut cos = Vec::with_capacity(seq * head_dim);
    let mut sin = Vec::with_capacity(seq * head_dim);
    for &tp in t_positions {
        for y in 0..height {
            for x in 0..width {
                for &fi in &ft {
                    push_pair(&mut cos, &mut sin, tp as f64 * fi / scale_factor[0]);
                }
                for &fi in &fh {
                    push_pair(&mut cos, &mut sin, y as f64 * fi / scale_factor[1]);
                }
                for &fi in &fw {
                    push_pair(&mut cos, &mut sin, x as f64 * fi / scale_factor[2]);
                }
            }
        }
    }
    (cos, sin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_1d_position_zero_is_identity() {
        let (cos, sin) = rope_1d_cos_sin(64, &[0, 1], 1.0);
        assert_eq!(cos.len(), 2 * 64);
        assert!(cos[..64].iter().all(|&c| c == 1.0));
        assert!(sin[..64].iter().all(|&s| s == 0.0));
        // First pair rotates by pos * freq0 = 1 rad.
        assert!((cos[64] - 1f32.cos()).abs() < 1e-6);
        assert!((sin[64] - 1f32.sin()).abs() < 1e-6);
        // Pair duplication.
        assert_eq!(cos[64], cos[65]);
    }

    #[test]
    fn rope_1d_audio_scaling_shrinks_angles() {
        let (_, sin) = rope_1d_cos_sin(64, &[10], 0.144);
        assert!((sin[0] - (10.0f64 * 0.144).sin() as f32).abs() < 1e-6);
    }

    #[test]
    fn rope_3d_scale_factor_divides_hw_angles() {
        // axes (16,24,24), one frame, h=0..2, w=0: token (0,1,0) is
        // index 1; its h-axis first pair sits at channel 16 and the
        // angle is 1 * 1 / scale_h(2) = 0.5 rad.
        let (cos, sin) = rope_3d_cos_sin([16, 24, 24], &[0], 2, 1, [1.0, 2.0, 2.0]);
        assert_eq!(cos.len(), 2 * 64);
        let base = 64 + 16;
        assert!((cos[base] - 0.5f32.cos()).abs() < 1e-6);
        assert!((sin[base] - 0.5f32.sin()).abs() < 1e-6);
        // Temporal axis at t=0 is identity everywhere.
        assert!(cos[..16].iter().all(|&c| c == 1.0));
    }

    #[test]
    fn rope_3d_tail_frame_reuses_temporal_zero() {
        let (cos, _) = rope_3d_cos_sin([16, 24, 24], &[0, 1, 0], 1, 1, [1.0, 2.0, 2.0]);
        // Frame 2 (tail, pos 0) equals frame 0 exactly.
        assert_eq!(&cos[..64], &cos[128..192]);
        assert_ne!(&cos[..64], &cos[64..128]);
    }
}
