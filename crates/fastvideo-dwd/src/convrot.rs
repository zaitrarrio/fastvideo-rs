// SPDX-License-Identifier: AGPL-3.0-or-later
//! ComfyUI's `int8_tensorwise` + ConvRot weights (comfy_kitchen's eager
//! `dequantize_int8_convrot_weight`): `W = (q · scale_row) · H` per group of
//! `group` input columns, `H = H4^{⊗k} / √group` ConvRot's normalised regular
//! Hadamard (symmetric). DWD UltraFrame stores blocks 46–49's `out_proj`,
//! `fc1` and `fc2` this way.

use crate::{msg, Result};

const H4: [[f32; 4]; 4] = [
    [1.0, 1.0, 1.0, -1.0],
    [1.0, 1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0, 1.0],
];

/// Whether `n` is a power of 4 of at least 4 (a ConvRot group).
pub fn is_group(n: usize) -> bool {
    n >= 4 && n.is_power_of_two() && n.trailing_zeros().is_multiple_of(2)
}

/// The dense `[n, n]` Hadamard (tests).
pub fn regular_hadamard(n: usize) -> Option<Vec<f32>> {
    if !is_group(n) {
        return None;
    }
    let k = n.trailing_zeros() / 2;
    let norm = 1.0 / (n as f32).sqrt();
    let mut h = vec![0f32; n * n];
    for (r, row) in h.chunks_exact_mut(n).enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            let (mut rr, mut cc, mut s) = (r, c, 1.0f32);
            for _ in 0..k {
                s *= H4[rr % 4][cc % 4];
                rr /= 4;
                cc /= 4;
            }
            *v = s * norm;
        }
    }
    Some(h)
}

/// `x · H` for every `group`-wide slice of `row`, one base-4 digit of the
/// column index at a time (O(group · log₄ group) per slice).
pub fn rotate_row(row: &mut [f32], group: usize) {
    let norm = 1.0 / (group as f32).sqrt();
    for g in row.chunks_exact_mut(group) {
        let mut stride = 1;
        while stride < group {
            for base in 0..group {
                if !(base / stride).is_multiple_of(4) {
                    continue;
                }
                let x = [
                    g[base],
                    g[base + stride],
                    g[base + 2 * stride],
                    g[base + 3 * stride],
                ];
                for j in 0..4 {
                    g[base + j * stride] =
                        x[0] * H4[0][j] + x[1] * H4[1][j] + x[2] * H4[2][j] + x[3] * H4[3][j];
                }
            }
            stride *= 4;
        }
        for v in g.iter_mut() {
            *v *= norm;
        }
    }
}

/// Dequantize `[rows, cols]` int8 codes with one f32 scale per row and, with
/// `rotation = Some(group)`, rotate them back to the original basis.
pub fn dequantize(
    q: &[i8],
    scale: &[f32],
    rows: usize,
    cols: usize,
    rotation: Option<usize>,
) -> Result<Vec<f32>> {
    use rayon::prelude::*;
    if q.len() != rows * cols || scale.len() != rows {
        return Err(msg(format!(
            "int8 weight: {} codes and {} scales for [{rows}, {cols}]",
            q.len(),
            scale.len()
        )));
    }
    if let Some(g) = rotation {
        if !is_group(g) || !cols.is_multiple_of(g) {
            return Err(msg(format!(
                "ConvRot group {g} must be a power of 4 dividing {cols} columns"
            )));
        }
    }
    let mut w = vec![0f32; rows * cols];
    w.par_chunks_mut(cols).enumerate().for_each(|(r, row)| {
        let s = scale[r];
        for (v, &c) in row.iter_mut().zip(&q[r * cols..(r + 1) * cols]) {
            *v = f32::from(c) * s;
        }
        if let Some(g) = rotation {
            rotate_row(row, g);
        }
    });
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_rotation_equals_the_dense_hadamard() {
        let cols = 512;
        let x: Vec<f32> = (0..3 * cols)
            .map(|i| ((i * 7919) % 255) as f32 / 127.0 - 1.0)
            .collect();
        for g in [4, 16, 64, 256] {
            let h = regular_hadamard(g).unwrap();
            let mut fast = x.clone();
            for r in fast.chunks_exact_mut(cols) {
                rotate_row(r, g);
            }
            for (r, row) in x.chunks_exact(cols).enumerate() {
                for (gi, grp) in row.chunks_exact(g).enumerate() {
                    for c in 0..g {
                        let dense: f32 = (0..g).map(|k| grp[k] * h[k * g + c]).sum();
                        let got = fast[r * cols + gi * g + c];
                        assert!((got - dense).abs() < 1e-5, "group {g}: {got} vs {dense}");
                    }
                }
            }
        }
    }
}
