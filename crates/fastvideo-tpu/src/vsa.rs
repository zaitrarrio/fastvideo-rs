//! Video Sparse Attention (upstream FastVideo's VSA, as fastvideo-cudarc's
//! `rt/vsa.rs` ports it) as StableHLO, for the Wan DiT's self-attention.
//!
//! 1. **Tile** the `(T, H, W)` patch grid into `(4, 4, 4)` cubes of 64
//!    slots, each tile's real tokens first (sub-cube row-major), padding
//!    after ([`TilePlan`], the same layout as the CUDA port's).
//! 2. **Coarse**: tile means of Q / K / V (over real tokens), dense attention
//!    over tiles; each tile's result broadcasts back to its tokens.
//! 3. **Top-k** key tiles per query tile from the same coarse scores (a
//!    stable descending sort: ties to the lower index).
//! 4. **Fine**: attention at full resolution inside the selected tiles only,
//!    pad slots masked ([`VsaFine`]: a Pallas TPU kernel spliced in, or plain
//!    XLA gathers in a loop over query-tile chunks, which any backend runs).
//! 5. **Combine**: `out = coarse · gate + fine`, `gate` the block's
//!    `to_gate_compress` projection of the normed hidden states.
//!
//! The program gathers Q / K / V into tile order around each attention call
//! (and the result back), so pad slots never exist outside it.

use crate::shlo::{Body, Elem, Precision, Ty, Val};

/// Upstream's `VSA_TILE_SIZE`.
pub const TILE: (usize, usize, usize) = (4, 4, 4);
/// Slots per tile, padding included.
pub const TILE_ELEMS: usize = TILE.0 * TILE.1 * TILE.2;

/// Tiles to keep for a sparsity level (upstream's `compute_topk`).
pub fn topk_for(sparsity: f64, num_tiles: usize) -> usize {
    let keep = ((1.0 - sparsity) * num_tiles as f64).ceil() as usize;
    keep.clamp(1, num_tiles.max(1))
}

/// Tiling of one patch grid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TilePlan {
    pub grid: (usize, usize, usize),
    /// Real tokens, `T*H*W`.
    pub seq: usize,
    /// Source token per slot, `-1` for padding.
    pub slot_src: Vec<i32>,
    /// Slot of each token.
    pub token_slot: Vec<u32>,
    /// Real tokens per tile.
    pub block_sizes: Vec<u32>,
}

impl TilePlan {
    pub fn new(grid: (usize, usize, usize)) -> Result<Self, String> {
        let (t, h, w) = grid;
        if t == 0 || h == 0 || w == 0 {
            return Err(format!("vsa: empty grid {grid:?}"));
        }
        let (ts, hs, ws) = TILE;
        let tiles = (t.div_ceil(ts), h.div_ceil(hs), w.div_ceil(ws));
        let nb = tiles.0 * tiles.1 * tiles.2;
        let seq = t * h * w;
        let mut slot_src = vec![-1i32; nb * TILE_ELEMS];
        let mut token_slot = vec![0u32; seq];
        let mut block_sizes = vec![0u32; nb];
        let mut tile = 0usize;
        for tt in 0..tiles.0 {
            for hh in 0..tiles.1 {
                for ww in 0..tiles.2 {
                    let mut slot = tile * TILE_ELEMS;
                    for z in tt * ts..((tt + 1) * ts).min(t) {
                        for y in hh * hs..((hh + 1) * hs).min(h) {
                            for x in ww * ws..((ww + 1) * ws).min(w) {
                                let token = (z * h + y) * w + x;
                                slot_src[slot] = token as i32;
                                token_slot[token] = slot as u32;
                                slot += 1;
                            }
                        }
                    }
                    block_sizes[tile] = (slot - tile * TILE_ELEMS) as u32;
                    tile += 1;
                }
            }
        }
        Ok(Self {
            grid,
            seq,
            slot_src,
            token_slot,
            block_sizes,
        })
    }

    pub fn num_tiles(&self) -> usize {
        self.block_sizes.len()
    }

    pub fn padded(&self) -> usize {
        self.num_tiles() * TILE_ELEMS
    }

    /// The program's four index inputs, in [`IDX_NAMES`] order: the source
    /// row of each slot (padding → `seq`, the zero row appended), each
    /// token's slot, each token's tile, each tile's real-token count.
    pub fn program_arrays(&self) -> [Vec<i32>; 4] {
        let s = self.seq as i32;
        [
            self.slot_src
                .iter()
                .map(|&v| if v < 0 { s } else { v })
                .collect(),
            self.token_slot.iter().map(|&v| v as i32).collect(),
            self.token_slot
                .iter()
                .map(|&v| (v as usize / TILE_ELEMS) as i32)
                .collect(),
            self.block_sizes.iter().map(|&v| v as i32).collect(),
        ]
    }

    /// Dims of [`Self::program_arrays`].
    pub fn program_dims(&self) -> [usize; 4] {
        [self.padded(), self.seq, self.seq, self.num_tiles()]
    }
}

/// Names of the index inputs.
pub const IDX_NAMES: [&str; 4] = [
    "vsa_slot_src",
    "vsa_token_slot",
    "vsa_tile_of_token",
    "vsa_counts",
];

/// The VSA fine stage for one head through a Pallas TPU kernel
/// (`scripts/tpu/make_vsa_attention.py`): the private function
/// `@fv_vsa_fine(sel [NB*K] i32, cnt [NB] i32, q, k, v [NB*64, Dp] bf16) ->
/// [NB*64, Dp] f32`. TPU only.
#[derive(Debug, Clone)]
pub struct VsaKernel {
    pub text: String,
    pub tiles: usize,
    pub topk: usize,
    /// Padded head width (a multiple of 128).
    pub head_dim: usize,
}

impl VsaKernel {
    pub fn padded_head_dim(head_dim: usize) -> usize {
        head_dim.div_ceil(128) * 128
    }

    pub fn from_text(
        text: String,
        tiles: usize,
        topk: usize,
        head_dim: usize,
    ) -> Result<Self, String> {
        let np = tiles * TILE_ELEMS;
        let sig = format!(
            "func.func private @fv_vsa_fine(%arg0: tensor<{}xi32>, %arg1: tensor<{tiles}xi32>, \
             %arg2: tensor<{np}x{head_dim}xbf16>",
            tiles * topk
        );
        if !text.contains(&sig) {
            return Err(format!(
                "the VSA kernel does not take {tiles} tiles, top {topk}, head width {head_dim}: \
                 make it with scripts/tpu/make_vsa_attention.py --tiles {tiles} --topk {topk} \
                 --head-dim {head_dim} --scale-dim <D>"
            ));
        }
        if text.contains("func.func public") || text.contains("module") {
            return Err("the VSA kernel text must hold private functions only".into());
        }
        Ok(Self {
            text,
            tiles,
            topk,
            head_dim,
        })
    }
}

/// How the fine stage runs.
#[derive(Debug, Clone)]
pub enum VsaFine {
    /// XLA gathers of the selected tiles, `chunk` query tiles per loop
    /// iteration (rounded down to a divisor of the tile count). Any backend.
    Xla { chunk: usize },
    /// The Pallas kernel, one call per head.
    Pallas(VsaKernel),
}

/// VSA settings of a program.
#[derive(Debug, Clone)]
pub struct VsaConfig {
    /// Upstream's `VSA_sparsity` (FastWan: 0.8).
    pub sparsity: f64,
    pub fine: VsaFine,
}

/// The index inputs as values (see [`TilePlan::program_arrays`]).
pub struct VsaIdx<'a> {
    pub slot_src: &'a Val,
    pub token_slot: &'a Val,
    pub tile_of_token: &'a Val,
    pub counts: &'a Val,
}

/// The largest divisor of `n` that is at most `want` (at least 1).
fn divisor_at_most(n: usize, want: usize) -> usize {
    (1..=want.clamp(1, n.max(1)))
        .rev()
        .find(|d| n.is_multiple_of(*d))
        .unwrap_or(1)
}

/// `softmax` over the last axis.
fn softmax_last(b: &mut Body, s: &Val) -> Val {
    let dims = s.dims().to_vec();
    let r = dims.len() as i64;
    let keep: Vec<i64> = (0..r - 1).collect();
    let m = b.reduce_max(s, &[r - 1]);
    let m = b.broadcast_in_dim(&m, &dims, &keep);
    let e = b.sub(s, &m);
    let e = b.exp(&e);
    let z = b.reduce_sum(&e, &[r - 1]);
    let z = b.broadcast_in_dim(&z, &dims, &keep);
    b.div(&e, &z)
}

/// VSA self-attention: `q, k, v [S, H, D]` f32 (after norm and RoPE),
/// `gate [S, H·D]` f32 → `[S, H·D]` f32. `elem` / `precision` are the fine
/// stage's matmul operand type and precision (the coarse stage runs in f32
/// at `Highest`, so the tile choice does not depend on them).
#[allow(clippy::too_many_arguments)]
pub fn attention(
    b: &mut Body,
    q: &Val,
    k: &Val,
    v: &Val,
    gate: &Val,
    idx: &VsaIdx,
    cfg: &VsaConfig,
    elem: Elem,
    precision: Precision,
) -> Val {
    let [s, h, d] = [q.dims()[0], q.dims()[1], q.dims()[2]];
    let nb = idx.counts.dims()[0];
    let np = idx.slot_src.dims()[0];
    let te = TILE_ELEMS as i64;
    assert_eq!(np, nb * te, "vsa: slots vs tiles");
    let topk = topk_for(cfg.sparsity, nb as usize) as i64;
    let scale = 1.0 / (d as f32).sqrt();

    // tile order: [NB, 64, H, D], pad slots zero
    let zero_row = b.splat(0.0, &[1, h * d]);
    let tile = |b: &mut Body, x: &Val| {
        let x = b.reshape(x, &[s, h * d]);
        let x = b.concatenate(&[&x, &zero_row], 0);
        let x = b.take(&x, idx.slot_src);
        b.reshape(&x, &[nb, te, h, d])
    };
    let qt = tile(b, q);
    let kt = tile(b, k);
    let vt = tile(b, v);

    // coarse: tile means, attention over tiles
    let cnt = b.convert(idx.counts, Elem::F32);
    let cnt = b.broadcast_in_dim(&cnt, &[nb, h, d], &[0]);
    let mean = |b: &mut Body, x: &Val| {
        let m = b.reduce_sum(x, &[1]);
        let m = b.div(&m, &cnt);
        b.transpose(&m, &[1, 0, 2])
    };
    let qc = mean(b, &qt);
    let kc = mean(b, &kt);
    let vc = mean(b, &vt);
    let sc = b.dot_general(
        &qc,
        &kc,
        &[0],
        &[0],
        &[2],
        &[2],
        Elem::F32,
        Precision::Highest,
    );
    let sc = b.scale(&sc, scale);
    let pc = softmax_last(b, &sc);
    let coarse = b.dot_general(
        &pc,
        &vc,
        &[0],
        &[0],
        &[2],
        &[1],
        Elem::F32,
        Precision::Highest,
    ); // [H, NB, D]

    // top-k key tiles per query tile
    let flat = b.reshape(&sc, &[h * nb, nb]);
    let (_, order) = b.sort_desc_with_index(&flat);
    let sel = b.slice(&order, &[0, 0], &[h * nb, topk]);
    let sel = b.reshape(&sel, &[h, nb, topk]);

    // fine stage → [NB·64, H·D] in tile order
    let fine = match &cfg.fine {
        VsaFine::Pallas(kern) => {
            assert_eq!(
                (kern.tiles as i64, kern.topk as i64),
                (nb, topk),
                "vsa kernel shape"
            );
            let dp = kern.head_dim as i64;
            let flat_q = b.reshape(&qt, &[np, h, d]);
            let flat_k = b.reshape(&kt, &[np, h, d]);
            let flat_v = b.reshape(&vt, &[np, h, d]);
            let head = |b: &mut Body, x: &Val, i: i64| {
                let x = b.slice(x, &[0, i, 0], &[np, i + 1, d]);
                let x = b.reshape(&x, &[np, d]);
                let x = b.pad_zero(&x, &[0, 0], &[0, dp - d]);
                b.convert(&x, Elem::Bf16)
            };
            let mut outs = Vec::new();
            for i in 0..h {
                let qh = head(b, &flat_q, i);
                let kh = head(b, &flat_k, i);
                let vh = head(b, &flat_v, i);
                let sh = b.slice(&sel, &[i, 0, 0], &[i + 1, nb, topk]);
                let sh = b.reshape(&sh, &[nb * topk]);
                let o = b.call(
                    "fv_vsa_fine",
                    &[&sh, idx.counts, &qh, &kh, &vh],
                    Ty::f32(&[np, dp]),
                );
                let o = b.slice(&o, &[0, 0], &[np, d]);
                outs.push(b.reshape(&o, &[np, 1, d]));
            }
            let refs: Vec<&Val> = outs.iter().collect();
            let o = b.concatenate(&refs, 1);
            b.reshape(&o, &[np, h * d])
        }
        VsaFine::Xla { chunk } => {
            let c = divisor_at_most(nb as usize, *chunk) as i64;
            let kk = topk * te;
            // [H, NB, 64, D] operands, keys flattened over (head, tile)
            let qh = b.transpose(&qt, &[2, 0, 1, 3]);
            let kh = b.transpose(&kt, &[2, 0, 1, 3]);
            let vh = b.transpose(&vt, &[2, 0, 1, 3]);
            let qh = b.convert(&qh, elem);
            let kh = b.reshape(&kh, &[h * nb, te, d]);
            let vh = b.reshape(&vh, &[h * nb, te, d]);
            let kh = b.convert(&kh, elem);
            let vh = b.convert(&vh, elem);
            // pad-slot bias per tile: 0 for real, -1e30 for padding
            let slot = b.iota(Elem::I32, &[nb, te], 1);
            let lim = b.broadcast_in_dim(idx.counts, &[nb, te], &[0]);
            let real = b.compare(&slot, &lim, "LT");
            let zero = b.splat(0.0, &[nb, te]);
            let neg = b.splat(-1e30, &[nb, te]);
            let bias = b.select(&real, &zero, &neg);
            // global key-tile index h·NB + sel
            let hoff = b.iota(Elem::I32, &[h, nb, topk], 0);
            let nbc = b.splat_elem(nb as f32, Elem::I32, &[h, nb, topk]);
            let hoff = b.mul(&hoff, &nbc);
            let gsel = b.add(&hoff, &sel);
            let acc = b.splat(0.0, &[h, nb, te, d]);
            let i0 = b.const_i32(0);
            let n = b.const_i32((nb / c) as i32);
            let res = b.while_loop(
                &[&i0, &acc, &qh, &kh, &vh, &gsel, &sel, &bias, &n],
                |r, a| r.compare_lt(&a[0], &a[8]),
                |r, a| {
                    let (i, acc, qh, kh, vh, gsel, sel, bias) =
                        (&a[0], &a[1], &a[2], &a[3], &a[4], &a[5], &a[6], &a[7]);
                    let cc = r.const_i32(c as i32);
                    let row = r.mul(i, &cc);
                    let z = r.const_i32(0);
                    let qi = r.dynamic_slice(qh, &[&z, &row, &z, &z], &[h, c, te, d]);
                    let gi = r.dynamic_slice(gsel, &[&z, &row, &z], &[h, c, topk]);
                    let si = r.dynamic_slice(sel, &[&z, &row, &z], &[h, c, topk]);
                    let kg = r.take(kh, &gi); // [H, c, K, 64, D]
                    let vg = r.take(vh, &gi);
                    let kg = r.reshape(&kg, &[h, c, kk, d]);
                    let vg = r.reshape(&vg, &[h, c, kk, d]);
                    let bg = r.take(bias, &si); // [H, c, K, 64]
                    let bg = r.reshape(&bg, &[h, c, kk]);
                    let bg = r.broadcast_in_dim(&bg, &[h, c, te, kk], &[0, 1, 3]);
                    let sc =
                        r.dot_general(&qi, &kg, &[0, 1], &[0, 1], &[3], &[3], Elem::F32, precision);
                    let sc = r.scale(&sc, scale);
                    let sc = r.add(&sc, &bg);
                    let p = softmax_last(r, &sc);
                    let p = r.convert(&p, elem);
                    let o =
                        r.dot_general(&p, &vg, &[0, 1], &[0, 1], &[3], &[2], Elem::F32, precision); // [H, c, 64, D]
                    let acc = r.dynamic_update_slice(acc, &o, &[&z, &row, &z, &z]);
                    let one = r.const_i32(1);
                    let i1 = r.add(i, &one);
                    vec![
                        i1,
                        acc,
                        qh.clone(),
                        kh.clone(),
                        vh.clone(),
                        gsel.clone(),
                        sel.clone(),
                        bias.clone(),
                        a[8].clone(),
                    ]
                },
            );
            let o = b.transpose(&res[1], &[1, 2, 0, 3]); // [NB, 64, H, D]
            b.reshape(&o, &[np, h * d])
        }
    };

    // back to token order, plus the gated coarse branch
    let fine = b.take(&fine, idx.token_slot);
    let coarse = b.transpose(&coarse, &[1, 0, 2]);
    let coarse = b.reshape(&coarse, &[nb, h * d]);
    let coarse = b.take(&coarse, idx.tile_of_token);
    let cg = b.mul(&coarse, gate);
    b.add(&fine, &cg)
}

#[cfg(test)]
mod tests {
    /// Writes a run directory of one VSA call on random inputs to
    /// `$FV_VSA_EXPORT` (scripts/tpu: compared against a torch reference).
    #[test]
    #[ignore]
    fn export_vsa_case() {
        use crate::shlo::{module, Func, Ty};
        use crate::wan::HostArray;
        let Ok(out) = std::env::var("FV_VSA_EXPORT") else {
            return;
        };
        let grid = (5, 8, 8);
        let (h, d) = (2usize, 12usize);
        let plan = TilePlan::new(grid).unwrap();
        let s = plan.seq;
        let mut f = Func::new("main", true);
        let q = f.param(Ty::f32(&[s as i64, h as i64, d as i64]));
        let k = f.param(Ty::f32(&[s as i64, h as i64, d as i64]));
        let v = f.param(Ty::f32(&[s as i64, h as i64, d as i64]));
        let g = f.param(Ty::f32(&[s as i64, (h * d) as i64]));
        let dims = plan.program_dims();
        let ix: Vec<Val> = dims
            .iter()
            .map(|&n| f.param(Ty::new(Elem::I32, &[n as i64])))
            .collect();
        let cfg = VsaConfig {
            sparsity: 0.8,
            fine: VsaFine::Xla { chunk: 3 },
        };
        let idx = VsaIdx {
            slot_src: &ix[0],
            token_slot: &ix[1],
            tile_of_token: &ix[2],
            counts: &ix[3],
        };
        let o = attention(
            &mut f.body,
            &q,
            &k,
            &v,
            &g,
            &idx,
            &cfg,
            Elem::F32,
            Precision::Highest,
        );
        let text = module("vsa_case", &[f.finish(&[&o])]);
        let mut seed = 1u64;
        let mut rnd = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
                })
                .collect()
        };
        let n = s * h * d;
        let mut args = vec![
            HostArray::f32("q", &[s, h, d], rnd(n)),
            HostArray::f32("k", &[s, h, d], rnd(n)),
            HostArray::f32("v", &[s, h, d], rnd(n)),
            HostArray::f32("gate", &[s, h * d], rnd(n)),
        ];
        for ((data, n), name) in plan.program_arrays().into_iter().zip(dims).zip(IDX_NAMES) {
            args.push(HostArray::i32(name, &[n], data));
        }
        crate::wan::export_program(
            std::path::Path::new(&out),
            &text,
            &[("o", &[s, h * d])],
            &args,
        )
        .unwrap();
    }

    use super::*;

    #[test]
    fn tiling_is_a_permutation_with_compact_padding() {
        for grid in [(4, 4, 4), (21, 30, 52), (3, 5, 7), (1, 1, 1)] {
            let p = TilePlan::new(grid).unwrap();
            assert_eq!(p.seq, grid.0 * grid.1 * grid.2);
            let mut seen = vec![false; p.seq];
            for (slot, &src) in p.slot_src.iter().enumerate() {
                let tile = slot / TILE_ELEMS;
                let in_tile = slot % TILE_ELEMS;
                if src < 0 {
                    assert!(in_tile >= p.block_sizes[tile] as usize);
                    continue;
                }
                assert!(in_tile < p.block_sizes[tile] as usize, "padding comes last");
                assert!(!seen[src as usize]);
                seen[src as usize] = true;
                assert_eq!(p.token_slot[src as usize] as usize, slot);
            }
            assert!(seen.iter().all(|&s| s));
        }
    }

    #[test]
    fn fastwan_480p_geometry() {
        // 81 frames at 480x832: latent 21x60x104, patch (1, 2, 2)
        let p = TilePlan::new((21, 30, 52)).unwrap();
        assert_eq!(p.num_tiles(), 6 * 8 * 13);
        assert_eq!(topk_for(0.8, p.num_tiles()), 125);
        let [slots, tok, tile, cnt] = p.program_arrays();
        assert_eq!(slots.len(), 39936);
        assert!(slots.iter().all(|&v| v >= 0 && v <= p.seq as i32));
        assert_eq!(tok.len(), p.seq);
        assert!(tile.iter().all(|&t| (t as usize) < p.num_tiles()));
        assert_eq!(cnt.iter().sum::<i32>() as usize, p.seq);
    }

    #[test]
    fn topk_rule() {
        assert_eq!(topk_for(0.8, 819), 164);
        assert_eq!(topk_for(1.0, 819), 1);
        assert_eq!(topk_for(0.0, 8), 8);
        assert_eq!(topk_for(0.8, 8), 2);
    }

    #[test]
    fn divisors() {
        assert_eq!(divisor_at_most(624, 32), 26);
        assert_eq!(divisor_at_most(8, 32), 8);
        assert_eq!(divisor_at_most(7, 4), 1);
    }

    #[test]
    fn kernel_signature_is_checked() {
        let good = "  func.func private @fv_vsa_fine(%arg0: tensor<16xi32>, %arg1: tensor<8xi32>, \
                    %arg2: tensor<512x128xbf16>, %arg3: tensor<512x128xbf16>) {\n";
        assert!(VsaKernel::from_text(good.into(), 8, 2, 128).is_ok());
        assert!(VsaKernel::from_text(good.into(), 8, 3, 128).is_err());
    }
}
