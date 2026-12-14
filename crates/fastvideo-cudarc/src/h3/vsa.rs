//! VSA-H3: the block-sparse attention FastH3 was distilled with (FastVideo
//! `attention/backends/video_sparse_attn_h3.py`), over the packed
//! `[text | audio | video]` sequence.
//!
//! It is Wan's VSA ([`crate::rt::vsa`]) with three differences, all of which
//! follow from the sequence not being a pure video grid:
//!
//! 1. **Tiles.** Text and audio rows come first and are cut into 64-row tiles
//!    that never mix the two ("segment-pure"); the video token grid is then cut
//!    into `(4, 4, 4)` cubes as usual. Partial tiles fill their first slots.
//! 2. **Selection ("exempt" mode).** Only video-to-video attention is
//!    sparsified. Per head, a query tile keeps the top `k_vid = ceil((1 -
//!    sparsity) * video_tiles)` *video* key tiles (132 of 660 at the 8-step
//!    recipe's 0.8, 66 at the 4-step preview's 0.9), and every text / audio key
//!    tile is always kept: they do not compete for the budget. Text and audio
//!    *query* tiles are dense: they see every tile.
//! 3. **The compression branch is trained.** `out = sparse + softmax(pooled
//!    scores over ALL tiles) @ pooled_v * to_gate_compress(x)`, on every row,
//!    prefix rows included. The base model zero-initialises that gate; this
//!    checkpoint ships 50 nonzero ones.
//!
//! **Numerics follow upstream's bf16 tensors** (`video_sparse_attn_h3.py`):
//! the tile means pool q/k/v rounded to bf16 (f32 accumulation), and the
//! combine is `bf16(bf16(sparse) + bf16(bf16(coarse) * gate))` — in f32 runs
//! too, since it is free in-kernel and decides near-tied tiles.
//!
//! On the device this reuses Wan's kernels (with those rounding flags). The forced prefix
//! columns are expressed by adding a huge bias to the prefix columns of a copy
//! of the coarse scores before the ordinary top-`(P + k_vid)`: every biased
//! column beats every video column, so the result is exactly "all prefix tiles
//! plus the top `k_vid` video tiles". The dense prefix query rows (a few
//! hundred) are recomputed with ordinary SDPA against all keys and spliced in.
//!
//! Top-k is discontinuous, so VSA output cannot be compared with a reference
//! at tight tolerance; it is validated structurally: sparsity 0 without the
//! gate equals dense attention, and the device path equals
//! [`attention_host`], the plain-loop statement of the rule above.
//! See docs/ports/h3.md, sections e and j.

use fastvideo_models::h3::config::H3InferenceContract;
use fastvideo_models::h3::packing::H3PackedLayout;

use crate::rt::tensor::{CudaTensor, Result, TensorError};
use crate::rt::vsa::{TilePlan, TILE_ELEMS};

fn msg(s: impl Into<String>) -> TensorError {
    TensorError::Message(s.into())
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H3VsaConfig {
    /// Fraction of *video* key tiles dropped per query tile.
    pub sparsity: f64,
    /// Query tiles per pass of the gather fine stage (memory bound; unused by
    /// the tensor-core kernel).
    pub group: usize,
    /// The recipe's `vsa_tile_size`: only 64 (`(4, 4, 4)` cubes) is
    /// implemented; anything else is refused rather than silently run as 64.
    pub tile_size: usize,
}

impl H3VsaConfig {
    pub fn fasth3_8step() -> Self {
        let contract = H3InferenceContract::fasth3_8step();
        Self {
            sparsity: contract.vsa_sparsity,
            group: crate::rt::envflag::usize_flag("FASTVIDEO_VSA_GROUP", 8).max(1),
            tile_size: contract.vsa_tile_size,
        }
    }
}

/// Tiles over the packed sequence: `prefix_tiles` segment-pure 1-D tiles, then
/// the video cubes. Tile `i` owns slots `[64 i, 64 i + block_sizes[i])`.
#[derive(Debug, Clone, PartialEq)]
pub struct H3TilePlan {
    pub seq: usize,
    /// Text + audio rows; they are the first rows of the packed sequence.
    pub prefix_rows: usize,
    pub prefix_tiles: usize,
    pub video_tiles: usize,
    /// Packed row held by each slot, `-1` for padding.
    pub slot_src: Vec<i32>,
    pub block_sizes: Vec<u32>,
    /// Tile of each prefix row.
    pub prefix_row_tile: Vec<u32>,
    /// Slots per tile: 64 (`(4, 4, 4)`) or 128 (`(4, 4, 8)`).
    pub tile_elems: usize,
    /// Packed row of each dense (prefix) query row, in prefix-tile order;
    /// `0..prefix_rows` for the contiguous single-region plan.
    pub dense_rows: Vec<u32>,
    /// One `[start, end)` tile range per sparse video region, packed order,
    /// the generated video last, and each region's own sparsity (`None`:
    /// the run's, i.e. the generated video's).
    pub spans: Vec<(usize, usize)>,
    pub span_sparsity: Vec<Option<f64>>,
}

/// One segment of the packed sequence for VSA-H3's tiling, in packed order
/// (FastVideo `_h3_segment_tile_geometry`): dense rows, or a video region's
/// token grid `(t, h, w)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VsaSegment {
    Dense(usize),
    Region((usize, usize, usize)),
}

/// `VSA_H3_TILE_SHAPES`: 64 → `(4, 4, 4)`, 128 → `(4, 4, 8)`.
pub fn tile_shape(tile_elems: usize) -> Result<(usize, usize, usize)> {
    match tile_elems {
        64 => Ok((4, 4, 4)),
        128 => Ok((4, 4, 8)),
        other => Err(msg(format!(
            "vsa-h3: tile size {other} is not implemented (64 or 128)"
        ))),
    }
}

/// One region's 3-D tiles (`get_tile_partition_indices` /
/// `construct_variable_block_sizes`): tiles in `(t, h, w)` order, tokens in a
/// tile in the sub-box's row-major order, partial tiles last on each axis and
/// filling their first slots. Returns the grid-relative token of each padded
/// slot (`-1` padding) and each tile's size.
fn region_tiles(
    grid: (usize, usize, usize),
    shape: (usize, usize, usize),
) -> Result<(Vec<i32>, Vec<u32>)> {
    let (t, h, w) = grid;
    if t == 0 || h == 0 || w == 0 {
        return Err(msg(format!("vsa-h3: empty region grid {grid:?}")));
    }
    let (ts, hs, ws) = shape;
    let te = ts * hs * ws;
    let tiles = (t.div_ceil(ts), h.div_ceil(hs), w.div_ceil(ws));
    let mut slot_src = Vec::with_capacity(tiles.0 * tiles.1 * tiles.2 * te);
    let mut sizes = Vec::with_capacity(tiles.0 * tiles.1 * tiles.2);
    for tt in 0..tiles.0 {
        for hh in 0..tiles.1 {
            for ww in 0..tiles.2 {
                let start = slot_src.len();
                for z in tt * ts..((tt + 1) * ts).min(t) {
                    for y in hh * hs..((hh + 1) * hs).min(h) {
                        for x in ww * ws..((ww + 1) * ws).min(w) {
                            slot_src.push(((z * h + y) * w + x) as i32);
                        }
                    }
                }
                let size = slot_src.len() - start;
                sizes.push(size as u32);
                slot_src.extend(std::iter::repeat_n(-1, te - size));
            }
        }
    }
    Ok((slot_src, sizes))
}

impl H3TilePlan {
    pub fn new(layout: &H3PackedLayout) -> Result<Self> {
        let contiguous = layout.text.start == 0
            && layout.cond.start == layout.text.end()
            && layout.audio.start == layout.cond.end()
            && layout.video.start == layout.audio.end();
        if !contiguous {
            return Err(msg(
                "vsa-h3: the packed layout must be [text | cond | audio | video]",
            ));
        }
        let mut slot_src: Vec<i32> = Vec::new();
        let mut block_sizes: Vec<u32> = Vec::new();
        let mut prefix_row_tile = Vec::with_capacity(layout.video.start);
        // Zero-length segments are dropped; a segment's last tile may be short.
        // Prefix = text + keyframe cond + audio (FastVideo VSA-H3).
        for segment in [layout.text, layout.cond, layout.audio] {
            let mut row = segment.start;
            while row < segment.end() {
                let size = TILE_ELEMS.min(segment.end() - row);
                let tile = block_sizes.len() as u32;
                slot_src.extend((row..row + size).map(|r| r as i32));
                slot_src.extend(std::iter::repeat_n(-1, TILE_ELEMS - size));
                prefix_row_tile.extend(std::iter::repeat_n(tile, size));
                block_sizes.push(size as u32);
                row += size;
            }
        }
        let prefix_tiles = block_sizes.len();
        let video = TilePlan::new(layout.token_grid)?;
        if video.seq != layout.video.len {
            return Err(msg(format!(
                "vsa-h3: grid {:?} holds {} tokens, the layout has {} video rows",
                layout.token_grid, video.seq, layout.video.len
            )));
        }
        let offset = layout.video.start as i32;
        slot_src.extend(
            video
                .slot_src
                .iter()
                .map(|&s| if s < 0 { -1 } else { s + offset }),
        );
        block_sizes.extend_from_slice(&video.block_sizes);
        Ok(Self {
            seq: layout.sequence_length(),
            prefix_rows: layout.video.start,
            prefix_tiles,
            video_tiles: video.num_tiles(),
            slot_src,
            block_sizes,
            prefix_row_tile,
            tile_elems: TILE_ELEMS,
            dense_rows: (0..layout.video.start as u32).collect(),
            spans: vec![(prefix_tiles, prefix_tiles + video.num_tiles())],
            span_sparsity: vec![None],
        })
    }

    /// The general plan (FastVideo `_h3_segment_tile_geometry`): dense
    /// segments, each cut into `tile_elems`-row chunks that never straddle a
    /// segment, become the leading prefix tiles wherever they sit; each video
    /// region then contributes its 3-D tiles, in packed order. Every region
    /// but the last (the generated video) is a reference video kept at
    /// `ref_sparsity` (`1 - vsa_ref_keep_rate`).
    pub fn from_segments(
        segments: &[VsaSegment],
        tile_elems: usize,
        ref_sparsity: Option<f64>,
    ) -> Result<Self> {
        let shape = tile_shape(tile_elems)?;
        let mut slot_src: Vec<i32> = Vec::new();
        let mut block_sizes: Vec<u32> = Vec::new();
        let mut dense_rows: Vec<u32> = Vec::new();
        let mut prefix_row_tile: Vec<u32> = Vec::new();
        let mut regions: Vec<(usize, (usize, usize, usize))> = Vec::new();
        let mut cursor = 0usize;
        for seg in segments {
            match *seg {
                VsaSegment::Dense(rows) => {
                    let end = cursor + rows;
                    let mut row = cursor;
                    while row < end {
                        let size = tile_elems.min(end - row);
                        let tile = block_sizes.len() as u32;
                        slot_src.extend((row..row + size).map(|r| r as i32));
                        slot_src.extend(std::iter::repeat_n(-1, tile_elems - size));
                        dense_rows.extend((row..row + size).map(|r| r as u32));
                        prefix_row_tile.extend(std::iter::repeat_n(tile, size));
                        block_sizes.push(size as u32);
                        row += size;
                    }
                    cursor = end;
                }
                VsaSegment::Region(grid) => {
                    regions.push((cursor, grid));
                    cursor += grid.0 * grid.1 * grid.2;
                }
            }
        }
        let prefix_tiles = block_sizes.len();
        if regions.is_empty() {
            return Err(msg("vsa-h3: needs at least one video region"));
        }
        if regions.len() > 1 && ref_sparsity.is_none() {
            return Err(msg(
                "vsa-h3: reference-video regions need a reference keep rate",
            ));
        }
        let mut spans = Vec::with_capacity(regions.len());
        let mut span_sparsity = Vec::with_capacity(regions.len());
        for (i, &(start, grid)) in regions.iter().enumerate() {
            let (slots, sizes) = region_tiles(grid, shape)?;
            let first = block_sizes.len();
            slot_src.extend(
                slots
                    .iter()
                    .map(|&s| if s < 0 { -1 } else { s + start as i32 }),
            );
            block_sizes.extend_from_slice(&sizes);
            spans.push((first, block_sizes.len()));
            span_sparsity.push(if i + 1 == regions.len() {
                None
            } else {
                ref_sparsity
            });
        }
        let video_tiles = block_sizes.len() - prefix_tiles;
        let (target_start, target_end) = *spans.last().unwrap();
        let _ = target_start;
        debug_assert_eq!(target_end, block_sizes.len());
        Ok(Self {
            seq: cursor,
            prefix_rows: dense_rows.len(),
            prefix_tiles,
            video_tiles,
            slot_src,
            block_sizes,
            prefix_row_tile,
            tile_elems,
            dense_rows,
            spans,
            span_sparsity,
        })
    }

    /// Whether this plan needs the general device path: tiles of 128, more
    /// than one region, or dense rows that are not the leading rows.
    pub fn is_general(&self) -> bool {
        self.tile_elems != TILE_ELEMS
            || self.spans.len() != 1
            || self
                .dense_rows
                .iter()
                .enumerate()
                .any(|(i, &r)| r as usize != i)
    }

    /// Key tiles kept per region for the run's sparsity
    /// (`_build_block_mask`): `compute_topk` of each region's own sparsity;
    /// a run sparsity `<= 0` keeps every region whole.
    pub fn region_ks(&self, sparsity: f64) -> Vec<usize> {
        self.spans
            .iter()
            .zip(&self.span_sparsity)
            .map(|(&(a, b), s)| {
                let s = if sparsity <= 0.0 {
                    sparsity
                } else {
                    s.unwrap_or(sparsity)
                };
                crate::rt::vsa::topk_for(s, b - a)
            })
            .collect()
    }

    /// The generated video's tile count.
    pub fn target_tiles(&self) -> usize {
        let (a, b) = *self.spans.last().unwrap();
        b - a
    }

    pub fn num_tiles(&self) -> usize {
        self.block_sizes.len()
    }

    /// `clamp(ceil((1 - sparsity) * video_tiles), 1, video_tiles)` (of the
    /// generated video's tiles on a general plan).
    pub fn k_vid(&self, sparsity: f64) -> usize {
        crate::rt::vsa::topk_for(sparsity, self.target_tiles())
    }
}

/// The block mask of one head, "exempt" mode: `mask[i * n + j]` says whether
/// query tile `i` attends key tile `j`. `scores` is that head's `[n, n]`
/// pooled score matrix. Ties go to the lower tile index, as the device top-k.
/// Whether the device VSA path computes on f32 q/k/v/gate (`attend_device`
/// widens bf16 inputs). The H3 attention then writes them as f32 straight from
/// its fused q/k kernel and head split (FASTVIDEO_H3_FUSE), which saves the
/// widening casts; with kernels that read bf16 this must become `false`.
pub const READS_F32: bool = true;

pub fn block_mask(scores: &[f32], prefix_tiles: usize, k_vid: usize) -> Vec<bool> {
    let n = (scores.len() as f64).sqrt() as usize;
    let n_video = n - prefix_tiles;
    if k_vid >= n_video {
        return vec![true; n * n];
    }
    let mut mask = vec![false; n * n];
    for i in 0..n {
        let row = &scores[i * n..(i + 1) * n];
        let mut order: Vec<usize> = (prefix_tiles..n).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
        for &j in &order[..k_vid] {
            mask[i * n + j] = true; // top-k over VIDEO columns only
        }
        for j in 0..prefix_tiles {
            mask[i * n + j] = true; // every query sees every text / audio tile
        }
        if i < prefix_tiles {
            mask[i * n..(i + 1) * n].fill(true); // text / audio queries are dense
        }
    }
    mask
}

/// `_build_block_mask` (exempt mode) on one head's `[n, n]` pooled scores:
/// prefix query rows dense; every other row keeps every prefix column and
/// the top `ks[r]` columns of each region `spans[r]` (ties to the lower
/// tile); all `true` when every region keeps all its tiles.
pub fn block_mask_regions(
    scores: &[f32],
    prefix_tiles: usize,
    spans: &[(usize, usize)],
    ks: &[usize],
) -> Vec<bool> {
    let n = (scores.len() as f64).sqrt() as usize;
    if spans.iter().zip(ks).all(|(&(a, b), &k)| k >= b - a) {
        return vec![true; n * n];
    }
    let mut mask = vec![false; n * n];
    for i in 0..n {
        if i < prefix_tiles {
            mask[i * n..(i + 1) * n].fill(true);
            continue;
        }
        let row = &scores[i * n..(i + 1) * n];
        mask[i * n..i * n + prefix_tiles].fill(true);
        for (&(a, b), &k) in spans.iter().zip(ks) {
            let mut order: Vec<usize> = (a..b).collect();
            order.sort_by(|&x, &y| row[y].total_cmp(&row[x]).then(x.cmp(&y)));
            for &j in &order[..k.min(b - a)] {
                mask[i * n + j] = true;
            }
        }
    }
    mask
}

fn bf16r(v: f32) -> f32 {
    half::bf16::from_f32(v).to_f32()
}

/// VSA-H3 in plain loops: `[heads, seq, dim]` row-major inputs in packed
/// order. The statement of the algorithm the device path is judged against,
/// with upstream's bf16 rounding points (pooling inputs, combine).
#[allow(clippy::too_many_arguments)]
pub fn attention_host(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: Option<&[f32]>,
    plan: &H3TilePlan,
    k_vid: usize,
    heads: usize,
    dim: usize,
) -> Result<Vec<f32>> {
    let mask = |scores: &[f32]| block_mask(scores, plan.prefix_tiles, k_vid);
    attention_host_masked(q, k, v, gate, plan, &mask, heads, dim)
}

/// [`attention_host`] on a general plan ([`H3TilePlan::from_segments`]):
/// the region masks of [`block_mask_regions`] with `ks` tiles per region.
#[allow(clippy::too_many_arguments)]
pub fn attention_host_regions(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: Option<&[f32]>,
    plan: &H3TilePlan,
    ks: &[usize],
    heads: usize,
    dim: usize,
) -> Result<Vec<f32>> {
    let mask = |scores: &[f32]| block_mask_regions(scores, plan.prefix_tiles, &plan.spans, ks);
    attention_host_masked(q, k, v, gate, plan, &mask, heads, dim)
}

#[allow(clippy::too_many_arguments)]
fn attention_host_masked(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: Option<&[f32]>,
    plan: &H3TilePlan,
    mask_of: &(dyn Fn(&[f32]) -> Vec<bool> + Sync),
    heads: usize,
    dim: usize,
) -> Result<Vec<f32>> {
    let (seq, n) = (plan.seq, plan.num_tiles());
    let te = plan.tile_elems;
    let want = heads * seq * dim;
    if [q, k, v].iter().any(|b| b.len() != want) || gate.is_some_and(|g| g.len() != want) {
        return Err(msg(format!(
            "vsa-h3: q/k/v/gate must each hold {want} values"
        )));
    }
    let scale = 1.0 / (dim as f64).sqrt();
    let tile_rows = |t: usize| {
        plan.slot_src[t * te..t * te + plan.block_sizes[t] as usize]
            .iter()
            .map(|&s| s as usize)
    };
    // Heads are independent; rows within a head are what the loops spell out.
    use rayon::prelude::*;
    let mut out = vec![0f32; want];
    out.par_chunks_mut(seq * dim)
        .enumerate()
        .for_each(|(h, out)| {
            let base = h * seq * dim;
            // Mean over the VALID rows of each tile.
            let pool = |x: &[f32]| -> Vec<f64> {
                let mut p = vec![0f64; n * dim];
                for t in 0..n {
                    for r in tile_rows(t) {
                        for d in 0..dim {
                            p[t * dim + d] += f64::from(bf16r(x[base + r * dim + d]));
                        }
                    }
                    p[t * dim..(t + 1) * dim]
                        .iter_mut()
                        .for_each(|s| *s /= f64::from(plan.block_sizes[t]));
                }
                p
            };
            let (qbar, kbar, vbar) = (pool(q), pool(k), pool(v));
            let scores: Vec<f32> = (0..n * n)
                .map(|ij| {
                    ((0..dim)
                        .map(|d| qbar[(ij / n) * dim + d] * kbar[(ij % n) * dim + d])
                        .sum::<f64>()
                        * scale) as f32
                })
                .collect();
            let mask = mask_of(&scores);
            for i in 0..n {
                // Compression branch: softmax over ALL tiles, no mask.
                let mx = scores[i * n..(i + 1) * n]
                    .iter()
                    .cloned()
                    .fold(f32::MIN, f32::max);
                let weights: Vec<f64> = scores[i * n..(i + 1) * n]
                    .iter()
                    .map(|s| f64::from(s - mx).exp())
                    .collect();
                let z: f64 = weights.iter().sum();
                let compressed: Vec<f64> = (0..dim)
                    .map(|d| (0..n).map(|j| weights[j] / z * vbar[j * dim + d]).sum())
                    .collect();

                let keys: Vec<usize> = (0..n)
                    .filter(|&j| mask[i * n + j])
                    .flat_map(tile_rows)
                    .collect();
                for r in tile_rows(i) {
                    let logits: Vec<f64> = keys
                        .iter()
                        .map(|&kr| {
                            (0..dim)
                                .map(|d| {
                                    f64::from(q[base + r * dim + d])
                                        * f64::from(k[base + kr * dim + d])
                                })
                                .sum::<f64>()
                                * scale
                        })
                        .collect();
                    let mx = logits.iter().cloned().fold(f64::MIN, f64::max);
                    let z: f64 = logits.iter().map(|l| (l - mx).exp()).sum();
                    for d in 0..dim {
                        let sparse: f64 = keys
                            .iter()
                            .zip(&logits)
                            .map(|(&kr, l)| (l - mx).exp() / z * f64::from(v[base + kr * dim + d]))
                            .sum();
                        // Upstream's bf16 combine.
                        let branch = gate.map_or(0.0, |g| {
                            bf16r(bf16r(compressed[d] as f32) * bf16r(g[base + r * dim + d]))
                        });
                        out[r * dim + d] = bf16r(bf16r(sparse as f32) + branch);
                    }
                }
            }
        });
    Ok(out)
}

/// VSA-H3 for one request: built once, shared by every block of every step.
pub struct H3Vsa {
    plan: H3TilePlan,
    /// Per-(step, layer) sparsity (the `vsa` technique's schedule) and its
    /// default; `None`: `k_vid` everywhere.
    schedule: Option<(f64, fastvideo_models::techniques::VsaSchedule)>,
    /// k_vid of the block about to run ([`Self::select`]).
    current: std::sync::atomic::AtomicUsize,
    /// The sparsity of the block about to run (f64 bits): a general plan
    /// derives every region's budget from it ([`H3TilePlan::region_ks`]).
    current_sparsity: std::sync::atomic::AtomicU64,
    /// The fine stage on the FP8 kernel (`fp8_attention` with `vsa`).
    fp8: bool,
    /// The fine stage on the sparse FP4 kernel ([`crate::rt::attn_fp4`],
    /// `FASTVIDEO_H3_VSA_FP4=1` with a ModelOpt NVFP4 DiT).
    fp4: bool,
    heads: usize,
    head_dim: usize,
    #[cfg(feature = "cuda")]
    group: usize,
    #[cfg(feature = "cuda")]
    device: Option<DevicePlan>,
}

#[cfg(feature = "cuda")]
struct DevicePlan {
    plan: crate::rt::ops::VsaPlanDev,
    /// `[n]`: huge on the prefix columns, zero on the video ones.
    prefix_bias: CudaTensor,
    /// For each head and prefix row, the row of the `[heads * n, dim]`
    /// compression result that belongs to it, resident: the gather uploads
    /// nothing per block (a pageable copy per block both paced the host and
    /// kept the step out of a CUDA graph, docs/perf/h3-denoise-graphs.md).
    prefix_branch_idx: cudarc::driver::CudaSlice<u32>,
    /// A general plan's extra state ([`H3TilePlan::is_general`]).
    general: Option<GeneralDev>,
}

/// The general plan on the device: `DevicePlan::plan` holds the logical
/// tiles (64 or 128 slots) for pooling, scores, selection and the
/// compression branch; `phys` cuts each logical tile into `ratio`
/// contiguous 64-slot tiles for the tensor-core fine stage (upstream's
/// tile-128 fallback: two 64-token halves, the mask repeated over both).
#[cfg(feature = "cuda")]
struct GeneralDev {
    phys: crate::rt::ops::VsaPlanDev,
    ratio: usize,
    /// One `[n]` bias per region: 0 on its tiles, `-REGION_BIAS` elsewhere.
    region_bias: Vec<CudaTensor>,
    /// `[heads * n_phys]`: the logical coarse row of each physical tile.
    coarse_phys_idx: cudarc::driver::CudaSlice<u32>,
    /// `[heads * dense rows]`: `h * seq + row` of each dense query row.
    dense_idx: cudarc::driver::CudaSlice<u32>,
}

#[cfg(feature = "cuda")]
impl DevicePlan {
    /// The prefix rows' compression terms, `[heads * prefix rows, dim]`:
    /// rows of `coarse` (`[heads * n, dim]`), the same gather kernel as
    /// `index_select_rows` with the index buffer already on the device.
    fn prefix_branch(
        &self,
        coarse: &cudarc::driver::CudaSlice<f32>,
        dim: usize,
    ) -> Result<CudaTensor> {
        let rows = self.prefix_branch_idx.len();
        CudaTensor::from_device_slice(
            crate::rt::ops::index_select_rows_idx_device(coarse, dim, &self.prefix_branch_idx)?,
            vec![rows, dim],
        )
    }
}

/// Larger than any pooled score, small enough that `score + BIAS` is finite.
#[cfg(feature = "cuda")]
const PREFIX_BIAS: f32 = 1.0e30;
/// Pushes a column out of a region's top-k (never chosen while the region
/// has `k` tiles of its own).
#[cfg(feature = "cuda")]
const REGION_BIAS: f32 = 1.0e30;

impl H3Vsa {
    pub fn new(
        layout: &H3PackedLayout,
        heads: usize,
        head_dim: usize,
        cfg: H3VsaConfig,
    ) -> Result<Self> {
        if cfg.tile_size != TILE_ELEMS {
            return Err(msg(format!(
                "vsa-h3: tile size {} needs the segment plan (H3Vsa::with_segments)",
                cfg.tile_size
            )));
        }
        Self::build(H3TilePlan::new(layout)?, heads, head_dim, cfg)
    }

    /// The general plan ([`H3TilePlan::from_segments`]): `cfg.tile_size`
    /// 64 or 128, reference videos as their own regions at
    /// `1 - ref_keep_rate`. FastH3 Omni's `p2_multi_region` VSA.
    pub fn with_segments(
        segments: &[VsaSegment],
        heads: usize,
        head_dim: usize,
        cfg: H3VsaConfig,
        ref_keep_rate: Option<f64>,
    ) -> Result<Self> {
        if let Some(r) = ref_keep_rate {
            if !(r > 0.0 && r <= 1.0) {
                return Err(msg(format!(
                    "vsa-h3: reference keep rate {r} outside (0, 1]"
                )));
            }
        }
        let plan =
            H3TilePlan::from_segments(segments, cfg.tile_size, ref_keep_rate.map(|r| 1.0 - r))?;
        Self::build(plan, heads, head_dim, cfg)
    }

    fn build(plan: H3TilePlan, heads: usize, head_dim: usize, cfg: H3VsaConfig) -> Result<Self> {
        if !(0.0..=1.0).contains(&cfg.sparsity) || heads == 0 || head_dim == 0 {
            return Err(msg(format!(
                "vsa-h3: sparsity {} with {heads} heads of {head_dim}",
                cfg.sparsity
            )));
        }
        let k_vid = plan.k_vid(cfg.sparsity);
        crate::rt::log::info(format_args!(
            "vsa-h3: {} prefix + {} video tiles of {} ({} region(s), keep {:?}), k_vid {k_vid}, {} of {} rows dense",
            plan.prefix_tiles,
            plan.video_tiles,
            plan.tile_elems,
            plan.spans.len(),
            plan.region_ks(cfg.sparsity),
            plan.prefix_rows,
            plan.seq
        ));
        #[cfg(feature = "cuda")]
        let device = if crate::rt::stats::device_expected() {
            let n = plan.num_tiles();
            let mut bias = CudaTensor::from_vec(
                (0..n)
                    .map(|j| {
                        if j < plan.prefix_tiles {
                            PREFIX_BIAS
                        } else {
                            0.0
                        }
                    })
                    .collect(),
                vec![n],
            )?;
            bias.pin_device()?;
            let prefix_branch_rows: Vec<u32> = (0..heads)
                .flat_map(|h| {
                    plan.prefix_row_tile
                        .iter()
                        .map(move |&t| (h * n + t as usize) as u32)
                })
                .collect();
            let general = if plan.is_general() {
                let ratio = plan.tile_elems / TILE_ELEMS;
                let phys_sizes: Vec<u32> = plan
                    .block_sizes
                    .iter()
                    .flat_map(|&s| {
                        (0..ratio as u32).map(move |h| {
                            s.saturating_sub(h * TILE_ELEMS as u32)
                                .min(TILE_ELEMS as u32)
                        })
                    })
                    .collect();
                let mut region_bias = Vec::with_capacity(plan.spans.len());
                for &(a, b) in &plan.spans {
                    let mut t = CudaTensor::from_vec(
                        (0..n)
                            .map(|j| {
                                if (a..b).contains(&j) {
                                    0.0
                                } else {
                                    -REGION_BIAS
                                }
                            })
                            .collect(),
                        vec![n],
                    )?;
                    t.pin_device()?;
                    region_bias.push(t);
                }
                let coarse_phys: Vec<u32> = (0..heads * n * ratio)
                    .map(|p| ((p / (n * ratio)) * n + (p % (n * ratio)) / ratio) as u32)
                    .collect();
                let seq = plan.seq;
                let dense: Vec<u32> = (0..heads)
                    .flat_map(|h| plan.dense_rows.iter().map(move |&r| (h * seq) as u32 + r))
                    .collect();
                Some(GeneralDev {
                    phys: crate::rt::ops::vsa_plan_upload(&plan.slot_src, &phys_sizes, TILE_ELEMS)?,
                    ratio,
                    region_bias,
                    coarse_phys_idx: crate::rt::ops::upload_row_indices(&coarse_phys)?,
                    dense_idx: crate::rt::ops::upload_row_indices(&dense)?,
                })
            } else {
                None
            };
            Some(DevicePlan {
                plan: crate::rt::ops::vsa_plan_upload(
                    &plan.slot_src,
                    &plan.block_sizes,
                    plan.tile_elems,
                )?,
                prefix_bias: bias,
                prefix_branch_idx: crate::rt::ops::upload_row_indices(&prefix_branch_rows)?,
                general,
            })
        } else {
            None
        };
        Ok(Self {
            plan,
            schedule: None,
            current: std::sync::atomic::AtomicUsize::new(k_vid),
            current_sparsity: std::sync::atomic::AtomicU64::new(cfg.sparsity.to_bits()),
            fp8: false,
            fp4: false,
            heads,
            head_dim,
            #[cfg(feature = "cuda")]
            group: cfg.group,
            #[cfg(feature = "cuda")]
            device,
        })
    }

    pub fn plan(&self) -> &H3TilePlan {
        &self.plan
    }

    /// The k_vid of the block about to run.
    pub fn k_vid(&self) -> usize {
        self.current.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Run `schedule` (per step and layer) around the default `sparsity`.
    /// A uniform schedule changes nothing.
    pub fn with_schedule(
        mut self,
        sparsity: f64,
        schedule: fastvideo_models::techniques::VsaSchedule,
    ) -> Self {
        if !schedule.is_uniform() {
            crate::rt::log::info(format_args!(
                "vsa-h3 schedule: {}",
                schedule.describe(sparsity)
            ));
            self.schedule = Some((sparsity, schedule));
        }
        self
    }

    /// The fine stage on the FP8 kernel ([`crate::rt::attn_fp8`]).
    pub fn with_fp8(mut self, on: bool) -> Self {
        self.fp8 = on;
        self
    }

    /// The fine stage on the sparse FP4 kernel ([`crate::rt::attn_fp4`]):
    /// Q K^T and P V on block-scaled FP4 tensor cores, the selection, the
    /// compression branch, the combine and the dense prefix rows unchanged.
    pub fn with_fp4(mut self, on: bool) -> Self {
        self.fp4 = on;
        self
    }

    /// Whether the fine stage runs on the sparse FP4 kernel.
    pub fn fp4(&self) -> bool {
        self.fp4
    }

    /// Set the k_vid for block `layer` of forward `step` (a no-op without a
    /// schedule). The block loop calls this before each VSA block.
    pub fn select(&self, step: usize, layer: usize) {
        if let Some((default, schedule)) = &self.schedule {
            let s = schedule.at(*default, step, layer);
            let k = self.plan.k_vid(s);
            self.current.store(k, std::sync::atomic::Ordering::Relaxed);
            self.current_sparsity
                .store(s.to_bits(), std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// `q`, `k`, `v` (post-norm, post-RoPE) and `gate` (`to_gate_compress`,
    /// neither normed nor rotated): `[1, H, S, D]` in packed order. Without a
    /// gate the compression branch is absent. Takes ownership so the inputs
    /// die as soon as their tiled copies exist.
    pub fn attend(
        &self,
        q: CudaTensor,
        k: CudaTensor,
        v: CudaTensor,
        gate: Option<CudaTensor>,
    ) -> Result<CudaTensor> {
        let shape = vec![1, self.heads, self.plan.seq, self.head_dim];
        if q.shape != shape
            || k.shape != shape
            || v.shape != shape
            || gate.as_ref().is_some_and(|g| g.shape != shape)
        {
            return Err(msg(format!(
                "vsa-h3: q {:?} k {:?} v {:?} for a plan of {shape:?}",
                q.shape, k.shape, v.shape
            )));
        }
        {
            // Density for benchmark.json: video query tiles keep every prefix
            // tile plus k_vid video tiles; prefix query tiles are dense.
            let (n, p, v) = (
                self.plan.num_tiles() as u64,
                self.plan.prefix_tiles as u64,
                self.plan.video_tiles as u64,
            );
            let kv = (self.k_vid() as u64).min(v);
            crate::rt::evalstats::vsa(self.heads, v * (p + kv) + p * n, n * n, v * kv, v * v);
        }
        #[cfg(feature = "cuda")]
        if let Some(device) = &self.device {
            // The VSA kernels read f32 ([`READS_F32`]). bf16-stored activations
            // (`FASTVIDEO_BF16_ACT`) are widened on the device — never a host
            // round trip — and the result is stored bf16 again.
            let like = q.clone();
            let out = self.attend_device(device, q, k, v, gate)?;
            return like.keep_dtype(out);
        }
        // CPU runs and tests only; with a device live this is an error, not a fallback.
        crate::rt::stats::host_fallback("vsa_h3", format_args!("{shape:?}"))?;
        let g = match &gate {
            Some(g) => Some(g.host_cow()?),
            None => None,
        };
        let out = if self.plan.is_general() {
            attention_host_regions(
                &q.host_cow()?,
                &k.host_cow()?,
                &v.host_cow()?,
                g.as_deref(),
                &self.plan,
                &self.plan.region_ks(self.sparsity()),
                self.heads,
                self.head_dim,
            )?
        } else {
            attention_host(
                &q.host_cow()?,
                &k.host_cow()?,
                &v.host_cow()?,
                g.as_deref(),
                &self.plan,
                self.k_vid(),
                self.heads,
                self.head_dim,
            )?
        };
        CudaTensor::from_vec(out, shape)
    }

    /// The sparsity of the block about to run.
    pub fn sparsity(&self) -> f64 {
        f64::from_bits(
            self.current_sparsity
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// [`Self::attend_device`] on a general plan: tiles of 128 as two
    /// 64-slot halves, a top-k per region, dense rows anywhere in the
    /// sequence. The mma.sync fine stage only (no dc / bf16 / FP8 / FP4).
    #[cfg(feature = "cuda")]
    fn attend_device_general(
        &self,
        dp: &DevicePlan,
        g: &GeneralDev,
        q: CudaTensor,
        k: CudaTensor,
        v: CudaTensor,
        gate: Option<CudaTensor>,
    ) -> Result<CudaTensor> {
        use crate::rt::stats::phase;
        use crate::rt::{device, ops};
        let (bh, seq, dim, n) = (
            self.heads,
            self.plan.seq,
            self.head_dim,
            self.plan.num_tiles(),
        );
        if dim != 128 || device::global_device().map_or(0, |d| d.sm_major) < 8 {
            return Err(msg(format!(
                "vsa-h3: the region plan needs head dim 128 on sm_80+ (got {dim})"
            )));
        }
        let scale = 1.0 / (dim as f32).sqrt();
        let err = |e: device::DeviceError| msg(e.to_string());
        let on_device = |t: &CudaTensor| -> Result<CudaTensor> {
            let mut t = if t.is_bf16() {
                t.to_f32_act()?
            } else {
                t.clone()
            };
            t.ensure_device()?;
            Ok(t)
        };
        let (q, k, v) = (on_device(&q)?, on_device(&k)?, on_device(&v)?);
        let gate = gate.as_ref().map(on_device).transpose()?;
        fn slice(t: &CudaTensor) -> Result<&cudarc::driver::CudaSlice<f32>> {
            t.device_slice()
                .ok_or_else(|| msg("vsa-h3: tensor has no device buffer"))
        }
        let (qd, kd, vd) = (slice(&q)?, slice(&k)?, slice(&v)?);

        // 1. Pooled scores over the logical tiles; compression branch.
        let (scores, coarse) = phase("vsa_h3_1_coarse", || {
            let qc = ops::vsa_tile_mean_round_device(qd, &dp.plan, bh, seq, dim, true)?;
            let kc = ops::vsa_tile_mean_round_device(kd, &dp.plan, bh, seq, dim, true)?;
            let mut scores = ops::alloc(bh * n * n)?;
            device::matmul_linear_wt_strided_batched_f32(
                &qc,
                &kc,
                &mut scores,
                bh,
                n,
                dim,
                n,
                scale,
            )
            .map_err(err)?;
            let coarse = match &gate {
                Some(_) => {
                    let vc = ops::vsa_tile_mean_round_device(vd, &dp.plan, bh, seq, dim, true)?;
                    let probs = ops::softmax_last_device(&scores, n)?;
                    let mut coarse = ops::alloc(bh * n * dim)?;
                    device::matmul_2d_strided_batched_f32(&probs, &vc, &mut coarse, bh, n, n, dim)
                        .map_err(err)?;
                    coarse
                }
                None => ops::fill_device(bh * n * dim, 0.0)?,
            };
            Ok::<_, TensorError>((scores, coarse))
        })?;

        // 2. Selection: every prefix tile, then each region's own top-k,
        //    written straight into the physical (64-slot) index lists.
        let ks = self.plan.region_ks(self.sparsity());
        let dense_all = self
            .plan
            .spans
            .iter()
            .zip(&ks)
            .all(|(&(a, b), &k)| k >= b - a);
        let ratio = g.ratio;
        let logical_cols = if dense_all {
            n
        } else {
            self.plan.prefix_tiles + ks.iter().sum::<usize>()
        };
        let phys_cols = logical_cols * ratio;
        let selected = phase("vsa_h3_2_select", || {
            let mut out = ops::alloc_u32(bh * n * ratio * phys_cols)?;
            if dense_all {
                ops::vsa_h3_expand_sel_device(None, &mut out, bh * n, n, 0, phys_cols, ratio)?;
                return Ok::<_, TensorError>(out);
            }
            let p = self.plan.prefix_tiles;
            if p > 0 {
                ops::vsa_h3_expand_sel_device(None, &mut out, bh * n, p, 0, phys_cols, ratio)?;
            }
            let scores_t = CudaTensor::from_device_slice(scores, vec![bh * n, n])?;
            let mut col = p;
            for ((&(a, b), &kr), bias) in self.plan.spans.iter().zip(&ks).zip(&g.region_bias) {
                let sel = if kr >= b - a {
                    // A whole region: its tiles in order.
                    None
                } else {
                    let biased = scores_t.add(bias)?;
                    Some(ops::vsa_topk_device(slice(&biased)?, bh * n, n, kr)?)
                };
                match &sel {
                    Some(sel) => ops::vsa_h3_expand_sel_device(
                        Some(sel),
                        &mut out,
                        bh * n,
                        kr,
                        col,
                        phys_cols,
                        ratio,
                    )?,
                    None => ops::vsa_h3_expand_range_device(
                        &mut out,
                        bh * n,
                        a,
                        b - a,
                        col,
                        phys_cols,
                        ratio,
                    )?,
                }
                col += kr.min(b - a);
            }
            Ok(out)
        })?;

        // 3. Fine stage on the physical tiles; dense query tiles are
        //    recomputed below, so the grid starts after them.
        let np = n * ratio;
        let pp = self.plan.prefix_tiles * ratio;
        let (q_base, q_tiles) = if !dense_all && pp > 0 && pp < np {
            (pp, np - pp)
        } else {
            (0, np)
        };
        let sparse = phase("vsa_h3_3_mma", || {
            ops::vsa_mma_attn_range_device(
                qd, kd, vd, &selected, &g.phys, bh, seq, dim, phys_cols, scale, q_base, q_tiles,
            )
        })?;
        let coarse_phys = ops::index_select_rows_idx_device(&coarse, dim, &g.coarse_phys_idx)?;
        let mut out = ops::fill_device(bh * seq * dim, 0.0)?;
        let gate_slice = gate.as_ref().map(slice).transpose()?;
        ops::vsa_combine_round_device(
            &sparse,
            &coarse_phys,
            gate_slice,
            &g.phys,
            &mut out,
            bh,
            np,
            0,
            seq,
            dim,
            true,
        )?;
        let rows = self.plan.prefix_rows;
        if dense_all || rows == 0 {
            return CudaTensor::from_device_slice(out, vec![1, bh, seq, dim]);
        }

        // 4. Dense query rows, wherever they sit: gathered, SDPA against all
        //    keys, their compression term added, scattered back.
        phase("vsa_h3_4_prefix_dense", || {
            let gather = |t: &cudarc::driver::CudaSlice<f32>| -> Result<CudaTensor> {
                CudaTensor::from_device_slice(
                    ops::index_select_rows_idx_device(t, dim, &g.dense_idx)?,
                    vec![1, bh, rows, dim],
                )
            };
            let mut dense = crate::rt::sdpa::sdpa(
                &gather(qd)?,
                &k,
                &v,
                &crate::rt::sdpa::Plan::dense(Some(scale)),
            )?;
            if let Some(gs) = gate_slice {
                let branch = dp.prefix_branch(&coarse, dim)?;
                let term = branch
                    .reshape(vec![1, bh, rows, dim])?
                    .quantize_bf16()?
                    .mul(&gather(gs)?.quantize_bf16()?)?
                    .quantize_bf16()?;
                dense = dense.quantize_bf16()?.add(&term)?.quantize_bf16()?;
            }
            let mut dense = dense.to_f32_act()?;
            dense.ensure_device()?;
            let merged = ops::ltx_index_copy_rows_device(&out, slice(&dense)?, &g.dense_idx, dim)?;
            CudaTensor::from_device_slice(merged, vec![1, bh, seq, dim])
        })
    }

    #[cfg(feature = "cuda")]
    fn attend_device(
        &self,
        dp: &DevicePlan,
        q: CudaTensor,
        k: CudaTensor,
        v: CudaTensor,
        gate: Option<CudaTensor>,
    ) -> Result<CudaTensor> {
        use crate::rt::stats::phase;
        use crate::rt::{device, ops};
        let (bh, seq, dim, n) = (
            self.heads,
            self.plan.seq,
            self.head_dim,
            self.plan.num_tiles(),
        );
        let scale = 1.0 / (dim as f32).sqrt();
        if let Some(g) = &dp.general {
            return self.attend_device_general(dp, g, q, k, v, gate);
        }
        let k_vid = self.k_vid();
        let err = |e: device::DeviceError| msg(e.to_string());
        if let Some(out) = self.attend_device_dc(dp, &q, &k, &v, gate.as_ref())? {
            return Ok(out);
        }
        if let Some(out) = self.attend_device_b16(dp, &q, &k, &v, gate.as_ref())? {
            return Ok(out);
        }
        let on_device = |t: &CudaTensor| -> Result<CudaTensor> {
            let mut t = if t.is_bf16() {
                t.to_f32_act()?
            } else {
                t.clone()
            };
            t.ensure_device()?;
            Ok(t)
        };
        let (q, k, v) = (on_device(&q)?, on_device(&k)?, on_device(&v)?);
        let gate = gate.as_ref().map(on_device).transpose()?;
        fn slice(t: &CudaTensor) -> Result<&cudarc::driver::CudaSlice<f32>> {
            t.device_slice()
                .ok_or_else(|| msg("vsa-h3: tensor has no device buffer"))
        }
        let (qd, kd, vd) = (slice(&q)?, slice(&k)?, slice(&v)?);

        // 1. Pooled scores in pinned float32: they decide the selection.
        let (scores, coarse) = phase("vsa_h3_1_coarse", || {
            let qc = ops::vsa_tile_mean_round_device(qd, &dp.plan, bh, seq, dim, true)?;
            let kc = ops::vsa_tile_mean_round_device(kd, &dp.plan, bh, seq, dim, true)?;
            let mut scores = ops::alloc(bh * n * n)?;
            device::matmul_linear_wt_strided_batched_f32(
                &qc,
                &kc,
                &mut scores,
                bh,
                n,
                dim,
                n,
                scale,
            )
            .map_err(err)?;
            // 2. Compression branch: softmax over all tiles, unmasked.
            let coarse = match &gate {
                Some(_) => {
                    let vc = ops::vsa_tile_mean_round_device(vd, &dp.plan, bh, seq, dim, true)?;
                    let probs = ops::softmax_last_device(&scores, n)?;
                    let mut coarse = ops::alloc(bh * n * dim)?;
                    device::matmul_2d_strided_batched_f32(&probs, &vc, &mut coarse, bh, n, n, dim)
                        .map_err(err)?;
                    coarse
                }
                // `vsa_combine` adds `coarse` ungated when there is no gate; H3
                // without a gate has no branch at all.
                None => ops::fill_device(bh * n * dim, 0.0)?,
            };
            Ok::<_, TensorError>((scores, coarse))
        })?;

        // 3. Selection: all prefix tiles + top-k_vid video tiles, as one top-k
        //    over scores whose prefix columns were lifted above everything.
        let topk = if k_vid >= self.plan.video_tiles {
            n
        } else {
            self.plan.prefix_tiles + k_vid
        };
        let selected = phase("vsa_h3_2_select", || {
            let biased =
                CudaTensor::from_device_slice(scores, vec![bh * n, n])?.add(&dp.prefix_bias)?;
            ops::vsa_topk_device(slice(&biased)?, bh * n, n, topk)
        })?;

        // 4. Fine stage. Prefix query tiles are overwritten by SDPA below, so
        //    the tensor-core grid starts at `prefix_tiles` unless this pass is
        //    already dense (topk == n) and those rows are the final output.
        let mut out = ops::fill_device(bh * seq * dim, 0.0)?;
        let gate_slice = gate.as_ref().map(slice).transpose()?;
        let sm = device::global_device().map_or(0, |d| d.sm_major);
        let forced_gather = fastvideo_models::techniques::kernels::choice(
            fastvideo_models::techniques::kernels::KernelOp::VsaAttention,
        ) == "gather";
        if sm >= 8 && dim == 128 && !forced_gather {
            let prefix = self.plan.prefix_tiles;
            let (q_base, q_tiles) = if topk < n && prefix > 0 && prefix < n {
                (prefix, n - prefix)
            } else {
                (0, n)
            };
            let sparse = phase("vsa_h3_3_mma", || {
                if self.fp4 {
                    use crate::rt::attn_fp4::{vsa_fine, Fp4In};
                    return vsa_fine(
                        &Fp4In::F32 {
                            q: qd,
                            k: kd,
                            v: vd,
                        },
                        &selected,
                        &dp.plan,
                        bh,
                        seq,
                        topk,
                        scale,
                        q_base,
                        q_tiles,
                    );
                }
                if self.fp8 && crate::rt::attn_fp8::supported() {
                    return crate::rt::attn_fp8::vsa_fine(
                        qd, kd, vd, &selected, &dp.plan, bh, seq, dim, topk, scale, q_base, q_tiles,
                    );
                }
                ops::vsa_mma_attn_range_device(
                    qd, kd, vd, &selected, &dp.plan, bh, seq, dim, topk, scale, q_base, q_tiles,
                )
            })?;
            ops::vsa_combine_round_device(
                &sparse, &coarse, gate_slice, &dp.plan, &mut out, bh, n, 0, seq, dim, true,
            )?;
        } else {
            let (rows, len) = (TILE_ELEMS, topk * TILE_ELEMS);
            let mut q_base = if topk < n { self.plan.prefix_tiles } else { 0 };
            while q_base < n {
                let g = self.group.min(n - q_base);
                let (kg, vg) = ops::vsa_gather_kv_device(
                    kd, vd, &selected, &dp.plan, bh, g, seq, dim, topk, q_base,
                )?;
                let qt = ops::vsa_gather_q_device(qd, &dp.plan, bh, g, q_base, seq, dim)?;
                let mut s = ops::alloc(bh * g * rows * len)?;
                device::matmul_linear_wt_strided_batched_bf16(
                    &qt,
                    &kg,
                    &mut s,
                    bh * g,
                    rows,
                    dim,
                    len,
                    scale,
                )
                .map_err(err)?;
                ops::vsa_mask_pad_device(&mut s, &selected, &dp.plan, bh, g, rows, topk, q_base)?;
                let p = ops::softmax_last_bf16_device(&s, len)?;
                drop(s);
                let mut sparse = ops::alloc(bh * g * rows * dim)?;
                device::matmul_2d_strided_batched_bf16(
                    &p,
                    &vg,
                    &mut sparse,
                    bh * g,
                    rows,
                    len,
                    dim,
                )
                .map_err(err)?;
                ops::vsa_combine_round_device(
                    &sparse, &coarse, gate_slice, &dp.plan, &mut out, bh, g, q_base, seq, dim, true,
                )?;
                q_base += g;
            }
        }
        let mut out = out;
        let prefix = self.plan.prefix_rows;
        if topk == n || prefix == 0 {
            // every query already saw every tile
            return CudaTensor::from_device_slice(out, vec![1, bh, seq, dim]);
        }

        // 5. Text / audio query rows are dense: recompute those few rows
        //    against all keys and add their compression term.
        phase("vsa_h3_4_prefix_dense", || {
            let mut dense = crate::rt::sdpa::sdpa(
                &q.narrow(2, 0, prefix)?,
                &k,
                &v,
                &crate::rt::sdpa::Plan::dense(Some(scale)),
            )?;
            if let Some(g) = &gate {
                let branch = dp.prefix_branch(&coarse, dim)?;
                // bf16(bf16(dense) + bf16(bf16(coarse) * gate)), as the combine kernel.
                let term = branch
                    .reshape(vec![1, bh, prefix, dim])?
                    .quantize_bf16()?
                    .mul(&g.narrow(2, 0, prefix)?.quantize_bf16()?)?
                    .quantize_bf16()?;
                dense = dense
                    .quantize_bf16()?
                    .add(&term)?
                    .quantize_bf16()?
                    .to_f32_act()?;
            }
            // The dense rows go straight into the head of `out` (the fine
            // stage left them for this), not through a narrow + cat of the
            // whole output (FASTVIDEO_H3_FUSE; the same bytes either way).
            if super::fused16::fuse_enabled() && !dense.is_bf16() {
                if let Some(d) = dense.device_slice() {
                    ops::block_copy_device(
                        d,
                        &mut out,
                        bh,
                        prefix * dim,
                        prefix * dim,
                        seq * dim,
                        0,
                        0,
                    )?;
                    return CudaTensor::from_device_slice(out, vec![1, bh, seq, dim]);
                }
            }
            let out = CudaTensor::from_device_slice(out, vec![1, bh, seq, dim])?;
            CudaTensor::cat(&[&dense, &out.narrow(2, prefix, seq - prefix)?], 2)
        })
    }

    /// [`Self::attend_device`] on the datacenter kernels (9.0 / 10.0, WP-D):
    /// one prep launch tiles q/k/v and pools their tile means (bit for bit
    /// `vsa_tile_qkv` + `vsa_tile_mean`, so the f32 scores and the selection
    /// are unchanged), and the KV-tile-list fine kernel writes H3's bf16
    /// combine straight into token order (no `sparse` buffer, no combine
    /// launch). q/k/v/gate are read in their stored dtype (f32 or bf16, the
    /// same bits: every read rounds to bf16). `None` when the dc kernels are
    /// off or absent, an input is not a device tensor, or the FP8 fine stage
    /// is on: the caller runs the mma.sync path.
    #[cfg(feature = "cuda")]
    fn attend_device_dc(
        &self,
        dp: &DevicePlan,
        q: &CudaTensor,
        k: &CudaTensor,
        v: &CudaTensor,
        gate: Option<&CudaTensor>,
    ) -> Result<Option<CudaTensor>> {
        use crate::rt::attn_dc::{self, VsaEpilogue, VsaGate, VsaPrepIn};
        use crate::rt::stats::phase;
        use crate::rt::{device, ops};
        let (bh, seq, dim, n) = (
            self.heads,
            self.plan.seq,
            self.head_dim,
            self.plan.num_tiles(),
        );
        if dim != attn_dc::DC_HEAD_DIM
            || self.fp4
            || (self.fp8 && crate::rt::attn_fp8::supported())
            || !attn_dc::vsa_enabled()
        {
            return Ok(None);
        }
        let prep_in = match (q.device_slice(), k.device_slice(), v.device_slice()) {
            (Some(q), Some(k), Some(v)) => VsaPrepIn::F32 {
                q,
                k,
                v,
                round16: true,
            },
            _ => match (
                q.device_slice_bf16(),
                k.device_slice_bf16(),
                v.device_slice_bf16(),
            ) {
                (Some(q), Some(k), Some(v)) => VsaPrepIn::Bf16 { q, k, v },
                _ => return Ok(None),
            },
        };
        let gate_dc = match gate {
            None => VsaGate::None,
            Some(g) => match (g.device_slice(), g.device_slice_bf16()) {
                (Some(g), _) => VsaGate::F32(g),
                (None, Some(g)) => VsaGate::Bf16(g),
                (None, None) => return Ok(None),
            },
        };
        let scale = 1.0 / (dim as f32).sqrt();
        let err = |e: device::DeviceError| msg(e.to_string());
        let topk = if self.k_vid() >= self.plan.video_tiles {
            n
        } else {
            self.plan.prefix_tiles + self.k_vid()
        };
        let prefix_tiles = self.plan.prefix_tiles;
        let (q_base, q_tiles) = if topk < n && prefix_tiles > 0 && prefix_tiles < n {
            (prefix_tiles, n - prefix_tiles)
        } else {
            (0, n)
        };

        // 1. Prep (tiles + means), then the pooled f32 scores and the
        //    compression branch, exactly as the f32 path.
        let Some((prep, scores, coarse)) = phase("vsa_h3_1_coarse", || {
            let Some(prep) = attn_dc::vsa_prep(prep_in, &dp.plan, bh, seq, gate.is_some())? else {
                return Ok::<_, TensorError>(None);
            };
            let mut scores = ops::alloc(bh * n * n)?;
            device::matmul_linear_wt_strided_batched_f32(
                &prep.qc,
                &prep.kc,
                &mut scores,
                bh,
                n,
                dim,
                n,
                scale,
            )
            .map_err(err)?;
            let coarse = match &prep.vc {
                Some(vc) => {
                    let probs = ops::softmax_last_device(&scores, n)?;
                    let mut coarse = ops::alloc(bh * n * dim)?;
                    device::matmul_2d_strided_batched_f32(&probs, vc, &mut coarse, bh, n, n, dim)
                        .map_err(err)?;
                    coarse
                }
                None => ops::fill_device(bh * n * dim, 0.0)?,
            };
            Ok(Some((prep, scores, coarse)))
        })?
        else {
            return Ok(None);
        };
        // 2. Selection: all prefix tiles + the top k_vid video tiles.
        let selected = phase("vsa_h3_2_select", || {
            let biased =
                CudaTensor::from_device_slice(scores, vec![bh * n, n])?.add(&dp.prefix_bias)?;
            let b = biased
                .device_slice()
                .ok_or_else(|| msg("vsa-h3: biased scores have no device buffer"))?;
            ops::vsa_topk_device(b, bh * n, n, topk)
        })?;
        if crate::rt::envflag::bool_flag("FASTVIDEO_VSA_UNION_LOG", false) {
            // Diagnostic: how much larger the sm_100 kernel's union of two
            // query tiles' selections is than one selection (1.0 = identical).
            let sel = device::global_device()
                .ok_or_else(|| msg("vsa-h3: no device"))?
                .stream
                .memcpy_dtov(&selected)
                .map_err(|e| msg(e.to_string()))?;
            let (mut sum, mut pairs) = (0.0f64, 0usize);
            for h in 0..bh {
                let mut t = q_base;
                while t + 1 < q_base + q_tiles {
                    let row = |x: usize| &sel[(h * n + x) * topk..(h * n + x + 1) * topk];
                    let mut u: Vec<u32> = row(t).iter().chain(row(t + 1)).copied().collect();
                    u.sort_unstable();
                    u.dedup();
                    sum += u.len() as f64 / topk as f64;
                    pairs += 1;
                    t += 2;
                }
            }
            crate::rt::log::info(format_args!(
                "vsa-h3 union: {:.3} x topk {topk} over {pairs} query-tile pairs",
                sum / pairs.max(1) as f64
            ));
        }
        // 3. Fine stage + combine into token order. Prefix query rows (outside
        //    the range when sparse) are written by the dense pass below.
        let mut out = ops::fill_device(bh * seq * dim, 0.0)?;
        phase("vsa_h3_3_mma", || {
            let fused = attn_dc::vsa_fine(
                &prep.qt,
                &prep.kt,
                &prep.vt,
                &selected,
                &dp.plan,
                bh,
                topk,
                scale,
                q_base,
                q_tiles,
                VsaEpilogue::CombineRound16 {
                    out: &mut out,
                    coarse: &coarse,
                    gate: match &gate_dc {
                        VsaGate::None => VsaGate::None,
                        VsaGate::F32(g) => VsaGate::F32(g),
                        VsaGate::Bf16(g) => VsaGate::Bf16(g),
                    },
                    seq,
                },
            )?;
            if fused {
                ops::log_vsa_dc_once();
                return Ok::<_, TensorError>(());
            }
            // The shape is outside the dc kernel: the mma.sync fine stage on
            // the same tiles, then the ordinary combine.
            let sparse = ops::vsa_mma_attn_tiled_device(
                &prep.qt, &prep.kt, &prep.vt, &selected, &dp.plan, bh, dim, topk, scale, q_base,
                q_tiles,
            )?;
            match &gate_dc {
                VsaGate::Bf16(g) => ops::vsa_combine_gate16_device(
                    &sparse,
                    &coarse,
                    Some(*g),
                    &dp.plan,
                    &mut out,
                    bh,
                    n,
                    0,
                    seq,
                    dim,
                ),
                VsaGate::F32(g) => ops::vsa_combine_round_device(
                    &sparse,
                    &coarse,
                    Some(*g),
                    &dp.plan,
                    &mut out,
                    bh,
                    n,
                    0,
                    seq,
                    dim,
                    true,
                ),
                VsaGate::None => ops::vsa_combine_round_device(
                    &sparse, &coarse, None, &dp.plan, &mut out, bh, n, 0, seq, dim, true,
                ),
            }
        })?;
        drop(prep);
        let prefix = self.plan.prefix_rows;
        if topk == n || prefix == 0 {
            return Ok(Some(CudaTensor::from_device_slice(
                out,
                vec![1, bh, seq, dim],
            )?));
        }
        // 4. Text / audio query rows: dense against all keys, plus their
        //    compression term (the bf16 path's code; the SDPA quantizes its
        //    operands to bf16 whatever they are stored as).
        phase("vsa_h3_4_prefix_dense", || {
            let mut dense = crate::rt::sdpa::sdpa(
                &q.narrow(2, 0, prefix)?,
                k,
                v,
                &crate::rt::sdpa::Plan::dense(Some(scale)),
            )?;
            if let Some(g) = gate {
                let branch = dp.prefix_branch(&coarse, dim)?;
                let term = branch
                    .reshape(vec![1, bh, prefix, dim])?
                    .quantize_bf16()?
                    .mul(&g.narrow(2, 0, prefix)?.quantize_bf16()?)?
                    .quantize_bf16()?;
                dense = dense
                    .quantize_bf16()?
                    .add(&term)?
                    .quantize_bf16()?
                    .to_f32_act()?;
            }
            let mut dense = if dense.is_bf16() {
                dense.to_f32_act()?
            } else {
                dense
            };
            dense.ensure_device()?;
            if let Some(d) = dense.device_slice() {
                ops::block_copy_device(
                    d,
                    &mut out,
                    bh,
                    prefix * dim,
                    prefix * dim,
                    seq * dim,
                    0,
                    0,
                )?;
                return Ok(Some(CudaTensor::from_device_slice(
                    out,
                    vec![1, bh, seq, dim],
                )?));
            }
            let out = CudaTensor::from_device_slice(out, vec![1, bh, seq, dim])?;
            Ok(Some(CudaTensor::cat(
                &[&dense, &out.narrow(2, prefix, seq - prefix)?],
                2,
            )?))
        })
    }

    /// [`Self::attend_device`] on bf16 q/k/v/gate (`FASTVIDEO_BF16_ACT`),
    /// without widening them to f32: tile means, tiling and the combine read
    /// the bf16 buffers directly (`vsa_tile_mean_b16`, `vsa_tile_qkv_b16`,
    /// `vsa_combine_g16`). The f32 path rounds every one of those reads to
    /// bf16, so the result is the same bits. `None` when an input is not a
    /// device bf16 tensor, the fine stage is not the tensor-core kernel, or
    /// `FASTVIDEO_VSA_BF16=0`: the caller runs the f32 path.
    #[cfg(feature = "cuda")]
    fn attend_device_b16(
        &self,
        dp: &DevicePlan,
        q: &CudaTensor,
        k: &CudaTensor,
        v: &CudaTensor,
        gate: Option<&CudaTensor>,
    ) -> Result<Option<CudaTensor>> {
        use crate::rt::stats::phase;
        use crate::rt::{device, ops};
        if !crate::rt::envflag::bool_flag("FASTVIDEO_VSA_BF16", true) {
            return Ok(None);
        }
        let (bh, seq, dim, n) = (
            self.heads,
            self.plan.seq,
            self.head_dim,
            self.plan.num_tiles(),
        );
        let sm = device::global_device().map_or(0, |d| d.sm_major);
        let forced_gather = fastvideo_models::techniques::kernels::choice(
            fastvideo_models::techniques::kernels::KernelOp::VsaAttention,
        ) == "gather";
        if sm < 8 || dim != 128 || forced_gather {
            return Ok(None);
        }
        let (Some(qd), Some(kd), Some(vd)) = (
            q.device_slice_bf16(),
            k.device_slice_bf16(),
            v.device_slice_bf16(),
        ) else {
            return Ok(None);
        };
        let gd = match gate {
            Some(g) => match g.device_slice_bf16() {
                Some(s) => Some(s),
                None => return Ok(None),
            },
            None => None,
        };
        static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        crate::rt::log::info_once(
            &LOGGED,
            format_args!("vsa-h3: bf16 inputs read in place (no f32 widening)"),
        );
        let scale = 1.0 / (dim as f32).sqrt();
        let err = |e: device::DeviceError| msg(e.to_string());

        let (scores, coarse) = phase("vsa_h3_1_coarse", || {
            let qc = ops::vsa_tile_mean_bf16_device(qd, &dp.plan, bh, seq, dim)?;
            let kc = ops::vsa_tile_mean_bf16_device(kd, &dp.plan, bh, seq, dim)?;
            let mut scores = ops::alloc(bh * n * n)?;
            device::matmul_linear_wt_strided_batched_f32(
                &qc,
                &kc,
                &mut scores,
                bh,
                n,
                dim,
                n,
                scale,
            )
            .map_err(err)?;
            let coarse = match gd {
                Some(_) => {
                    let vc = ops::vsa_tile_mean_bf16_device(vd, &dp.plan, bh, seq, dim)?;
                    let probs = ops::softmax_last_device(&scores, n)?;
                    let mut coarse = ops::alloc(bh * n * dim)?;
                    device::matmul_2d_strided_batched_f32(&probs, &vc, &mut coarse, bh, n, n, dim)
                        .map_err(err)?;
                    coarse
                }
                None => ops::fill_device(bh * n * dim, 0.0)?,
            };
            Ok::<_, TensorError>((scores, coarse))
        })?;
        let topk = if self.k_vid() >= self.plan.video_tiles {
            n
        } else {
            self.plan.prefix_tiles + self.k_vid()
        };
        let selected = phase("vsa_h3_2_select", || {
            let biased =
                CudaTensor::from_device_slice(scores, vec![bh * n, n])?.add(&dp.prefix_bias)?;
            let b = biased
                .device_slice()
                .ok_or_else(|| msg("vsa-h3: biased scores have no device buffer"))?;
            ops::vsa_topk_device(b, bh * n, n, topk)
        })?;
        let mut out = ops::fill_device(bh * seq * dim, 0.0)?;
        let prefix_tiles = self.plan.prefix_tiles;
        let (q_base, q_tiles) = if topk < n && prefix_tiles > 0 && prefix_tiles < n {
            (prefix_tiles, n - prefix_tiles)
        } else {
            (0, n)
        };
        let sparse = phase("vsa_h3_3_mma", || {
            if self.fp4 {
                use crate::rt::attn_fp4::{vsa_fine, Fp4In};
                return vsa_fine(
                    &Fp4In::Bf16 {
                        q: qd,
                        k: kd,
                        v: vd,
                    },
                    &selected,
                    &dp.plan,
                    bh,
                    seq,
                    topk,
                    scale,
                    q_base,
                    q_tiles,
                );
            }
            let (qt, kt, vt) = (
                ops::vsa_tile_qkv_bf16_device(qd, &dp.plan, bh, seq, dim)?,
                ops::vsa_tile_qkv_bf16_device(kd, &dp.plan, bh, seq, dim)?,
                ops::vsa_tile_qkv_bf16_device(vd, &dp.plan, bh, seq, dim)?,
            );
            ops::vsa_mma_attn_tiled_device(
                &qt, &kt, &vt, &selected, &dp.plan, bh, dim, topk, scale, q_base, q_tiles,
            )
        })?;
        ops::vsa_combine_gate16_device(
            &sparse, &coarse, gd, &dp.plan, &mut out, bh, n, 0, seq, dim,
        )?;
        drop(sparse);
        let prefix = self.plan.prefix_rows;
        if topk == n || prefix == 0 {
            return Ok(Some(CudaTensor::from_device_slice(
                out,
                vec![1, bh, seq, dim],
            )?));
        }
        // Text / audio query rows: dense against all keys, plus their
        // compression term, exactly as the f32 path (the SDPA quantizes its
        // operands to bf16 either way).
        phase("vsa_h3_4_prefix_dense", || {
            let mut dense = crate::rt::sdpa::sdpa(
                &q.narrow(2, 0, prefix)?,
                k,
                v,
                &crate::rt::sdpa::Plan::dense(Some(scale)),
            )?;
            if let Some(g) = gate {
                let branch = dp.prefix_branch(&coarse, dim)?;
                let term = branch
                    .reshape(vec![1, bh, prefix, dim])?
                    .quantize_bf16()?
                    .mul(&g.narrow(2, 0, prefix)?.quantize_bf16()?)?
                    .quantize_bf16()?;
                dense = dense
                    .quantize_bf16()?
                    .add(&term)?
                    .quantize_bf16()?
                    .to_f32_act()?;
            }
            let dense = if dense.is_bf16() {
                dense.to_f32_act()?
            } else {
                dense
            };
            let mut dense = dense;
            dense.ensure_device()?;
            if let Some(d) = dense.device_slice() {
                ops::block_copy_device(
                    d,
                    &mut out,
                    bh,
                    prefix * dim,
                    prefix * dim,
                    seq * dim,
                    0,
                    0,
                )?;
                return Ok(Some(CudaTensor::from_device_slice(
                    out,
                    vec![1, bh, seq, dim],
                )?));
            }
            let out = CudaTensor::from_device_slice(out, vec![1, bh, seq, dim])?;
            Ok(Some(CudaTensor::cat(
                &[&dense, &out.narrow(2, prefix, seq - prefix)?],
                2,
            )?))
        })
    }
}

/// The H3 block's glue around VSA (`FASTVIDEO_H3_GLUE`, transformer.rs):
/// which dtype its producers write, and the output before its rounding.
#[cfg(feature = "cuda")]
impl H3Vsa {
    /// Whether bf16 device q/k/v/gate reach the bf16-in-place kernels
    /// (`attend_device_dc`, else `attend_device_b16`) rather than being
    /// widened to f32: the same conditions those two check. The FP8 fine
    /// stage only exists on the f32 path.
    pub fn takes_bf16(&self) -> bool {
        if self.plan.is_general() {
            return false;
        }
        if self.device.is_none() || (self.fp8 && crate::rt::attn_fp8::supported()) {
            return false;
        }
        if crate::rt::attn_dc::vsa_enabled() && self.head_dim == crate::rt::attn_dc::DC_HEAD_DIM {
            return true;
        }
        let sm = crate::rt::device::global_device().map_or(0, |d| d.sm_major);
        let forced_gather = fastvideo_models::techniques::kernels::choice(
            fastvideo_models::techniques::kernels::KernelOp::VsaAttention,
        ) == "gather";
        crate::rt::envflag::bool_flag("FASTVIDEO_VSA_BF16", true)
            && sm >= 8
            && self.head_dim == 128
            && !forced_gather
    }

    /// [`Self::attend`] on the device without rounding the result to the
    /// inputs' dtype: the f32 output, which the caller rounds to bf16 itself
    /// (a fused head merge reads it). `None` without a device plan.
    pub fn attend_unrounded(
        &self,
        q: CudaTensor,
        k: CudaTensor,
        v: CudaTensor,
        gate: Option<CudaTensor>,
    ) -> Result<Option<CudaTensor>> {
        let Some(device) = &self.device else {
            return Ok(None);
        };
        let shape = vec![1, self.heads, self.plan.seq, self.head_dim];
        if q.shape != shape
            || k.shape != shape
            || v.shape != shape
            || gate.as_ref().is_some_and(|g| g.shape != shape)
        {
            return Err(msg(format!(
                "vsa-h3: q {:?} k {:?} v {:?} for a plan of {shape:?}",
                q.shape, k.shape, v.shape
            )));
        }
        let (n, p, vt) = (
            self.plan.num_tiles() as u64,
            self.plan.prefix_tiles as u64,
            self.plan.video_tiles as u64,
        );
        let kv = (self.k_vid() as u64).min(vt);
        crate::rt::evalstats::vsa(self.heads, vt * (p + kv) + p * n, n * n, vt * kv, vt * vt);
        self.attend_device(device, q, k, v, gate).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rt::sdpa::{sdpa, Plan};

    fn seeded(n: usize, k: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 * k).sin() * 1.7 + (i as f32 * 0.013).cos()) * 0.6)
            .collect()
    }

    /// 70 text rows, 2 x 33 audio rows, a 5 x 4 x 6 video grid.
    fn layout() -> H3PackedLayout {
        H3PackedLayout::new(70, (5, 8, 12), 33, [1, 2, 2]).unwrap()
    }

    /// A schedule moves k_vid per (step, layer); a uniform one never does.
    #[test]
    fn a_vsa_schedule_selects_k_vid_per_step_and_layer() {
        use fastvideo_models::techniques::{StepSet, VsaSchedule};
        let l = layout();
        let cfg = H3VsaConfig {
            sparsity: 0.75,
            group: 8,
            tile_size: 64,
        };
        let plain = H3Vsa::new(&l, 2, 8, cfg).unwrap();
        let k0 = plain.k_vid();
        plain.select(0, 0);
        assert_eq!(plain.k_vid(), k0, "no schedule: select is a no-op");
        let uniform = H3Vsa::new(&l, 2, 8, cfg)
            .unwrap()
            .with_schedule(0.75, VsaSchedule::default());
        uniform.select(3, 7);
        assert_eq!(uniform.k_vid(), k0);
        let s = VsaSchedule {
            per_step: [(0, 0.5)].into(),
            dense_steps: StepSet::empty(),
            dense_layers: StepSet::parse("1").unwrap(),
            dense_sparsity: 0.0,
        };
        let v = H3Vsa::new(&l, 2, 8, cfg).unwrap().with_schedule(0.75, s);
        let p = v.plan().clone();
        v.select(0, 0);
        assert_eq!(v.k_vid(), p.k_vid(0.5));
        v.select(2, 1);
        assert_eq!(v.k_vid(), p.video_tiles, "a dense layer keeps every tile");
        v.select(2, 0);
        assert_eq!(v.k_vid(), p.k_vid(0.75));
    }

    #[test]
    fn prefix_tiles_are_segment_pure_and_video_tiles_are_cubes() {
        let l = layout();
        let p = H3TilePlan::new(&l).unwrap();
        // text 70 -> 64 + 6; audio 66 -> 64 + 2; video 5x4x6 -> 2 x 1 x 2 cubes.
        assert_eq!((p.prefix_tiles, p.video_tiles, p.prefix_rows), (4, 4, 136));
        assert_eq!(&p.block_sizes[..4], &[64, 6, 64, 2]);
        assert_eq!(&p.block_sizes[4..], &[4 * 4 * 4, 4 * 4 * 2, 4 * 4, 4 * 2]);
        assert_eq!(p.slot_src[64 + 5], 69, "last text row");
        assert_eq!(
            p.slot_src[64 + 6],
            -1,
            "a text tile is never topped up with audio"
        );
        assert_eq!(p.slot_src[2 * 64], 70, "audio starts its own tile");
        assert_eq!(p.slot_src[4 * 64], 136, "first video token");
        assert_eq!(p.slot_src[4 * 64 + 1], 137);
        assert_eq!(
            (
                p.prefix_row_tile[63],
                p.prefix_row_tile[64],
                p.prefix_row_tile[70],
                p.prefix_row_tile[135]
            ),
            (0, 1, 2, 3)
        );
        // Every packed row is in exactly one slot.
        let mut seen = vec![0u8; p.seq];
        p.slot_src
            .iter()
            .filter(|&&s| s >= 0)
            .for_each(|&s| seen[s as usize] += 1);
        assert!(seen.iter().all(|&c| c == 1));
    }

    #[test]
    fn the_spec_tile_counts_hold_for_5_and_15_seconds() {
        use fastvideo_models::h3::config::H3Geometry;
        for (seconds, prefix, video, k_vid) in [(5, 11, 660, 132), (15, 23, 1782, 357)] {
            let l = H3PackedLayout::from_geometry(&H3Geometry::default_16x9(seconds).unwrap(), 256)
                .unwrap();
            let p = H3TilePlan::new(&l).unwrap();
            assert_eq!(
                (p.prefix_tiles, p.video_tiles, p.k_vid(0.8)),
                (prefix, video, k_vid),
                "{seconds} s"
            );
            // MMA skips prefix query tiles whenever SDPA will overwrite them.
            assert!(
                prefix < p.num_tiles(),
                "{seconds} s: prefix skip needs a video tail"
            );
        }
    }

    #[test]
    fn the_mask_exempts_prefix_columns_and_keeps_prefix_queries_dense() {
        // 2 prefix + 4 video tiles, k_vid = 1. Scores favour column 0 everywhere
        // and, among video columns, column 3 for even rows and 5 for odd.
        let n = 6;
        let scores: Vec<f32> = (0..n * n)
            .map(|ij| {
                let (i, j) = (ij / n, ij % n);
                if j == 0 {
                    9.0
                } else if j == 3 + 2 * (i % 2) {
                    5.0
                } else {
                    j as f32 * 0.1
                }
            })
            .collect();
        let mask = block_mask(&scores, 2, 1);
        let row = |i: usize| -> Vec<usize> { (0..n).filter(|&j| mask[i * n + j]).collect() };
        assert_eq!(
            row(0),
            vec![0, 1, 2, 3, 4, 5],
            "a prefix query tile sees everything"
        );
        assert_eq!(row(1), vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(
            row(2),
            vec![0, 1, 3],
            "prefix columns forced; one video column by score"
        );
        assert_eq!(row(3), vec![0, 1, 5]);
        // A prefix column with a poor score still does not cost a video slot.
        assert!(mask[4 * n + 1] && scores[4 * n + 1] < scores[4 * n + 4]);
        assert!(
            block_mask(&scores, 2, 4).iter().all(|&m| m),
            "k_vid = all video tiles is dense"
        );
    }

    /// FastH3 Omni's shape in miniature: text, an image reference, a video
    /// reference with its soundtrack, target audio and video.
    fn omni_segments() -> Vec<VsaSegment> {
        vec![
            VsaSegment::Dense(70),
            VsaSegment::Dense(20),
            VsaSegment::Dense(6),
            VsaSegment::Region((2, 4, 10)),
            VsaSegment::Dense(10),
            VsaSegment::Region((5, 4, 12)),
        ]
    }

    #[test]
    fn the_segment_plan_tiles_128_with_reference_regions() {
        let p = H3TilePlan::from_segments(&omni_segments(), 128, Some(0.9)).unwrap();
        assert!(p.is_general());
        // Dense chunks never straddle: 70, 20, 6, 10 -> four prefix tiles.
        assert_eq!(p.prefix_tiles, 4);
        assert_eq!(&p.block_sizes[..4], &[70, 20, 6, 10]);
        // Dense rows: 0..96 then the target audio 176..186 (after the
        // reference video's 80 rows), in tile order.
        assert_eq!(p.prefix_rows, 106);
        assert_eq!(p.dense_rows[95], 95);
        assert_eq!(p.dense_rows[96], 176);
        // Reference video 2x4x10 in (4, 4, 8) tiles: 1 x 1 x 2 -> 64 + 16.
        assert_eq!(p.spans, vec![(4, 6), (6, 10)]);
        assert_eq!(&p.block_sizes[4..6], &[64, 16]);
        assert_eq!(p.slot_src[4 * 128], 96);
        assert_eq!(
            p.slot_src[4 * 128 + 8],
            106,
            "next row of the reference grid"
        );
        // Target 5x4x12: 2 x 1 x 2 tiles -> 128, 64, 32, 16.
        assert_eq!(&p.block_sizes[6..], &[128, 64, 32, 16]);
        assert_eq!(p.slot_src[6 * 128], 186);
        assert_eq!(p.seq, 186 + 240);
        let mut seen = vec![0u8; p.seq];
        p.slot_src
            .iter()
            .filter(|&&x| x >= 0)
            .for_each(|&x| seen[x as usize] += 1);
        assert!(seen.iter().all(|&c| c == 1));
        // Budgets: the reference keeps ceil(0.1 * 2) = 1, the target
        // ceil(0.5 * 4) = 2; sparsity 0 keeps everything.
        assert_eq!(p.region_ks(0.5), vec![1, 2]);
        assert_eq!(p.region_ks(0.0), vec![2, 4]);
        // Two regions without a keep rate are refused.
        assert!(H3TilePlan::from_segments(&omni_segments(), 128, None).is_err());
    }

    /// The plan and mask against FastVideo's own `_h3_segment_tile_geometry`
    /// and `_build_block_mask` (`scripts/gpu/h3_vsa_regions_fixture.py`).
    #[test]
    fn the_segment_plan_and_mask_match_fastvideo() {
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/h3_vsa_regions.json")).unwrap();
        let us = |k: &str| -> Vec<usize> {
            fx[k]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect()
        };
        let p = H3TilePlan::from_segments(&omni_segments(), 128, Some(1.0 - 0.1)).unwrap();
        let sizes: Vec<usize> = p.block_sizes.iter().map(|&x| x as usize).collect();
        assert_eq!(sizes, us("block_sizes"));
        assert_eq!(
            p.prefix_tiles,
            fx["num_prefix_tiles"].as_u64().unwrap() as usize
        );
        let spans: Vec<(usize, usize)> = fx["spans"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| {
                (
                    s[0].as_u64().unwrap() as usize,
                    s[1].as_u64().unwrap() as usize,
                )
            })
            .collect();
        assert_eq!(p.spans, spans);
        let rows: Vec<usize> = p
            .slot_src
            .iter()
            .filter(|&&x| x >= 0)
            .map(|&x| x as usize)
            .collect();
        assert_eq!(rows, us("tile_partition_indices"));
        assert_eq!(p.region_ks(0.5), us("topk")[..2].to_vec());
        assert_eq!(crate::rt::vsa::topk_for(1.0 - 0.1, 37), us("topk")[2]);
        let scores: Vec<f32> = fx["scores"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        let want = us("mask");
        let n = p.num_tiles();
        for h in 0..2 {
            let m = block_mask_regions(
                &scores[h * n * n..(h + 1) * n * n],
                p.prefix_tiles,
                &p.spans,
                &p.region_ks(0.5),
            );
            let got: Vec<usize> = m.iter().map(|&b| usize::from(b)).collect();
            assert_eq!(got, want[h * n * n..(h + 1) * n * n].to_vec(), "head {h}");
        }
    }

    #[test]
    fn the_region_mask_keeps_a_top_k_of_each_region() {
        // prefix 1, regions [1, 3) and [3, 6); ks 1 and 2.
        let n = 6;
        let scores: Vec<f32> = (0..n * n).map(|ij| ((ij * 7) % 11) as f32).collect();
        let m = block_mask_regions(&scores, 1, &[(1, 3), (3, 6)], &[1, 2]);
        assert!(m[..n].iter().all(|&x| x), "prefix query rows are dense");
        for i in 1..n {
            let row = &m[i * n..(i + 1) * n];
            assert!(row[0]);
            assert_eq!(row[1..3].iter().filter(|&&x| x).count(), 1);
            assert_eq!(row[3..6].iter().filter(|&&x| x).count(), 2);
        }
        assert!(block_mask_regions(&scores, 1, &[(1, 3), (3, 6)], &[2, 3])
            .iter()
            .all(|&x| x));
    }

    #[test]
    fn the_segment_plan_at_sparsity_zero_without_the_gate_is_dense_attention() {
        let (heads, dim) = (2usize, 128usize);
        let cfg = H3VsaConfig {
            sparsity: 0.0,
            group: 2,
            tile_size: 128,
        };
        let vsa = H3Vsa::with_segments(&omni_segments(), heads, dim, cfg, Some(0.1)).unwrap();
        let seq = vsa.plan().seq;
        let shape = vec![1, heads, seq, dim];
        let t = |k: f32| CudaTensor::from_vec(seeded(heads * seq * dim, k), shape.clone()).unwrap();
        let (q, k, v) = (t(0.37), t(0.71), t(0.19));
        let dense = sdpa(&q, &k, &v, &Plan::dense(None)).unwrap();
        let got = vsa.attend(q, k, v, None).unwrap();
        for (i, (g, w)) in got
            .host_cow()
            .unwrap()
            .iter()
            .zip(dense.host_cow().unwrap().iter())
            .enumerate()
        {
            assert!(
                (g - w).abs() <= w.abs() / 128.0 + 1e-3,
                "value {i}: {g} vs {w}"
            );
        }
    }

    /// The device path (on a GPU) against the plain-loop oracle, with the
    /// gate, at Omni's sparsities. On the CPU both are the oracle.
    #[test]
    fn the_segment_plan_on_the_device_matches_the_oracle() {
        let (heads, dim) = (2usize, 128usize);
        let cfg = H3VsaConfig {
            sparsity: 0.5,
            group: 2,
            tile_size: 128,
        };
        let vsa = H3Vsa::with_segments(&omni_segments(), heads, dim, cfg, Some(0.1)).unwrap();
        let plan = vsa.plan().clone();
        let seq = plan.seq;
        let shape = vec![1, heads, seq, dim];
        let host = |k: f32| -> Vec<f32> {
            seeded(heads * seq * dim, k)
                .into_iter()
                .map(bf16r)
                .collect()
        };
        let (q, k, v, g) = (host(0.37), host(0.71), host(0.19), host(0.53));
        let want = attention_host_regions(
            &q,
            &k,
            &v,
            Some(&g),
            &plan,
            &plan.region_ks(0.5),
            heads,
            dim,
        )
        .unwrap();
        let t = |x: &Vec<f32>| CudaTensor::from_vec(x.clone(), shape.clone()).unwrap();
        let got = vsa.attend(t(&q), t(&k), t(&v), Some(t(&g))).unwrap();
        let got = got.host_cow().unwrap();
        let mut worst = 0f32;
        for (g, w) in got.iter().zip(&want) {
            worst = worst.max((g - w).abs() / (w.abs() + 1e-2));
        }
        assert!(worst < 2e-2, "device vs oracle: worst relative {worst}");
    }

    #[test]
    fn sparsity_zero_without_the_gate_is_dense_attention() {
        let l = layout();
        let (heads, dim, seq) = (2usize, 8usize, l.sequence_length());
        let shape = vec![1, heads, seq, dim];
        let t = |k: f32| CudaTensor::from_vec(seeded(heads * seq * dim, k), shape.clone()).unwrap();
        let (q, k, v) = (t(0.37), t(0.71), t(0.19));
        let dense = sdpa(&q, &k, &v, &Plan::dense(None)).unwrap();
        let vsa = H3Vsa::new(
            &l,
            heads,
            dim,
            H3VsaConfig {
                sparsity: 0.0,
                group: 2,
                tile_size: 64,
            },
        )
        .unwrap();
        let got = vsa.attend(q, k, v, None).unwrap();
        for (i, (g, w)) in got
            .host_cow()
            .unwrap()
            .iter()
            .zip(dense.host_cow().unwrap().iter())
            .enumerate()
        {
            // Dense up to the bf16 combine rounding.
            assert!(
                (g - w).abs() <= w.abs() / 256.0 + 2e-5,
                "value {i}: {g} vs {w}"
            );
        }
    }

    #[test]
    fn with_the_gate_at_sparsity_zero_the_difference_is_the_compression_term() {
        let l = layout();
        let (heads, dim, seq) = (1usize, 4usize, l.sequence_length());
        let shape = vec![1, heads, seq, dim];
        let t = |k: f32| CudaTensor::from_vec(seeded(heads * seq * dim, k), shape.clone()).unwrap();
        let (q, k, v, gate) = (t(0.37), t(0.71), t(0.19), t(0.53));
        let vsa = H3Vsa::new(
            &l,
            heads,
            dim,
            H3VsaConfig {
                sparsity: 0.0,
                group: 2,
                tile_size: 64,
            },
        )
        .unwrap();
        let plan = vsa.plan().clone();
        let dense = sdpa(&q, &k, &v, &Plan::dense(None)).unwrap();
        let (qh, kh, vh, gh) = (
            q.host_cow().unwrap().into_owned(),
            k.host_cow().unwrap().into_owned(),
            v.host_cow().unwrap().into_owned(),
            gate.host_cow().unwrap().into_owned(),
        );
        let got = vsa.attend(q, k, v, Some(gate)).unwrap();
        let (got, dense) = (got.host_cow().unwrap(), dense.host_cow().unwrap());

        // Compression term of tile i, from first principles.
        let n = plan.num_tiles();
        let rows = |t: usize| {
            plan.slot_src[t * 64..t * 64 + plan.block_sizes[t] as usize]
                .iter()
                .map(|&s| s as usize)
                .collect::<Vec<_>>()
        };
        // Upstream pools the bf16 values.
        let pool = |x: &[f32], t: usize| -> Vec<f32> {
            (0..dim)
                .map(|d| {
                    rows(t).iter().map(|&r| bf16r(x[r * dim + d])).sum::<f32>()
                        / plan.block_sizes[t] as f32
                })
                .collect()
        };
        let mut differs = false;
        for i in 0..n {
            let qb = pool(&qh, i);
            let logits: Vec<f32> = (0..n)
                .map(|j| {
                    qb.iter().zip(pool(&kh, j)).map(|(a, b)| a * b).sum::<f32>()
                        / (dim as f32).sqrt()
                })
                .collect();
            let z: f32 = logits.iter().map(|s| s.exp()).sum();
            for &r in &rows(i) {
                for d in 0..dim {
                    let comp: f32 = (0..n)
                        .map(|j| logits[j].exp() / z * pool(&vh, j)[d])
                        .sum::<f32>();
                    let term = bf16r(bf16r(comp) * bf16r(gh[r * dim + d]));
                    let want = bf16r(bf16r(dense[r * dim + d]) + term);
                    let g = got[r * dim + d];
                    assert!(
                        (g - want).abs() <= want.abs() / 128.0 + 1e-4,
                        "tile {i} row {r} ch {d}: {g} vs {want}"
                    );
                    differs |= term.abs() > 1e-3;
                }
            }
        }
        assert!(differs, "a zero compression term proves nothing");
    }

    #[test]
    fn sparse_video_rows_attend_only_their_selected_tiles() {
        let l = layout();
        let (heads, dim, seq) = (2usize, 4usize, l.sequence_length());
        let (q, k, v) = (
            seeded(heads * seq * dim, 0.37),
            seeded(heads * seq * dim, 0.71),
            seeded(heads * seq * dim, 0.19),
        );
        let plan = H3TilePlan::new(&l).unwrap();
        let k_vid = plan.k_vid(0.5);
        assert_eq!(k_vid, 2);
        let sparse = attention_host(&q, &k, &v, None, &plan, k_vid, heads, dim).unwrap();
        let dense = attention_host(&q, &k, &v, None, &plan, plan.video_tiles, heads, dim).unwrap();
        let prefix = plan.prefix_rows * dim;
        for h in 0..heads {
            let base = h * seq * dim;
            assert!(
                sparse[base..base + prefix]
                    .iter()
                    .zip(&dense[base..base + prefix])
                    .all(|(a, b)| (a - b).abs() < 1e-6),
                "prefix rows stay dense"
            );
            assert!(
                sparse[base + prefix..base + seq * dim]
                    .iter()
                    .zip(&dense[base + prefix..base + seq * dim])
                    .any(|(a, b)| (a - b).abs() > 1e-4),
                "video rows are sparsified"
            );
        }
        // Changing a video key in a tile nobody selected must change nothing
        // for video queries... but every prefix query still sees it.
        let shape = vec![1, heads, seq, dim];
        let vsa = H3Vsa::new(
            &l,
            heads,
            dim,
            H3VsaConfig {
                sparsity: 0.5,
                group: 2,
                tile_size: 64,
            },
        )
        .unwrap();
        let t = |x: &[f32]| CudaTensor::from_vec(x.to_vec(), shape.clone()).unwrap();
        let via_struct = vsa.attend(t(&q), t(&k), t(&v), None).unwrap();
        assert_eq!(
            &*via_struct.host_cow().unwrap(),
            &sparse[..],
            "H3Vsa::attend is the host reference on CPU runs"
        );
    }
}
