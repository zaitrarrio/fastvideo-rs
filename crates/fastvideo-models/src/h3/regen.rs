//! Open-H3-Regenerate-2K (`Efficient-Large-Model/Open-H3-Regenerate-2K` @
//! `50c09cf1`): a 768p H3 draft regenerated at a 1440-pixel short edge
//! (2560x1440 at 16:9) through the 3-D latent upscaler, a rank-576 LoRA run
//! as an unmerged branch, the Sharp curve AdaLN branches, three Euler
//! forwards on explicit sigmas and the base model's VAE decode. The release
//! writes a silent video: encoded silence only conditions the DiT.
//! docs/ports/h3-regen-2k.md.
//!
//! Semantics are the verified h3-rs `regen-2k` variant's (`regen.rs`,
//! `upscaler.rs`, `schedule::regen_sigmas` at `fb373db3`; 3 x ~99 s forwards
//! and a 30.7 s base-VAE decode at 2560x1440 on an RTX PRO 6000 Server
//! Edition, its `docs/runs/2026-11-12-runpod-pro6000-variants`), checked
//! against the release's own `config.json` / `lora/lora_config.json` and the
//! safetensors headers (2026-12-14, metadata only). The FastVideo cookbook's
//! MiniMax-H3 page carries no Regen-2K recipe (two-pass refine is "not
//! wired" there), so the release + h3-rs are the primary sources.
//!
//! Licence: MiniMax H3 Community License, territory excluding the US, EU,
//! UK and South Korea (docs/ports/h3-regen-2k.md § Licence). Nothing here
//! claims commercial readiness.

use std::path::{Path, PathBuf};

use super::config::{
    audio_latent_num_frames, video_latent_num_frames, H3Geometry, H3_CANVAS_MULTIPLE, H3_FPS,
    H3_MAX_PIXELS, H3_MAX_PIXELS_REGEN_2K, H3_SHORT_EDGE,
};
use super::lora::SolH3AdapterSpec;

/// Recipe / served-variant name.
pub const REGEN_RECIPE: &str = "h3-regen-2k";
/// Weights tree (the release's non-base components; `base_model/` is the
/// existing `h3-base` tree, unmodified MiniMax-H3 @ `6818f6c3`).
pub const REGEN_TREE: &str = "open-h3-regenerate-2k";
pub const REGEN_HUB_REPO: &str = "Efficient-Large-Model/Open-H3-Regenerate-2K";
pub const REGEN_HUB_REVISION: &str = "50c09cf1df5f9262b9279868c1c666bd5fe3476b";

/// Draft frames the release consumes (121 = 5.04 s at 24 fps), padded by
/// holding the last frame to the `17n + 5` grid point the VAE encodes.
pub const DRAFT_FRAMES: usize = 121;
pub const DRAFT_PADDED_FRAMES: usize = 124;
/// Output frames delivered (the padded tail is dropped after decode).
pub const OUTPUT_FRAMES: usize = DRAFT_FRAMES;
/// Output short edge; 16:9 is 2560x1440.
pub const OUTPUT_SHORT_EDGE: usize = 1440;
pub const OUTPUT_MAX_PIXELS: usize = H3_MAX_PIXELS_REGEN_2K;
/// The release's 16:9 output canvas `(height, width)`.
pub const OUTPUT_SIZE: (usize, usize) = (1440, 2560);

/// The released three-step refine grid (`config.json` `sampler.sigmas`:
/// `[0.909375, 0.857143, 0.666667, 0]`). A fixed tuple, not a shifted grid.
pub const REGEN_SIGMAS_3: [f64; 4] = [0.909375, 6.0 / 7.0, 2.0 / 3.0, 0.0];
/// Shift of the explicit-start / two-step grids.
pub const REGEN_REFINE_SHIFT: f64 = 6.0;
pub const REGEN_TWO_STEP_START: f64 = 0.7;

/// The merged LoRA: rank 576 on 312 linears (50 blocks + 2 token-refiner
/// blocks, 6 linears each), FP32 on disk, strengths and Turbo's alpha/rank
/// folded into `B`, so `alpha == rank` and the multiplier is the strength
/// (file metadata `scale`; `lora/lora_config.json`). Keys are
/// `transformer.<module>.lora_{A,B}.weight`.
pub const REGEN_LORA_RANK: usize = 576;
pub const REGEN_LORA_MODULES: usize = 312;
pub const REGEN_LORA_FILE: &str = "lora/open_h3_regenerate_2k_lora.safetensors";
pub const REGEN_LORA_BYTES: u64 = 12_452_449_080;
/// bf16 branch factors resident on device: half the FP32 file.
pub const REGEN_LORA_BRANCH_BYTES: u64 = REGEN_LORA_BYTES / 2;

/// The Sharp curve branches: per block `curve_A [64, 8]`, `curve_B
/// [18 * hidden, 64]`, FP32, strength 1.0 folded. The 8-D input is the
/// interpolated `adaln_t_table` row (below).
pub const SHARP_FILE: &str = "lora/sharp_curve_branches.safetensors";
pub const SHARP_BYTES: u64 = 1_238_746_768;
pub const SHARP_RANK: usize = 64;
pub const CURVE_TABLE_ROWS: usize = 1025;
pub const CURVE_DIM: usize = 8;
/// `adaln_t_table` is base-derived and not redistributed with the release:
/// fetched at setup by byte range from Comfy-Org/MiniMax-H3 @ `e5eb578a`
/// (`diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors`),
/// sha256 `c02a6c11...` (`lora/lora_config.json` `curve_branches.table`).
pub const CURVE_TABLE_FILE: &str = "adaln_t_table.bin";
pub const CURVE_TABLE_BYTES: usize = CURVE_TABLE_ROWS * CURVE_DIM * 4;

/// The 3-D latent upscaler, byte-identical in name to the Spark bridge's
/// conv_v1 checkpoint ([`super::spark::UPSCALER_FILES`]): 512 channels,
/// 12 + 12 residual blocks with a temporal conv after every second, scale
/// embedding dim 64, 32 norm groups (h3-rs `UpscalerConfig::regen_2k`).
pub const UPSCALER_FILE: &str =
    "latent_upsampler/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors";
pub const UPSCALER_BYTES: u64 = 690_592_992;
pub const UPSCALER_CHANNELS: usize = 512;
pub const UPSCALER_RES_BLOCKS: usize = 12;
pub const UPSCALER_TEMPORAL_KERNEL: usize = 5;
pub const UPSCALER_EMB_DIM: usize = 64;
pub const UPSCALER_NORM_GROUPS: usize = 32;

/// The release's fast 24-block VAE decoder. NOT used: h3-rs verified it
/// paints a 16-pixel grid through the base (36-block) decoder path and it
/// needs its own windowed-attention implementation; the served path decodes
/// with the base VAE (30.7 s at 2K there). Listed so the tree manifest can
/// exclude it deliberately.
pub const VAE_FAST_FILE: &str = "vae_fast/fast_h3_vae_noncausal_24l.safetensors";
pub const VAE_FAST_BYTES: u64 = 6_471_256_328;

/// Environment override of the Regen-2K tree directory.
pub const REGEN_ROOT_ENV: &str = "FASTVIDEO_H3_REGEN_ROOT";

/// `(height, width)` for an aspect at a short edge, capped at `max_pixels`,
/// snapped to the 32-pixel grid (h3-rs `packing::canvas_size`; aspect must
/// be within 1:4..4:1).
pub fn canvas_size(
    aspect_w: f64,
    aspect_h: f64,
    short_edge: usize,
    max_pixels: usize,
) -> Result<(usize, usize), String> {
    if aspect_w <= 0.0 || aspect_h <= 0.0 {
        return Err(format!(
            "h3 regen: aspect ratio must be positive, got {aspect_w}:{aspect_h}"
        ));
    }
    let ratio = aspect_w / aspect_h;
    if !(0.25..=4.0).contains(&ratio) {
        return Err(format!(
            "h3 regen: aspect ratios run from 1:4 to 4:1, got {aspect_w}:{aspect_h}"
        ));
    }
    let (mut w, mut h) = if ratio >= 1.0 {
        (short_edge as f64 * ratio, short_edge as f64)
    } else {
        (short_edge as f64, short_edge as f64 / ratio)
    };
    let area = w * h;
    if area > max_pixels as f64 {
        let s = (max_pixels as f64 / area).sqrt();
        w *= s;
        h *= s;
    }
    let m = H3_CANVAS_MULTIPLE as f64;
    let snap = |v: f64| ((v / m).round() * m).max(m) as usize;
    Ok((snap(h), snap(w)))
}

/// A canvas `(height, width)` in pixels.
pub type Canvas = (usize, usize);

/// `(draft, output)` canvases `(height, width)` for a draft of `w` x `h`
/// pixels: the 768p canvas the draft is fitted to (1344x768 at 16:9) and
/// the 2K one with a 1440-pixel short edge (2560x1440 at 16:9, 1440x2560
/// at 9:16), both on the 32-pixel grid. Drafts off a standard aspect snap
/// to the nearest family within 3 % (832x480 and 480x272 are both 16:9);
/// otherwise the draft's own ratio is kept (h3-rs `regen_canvases`).
pub fn regen_canvases(w: usize, h: usize) -> Result<(Canvas, Canvas), String> {
    if w == 0 || h == 0 {
        return Err(format!("h3 regen: draft canvas {w}x{h} is empty"));
    }
    const FAMILIES: [(f64, f64); 9] = [
        (16.0, 9.0),
        (9.0, 16.0),
        (1.0, 1.0),
        (4.0, 3.0),
        (3.0, 4.0),
        (3.0, 2.0),
        (2.0, 3.0),
        (21.0, 9.0),
        (9.0, 21.0),
    ];
    let r = w as f64 / h as f64;
    let (aw, ah) = FAMILIES
        .iter()
        .map(|&(a, b)| ((r / (a / b)).ln().abs(), (a, b)))
        .min_by(|x, y| x.0.total_cmp(&y.0))
        .filter(|(d, _)| *d < 0.03f64.ln_1p())
        .map_or((w as f64, h as f64), |(_, ab)| ab);
    let draft = canvas_size(aw, ah, H3_SHORT_EDGE, H3_MAX_PIXELS)?;
    let out = canvas_size(aw, ah, OUTPUT_SHORT_EDGE, OUTPUT_MAX_PIXELS)?;
    Ok((draft, out))
}

/// Euler grid from `start` to 0: even spacing in unshifted sigma, then the
/// shift `s*x / (1 + (s - 1)*x)` (h3-rs `regen_shifted_grid`).
pub fn regen_shifted_grid(start: f64, steps: usize, shift: f64) -> Result<Vec<f64>, String> {
    if !(0.0 < start && start < 1.0) || steps < 1 {
        return Err(format!(
            "h3 regen: refine start {start} must be in (0, 1) with steps >= 1"
        ));
    }
    let raw = start / (shift - (shift - 1.0) * start);
    let mut g = vec![start];
    for i in 1..steps {
        let x = raw * (1.0 - i as f64 / steps as f64);
        g.push(shift * x / (1.0 + (shift - 1.0) * x));
    }
    g.push(0.0);
    Ok(g)
}

/// Sigma grid of `steps` refine steps: the released 3-step tuple, the
/// 2-step grid from 0.7, or any count from an explicit start sigma.
pub fn regen_sigmas(steps: usize, start: Option<f64>) -> Result<Vec<f64>, String> {
    match (steps, start) {
        (_, Some(s)) => regen_shifted_grid(s, steps, REGEN_REFINE_SHIFT),
        (3, None) => Ok(REGEN_SIGMAS_3.to_vec()),
        (2, None) => regen_shifted_grid(REGEN_TWO_STEP_START, 2, REGEN_REFINE_SHIFT),
        _ => Err(format!(
            "h3 regen: Open-H3-Regenerate-2K supports 2 or 3 refine steps, got {steps}"
        )),
    }
}

/// Whether `name` is the Regen-2K recipe.
pub fn is_regen_recipe(name: &str) -> bool {
    matches!(name, REGEN_RECIPE | "regen-2k" | "regen2k" | "regen")
}

/// Where the rank-576 LoRA is searched: the tree beside the base snapshot
/// (`../open-h3-regenerate-2k/lora/...`, the volume layout), or inside it.
/// Alpha is the rank (strengths folded), so the multiplier is the strength.
pub fn regen_lora_spec() -> SolH3AdapterSpec {
    SolH3AdapterSpec {
        alpha: REGEN_LORA_RANK as u32,
        scale: 1.0,
        relative_paths: &[
            "open-h3-regenerate-2k/lora/open_h3_regenerate_2k_lora.safetensors",
            "lora/open_h3_regenerate_2k_lora.safetensors",
        ],
    }
}

/// The Regen-2K tree directory: `$FASTVIDEO_H3_REGEN_ROOT`, else
/// `<base_root>/../open-h3-regenerate-2k`, else `<base_root>/open-h3-regenerate-2k`.
/// The directory must hold the LoRA; the Sharp branches, curve table and
/// upscaler resolve inside it ([`RegenWeights::resolve`]).
pub fn regen_root(base_root: &Path, env_root: Option<&Path>) -> Result<PathBuf, String> {
    let mut tried = Vec::new();
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(r) = env_root {
        roots.push(r.to_path_buf());
    }
    if let Some(parent) = base_root.parent() {
        roots.push(parent.join(REGEN_TREE));
    }
    roots.push(base_root.join(REGEN_TREE));
    roots.push(base_root.to_path_buf());
    for r in roots {
        if r.join(REGEN_LORA_FILE).is_file() {
            return Ok(r);
        }
        tried.push(r.join(REGEN_LORA_FILE).display().to_string());
    }
    Err(format!(
        "h3 regen: {REGEN_LORA_FILE} not found (looked for {}; set {REGEN_ROOT_ENV})",
        tried.join(", ")
    ))
}

/// The four non-base files one Regen-2K load reads, resolved and checked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegenWeights {
    pub root: PathBuf,
    pub lora: PathBuf,
    pub sharp_branches: PathBuf,
    pub curve_table: PathBuf,
    pub upscaler: PathBuf,
}

impl RegenWeights {
    pub fn resolve(base_root: &Path, env_root: Option<&Path>) -> Result<Self, String> {
        let root = regen_root(base_root, env_root)?;
        let need = |rel: &str| -> Result<PathBuf, String> {
            let p = root.join(rel);
            if p.is_file() {
                Ok(p)
            } else {
                Err(format!("h3 regen: {} is missing", p.display()))
            }
        };
        // The curve table is fetched at setup, not redistributed: beside the
        // tree root, or under lora/ where download.py leaves it.
        let curve_table = [root.join(CURVE_TABLE_FILE), root.join("lora").join(CURVE_TABLE_FILE)]
            .into_iter()
            .find(|p| p.is_file())
            .ok_or_else(|| {
                format!(
                    "h3 regen: {CURVE_TABLE_FILE} not found in {} (base-derived, fetched at setup from Comfy-Org/MiniMax-H3; see docs/ports/h3-regen-2k.md)",
                    root.display()
                )
            })?;
        let bytes = std::fs::metadata(&curve_table)
            .map(|m| m.len())
            .unwrap_or(0);
        if bytes != CURVE_TABLE_BYTES as u64 {
            return Err(format!(
                "h3 regen: {} must hold a {CURVE_TABLE_ROWS}x{CURVE_DIM} f32 table ({CURVE_TABLE_BYTES} bytes), got {bytes}",
                curve_table.display()
            ));
        }
        Ok(Self {
            lora: need(REGEN_LORA_FILE)?,
            sharp_branches: need(SHARP_FILE)?,
            upscaler: need(UPSCALER_FILE)?,
            curve_table,
            root,
        })
    }
}

/// The draft-conditioning contract: what a caller hands Regen-2K and what
/// the pipeline derives from it. Composition with the served H3 variants:
/// any 768p-bucket draft (sol-h3 / fasth3-4step-vsa / h3-plug-4step, the
/// draft tier) at 121 frames feeds this directly; the prompt is the draft's
/// own prompt, re-encoded for the refine forwards. Audio is not carried:
/// the output is silent and encoded silence conditions the DiT, so a draft
/// with audio loses it (named exclusion, docs/ports/h3-regen-2k.md).
#[derive(Debug, Clone, PartialEq)]
pub struct RegenDraft {
    /// The draft's prompt (re-encoded; no text conditioning is inherited).
    pub prompt: String,
    /// Draft pixel geometry as delivered; fitted to `draft_canvas`.
    pub draft_width: usize,
    pub draft_height: usize,
    /// Draft frames as delivered: 121 (canonical) or 124 (pre-padded).
    pub draft_frames: usize,
    pub seed: u64,
    /// Refine forwards: 3 (released) or 2.
    pub steps: usize,
    /// Explicit start sigma (shifted grid); `None` is the released grid.
    pub start_sigma: Option<f64>,
}

impl RegenDraft {
    pub fn new(prompt: impl Into<String>, width: usize, height: usize, seed: u64) -> Self {
        Self {
            prompt: prompt.into(),
            draft_width: width,
            draft_height: height,
            draft_frames: DRAFT_FRAMES,
            seed,
            steps: 3,
            start_sigma: None,
        }
    }

    /// Validate and derive the full plan; every refusal names the contract
    /// clause it broke.
    pub fn plan(&self) -> Result<RegenPlan, String> {
        if self.prompt.trim().is_empty() {
            return Err("h3 regen: the draft prompt must not be empty".into());
        }
        if !matches!(self.draft_frames, DRAFT_FRAMES | DRAFT_PADDED_FRAMES) {
            return Err(format!(
                "h3 regen: the draft must hold {DRAFT_FRAMES} frames (or {DRAFT_PADDED_FRAMES} pre-padded), got {}",
                self.draft_frames
            ));
        }
        let (draft_canvas, output_canvas) = regen_canvases(self.draft_width, self.draft_height)?;
        let sigmas = regen_sigmas(self.steps, self.start_sigma)?;
        let latent_frames = video_latent_num_frames(DRAFT_PADDED_FRAMES)?;
        // Latent grids are pixels / 16 (the VAE's spatial compression).
        let draft_latent = (draft_canvas.0 / 16, draft_canvas.1 / 16);
        let output_latent = (output_canvas.0 / 16, output_canvas.1 / 16);
        let (geometry, scale) = resolve_upscale_geometry(draft_latent, output_canvas);
        if geometry != output_latent {
            return Err(format!(
                "h3 regen: upscaler geometry {geometry:?} is not the output latent {output_latent:?}"
            ));
        }
        if scale < 1.0 {
            return Err("h3 regen: the latent upscaler only upscales (scale >= 1)".into());
        }
        Ok(RegenPlan {
            draft_canvas,
            output_canvas,
            draft_latent,
            output_latent,
            latent_frames,
            audio_latents: audio_latent_num_frames(DRAFT_PADDED_FRAMES),
            upscale_scale: scale,
            sigmas,
            seed: self.seed,
        })
    }
}

/// Everything derived from a [`RegenDraft`]: canvases, latent grids, the
/// sigma ladder and the per-forward conditioning.
#[derive(Debug, Clone, PartialEq)]
pub struct RegenPlan {
    /// `(height, width)` the draft is fitted to before VAE encode.
    pub draft_canvas: (usize, usize),
    /// `(height, width)` delivered.
    pub output_canvas: (usize, usize),
    /// `(h, w)` latent grid of the draft (48x84 at 16:9).
    pub draft_latent: (usize, usize),
    /// `(h, w)` latent grid refined and decoded (90x160 at 16:9).
    pub output_latent: (usize, usize),
    /// Latent frames (37 for the padded 124).
    pub latent_frames: usize,
    /// Silent-audio latents per channel conditioning the forwards.
    pub audio_latents: usize,
    /// Scale the upscaler's embedding is conditioned on (1.8899 at 16:9).
    pub upscale_scale: f64,
    /// Explicit sigmas, `steps + 1` points ending at 0.
    pub sigmas: Vec<f64>,
    pub seed: u64,
}

impl RegenPlan {
    pub fn steps(&self) -> usize {
        self.sigmas.len() - 1
    }

    /// Model time of forward `i`: video/text rows take `1 - sigma`, audio
    /// rows are clean (`1.0`) — the silent audio is conditioning, never
    /// stepped (h3-rs `row_timesteps(layout, 1 - sigma, 1, 1, 1)`).
    pub fn row_timesteps(&self, i: usize) -> Result<(f32, f32), String> {
        if i >= self.steps() {
            return Err(format!(
                "h3 regen: step {i} is past the {}-step ladder",
                self.steps()
            ));
        }
        let sigma = self.sigmas.get(i).ok_or_else(|| {
            format!(
                "h3 regen: step {i} is past the {}-step ladder",
                self.steps()
            )
        })?;
        Ok((1.0 - *sigma as f32, 1.0))
    }

    /// Initial state mix: `x = (1 - sigma0) * upscaled + sigma0 * noise`.
    pub fn initial_mix(&self) -> (f32, f32) {
        let s0 = self.sigmas[0] as f32;
        (1.0 - s0, s0)
    }

    /// Euler coefficients of step `i` in the scheduler's form
    /// (`x0 = x + sigma * v`, `x' = ratio * x + (1 - ratio) * x0`).
    pub fn step_coeffs(&self, i: usize) -> Result<(f32, f32), String> {
        if i >= self.steps() {
            return Err(format!("h3 regen: step {i} is past the ladder"));
        }
        let (sigma, next) = (self.sigmas[i] as f32, self.sigmas[i + 1] as f32);
        Ok((sigma, next / sigma))
    }

    /// Video tokens per forward (patch 1x2x2 over the output latent grid).
    pub fn video_tokens(&self) -> usize {
        self.latent_frames * (self.output_latent.0 / 2) * (self.output_latent.1 / 2)
    }

    /// The packed-layout geometry of the refine forwards: the output
    /// canvas at the padded draft's frame count (124; the decoder's tail
    /// is cut to [`OUTPUT_FRAMES`] on delivery).
    pub fn geometry(&self) -> Result<H3Geometry, String> {
        H3Geometry::checked_regen(
            self.output_canvas.0,
            self.output_canvas.1,
            DRAFT_PADDED_FRAMES,
        )
    }

    /// Hold a caller's requested `(height, width, num_frames)` to this
    /// plan: the canvas is exactly the output canvas the draft's aspect
    /// derives (a portrait draft does not regenerate onto a landscape
    /// canvas) and the frame count is the padded draft's. Every refusal
    /// names the canvas to ask for instead.
    pub fn check_request(
        &self,
        height: usize,
        width: usize,
        num_frames: usize,
    ) -> Result<(), String> {
        if (height, width) != self.output_canvas {
            return Err(format!(
                "h3 regen: this draft regenerates to {}x{} (height x width), not {height}x{width}; ask for the draft's own 1440-short-edge canvas",
                self.output_canvas.0, self.output_canvas.1
            ));
        }
        if num_frames != DRAFT_PADDED_FRAMES {
            return Err(format!(
                "h3 regen: num_frames must be {DRAFT_PADDED_FRAMES} (the padded draft; {OUTPUT_FRAMES} frames are delivered), got {num_frames}"
            ));
        }
        Ok(())
    }
}

/// `resolve_upscale_geometry`: the target latent `(h, w)` after 32-pixel
/// alignment, and the scale the network is conditioned on (h3-rs
/// `upscaler::resolve_geometry`).
pub fn resolve_upscale_geometry(
    input_latent: (usize, usize),
    target_pixels: (usize, usize),
) -> ((usize, usize), f64) {
    let (h_in, w_in) = input_latent;
    let (ht, wt) = target_pixels;
    let scale = (wt as f64 / (w_in * 16) as f64 + ht as f64 / (h_in * 16) as f64) / 2.0;
    let align = |p: usize| -> usize {
        let r = (p as f64 / H3_CANVAS_MULTIPLE as f64).round() * H3_CANVAS_MULTIPLE as f64;
        ((r / 16.0).round() as usize).max(1)
    };
    ((align(ht), align(wt)), scale)
}

/// The Sharp curve branches on the host: `adaln_proj.linear` output of block
/// `l` gets `curve_B * curve_A * interp(table, t)` added, at model time
/// `t in [0, 1]` (h3-rs `SharpCurve`). Factors are held FP32 as released;
/// the delta is added to the AdaLN projection output before the
/// `1 + scale` fold.
#[derive(Debug, Clone, PartialEq)]
pub struct SharpCurve {
    /// `[1025, 8]` row-major.
    pub table: Vec<f32>,
    /// Per block `(A [rank, 8], B [18 * hidden, rank])`.
    pub factors: Vec<(Vec<f32>, Vec<f32>)>,
    pub rank: usize,
    pub hidden: usize,
}

impl SharpCurve {
    pub fn new(
        table: Vec<f32>,
        factors: Vec<(Vec<f32>, Vec<f32>)>,
        rank: usize,
        hidden: usize,
    ) -> Result<Self, String> {
        if table.len() != CURVE_TABLE_ROWS * CURVE_DIM {
            return Err(format!(
                "h3 regen sharp: table holds {} values, expected {}",
                table.len(),
                CURVE_TABLE_ROWS * CURVE_DIM
            ));
        }
        if rank == 0 || hidden == 0 {
            return Err("h3 regen sharp: rank and hidden must be positive".into());
        }
        for (l, (a, b)) in factors.iter().enumerate() {
            if a.len() != rank * CURVE_DIM || b.len() != 18 * hidden * rank {
                return Err(format!(
                    "h3 regen sharp: block {l} factors A {} / B {}, expected {} / {}",
                    a.len(),
                    b.len(),
                    rank * CURVE_DIM,
                    18 * hidden * rank
                ));
            }
        }
        Ok(Self {
            table,
            factors,
            rank,
            hidden,
        })
    }

    /// Parse the raw `adaln_t_table.bin` (1025x8 little-endian f32).
    pub fn table_from_bytes(bytes: &[u8]) -> Result<Vec<f32>, String> {
        if bytes.len() != CURVE_TABLE_BYTES {
            return Err(format!(
                "h3 regen sharp: curve table is {} bytes, expected {CURVE_TABLE_BYTES}",
                bytes.len()
            ));
        }
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    /// Linear interpolation of the table at model time `t in [0, 1]`.
    pub fn coords(&self, t: f32) -> [f32; CURVE_DIM] {
        let pos = t.clamp(0.0, 1.0) * (CURVE_TABLE_ROWS - 1) as f32;
        let lo = (pos.floor() as usize).min(CURVE_TABLE_ROWS - 2);
        let f = pos - lo as f32;
        std::array::from_fn(|i| {
            self.table[lo * CURVE_DIM + i] * (1.0 - f) + self.table[(lo + 1) * CURVE_DIM + i] * f
        })
    }

    /// `[18 * hidden]` delta of block `l` at model time `t`.
    pub fn delta(&self, l: usize, t: f32) -> Result<Vec<f32>, String> {
        let (a, b) = self
            .factors
            .get(l)
            .ok_or_else(|| format!("h3 regen sharp: block {l} of {}", self.factors.len()))?;
        let c = self.coords(t);
        let mid: Vec<f32> = (0..self.rank)
            .map(|r| {
                a[r * CURVE_DIM..(r + 1) * CURVE_DIM]
                    .iter()
                    .zip(&c)
                    .map(|(x, y)| x * y)
                    .sum()
            })
            .collect();
        Ok(b.chunks_exact(self.rank)
            .map(|row| row.iter().zip(&mid).map(|(x, y)| x * y).sum())
            .collect())
    }

    /// Add block `l`'s delta at each of `timesteps` into `y`
    /// (`[timesteps, 18 * hidden]`, the AdaLN projection output rows).
    pub fn add_into(&self, l: usize, timesteps: &[f32], y: &mut [f32]) -> Result<(), String> {
        let width = 18 * self.hidden;
        if y.len() != timesteps.len() * width {
            return Err(format!(
                "h3 regen sharp: {} values for {} timesteps of width {width}",
                y.len(),
                timesteps.len()
            ));
        }
        for (i, &t) in timesteps.iter().enumerate() {
            let d = self.delta(l, t)?;
            for (dst, v) in y[i * width..(i + 1) * width].iter_mut().zip(&d) {
                *dst += v;
            }
        }
        Ok(())
    }
}

/// Silent-audio sample count for the padded draft (encoded, normalised,
/// duplicated per channel as conditioning rows).
pub fn silent_audio_samples(sample_rate: usize) -> usize {
    ((DRAFT_PADDED_FRAMES as f64 / H3_FPS as f64) * sample_rate as f64).round() as usize
}

/// The draft's frame rate must be the model's: 121/124 frames are read as
/// a 24 fps clip, so a draft at another rate is refused rather than
/// silently retimed. Half a frame per second of container slack.
pub fn check_draft_fps(fps: f64) -> Result<(), String> {
    if !fps.is_finite() || (fps - H3_FPS as f64).abs() > 0.5 {
        return Err(format!(
            "h3 regen: the draft must be {H3_FPS} fps, got {fps:.3}"
        ));
    }
    Ok(())
}

/// Pad packed RGB24 draft frames (`frames` of `height` x `width`) to
/// [`DRAFT_PADDED_FRAMES`] by holding the last frame; a pre-padded draft
/// passes through. The count is held to the contract (121 or 124).
pub fn pad_draft_frames(
    frames_u8: &[u8],
    frames: usize,
    height: usize,
    width: usize,
) -> Result<Vec<u8>, String> {
    if !matches!(frames, DRAFT_FRAMES | DRAFT_PADDED_FRAMES) {
        return Err(format!(
            "h3 regen: the draft must hold {DRAFT_FRAMES} frames (or {DRAFT_PADDED_FRAMES} pre-padded), got {frames}"
        ));
    }
    let frame_bytes = height * width * 3;
    if frame_bytes == 0 || frames_u8.len() != frames * frame_bytes {
        return Err(format!(
            "h3 regen: {} draft bytes for {frames} frames of {height}x{width}",
            frames_u8.len()
        ));
    }
    let mut out = frames_u8.to_vec();
    let last = frames_u8[(frames - 1) * frame_bytes..].to_vec();
    for _ in frames..DRAFT_PADDED_FRAMES {
        out.extend_from_slice(&last);
    }
    Ok(out)
}

/// The initial video rows: `(1 - sigma0) * upscaled + sigma0 * noise` over
/// patchified rows (the upscaled draft latent and the seeded noise, same
/// layout). Host f32, the order the pipeline mixes in.
pub fn mix_initial_rows(
    plan: &RegenPlan,
    upscaled_rows: &[f32],
    noise_rows: &[f32],
) -> Result<Vec<f32>, String> {
    if upscaled_rows.len() != noise_rows.len() {
        return Err(format!(
            "h3 regen: upscaled rows hold {} values, noise rows {}",
            upscaled_rows.len(),
            noise_rows.len()
        ));
    }
    let (keep, noise) = plan.initial_mix();
    Ok(upscaled_rows
        .iter()
        .zip(noise_rows)
        .map(|(u, n)| keep * u + noise * n)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canvases_follow_the_draft_aspect() {
        // h3-rs regen canvas tests, verbatim cases.
        assert_eq!(
            regen_canvases(1344, 768).unwrap(),
            ((768, 1344), OUTPUT_SIZE)
        );
        assert_eq!(
            regen_canvases(832, 480).unwrap(),
            ((768, 1344), OUTPUT_SIZE)
        );
        assert_eq!(
            regen_canvases(768, 1344).unwrap(),
            ((1344, 768), (2560, 1440))
        );
        assert_eq!(
            regen_canvases(480, 272).unwrap(),
            ((768, 1344), OUTPUT_SIZE)
        );
        assert_eq!(
            regen_canvases(272, 480).unwrap(),
            ((1344, 768), (2560, 1440))
        );
        assert_eq!(
            regen_canvases(1024, 1024).unwrap(),
            ((768, 768), (1440, 1440))
        );
        assert!(regen_canvases(0, 768).is_err());
        assert!(regen_canvases(4096, 256).is_err());
    }

    #[test]
    fn sigma_grids_match_the_release_and_h3_rs() {
        assert_eq!(regen_sigmas(3, None).unwrap(), REGEN_SIGMAS_3.to_vec());
        // config.json rounds the tuple to 6 places.
        let g = regen_sigmas(3, None).unwrap();
        for (got, want) in g.iter().zip([0.909375, 0.857143, 0.666667, 0.0]) {
            assert!((got - want).abs() < 5e-7, "{got} vs {want}");
        }
        let two = regen_sigmas(2, None).unwrap();
        assert_eq!(two.len(), 3);
        assert!((two[0] - 0.7).abs() < 1e-12 && (two[1] - 0.494118).abs() < 1e-5 && two[2] == 0.0);
        let g = regen_sigmas(3, Some(0.9)).unwrap();
        assert_eq!(g.len(), 4);
        assert!(g.windows(2).all(|w| w[0] > w[1]) && g[0] == 0.9 && g[3] == 0.0);
        assert!(regen_sigmas(4, None).is_err());
        assert!(regen_sigmas(3, Some(1.0)).is_err());
    }

    #[test]
    fn plan_geometry_is_the_released_2k_canvas() {
        let plan = RegenDraft::new("a fox", 1344, 768, 7).plan().unwrap();
        assert_eq!(plan.draft_canvas, (768, 1344));
        assert_eq!(plan.output_canvas, OUTPUT_SIZE);
        assert_eq!(plan.draft_latent, (48, 84));
        assert_eq!(plan.output_latent, (90, 160));
        assert_eq!(plan.latent_frames, 37);
        assert_eq!(plan.audio_latents, 207);
        assert!((plan.upscale_scale - 1.8899).abs() < 1e-4);
        assert_eq!(plan.steps(), 3);
        assert_eq!(plan.video_tokens(), 37 * 45 * 80);
        let (keep, noise) = plan.initial_mix();
        assert!((keep - 0.090625).abs() < 1e-6 && (noise - 0.909375).abs() < 1e-6);
        // Audio rows are clean; video rows take 1 - sigma.
        assert_eq!(plan.row_timesteps(0).unwrap().1, 1.0);
        assert!((plan.row_timesteps(0).unwrap().0 - 0.090625).abs() < 1e-6);
        assert!(plan.row_timesteps(3).is_err());
        let (sigma, ratio) = plan.step_coeffs(2).unwrap();
        assert!((sigma - 2.0 / 3.0).abs() < 1e-6 && ratio == 0.0);
    }

    #[test]
    fn draft_contract_refusals_name_the_clause() {
        let mut d = RegenDraft::new("  ", 1344, 768, 0);
        assert!(d.plan().unwrap_err().contains("prompt"));
        d = RegenDraft::new("x", 1344, 768, 0);
        d.draft_frames = 124;
        assert!(d.plan().is_ok());
        d.draft_frames = 107;
        assert!(d.plan().unwrap_err().contains("121 frames"));
        d = RegenDraft::new("x", 1344, 768, 0);
        d.steps = 2;
        assert_eq!(d.plan().unwrap().steps(), 2);
    }

    #[test]
    fn upscale_geometry_matches_h3_rs() {
        assert_eq!(
            resolve_upscale_geometry((48, 84), (1440, 2560)),
            ((90, 160), (2560.0 / 1344.0 + 1440.0 / 768.0) / 2.0)
        );
    }

    #[test]
    fn sharp_delta_interpolates_and_projects() {
        // Table row r is [r, 0, ...]; A picks coord 0 into rank slot 0,
        // B broadcasts it. hidden 1 => width 18.
        let mut table = vec![0.0f32; CURVE_TABLE_ROWS * CURVE_DIM];
        for r in 0..CURVE_TABLE_ROWS {
            table[r * CURVE_DIM] = r as f32;
        }
        let rank = 2;
        let mut a = vec![0.0f32; rank * CURVE_DIM];
        a[0] = 1.0;
        let mut b = vec![0.0f32; 18 * rank];
        for row in 0..18 {
            b[row * rank] = 0.5;
        }
        let curve = SharpCurve::new(table, vec![(a, b)], rank, 1).unwrap();
        assert_eq!(curve.coords(0.0)[0], 0.0);
        assert_eq!(curve.coords(1.0)[0], 1024.0);
        assert!((curve.coords(0.5)[0] - 512.0).abs() < 1e-4);
        let d = curve.delta(0, 0.5).unwrap();
        assert!(d.iter().all(|v| (v - 256.0).abs() < 1e-3));
        let mut y = vec![1.0f32; 18];
        curve.add_into(0, &[0.0], &mut y).unwrap();
        assert!(y.iter().all(|v| *v == 1.0));
        assert!(curve.delta(1, 0.5).is_err());
        assert!(SharpCurve::table_from_bytes(&[0u8; 8]).is_err());
        assert_eq!(
            SharpCurve::table_from_bytes(&vec![0u8; CURVE_TABLE_BYTES])
                .unwrap()
                .len(),
            CURVE_TABLE_ROWS * CURVE_DIM
        );
    }

    #[test]
    fn lora_spec_is_alpha_equals_rank() {
        let spec = regen_lora_spec();
        assert_eq!(spec.alpha as usize, REGEN_LORA_RANK);
        assert_eq!(spec.scale, 1.0);
        assert!(is_regen_recipe("h3-regen-2k") && is_regen_recipe("regen"));
        assert!(!is_regen_recipe("h3-plug-4step"));
        assert_eq!(silent_audio_samples(32000), 165333);
    }

    #[test]
    fn plan_geometry_and_request_check() {
        let plan = RegenDraft::new("a fox", 1344, 768, 7).plan().unwrap();
        let g = plan.geometry().unwrap();
        assert_eq!((g.height, g.width, g.num_frames), (1440, 2560, 124));
        assert_eq!(g.latent_frames, plan.latent_frames);
        assert_eq!(g.audio_latents, plan.audio_latents);
        assert_eq!(g.video_rows(), plan.video_tokens());
        assert!(plan.check_request(1440, 2560, 124).is_ok());
        // The draft canvas, the transposed canvas and a wrong length refuse.
        assert!(plan
            .check_request(768, 1344, 124)
            .unwrap_err()
            .contains("1440x2560"));
        assert!(plan.check_request(2560, 1440, 124).is_err());
        assert!(plan
            .check_request(1440, 2560, 121)
            .unwrap_err()
            .contains("124"));
        // A portrait draft derives the portrait canvas and geometry.
        let plan = RegenDraft::new("a fox", 768, 1344, 7).plan().unwrap();
        assert_eq!(plan.output_canvas, (2560, 1440));
        assert_eq!(plan.geometry().unwrap().token_grid, (37, 80, 45));
        assert!(plan.check_request(2560, 1440, 124).is_ok());
    }

    #[test]
    fn draft_fps_pad_and_mix() {
        assert!(check_draft_fps(24.0).is_ok());
        assert!(check_draft_fps(23.976).is_ok());
        assert!(check_draft_fps(12.0).unwrap_err().contains("24 fps"));
        assert!(check_draft_fps(f64::NAN).is_err());

        // 121 frames of 2x1: the last frame repeats to 124.
        let frame = |v: u8| [v; 6];
        let mut draft: Vec<u8> = (0..121u8).flat_map(frame).collect();
        let padded = pad_draft_frames(&draft, 121, 2, 1).unwrap();
        assert_eq!(padded.len(), 124 * 6);
        assert_eq!(&padded[121 * 6..], &[120u8; 18]);
        draft.extend_from_slice(&[9u8; 18]);
        assert_eq!(pad_draft_frames(&draft, 124, 2, 1).unwrap(), draft);
        assert!(pad_draft_frames(&draft, 122, 2, 1).is_err());
        assert!(pad_draft_frames(&draft[..6], 121, 2, 1).is_err());

        let plan = RegenDraft::new("a fox", 1344, 768, 7).plan().unwrap();
        let mixed = mix_initial_rows(&plan, &[1.0, 0.0], &[0.0, 1.0]).unwrap();
        assert!((mixed[0] - 0.090625).abs() < 1e-6);
        assert!((mixed[1] - 0.909375).abs() < 1e-6);
        assert!(mix_initial_rows(&plan, &[1.0], &[0.0, 1.0]).is_err());
    }
}
