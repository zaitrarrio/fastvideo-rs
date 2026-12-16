//! Pika H3 Flex (`Pika-Labs/Pika-H3-Flex`, docs/ports/pika-h3-flex.md):
//! MiniMax-H3 plus one rank-128 task adapter per trunk, run as an unmerged
//! LoRA branch (`y = W x + B (A x)`, the LongLive-Plug branch infrastructure
//! in `fastvideo_cudarc::h3::lora`), six forwards on the re-noise ladder
//! (predict `x0`, re-noise to the next knot — the `fresh_noise` transition
//! of [`super::config::H3InferenceContract::pika_h3_flex`]).
//!
//! Semantics copied from the verified reference implementation in h3-rs
//! (`crates/h3-core/src/variant.rs` `pika-flex`, `schedule::PIKA_KNOTS` /
//! `StepRule::Renoise`, `packing::pika` buckets) and from the release's own
//! `fl2va/manifest.json` / `ref2va/manifest.json` (rank/alpha 128, knots
//! 1000/750/500/250/100/40/0, shifts 12 / 3, target modules). Adapter file
//! layout verified against the Hugging Face safetensors headers
//! 2026-12-14: each `adapter.safetensors` is 2,767,274,120 bytes of F32,
//! 624 tensors = 312 PEFT pairs (`<module>.lora_{A,B}.default.weight`,
//! `A [128, in]`, `B [out, 128]`) over the 50 transformer blocks and the 2
//! token-refiner blocks, six target modules each. No weights were
//! downloaded for this port.
//!
//! Licence: MiniMax H3 Community License (the adapters are Model
//! Derivatives of MiniMax H3; see docs/ports/pika-integration.md for the
//! territory terms). Not a commercial-readiness claim.

use super::config::{align_num_frames, H3_CANVAS_MULTIPLE, H3_FPS};

/// The release repository and the base revision its manifests pin.
pub const PIKA_REPO: &str = "Pika-Labs/Pika-H3-Flex";
pub const PIKA_BASE_REPO: &str = "MiniMaxAI/MiniMax-H3";
pub const PIKA_BASE_REVISION: &str = "42ed227ee7df40d41602854ae760620d6eb651fe";
pub const PIKA_LICENCE: &str = "MiniMax H3 Community License Agreement";

/// Adapter rank and alpha (both manifests): the LoRA multiplier
/// `alpha / rank` is exactly 1.
pub const PIKA_RANK: usize = 128;
pub const PIKA_ALPHA: u32 = 128;
/// Target modules of every block (`target_modules` in both manifests) —
/// the same six suffixes [`super::lora`]'s planner accepts.
pub const PIKA_TARGET_MODULES: [&str; 6] = [
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
];
/// 50 transformer blocks + 2 token-refiner blocks, six pairs each.
pub const PIKA_PAIRS: usize = (50 + 2) * 6;
/// Bytes of each `adapter.safetensors` (F32 factors; the branch holds them
/// as bf16 on device, about 1.29 GiB).
pub const PIKA_ADAPTER_BYTES: u64 = 2_767_274_120;

/// Re-noise knots on the 1000-step clock, one forward per knot; the
/// terminal 0 of the manifests' knot list is the schedule's final sigma.
pub const PIKA_KNOTS: [u32; 6] = [1000, 750, 500, 250, 100, 40];
pub const PIKA_VIDEO_SHIFT: f64 = 12.0;
pub const PIKA_AUDIO_SHIFT: f64 = 3.0;

/// Served recipe / variant ids. Two variants because the engine's Ref2VA
/// flag (which trunk loads) is per variant, as with `h3-ref2v-max`.
pub const PIKA_RECIPE: &str = "pika-h3-flex";
pub const PIKA_REF2VA_RECIPE: &str = "pika-h3-flex-ref2va";

/// Environment override of the directory holding `fl2va/` and `ref2va/`.
pub const PIKA_ROOT_ENV: &str = "FASTVIDEO_PIKA_ROOT";
/// Weights-tree name the adapters publish under (beside `h3-base`).
pub const PIKA_TREE: &str = "pika-h3-flex";

/// Which trunk (and adapter) a task runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PikaTrunk {
    /// `transformer` + `fl2va/adapter.safetensors`: T2VA/I2VA/L2VA/FL2VA.
    Fl2va,
    /// `transformer_ref` + `ref2va/adapter.safetensors`: Ref2VA.
    Ref2va,
}

impl PikaTrunk {
    pub fn dir(self) -> &'static str {
        match self {
            Self::Fl2va => "fl2va",
            Self::Ref2va => "ref2va",
        }
    }
    /// Adapter path inside the release repository / the published tree.
    pub fn adapter_rel(self) -> &'static str {
        match self {
            Self::Fl2va => "fl2va/adapter.safetensors",
            Self::Ref2va => "ref2va/adapter.safetensors",
        }
    }
    pub fn manifest_rel(self) -> &'static str {
        match self {
            Self::Fl2va => "fl2va/manifest.json",
            Self::Ref2va => "ref2va/manifest.json",
        }
    }
    pub fn release_id(self) -> &'static str {
        match self {
            Self::Fl2va => "pika-flex-fl2va-v1",
            Self::Ref2va => "pika-flex-ref2va-v1",
        }
    }
    /// `sha256` the release manifest records for the adapter file.
    pub fn adapter_sha256(self) -> &'static str {
        match self {
            Self::Fl2va => "8ed6115d647ab11c1b38d04e63c4c6e1594128ae312f7b5635cd50563b7b9327",
            Self::Ref2va => "eef684ba1258f0cdbbbda6128188ad2688417f2eb17ff875375e74a32b6d61b5",
        }
    }
    /// `numerics_policy` of the manifest: the conditioning precision the
    /// adapter was distilled under (bf16 FL2VA, fp32 Ref2VA). Recorded for
    /// the GKE oracle comparison; the engine path does not branch on it yet.
    pub fn numerics_policy(self) -> &'static str {
        match self {
            Self::Fl2va => "bf16_conditioning_v1",
            Self::Ref2va => "fp32_conditioning_v1",
        }
    }
    pub fn recipe(self) -> &'static str {
        match self {
            Self::Fl2va => PIKA_RECIPE,
            Self::Ref2va => PIKA_REF2VA_RECIPE,
        }
    }
}

/// The five generation tasks of the release README's mode table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PikaTask {
    T2va,
    I2va,
    L2va,
    Fl2va,
    Ref2va,
}

impl PikaTask {
    pub const ALL: [Self; 5] = [
        Self::T2va,
        Self::I2va,
        Self::L2va,
        Self::Fl2va,
        Self::Ref2va,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Self::T2va => "t2va",
            Self::I2va => "i2va",
            Self::L2va => "l2va",
            Self::Fl2va => "fl2va",
            Self::Ref2va => "ref2va",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|t| t.name().eq_ignore_ascii_case(s.trim()))
    }
    pub fn trunk(self) -> PikaTrunk {
        match self {
            Self::Ref2va => PikaTrunk::Ref2va,
            _ => PikaTrunk::Fl2va,
        }
    }
    /// Endpoint frames the task conditions on: `(first, last)`.
    pub fn endpoints(self) -> (bool, bool) {
        match self {
            Self::T2va | Self::Ref2va => (false, false),
            Self::I2va => (true, false),
            Self::L2va => (false, true),
            Self::Fl2va => (true, true),
        }
    }
}

/// The trunk a recipe name selects; `None` for any other recipe.
pub fn trunk_for_recipe(recipe: &str) -> Option<PikaTrunk> {
    match recipe {
        PIKA_RECIPE | "pika-flex" => Some(PikaTrunk::Fl2va),
        PIKA_REF2VA_RECIPE | "pika-flex-ref2va" => Some(PikaTrunk::Ref2va),
        _ => None,
    }
}

/// Whether `recipe` is a Pika H3 Flex recipe.
pub fn is_pika_recipe(recipe: &str) -> bool {
    trunk_for_recipe(recipe).is_some()
}

/// Adapter file candidates for `trunk`, in resolution order: an explicit
/// path, `$FASTVIDEO_PIKA_ROOT/<task>/adapter.safetensors`, then the
/// published tree beside the base checkpoint
/// (`<root>/../pika-h3-flex/<task>/adapter.safetensors`), then inside it.
/// Mirrors `PlugAdapterSpec::resolve`.
pub fn adapter_candidates(
    trunk: PikaTrunk,
    root: &std::path::Path,
    pika_root: Option<&std::path::Path>,
    explicit: Option<&std::path::Path>,
) -> Vec<std::path::PathBuf> {
    if let Some(p) = explicit {
        return vec![p.to_path_buf()];
    }
    let mut out = Vec::new();
    if let Some(r) = pika_root {
        out.push(r.join(trunk.adapter_rel()));
    }
    if let Some(parent) = root.parent() {
        out.push(parent.join(PIKA_TREE).join(trunk.adapter_rel()));
    }
    out.push(root.join(PIKA_TREE).join(trunk.adapter_rel()));
    out
}

/// [`adapter_candidates`] resolved to the first existing file.
pub fn resolve_adapter(
    trunk: PikaTrunk,
    root: &std::path::Path,
    pika_root: Option<&std::path::Path>,
    explicit: Option<&std::path::Path>,
) -> Result<std::path::PathBuf, String> {
    let tried = adapter_candidates(trunk, root, pika_root, explicit);
    for p in &tried {
        if p.is_file() {
            return Ok(p.clone());
        }
    }
    Err(format!(
        "Pika H3 Flex {} adapter not found (looked for {}; fetch {} from {} or set {PIKA_ROOT_ENV})",
        trunk.dir(),
        tried
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", "),
        trunk.adapter_rel(),
        PIKA_REPO,
    ))
}

/// The exact module set an adapter must carry: six target modules on each
/// of the 50 transformer blocks and 2 token-refiner blocks. The loader
/// checks the opened pair count/rank against [`PIKA_PAIRS`]/[`PIKA_RANK`];
/// this is the host-side expectation for tests and manifest checks.
pub fn expected_modules() -> Vec<String> {
    let mut out = Vec::with_capacity(PIKA_PAIRS);
    for i in 0..2 {
        for t in PIKA_TARGET_MODULES {
            let stem = if t.starts_with("ff.") {
                format!("token_refiner.refiner_blocks.{i}.{t}")
            } else {
                format!("token_refiner.refiner_blocks.{i}.attn.{t}")
            };
            out.push(stem);
        }
    }
    for i in 0..50 {
        for t in PIKA_TARGET_MODULES {
            let stem = if t.starts_with("ff.") {
                format!("transformer_blocks.{i}.{t}")
            } else {
                format!("transformer_blocks.{i}.attn.{t}")
            };
            out.push(stem);
        }
    }
    out
}

// ---- canvas buckets (h3-rs `packing::pika`, upstream `buckets.py`) -------

/// One released resolution tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PikaTier {
    pub name: &'static str,
    pub short_edge: usize,
    pub max_pixels: usize,
    /// Short edge reference images are presented at on this tier.
    pub reference_short_edge: usize,
}

pub const P480: PikaTier = PikaTier {
    name: "p480",
    short_edge: 480,
    max_pixels: 832 * 480,
    reference_short_edge: 1024,
};
pub const P768: PikaTier = PikaTier {
    name: "p768",
    short_edge: 768,
    max_pixels: 1344 * 768,
    reference_short_edge: 2048,
};

/// The 11 supported aspect families, landscape first, then square, then
/// the mirrored portraits (release README).
pub const PIKA_ASPECTS: [(u32, u32); 11] = [
    (21, 9),
    (16, 9),
    (3, 2),
    (4, 3),
    (5, 4),
    (1, 1),
    (4, 5),
    (3, 4),
    (2, 3),
    (9, 16),
    (9, 21),
];

pub fn tier(name: &str) -> Result<PikaTier, String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "480p" | "p480" | "480" => Ok(P480),
        "768p" | "p768" | "768" => Ok(P768),
        other => Err(format!(
            "Pika H3 Flex samples the 480p and 768p tiers only, got {other}"
        )),
    }
}

/// Canvas `(height, width)` for an aspect under a tier's short-edge and
/// area rules, snapped to the 32-pixel lattice (h3-rs `canvas_size`).
pub fn canvas_for_aspect(aspect: (u32, u32), t: PikaTier) -> Result<(usize, usize), String> {
    if aspect.0 == 0 || aspect.1 == 0 {
        return Err(format!("aspect ratio must be positive, got {aspect:?}"));
    }
    let ratio = aspect.0 as f64 / aspect.1 as f64;
    if !(0.25..=4.0).contains(&ratio) {
        return Err(format!(
            "Pika H3 Flex supports 1:4 to 4:1, got {}:{}",
            aspect.0, aspect.1
        ));
    }
    let (mut w, mut h) = if ratio >= 1.0 {
        (t.short_edge as f64 * ratio, t.short_edge as f64)
    } else {
        (t.short_edge as f64, t.short_edge as f64 / ratio)
    };
    let area = w * h;
    if area > t.max_pixels as f64 {
        let s = (t.max_pixels as f64 / area).sqrt();
        w *= s;
        h *= s;
    }
    let m = H3_CANVAS_MULTIPLE as f64;
    let snap = |v: f64| ((v / m).round() * m).max(m) as usize;
    Ok((snap(h), snap(w)))
}

/// Every bucket canvas of a tier, in [`PIKA_ASPECTS`] order.
pub fn buckets(t: PikaTier) -> Vec<(usize, usize)> {
    PIKA_ASPECTS
        .iter()
        .map(|&a| canvas_for_aspect(a, t).expect("released aspect"))
        .collect()
}

/// Resolve a request canvas to `(height, width, tier)`: an exact bucket is
/// kept; otherwise the tier follows the short edge (≤ 480 → p480) and the
/// canvas snaps to the nearest aspect family (log-ratio distance).
pub fn resolve_canvas(
    height: Option<usize>,
    width: Option<usize>,
    default_aspect: (u32, u32),
    default_tier: PikaTier,
) -> Result<(usize, usize, PikaTier), String> {
    match (height, width) {
        (None, None) => {
            let (h, w) = canvas_for_aspect(default_aspect, default_tier)?;
            Ok((h, w, default_tier))
        }
        (Some(h), Some(w)) => {
            if h == 0 || w == 0 {
                return Err(format!("canvas must be positive, got {h}x{w}"));
            }
            for t in [P480, P768] {
                for a in PIKA_ASPECTS {
                    if canvas_for_aspect(a, t)? == (h, w) {
                        return Ok((h, w, t));
                    }
                }
            }
            let t = if h.min(w) <= P480.short_edge {
                P480
            } else {
                P768
            };
            let ratio = w as f64 / h as f64;
            if !(0.25 - 1e-9..=4.0 + 1e-9).contains(&ratio) {
                return Err(format!("Pika H3 Flex supports 1:4 to 4:1, got {w}x{h}"));
            }
            let mut best: Option<(f64, (usize, usize))> = None;
            for a in PIKA_ASPECTS {
                let d = (ratio / (a.0 as f64 / a.1 as f64)).ln().abs();
                if best.is_none_or(|b| d < b.0) {
                    best = Some((d, canvas_for_aspect(a, t)?));
                }
            }
            let (bh, bw) = best.unwrap().1;
            Ok((bh, bw, t))
        }
        _ => Err("height and width must be passed together, or neither".into()),
    }
}

/// Whether `(height, width)` is exactly one of the 22 released buckets.
pub fn is_bucket(height: usize, width: usize) -> bool {
    [P480, P768]
        .iter()
        .any(|&t| buckets(t).contains(&(height, width)))
}

// ---- durations -------------------------------------------------------------

/// Aligned frame bounds of the 5–15 s window at 24 fps (124 = 5 s rounded
/// up to the `17n + 5` grid, 362 = 15 s). Note h3-rs `packing::pika`
/// admits an aligned 120; the release README rounds a 5 s request up to
/// 124, and the engine geometry floor is 107, so the served floor here is
/// the README's 124.
pub const PIKA_MIN_FRAMES: usize = 124;
pub const PIKA_MAX_FRAMES: usize = 362;

/// Frames for a requested whole-second duration: 5 s → 124, 10 s → 243,
/// 15 s → 362. Durations outside 5–15 s are refused.
pub fn duration_frames(seconds: usize) -> Result<usize, String> {
    if !(5..=15).contains(&seconds) {
        return Err(format!(
            "Pika H3 Flex generates 5-15 s at {H3_FPS} fps, got {seconds} s"
        ));
    }
    Ok(align_num_frames(seconds * H3_FPS))
}

/// Round a requested frame count up to the `17n + 5` grid inside the
/// 5–15 s window.
pub fn resolve_frames(n: usize) -> Result<usize, String> {
    let a = align_num_frames(n);
    if !(PIKA_MIN_FRAMES..=PIKA_MAX_FRAMES).contains(&a) {
        return Err(format!(
            "Pika H3 Flex generates 5-15 s at {H3_FPS} fps; aligned num_frames {a} is outside {PIKA_MIN_FRAMES}-{PIKA_MAX_FRAMES}"
        ));
    }
    Ok(a)
}

/// Validate one request's geometry against the release contract: a bucket
/// canvas (exact; snapping is [`resolve_canvas`]'s job at the API edge)
/// and an aligned frame count in the 5–15 s window.
pub fn check_request(height: usize, width: usize, frames: usize) -> Result<PikaTier, String> {
    let tier = [P480, P768]
        .into_iter()
        .find(|&t| buckets(t).contains(&(height, width)))
        .ok_or_else(|| {
            format!(
                "Pika H3 Flex canvas {height}x{width} (height x width) is not a 480p/768p bucket; nearest: {:?}",
                resolve_canvas(Some(height), Some(width), (16, 9), P768)
                    .map(|(h, w, t)| (h, w, t.name))
            )
        })?;
    if frames % 17 != 5 || !(PIKA_MIN_FRAMES..=PIKA_MAX_FRAMES).contains(&frames) {
        return Err(format!(
            "Pika H3 Flex frames must be 17n+5 in {PIKA_MIN_FRAMES}-{PIKA_MAX_FRAMES}, got {frames}"
        ));
    }
    Ok(tier)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tasks_map_to_trunks_and_endpoints() {
        assert_eq!(PikaTask::parse("T2VA"), Some(PikaTask::T2va));
        assert_eq!(PikaTask::parse("l2va"), Some(PikaTask::L2va));
        assert_eq!(PikaTask::parse("ref2va"), Some(PikaTask::Ref2va));
        assert_eq!(PikaTask::parse("a2va"), None);
        for t in [
            PikaTask::T2va,
            PikaTask::I2va,
            PikaTask::L2va,
            PikaTask::Fl2va,
        ] {
            assert_eq!(t.trunk(), PikaTrunk::Fl2va);
        }
        assert_eq!(PikaTask::Ref2va.trunk(), PikaTrunk::Ref2va);
        assert_eq!(PikaTask::Fl2va.endpoints(), (true, true));
        assert_eq!(trunk_for_recipe("pika-h3-flex"), Some(PikaTrunk::Fl2va));
        assert_eq!(
            trunk_for_recipe("pika-h3-flex-ref2va"),
            Some(PikaTrunk::Ref2va)
        );
        assert_eq!(trunk_for_recipe("h3-plug-4step"), None);
    }

    #[test]
    fn adapter_expectation_is_312_rank128_pairs() {
        let mods = expected_modules();
        assert_eq!(mods.len(), PIKA_PAIRS);
        assert_eq!(PIKA_PAIRS, 312);
        let mut sorted = mods.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), 312, "modules are distinct");
        assert!(mods.contains(&"transformer_blocks.49.ff.net.2".to_string()));
        assert!(mods.contains(&"token_refiner.refiner_blocks.1.attn.to_out.0".to_string()));
        assert_eq!(PIKA_ALPHA as usize, PIKA_RANK, "multiplier is 1");
    }

    #[test]
    fn buckets_match_the_released_tiers() {
        assert_eq!(canvas_for_aspect((16, 9), P480).unwrap(), (480, 832));
        assert_eq!(canvas_for_aspect((16, 9), P768).unwrap(), (768, 1344));
        assert_eq!(canvas_for_aspect((9, 16), P768).unwrap(), (1344, 768));
        assert_eq!(canvas_for_aspect((1, 1), P480).unwrap(), (480, 480));
        assert_eq!(canvas_for_aspect((1, 1), P768).unwrap(), (768, 768));
        for t in [P480, P768] {
            for (h, w) in buckets(t) {
                assert_eq!(h % 32, 0);
                assert_eq!(w % 32, 0);
                // Snapping may land one lattice step over the area cap at
                // the extreme aspects (21:9 / 9:21), as in h3-rs.
                assert!(h * w <= t.max_pixels + 32 * 32, "{h}x{w} over {t:?}");
            }
        }
        // Landscape/portrait mirror pairs.
        let b = buckets(P768);
        for i in 0..5 {
            assert_eq!(b[i], (b[10 - i].1, b[10 - i].0));
        }
    }

    #[test]
    fn resolve_canvas_keeps_buckets_and_snaps_the_rest() {
        assert_eq!(
            resolve_canvas(None, None, (16, 9), P768).unwrap(),
            (768, 1344, P768)
        );
        assert_eq!(
            resolve_canvas(Some(480), Some(832), (16, 9), P768).unwrap(),
            (480, 832, P480),
            "an exact bucket keeps its own tier"
        );
        let (h, w, t) = resolve_canvas(Some(500), Some(900), (16, 9), P768).unwrap();
        assert_eq!((h, w, t), (768, 1344, P768));
        assert!(resolve_canvas(Some(100), Some(1000), (16, 9), P768).is_err());
        assert!(resolve_canvas(Some(768), None, (16, 9), P768).is_err());
        assert!(is_bucket(768, 1344) && is_bucket(832, 480) && !is_bucket(720, 1280));
    }

    #[test]
    fn durations_land_on_the_frame_grid() {
        assert_eq!(duration_frames(5).unwrap(), 124);
        assert_eq!(duration_frames(10).unwrap(), 243);
        assert_eq!(duration_frames(15).unwrap(), 362);
        assert!(duration_frames(4).is_err());
        assert!(duration_frames(16).is_err());
        assert_eq!(resolve_frames(120).unwrap(), 124);
        assert_eq!(resolve_frames(360).unwrap(), 362);
        assert!(resolve_frames(107).is_err(), "below the 5 s floor");
        assert!(resolve_frames(400).is_err());
    }

    #[test]
    fn check_request_refuses_off_bucket_and_off_grid() {
        assert_eq!(check_request(768, 1344, 124).unwrap(), P768);
        assert_eq!(check_request(480, 832, 362).unwrap(), P480);
        assert!(check_request(720, 1280, 124).is_err());
        assert!(check_request(768, 1344, 120).is_err());
        assert!(check_request(768, 1344, 107).is_err());
    }

    #[test]
    fn adapter_resolution_order() {
        let root = std::path::Path::new("/weights/h3-base");
        let c = adapter_candidates(PikaTrunk::Fl2va, root, None, None);
        assert_eq!(
            c[0],
            std::path::PathBuf::from("/weights/pika-h3-flex/fl2va/adapter.safetensors")
        );
        let c = adapter_candidates(
            PikaTrunk::Ref2va,
            root,
            Some(std::path::Path::new("/pika")),
            None,
        );
        assert_eq!(
            c[0],
            std::path::PathBuf::from("/pika/ref2va/adapter.safetensors")
        );
        let err = resolve_adapter(PikaTrunk::Fl2va, root, None, None).unwrap_err();
        assert!(err.contains("Pika-Labs/Pika-H3-Flex"), "{err}");
    }
}
