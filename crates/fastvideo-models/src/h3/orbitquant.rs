//! pi-H3 OrbitQuant W4A8 (`WaveCut/pi-H3-OrbitQuant-W4A8`, docs/ports/h3-pi-orbitquant-w4a8.md):
//! the host-side surface of the two 2-step variants, built only from facts the
//! fastvideo-ots receipts document (benchmarks/2026-12-26: `weights-manifest.json`,
//! `fastvideo_ots/h3.py`, `layout.py`, `summary.md`, the `orbit2` / `orefsingle`
//! `runs.jsonl`).
//!
//! What the receipts document: the pinned revision, the file inventory with
//! exact byte sizes and digests, the two supported canvases (832x480 and
//! 1024x576, either orientation), 124-243 frames at 24 fps, 2 or 4 steps, up
//! to nine references or first/last keyframes (separately), a single landscape
//! reference fitted at `reference_edge` 1024, and the opaque hash-pinned
//! `h3video_runtime.py` + `orbitquant` packed-matmul wheel that ran it.
//!
//! What they do NOT document, and this module therefore does not invent:
//! the checkpoint tensor layout (`quantized_modules.json` / `fused_layout.json`
//! / `quantization_config.json` contents live on the weights volume, not in
//! the ots repo), the 2-step sigma/timestep ladder, the shifts, whether the
//! transition re-noises, the attention route (dense / VSA / INT8), the
//! quantized text encoder's tensor format, and whether the runtime carries a
//! DWD/pixel head internally. Every such value below is named `unverified`
//! and the device loader (`fastvideo_cudarc::h3::orbitquant`) refuses the
//! recipes with a named `OrbitQuantLayoutUnknown` error until the volume
//! inspection in the port doc settles them. Nothing here links the AGPL
//! fastvideo-dwd crate or head; if OrbitQuant needs that head, it belongs in
//! fastvideo-dwd, not in this Apache tree.
//!
//! Exclusions, named: the 4-step checkpoints (Rust NVFP4 already wins that
//! cell, 7.613 s vs 8.149 s), any 768p canvas (the release ships 832x480 /
//! 1024x576 only), keyframe (FL2VA) conditioning on these two variant ids,
//! and more than one reference on the Ref2VA id (the ots adapter accepts up
//! to nine; this variant is the measured single-reference cell).

use super::config::{H3InferenceContract, H3SigmaSource};
use super::schedule::H3JointSchedule;

/// The release repository and the revision the ots receipts pin
/// (`fastvideo_ots/h3.py` `MODELS["h3-orbit"]`).
pub const ORBITQUANT_REPO: &str = "WaveCut/pi-H3-OrbitQuant-W4A8";
pub const ORBITQUANT_REVISION: &str = "cd2133134359ba8c0dae6d52cebd0876bb1e407a";
/// The base snapshot the runtime also opens (`MODELS["base"]`): tokenizer,
/// processor and `audio_vae/` come from it in the ots download.
pub const ORBITQUANT_BASE_REPO: &str = "MiniMaxAI/MiniMax-H3";
pub const ORBITQUANT_BASE_REVISION: &str = "12253298adb81e36757eabebb81d2ba1c0cc70cc";
/// SHA-256 the ots adapter pins for the opaque `h3video_runtime.py`
/// (`RUNTIME_HASH`). Recorded for provenance; this port never executes it.
pub const ORBITQUANT_RUNTIME_SHA256: &str =
    "56250221bd4d5a5c92417a18361fcf4628d1485ea74d793f5f78b18ca98138e6";
/// Weights-tree name the bundle publishes under (`fastvideo_ots/layout.py`).
pub const ORBITQUANT_TREE: &str = "h3-pi-orbitquant-w4a8";
/// Environment override of the directory holding the tree's contents.
pub const ORBITQUANT_ROOT_ENV: &str = "FASTVIDEO_H3_PI_ORBITQUANT_ROOT";

/// Served recipe / variant ids. Two variants because the engine's Ref2VA
/// flag (which checkpoint loads) is per variant, as with `pika-h3-flex`.
pub const ORBITQUANT_RECIPE: &str = "h3-pi-orbitquant-w4a8-2step";
pub const ORBITQUANT_REF_RECIPE: &str = "h3-pi-orbitquant-w4a8-ref2step";

/// Transformer forwards of both variants (the measured 2-step cells).
pub const ORBITQUANT_FORWARDS: usize = 2;
/// Supported canvases as `(long, short)` edges (`ORBIT_SIZES` in h3.py:
/// 480p and 576p, either orientation). No 768p: named exclusion.
pub const ORBITQUANT_CANVASES: [(usize, usize); 2] = [(832, 480), (1024, 576)];
/// Frame bounds of the ots validation: 124-243, `17n + 5`, at 24 fps.
pub const ORBITQUANT_MIN_FRAMES: usize = 124;
pub const ORBITQUANT_MAX_FRAMES: usize = 243;
/// `reference_edge` the measured single-reference runs report
/// (`orefsingle` orbit_report). Note the existing Rust Ref2VA path fits
/// references at a 2048 short edge; whether 1024 is a long-edge cap, a
/// short-edge fit, or a square pad is NOT documented in the receipts.
pub const ORBITQUANT_REFERENCE_EDGE: usize = 1024;

/// Whether the 2-step ladder below has been verified against the runtime.
/// It has not: no sigma, timestep, shift or transition fact appears in the
/// ots receipts. The loader must not serve these recipes while this is
/// `false` (it refuses with `OrbitQuantLayoutUnknown` /
/// `OrbitQuantScheduleUnverified`); flipping it requires the volume
/// inspection recorded in docs/ports/h3-pi-orbitquant-w4a8.md.
pub const ORBITQUANT_SCHEDULE_VERIFIED: bool = false;
/// Whether the checkpoint tensor layout has been verified. Same gate.
pub const ORBITQUANT_LAYOUT_VERIFIED: bool = false;

/// Which 2-step checkpoint a variant runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrbitQuantTrunk {
    /// `transformer_2step/`: text-to-video (the 4.627 s cell).
    T2v,
    /// `transformer_ref_2step/`: Ref2VA single reference (the 6.403 s cell).
    Ref2va,
}

impl OrbitQuantTrunk {
    pub const ALL: [Self; 2] = [Self::T2v, Self::Ref2va];

    pub fn recipe(self) -> &'static str {
        match self {
            Self::T2v => ORBITQUANT_RECIPE,
            Self::Ref2va => ORBITQUANT_REF_RECIPE,
        }
    }

    /// Checkpoint directory inside the release / the published tree.
    pub fn dir(self) -> &'static str {
        match self {
            Self::T2v => "transformer_2step",
            Self::Ref2va => "transformer_ref_2step",
        }
    }

    pub fn ref2va(self) -> bool {
        matches!(self, Self::Ref2va)
    }

    /// References this variant id admits: exactly one for Ref2VA (the
    /// measured cell), none for T2V. The ots adapter's up-to-nine and
    /// keyframe modes are exclusions of these ids, not silent extensions.
    pub fn references(self) -> usize {
        match self {
            Self::T2v => 0,
            Self::Ref2va => 1,
        }
    }
}

/// The trunk a recipe name selects; `None` for any other recipe. Exact ids
/// only: no aliases, so a typo cannot silently pick a checkpoint.
pub fn trunk_for_recipe(recipe: &str) -> Option<OrbitQuantTrunk> {
    match recipe {
        ORBITQUANT_RECIPE => Some(OrbitQuantTrunk::T2v),
        ORBITQUANT_REF_RECIPE => Some(OrbitQuantTrunk::Ref2va),
        _ => None,
    }
}

/// Whether `recipe` is a pi-H3 OrbitQuant W4A8 recipe.
pub fn is_orbitquant_recipe(recipe: &str) -> bool {
    trunk_for_recipe(recipe).is_some()
}

/// One file of the bundle as the ots weights manifest records it. `digest`
/// is the manifest's digest verbatim: 64 hex for the safetensors payloads
/// (SHA-256), 40 hex for the small JSON/text files (the Hub blob id). The
/// two are not interchangeable and neither is recomputed here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrbitQuantFile {
    /// Path inside the release / tree, e.g. `transformer_2step/model.safetensors`.
    pub rel: &'static str,
    pub bytes: u64,
    pub digest: &'static str,
}

/// Byte size of every transformer checkpoint (all four, 2/4-step x
/// plain/ref, are the same size; only the 2-step pair is in scope).
pub const ORBITQUANT_TRANSFORMER_BYTES: u64 = 11_356_372_632;
/// Byte size of the quantized text encoder checkpoint.
pub const ORBITQUANT_TEXT_ENCODER_BYTES: u64 = 14_951_591_216;
/// Byte size of the video VAE encoder checkpoint.
pub const ORBITQUANT_VAE_ENCODER_BYTES: u64 = 360_689_424;

const TRANSFORMER_SIDECARS: [(&str, u64, &str); 4] = [
    (
        "config.json",
        798,
        "a406fcbafed62ad05e1bfb6784700d6f40959f88",
    ),
    (
        "fused_layout.json",
        60,
        "a7f07f18e19c4f48f43d744b1d07c587a1d1d61f",
    ),
    (
        "quantization_config.json",
        1681,
        "8be0434b41a296b6672a19d0a59794d256834646",
    ),
    (
        "quantized_modules.json",
        11334,
        "29dcf5d1d912cada106a5e14c8509f032df1f571",
    ),
];

/// The files a load of `trunk` needs, with documented sizes/digests: the
/// trunk's checkpoint and its four sidecar JSONs (byte-identical across all
/// four transformer directories per the manifest, so the layout description
/// is shared between the plain and reference checkpoints), the quantized
/// text encoder with its config and `fused_linears.json`, the VAE encoder,
/// and the bundle `manifest.json`. The opaque runtime is deliberately not
/// required: this port must not execute it.
pub fn required_files(trunk: OrbitQuantTrunk) -> Vec<OrbitQuantFile> {
    let model_digest = match trunk {
        OrbitQuantTrunk::T2v => "34ea56a0015bb1d8f7e370883b28400210dbfc8e8aefb6adee710c7d3300529f",
        OrbitQuantTrunk::Ref2va => {
            "9184e776864579ab921ecbe8de5db0194a58199e07ecd6ecbfa4d8f3b6a8ee05"
        }
    };
    // Leak-free static rel paths: the two trunks' paths are spelled out.
    let model_rel = match trunk {
        OrbitQuantTrunk::T2v => "transformer_2step/model.safetensors",
        OrbitQuantTrunk::Ref2va => "transformer_ref_2step/model.safetensors",
    };
    let sidecar_rels: [&'static str; 4] = match trunk {
        OrbitQuantTrunk::T2v => [
            "transformer_2step/config.json",
            "transformer_2step/fused_layout.json",
            "transformer_2step/quantization_config.json",
            "transformer_2step/quantized_modules.json",
        ],
        OrbitQuantTrunk::Ref2va => [
            "transformer_ref_2step/config.json",
            "transformer_ref_2step/fused_layout.json",
            "transformer_ref_2step/quantization_config.json",
            "transformer_ref_2step/quantized_modules.json",
        ],
    };
    let mut out = vec![OrbitQuantFile {
        rel: model_rel,
        bytes: ORBITQUANT_TRANSFORMER_BYTES,
        digest: model_digest,
    }];
    for (rel, (_, bytes, digest)) in sidecar_rels.iter().zip(TRANSFORMER_SIDECARS) {
        out.push(OrbitQuantFile { rel, bytes, digest });
    }
    out.extend([
        OrbitQuantFile {
            rel: "text_encoder/model.safetensors",
            bytes: ORBITQUANT_TEXT_ENCODER_BYTES,
            digest: "fa9671fff80420394dc7a450f52c4d6e10612a7a6a27c029a30eb2149d231a4c",
        },
        OrbitQuantFile {
            rel: "text_encoder/config.json",
            bytes: 2790,
            digest: "42085934cf00ffe015bed50928338c948ed96e15",
        },
        OrbitQuantFile {
            rel: "text_encoder/fused_linears.json",
            bytes: 15130,
            digest: "aa169d0d21006af7a8a8930007a14e09e2e0a6d4",
        },
        OrbitQuantFile {
            rel: "vae_encoder/model.safetensors",
            bytes: ORBITQUANT_VAE_ENCODER_BYTES,
            digest: "959bf468935639640c735f4eac8f2a21b0a897fbb6010476a189926777f94d7f",
        },
        OrbitQuantFile {
            rel: "vae_encoder/config.json",
            bytes: 2011,
            digest: "ed4874a5886972f4029fcd99cbbe72de0177b2c9",
        },
        OrbitQuantFile {
            rel: "manifest.json",
            bytes: 1477,
            digest: "0619bcbb1d77b10bde97a58fae76e4095598ded7",
        },
    ]);
    out
}

/// Tree candidates in resolution order: an explicit root, the environment
/// root, the published tree beside the base checkpoint
/// (`<root>/../h3-pi-orbitquant-w4a8`), then inside it. Mirrors
/// [`super::pika::adapter_candidates`].
pub fn tree_candidates(
    root: &std::path::Path,
    env_root: Option<&std::path::Path>,
    explicit: Option<&std::path::Path>,
) -> Vec<std::path::PathBuf> {
    if let Some(p) = explicit {
        return vec![p.to_path_buf()];
    }
    let mut out = Vec::new();
    if let Some(r) = env_root {
        out.push(r.to_path_buf());
    }
    if let Some(parent) = root.parent() {
        out.push(parent.join(ORBITQUANT_TREE));
    }
    out.push(root.join(ORBITQUANT_TREE));
    out
}

/// The inference contract of the 2-step variants, with every undocumented
/// field marked unverified. The receipts document only "2 steps": no
/// sigmas, shifts, guidance, attention route or transition. This contract
/// therefore carries the base H3 shifts (12 / 3) on the uniform 3-point
/// grid (2 forwards), guidance 1, dense attention (no VSA gate load: the
/// bundle documents no gate tensor, and inventing sparsity would be worse),
/// and the deterministic Euler transition. It exists so the recipe surface,
/// the `H3PipelineOptions::schedule` hook and the AdaLN-table shape are
/// wired and testable; it is NOT a claim about the runtime's ladder, and
/// the device loader refuses to serve it while
/// [`ORBITQUANT_SCHEDULE_VERIFIED`] is `false`.
pub fn contract_unverified() -> H3InferenceContract {
    H3InferenceContract {
        dmd_denoising_steps: Vec::new(),
        num_inference_steps: ORBITQUANT_FORWARDS + 1,
        transformer_forwards: ORBITQUANT_FORWARDS,
        video_scheduler_shift: 12.0,
        audio_scheduler_shift: 3.0,
        guidance_scale: 1.0,
        vsa_sparsity: 0.0,
        vsa_tile_size: 64,
        dense: true,
        sigma_source: H3SigmaSource::Uniform,
        explicit_sigmas: Vec::new(),
        fresh_noise: false,
        pdd: None,
        vsa_ref_keep_rate: None,
    }
}

/// The 2-step joint schedule for `H3PipelineOptions::schedule`, derived
/// from [`contract_unverified`]. Unverified-from-receipts: see
/// [`ORBITQUANT_SCHEDULE_VERIFIED`]. Callers that would serve it must go
/// through the device loader's named refusal, not around it.
pub fn joint_schedule_unverified() -> Result<H3JointSchedule, String> {
    H3JointSchedule::from_contract(&contract_unverified())
}

/// A request against one of the two variant ids, validated against the
/// documented surface only (the ots `validate` rules narrowed to these
/// ids' exclusions).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrbitQuantRequest {
    pub trunk: OrbitQuantTrunk,
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub fps: usize,
    pub steps: usize,
    /// Reference images supplied (Ref2VA conditioning).
    pub references: usize,
    /// First/last keyframes supplied (FL2VA conditioning).
    pub keyframes: usize,
}

impl OrbitQuantRequest {
    pub fn validate(&self) -> Result<(), String> {
        let recipe = self.trunk.recipe();
        if self.fps != 24 {
            return Err(format!(
                "{recipe}: pi-H3 OrbitQuant is 24 fps only, got {}",
                self.fps
            ));
        }
        if self.frames < ORBITQUANT_MIN_FRAMES
            || self.frames > ORBITQUANT_MAX_FRAMES
            || !(self.frames - 5).is_multiple_of(17)
        {
            return Err(format!(
                "{recipe}: frames must be 17n+5 in [{ORBITQUANT_MIN_FRAMES}, {ORBITQUANT_MAX_FRAMES}], got {}",
                self.frames
            ));
        }
        if self.steps != ORBITQUANT_FORWARDS {
            return Err(format!(
                "{recipe}: this variant is the 2-step checkpoint; {steps} steps is a different \
                 checkpoint (the 4-step cell is excluded: Rust NVFP4 already wins it)",
                steps = self.steps
            ));
        }
        let (long, short) = if self.width >= self.height {
            (self.width, self.height)
        } else {
            (self.height, self.width)
        };
        if !ORBITQUANT_CANVASES.contains(&(long, short)) {
            return Err(format!(
                "{recipe}: canvas {}x{} is not an OrbitQuant size (832x480 or 1024x576, either \
                 orientation; 768p is a named exclusion)",
                self.width, self.height
            ));
        }
        if self.keyframes != 0 {
            return Err(format!(
                "{recipe}: keyframe (FL2VA) conditioning is excluded on this variant id; \
                 the ots adapter's image/last_image mode has no Rust variant yet"
            ));
        }
        let want = self.trunk.references();
        if self.references != want {
            return Err(format!(
                "{recipe}: this variant takes exactly {want} reference(s), got {} \
                 (multi-reference is excluded on this id; the measured cell is single-reference)",
                self.references
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(trunk: OrbitQuantTrunk) -> OrbitQuantRequest {
        OrbitQuantRequest {
            trunk,
            width: 832,
            height: 480,
            frames: 124,
            fps: 24,
            steps: 2,
            references: trunk.references(),
            keyframes: 0,
        }
    }

    #[test]
    fn recipe_ids_are_exact_and_map_to_trunks() {
        assert_eq!(
            trunk_for_recipe("h3-pi-orbitquant-w4a8-2step"),
            Some(OrbitQuantTrunk::T2v)
        );
        assert_eq!(
            trunk_for_recipe("h3-pi-orbitquant-w4a8-ref2step"),
            Some(OrbitQuantTrunk::Ref2va)
        );
        // No aliases, no 4-step id, no bare tree name as a recipe.
        for other in [
            "h3-pi-orbitquant-w4a8",
            "h3-pi-orbitquant-w4a8-4step",
            "pi-h3-orbitquant",
            "h3-orbit",
            "",
        ] {
            assert_eq!(trunk_for_recipe(other), None, "{other}");
            assert!(!is_orbitquant_recipe(other), "{other}");
        }
        for trunk in OrbitQuantTrunk::ALL {
            assert_eq!(trunk_for_recipe(trunk.recipe()), Some(trunk));
        }
    }

    #[test]
    fn documented_cells_validate_and_exclusions_refuse() {
        for trunk in OrbitQuantTrunk::ALL {
            req(trunk).validate().unwrap();
            // Portrait and the 576p canvas are documented sizes.
            let mut r = req(trunk);
            (r.width, r.height) = (480, 832);
            r.validate().unwrap();
            (r.width, r.height) = (1024, 576);
            r.validate().unwrap();
            r.frames = 243;
            r.validate().unwrap();
        }
        let mut r = req(OrbitQuantTrunk::T2v);
        (r.width, r.height) = (1344, 768);
        assert!(r.validate().unwrap_err().contains("768p"));
        r = req(OrbitQuantTrunk::T2v);
        r.steps = 4;
        assert!(r.validate().unwrap_err().contains("4-step"));
        r = req(OrbitQuantTrunk::T2v);
        r.references = 1;
        assert!(r.validate().is_err());
        r = req(OrbitQuantTrunk::Ref2va);
        r.references = 2;
        assert!(r.validate().unwrap_err().contains("exactly 1"));
        r = req(OrbitQuantTrunk::Ref2va);
        r.keyframes = 1;
        assert!(r.validate().unwrap_err().contains("keyframe"));
        r = req(OrbitQuantTrunk::T2v);
        r.frames = 107;
        assert!(r.validate().is_err());
        r.frames = 125;
        assert!(r.validate().is_err());
        r = req(OrbitQuantTrunk::T2v);
        r.fps = 16;
        assert!(r.validate().is_err());
    }

    #[test]
    fn required_files_carry_documented_sizes() {
        for trunk in OrbitQuantTrunk::ALL {
            let files = required_files(trunk);
            assert_eq!(files.len(), 11, "{trunk:?}");
            assert_eq!(files[0].bytes, ORBITQUANT_TRANSFORMER_BYTES);
            assert!(files[0].rel.starts_with(trunk.dir()));
            // Sidecars are byte-identical across trunks (shared layout).
            let sidecars: Vec<_> = files[1..5].iter().map(|f| (f.bytes, f.digest)).collect();
            assert_eq!(
                sidecars,
                vec![
                    (798, "a406fcbafed62ad05e1bfb6784700d6f40959f88"),
                    (60, "a7f07f18e19c4f48f43d744b1d07c587a1d1d61f"),
                    (1681, "8be0434b41a296b6672a19d0a59794d256834646"),
                    (11334, "29dcf5d1d912cada106a5e14c8509f032df1f571"),
                ]
            );
            let text = files
                .iter()
                .find(|f| f.rel == "text_encoder/model.safetensors")
                .unwrap();
            assert_eq!(text.bytes, ORBITQUANT_TEXT_ENCODER_BYTES);
            // Digests are hex of the documented length class.
            for f in &files {
                assert!(
                    matches!(f.digest.len(), 40 | 64)
                        && f.digest.chars().all(|c| c.is_ascii_hexdigit()),
                    "{}",
                    f.rel
                );
            }
        }
        // The two checkpoints differ (different weights, same size).
        assert_ne!(
            required_files(OrbitQuantTrunk::T2v)[0].digest,
            required_files(OrbitQuantTrunk::Ref2va)[0].digest
        );
    }

    #[test]
    #[allow(clippy::assertions_on_constants)] // the gate flags themselves
    fn unverified_schedule_is_two_forwards_and_flagged() {
        assert!(!ORBITQUANT_SCHEDULE_VERIFIED);
        assert!(!ORBITQUANT_LAYOUT_VERIFIED);
        let c = contract_unverified();
        assert_eq!(c.transformer_forwards, 2);
        assert_eq!(c.num_inference_steps, 3);
        let j = joint_schedule_unverified().unwrap();
        assert_eq!(j.num_steps(), 2);
        assert_eq!(j.video.sigmas.len(), 3);
        assert_eq!(*j.video.sigmas.last().unwrap(), 0.0);
        assert!(j.video.sigmas.windows(2).all(|w| w[1] < w[0]));
        assert!(j.audio.sigmas.windows(2).all(|w| w[1] < w[0]));
        // Row timesteps exist for both forwards (the AdaLN table shape).
        for i in 0..2 {
            assert_eq!(j.row_timesteps(i).unwrap().adaln_rows().len(), 3);
        }
        assert!(j.row_timesteps(2).is_err());
    }

    #[test]
    fn tree_candidates_resolve_beside_the_base() {
        let root = std::path::Path::new("/weights/h3-base");
        let c = tree_candidates(root, None, None);
        assert_eq!(
            c,
            vec![
                std::path::PathBuf::from("/weights/h3-pi-orbitquant-w4a8"),
                std::path::PathBuf::from("/weights/h3-base/h3-pi-orbitquant-w4a8"),
            ]
        );
        let explicit = std::path::Path::new("/elsewhere/orbit");
        assert_eq!(
            tree_candidates(root, None, Some(explicit)),
            vec![explicit.to_path_buf()]
        );
    }
}
