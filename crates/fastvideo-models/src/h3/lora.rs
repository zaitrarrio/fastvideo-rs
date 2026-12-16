//! Sol-H3 adapter fusion (`h3_runtime/lora.py`).
//!
//! FastVideo `fastvideo-lora-v2` checkpoints are hybrid: `W += B @ A`, plus
//! tiny `.diff` / `.diff_b` corrections that must accumulate in float32.
//! PEFT adapters use `W += scale * alpha / rank * B @ A`. Hybrid adapters
//! may also carry `.set_weight` replacements (Spark VSA-DataFree
//! `to_gate_compress`); PEFT replacements stay rejected.
//!
//! `A` is `[rank, in]`, `B` is `[out, rank]`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use rayon::prelude::*;

const LORA_SUFFIXES: &[(&str, Side)] = &[
    (".lora_A.default.weight", Side::A),
    (".lora_B.default.weight", Side::B),
    (".lora_A.weight", Side::A),
    (".lora_B.weight", Side::B),
];

const LORA_TARGET_SUFFIXES: &[&str] = &[
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
];

#[derive(Clone, Copy)]
enum Side {
    A,
    B,
}

/// On-disk adapter family, from safetensors `__metadata__.format`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoraFormat {
    /// `format` absent or anything other than the FastVideo hybrid tag.
    Peft,
    /// `format == "fastvideo-lora-v2"`. Alpha is the rank; `.diff` tensors apply.
    FastvideoV2,
    /// ComfyUI (reference) module tree, `alpha == rank` per module, so the
    /// multiplier is the strength whatever the rank (larryvrh's Turbo LoRA,
    /// [`super::turbo_lora`]). Ranks may differ between modules.
    Comfy,
}

/// Keys of one adapter, validated before any base weight is touched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoraPlan {
    pub format: LoraFormat,
    /// `(module, A key, B key)`, sorted by module name.
    pub pairs: Vec<(String, String, String)>,
    /// `(parameter name, diff key)`, sorted. Parameter names end in `.weight` or `.bias`.
    pub diffs: Vec<(String, String)>,
    /// `(parameter name, adapter key)` for hybrid `.set_weight` overwrites.
    /// Parameter names end in `.weight` or `.bias`.
    pub replacements: Vec<(String, String)>,
    /// `rank` from hybrid metadata, when the file declared one.
    pub metadata_rank: Option<usize>,
}

/// `W += multiplier * B @ A` with `A: [rank, inn]`, `B: [out, rank]`.
pub fn add_low_rank(
    weight: &mut [f32],
    out: usize,
    inn: usize,
    b: &[f32],
    a: &[f32],
    multiplier: f32,
) -> Result<(), String> {
    if out == 0 || inn == 0 || weight.len() != out * inn {
        return Err(format!("lora weight len {} != {out}x{inn}", weight.len()));
    }
    if b.is_empty() || !b.len().is_multiple_of(out) {
        return Err(format!(
            "lora B len {} is not a multiple of out {out}",
            b.len()
        ));
    }
    let rank = b.len() / out;
    if a.len() != rank * inn {
        return Err(format!("lora A len {} != rank {rank} * in {inn}", a.len()));
    }
    weight.par_chunks_mut(inn).enumerate().for_each(|(o, row)| {
        for r in 0..rank {
            let scale = multiplier * b[o * rank + r];
            if scale == 0.0 {
                continue;
            }
            let a_row = &a[r * inn..(r + 1) * inn];
            for (dst, &av) in row.iter_mut().zip(a_row) {
                *dst += scale * av;
            }
        }
    });
    Ok(())
}

/// Float32 `.diff` correction: `param += scale * delta`.
pub fn add_diff(param: &mut [f32], delta: &[f32], scale: f32) -> Result<(), String> {
    if param.len() != delta.len() {
        return Err(format!(
            "adapter diff len {} != parameter {}",
            delta.len(),
            param.len()
        ));
    }
    for (p, d) in param.iter_mut().zip(delta) {
        *p += scale * *d;
    }
    Ok(())
}

/// The unmerged low-rank branch of one linear, `y = W x + B (A x)`, as the
/// device runs it (`fastvideo_cudarc::rt::nn::Linear::attach_branch`): the
/// factors are held in bfloat16, the scale (`multiplier`) is folded into
/// `B`, and the forward is two GEMMs with f32 accumulation whose middle
/// product `t = A x` is written in bfloat16 (the first GEMM's output), then
/// `B t` is added into the linear's output in the output's dtype.
///
/// Why a branch and not a merge (h3-rs, `docs/runs/2026-11-15-runpod-6000s-longlive-plug`
/// of that repository): a merge keeps only what survives the device weight's
/// rounding. LongLive-Plug's |ΔW| / |W| ≈ 2·10⁻⁴ kept about a third of the
/// adapter in bf16 and a tenth in MXFP8, and the MXFP8 clips turned stylised;
/// the branch keeps `B·A` to ~2·10⁻³ of Δ in bf16 factors.
#[derive(Debug, Clone, PartialEq)]
pub struct LowRankBranch {
    /// `[rank, inn]`, each value rounded to bfloat16.
    pub a: Vec<f32>,
    /// `[out, rank]`, the scale folded in, each value rounded to bfloat16.
    pub b: Vec<f32>,
    pub rank: usize,
    pub inn: usize,
    pub out: usize,
}

impl LowRankBranch {
    /// A branch from one pair: `A [rank, inn]`, `B [out, rank]`, at
    /// `multiplier` (`scale * alpha / rank`, [`lora_multiplier`]), the
    /// factors rounded to bfloat16 as the device holds them.
    pub fn new(
        a: &[f32],
        b: &[f32],
        out: usize,
        inn: usize,
        multiplier: f32,
    ) -> Result<Self, String> {
        if out == 0 || inn == 0 || b.is_empty() || !b.len().is_multiple_of(out) {
            return Err(format!(
                "lora branch: B len {} for out {out}, in {inn}",
                b.len()
            ));
        }
        let rank = b.len() / out;
        if a.len() != rank * inn {
            return Err(format!(
                "lora branch: A len {} != rank {rank} * in {inn}",
                a.len()
            ));
        }
        if !multiplier.is_finite() {
            return Err("lora branch: multiplier must be finite".into());
        }
        Ok(Self {
            a: a.iter().map(|&v| bf16_round(v)).collect(),
            b: b.iter().map(|&v| bf16_round(multiplier * v)).collect(),
            rank,
            inn,
            out,
        })
    }

    /// One block-diagonal branch over a fused (row-stacked) linear whose
    /// sections each have `rows` output rows and, for some, their own pair:
    /// `A` is the pairs' `A`s stacked along the rank axis
    /// (`[Σ rank, inn]`), `B` is `[Σ rows, Σ rank]` with each section's `B`
    /// in its own row range and column block and zeros elsewhere, so
    /// `B (A x)` is each section's own `B_i (A_i x)` in its rows. `None`
    /// when no section has a pair.
    pub fn stack(
        sections: &[(usize, Option<&LowRankBranch>)],
        inn: usize,
    ) -> Result<Option<Self>, String> {
        let out: usize = sections.iter().map(|(rows, _)| rows).sum();
        let rank: usize = sections.iter().filter_map(|(_, p)| p.map(|p| p.rank)).sum();
        if rank == 0 {
            return Ok(None);
        }
        for (i, (rows, p)) in sections.iter().enumerate() {
            if let Some(p) = p {
                if p.out != *rows || p.inn != inn {
                    return Err(format!(
                        "lora branch stack: section {i} pair is {}x{} (rank {}), section {rows}x{inn}",
                        p.out, p.inn, p.rank
                    ));
                }
            }
        }
        let mut a = Vec::with_capacity(rank * inn);
        let mut b = vec![0.0f32; out * rank];
        let (mut row0, mut col0) = (0usize, 0usize);
        for (rows, p) in sections {
            if let Some(p) = p {
                a.extend_from_slice(&p.a);
                for o in 0..p.out {
                    let dst = &mut b[(row0 + o) * rank + col0..(row0 + o) * rank + col0 + p.rank];
                    dst.copy_from_slice(&p.b[o * p.rank..(o + 1) * p.rank]);
                }
                col0 += p.rank;
            }
            row0 += rows;
        }
        Ok(Some(Self {
            a,
            b,
            rank,
            inn,
            out,
        }))
    }

    /// Bytes of the factors as the device holds them (bfloat16).
    pub fn held_bytes(&self) -> u64 {
        2 * (self.a.len() + self.b.len()) as u64
    }

    /// `B (A x)` for `x [m, inn]` (row-major), as the device computes it:
    /// `t = A x` accumulated in f32 and rounded to bfloat16, then `B t`
    /// accumulated in f32. The result `[m, out]` is what the caller adds into
    /// the linear's output in the output's dtype.
    pub fn delta(&self, x: &[f32], m: usize) -> Result<Vec<f32>, String> {
        if x.len() != m * self.inn {
            return Err(format!(
                "lora branch: x len {} != {m} x {}",
                x.len(),
                self.inn
            ));
        }
        let (rank, inn, out) = (self.rank, self.inn, self.out);
        let mut d = vec![0.0f32; m * out];
        d.par_chunks_mut(out)
            .zip(x.par_chunks(inn))
            .for_each(|(drow, xrow)| {
                let t: Vec<f32> = (0..rank)
                    .map(|r| {
                        let arow = &self.a[r * inn..(r + 1) * inn];
                        bf16_round(arow.iter().zip(xrow).map(|(a, x)| a * x).sum::<f32>())
                    })
                    .collect();
                for (o, dv) in drow.iter_mut().enumerate() {
                    let brow = &self.b[o * rank..(o + 1) * rank];
                    *dv = brow.iter().zip(&t).map(|(b, t)| b * t).sum::<f32>();
                }
            });
        Ok(d)
    }

    /// `out += delta(x)` for an `[m, out]` f32 output.
    pub fn add_into(&self, out: &mut [f32], x: &[f32], m: usize) -> Result<(), String> {
        let d = self.delta(x, m)?;
        if out.len() != d.len() {
            return Err(format!(
                "lora branch: output len {} != {m} x {}",
                out.len(),
                self.out
            ));
        }
        for (o, dv) in out.iter_mut().zip(&d) {
            *o += dv;
        }
        Ok(())
    }
}

/// Round to the nearest bfloat16 (ties to even).
pub fn bf16_round(x: f32) -> f32 {
    crate::ltx2::schedule::bf16_round(x)
}

/// `scale * alpha / rank`. Hybrid adapters use `alpha = rank`, so the product is `scale`.
pub fn lora_multiplier(
    format: LoraFormat,
    rank: usize,
    alpha: u32,
    scale: f32,
) -> Result<f32, String> {
    if rank == 0 {
        return Err("lora rank must be at least 1".into());
    }
    if alpha < 1 {
        return Err("LoRA alpha must be at least 1".into());
    }
    if !scale.is_finite() || scale < 0.0 {
        return Err("LoRA scale must be finite and non-negative".into());
    }
    let applied = match format {
        LoraFormat::FastvideoV2 | LoraFormat::Comfy => rank as f32,
        LoraFormat::Peft => alpha as f32,
    };
    Ok(scale * applied / rank as f32)
}

/// Classify adapter keys the way `lora.py:_payload` does.
pub fn plan_from_keys(
    keys: &[String],
    metadata: &HashMap<String, String>,
    path: &str,
) -> Result<LoraPlan, String> {
    let format = match metadata.get("format").map(String::as_str) {
        Some("fastvideo-lora-v2") => LoraFormat::FastvideoV2,
        _ => LoraFormat::Peft,
    };
    let hybrid = format == LoraFormat::FastvideoV2;
    let mut a_keys: HashMap<String, String> = HashMap::new();
    let mut b_keys: HashMap<String, String> = HashMap::new();
    let mut diffs: HashMap<String, String> = HashMap::new();
    let mut replacements: HashMap<String, String> = HashMap::new();
    let mut unsupported = Vec::new();

    for key in keys {
        let mut matched = false;
        for (suffix, side) in LORA_SUFFIXES {
            if let Some(stem) = key.strip_suffix(suffix) {
                let module = stem
                    .strip_prefix("diffusion_model.")
                    .or_else(|| stem.strip_prefix("transformer."))
                    .unwrap_or(stem);
                match side {
                    Side::A => a_keys.insert(module.to_string(), key.clone()),
                    Side::B => b_keys.insert(module.to_string(), key.clone()),
                };
                matched = true;
                break;
            }
        }
        if matched {
            continue;
        }
        if hybrid {
            if let Some(stem) = key.strip_suffix(".diff_b") {
                let module = stem
                    .strip_prefix("diffusion_model.")
                    .or_else(|| stem.strip_prefix("transformer."))
                    .unwrap_or(stem);
                diffs.insert(format!("{module}.bias"), key.clone());
                continue;
            }
            if let Some(stem) = key.strip_suffix(".diff") {
                let module = stem
                    .strip_prefix("diffusion_model.")
                    .or_else(|| stem.strip_prefix("transformer."))
                    .unwrap_or(stem);
                diffs.insert(format!("{module}.weight"), key.clone());
                continue;
            }
        }
        if key.ends_with(".set_weight") {
            if !hybrid {
                return Err(format!(
                    "{path} contains replacement tensors; PEFT adapters cannot use .set_weight"
                ));
            }
            let stem = key
                .strip_suffix(".set_weight")
                .expect("suffix")
                .strip_prefix("diffusion_model.")
                .unwrap_or(key.strip_suffix(".set_weight").expect("suffix"));
            let param = if stem.ends_with(".weight") || stem.ends_with(".bias") {
                stem.to_string()
            } else {
                format!("{stem}.weight")
            };
            replacements.insert(param, key.clone());
        } else {
            unsupported.push(key.clone());
        }
    }
    if !unsupported.is_empty() {
        return Err(format!(
            "{path} contains unsupported adapter keys: {:?}",
            &unsupported[..unsupported.len().min(3)]
        ));
    }
    if a_keys.is_empty() && replacements.is_empty() {
        return Err(format!("No LoRA A tensors found in {path}"));
    }
    let missing_a: Vec<_> = b_keys
        .keys()
        .filter(|k| !a_keys.contains_key(*k))
        .cloned()
        .collect();
    let missing_b: Vec<_> = a_keys
        .keys()
        .filter(|k| !b_keys.contains_key(*k))
        .cloned()
        .collect();
    if !missing_a.is_empty() || !missing_b.is_empty() {
        return Err(format!(
            "Unpaired LoRA tensors: missing A={:?}, missing B={:?}",
            &missing_a[..missing_a.len().min(3)],
            &missing_b[..missing_b.len().min(3)]
        ));
    }
    if !hybrid {
        let bad: Vec<_> = a_keys
            .keys()
            .filter(|name| !LORA_TARGET_SUFFIXES.iter().any(|s| name.ends_with(s)))
            .cloned()
            .collect();
        if !bad.is_empty() {
            return Err(format!("Unsupported LoRA target module: {}", bad[0]));
        }
    }
    if hybrid {
        let pairs = a_keys.len();
        let expect_low = meta_usize(metadata, "low_rank_tensors").unwrap_or(pairs * 2);
        let expect_diffs = meta_usize(metadata, "diff_tensors").unwrap_or(diffs.len());
        let expect_repl = meta_usize(metadata, "set_weight_tensors").unwrap_or(replacements.len());
        if expect_low != pairs * 2
            || expect_diffs != diffs.len()
            || expect_repl != replacements.len()
        {
            return Err(format!(
                "FastVideo adapter metadata/payload mismatch: low_rank={expect_low}/{}, diffs={expect_diffs}/{}, set_weight={expect_repl}/{}",
                pairs * 2,
                diffs.len(),
                replacements.len()
            ));
        }
    }
    let mut modules: Vec<_> = a_keys.keys().cloned().collect();
    modules.sort();
    let pairs = modules
        .into_iter()
        .map(|name| {
            let a = a_keys.remove(&name).expect("a key");
            let b = b_keys.remove(&name).expect("b key");
            (name, a, b)
        })
        .collect();
    let mut diff_names: Vec<_> = diffs.keys().cloned().collect();
    diff_names.sort();
    let diffs = diff_names
        .into_iter()
        .map(|name| {
            let key = diffs.remove(&name).expect("diff key");
            (name, key)
        })
        .collect();
    let mut repl_names: Vec<_> = replacements.keys().cloned().collect();
    repl_names.sort();
    let replacements = repl_names
        .into_iter()
        .map(|name| {
            let key = replacements.remove(&name).expect("replacement key");
            (name, key)
        })
        .collect();
    Ok(LoraPlan {
        format,
        pairs,
        diffs,
        replacements,
        metadata_rank: if hybrid {
            meta_usize(metadata, "rank")
        } else {
            None
        },
    })
}

fn meta_usize(metadata: &HashMap<String, String>, key: &str) -> Option<usize> {
    metadata.get(key)?.parse().ok()
}

/// Where a Sol-H3 task looks for its adapter, and the PEFT alpha that task uses.
/// Hybrid FastVideo files ignore `alpha` (`lora_multiplier`).
#[derive(Debug, Clone, Copy)]
pub struct SolH3AdapterSpec {
    pub alpha: u32,
    pub scale: f32,
    pub relative_paths: &'static [&'static str],
}

impl SolH3AdapterSpec {
    /// T2V and first-frame I2V: FastH3 4-step dense-datafree LoRA, alpha 64.
    pub fn t2v_i2v() -> Self {
        Self {
            alpha: 64,
            scale: 1.0,
            relative_paths: &[
                "adapter/dense-datafree/adapter_model.safetensors",
                "dense-datafree/adapter_model.safetensors",
                "FastH3-4-step-Preview-v1-LoRA/dense-datafree/adapter_model.safetensors",
            ],
        }
    }

    /// Ref2VA: lightx2v turbo adapter, alpha 8.
    pub fn ref2va() -> Self {
        Self {
            alpha: 8,
            scale: 1.0,
            relative_paths: &[
                "minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors",
                "Minimax-h3-Turbo/minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors",
            ],
        }
    }

    /// `explicit`, then each relative path under `root` and under `root`'s parent
    /// (the Sol-H3 `checkpoints/` layout puts the adapter beside `MiniMax-H3/`).
    pub fn resolve(&self, root: &Path, explicit: Option<&Path>) -> Result<PathBuf, String> {
        if let Some(path) = explicit {
            if path.is_file() {
                return Ok(path.to_path_buf());
            }
            return Err(format!(
                "LoRA checkpoint does not exist: {}",
                path.display()
            ));
        }
        let mut tried = Vec::new();
        let parents = [Some(root), root.parent()];
        for base in parents.into_iter().flatten() {
            for rel in self.relative_paths {
                let path = base.join(rel);
                if path.is_file() {
                    return Ok(path);
                }
                tried.push(path.display().to_string());
            }
        }
        Err(format!(
            "Sol-H3 adapter not found (alpha {}). Looked for: {}",
            self.alpha,
            tried.join(", ")
        ))
    }
}

/// FastH3 Preview v1 LoRA variant behind the `4step-vsa` / `4step-dense`
/// recipes. FastVideo's `run_fasth3_lora_preview_{vsa,dense}_datafree.sh`
/// load `MiniMaxAI/MiniMax-H3` plus one adapter from
/// `FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA` at
/// `FASTH3_LORA_STRENGTH` (default 1.0). Both adapters are
/// `fastvideo-lora-v2` (rank 64, `W += strength * B @ A`, `.diff` and
/// `.set_weight` scaled by the same strength). Only the VSA adapter carries
/// the 50 `to_gate_compress` replacements, and it must run VSA-H3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastH3PreviewVariant {
    /// `vsa-datafree`: VSA-H3, sparsity 0.9, tile 64.
    Vsa,
    /// `dense-datafree`: dense attention, no gate.
    Dense,
}

/// Environment override of the adapter strength, as in FastVideo's launchers.
pub const FASTH3_LORA_STRENGTH_ENV: &str = "FASTH3_LORA_STRENGTH";

impl FastH3PreviewVariant {
    /// The variant a recipe name selects, if it is a FastH3 Preview recipe.
    pub fn from_recipe(name: &str) -> Option<Self> {
        match name {
            "4step-vsa" | "preview-vsa" | "fasth3-4step-vsa" => Some(Self::Vsa),
            "4step-dense" | "preview-dense" | "fasth3-4step-dense" => Some(Self::Dense),
            _ => None,
        }
    }

    /// Adapter directory inside the LoRA repository.
    pub fn subdir(self) -> &'static str {
        match self {
            Self::Vsa => "vsa-datafree",
            Self::Dense => "dense-datafree",
        }
    }

    /// Where the adapter is searched: under the base root and beside it
    /// (`$W/h3-base` + `$W/FastH3-4-step-Preview-v1-LoRA/<variant>/`). Never
    /// falls back to the other variant. `alpha` is unused (hybrid format).
    pub fn adapter_spec(self, scale: f32) -> SolH3AdapterSpec {
        let relative_paths: &'static [&'static str] = match self {
            Self::Vsa => &[
                "FastH3-4-step-Preview-v1-LoRA/vsa-datafree/adapter_model.safetensors",
                "vsa-datafree/adapter_model.safetensors",
                "adapter/vsa-datafree/adapter_model.safetensors",
            ],
            Self::Dense => &[
                "FastH3-4-step-Preview-v1-LoRA/dense-datafree/adapter_model.safetensors",
                "dense-datafree/adapter_model.safetensors",
                "adapter/dense-datafree/adapter_model.safetensors",
            ],
        };
        SolH3AdapterSpec {
            alpha: 64,
            scale,
            relative_paths,
        }
    }

    /// FastVideo refuses a gate-carrying adapter without VSA; a VSA recipe
    /// without the gate would run VSA with a zero-initialized gate.
    /// `replacements` are the adapter's `.set_weight` parameter names.
    pub fn check_adapter(self, replacements: &[String]) -> Result<(), String> {
        let gates = replacements
            .iter()
            .filter(|p| p.contains("to_gate_compress"))
            .count();
        match self {
            Self::Vsa if gates == 0 => Err(format!(
                "recipe 4step-vsa needs the {} adapter (it supplies to_gate_compress); this adapter has no gate",
                self.subdir()
            )),
            Self::Dense if gates > 0 => Err(format!(
                "recipe 4step-dense needs the {} adapter; this adapter supplies {gates} to_gate_compress tensors and must run VSA (use 4step-vsa)",
                self.subdir()
            )),
            _ => Ok(()),
        }
    }
}

/// `FASTH3_LORA_STRENGTH` (unset or empty: 1.0). Must be finite and non-negative.
pub fn preview_lora_strength(env: Option<&str>) -> Result<f32, String> {
    let Some(raw) = env.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(1.0);
    };
    let s: f32 = raw
        .parse()
        .map_err(|_| format!("{FASTH3_LORA_STRENGTH_ENV}={raw:?} is not a number"))?;
    if !s.is_finite() || s < 0.0 {
        return Err(format!(
            "{FASTH3_LORA_STRENGTH_ENV}={raw:?} must be finite and non-negative"
        ));
    }
    Ok(s)
}

/// The Preview adapters are deltas against the undistilled MiniMax-H3
/// transformer. A distilled export (FastH3 8-Step-V2 or a full Preview
/// checkpoint) carries `to_gate_compress` in its transformer and/or a
/// `fastvideo_inference.json`; fusing an adapter onto it double-applies
/// the distillation.
pub fn check_preview_base(
    transformer_has_gate: bool,
    has_inference_json: bool,
) -> Result<(), String> {
    if transformer_has_gate || has_inference_json {
        let why = match (transformer_has_gate, has_inference_json) {
            (true, true) => {
                "its transformer has to_gate_compress and it ships fastvideo_inference.json"
            }
            (true, false) => "its transformer has to_gate_compress",
            _ => "it ships fastvideo_inference.json",
        };
        return Err(format!(
            "FastH3 Preview recipes (4step-vsa / 4step-dense) fuse a LoRA onto the base MiniMax-H3 transformer; these weights are a distilled FastH3 export ({why}). Pass --weights <MiniMax-H3 base> (e.g. $W/h3-base)"
        ));
    }
    Ok(())
}

/// Recipe names that select the Sol-H3 contract.
pub fn is_sol_h3_recipe(name: &str) -> bool {
    matches!(
        name,
        "sol-h3"
            | "sol_h3"
            | "sol-h3-t2v"
            | "sol-h3-i2v"
            | "sol-h3-ref2va"
            | "sol_h3_ref2va"
            | "sol-h3-spark"
            | "sol_h3_spark"
    )
}

/// Names that load `transformer_ref/` and the turbo adapter.
pub fn sol_h3_forces_ref2va(name: &str) -> bool {
    matches!(name, "sol-h3-ref2va" | "sol_h3_ref2va")
}

/// Spark draft geometry (`672×384×124`) on the existing Sol-H3 recipe.
pub fn is_sol_h3_spark_recipe(name: &str) -> bool {
    matches!(name, "sol-h3-spark" | "sol_h3_spark")
}

/// Official 49-forward RTX 5090 cell. Does not fuse the 4-step adapter.
pub fn is_sol_h3_rtx_recipe(name: &str) -> bool {
    matches!(name, "sol-h3-rtx" | "sol_h3_rtx")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regen_lora_keys_plan_to_312_base_modules() {
        // The released file: `transformer.<module>.lora_{A,B}.weight`, rank
        // 576 on 50 blocks + 2 token-refiner blocks, 6 linears each
        // (safetensors header, Efficient-Large-Model/Open-H3-Regenerate-2K
        // @ 50c09cf1). The `transformer.` prefix strips to base modules.
        let mut keys = Vec::new();
        for (stack, blocks) in [
            ("transformer_blocks", 50),
            ("token_refiner.refiner_blocks", 2),
        ] {
            for b in 0..blocks {
                for m in [
                    "attn.to_q",
                    "attn.to_k",
                    "attn.to_v",
                    "attn.to_out.0",
                    "ff.net.0.proj",
                    "ff.net.2",
                ] {
                    keys.push(format!("transformer.{stack}.{b}.{m}.lora_A.weight"));
                    keys.push(format!("transformer.{stack}.{b}.{m}.lora_B.weight"));
                }
            }
        }
        let meta = HashMap::from([("format".to_string(), "lora".to_string())]);
        let plan = plan_from_keys(&keys, &meta, "regen").unwrap();
        assert_eq!(plan.pairs.len(), super::super::regen::REGEN_LORA_MODULES);
        assert!(plan
            .pairs
            .iter()
            .all(|(m, _, _)| !m.starts_with("transformer.")));
        assert!(plan.diffs.is_empty() && plan.replacements.is_empty());
        // alpha == rank, strengths folded: the multiplier is the strength.
        assert_eq!(lora_multiplier(plan.format, 576, 576, 1.0).unwrap(), 1.0);
    }

    #[test]
    fn spark_is_a_sol_h3_recipe() {
        assert!(is_sol_h3_recipe("sol-h3-spark"));
        assert!(is_sol_h3_spark_recipe("sol-h3-spark"));
        assert!(!is_sol_h3_spark_recipe("sol-h3"));
        assert!(!sol_h3_forces_ref2va("sol-h3-spark"));
        assert!(is_sol_h3_rtx_recipe("sol-h3-rtx"));
        assert!(!is_sol_h3_rtx_recipe("sol-h3"));
        assert!(!is_sol_h3_recipe("sol-h3-rtx"));
    }

    #[test]
    fn preview_recipes_select_their_own_adapter() {
        use FastH3PreviewVariant::*;
        for (name, v) in [
            ("4step-vsa", Vsa),
            ("preview-vsa", Vsa),
            ("fasth3-4step-vsa", Vsa),
            ("4step-dense", Dense),
            ("preview-dense", Dense),
            ("fasth3-4step-dense", Dense),
        ] {
            assert_eq!(FastH3PreviewVariant::from_recipe(name), Some(v), "{name}");
        }
        for name in ["8step", "sol-h3", "sol-h3-spark", "sol-h3-rtx"] {
            assert_eq!(FastH3PreviewVariant::from_recipe(name), None, "{name}");
        }
        let vsa = Vsa.adapter_spec(1.0);
        assert!(vsa
            .relative_paths
            .iter()
            .all(|p| p.contains("vsa-datafree")));
        assert_eq!(
            vsa.relative_paths[0],
            "FastH3-4-step-Preview-v1-LoRA/vsa-datafree/adapter_model.safetensors"
        );
        let dense = Dense.adapter_spec(1.0);
        assert!(dense
            .relative_paths
            .iter()
            .all(|p| p.contains("dense-datafree")));
        assert_eq!(vsa.scale, 1.0);
    }

    #[test]
    fn preview_adapter_is_found_beside_base_and_never_swapped() {
        let tmp = std::env::temp_dir().join(format!("fv-preview-{}", std::process::id()));
        let base = tmp.join("h3-base");
        std::fs::create_dir_all(&base).unwrap();
        let dense = tmp.join("FastH3-4-step-Preview-v1-LoRA/dense-datafree");
        std::fs::create_dir_all(&dense).unwrap();
        std::fs::write(dense.join("adapter_model.safetensors"), b"x").unwrap();
        let found = FastH3PreviewVariant::Dense
            .adapter_spec(1.0)
            .resolve(&base, None)
            .unwrap();
        assert_eq!(found, dense.join("adapter_model.safetensors"));
        // Only dense present: the VSA recipe refuses instead of falling back.
        let err = FastH3PreviewVariant::Vsa
            .adapter_spec(1.0)
            .resolve(&base, None)
            .unwrap_err();
        assert!(err.contains("vsa-datafree"), "{err}");
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn preview_adapter_gate_must_match_attention() {
        let gates: Vec<String> = (0..50)
            .map(|i| format!("transformer_blocks.{i}.attn.to_gate_compress.weight"))
            .collect();
        assert!(FastH3PreviewVariant::Vsa.check_adapter(&gates).is_ok());
        assert!(FastH3PreviewVariant::Dense.check_adapter(&[]).is_ok());
        assert!(FastH3PreviewVariant::Vsa.check_adapter(&[]).is_err());
        let err = FastH3PreviewVariant::Dense
            .check_adapter(&gates)
            .unwrap_err();
        assert!(err.contains("must run VSA"), "{err}");
    }

    #[test]
    fn preview_refuses_distilled_transformer() {
        assert!(check_preview_base(false, false).is_ok());
        // FastH3 8-Step-V2: 50 gate tensors in transformer/.
        assert!(check_preview_base(true, false)
            .unwrap_err()
            .contains("h3-base"));
        assert!(check_preview_base(false, true).is_err());
    }

    #[test]
    fn preview_strength_env() {
        assert_eq!(preview_lora_strength(None).unwrap(), 1.0);
        assert_eq!(preview_lora_strength(Some("")).unwrap(), 1.0);
        assert_eq!(preview_lora_strength(Some("0.5")).unwrap(), 0.5);
        assert!(preview_lora_strength(Some("nan")).is_err());
        assert!(preview_lora_strength(Some("-1")).is_err());
        assert!(preview_lora_strength(Some("x")).is_err());
    }

    #[test]
    fn peft_multiplier_uses_alpha() {
        assert_eq!(lora_multiplier(LoraFormat::Peft, 16, 64, 1.0).unwrap(), 4.0);
        assert_eq!(lora_multiplier(LoraFormat::Peft, 32, 8, 1.0).unwrap(), 0.25);
        assert_eq!(
            lora_multiplier(LoraFormat::FastvideoV2, 16, 64, 1.0).unwrap(),
            1.0
        );
        assert_eq!(
            lora_multiplier(LoraFormat::Comfy, 64, 1, 1.25).unwrap(),
            1.25
        );
        assert_eq!(
            lora_multiplier(LoraFormat::Comfy, 16, 1, 1.25).unwrap(),
            1.25
        );
    }

    #[test]
    fn low_rank_update_is_b_at_a() {
        // out=2, in=3, rank=1. B = [2, 1] = [2, 3], A = [1, 3] = [1, 0, -1]
        // delta row0 = 2 * A, row1 = 3 * A, multiplier 1.
        let mut w = vec![0.0; 6];
        add_low_rank(&mut w, 2, 3, &[2.0, 3.0], &[1.0, 0.0, -1.0], 1.0).unwrap();
        assert_eq!(w, vec![2.0, 0.0, -2.0, 3.0, 0.0, -3.0]);
    }

    #[test]
    fn hybrid_plan_accepts_replacements_and_counts() {
        let keys = vec![
            "blocks.0.attn.to_q.lora_A.weight".into(),
            "blocks.0.attn.to_q.lora_B.weight".into(),
            "blocks.0.attn.to_q.diff".into(),
            "blocks.0.attn.to_q.set_weight".into(),
        ];
        let mut meta = HashMap::new();
        meta.insert("format".into(), "fastvideo-lora-v2".into());
        let plan = plan_from_keys(&keys, &meta, "adapter.safetensors").unwrap();
        assert_eq!(plan.pairs.len(), 1);
        assert_eq!(plan.diffs.len(), 1);
        assert_eq!(plan.replacements.len(), 1);
        assert_eq!(plan.replacements[0].0, "blocks.0.attn.to_q.weight");
    }

    #[test]
    fn hybrid_plan_fifty_gates_without_lora_pairs() {
        let keys: Vec<String> = (0..50)
            .map(|i| format!("transformer_blocks.{i}.attn.to_gate_compress.weight.set_weight"))
            .collect();
        let mut meta = HashMap::new();
        meta.insert("format".into(), "fastvideo-lora-v2".into());
        meta.insert("set_weight_tensors".into(), "50".into());
        meta.insert("low_rank_tensors".into(), "0".into());
        let plan = plan_from_keys(&keys, &meta, "vsa-datafree/adapter_model.safetensors").unwrap();
        assert_eq!(plan.pairs.len(), 0);
        assert_eq!(plan.replacements.len(), 50);
        assert!(plan
            .replacements
            .iter()
            .all(|(p, _)| p.ends_with("to_gate_compress.weight")));
    }

    #[test]
    fn peft_plan_rejects_set_weight() {
        let keys = vec![
            "transformer_blocks.0.attn.to_q.lora_A.default.weight".into(),
            "transformer_blocks.0.attn.to_q.lora_B.default.weight".into(),
            "transformer_blocks.0.attn.to_q.set_weight".into(),
        ];
        let err = plan_from_keys(&keys, &HashMap::new(), "peft.safetensors").unwrap_err();
        assert!(
            err.contains("set_weight") || err.contains("replacement"),
            "{err}"
        );
    }

    #[test]
    fn peft_plan_pairs_and_rejects_unknown_modules() {
        let keys = vec![
            "transformer_blocks.0.attn.to_q.lora_A.default.weight".into(),
            "transformer_blocks.0.attn.to_q.lora_B.default.weight".into(),
            "diffusion_model.transformer_blocks.0.ff.net.2.lora_A.weight".into(),
            "diffusion_model.transformer_blocks.0.ff.net.2.lora_B.weight".into(),
        ];
        let plan = plan_from_keys(&keys, &HashMap::new(), "a.safetensors").unwrap();
        assert_eq!(plan.format, LoraFormat::Peft);
        assert_eq!(plan.pairs.len(), 2);
        assert_eq!(plan.pairs[0].0, "transformer_blocks.0.attn.to_q");
        assert_eq!(plan.pairs[1].0, "transformer_blocks.0.ff.net.2");

        let bad = vec![
            "proj_in.lora_A.weight".into(),
            "proj_in.lora_B.weight".into(),
        ];
        assert!(plan_from_keys(&bad, &HashMap::new(), "a").is_err());
    }

    #[test]
    fn diff_accumulates_in_place() {
        let mut w = vec![1.0, 2.0];
        add_diff(&mut w, &[0.5, -0.25], 2.0).unwrap();
        assert_eq!(w, vec![2.0, 1.5]);
    }

    #[test]
    fn weights_manifest_lists_fastwan21() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../scripts/gpu/weights-manifest.tsv");
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("fastwan21-1.3b\tFastVideo/FastWan2.1-T2V-1.3B-Diffusers"));
    }

    fn ramp(n: usize, seed: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 + seed) * 0.37).sin() * 0.5)
            .collect()
    }

    fn matmul_wt(x: &[f32], w: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                y[i * n + j] = (0..k).map(|t| x[i * k + t] * w[j * k + t]).sum();
            }
        }
        y
    }

    /// `W x + B (A x)` from the branch equals `(W + s B A) x` from the merge,
    /// up to the branch's bfloat16 roundings of the factors and of `A x`.
    #[test]
    fn branch_delta_matches_the_merged_weight() {
        let (out, inn, rank, m, s) = (5usize, 7usize, 2usize, 3usize, 0.75f32);
        let (a, b, w, x) = (
            ramp(rank * inn, 1.0),
            ramp(out * rank, 2.0),
            ramp(out * inn, 3.0),
            ramp(m * inn, 4.0),
        );
        let branch = LowRankBranch::new(&a, &b, out, inn, s).unwrap();
        assert_eq!((branch.rank, branch.inn, branch.out), (rank, inn, out));
        assert_eq!(branch.held_bytes(), 2 * (rank * inn + out * rank) as u64);
        // The scale is folded into B.
        assert!((branch.b[0] - bf16_round(s * b[0])).abs() < 1e-7);
        let mut merged = w.clone();
        add_low_rank(&mut merged, out, inn, &b, &a, s).unwrap();
        let want = matmul_wt(&x, &merged, m, inn, out);
        let mut got = matmul_wt(&x, &w, m, inn, out);
        branch.add_into(&mut got, &x, m).unwrap();
        let delta_scale = branch
            .delta(&x, m)
            .unwrap()
            .iter()
            .fold(0.0f32, |acc, v| acc.max(v.abs()));
        assert!(
            delta_scale > 0.05,
            "the adapter moves the output ({delta_scale})"
        );
        for (g, w) in got.iter().zip(&want) {
            // bf16 factors and a bf16 `A x`: ~2^-8 relative on the delta.
            assert!((g - w).abs() <= 1.5e-2 * delta_scale + 1e-6, "{g} vs {w}");
        }
        assert!(branch.delta(&x, m + 1).is_err());
        assert!(LowRankBranch::new(&a, &b[..out * rank - 1], out, inn, s).is_err());
        assert!(LowRankBranch::new(&a[..1], &b, out, inn, s).is_err());
    }

    /// The block-diagonal branch over a fused `[q; k; v]` stack equals the
    /// three per-section branches, and a section without a pair gets zeros.
    #[test]
    fn stacked_branch_equals_the_per_section_products() {
        let (rows, inn, m) = (4usize, 6usize, 3usize);
        let x = ramp(m * inn, 9.0);
        let q =
            LowRankBranch::new(&ramp(2 * inn, 1.0), &ramp(rows * 2, 2.0), rows, inn, 1.0).unwrap();
        let k =
            LowRankBranch::new(&ramp(3 * inn, 3.0), &ramp(rows * 3, 4.0), rows, inn, 0.5).unwrap();
        let v = LowRankBranch::new(&ramp(inn, 5.0), &ramp(rows, 6.0), rows, inn, 2.0).unwrap();
        // [q; k; v; gate], the gate without a pair.
        let stacked = LowRankBranch::stack(
            &[
                (rows, Some(&q)),
                (rows, Some(&k)),
                (rows, Some(&v)),
                (rows, None),
            ],
            inn,
        )
        .unwrap()
        .expect("a branch");
        assert_eq!((stacked.rank, stacked.inn, stacked.out), (6, inn, 4 * rows));
        assert_eq!(stacked.a.len(), 6 * inn);
        // B: each section's columns, zeros elsewhere.
        for o in 0..rows {
            assert_eq!(&stacked.b[o * 6..o * 6 + 2], &q.b[o * 2..o * 2 + 2]);
            assert!(stacked.b[o * 6 + 2..o * 6 + 6].iter().all(|&z| z == 0.0));
            let ko = rows + o;
            assert_eq!(&stacked.b[ko * 6 + 2..ko * 6 + 5], &k.b[o * 3..o * 3 + 3]);
            assert_eq!(stacked.b[ko * 6 + 5], 0.0);
            let vo = 2 * rows + o;
            assert!(stacked.b[vo * 6..vo * 6 + 5].iter().all(|&z| z == 0.0));
            assert_eq!(stacked.b[vo * 6 + 5], v.b[o]);
            let go = 3 * rows + o;
            assert!(stacked.b[go * 6..go * 6 + 6].iter().all(|&z| z == 0.0));
        }
        let got = stacked.delta(&x, m).unwrap();
        let (dq, dk, dv) = (
            q.delta(&x, m).unwrap(),
            k.delta(&x, m).unwrap(),
            v.delta(&x, m).unwrap(),
        );
        for i in 0..m {
            let row = &got[i * 4 * rows..(i + 1) * 4 * rows];
            assert_eq!(&row[..rows], &dq[i * rows..(i + 1) * rows]);
            assert_eq!(&row[rows..2 * rows], &dk[i * rows..(i + 1) * rows]);
            assert_eq!(&row[2 * rows..3 * rows], &dv[i * rows..(i + 1) * rows]);
            assert!(row[3 * rows..].iter().all(|&z| z == 0.0));
        }
        // No pair anywhere: no branch. A mismatched section: an error.
        assert_eq!(
            LowRankBranch::stack(&[(rows, None), (rows, None)], inn).unwrap(),
            None
        );
        assert!(LowRankBranch::stack(&[(rows + 1, Some(&q))], inn).is_err());
        assert!(LowRankBranch::stack(&[(rows, Some(&q))], inn + 1).is_err());
    }
}
