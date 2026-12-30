//! pi-H3 OrbitQuant W4A8 device-side surface (docs/ports/h3-pi-orbitquant-w4a8.md):
//! checkpoint inspection, the named refusals that keep the two 2-step recipes
//! from ever serving unverified weights, and the CPU W4A8 reference math.
//!
//! The checkpoint tensor layout is NOT documented in the fastvideo-ots
//! receipts: `quantized_modules.json`, `fused_layout.json` and
//! `quantization_config.json` exist in the bundle (sizes/digests in
//! [`fastvideo_models::h3::orbitquant`]) but their contents live on the
//! weights volume. So this module implements everything that does not need
//! that truth and refuses the rest by name:
//!
//! * safetensors header parsing + inventory validation (header bytes only,
//!   never the 11 GB payload), cross-checked against the documented file
//!   sizes;
//! * sidecar-JSON inspection that reports structure (top-level kind, keys,
//!   counts) without guessing semantics — the pilot's first read;
//! * [`inspect_tree`] (what is on disk, verified against the manifest) vs
//!   [`open_checkpoint`] / [`load_text_encoder`] (always a named
//!   `OrbitQuantLayoutUnknown` / `OrbitQuantTextEncoderLayoutUnknown` error
//!   until the layout schema is verified and implemented);
//! * a GPTQ-style packed-int4 + int8-activation CPU reference (both nibble
//!   orders, row-major nibble packing and GPTQ's i32-column packing,
//!   per-group scales and integer zero-points) with parity tests, plus the
//!   dequant-to-existing-GEMM correctness path through
//!   [`crate::rt::affine::AffineWeight`] (INT4, group 64). That path is
//!   correctness, not performance: the packed W4A8 CUDA kernel (the
//!   `orbitquant-packed-matmul` wheel's job in Python) does not exist here
//!   and selecting it is a named `OrbitQuantW4A8KernelUnavailable` error.
//!
//! INT8 attention: the tree already has SageAttention2-style INT8 `Q K^T` /
//! FP8 `P V` dense attention ([`crate::rt::attn_sage`], sm_89+, head dim
//! 128, recipe-scoped). Whether OrbitQuant's runtime uses INT8 attention at
//! all, and with what smoothing/scales, is undocumented; these recipes do
//! not enable it. [`attention_route`] records that decision explicitly
//! instead of inheriting a route by accident.
//!
//! No AGPL fastvideo-dwd code is copied or linked. If the runtime turns out
//! to need a DWD/pixel head, that head belongs in fastvideo-dwd.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use fastvideo_models::h3::orbitquant::{
    is_orbitquant_recipe, joint_schedule_unverified, required_files, tree_candidates,
    trunk_for_recipe, OrbitQuantTrunk, ORBITQUANT_LAYOUT_VERIFIED, ORBITQUANT_ROOT_ENV,
    ORBITQUANT_SCHEDULE_VERIFIED,
};

use super::pipeline::H3PipelineOptions;
use crate::rt::affine::AffineWeight;
use crate::rt::tensor::{Result, TensorError};

fn msg(s: impl Into<String>) -> TensorError {
    TensorError::Message(s.into())
}

/// The named layout refusal. Every load path for these recipes ends here
/// until the volume inspection verifies the schema; the message lists
/// exactly what is missing so a pilot can act on it without guessing.
pub fn layout_unknown(detail: &str) -> TensorError {
    msg(format!(
        "OrbitQuantLayoutUnknown: {detail}. The pi-H3 OrbitQuant W4A8 checkpoint tensor layout \
         is not documented in the fastvideo-ots receipts and is not implemented: inspect \
         quantized_modules.json, fused_layout.json and quantization_config.json in the \
         transformer_2step / transformer_ref_2step directories on the weights volume \
         (h3-pi-orbitquant-w4a8 tree), record the schema in docs/ports/h3-pi-orbitquant-w4a8.md, \
         then implement the mapping. Refusing to guess a layout or fall back to another \
         checkpoint."
    ))
}

/// The named schedule refusal, for callers that ask for a servable ladder.
pub fn schedule_unverified() -> TensorError {
    msg(
        "OrbitQuantScheduleUnverified: the 2-step sigma/timestep ladder, shifts and transition \
         (Euler vs fresh-noise) are not documented in the fastvideo-ots receipts; \
         joint_schedule_unverified() is a wired placeholder for shape/testing only and must \
         not serve. Verify against the runtime on the weights volume first.",
    )
}

/// Pipeline options for a trunk, with the explicit joint-schedule hook
/// ([`H3PipelineOptions::schedule`]) wired to the unverified 2-step ladder
/// and Ref2VA conditioning selected for the reference trunk (the existing
/// H3 reference path: `ref2va=true` loads the reference trunk and prepares
/// references through `fastvideo_models::h3::reference`). Loading these
/// options still refuses by name in the load plan; this constructor exists
/// so the surface is complete and testable, not so it can bypass the gate.
pub fn pipeline_options(trunk: OrbitQuantTrunk) -> Result<H3PipelineOptions> {
    Ok(H3PipelineOptions {
        recipe: Some(trunk.recipe().to_string()),
        ref2va: trunk.ref2va(),
        dense: true,
        schedule: Some(joint_schedule_unverified().map_err(msg)?),
        ..H3PipelineOptions::default()
    })
}

/// Whether `recipe` must be refused at load (both OrbitQuant ids, while the
/// layout/schedule are unverified).
pub fn recipe_refused_at_load(recipe: Option<&str>) -> bool {
    recipe.is_some_and(is_orbitquant_recipe)
        && !(ORBITQUANT_LAYOUT_VERIFIED && ORBITQUANT_SCHEDULE_VERIFIED)
}

/// The load-plan gate: resolve the tree beside `root`, inspect what is
/// actually there, and refuse with the named error carrying that evidence.
/// Called before any contract/config resolution can mistake the bundle for
/// a bf16 snapshot. `explicit` is a caller-named tree root, if any.
pub fn refuse_load(root: &Path, recipe: &str, explicit: Option<&Path>) -> Result<()> {
    let Some(trunk) = trunk_for_recipe(recipe) else {
        return Ok(());
    };
    if ORBITQUANT_LAYOUT_VERIFIED && ORBITQUANT_SCHEDULE_VERIFIED {
        return Ok(());
    }
    let env_root = fastvideo_models::settings::env_var_os(ORBITQUANT_ROOT_ENV).map(PathBuf::from);
    let candidates = tree_candidates(root, env_root.as_deref(), explicit);
    for cand in &candidates {
        if cand.is_dir() {
            return Err(match inspect_tree(cand, trunk) {
                Ok(report) => layout_unknown(&format!(
                    "recipe {recipe}: tree {} matches the documented manifest ({}), but the \
                     tensor layout schema is unverified",
                    cand.display(),
                    report.summary()
                )),
                Err(e) => layout_unknown(&format!(
                    "recipe {recipe}: tree {} does not match the documented manifest: {e}",
                    cand.display()
                )),
            });
        }
    }
    Err(layout_unknown(&format!(
        "recipe {recipe}: no h3-pi-orbitquant-w4a8 tree found (looked in {}; set \
         {ORBITQUANT_ROOT_ENV} or stage the tree beside the base checkpoint)",
        candidates
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    )))
}

// ---- safetensors header inventory -------------------------------------------

/// One tensor of a safetensors header: dtype spelling verbatim (unknown
/// dtypes are recorded, not rejected), shape, and payload byte span
/// relative to the start of the payload (after the header).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: u64,
    pub end: u64,
}

impl TensorInfo {
    pub fn bytes(&self) -> u64 {
        self.end - self.start
    }
    pub fn numel(&self) -> Option<u64> {
        self.shape
            .iter()
            .try_fold(1u64, |a, &d| a.checked_mul(d as u64))
    }
}

/// Bytes per element for the dtypes a quantized checkpoint plausibly
/// carries; `None` for anything else (recorded, span unchecked).
pub fn dtype_bytes(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "F64" | "I64" | "U64" => 8,
        "F32" | "I32" | "U32" => 4,
        "F16" | "BF16" | "I16" | "U16" => 2,
        "F8_E4M3" | "F8_E4M3FN" | "F8_E5M2" | "I8" | "U8" | "BOOL" => 1,
        _ => return None,
    })
}

/// A parsed safetensors header: every tensor, the `__metadata__` map, and
/// the payload length the spans were validated against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsInventory {
    pub tensors: BTreeMap<String, TensorInfo>,
    pub metadata: BTreeMap<String, String>,
    pub header_bytes: u64,
    pub payload_bytes: u64,
}

impl SafetensorsInventory {
    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.values().map(TensorInfo::bytes).sum()
    }

    /// Payload bytes no tensor claims (alignment padding, or a red flag).
    pub fn gap_bytes(&self) -> u64 {
        self.payload_bytes.saturating_sub(self.total_tensor_bytes())
    }

    /// `(dtype, count, bytes)` rows, sorted by dtype.
    pub fn dtype_histogram(&self) -> Vec<(String, usize, u64)> {
        let mut map: BTreeMap<&str, (usize, u64)> = BTreeMap::new();
        for t in self.tensors.values() {
            let e = map.entry(t.dtype.as_str()).or_default();
            e.0 += 1;
            e.1 += t.bytes();
        }
        map.into_iter()
            .map(|(d, (n, b))| (d.to_string(), n, b))
            .collect()
    }

    /// `(last name component, count)` rows, most common first: the fastest
    /// read on a quantized layout (`qweight` / `scales` / `qzeros` / ...).
    pub fn suffix_histogram(&self, limit: usize) -> Vec<(String, usize)> {
        let mut map: BTreeMap<&str, usize> = BTreeMap::new();
        for name in self.tensors.keys() {
            let suffix = name.rsplit('.').next().unwrap_or(name.as_str());
            *map.entry(suffix).or_default() += 1;
        }
        let mut rows: Vec<(String, usize)> =
            map.into_iter().map(|(s, n)| (s.to_string(), n)).collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        rows.truncate(limit);
        rows
    }

    /// One-line evidence summary for logs and refusal messages.
    pub fn summary(&self) -> String {
        let dtypes = self
            .dtype_histogram()
            .iter()
            .map(|(d, n, b)| format!("{d} x{n} ({b} B)"))
            .collect::<Vec<_>>()
            .join(", ");
        let suffixes = self
            .suffix_histogram(8)
            .iter()
            .map(|(s, n)| format!("{s} x{n}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "{} tensors, {} payload bytes ({} unclaimed), dtypes [{dtypes}], suffixes [{suffixes}]",
            self.tensors.len(),
            self.payload_bytes,
            self.gap_bytes()
        )
    }
}

/// Parse and validate a safetensors header JSON against the payload length
/// (`file_len - 8 - header_len`). Pure: synthetic fixtures exercise it
/// without an 11 GB file. Rejects malformed JSON, missing fields, spans
/// outside the payload, overlapping spans, and shape/dtype/span size
/// disagreements for known dtypes.
pub fn parse_header_json(header: &[u8], payload_bytes: u64) -> Result<SafetensorsInventory> {
    let v: serde_json::Value = serde_json::from_slice(header)
        .map_err(|e| msg(format!("orbitquant safetensors header: {e}")))?;
    let obj = v
        .as_object()
        .ok_or_else(|| msg("orbitquant safetensors header: top level is not an object"))?;
    let mut tensors = BTreeMap::new();
    let mut metadata = BTreeMap::new();
    for (name, entry) in obj {
        if name == "__metadata__" {
            if let Some(m) = entry.as_object() {
                for (k, val) in m {
                    metadata.insert(
                        k.clone(),
                        val.as_str()
                            .map(str::to_string)
                            .unwrap_or_else(|| val.to_string()),
                    );
                }
            }
            continue;
        }
        let bad = |what: &str| msg(format!("orbitquant safetensors header: {name}: {what}"));
        let dtype = entry
            .get("dtype")
            .and_then(|d| d.as_str())
            .ok_or_else(|| bad("missing dtype"))?
            .to_string();
        let shape: Vec<usize> = entry
            .get("shape")
            .and_then(|s| s.as_array())
            .ok_or_else(|| bad("missing shape"))?
            .iter()
            .map(|d| {
                d.as_u64()
                    .and_then(|d| usize::try_from(d).ok())
                    .ok_or_else(|| bad("non-integer shape entry"))
            })
            .collect::<Result<_>>()?;
        let offsets = entry
            .get("data_offsets")
            .and_then(|o| o.as_array())
            .ok_or_else(|| bad("missing data_offsets"))?;
        if offsets.len() != 2 {
            return Err(bad("data_offsets must hold [start, end]"));
        }
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| bad("non-integer data_offsets"))?;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| bad("non-integer data_offsets"))?;
        if start > end || end > payload_bytes {
            return Err(bad(&format!(
                "span [{start}, {end}) outside payload of {payload_bytes} bytes"
            )));
        }
        let info = TensorInfo {
            dtype,
            shape,
            start,
            end,
        };
        if let (Some(per), Some(numel)) = (dtype_bytes(&info.dtype), info.numel()) {
            if numel.checked_mul(per) != Some(info.bytes()) {
                return Err(bad(&format!(
                    "{} {:?} is {} bytes by shape/dtype, span is {}",
                    info.dtype,
                    info.shape,
                    numel.saturating_mul(per),
                    info.bytes()
                )));
            }
        }
        tensors.insert(name.clone(), info);
    }
    // Overlapping spans mean the header cannot be trusted as a layout.
    let mut spans: Vec<(&String, u64, u64)> = tensors
        .iter()
        .map(|(n, t)| (n, t.start, t.end))
        .filter(|(_, s, e)| e > s)
        .collect();
    spans.sort_by_key(|(_, s, _)| *s);
    for w in spans.windows(2) {
        if w[1].1 < w[0].2 {
            return Err(msg(format!(
                "orbitquant safetensors header: tensors {} [{}, {}) and {} [{}, {}) overlap",
                w[0].0, w[0].1, w[0].2, w[1].0, w[1].1, w[1].2
            )));
        }
    }
    Ok(SafetensorsInventory {
        tensors,
        metadata,
        header_bytes: header.len() as u64,
        payload_bytes,
    })
}

/// Read only the header of a safetensors file (8-byte length + JSON) and
/// validate it against the file's real length. Never reads the payload.
pub fn read_inventory(path: &Path) -> Result<SafetensorsInventory> {
    let mut f = std::fs::File::open(path)
        .map_err(|e| msg(format!("orbitquant: {}: {e}", path.display())))?;
    let file_len = f
        .metadata()
        .map_err(|e| msg(format!("orbitquant: {}: {e}", path.display())))?
        .len();
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|e| msg(format!("orbitquant: {}: {e}", path.display())))?;
    let header_len = u64::from_le_bytes(len_buf);
    // A header naming tens of thousands of tensors is still far below this;
    // anything larger is not a safetensors header we should allocate for.
    if header_len > 256 * 1024 * 1024 || 8 + header_len > file_len {
        return Err(msg(format!(
            "orbitquant: {}: header length {header_len} does not fit file of {file_len} bytes",
            path.display()
        )));
    }
    let mut header = vec![0u8; header_len as usize];
    f.read_exact(&mut header)
        .map_err(|e| msg(format!("orbitquant: {}: {e}", path.display())))?;
    parse_header_json(&header, file_len - 8 - header_len)
        .map_err(|e| msg(format!("{}: {e}", path.display())))
}

// ---- sidecar JSON inspection -------------------------------------------------

/// Structure of one sidecar JSON, reported without interpreting it: the
/// pilot reads this first, then the file itself, then records the schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonInspection {
    pub rel: String,
    pub bytes: u64,
    /// `object` / `array` / `string` / `number` / `bool` / `null`.
    pub top_kind: &'static str,
    /// Sorted top-level keys (object) — empty otherwise.
    pub keys: Vec<String>,
    /// Top-level element count (array) or key count (object).
    pub len: usize,
    /// For an array of strings/objects: up to 4 sample entries, truncated.
    pub samples: Vec<String>,
}

impl JsonInspection {
    pub fn summary(&self) -> String {
        let keys = if self.keys.is_empty() {
            String::new()
        } else {
            format!(" keys=[{}]", self.keys.join(", "))
        };
        let samples = if self.samples.is_empty() {
            String::new()
        } else {
            format!(" samples=[{}]", self.samples.join(" | "))
        };
        format!(
            "{}: {} B, {} len={}{}{}",
            self.rel, self.bytes, self.top_kind, self.len, keys, samples
        )
    }
}

pub fn inspect_json(rel: &str, bytes: &[u8]) -> Result<JsonInspection> {
    let v: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|e| msg(format!("orbitquant: {rel}: invalid JSON: {e}")))?;
    let (top_kind, keys, len, samples) = match &v {
        serde_json::Value::Object(m) => {
            let mut keys: Vec<String> = m.keys().cloned().collect();
            keys.sort();
            ("object", keys, m.len(), Vec::new())
        }
        serde_json::Value::Array(a) => {
            let samples = a
                .iter()
                .take(4)
                .map(|x| {
                    let s = x.to_string();
                    if s.len() > 120 {
                        format!("{}...", &s[..120])
                    } else {
                        s
                    }
                })
                .collect();
            ("array", Vec::new(), a.len(), samples)
        }
        serde_json::Value::String(_) => ("string", Vec::new(), 1, Vec::new()),
        serde_json::Value::Number(_) => ("number", Vec::new(), 1, Vec::new()),
        serde_json::Value::Bool(_) => ("bool", Vec::new(), 1, Vec::new()),
        serde_json::Value::Null => ("null", Vec::new(), 0, Vec::new()),
    };
    Ok(JsonInspection {
        rel: rel.to_string(),
        bytes: bytes.len() as u64,
        top_kind,
        keys,
        len,
        samples,
    })
}

// ---- tree inspection vs checkpoint open --------------------------------------

/// What [`inspect_tree`] verified: every required file present at its
/// documented size, the three safetensors inventories, and the sidecar
/// JSON structures. This is evidence, not a loadable checkpoint.
#[derive(Debug, Clone)]
pub struct TreeReport {
    pub tree: PathBuf,
    pub trunk: OrbitQuantTrunk,
    pub transformer: SafetensorsInventory,
    pub text_encoder: SafetensorsInventory,
    pub vae_encoder: SafetensorsInventory,
    pub jsons: Vec<JsonInspection>,
}

impl TreeReport {
    pub fn summary(&self) -> String {
        format!(
            "transformer [{}]; text_encoder [{}]; vae_encoder [{}]; jsons [{}]",
            self.transformer.summary(),
            self.text_encoder.summary(),
            self.vae_encoder.summary(),
            self.jsons
                .iter()
                .map(JsonInspection::summary)
                .collect::<Vec<_>>()
                .join("; ")
        )
    }
}

/// Verify a tree against the documented manifest: required files, exact
/// byte sizes, parseable headers/JSON. Size drift is an error naming the
/// file and both sizes (a different revision is not this checkpoint).
pub fn inspect_tree(tree: &Path, trunk: OrbitQuantTrunk) -> Result<TreeReport> {
    let mut inventories: BTreeMap<&str, SafetensorsInventory> = BTreeMap::new();
    let mut jsons = Vec::new();
    for file in required_files(trunk) {
        let path = tree.join(file.rel);
        let meta = std::fs::metadata(&path).map_err(|e| {
            msg(format!(
                "orbitquant: missing {} in tree {}: {e}",
                file.rel,
                tree.display()
            ))
        })?;
        if meta.len() != file.bytes {
            return Err(msg(format!(
                "orbitquant: {} is {} bytes, documented {} bytes for revision {} \
                 (digest {}); a different revision is not this checkpoint",
                file.rel,
                meta.len(),
                file.bytes,
                fastvideo_models::h3::orbitquant::ORBITQUANT_REVISION,
                file.digest
            )));
        }
        if file.rel.ends_with(".safetensors") {
            inventories.insert(file.rel, read_inventory(&path)?);
        } else if file.rel.ends_with(".json") {
            let bytes = std::fs::read(&path)
                .map_err(|e| msg(format!("orbitquant: {}: {e}", path.display())))?;
            jsons.push(inspect_json(file.rel, &bytes)?);
        }
    }
    let take = |inventories: &mut BTreeMap<&str, SafetensorsInventory>, rel: &str| {
        inventories
            .remove(rel)
            .ok_or_else(|| msg(format!("orbitquant: no inventory for {rel}")))
    };
    let transformer_rel = match trunk {
        OrbitQuantTrunk::T2v => "transformer_2step/model.safetensors",
        OrbitQuantTrunk::Ref2va => "transformer_ref_2step/model.safetensors",
    };
    Ok(TreeReport {
        tree: tree.to_path_buf(),
        trunk,
        transformer: take(&mut inventories, transformer_rel)?,
        text_encoder: take(&mut inventories, "text_encoder/model.safetensors")?,
        vae_encoder: take(&mut inventories, "vae_encoder/model.safetensors")?,
        jsons,
    })
}

/// Open the transformer checkpoint for serving. Always the named refusal
/// today: inspection evidence is attached, but no tensor mapping is
/// guessed. When the schema is verified, this is where the real loader
/// lands and [`ORBITQUANT_LAYOUT_VERIFIED`] flips with it.
pub fn open_checkpoint(tree: &Path, trunk: OrbitQuantTrunk) -> Result<TreeReport> {
    let report = inspect_tree(tree, trunk)?;
    if ORBITQUANT_LAYOUT_VERIFIED {
        return Ok(report);
    }
    Err(layout_unknown(&format!(
        "tree {} matches the documented manifest ({}), but the quantized tensor mapping \
         (which tensors are W4A8-packed, group size, nibble order, scale/zero layout, fused \
         QKV/FFN row order, AdaLN/head precision) is unverified",
        tree.display(),
        report.summary()
    )))
}

/// The quantized Qwen3-VL text encoder surface: documented files/sizes and
/// header inventory via [`inspect_tree`]; loading refuses by name because
/// the tensor format (which linears are packed, `fused_linears.json`
/// semantics, vision tower precision, layer-50 tap equivalence) is
/// undocumented. The existing resident/streamed FP8/bf16 Qwen3-VL encoder
/// is NOT silently substituted: its conditioning numbers would differ from
/// the quantized encoder the checkpoint was distilled/served with.
pub fn load_text_encoder(tree: &Path, trunk: OrbitQuantTrunk) -> Result<TreeReport> {
    let report = inspect_tree(tree, trunk)?;
    Err(msg(format!(
        "OrbitQuantTextEncoderLayoutUnknown: text_encoder/model.safetensors in {} matches the \
         documented size ({}), but its quantized tensor format and fused_linears.json schema \
         are unverified; refusing to substitute the bf16/FP8 Qwen3-VL encoder silently. \
         Inspect the volume files and record the schema in docs/ports/h3-pi-orbitquant-w4a8.md.",
        tree.display(),
        report.text_encoder.summary()
    )))
}

// ---- W4A8 CPU reference -------------------------------------------------------

/// Which nibble of a packed byte holds the even column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NibbleOrder {
    LowFirst,
    HighFirst,
}

/// How int4 codes are packed. Both are real GPTQ-family layouts; which one
/// OrbitQuant uses is part of the unverified schema, so the reference takes
/// it as an explicit parameter rather than assuming.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackLayout {
    /// `[rows, cols/2]` bytes, two codes per byte along columns.
    RowMajorNibbles(NibbleOrder),
    /// GPTQ `qweight`: `[cols/8, rows]` i32 words (little-endian bytes),
    /// each packing 8 codes along the input dimension, low nibble first.
    GptqI32Columns,
}

/// A packed-int4 linear weight with per-group scales and optional integer
/// zero-points: `w[r, c] = scales[r, c/group] * (code[r, c] - zero[r, c/group])`,
/// zero defaulting to 8 (the symmetric int4 midpoint) when absent. This is
/// the reference semantics the parity tests pin; it is not yet a claim
/// about the checkpoint's own convention.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedInt4 {
    pub rows: usize,
    pub cols: usize,
    pub group_size: usize,
    pub layout: PackLayout,
    /// Packed codes in `layout` order.
    pub codes: Vec<u8>,
    /// `[rows, cols/group_size]` f32 scales, all finite and positive.
    pub scales: Vec<f32>,
    /// `[rows, cols/group_size]` integer zero-points in `[0, 15]`, or
    /// `None` for the symmetric midpoint 8.
    pub zeros: Option<Vec<i32>>,
}

impl PackedInt4 {
    pub fn groups(&self) -> usize {
        self.cols / self.group_size
    }

    fn expected_code_bytes(&self) -> usize {
        match self.layout {
            PackLayout::RowMajorNibbles(_) => self.rows * self.cols / 2,
            PackLayout::GptqI32Columns => (self.cols / 8) * self.rows * 4,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.rows == 0 || self.cols == 0 || self.group_size == 0 {
            return Err(msg("orbitquant w4a8: rows/cols/group_size must be nonzero"));
        }
        if !self.cols.is_multiple_of(self.group_size) || !self.cols.is_multiple_of(2) {
            return Err(msg(format!(
                "orbitquant w4a8: cols {} must be a multiple of group_size {} and of 2",
                self.cols, self.group_size
            )));
        }
        if matches!(self.layout, PackLayout::GptqI32Columns) && !self.cols.is_multiple_of(8) {
            return Err(msg(format!(
                "orbitquant w4a8: GPTQ i32 packing needs cols % 8 == 0, got {}",
                self.cols
            )));
        }
        if self.codes.len() != self.expected_code_bytes() {
            return Err(msg(format!(
                "orbitquant w4a8: {} packed code bytes for [{}, {}] {:?}, expected {}",
                self.codes.len(),
                self.rows,
                self.cols,
                self.layout,
                self.expected_code_bytes()
            )));
        }
        let groups = self.groups();
        if self.scales.len() != self.rows * groups {
            return Err(msg(format!(
                "orbitquant w4a8: {} scales for [{}, {} groups]",
                self.scales.len(),
                self.rows,
                groups
            )));
        }
        if self.scales.iter().any(|s| !s.is_finite() || *s <= 0.0) {
            return Err(msg("orbitquant w4a8: scales must be finite and positive"));
        }
        if let Some(zeros) = &self.zeros {
            if zeros.len() != self.rows * groups || zeros.iter().any(|z| !(0..=15).contains(z)) {
                return Err(msg(format!(
                    "orbitquant w4a8: zero-points must be {} values in [0, 15]",
                    self.rows * groups
                )));
            }
        }
        Ok(())
    }

    /// The int4 code at `(row, col)`, 0-15. Callers validate first.
    pub fn code(&self, row: usize, col: usize) -> i32 {
        match self.layout {
            PackLayout::RowMajorNibbles(order) => {
                let byte = self.codes[row * (self.cols / 2) + col / 2];
                let nibble = match (order, col % 2) {
                    (NibbleOrder::LowFirst, 0) | (NibbleOrder::HighFirst, 1) => byte & 0x0f,
                    _ => byte >> 4,
                };
                i32::from(nibble)
            }
            PackLayout::GptqI32Columns => {
                let word_index = (col / 8) * self.rows + row;
                let word = u32::from_le_bytes(
                    self.codes[word_index * 4..word_index * 4 + 4]
                        .try_into()
                        .expect("4 bytes"),
                );
                ((word >> (4 * (col % 8))) & 0x0f) as i32
            }
        }
    }

    fn zero(&self, row: usize, group: usize) -> i32 {
        self.zeros
            .as_ref()
            .map_or(8, |z| z[row * self.groups() + group])
    }

    /// Dequantize to `[rows, cols]` f32 (the correctness path's weight).
    pub fn dequantize(&self) -> Result<Vec<f32>> {
        self.validate()?;
        let groups = self.groups();
        let mut out = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            for c in 0..self.cols {
                let g = c / self.group_size;
                out[r * self.cols + c] =
                    self.scales[r * groups + g] * (self.code(r, c) - self.zero(r, g)) as f32;
            }
        }
        Ok(out)
    }

    /// Convert to the existing affine INT4 GEMM weight (group 64,
    /// `w = scale * q + bias`, low-nibble-first): the dequant-to-existing-
    /// GEMM correctness path. Exact when `group_size == 64` (bias absorbs
    /// the zero-point); any other group size refuses by name rather than
    /// requantizing lossily. Activations stay f32/bf16 on that path — it
    /// is not W4A8 and not the performance path.
    pub fn to_affine_int4(&self) -> Result<AffineWeight> {
        self.validate()?;
        if self.group_size != crate::rt::affine::GROUP {
            return Err(msg(format!(
                "OrbitQuantDequantPathGroupMismatch: affine INT4 GEMM is group {}, this weight \
                 is group {}; refusing a lossy requantize (use the CPU reference or implement \
                 the packed kernel)",
                crate::rt::affine::GROUP,
                self.group_size
            )));
        }
        let groups = self.groups();
        let mut codes = vec![0u8; self.rows * self.cols / 2];
        for r in 0..self.rows {
            for c in (0..self.cols).step_by(2) {
                codes[r * (self.cols / 2) + c / 2] =
                    (self.code(r, c) as u8) | ((self.code(r, c + 1) as u8) << 4);
            }
        }
        let mut biases = vec![0.0f32; self.rows * groups];
        for r in 0..self.rows {
            for g in 0..groups {
                biases[r * groups + g] = -self.scales[r * groups + g] * self.zero(r, g) as f32;
            }
        }
        AffineWeight::from_packed(codes, self.scales.clone(), biases, self.rows, self.cols, 4)
    }
}

/// Per-row symmetric int8 activation quantization: `scale = amax / 127`
/// (1.0 for an all-zero row), codes clamped to `[-127, 127]`. The A8 half
/// of the reference; the checkpoint's activation scheme (per-token /
/// per-group / static scales from `quantization_config.json`) is part of
/// the unverified schema.
pub fn quantize_activations_int8(
    x: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(Vec<i8>, Vec<f32>)> {
    if x.len() != rows * cols {
        return Err(msg(format!(
            "orbitquant w4a8: {} activations for [{rows}, {cols}]",
            x.len()
        )));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(msg("orbitquant w4a8: non-finite activation"));
    }
    let mut codes = vec![0i8; x.len()];
    let mut scales = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let amax = row.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let scale = if amax == 0.0 { 1.0 } else { amax / 127.0 };
        scales[r] = scale;
        for (c, &v) in row.iter().enumerate() {
            codes[r * cols + c] = (v / scale).round().clamp(-127.0, 127.0) as i8;
        }
    }
    Ok((codes, scales))
}

/// CPU W4A8 reference GEMM: `y[m, r] = sum_c x[m, c] * w[r, c]` with int8
/// activations and packed int4 weights, integer accumulation per group
/// (`sum (code - zero) * act_code` in i32, then `* w_scale * act_scale`).
/// `x` is `[m, cols]`, the weight `[rows, cols]`, `y` is `[m, rows]`.
pub fn w4a8_gemm_reference(x: &[f32], m: usize, w: &PackedInt4) -> Result<Vec<f32>> {
    w.validate()?;
    let (act, act_scales) = quantize_activations_int8(x, m, w.cols)?;
    let groups = w.groups();
    let mut y = vec![0.0f32; m * w.rows];
    for i in 0..m {
        for r in 0..w.rows {
            let mut acc = 0.0f32;
            for g in 0..groups {
                let zero = w.zero(r, g);
                let mut int_acc: i32 = 0;
                for c in g * w.group_size..(g + 1) * w.group_size {
                    int_acc += (w.code(r, c) - zero) * i32::from(act[i * w.cols + c]);
                }
                acc += int_acc as f32 * w.scales[r * groups + g];
            }
            y[i * w.rows + r] = acc * act_scales[i];
        }
    }
    Ok(y)
}

/// Dequant-then-f32 GEMM over the same inputs: the parity oracle for
/// [`w4a8_gemm_reference`] (differences are activation quantization only)
/// and the shape of the dequant-to-existing-GEMM correctness path.
pub fn dequant_gemm_reference(x: &[f32], m: usize, w: &PackedInt4) -> Result<Vec<f32>> {
    if x.len() != m * w.cols {
        return Err(msg(format!(
            "orbitquant w4a8: {} activations for [{m}, {}]",
            x.len(),
            w.cols
        )));
    }
    let weight = w.dequantize()?;
    let mut y = vec![0.0f32; m * w.rows];
    for i in 0..m {
        for r in 0..w.rows {
            y[i * w.rows + r] = (0..w.cols)
                .map(|c| x[i * w.cols + c] * weight[r * w.cols + c])
                .sum();
        }
    }
    Ok(y)
}

/// Which W4A8 execution path a caller asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum W4a8Backend {
    /// CPU integer reference (this module). Correctness only.
    CpuReference,
    /// Dequantize into the existing affine INT4 GEMM. Correctness path,
    /// explicitly not the performance path (activations are not int8).
    DequantToAffineInt4,
    /// Packed W4A8 CUDA matmul (the Python wheel's kernel). Not
    /// implemented; GPU-unverified named gap.
    CudaPackedMatmul,
}

/// Resolve a requested backend, refusing the unimplemented CUDA kernel by
/// name instead of silently degrading to a slower path.
pub fn select_backend(requested: W4a8Backend) -> Result<W4a8Backend> {
    match requested {
        W4a8Backend::CudaPackedMatmul => Err(msg(
            "OrbitQuantW4A8KernelUnavailable: no packed W4A8 CUDA GEMM exists in fastvideo-rs \
             (the Python path uses the orbitquant-packed-matmul wheel); the CPU reference and \
             the dequant-to-affine-INT4 correctness path are the only routes, and neither is \
             the performance path. A real kernel is GPU work: implement and verify on device \
             before claiming the 2-step latency cell.",
        )),
        other => Ok(other),
    }
}

/// The attention route these recipes run, recorded explicitly: dense
/// attention through the existing H3 path, no VSA gate, and NOT the
/// SageAttention2 INT8 route — OrbitQuant's attention numerics are
/// undocumented, so enabling INT8 QK by analogy would be a guess.
pub fn attention_route() -> &'static str {
    "dense (existing H3 dense attention; SageAttention2 INT8 QK/FP8 PV exists in \
     rt::attn_sage but is not enabled for OrbitQuant: its attention numerics are undocumented)"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_header() -> (Vec<u8>, u64) {
        // Two tensors + metadata; payload 8 + 16 = 24 bytes.
        let header = serde_json::json!({
            "__metadata__": {"format": "pt"},
            "blocks.0.attn.qweight": {"dtype": "I32", "shape": [2, 4], "data_offsets": [0, 32]},
            "blocks.0.attn.scales": {"dtype": "F16", "shape": [4, 2], "data_offsets": [32, 48]},
            "norm.weight": {"dtype": "BF16", "shape": [8], "data_offsets": [48, 64]},
        })
        .to_string()
        .into_bytes();
        (header, 64)
    }

    #[test]
    fn header_inventory_parses_and_summarizes() {
        let (header, payload) = synthetic_header();
        let inv = parse_header_json(&header, payload).unwrap();
        assert_eq!(inv.tensors.len(), 3);
        assert_eq!(inv.metadata["format"], "pt");
        assert_eq!(inv.total_tensor_bytes(), 64);
        assert_eq!(inv.gap_bytes(), 0);
        assert_eq!(inv.tensors["blocks.0.attn.qweight"].shape, vec![2, 4]);
        assert_eq!(
            inv.suffix_histogram(2),
            vec![("qweight".to_string(), 1), ("scales".to_string(), 1)]
        );
        assert!(inv.summary().contains("3 tensors"));
    }

    #[test]
    fn header_inventory_rejects_bad_spans() {
        // Span past the payload.
        let h = serde_json::json!({"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}})
            .to_string()
            .into_bytes();
        assert!(parse_header_json(&h, 8).is_err());
        // Shape/dtype size disagrees with the span.
        assert!(parse_header_json(&h, 64).is_ok());
        let h2 = serde_json::json!({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 16]}})
            .to_string()
            .into_bytes();
        assert!(parse_header_json(&h2, 64).is_err());
        // Overlapping spans.
        let h3 = serde_json::json!({
            "a": {"dtype": "U8", "shape": [8], "data_offsets": [0, 8]},
            "b": {"dtype": "U8", "shape": [8], "data_offsets": [4, 12]},
        })
        .to_string()
        .into_bytes();
        let err = parse_header_json(&h3, 64).unwrap_err().to_string();
        assert!(err.contains("overlap"), "{err}");
        // Unknown dtype is recorded, not rejected (span unchecked).
        let h4 = serde_json::json!({"a": {"dtype": "I4", "shape": [16], "data_offsets": [0, 8]}})
            .to_string()
            .into_bytes();
        let inv = parse_header_json(&h4, 8).unwrap();
        assert_eq!(inv.tensors["a"].dtype, "I4");
        // Malformed JSON / missing fields.
        assert!(parse_header_json(b"not json", 0).is_err());
        let h5 = serde_json::json!({"a": {"shape": [1], "data_offsets": [0, 4]}})
            .to_string()
            .into_bytes();
        assert!(parse_header_json(&h5, 4).is_err());
    }

    #[test]
    fn json_inspection_reports_structure_only() {
        let obj = inspect_json("quantized_modules.json", br#"{"a":1,"b":[1,2]}"#).unwrap();
        assert_eq!(obj.top_kind, "object");
        assert_eq!(obj.keys, vec!["a".to_string(), "b".to_string()]);
        let arr = inspect_json("fused_layout.json", br#"["x","y"]"#).unwrap();
        assert_eq!(arr.top_kind, "array");
        assert_eq!(arr.len, 2);
        assert!(arr.summary().contains("fused_layout.json"));
        assert!(inspect_json("x.json", b"{").is_err());
    }

    /// A deterministic small weight: rows=3, cols=128, group=64.
    fn sample_weight(layout: PackLayout) -> PackedInt4 {
        let (rows, cols, group) = (3, 128, 64);
        let code_at = |r: usize, c: usize| ((r * 7 + c * 3 + c / 16) % 16) as u8;
        let codes = match layout {
            PackLayout::RowMajorNibbles(order) => {
                let mut codes = vec![0u8; rows * cols / 2];
                for r in 0..rows {
                    for c in (0..cols).step_by(2) {
                        let (lo, hi) = match order {
                            NibbleOrder::LowFirst => (code_at(r, c), code_at(r, c + 1)),
                            NibbleOrder::HighFirst => (code_at(r, c + 1), code_at(r, c)),
                        };
                        codes[r * cols / 2 + c / 2] = lo | (hi << 4);
                    }
                }
                codes
            }
            PackLayout::GptqI32Columns => {
                let mut codes = vec![0u8; (cols / 8) * rows * 4];
                for r in 0..rows {
                    for c in 0..cols {
                        let word = (c / 8) * rows + r;
                        let shift = 4 * (c % 8);
                        let mut w =
                            u32::from_le_bytes(codes[word * 4..word * 4 + 4].try_into().unwrap());
                        w |= u32::from(code_at(r, c)) << shift;
                        codes[word * 4..word * 4 + 4].copy_from_slice(&w.to_le_bytes());
                    }
                }
                codes
            }
        };
        PackedInt4 {
            rows,
            cols,
            group_size: group,
            layout,
            codes,
            scales: vec![0.01, 0.02, 0.015, 0.005, 0.03, 0.012],
            zeros: Some(vec![8, 7, 9, 8, 6, 10]),
        }
    }

    #[test]
    fn pack_layouts_dequantize_identically() {
        let reference = sample_weight(PackLayout::RowMajorNibbles(NibbleOrder::LowFirst))
            .dequantize()
            .unwrap();
        for layout in [
            PackLayout::RowMajorNibbles(NibbleOrder::HighFirst),
            PackLayout::GptqI32Columns,
        ] {
            assert_eq!(sample_weight(layout).dequantize().unwrap(), reference);
        }
        // Spot-check the semantics: w = scale * (code - zero).
        let w = sample_weight(PackLayout::RowMajorNibbles(NibbleOrder::LowFirst));
        assert_eq!(w.code(0, 0), 0);
        assert!((reference[0] - 0.01 * (0.0 - 8.0)).abs() < 1e-9);
    }

    #[test]
    fn w4a8_reference_matches_dequant_within_activation_quant_error() {
        let w = sample_weight(PackLayout::GptqI32Columns);
        let m = 4;
        let x: Vec<f32> = (0..m * w.cols)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
            .collect();
        let y8 = w4a8_gemm_reference(&x, m, &w).unwrap();
        let yf = dequant_gemm_reference(&x, m, &w).unwrap();
        // Activation step is amax/127 ~ 0.016; the error must be a small
        // fraction of the output scale, and nonzero (int8 really ran).
        let scale = yf.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let err = y8
            .iter()
            .zip(&yf)
            .fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
        assert!(
            err > 0.0 && err < 0.02 * scale.max(1.0),
            "err {err} scale {scale}"
        );
        // Exact case: activations on the int8 grid reproduce dequant exactly
        // (up to f32 summation order).
        // On the int8 grid: amax 1.27 fixes the step at 0.01 and every
        // value is a multiple of it.
        let mut x_exact: Vec<f32> = (0..w.cols).map(|c| ((c % 5) as f32 - 2.0) * 0.32).collect();
        x_exact[0] = 1.27;
        let y8 = w4a8_gemm_reference(&x_exact, 1, &w).unwrap();
        let yf = dequant_gemm_reference(&x_exact, 1, &w).unwrap();
        for (p, q) in y8.iter().zip(&yf) {
            assert!((p - q).abs() < 1e-4, "{p} vs {q}");
        }
    }

    #[test]
    fn activation_quantization_is_symmetric_int8() {
        let (codes, scales) = quantize_activations_int8(&[0.0, 1.27, -1.27, 0.635], 1, 4).unwrap();
        assert_eq!(codes, vec![0, 127, -127, 64]);
        assert!((scales[0] - 0.01).abs() < 1e-9);
        let (codes, scales) = quantize_activations_int8(&[0.0, 0.0], 1, 2).unwrap();
        assert_eq!(codes, vec![0, 0]);
        assert_eq!(scales, vec![1.0]);
        assert!(quantize_activations_int8(&[f32::NAN], 1, 1).is_err());
        assert!(quantize_activations_int8(&[1.0], 2, 2).is_err());
    }

    #[test]
    fn dequant_to_affine_int4_is_exact_and_group_checked() {
        let w = sample_weight(PackLayout::RowMajorNibbles(NibbleOrder::HighFirst));
        let affine = w.to_affine_int4().unwrap();
        let m = 2;
        let x: Vec<f32> = (0..m * w.cols)
            .map(|i| ((i % 13) as f32 - 6.0) / 7.0)
            .collect();
        let y_affine = affine.gemm_host(&x, m).unwrap();
        let y_ref = dequant_gemm_reference(&x, m, &w).unwrap();
        for (p, q) in y_affine.iter().zip(&y_ref) {
            assert!((p - q).abs() < 1e-4, "{p} vs {q}");
        }
        // A different group size refuses by name, never requantizes.
        let mut w32 = sample_weight(PackLayout::RowMajorNibbles(NibbleOrder::LowFirst));
        w32.group_size = 32;
        w32.scales = vec![0.01; w32.rows * 4];
        w32.zeros = Some(vec![8; w32.rows * 4]);
        let err = w32.to_affine_int4().unwrap_err().to_string();
        assert!(err.contains("OrbitQuantDequantPathGroupMismatch"), "{err}");
    }

    #[test]
    fn packed_validation_and_backend_selection_refuse_by_name() {
        let mut w = sample_weight(PackLayout::RowMajorNibbles(NibbleOrder::LowFirst));
        w.codes.pop();
        assert!(w.validate().is_err());
        let mut w = sample_weight(PackLayout::RowMajorNibbles(NibbleOrder::LowFirst));
        w.scales[0] = -1.0;
        assert!(w.validate().is_err());
        assert_eq!(
            select_backend(W4a8Backend::CpuReference).unwrap(),
            W4a8Backend::CpuReference
        );
        let err = select_backend(W4a8Backend::CudaPackedMatmul)
            .unwrap_err()
            .to_string();
        assert!(err.contains("OrbitQuantW4A8KernelUnavailable"), "{err}");
        assert!(schedule_unverified()
            .to_string()
            .contains("OrbitQuantScheduleUnverified"));
        assert!(attention_route().contains("not enabled for OrbitQuant"));
    }

    #[test]
    fn pipeline_options_wire_schedule_and_ref2va() {
        let t2v = pipeline_options(OrbitQuantTrunk::T2v).unwrap();
        assert_eq!(t2v.recipe.as_deref(), Some("h3-pi-orbitquant-w4a8-2step"));
        assert!(!t2v.ref2va);
        assert_eq!(t2v.schedule.as_ref().unwrap().num_steps(), 2);
        let refr = pipeline_options(OrbitQuantTrunk::Ref2va).unwrap();
        assert_eq!(
            refr.recipe.as_deref(),
            Some("h3-pi-orbitquant-w4a8-ref2step")
        );
        assert!(refr.ref2va);
        assert!(recipe_refused_at_load(refr.recipe.as_deref()));
        assert!(!recipe_refused_at_load(Some("sol-h3")));
        assert!(!recipe_refused_at_load(None));
    }

    #[test]
    fn tree_inspection_checks_documented_sizes() {
        // A synthetic tree with wrong sizes must fail naming the file;
        // a missing tree refuses at load with the named error.
        let dir = std::env::temp_dir().join(format!("orbitquant-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("transformer_2step")).unwrap();
        std::fs::write(dir.join("transformer_2step/model.safetensors"), b"tiny").unwrap();
        let err = inspect_tree(&dir, OrbitQuantTrunk::T2v)
            .unwrap_err()
            .to_string();
        assert!(err.contains("transformer_2step/model.safetensors"), "{err}");
        assert!(err.contains("11356372632"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);

        let missing = Path::new("/nonexistent-orbitquant-root/h3-base");
        let err = refuse_load(missing, "h3-pi-orbitquant-w4a8-2step", None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("OrbitQuantLayoutUnknown"), "{err}");
        assert!(err.contains("quantized_modules.json"), "{err}");
        // Other recipes are not this gate's business.
        refuse_load(missing, "sol-h3", None).unwrap();
    }
}
