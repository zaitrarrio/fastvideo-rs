//! The comfyicu LTX-2.5 distilled NVFP4 transformer single file (the
//! `ltx25-distill-graph-nvfp4` variant's DiT).
//!
//! The file (tree [`TREE`], [`SUBDIR`]/[`FILE`], 18.7 GB) is a ComfyUI
//! single-file checkpoint: the big block linears it quantizes carry the
//! comfy-kitchen NVFP4 layout [`crate::h3::nvfp4::PublishedLinear`] reads
//! (`<l>.weight` U8 codes, `<l>.weight_scale` F8_E4M3 blocked scales,
//! `<l>.weight_scale_2` global factor, `<l>.comfy_quant` =
//! `{"format": "nvfp4"}`), and every other tensor (norms, AdaLN tables,
//! biases, the audio stream, the globals) stays bf16/f32 in the same
//! file. Which linears are quantized is read from the file, never
//! assumed: [`classify`] probes each linear and [`audit`] reports the
//! split at load. (The 18.7 GB size is consistent with the video
//! attention + FFN quantized and the rest bf16; the audit line is what
//! the GPU pilot checks that against.)
//!
//! Tensor names are probed in the three spellings an LTX checkpoint can
//! carry — diffusers (`transformer_blocks.0.attn1.to_q`), ltx-core
//! (`…attn1.to_q` with `q_norm` / `patchify_proj` / `adaln_single`
//! segments) and the ComfyUI single file (`model.diffusion_model.…`) —
//! via [`super::keys::Keys`]. Exactly one spelling may be present per
//! linear; none or several is an explicit error naming the candidates,
//! never a silent dense fallback. The one tensor the Python recipe
//! takes from the bf16 tree, `keyframes_abs_pos_embedding`, is the
//! transformer loader's named fallback (see `load_keyframes_abs_pos`).
//!
//! A quantized linear runs as a published-NVFP4 [`Linear`]
//! (cuBLASLt `VEC16_UE4M3`, activation quantized per call with the TE
//! `static_6` rule, or the checkpoint's static `input_scale` when it
//! carries one) with its bf16 bias in the epilogue. That needs NVFP4
//! tensor cores (sm_100 / sm_120): [`require_tensor_cores`] fails the
//! load elsewhere — there is no bf16 form of the published weight to
//! fall back to, and dequantizing on the host would silently change
//! both the numerics and the memory plan.

use std::path::{Path, PathBuf};

use fastvideo_loader::LazyDType;
use fastvideo_models::ltx2::config::Ltx2TransformerConfig;

#[cfg(feature = "cuda")]
use crate::h3::nvfp4::PublishedLinear;
use crate::rt::nn::Linear;
use crate::rt::tensor::{Result, TensorError};
#[cfg(feature = "cuda")]
use crate::rt::weights::cuda_tensor_shaped;
use crate::rt::weights::WeightMap;

use super::keys::{Keys, Layout};
use super::msg;

/// The served variant this loader exists for.
pub const VARIANT_ID: &str = "ltx25-distill-graph-nvfp4";
/// The flat weights tree (fastvideo-ots `layout.py` taxonomy).
pub const TREE: &str = "ltx25-nvfp4";
/// Its directory inside the tree.
pub const SUBDIR: &str = "diffusion_models";
/// The published file.
pub const FILE: &str = "ltx-2.5-22b-distilled-transformer-nvfp4.safetensors";

/// How a pipeline load reads its DiT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DitFormat {
    /// The diffusers / ltx-core bf16 checkpoint, as every other LTX
    /// variant loads it.
    #[default]
    Dense,
    /// The comfyicu NVFP4 single file above: quantized linears where
    /// the file carries `comfy_quant`, bf16 where it does not.
    ComfyNvfp4,
}

impl DitFormat {
    pub fn is_comfy_nvfp4(self) -> bool {
        self == Self::ComfyNvfp4
    }
}

/// The file at `p`: the file itself, or `<p>/diffusion_models/<FILE>` /
/// `<p>/<FILE>` for a tree directory.
pub fn resolve_file(p: &Path) -> Result<PathBuf> {
    if p.is_file() {
        return Ok(p.to_path_buf());
    }
    for c in [p.join(SUBDIR).join(FILE), p.join(FILE)] {
        if c.is_file() {
            return Ok(c);
        }
    }
    Err(msg(format!(
        "ltx2 nvfp4: no {FILE} at {} (the {TREE} tree: {SUBDIR}/{FILE})",
        p.display()
    )))
}

/// Fail unless the device has NVFP4 tensor cores (the H3 loader's check,
/// same refusal: no fallback).
pub fn require_tensor_cores() -> Result<()> {
    crate::h3::nvfp4::require_tensor_cores()
        .map_err(|e| msg(e.to_string().replace("h3 nvfp4", "ltx2 nvfp4")))
}

/// Open the single file as a map. The prompt-AdaLN globals are answered
/// under either spelling (`prompt_adaln` diffusers, `prompt_adaln_single`
/// ltx-core — the rename the Python loader's `_fix_prompt_adaln_keys`
/// performs), whichever the file holds; every other name is probed by
/// [`classify`] / the transformer loader's own `Keys`.
pub fn open_map(p: &Path) -> Result<WeightMap> {
    let file = resolve_file(p)?;
    let map = WeightMap::open_files(std::slice::from_ref(&file))?;
    let single = [
        "prompt_adaln_single.linear.weight",
        "audio_prompt_adaln_single.linear.weight",
        "model.diffusion_model.prompt_adaln_single.linear.weight",
    ]
    .iter()
    .any(|k| map.has_tensor(k));
    if !single {
        return Ok(map);
    }
    Ok(map.with_alias(|key| {
        for (diffusers, core) in [
            ("prompt_adaln.", "prompt_adaln_single."),
            ("audio_prompt_adaln.", "audio_prompt_adaln_single."),
        ] {
            if let Some(rest) = key.strip_prefix(diffusers) {
                return Some(format!("{core}{rest}"));
            }
        }
        None
    }))
}

/// The on-disk spellings of a diffusers module prefix, in probe order,
/// duplicates removed.
pub fn candidate_prefixes(diffusers: &str) -> Vec<String> {
    let mut out = vec![diffusers.to_string()];
    for layout in [Layout::LtxCore, Layout::SingleFile] {
        let k = Keys::transformer(layout).key(diffusers);
        if !out.contains(&k) {
            out.push(k);
        }
    }
    out
}

/// What the file holds for one linear.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinearKind {
    /// comfy-kitchen NVFP4 at this on-disk prefix.
    Nvfp4 { prefix: String },
    /// A plain float weight at this on-disk prefix.
    Dense { prefix: String },
}

impl LinearKind {
    pub fn prefix(&self) -> &str {
        match self {
            Self::Nvfp4 { prefix } | Self::Dense { prefix } => prefix,
        }
    }

    pub fn is_nvfp4(&self) -> bool {
        matches!(self, Self::Nvfp4 { .. })
    }
}

/// Classify one linear (`diffusers` prefix, `[out, in]`) in `map`,
/// checking the tensors its kind requires. A `comfy_quant` tag without
/// its scales, a scale without the tag, a wrong shape or dtype, no
/// spelling present, or two spellings present are all explicit errors.
pub fn classify(
    map: &WeightMap,
    diffusers: &str,
    in_dim: usize,
    out_dim: usize,
) -> Result<LinearKind> {
    let store = map.lazy().ok_or_else(|| {
        msg(format!(
            "ltx2 nvfp4: {diffusers}: the checkpoint is not a mapped safetensors file"
        ))
    })?;
    let candidates = candidate_prefixes(diffusers);
    let mut found: Vec<LinearKind> = Vec::new();
    for prefix in &candidates {
        let quant = store.contains(&format!("{prefix}.comfy_quant"));
        let weight = store.contains(&format!("{prefix}.weight"));
        let scale = store.contains(&format!("{prefix}.weight_scale"));
        if quant {
            // The tag decides: a quantized linear missing its scales is
            // a broken file, not a dense linear.
            for name in ["weight", "weight_scale", "weight_scale_2"] {
                if !store.contains(&format!("{prefix}.{name}")) {
                    return Err(msg(format!(
                        "ltx2 nvfp4: {prefix}.comfy_quant is present but {prefix}.{name} is missing"
                    )));
                }
            }
            // Header check only (dtypes + shapes); the bytes are read
            // when the linear is placed on the device.
            check_quantized_header(map, prefix, in_dim, out_dim)?;
            found.push(LinearKind::Nvfp4 {
                prefix: prefix.clone(),
            });
        } else if scale {
            return Err(msg(format!(
                "ltx2 nvfp4: {prefix}.weight_scale is present but {prefix}.comfy_quant is missing"
            )));
        } else if weight {
            let view = store
                .view(&format!("{prefix}.weight"))
                .map_err(|e| msg(format!("ltx2 nvfp4: {e}")))?;
            if view.shape != [out_dim, in_dim]
                || !matches!(
                    view.dtype,
                    LazyDType::BF16 | LazyDType::F16 | LazyDType::F32
                )
            {
                return Err(msg(format!(
                    "ltx2 nvfp4: {prefix}.weight is {:?} {:?}, expected a float [{out_dim}, {in_dim}] (or an NVFP4 linear with comfy_quant)",
                    view.dtype, view.shape
                )));
            }
            found.push(LinearKind::Dense {
                prefix: prefix.clone(),
            });
        }
    }
    match found.len() {
        1 => Ok(found.pop().expect("one linear")),
        0 => Err(msg(format!(
            "ltx2 nvfp4: {diffusers} is not in the checkpoint (looked for {})",
            candidates
                .iter()
                .map(|c| format!("{c}.weight"))
                .collect::<Vec<_>>()
                .join(", ")
        ))),
        _ => Err(msg(format!(
            "ltx2 nvfp4: {diffusers} is present under several spellings ({}); refusing to guess",
            found
                .iter()
                .map(|k| k.prefix())
                .collect::<Vec<_>>()
                .join(", ")
        ))),
    }
}

/// The header half of [`PublishedLinear::read`]: format tag, dtypes and
/// shapes, without reading tensor bytes.
fn check_quantized_header(
    map: &WeightMap,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
) -> Result<()> {
    let store = map.lazy().expect("classify checked the store");
    let view = |name: &str| {
        store
            .view(&format!("{prefix}.{name}"))
            .map_err(|e| msg(format!("ltx2 nvfp4: {e}")))
    };
    if !in_dim.is_multiple_of(64) || !out_dim.is_multiple_of(16) {
        return Err(msg(format!(
            "ltx2 nvfp4: {prefix}: [{out_dim}, {in_dim}] cannot run on NVFP4 tensor cores (rows % 16, k % 64)"
        )));
    }
    let q = view("comfy_quant")?;
    let fmt: serde_json::Value = serde_json::from_slice(q.bytes)
        .map_err(|e| msg(format!("ltx2 nvfp4: {prefix}.comfy_quant: {e}")))?;
    if fmt.get("format").and_then(|v| v.as_str()) != Some(crate::h3::nvfp4::COMFY_FORMAT) {
        return Err(msg(format!(
            "ltx2 nvfp4: {prefix}.comfy_quant = {fmt}, expected {{\"format\": \"nvfp4\"}}"
        )));
    }
    for (name, dtype, shape) in [
        ("weight", LazyDType::U8, vec![out_dim, in_dim / 2]),
        (
            "weight_scale",
            LazyDType::F8E4M3,
            vec![out_dim.next_multiple_of(128), in_dim / 16],
        ),
    ] {
        let v = view(name)?;
        if *v.dtype != dtype || v.shape != shape.as_slice() {
            return Err(msg(format!(
                "ltx2 nvfp4: {prefix}.{name} is {:?} {:?}, expected {dtype:?} {shape:?}",
                v.dtype, v.shape
            )));
        }
    }
    let g = view("weight_scale_2")?;
    if *g.dtype != LazyDType::F32 || g.numel() != 1 {
        return Err(msg(format!(
            "ltx2 nvfp4: {prefix}.weight_scale_2 is {:?} {:?}, expected an F32 scalar",
            g.dtype, g.shape
        )));
    }
    if store.contains(&format!("{prefix}.input_scale")) {
        let s = view("input_scale")?;
        if *s.dtype != LazyDType::F32 || s.numel() != 1 {
            return Err(msg(format!(
                "ltx2 nvfp4: {prefix}.input_scale is {:?} {:?}, expected an F32 scalar",
                s.dtype, s.shape
            )));
        }
    }
    Ok(())
}

/// One linear of the DiT as the audit lists it:
/// `(diffusers prefix, in, out, has_bias)`.
pub type LinearSpec = (String, usize, usize, bool);

/// Block `i`'s linears (both streams, both a↔v directions, gate logits
/// when the config gates attention).
pub fn block_linears(cfg: &Ltx2TransformerConfig, i: usize) -> Vec<LinearSpec> {
    let (dv, da) = (cfg.inner_dim(), cfg.audio_inner_dim());
    let p = format!("transformer_blocks.{i}");
    let mut out = Vec::new();
    let mut attn =
        |name: &str, query: usize, context: usize, inner: usize, heads: usize, gated: bool| {
            out.push((format!("{p}.{name}.to_q"), query, inner, true));
            out.push((format!("{p}.{name}.to_k"), context, inner, true));
            out.push((format!("{p}.{name}.to_v"), context, inner, true));
            out.push((format!("{p}.{name}.to_out.0"), inner, query, true));
            if gated {
                out.push((format!("{p}.{name}.to_gate_logits"), query, heads, true));
            }
        };
    attn("attn1", dv, dv, dv, cfg.num_attention_heads, cfg.gated_attn);
    attn("attn2", dv, dv, dv, cfg.num_attention_heads, cfg.gated_attn);
    attn(
        "audio_attn1",
        da,
        da,
        da,
        cfg.audio_num_attention_heads,
        cfg.audio_gated_attn,
    );
    attn(
        "audio_attn2",
        da,
        da,
        da,
        cfg.audio_num_attention_heads,
        cfg.audio_gated_attn,
    );
    // Both a↔v directions attend in the audio head layout.
    attn(
        "audio_to_video_attn",
        dv,
        da,
        da,
        cfg.audio_num_attention_heads,
        cfg.gated_attn,
    );
    attn(
        "video_to_audio_attn",
        da,
        dv,
        da,
        cfg.audio_num_attention_heads,
        cfg.audio_gated_attn,
    );
    out.push((
        format!("{p}.ff.net.0.proj"),
        dv,
        cfg.ff_inner_dim(),
        cfg.ff_bias,
    ));
    out.push((format!("{p}.ff.net.2"), cfg.ff_inner_dim(), dv, cfg.ff_bias));
    out.push((
        format!("{p}.audio_ff.net.0.proj"),
        da,
        cfg.audio_ff_inner_dim(),
        cfg.audio_ff_bias,
    ));
    out.push((
        format!("{p}.audio_ff.net.2"),
        cfg.audio_ff_inner_dim(),
        da,
        cfg.audio_ff_bias,
    ));
    out
}

/// The DiT globals' linears (projections in/out and the AdaLN MLPs).
pub fn global_linears(cfg: &Ltx2TransformerConfig) -> Vec<LinearSpec> {
    let (dv, da) = (cfg.inner_dim(), cfg.audio_inner_dim());
    let video_rows = if cfg.cross_attn_mod { 9 } else { 6 };
    let audio_rows = if cfg.audio_cross_attn_mod { 9 } else { 6 };
    let mut out = vec![
        ("proj_in".to_string(), cfg.in_channels, dv, true),
        ("audio_proj_in".to_string(), cfg.audio_in_channels, da, true),
        ("proj_out".to_string(), dv, cfg.out_channels, true),
        (
            "audio_proj_out".to_string(),
            da,
            cfg.audio_out_channels,
            true,
        ),
    ];
    let mut ada = |name: &str, dim: usize, rows: usize| {
        out.push((
            format!("{name}.emb.timestep_embedder.linear_1"),
            cfg.timestep_proj_dim,
            dim,
            true,
        ));
        out.push((
            format!("{name}.emb.timestep_embedder.linear_2"),
            dim,
            dim,
            true,
        ));
        out.push((format!("{name}.linear"), dim, rows * dim, true));
    };
    ada("time_embed", dv, video_rows);
    ada("audio_time_embed", da, audio_rows);
    if (cfg.cross_attn_mod || cfg.audio_cross_attn_mod) && cfg.use_prompt_adaln_single {
        ada("prompt_adaln", dv, 2);
        ada("audio_prompt_adaln", da, 2);
    }
    ada("av_cross_attn_video_scale_shift", dv, 4);
    ada("av_cross_attn_audio_scale_shift", da, 4);
    ada("av_cross_attn_video_a2v_gate", dv, 1);
    ada("av_cross_attn_audio_v2a_gate", da, 1);
    out
}

/// What the file holds, counted over every DiT linear.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Audit {
    /// Diffusers prefixes of the NVFP4 linears.
    pub quantized: Vec<String>,
    /// Diffusers prefixes of the dense linears.
    pub dense: Vec<String>,
    /// Quantized linears carrying a static `input_scale`.
    pub input_scales: usize,
    /// Device bytes the quantized weights + scales hold.
    pub quantized_bytes: u64,
}

impl Audit {
    pub fn describe(&self) -> String {
        format!(
            "ltx2 nvfp4: {} quantized linears ({:.2} GiB codes+scales, {} with static input_scale), {} dense linears",
            self.quantized.len(),
            self.quantized_bytes as f64 / f64::from(1u32 << 30),
            self.input_scales,
            self.dense.len()
        )
    }
}

/// Classify every DiT linear in `map` against `cfg`. A file with no
/// quantized linear at all is not this checkpoint; a block beyond
/// `cfg.num_layers` is a different model. Both are explicit errors.
pub fn audit(map: &WeightMap, cfg: &Ltx2TransformerConfig) -> Result<Audit> {
    let store = map
        .lazy()
        .ok_or_else(|| msg("ltx2 nvfp4: the checkpoint is not a mapped safetensors file"))?;
    let extra = format!("transformer_blocks.{}.", cfg.num_layers);
    let extra_core = format!(
        "model.diffusion_model.transformer_blocks.{}.",
        cfg.num_layers
    );
    if store
        .keys()
        .any(|k| k.starts_with(&extra) || k.starts_with(&extra_core))
    {
        return Err(msg(format!(
            "ltx2 nvfp4: the checkpoint has more than {} blocks",
            cfg.num_layers
        )));
    }
    let mut audit = Audit::default();
    let specs = (0..cfg.num_layers)
        .flat_map(|i| block_linears(cfg, i))
        .chain(global_linears(cfg));
    for (prefix, in_dim, out_dim, _) in specs {
        match classify(map, &prefix, in_dim, out_dim)? {
            LinearKind::Nvfp4 { prefix: on_disk } => {
                if store.contains(&format!("{on_disk}.input_scale")) {
                    audit.input_scales += 1;
                }
                audit.quantized_bytes +=
                    (out_dim * in_dim / 2 + out_dim.next_multiple_of(128) * in_dim / 16) as u64;
                audit.quantized.push(prefix);
            }
            LinearKind::Dense { .. } => audit.dense.push(prefix),
        }
    }
    if audit.quantized.is_empty() {
        return Err(msg(format!(
            "ltx2 nvfp4: no comfy_quant NVFP4 linear in the checkpoint; this is not the {FILE} file (serve the dense variant for a bf16 DiT)"
        )));
    }
    Ok(audit)
}

/// The on-disk key of a non-linear tensor (a norm, an AdaLN table):
/// dense is `keys`' spelling; comfy probes the three spellings and
/// refuses a missing tensor by name.
pub fn resolve_key(
    map: &WeightMap,
    keys: &Keys,
    diffusers: &str,
    format: DitFormat,
) -> Result<String> {
    if !format.is_comfy_nvfp4() {
        return Ok(keys.key(diffusers));
    }
    candidate_prefixes(diffusers)
        .into_iter()
        .find(|c| map.has_tensor(c))
        .ok_or_else(|| {
            msg(format!(
                "ltx2 nvfp4: {diffusers} is not in the checkpoint (looked for {})",
                candidate_prefixes(diffusers).join(", ")
            ))
        })
}

/// Load one linear under `format`: dense is [`Linear::load`] exactly as
/// before; comfy NVFP4 classifies first and places a quantized linear
/// on NVFP4 tensor cores (bias in the epilogue) or a dense one from
/// the spelling the file holds.
pub fn load_linear(
    map: &WeightMap,
    keys: &Keys,
    diffusers: &str,
    in_dim: usize,
    out_dim: usize,
    has_bias: bool,
    format: DitFormat,
) -> Result<Linear> {
    if !format.is_comfy_nvfp4() {
        return Linear::load(map, &keys.key(diffusers), in_dim, out_dim, has_bias);
    }
    match classify(map, diffusers, in_dim, out_dim)? {
        LinearKind::Dense { prefix } => Linear::load(map, &prefix, in_dim, out_dim, has_bias),
        LinearKind::Nvfp4 { prefix } => load_quantized(map, &prefix, in_dim, out_dim, has_bias),
    }
}

#[cfg(feature = "cuda")]
fn load_quantized(
    map: &WeightMap,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    has_bias: bool,
) -> Result<Linear> {
    use crate::rt::nvfp4_linear::{Nvfp4Linear, Nvfp4Operand, Nvfp4Stack};
    require_tensor_cores()?;
    let store = map
        .lazy()
        .ok_or_else(|| msg("ltx2 nvfp4: the checkpoint is not a mapped safetensors file"))?;
    let published = PublishedLinear::read(store, prefix, out_dim, in_dim)
        .map_err(|e| msg(e.to_string().replace("h3 nvfp4", "ltx2 nvfp4")))?;
    let rule = fastvideo_models::nvfp4::ScaleRule::Static6;
    let operand = Nvfp4Operand::from_host_layout(
        &published.codes,
        &published.scales,
        published.rows,
        published.k,
        published.decode_scale,
        rule,
    )?;
    let mut stack = Nvfp4Stack::new(vec![Nvfp4Linear::from_operand(operand, None, rule)?])?;
    if store.contains(&format!("{prefix}.input_scale")) {
        let view = store
            .view(&format!("{prefix}.input_scale"))
            .map_err(|e| msg(format!("ltx2 nvfp4: {e}")))?;
        let scale = f32::from_le_bytes(
            view.bytes
                .try_into()
                .map_err(|_| msg(format!("ltx2 nvfp4: {prefix}.input_scale is not 4 bytes")))?,
        );
        if !(scale.is_finite() && scale > 0.0) {
            return Err(msg(format!("ltx2 nvfp4: {prefix}.input_scale = {scale}")));
        }
        stack = stack.with_static_act_scale(scale)?;
    }
    let bias = if has_bias {
        let key = format!("{prefix}.bias");
        if !map.has_tensor(&key) {
            return Err(msg(format!(
                "ltx2 nvfp4: {key} is missing (the quantized linear's bf16 bias)"
            )));
        }
        let mut b = cuda_tensor_shaped(map, &key, &[out_dim])?;
        b.pin_device()?;
        Some(b)
    } else {
        None
    };
    Linear::from_nvfp4_with_bias(stack, bias)
}

#[cfg(not(feature = "cuda"))]
fn load_quantized(
    _map: &WeightMap,
    prefix: &str,
    _in_dim: usize,
    _out_dim: usize,
    _has_bias: bool,
) -> Result<Linear> {
    Err(TensorError::Message(format!(
        "ltx2 nvfp4: {prefix} is a published NVFP4 weight and needs a CUDA build with NVFP4 tensor cores (sm_100 / sm_120); no host dequantization fallback"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h3::nvfp4::PublishedLinear;

    struct TmpDir(PathBuf);

    impl TmpDir {
        fn new(name: &str) -> Self {
            static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let p = std::env::temp_dir()
                .join(format!("fv-ltx-nvfp4-{name}-{}-{n}", std::process::id()));
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Write a safetensors file of `(name, dtype, shape, bytes)` tensors.
    fn write_file(dir: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> PathBuf {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            header.insert(
                (*name).to_string(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [data.len(), data.len() + bytes.len()]}),
            );
            data.extend_from_slice(bytes);
        }
        header.insert("__metadata__".into(), serde_json::json!({"format": "pt"}));
        let h = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut f = (h.len() as u64).to_le_bytes().to_vec();
        f.extend(h);
        f.extend(data);
        let p = dir.join(FILE);
        std::fs::write(&p, f).unwrap();
        p
    }

    fn bf16_zeros(n: usize) -> Vec<u8> {
        vec![0u8; n * 2]
    }

    /// A quantized linear's tensors at `prefix` for `[rows, k]`, with a
    /// known code/scale pattern: every code is E2M1 1.0 (0x2 in both
    /// nibbles, so nibble order cannot hide), every block scale is
    /// E4M3 1.0 (0x38), `weight_scale_2 = 0.5` — dequantized value 0.5.
    fn quantized(
        prefix: &str,
        rows: usize,
        k: usize,
    ) -> Vec<(String, &'static str, Vec<usize>, Vec<u8>)> {
        vec![
            (
                format!("{prefix}.weight"),
                "U8",
                vec![rows, k / 2],
                vec![0x22u8; rows * k / 2],
            ),
            (
                format!("{prefix}.weight_scale"),
                "F8_E4M3",
                vec![rows.next_multiple_of(128), k / 16],
                vec![0x38u8; rows.next_multiple_of(128) * k / 16],
            ),
            (
                format!("{prefix}.weight_scale_2"),
                "F32",
                vec![],
                0.5f32.to_le_bytes().to_vec(),
            ),
            (
                format!("{prefix}.comfy_quant"),
                "U8",
                vec![19],
                br#"{"format": "nvfp4"}"#.to_vec(),
            ),
        ]
    }

    fn as_refs<'a>(
        tensors: &'a [(String, &'static str, Vec<usize>, Vec<u8>)],
    ) -> Vec<(&'a str, &'a str, Vec<usize>, Vec<u8>)> {
        tensors
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect()
    }

    #[test]
    fn candidate_spellings_cover_the_three_layouts() {
        assert_eq!(
            candidate_prefixes("transformer_blocks.0.attn1.to_q"),
            vec![
                "transformer_blocks.0.attn1.to_q",
                "model.diffusion_model.transformer_blocks.0.attn1.to_q",
            ]
        );
        assert_eq!(
            candidate_prefixes("proj_in"),
            vec![
                "proj_in",
                "patchify_proj",
                "model.diffusion_model.patchify_proj",
            ]
        );
        assert_eq!(
            candidate_prefixes("prompt_adaln.linear"),
            vec![
                "prompt_adaln.linear",
                "prompt_adaln_single.linear",
                "model.diffusion_model.prompt_adaln_single.linear",
            ]
        );
    }

    #[test]
    fn classify_reads_quantized_dense_and_single_file_spellings() {
        let tmp = TmpDir::new("classify");
        let mut tensors = quantized("transformer_blocks.0.attn1.to_q", 128, 128);
        tensors.push((
            "transformer_blocks.0.attn1.to_q.bias".into(),
            "BF16",
            vec![128],
            bf16_zeros(128),
        ));
        tensors.push((
            "transformer_blocks.0.audio_attn1.to_q.weight".into(),
            "BF16",
            vec![64, 64],
            bf16_zeros(64 * 64),
        ));
        tensors.extend(quantized(
            "model.diffusion_model.transformer_blocks.0.ff.net.2",
            128,
            256,
        ));
        let p = write_file(&tmp.0, &as_refs(&tensors));
        let map = WeightMap::open_files(&[p]).unwrap();

        let q = classify(&map, "transformer_blocks.0.attn1.to_q", 128, 128).unwrap();
        assert!(q.is_nvfp4());
        assert_eq!(q.prefix(), "transformer_blocks.0.attn1.to_q");
        // Scale handling: codes 1.0 x block scale 1.0 x global 0.5.
        let published = PublishedLinear::read(map.lazy().unwrap(), q.prefix(), 128, 128).unwrap();
        assert_eq!(published.decode_scale, 0.5);
        assert!(published.dequantize().iter().all(|v| *v == 0.5));

        let d = classify(&map, "transformer_blocks.0.audio_attn1.to_q", 64, 64).unwrap();
        assert!(!d.is_nvfp4());

        let s = classify(&map, "transformer_blocks.0.ff.net.2", 256, 128).unwrap();
        assert!(s.is_nvfp4());
        assert_eq!(
            s.prefix(),
            "model.diffusion_model.transformer_blocks.0.ff.net.2"
        );
    }

    #[test]
    fn classify_refuses_missing_mismatched_and_ambiguous() {
        let tmp = TmpDir::new("refuse");
        let mut tensors = quantized("a.to_q", 128, 128);
        // Drop weight_scale: a tag without its scales.
        tensors.retain(|(n, ..)| n != "a.to_q.weight_scale");
        // A scale without the tag.
        tensors.push((
            "b.to_q.weight".into(),
            "BF16",
            vec![64, 64],
            bf16_zeros(64 * 64),
        ));
        tensors.push((
            "b.to_q.weight_scale".into(),
            "F8_E4M3",
            vec![128, 4],
            vec![0x38; 512],
        ));
        // Wrong dense shape.
        tensors.push((
            "c.to_q.weight".into(),
            "BF16",
            vec![32, 64],
            bf16_zeros(32 * 64),
        ));
        // Two spellings of one linear.
        tensors.push((
            "proj_in.weight".into(),
            "BF16",
            vec![128, 128],
            bf16_zeros(128 * 128),
        ));
        tensors.push((
            "patchify_proj.weight".into(),
            "BF16",
            vec![128, 128],
            bf16_zeros(128 * 128),
        ));
        // A quantized linear whose weight shape disagrees with the config.
        tensors.extend(quantized("d.to_q", 128, 128));
        let p = write_file(&tmp.0, &as_refs(&tensors));
        let map = WeightMap::open_files(&[p]).unwrap();

        let e = classify(&map, "a.to_q", 128, 128).unwrap_err().to_string();
        assert!(e.contains("weight_scale is missing"), "{e}");
        let e = classify(&map, "b.to_q", 64, 64).unwrap_err().to_string();
        assert!(e.contains("comfy_quant is missing"), "{e}");
        let e = classify(&map, "c.to_q", 64, 64).unwrap_err().to_string();
        assert!(e.contains("expected a float [64, 64]"), "{e}");
        let e = classify(&map, "proj_in", 128, 128).unwrap_err().to_string();
        assert!(e.contains("several spellings"), "{e}");
        let e = classify(&map, "d.to_q", 256, 128).unwrap_err().to_string();
        assert!(e.contains("expected U8 [128, 128]"), "{e}");
        let e = classify(&map, "transformer_blocks.0.attn1.to_q", 128, 128)
            .unwrap_err()
            .to_string();
        assert!(e.contains("is not in the checkpoint"), "{e}");
    }

    #[test]
    fn audit_counts_a_tiny_model_and_refuses_a_dense_file() {
        // A 1-block config at toy widths (the audit reads shapes from
        // the config, so the fixture stays small).
        let mut cfg = Ltx2TransformerConfig::ltx2_5_22b();
        cfg.num_layers = 1;
        cfg.num_attention_heads = 16;
        cfg.attention_head_dim = 8;
        cfg.audio_num_attention_heads = 16;
        cfg.audio_attention_head_dim = 4;
        cfg.cross_attention_dim = cfg.inner_dim();
        cfg.audio_cross_attention_dim = cfg.audio_inner_dim();
        cfg.ff_mult = 2;
        // Quantize the video attn1 + ff (the expected split), dense rest.
        let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        for (prefix, in_dim, out_dim, _) in block_linears(&cfg, 0)
            .into_iter()
            .chain(global_linears(&cfg))
        {
            if prefix.contains(".attn1.") || prefix.contains(".ff.") {
                tensors.extend(quantized(&prefix, out_dim, in_dim));
            } else {
                tensors.push((
                    format!("{prefix}.weight"),
                    "BF16",
                    vec![out_dim, in_dim],
                    bf16_zeros(out_dim * in_dim),
                ));
            }
        }
        let tmp = TmpDir::new("audit");
        let p = write_file(&tmp.0, &as_refs(&tensors));
        let map = WeightMap::open_files(&[p]).unwrap();
        let got = audit(&map, &cfg).unwrap();
        // attn1 to_q/k/v/out + gate, ff up/down.
        assert_eq!(got.quantized.len(), 7, "{:?}", got.quantized);
        assert!(got
            .quantized
            .iter()
            .all(|p| p.contains(".attn1.") || p.contains(".ff.")));
        assert!(!got.dense.is_empty());
        assert_eq!(got.input_scales, 0);
        assert!(got.quantized_bytes > 0);

        // The same file with every tag stripped is not this checkpoint.
        let dense: Vec<_> = tensors
            .into_iter()
            .filter(|(n, ..)| !n.ends_with(".comfy_quant") && !n.contains("weight_scale"))
            .map(|(n, d, s, b)| {
                if n.ends_with(".weight") && d == "U8" {
                    // Give the formerly-quantized weights a dense shape.
                    let rows = s[0];
                    let cols = s[1] * 2;
                    (n, "BF16", vec![rows, cols], bf16_zeros(rows * cols))
                } else {
                    (n, d, s, b)
                }
            })
            .collect();
        let tmp2 = TmpDir::new("audit-dense");
        let p2 = write_file(&tmp2.0, &as_refs(&dense));
        let map2 = WeightMap::open_files(&[p2]).unwrap();
        let e = audit(&map2, &cfg).unwrap_err().to_string();
        assert!(e.contains("no comfy_quant"), "{e}");
    }

    #[test]
    fn resolve_file_reads_the_tree_layout() {
        let tmp = TmpDir::new("tree");
        let sub = tmp.0.join(SUBDIR);
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join(FILE), b"x").unwrap();
        assert_eq!(resolve_file(&tmp.0).unwrap(), sub.join(FILE));
        assert_eq!(resolve_file(&sub.join(FILE)).unwrap(), sub.join(FILE));
        let e = resolve_file(&tmp.0.join("nope")).unwrap_err().to_string();
        assert!(e.contains(TREE), "{e}");
    }

    #[test]
    fn block_and_global_specs_match_the_25_widths() {
        let cfg = Ltx2TransformerConfig::ltx2_5_22b();
        let block = block_linears(&cfg, 0);
        let get = |name: &str| {
            block
                .iter()
                .find(|(p, ..)| p.ends_with(name))
                .unwrap_or_else(|| panic!("{name}"))
                .clone()
        };
        assert_eq!(get("attn1.to_q").1, 4096);
        assert_eq!(get("attn1.to_q").2, 4096);
        assert_eq!(get("attn1.to_gate_logits").2, 32);
        assert_eq!(get("ff.net.0.proj").2, 16384);
        assert!(!get("ff.net.0.proj").3, "2.5 video FFN is bias-free");
        assert!(get("audio_ff.net.0.proj").3);
        assert_eq!(get("audio_to_video_attn.to_q").1, 4096);
        assert_eq!(get("audio_to_video_attn.to_q").2, 2048);
        assert_eq!(get("video_to_audio_attn.to_out.0").2, 2048);
        let globals = global_linears(&cfg);
        assert!(globals.iter().any(|(p, ..)| p == "prompt_adaln.linear"));
        assert!(globals
            .iter()
            .any(|(p, i, o, _)| p == "proj_in" && *i == 128 && *o == 4096));
    }
}
