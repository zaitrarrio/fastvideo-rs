// SPDX-License-Identifier: AGPL-3.0-or-later
//! ComfyUI's single-file MiniMax-H3 base plus the DWD adapter → the trees
//! fastvideo-rs's H3 loader and [`crate::pipeline`] read.
//!
//! `DWD_Ultraframe.safetensors` (ComfyUI names, the curve-form Ref2VA base's
//! layout) carries:
//!
//! * whole replacements the node pack applies as `"set"` patches at
//!   strength 1: every block's `adaln_proj.linear`, the final layer's
//!   `norm`, `adaln_proj.linear` and `video_out`, and blocks 46–49's
//!   `attn.out_proj` / `mlp.fc1` / `mlp.fc2` as `int8_tensorwise` + ConvRot
//!   (`.weight` I8, `.weight_scale` F32 `[out, 1]`, `.comfy_quant` JSON);
//!   they are written into the converted DiT ([`crate::convrot`] for the
//!   int8 ones, stored as bf16, the base's biases kept);
//! * rank-64 LoRA pairs (`<module>.lora_A.weight` / `.lora_B.weight`, alpha
//!   = rank) on blocks 0–45: copied as they are into `dwd_lora.safetensors`,
//!   which the H3 loader takes as a ComfyUI-layout LoRA
//!   (`H3PipelineOptions::lora`, an unmerged branch at the adapter strength);
//! * the pixel head (`dwd_pixel_refiner.*`, `dwd_norm_out.*`): copied into
//!   `dwd_head.safetensors` ([`crate::head::DwdHead`]).
//!
//! The DiT goes to `<out>/transformer/` in Diffusers names (fused
//! `qkv_proj` → row thirds `to_q/k/v`, `mlp.fc1` `[gate | value]` →
//! `ff.net.0.proj` `[value | gate]`, …) with `adaln_t_table` kept and a
//! `config.json` naming its width as `adaln_rank`: the loader's curve-form
//! AdaLN. Tensors keep their stored dtype (bytes copied) except dequantized
//! ones. Everything is written under `.part` names and renamed when whole.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use fastvideo_loader::{LazyDType, LazyStore, SafetensorsWriter, TensorSpec};

use crate::{convrot, msg, Result};

pub const LORA_FILE: &str = "dwd_lora.safetensors";
pub const HEAD_FILE: &str = "dwd_head.safetensors";
pub const DIT_FILE: &str = "diffusion_pytorch_model.safetensors";
pub const CURVE_KEY: &str = "adaln_t_table";

/// How a ComfyUI tensor's rows land on a Diffusers tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Whole,
    /// Row third `i` (fused `qkv_proj` → `to_q` / `to_k` / `to_v`).
    Third(usize),
    /// The two row halves swapped (`mlp.fc1` ↔ `ff.net.0.proj`).
    SwapHalves,
}

/// What a key of the adapter file is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyKind {
    Lora,
    Head,
    Replace,
    /// `weight_scale` / `comfy_quant` of an int8 tensor.
    QuantPart,
}

pub fn key_kind(name: &str) -> KeyKind {
    if name.contains(".lora_A.")
        || name.contains(".lora_B.")
        || name.contains(".lora_down.")
        || name.contains(".lora_up.")
    {
        KeyKind::Lora
    } else if name.starts_with("dwd_pixel_refiner.") || name.starts_with("dwd_norm_out.") {
        KeyKind::Head
    } else if name.ends_with(".weight_scale")
        || name.ends_with(".weight_scale_2")
        || name.ends_with(".comfy_quant")
    {
        KeyKind::QuantPart
    } else {
        KeyKind::Replace
    }
}

/// The Diffusers tensors a ComfyUI key becomes (H3's `comfy_h3_key`,
/// inverted).
pub fn diffusers_keys(k: &str) -> Vec<(String, Part)> {
    let fixed = [
        ("video_patch_proj.", "proj_in."),
        ("audio_patch_proj.", "audio_proj_in."),
        ("condition_proj.", "context_embedder."),
        ("final_layer.video_out.", "proj_out."),
        ("final_layer.audio_out.", "audio_proj_out."),
        ("final_layer.adaln_proj.linear.", "norm_out.linear."),
        ("final_layer.norm.", "norm_out.norm."),
    ];
    for (c, d) in fixed {
        if let Some(rest) = k.strip_prefix(c) {
            return vec![(format!("{d}{rest}"), Part::Whole)];
        }
    }
    let (prefix, rest) = if let Some(r) = k.strip_prefix("blocks.") {
        ("transformer_blocks.", r)
    } else if let Some(r) = k.strip_prefix("token_refiner.blocks.") {
        ("token_refiner.refiner_blocks.", r)
    } else {
        return vec![(k.to_string(), Part::Whole)];
    };
    let Some((n, field)) = rest.split_once('.') else {
        return vec![(k.to_string(), Part::Whole)];
    };
    let p = format!("{prefix}{n}.");
    let (module, leaf) = field.rsplit_once('.').unwrap_or((field, ""));
    let leaf = if leaf.is_empty() {
        String::new()
    } else {
        format!(".{leaf}")
    };
    match module {
        "attn.qkv_proj" => ["to_q", "to_k", "to_v"]
            .iter()
            .enumerate()
            .map(|(i, x)| (format!("{p}attn.{x}{leaf}"), Part::Third(i)))
            .collect(),
        "attn.out_proj" => vec![(format!("{p}attn.to_out.0{leaf}"), Part::Whole)],
        "attn.q_norm" => vec![(format!("{p}attn.norm_q{leaf}"), Part::Whole)],
        "attn.k_norm" => vec![(format!("{p}attn.norm_k{leaf}"), Part::Whole)],
        "mlp.fc1" => vec![(format!("{p}ff.net.0.proj{leaf}"), Part::SwapHalves)],
        "mlp.fc2" => vec![(format!("{p}ff.net.2{leaf}"), Part::Whole)],
        _ => vec![(format!("{p}{field}"), Part::Whole)],
    }
}

/// Rows of `bytes` (`rows` of them) for `part`.
fn part_bytes(bytes: &[u8], rows: usize, part: Part) -> Result<Vec<u8>> {
    if rows == 0 || !bytes.len().is_multiple_of(rows) {
        return Err(msg(format!("{} bytes over {rows} rows", bytes.len())));
    }
    let per = bytes.len() / rows;
    Ok(match part {
        Part::Whole => bytes.to_vec(),
        Part::Third(i) => {
            if !rows.is_multiple_of(3) {
                return Err(msg(format!("{rows} rows are not three parts")));
            }
            let n = rows / 3;
            bytes[i * n * per..(i + 1) * n * per].to_vec()
        }
        Part::SwapHalves => {
            if !rows.is_multiple_of(2) {
                return Err(msg(format!("{rows} rows are not two halves")));
            }
            let h = rows / 2;
            [&bytes[h * per..], &bytes[..h * per]].concat()
        }
    })
}

fn part_shape(shape: &[usize], part: Part) -> Vec<usize> {
    let mut s = shape.to_vec();
    if let (Part::Third(_), Some(r)) = (part, s.first_mut()) {
        *r /= 3;
    }
    s
}

fn open(path: &Path) -> Result<LazyStore> {
    LazyStore::open_files(&[path.to_path_buf()]).map_err(|e| msg(e.to_string()))
}

/// A stored tensor, whole: `(dtype, shape, little-endian bytes)`; an int8
/// `comfy_quant` linear is dequantized (ConvRot when marked) to bf16.
fn stored(store: &LazyStore, k: &str) -> Result<(LazyDType, Vec<usize>, Vec<u8>)> {
    let view = store.view(k).map_err(|e| msg(e.to_string()))?;
    match view.dtype {
        LazyDType::F32 | LazyDType::F16 | LazyDType::BF16 => {
            return Ok((view.dtype.clone(), view.shape.to_vec(), view.bytes.to_vec()))
        }
        LazyDType::I8 => {}
        other => {
            return Err(msg(format!(
                "`{k}` is {}: convert from a bf16 / f16 / f32 base (only int8_tensorwise is dequantized)",
                other.as_str()
            )))
        }
    }
    let base = k
        .strip_suffix(".weight")
        .ok_or_else(|| msg(format!("`{k}`: int8 tensor that is not a linear weight")))?;
    let [rows, cols] = view.shape[..] else {
        return Err(msg(format!("`{k}`: int8 weight of shape {:?}", view.shape)));
    };
    let marker = store
        .view(&format!("{base}.comfy_quant"))
        .map_err(|e| msg(e.to_string()))?;
    let m: serde_json::Value = serde_json::from_slice(marker.bytes)
        .map_err(|e| msg(format!("`{base}.comfy_quant`: {e}")))?;
    if m.get("format").and_then(|v| v.as_str()) != Some("int8_tensorwise") {
        return Err(msg(format!(
            "`{k}`: comfy_quant format {:?}, expected int8_tensorwise",
            m.get("format")
        )));
    }
    let rotation = (m.get("convrot").and_then(|v| v.as_bool()) == Some(true)).then(|| {
        m.get("convrot_groupsize")
            .and_then(|v| v.as_u64())
            .unwrap_or(256) as usize
    });
    let (sshape, scale) = store
        .to_f32(&format!("{base}.weight_scale"))
        .map_err(|e| msg(e.to_string()))?;
    if sshape.iter().product::<usize>() != rows {
        return Err(msg(format!(
            "`{base}.weight_scale` is {sshape:?} for {rows} rows"
        )));
    }
    let q: Vec<i8> = view.bytes.iter().map(|&b| b as i8).collect();
    let w = convrot::dequantize(&q, &scale, rows, cols, rotation)?;
    let bytes = w
        .iter()
        .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
        .collect();
    Ok((LazyDType::BF16, vec![rows, cols], bytes))
}

/// The dtype / shape [`stored`] gives without reading the data.
fn stored_spec(store: &LazyStore, k: &str) -> Result<(LazyDType, Vec<usize>)> {
    let view = store.view(k).map_err(|e| msg(e.to_string()))?;
    Ok(match view.dtype {
        LazyDType::I8 => (LazyDType::BF16, view.shape.to_vec()),
        d => (d.clone(), view.shape.to_vec()),
    })
}

/// What [`convert`] wrote.
#[derive(Debug, Clone)]
pub struct Converted {
    pub transformer: PathBuf,
    pub lora: PathBuf,
    pub head: PathBuf,
    /// The curve table's width (`adaln_rank`).
    pub adaln_rank: usize,
    pub tensors: usize,
    pub replaced: usize,
    pub lora_tensors: usize,
    pub head_tensors: usize,
}

/// Convert `base` (ComfyUI's curve-form single-file H3 DiT) with `adapter`
/// (DWD UltraFrame's file) into `out`.
pub fn convert(base: &Path, adapter: &Path, out: &Path) -> Result<Converted> {
    let b = open(base)?;
    let a = open(adapter)?;
    if !b.contains("video_patch_proj.weight") || !b.contains("blocks.0.attn.qkv_proj.weight") {
        return Err(msg(format!(
            "{}: not a ComfyUI single-file H3 checkpoint (no video_patch_proj / blocks.0.attn.qkv_proj)",
            base.display()
        )));
    }
    let curve = b.view(CURVE_KEY).map_err(|_| {
        msg(format!(
            "{}: no {CURVE_KEY} (not the curve form)",
            base.display()
        ))
    })?;
    let [_, adaln_rank] = curve.shape[..] else {
        return Err(msg(format!("{CURVE_KEY} is {:?}", curve.shape)));
    };

    // Plan: every base tensor under its Diffusers name(s), with the adapter's
    // replacement when it has one.
    let mut base_keys: Vec<&str> = b
        .keys()
        .filter(|k| key_kind(k) != KeyKind::QuantPart)
        .collect();
    base_keys.sort_unstable_by(|x, y| fastvideo_loader::natural_cmp(x, y));
    let mut used = BTreeSet::new();
    let mut plan: Vec<(String, Part, String, bool)> = Vec::new();
    for &k in &base_keys {
        let replace = key_kind(k) == KeyKind::Replace && a.contains(k);
        if replace {
            used.insert(k.to_string());
        }
        for (d, part) in diffusers_keys(k) {
            plan.push((d, part, k.to_string(), replace));
        }
    }
    let unknown: Vec<&str> = a
        .keys()
        .filter(|k| match key_kind(k) {
            KeyKind::Replace => !used.contains(*k),
            KeyKind::QuantPart => {
                let stem = k.rsplit_once('.').map_or("", |(s, _)| s);
                !a.contains(&format!("{stem}.weight"))
            }
            _ => false,
        })
        .collect();
    if !unknown.is_empty() {
        return Err(msg(format!(
            "{}: {} tensors replace nothing in the base (another model's adapter?): {:?}",
            adapter.display(),
            unknown.len(),
            &unknown[..unknown.len().min(8)]
        )));
    }

    let mut specs = Vec::with_capacity(plan.len());
    for (d, part, k, replace) in &plan {
        let src = if *replace { &a } else { &b };
        let (dtype, shape) = stored_spec(src, k)?;
        if *replace {
            let (_, bshape) = stored_spec(&b, k)?;
            let squeeze = |s: &[usize]| s.iter().copied().filter(|&x| x != 1).collect::<Vec<_>>();
            if squeeze(&bshape) != squeeze(&shape) {
                return Err(msg(format!(
                    "adapter `{k}` is {shape:?}, the base's {bshape:?}"
                )));
            }
        }
        specs.push(TensorSpec::new(d.clone(), dtype, part_shape(&shape, *part)));
    }
    let tdir = out.join("transformer");
    std::fs::create_dir_all(&tdir).map_err(|e| msg(format!("{}: {e}", tdir.display())))?;
    let src_name = |p: &Path| {
        p.file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
    };
    let note = format!(
        "fastvideo-dwd convert: {} with the whole-tensor replacements of {}",
        src_name(base),
        src_name(adapter)
    );
    let mut w = SafetensorsWriter::create(
        &tdir.join(DIT_FILE),
        &specs,
        &[("format", "pt"), ("source", &note)],
    )
    .map_err(|e| msg(e.to_string()))?;
    let mut last: Option<(String, bool, Vec<usize>, Vec<u8>)> = None;
    for (d, part, k, replace) in &plan {
        // A fused tensor feeds three Diffusers tensors: read it once.
        let hit = matches!(&last, Some((lk, lr, _, _)) if lk == k && lr == replace);
        if !hit {
            let (_, shape, bytes) = stored(if *replace { &a } else { &b }, k)?;
            last = Some((k.clone(), *replace, shape, bytes));
        }
        let (_, _, shape, bytes) = last.as_ref().ok_or_else(|| msg("convert: no tensor"))?;
        let rows = shape.first().copied().unwrap_or(1);
        w.write(d, &part_bytes(bytes, rows, *part)?)
            .map_err(|e| msg(e.to_string()))?;
    }
    w.finish().map_err(|e| msg(e.to_string()))?;
    let layers = base_keys
        .iter()
        .filter_map(|k| k.strip_prefix("blocks."))
        .filter_map(|r| r.split('.').next()?.parse::<usize>().ok())
        .max()
        .map_or(0, |m| m + 1);
    let config = serde_json::json!({
        "_class_name": "MiniMaxH3Transformer3DModel",
        "_fastvideo_dwd": note,
        "num_layers": layers,
        "adaln_rank": adaln_rank,
    });
    let cfg_path = tdir.join("config.json");
    let part = tdir.join("config.json.part");
    std::fs::write(
        &part,
        serde_json::to_vec_pretty(&config).map_err(|e| msg(e.to_string()))?,
    )
    .and_then(|()| std::fs::rename(&part, &cfg_path))
    .map_err(|e| msg(format!("{}: {e}", cfg_path.display())))?;

    // The LoRA pairs and the head, copied.
    let copy = |kind: KeyKind, path: &Path| -> Result<usize> {
        let mut keys: Vec<&str> = a.keys().filter(|k| key_kind(k) == kind).collect();
        keys.sort_unstable_by(|x, y| fastvideo_loader::natural_cmp(x, y));
        let specs = keys
            .iter()
            .map(|k| {
                let v = a.view(k).map_err(|e| msg(e.to_string()))?;
                Ok(TensorSpec::new(*k, v.dtype.clone(), v.shape.to_vec()))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut w = SafetensorsWriter::create(path, &specs, &[("format", "pt"), ("source", &note)])
            .map_err(|e| msg(e.to_string()))?;
        for k in &keys {
            let v = a.view(k).map_err(|e| msg(e.to_string()))?;
            w.write(k, v.bytes).map_err(|e| msg(e.to_string()))?;
        }
        w.finish().map_err(|e| msg(e.to_string()))?;
        Ok(keys.len())
    };
    let lora = out.join(LORA_FILE);
    let head = out.join(HEAD_FILE);
    let lora_tensors = copy(KeyKind::Lora, &lora)?;
    let head_tensors = copy(KeyKind::Head, &head)?;
    Ok(Converted {
        transformer: tdir,
        lora,
        head,
        adaln_rank,
        tensors: specs.len(),
        replaced: used.len(),
        lora_tensors,
        head_tensors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comfy_keys_map_to_diffusers() {
        assert_eq!(
            diffusers_keys("blocks.3.attn.qkv_proj.weight"),
            vec![
                (
                    "transformer_blocks.3.attn.to_q.weight".into(),
                    Part::Third(0)
                ),
                (
                    "transformer_blocks.3.attn.to_k.weight".into(),
                    Part::Third(1)
                ),
                (
                    "transformer_blocks.3.attn.to_v.weight".into(),
                    Part::Third(2)
                ),
            ]
        );
        assert_eq!(
            diffusers_keys("blocks.0.mlp.fc1.bias"),
            vec![(
                "transformer_blocks.0.ff.net.0.proj.bias".into(),
                Part::SwapHalves
            )]
        );
        assert_eq!(
            diffusers_keys("token_refiner.blocks.1.attn.out_proj.weight"),
            vec![(
                "token_refiner.refiner_blocks.1.attn.to_out.0.weight".into(),
                Part::Whole
            )]
        );
        assert_eq!(
            diffusers_keys("final_layer.adaln_proj.linear.weight"),
            vec![("norm_out.linear.weight".into(), Part::Whole)]
        );
        assert_eq!(
            diffusers_keys("blocks.7.adaln_proj.linear.bias"),
            vec![(
                "transformer_blocks.7.adaln_proj.linear.bias".into(),
                Part::Whole
            )]
        );
        assert_eq!(
            diffusers_keys(CURVE_KEY),
            vec![(CURVE_KEY.into(), Part::Whole)]
        );
        assert_eq!(key_kind("blocks.0.mlp.fc1.lora_A.weight"), KeyKind::Lora);
        assert_eq!(key_kind("dwd_pixel_refiner.proj_out.weight"), KeyKind::Head);
        assert_eq!(
            key_kind("blocks.46.mlp.fc1.weight_scale"),
            KeyKind::QuantPart
        );
    }

    #[test]
    fn parts_slice_rows() {
        let b: Vec<u8> = (0..12).collect();
        assert_eq!(part_bytes(&b, 6, Part::Third(1)).unwrap(), vec![4, 5, 6, 7]);
        assert_eq!(
            part_bytes(&b, 6, Part::SwapHalves).unwrap(),
            vec![6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5]
        );
    }
}
