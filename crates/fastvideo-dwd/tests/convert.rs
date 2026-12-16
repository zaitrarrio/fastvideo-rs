// SPDX-License-Identifier: AGPL-3.0-or-later
//! The converter on a synthetic ComfyUI base and adapter: names, row parts,
//! replacements (int8 ConvRot ones dequantized), the LoRA and head files.

use std::collections::HashMap;
use std::path::Path;

use fastvideo_dwd::convert::{convert, HEAD_FILE, LORA_FILE};
use fastvideo_loader::LazyStore;
use safetensors::tensor::{Dtype, TensorView};

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn write(path: &Path, tensors: &[(&str, Dtype, Vec<usize>, Vec<u8>)]) {
    let views: HashMap<String, TensorView<'_>> = tensors
        .iter()
        .map(|(k, d, s, b)| (k.to_string(), TensorView::new(*d, s.clone(), b).unwrap()))
        .collect();
    safetensors::serialize_to_file(&views, None, path).unwrap();
}

fn ramp(n: usize, k: f32) -> Vec<f32> {
    (0..n).map(|i| (i as f32 * 0.37 + k).sin()).collect()
}

fn read(store: &LazyStore, k: &str) -> (Vec<usize>, Vec<f32>) {
    store.to_f32(k).unwrap()
}

#[test]
fn converts_a_comfy_base_with_the_adapter() {
    let dir = std::env::temp_dir().join(format!("fv-dwd-convert-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (d, inner, ff) = (4usize, 6usize, 8usize);
    let qkv = ramp(3 * inner * d, 0.1);
    let fc1 = ramp(2 * ff * d, 0.2);
    let fc1_b = ramp(2 * ff, 0.3);
    let out_w = ramp(d * inner, 0.4);
    let table = ramp(5 * 2, 0.5);
    let base = dir.join("base.safetensors");
    write(
        &base,
        &[
            (
                "video_patch_proj.weight",
                Dtype::F32,
                vec![d, 3],
                f32s(&ramp(d * 3, 0.0)),
            ),
            ("adaln_t_table", Dtype::F32, vec![5, 2], f32s(&table)),
            (
                "blocks.0.attn.qkv_proj.weight",
                Dtype::F32,
                vec![3 * inner, d],
                f32s(&qkv),
            ),
            (
                "blocks.0.attn.out_proj.weight",
                Dtype::F32,
                vec![d, inner],
                f32s(&out_w),
            ),
            (
                "blocks.0.mlp.fc1.weight",
                Dtype::F32,
                vec![2 * ff, d],
                f32s(&fc1),
            ),
            (
                "blocks.0.mlp.fc1.bias",
                Dtype::F32,
                vec![2 * ff],
                f32s(&fc1_b),
            ),
            (
                "blocks.0.adaln_proj.linear.weight",
                Dtype::F32,
                vec![18, 2],
                f32s(&ramp(36, 0.6)),
            ),
            (
                "final_layer.video_out.weight",
                Dtype::F32,
                vec![3, d],
                f32s(&ramp(3 * d, 0.7)),
            ),
        ],
    );
    // The adapter: a replaced AdaLN, an int8 (no rotation) out_proj, LoRA, head.
    let adaln = ramp(36, 1.6);
    let q: Vec<u8> = (0..d * inner).map(|i| (i as i8 - 12) as u8).collect();
    let scale: Vec<f32> = (0..d).map(|r| 0.01 * (r + 1) as f32).collect();
    let marker = br#"{"format":"int8_tensorwise"}"#.to_vec();
    let adapter = dir.join("dwd.safetensors");
    write(
        &adapter,
        &[
            (
                "blocks.0.adaln_proj.linear.weight",
                Dtype::F32,
                vec![18, 2],
                f32s(&adaln),
            ),
            (
                "blocks.0.attn.out_proj.weight",
                Dtype::I8,
                vec![d, inner],
                q.clone(),
            ),
            (
                "blocks.0.attn.out_proj.weight_scale",
                Dtype::F32,
                vec![d, 1],
                f32s(&scale),
            ),
            (
                "blocks.0.attn.out_proj.comfy_quant",
                Dtype::U8,
                vec![marker.len()],
                marker,
            ),
            (
                "blocks.0.mlp.fc2.lora_A.weight",
                Dtype::F32,
                vec![2, ff],
                f32s(&ramp(2 * ff, 2.0)),
            ),
            (
                "blocks.0.mlp.fc2.lora_B.weight",
                Dtype::F32,
                vec![d, 2],
                f32s(&ramp(2 * d, 2.1)),
            ),
            (
                "dwd_norm_out.linear.weight",
                Dtype::F32,
                vec![2 * d, 2],
                f32s(&ramp(4 * d, 2.2)),
            ),
        ],
    );
    let out = dir.join("out");
    let c = convert(&base, &adapter, &out).unwrap();
    assert_eq!(
        (c.adaln_rank, c.replaced, c.lora_tensors, c.head_tensors),
        (2, 2, 2, 1)
    );
    let t = LazyStore::open(&c.transformer).unwrap();
    // Fused QKV → row thirds.
    let (s, v) = read(&t, "transformer_blocks.0.attn.to_k.weight");
    assert_eq!(s, vec![inner, d]);
    assert_eq!(v, qkv[inner * d..2 * inner * d]);
    // fc1 [gate | value] → [value | gate], weight and bias.
    let (_, v) = read(&t, "transformer_blocks.0.ff.net.0.proj.weight");
    assert_eq!(v, [&fc1[ff * d..], &fc1[..ff * d]].concat());
    let (_, v) = read(&t, "transformer_blocks.0.ff.net.0.proj.bias");
    assert_eq!(v, [&fc1_b[ff..], &fc1_b[..ff]].concat());
    // Replacements: AdaLN as stored, int8 dequantized to bf16.
    let (_, v) = read(&t, "transformer_blocks.0.adaln_proj.linear.weight");
    assert_eq!(v, adaln);
    let (_, v) = read(&t, "transformer_blocks.0.attn.to_out.0.weight");
    for (i, got) in v.iter().enumerate() {
        let want = f32::from(q[i] as i8) * scale[i / inner];
        assert!(
            (got - want).abs() <= want.abs() / 128.0,
            "{i}: {got} vs {want}"
        );
    }
    // Kept as they are.
    let (_, v) = read(&t, "adaln_t_table");
    assert_eq!(v, table);
    assert!(t.contains("proj_in.weight") && t.contains("proj_out.weight"));
    let cfg: serde_json::Value =
        serde_json::from_slice(&std::fs::read(c.transformer.join("config.json")).unwrap()).unwrap();
    assert_eq!(
        (cfg["adaln_rank"].as_u64(), cfg["num_layers"].as_u64()),
        (Some(2), Some(1))
    );
    // The LoRA pairs and the head in their own files.
    let l = LazyStore::open_files(&[out.join(LORA_FILE)]).unwrap();
    assert!(l.contains("blocks.0.mlp.fc2.lora_A.weight") && l.len() == 2);
    let h = LazyStore::open_files(&[out.join(HEAD_FILE)]).unwrap();
    assert!(h.contains("dwd_norm_out.linear.weight") && h.len() == 1);

    // An adapter for another model is refused.
    write(
        &adapter,
        &[(
            "blocks.9.attn.out_proj.weight",
            Dtype::F32,
            vec![d, inner],
            f32s(&out_w),
        )],
    );
    let err = convert(&base, &adapter, &dir.join("out2"))
        .unwrap_err()
        .to_string();
    assert!(err.contains("replace nothing"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}
