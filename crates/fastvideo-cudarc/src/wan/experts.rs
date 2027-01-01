//! A Wan transformer published as one safetensors file under original Wan
//! names (`blocks.N.self_attn.q`, `head.head`), read in place: LightX2V's
//! Wan 2.2 I2V-A14B 4-step release is one such file per expert
//! (`scripts/gpu/weights-manifest.tsv`, tree `wan22-i2v-a14b-lightx2v-4step`).
//!
//! The file stays mapped ([`WeightMap::open_files`]) and answers the
//! loader's Diffusers names through an alias table made from its own keys
//! ([`diffusers_key`], the LongLive loader's renames), so a 28.6 GB expert
//! goes to the device a tensor at a time, its bf16 bits unchanged, and is
//! never copied whole into host memory. Feed the maps to
//! [`super::pipeline::WanPipeline::load_with_experts`].

use std::collections::HashMap;
use std::path::Path;

use super::longlive::diffusers_key;
use super::tensor::{Result, TensorError};
use super::weights::WeightMap;

/// Diffusers name → the file's own name, for every key of a file. A key with
/// no Diffusers name is an error (a file of another architecture, such as
/// Wan 2.1 I2V's `img_emb`, must not load with parts of it ignored), and so
/// are two keys of one name.
pub fn diffusers_aliases<'a>(
    keys: impl IntoIterator<Item = &'a str>,
) -> Result<HashMap<String, String>> {
    let mut out = HashMap::new();
    for k in keys {
        let Some(name) = diffusers_key(k)? else {
            continue;
        };
        if let Some(other) = out.insert(name.clone(), k.to_owned()) {
            return Err(TensorError::Message(format!(
                "`{k}` and `{other}` are both `{name}`"
            )));
        }
    }
    Ok(out)
}

/// `file` as a lazily read map under Diffusers names.
pub fn open_original(file: &Path) -> Result<WeightMap> {
    let in_file =
        |e: TensorError| TensorError::Message(format!("wan transformer {}: {e}", file.display()));
    let map = WeightMap::open_files(&[file.to_path_buf()]).map_err(in_file)?;
    let keys = map.lazy().map(|l| l.keys()).into_iter().flatten();
    let names = diffusers_aliases(keys).map_err(in_file)?;
    Ok(map.with_alias(move |k| names.get(k).cloned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_follow_the_files_own_keys() {
        let names = diffusers_aliases([
            "blocks.0.self_attn.q.weight",
            "blocks.0.norm3.bias",
            "head.modulation",
            "patch_embedding.weight",
        ])
        .unwrap();
        assert_eq!(
            names["blocks.0.attn1.to_q.weight"],
            "blocks.0.self_attn.q.weight"
        );
        assert_eq!(names["blocks.0.norm2.bias"], "blocks.0.norm3.bias");
        assert_eq!(names["scale_shift_table"], "head.modulation");
        assert_eq!(names["patch_embedding.weight"], "patch_embedding.weight");
        assert_eq!(names.len(), 4);
    }

    #[test]
    fn a_key_of_another_architecture_is_refused() {
        let e = diffusers_aliases(["img_emb.proj.0.weight"]).unwrap_err();
        assert!(e.to_string().contains("img_emb.proj.0.weight"), "{e}");
        let e = diffusers_aliases(["head.modulation", "model.head.modulation"]).unwrap_err();
        assert!(e.to_string().contains("scale_shift_table"), "{e}");
    }

    /// A file on disk: the loader's names read its tensors, bit for bit.
    #[test]
    fn a_file_answers_diffusers_names() {
        let dir = std::env::temp_dir().join(format!("fv-wan-experts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("high.safetensors");
        let values = [1.5f32, -2.0, 0.25, 4.0];
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
            .collect();
        let header =
            r#"{"blocks.3.ffn.0.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#;
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&bytes);
        std::fs::write(&file, out).unwrap();

        let map = open_original(&file).unwrap();
        assert!(map.has_tensor("blocks.3.ffn.net.0.proj.weight"));
        assert!(!map.has_tensor("blocks.3.attn1.to_gate_compress.weight"));
        assert_eq!(
            map.get_f32("blocks.3.ffn.net.0.proj.weight").unwrap(),
            (vec![2, 2], values.to_vec())
        );
        let e = match open_original(&dir.join("absent.safetensors")) {
            Ok(_) => panic!("opened a missing file"),
            Err(e) => e.to_string(),
        };
        assert!(e.contains("absent.safetensors"), "{e}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
