//! Checkpoint layout + host-side validation for the Lite distilled
//! Diffusers bundle. File sizes / sha256 are the Hub LFS metadata at
//! revision `4c487e8b4aeeb9059e5a77905aa2ddb59ec28f81` (HF API listing,
//! read 2026-12-14; no weights downloaded in this lane).
//!
//! [`validate_checkpoint`] reads only the small JSON configs and checks
//! component classes + the values the port depends on. It deliberately
//! does not open safetensors: header/key diffing against
//! [`super::keys::expected_transformer_tensors`] is a GKE-lane step
//! once weights are staged.

use std::path::Path;

use super::config::Kandinsky6TransformerConfig;
use super::piflow::PiflowConfig;

/// One weight file in the bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointFile {
    pub path: &'static str,
    pub size_bytes: u64,
    pub sha256: &'static str,
    pub role: &'static str,
}

/// Weight-bearing files of `kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers`
/// at the pinned revision. Total bundle storage on the Hub is
/// 34,285,915,861 bytes including tokenizer/assets; the DiT is
/// 6,381,599,096 bytes (~6.4 GB BF16, DiT-only reporting).
pub static LITE_DISTILL_FILES: &[CheckpointFile] = &[
    CheckpointFile {
        path: "transformer/diffusion_pytorch_model.safetensors",
        size_bytes: 6_381_599_096,
        sha256: "b1b52668561d9138d93bb4da13c9999e615bf569be9f8cf65732d54652447f53",
        role: "CrossDiT DiT (3.18B params, BF16+F32 modulation)",
    },
    CheckpointFile {
        path: "vae/diffusion_pytorch_model.safetensors",
        size_bytes: 985_943_868,
        sha256: "7c68a6295f9034a88225fbafb1f3258291a08d57a1fdb938233fa57b1b8f4883",
        role: "HunyuanVideo VAE (AutoencoderKLHunyuanVideo)",
    },
    CheckpointFile {
        path: "audio_vae/diffusion_pytorch_model.safetensors",
        size_bytes: 1_711_158_920,
        sha256: "dfccdf9d0d8d3de270a23b097400f21adb91f4ec683bdc26369cb65b08a5af87",
        role: "MMAudio-style audio VAE (MMAudioVAE, encoder+decoder)",
    },
    CheckpointFile {
        path: "vocoder/diffusion_pytorch_model.safetensors",
        size_bytes: 488_692_656,
        sha256: "abf0536824bdce8dcf8ee10b815770111f4b5d05d0122e1bab4b5719324edca7",
        role: "BigVGAN-style vocoder (MMAudioVocoder)",
    },
    CheckpointFile {
        path: "text_encoder/model-00001-of-00005.safetensors",
        size_bytes: 3_900_233_256,
        sha256: "e97b877e47fde53a6c6e77aafb36e58e91ee9d95c4a3eeac6f1b5c0e6a1c986e",
        role: "Qwen2.5-VL-7B-Instruct shard 1/5",
    },
    CheckpointFile {
        path: "text_encoder/model-00002-of-00005.safetensors",
        size_bytes: 3_864_726_320,
        sha256: "a9a300a43b4724eee2abe7c18ceb26768d0ab011eb0cad19d9bfd2476a24d024",
        role: "Qwen2.5-VL-7B-Instruct shard 2/5",
    },
    CheckpointFile {
        path: "text_encoder/model-00003-of-00005.safetensors",
        size_bytes: 3_864_726_424,
        sha256: "111223d173e00bbee81cba1216fad28668df3476706b7fd26f4d5b50f8b3a507",
        role: "Qwen2.5-VL-7B-Instruct shard 3/5",
    },
    CheckpointFile {
        path: "text_encoder/model-00004-of-00005.safetensors",
        size_bytes: 3_864_733_680,
        sha256: "ef47f634fa57d46ee134edcc09f34085a47da1e16c12a2abe0d67118be6d72ed",
        role: "Qwen2.5-VL-7B-Instruct shard 4/5",
    },
    CheckpointFile {
        path: "text_encoder/model-00005-of-00005.safetensors",
        size_bytes: 1_089_994_880,
        sha256: "0c859795ad3a627a9b95bcb762e059d5b768a4a36fdd4affeff269d93fdecc67",
        role: "Qwen2.5-VL-7B-Instruct shard 5/5",
    },
    CheckpointFile {
        path: "text_encoder_2/model.safetensors",
        size_bytes: 492_263_008,
        sha256: "5f02387099a844470dcf7e621cb0af6106bb7ce428666e3bdffbd80b777b458a",
        role: "CLIP ViT-L/14 text tower (pooled)",
    },
];

pub fn lite_distill_total_weight_bytes() -> u64 {
    LITE_DISTILL_FILES.iter().map(|f| f.size_bytes).sum()
}

/// Component classes `model_index.json` must name, in bundle order.
pub static EXPECTED_COMPONENTS: &[(&str, &str, &str)] = &[
    ("transformer", "diffusers", "Kandinsky6Transformer3DModel"),
    ("vae", "diffusers", "AutoencoderKLHunyuanVideo"),
    ("scheduler", "diffusers", "PiflowScheduler"),
    (
        "text_encoder",
        "transformers",
        "Qwen2_5_VLForConditionalGeneration",
    ),
    ("tokenizer", "transformers", "Qwen2_5_VLProcessor"),
    ("text_encoder_2", "transformers", "CLIPTextModel"),
    ("tokenizer_2", "transformers", "CLIPTokenizer"),
    ("audio_vae", "diffusers", "MMAudioVAE"),
    ("vocoder", "diffusers", "MMAudioVocoder"),
];

/// What validation found. `problems` empty means the bundle's configs
/// match the Lite distilled port exactly; missing weight files are
/// reported separately so a config-only staging still validates.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointReport {
    pub transformer: Option<Kandinsky6TransformerConfig>,
    pub scheduler: Option<PiflowConfig>,
    pub problems: Vec<String>,
    pub missing_weight_files: Vec<&'static str>,
    pub size_mismatches: Vec<String>,
}

impl CheckpointReport {
    pub fn configs_ok(&self) -> bool {
        self.problems.is_empty()
    }

    pub fn weights_complete(&self) -> bool {
        self.missing_weight_files.is_empty() && self.size_mismatches.is_empty()
    }
}

fn read_json(root: &Path, rel: &str, problems: &mut Vec<String>) -> Option<serde_json::Value> {
    let path = root.join(rel);
    match std::fs::read_to_string(&path) {
        Ok(text) => match serde_json::from_str(&text) {
            Ok(v) => Some(v),
            Err(e) => {
                problems.push(format!("{rel}: invalid JSON: {e}"));
                None
            }
        },
        Err(e) => {
            problems.push(format!("{rel}: unreadable: {e}"));
            None
        }
    }
}

fn check_eq<T: PartialEq + std::fmt::Debug>(
    problems: &mut Vec<String>,
    what: &str,
    got: Option<T>,
    want: T,
) {
    match got {
        Some(g) if g == want => {}
        Some(g) => problems.push(format!("{what}: got {g:?}, want {want:?}")),
        None => problems.push(format!("{what}: missing")),
    }
}

/// Validate a staged Lite distilled bundle directory (configs only;
/// weight presence/size checked against the pinned table, contents
/// not hashed — that is the weights-verify step at integration).
pub fn validate_checkpoint(root: &Path) -> CheckpointReport {
    let mut problems = Vec::new();

    if let Some(index) = read_json(root, "model_index.json", &mut problems) {
        check_eq(
            &mut problems,
            "model_index._class_name",
            index
                .get("_class_name")
                .and_then(|v| v.as_str())
                .map(str::to_owned),
            "Kandinsky6TI2VAPipeline".to_owned(),
        );
        for (name, lib, class) in EXPECTED_COMPONENTS {
            let got = index.get(name).and_then(|v| v.as_array()).map(|a| {
                (
                    a.first().and_then(|v| v.as_str()).unwrap_or("").to_owned(),
                    a.get(1).and_then(|v| v.as_str()).unwrap_or("").to_owned(),
                )
            });
            check_eq(
                &mut problems,
                &format!("model_index.{name}"),
                got,
                (lib.to_string(), class.to_string()),
            );
        }
    }

    let transformer = read_json(root, "transformer/config.json", &mut problems).and_then(|v| {
        match serde_json::from_value::<Kandinsky6TransformerConfig>(v) {
            Ok(cfg) => {
                if cfg != Kandinsky6TransformerConfig::lite_distill() {
                    problems.push(format!(
                        "transformer/config.json differs from Lite distilled: {cfg:?}"
                    ));
                }
                Some(cfg)
            }
            Err(e) => {
                problems.push(format!("transformer/config.json: {e}"));
                None
            }
        }
    });

    let scheduler =
        read_json(root, "scheduler/scheduler_config.json", &mut problems).and_then(|v| {
            check_eq(
                &mut problems,
                "scheduler._class_name",
                v.get("_class_name")
                    .and_then(|x| x.as_str())
                    .map(str::to_owned),
                "PiflowScheduler".to_owned(),
            );
            match serde_json::from_value::<PiflowConfig>(v) {
                Ok(cfg) => {
                    if cfg != PiflowConfig::lite_distill() {
                        problems.push(format!(
                            "scheduler/scheduler_config.json differs from Lite distilled: {cfg:?}"
                        ));
                    }
                    Some(cfg)
                }
                Err(e) => {
                    problems.push(format!("scheduler/scheduler_config.json: {e}"));
                    None
                }
            }
        });

    if let Some(vae) = read_json(root, "vae/config.json", &mut problems) {
        check_eq(
            &mut problems,
            "vae._class_name",
            vae.get("_class_name")
                .and_then(|v| v.as_str())
                .map(str::to_owned),
            "AutoencoderKLHunyuanVideo".to_owned(),
        );
        check_eq(
            &mut problems,
            "vae.latent_channels",
            vae.get("latent_channels").and_then(|v| v.as_u64()),
            16,
        );
        check_eq(
            &mut problems,
            "vae.scaling_factor",
            vae.get("scaling_factor").and_then(|v| v.as_f64()),
            0.476986,
        );
    }
    if let Some(av) = read_json(root, "audio_vae/config.json", &mut problems) {
        check_eq(
            &mut problems,
            "audio_vae._class_name",
            av.get("_class_name")
                .and_then(|v| v.as_str())
                .map(str::to_owned),
            "MMAudioVAE".to_owned(),
        );
        check_eq(
            &mut problems,
            "audio_vae.sample_rate",
            av.get("sample_rate").and_then(|v| v.as_u64()),
            44_100,
        );
        check_eq(
            &mut problems,
            "audio_vae.scaling_factor",
            av.get("scaling_factor").and_then(|v| v.as_f64()),
            0.417,
        );
    }
    if let Some(voc) = read_json(root, "vocoder/config.json", &mut problems) {
        check_eq(
            &mut problems,
            "vocoder._class_name",
            voc.get("_class_name")
                .and_then(|v| v.as_str())
                .map(str::to_owned),
            "MMAudioVocoder".to_owned(),
        );
    }
    if let Some(te) = read_json(root, "text_encoder/config.json", &mut problems) {
        check_eq(
            &mut problems,
            "text_encoder.hidden_size",
            te.get("hidden_size").and_then(|v| v.as_u64()),
            3584,
        );
    }
    if let Some(te2) = read_json(root, "text_encoder_2/config.json", &mut problems) {
        check_eq(
            &mut problems,
            "text_encoder_2.hidden_size",
            te2.get("hidden_size").and_then(|v| v.as_u64()),
            768,
        );
    }

    let mut missing = Vec::new();
    let mut size_mismatches = Vec::new();
    for f in LITE_DISTILL_FILES {
        match std::fs::metadata(root.join(f.path)) {
            Ok(m) if m.len() == f.size_bytes => {}
            Ok(m) => size_mismatches.push(format!(
                "{}: {} bytes, want {}",
                f.path,
                m.len(),
                f.size_bytes
            )),
            Err(_) => missing.push(f.path),
        }
    }

    CheckpointReport {
        transformer,
        scheduler,
        problems,
        missing_weight_files: missing,
        size_mismatches,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_table_totals() {
        // DiT + VAEs + vocoder + Qwen shards + CLIP.
        assert_eq!(LITE_DISTILL_FILES.len(), 10);
        assert_eq!(lite_distill_total_weight_bytes(), 26_644_072_108);
    }

    #[test]
    fn missing_bundle_reports_problems() {
        let report = validate_checkpoint(Path::new("/nonexistent-kandinsky6"));
        assert!(!report.configs_ok());
        assert_eq!(report.missing_weight_files.len(), LITE_DISTILL_FILES.len());
    }
}
