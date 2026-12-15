//! Expected `transformer/diffusion_pytorch_model.safetensors` key layout.
//!
//! Derived from Diffusers `Kandinsky6Transformer3DModel` (v0.43.0)
//! module tree; the checkpoint was re-keyed to these names at export
//! (Hub commit message: "Re-key transformer state_dict for the
//! FeedForward/TimestepEmbedding/attn/dec_block/private_/ModuleList/
//! OutputHead module renames"). The GKE lane must diff this table
//! against the real safetensors header before trusting the loader —
//! that check is listed in docs/ports/kandinsky6-integration.md and
//! has NOT run yet (no weights downloaded in this lane).
//!
//! Norm layers with `elementwise_affine=False` (every AdaLN norm) have
//! no parameters and appear nowhere below. `FeedForward` is Diffusers'
//! GELU variant: `net.0.proj` + `net.2`, bias-free. Attention
//! projections are separate `to_query/to_key/to_value/out_layer`
//! linears with bias, plus per-head RMSNorm weights.

use super::config::Kandinsky6TransformerConfig;

/// One expected tensor: key and shape (row-major, PyTorch layout).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedTensor {
    pub key: String,
    pub shape: Vec<usize>,
}

impl ExpectedTensor {
    pub fn numel(&self) -> u64 {
        self.shape.iter().map(|&d| d as u64).product()
    }
}

fn push(out: &mut Vec<ExpectedTensor>, key: String, shape: &[usize]) {
    out.push(ExpectedTensor {
        key,
        shape: shape.to_vec(),
    });
}

fn linear(out: &mut Vec<ExpectedTensor>, prefix: &str, in_dim: usize, out_dim: usize, bias: bool) {
    push(out, format!("{prefix}.weight"), &[out_dim, in_dim]);
    if bias {
        push(out, format!("{prefix}.bias"), &[out_dim]);
    }
}

/// `Kandinsky6Attention`: q from `dim`, k/v from `kv_dim`, out to `dim`.
fn attention(
    out: &mut Vec<ExpectedTensor>,
    prefix: &str,
    dim: usize,
    kv_dim: usize,
    head_dim: usize,
) {
    linear(out, &format!("{prefix}.to_query"), dim, dim, true);
    linear(out, &format!("{prefix}.to_key"), kv_dim, dim, true);
    linear(out, &format!("{prefix}.to_value"), kv_dim, dim, true);
    push(out, format!("{prefix}.query_norm.weight"), &[head_dim]);
    push(out, format!("{prefix}.key_norm.weight"), &[head_dim]);
    linear(out, &format!("{prefix}.out_layer"), dim, dim, true);
}

/// `Kandinsky6Modulation`: SiLU + Linear(time_dim, num_params * width).
fn modulation(
    out: &mut Vec<ExpectedTensor>,
    prefix: &str,
    time_dim: usize,
    width: usize,
    num_params: usize,
) {
    linear(
        out,
        &format!("{prefix}.out_layer"),
        time_dim,
        num_params * width,
        true,
    );
}

fn feed_forward(out: &mut Vec<ExpectedTensor>, prefix: &str, dim: usize, ff_dim: usize) {
    push(out, format!("{prefix}.net.0.proj.weight"), &[ff_dim, dim]);
    push(out, format!("{prefix}.net.2.weight"), &[dim, ff_dim]);
}

/// One stream's decoder block container (`video_dec_block` /
/// `audio_dec_block`): 9-param modulation (self-attn, text cross-attn,
/// feed-forward; each shift/scale/gate).
fn dec_block(
    out: &mut Vec<ExpectedTensor>,
    prefix: &str,
    dim: usize,
    time_dim: usize,
    ff_dim: usize,
    head_dim: usize,
) {
    modulation(
        out,
        &format!("{prefix}.visual_modulation"),
        time_dim,
        dim,
        9,
    );
    attention(out, &format!("{prefix}.self_attention"), dim, dim, head_dim);
    attention(
        out,
        &format!("{prefix}.cross_attention"),
        dim,
        dim,
        head_dim,
    );
    feed_forward(out, &format!("{prefix}.feed_forward"), dim, ff_dim);
}

/// Every expected transformer tensor for `cfg`, in module order.
pub fn expected_transformer_tensors(cfg: &Kandinsky6TransformerConfig) -> Vec<ExpectedTensor> {
    let mut out = Vec::new();
    let (md, td, ff, hd) = (cfg.model_dim, cfg.time_dim, cfg.ff_dim, cfg.head_dim());
    let (md_a, td_a, ff_a, hd_a) = (
        cfg.model_dim_a,
        cfg.time_dim_a,
        cfg.ff_dim_a,
        cfg.head_dim_a(),
    );
    let patch = cfg.patch_volume();

    // Visual in/out.
    linear(
        &mut out,
        "visual_embeddings.in_layer",
        patch * cfg.visual_embed_in_dim(),
        md,
        true,
    );
    if cfg.visual_token_type_num_embeddings > 0 {
        push(
            &mut out,
            "visual_token_type_embeddings.weight".into(),
            &[cfg.visual_token_type_num_embeddings, md],
        );
    }
    modulation(&mut out, "out_layer.modulation", td, md, 2);
    linear(
        &mut out,
        "out_layer.out_layer",
        md,
        patch * cfg.out_visual_dim,
        true,
    );

    // Audio in/out (`audio_embeddings` is a TextEmbeddings: linear+norm).
    linear(
        &mut out,
        "audio_embeddings.in_layer",
        cfg.in_audio_dim,
        md_a,
        true,
    );
    push(&mut out, "audio_embeddings.norm.weight".into(), &[md_a]);
    push(&mut out, "audio_embeddings.norm.bias".into(), &[md_a]);
    modulation(&mut out, "audio_out_layer.modulation", td_a, md_a, 2);
    linear(
        &mut out,
        "audio_out_layer.out_layer",
        md_a,
        cfg.out_audio_dim,
        true,
    );

    // Per-stream text branches.
    for (prefix, dim, time_dim, ff_dim, head_dim) in
        [("video", md, td, ff, hd), ("audio", md_a, td_a, ff_a, hd_a)]
    {
        // TimestepEmbedding(model_dim, time_dim): linear_1 then linear_2.
        linear(
            &mut out,
            &format!("{prefix}_time_embeddings.timestep_embedder.linear_1"),
            dim,
            time_dim,
            true,
        );
        linear(
            &mut out,
            &format!("{prefix}_time_embeddings.timestep_embedder.linear_2"),
            time_dim,
            time_dim,
            true,
        );
        linear(
            &mut out,
            &format!("{prefix}_text_embeddings.in_layer"),
            cfg.in_text_dim,
            dim,
            true,
        );
        push(
            &mut out,
            format!("{prefix}_text_embeddings.norm.weight"),
            &[dim],
        );
        push(
            &mut out,
            format!("{prefix}_text_embeddings.norm.bias"),
            &[dim],
        );
        linear(
            &mut out,
            &format!("{prefix}_pooled_text_embeddings.in_layer"),
            cfg.in_text_dim2,
            time_dim,
            true,
        );
        push(
            &mut out,
            format!("{prefix}_pooled_text_embeddings.norm.weight"),
            &[time_dim],
        );
        push(
            &mut out,
            format!("{prefix}_pooled_text_embeddings.norm.bias"),
            &[time_dim],
        );
        for i in 0..cfg.num_text_blocks {
            let p = format!("{prefix}_text_transformer_blocks.{i}");
            modulation(&mut out, &format!("{p}.text_modulation"), time_dim, dim, 6);
            attention(&mut out, &format!("{p}.attn"), dim, dim, head_dim);
            feed_forward(&mut out, &format!("{p}.feed_forward"), dim, ff_dim);
        }
    }

    // Fused CrossDiT blocks.
    for i in 0..cfg.num_visual_blocks {
        let p = format!("visual_transformer_blocks.{i}");
        dec_block(&mut out, &format!("{p}.video_dec_block"), md, td, ff, hd);
        dec_block(
            &mut out,
            &format!("{p}.audio_dec_block"),
            md_a,
            td_a,
            ff_a,
            hd_a,
        );
        // va: video queries attend audio; av: audio queries attend video.
        attention(&mut out, &format!("{p}.va_cross_attention"), md, md_a, hd);
        attention(&mut out, &format!("{p}.av_cross_attention"), md_a, md, hd_a);
        if cfg.cross_gates {
            // One projection emitting [shift(dim) | scale(dim) | gate(other_dim)].
            linear(
                &mut out,
                &format!("{p}.va_modulation.out_layer"),
                td,
                2 * md + md_a,
                true,
            );
            linear(
                &mut out,
                &format!("{p}.av_modulation.out_layer"),
                td_a,
                2 * md_a + md,
                true,
            );
        } else {
            modulation(&mut out, &format!("{p}.va_modulation"), td, md, 3);
            modulation(&mut out, &format!("{p}.av_modulation"), td_a, md_a, 3);
        }
    }
    out
}

/// Total parameter count implied by the key table. For Lite distilled
/// this must equal the Hub safetensors total (3,177,988,112) — the
/// test below pins that, which cross-checks every shape above against
/// primary metadata without downloading weights.
pub fn expected_param_count(cfg: &Kandinsky6TransformerConfig) -> u64 {
    expected_transformer_tensors(cfg)
        .iter()
        .map(|t| t.numel())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kandinsky6::config::Kandinsky6Preset;

    #[test]
    fn lite_param_count_matches_hub_metadata() {
        let cfg = Kandinsky6TransformerConfig::lite_distill();
        assert_eq!(
            expected_param_count(&cfg),
            Kandinsky6Preset::LiteDistill5s.dit_params()
        );
    }

    #[test]
    fn key_spot_checks() {
        let cfg = Kandinsky6TransformerConfig::lite_distill();
        let tensors = expected_transformer_tensors(&cfg);
        let get = |k: &str| {
            tensors
                .iter()
                .find(|t| t.key == k)
                .unwrap_or_else(|| panic!("missing {k}"))
                .shape
                .clone()
        };
        // Widened pi-Flow heads: patch 4 * 160 out, 400 audio out.
        assert_eq!(get("out_layer.out_layer.weight"), vec![640, 1792]);
        assert_eq!(get("audio_out_layer.out_layer.weight"), vec![400, 896]);
        // Visual in: patch 4 * (2*16+1) = 132.
        assert_eq!(get("visual_embeddings.in_layer.weight"), vec![1792, 132]);
        // Cross-modal k/v widths.
        assert_eq!(
            get("visual_transformer_blocks.0.va_cross_attention.to_key.weight"),
            vec![1792, 896]
        );
        assert_eq!(
            get("visual_transformer_blocks.31.av_cross_attention.to_key.weight"),
            vec![896, 1792]
        );
        // cross_gates modulation widths.
        assert_eq!(
            get("visual_transformer_blocks.0.va_modulation.out_layer.weight"),
            vec![2 * 1792 + 896, 512]
        );
        assert_eq!(
            get("visual_transformer_blocks.0.av_modulation.out_layer.weight"),
            vec![2 * 896 + 1792, 512]
        );
        // No duplicate keys.
        let mut keys: Vec<&str> = tensors.iter().map(|t| t.key.as_str()).collect();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), tensors.len());
    }
}
