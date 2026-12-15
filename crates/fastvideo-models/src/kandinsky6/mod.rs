//! Kandinsky 6.0 Video host math for `fastvideo-cudarc::kandinsky6`.
//! See docs/ports/kandinsky6.md.
//!
//! Lane scope: Lite pi-Flow distilled (`k6_lite_distill_5s`) — CrossDiT
//! joint audio-video, Qwen2.5-VL + CLIP pooled conditioning, HunyuanVideo
//! VAE, MMAudio-style audio VAE + BigVGAN vocoder, 10 pi-Flow steps at
//! guidance exactly 1.0. Pro, base flow-matching, FastKandinsky QAD
//! NVFP4 and VSR are follow-ons; configs are shape-generic so they land
//! as presets.

pub mod checkpoint;
pub mod config;
pub mod keys;
pub mod piflow;
pub mod plan;
pub mod rope;

pub use checkpoint::{validate_checkpoint, CheckpointReport, LITE_DISTILL_FILES};
pub use config::{
    Kandinsky6AudioConfig, Kandinsky6Preset, Kandinsky6TransformerConfig, Kandinsky6VideoVaeConfig,
};
pub use keys::{expected_param_count, expected_transformer_tensors};
pub use piflow::{PiflowConfig, PiflowScheduler};
pub use plan::{Kandinsky6RequestPlan, LatentGeometry};
