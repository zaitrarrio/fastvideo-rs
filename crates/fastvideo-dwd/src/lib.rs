// SPDX-License-Identifier: AGPL-3.0-or-later
//! DWD UltraFrame (`Relic-Studios/DWD-UltraFrame`: LakonLab's pi-H3 DWD
//! adapter and Relic Studios' ComfyUI node pack) on fastvideo-rs's H3 port.
//!
//! This crate is licensed AGPL-3.0-or-later, as the node pack and the adapter
//! weights it follows are: it is kept apart from the rest of fastvideo-rs, and
//! the `fastvideo` binary includes it only when built with the `dwd` feature.
//!
//! * [`convert`]: ComfyUI's single-file Ref2VA base plus the adapter's
//!   whole-tensor replacements (AdaLN, final layer, INT8 ConvRot blocks
//!   46–49) into a Diffusers-layout `transformer/` tree the H3 loader reads
//!   (curve-form AdaLN, `adaln_rank` = the table's width), and the head and
//!   LoRA pairs into their own files;
//! * [`convrot`]: INT8 ConvRot dequantization;
//! * [`head`]: the DWD pixel head (norm, feature expansion, the Sol-H3
//!   refiner, pixel projections) on `CudaTensor` ops;
//! * [`sampler`]: the pi-Flow modes;
//! * [`pipeline`]: the two-stage run with the latent upscaler.
//!
//! The same model is in h3-rs's `h3-dwd` crate (every h3 backend); this one
//! runs where fastvideo-rs's H3 runs: CUDA, and the CPU host twins its tests
//! use.

pub mod check;
pub mod convert;
pub mod convrot;
pub mod head;
pub mod pipeline;
pub mod sampler;

pub use fastvideo_cudarc::rt::tensor::{Result, TensorError};

/// A [`TensorError`] with this message.
pub fn msg(s: impl Into<String>) -> TensorError {
    TensorError::Message(s.into())
}
