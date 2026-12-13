//! Google TPU support for fastvideo-rs (ADR-0025).
//!
//! fastvideo-rs's generate path is cudarc CUDA; a TPU cannot run CUDA
//! kernels. This crate is a second runtime with its own op vocabulary:
//! StableHLO programs ([`shlo`]) compiled and run by XLA through the PJRT C
//! API ([`pjrt`]), with the TPU plugin `libtpu.so` loaded at run time.
//! Programs are whole model forwards (one DiT step is one executable), the
//! sampler stays on the host.
//!
//! Models: the Wan 2.1 T2V DiT ([`wan_dit`], [`wan`]: one forward and
//! FastWan's DMD sampler, dense or VSA), UMT5 ([`umt5`]), the Wan VAE
//! decoder ([`wan_vae`]) and TAEHV ([`taehv`]). [`pipeline`] keeps UMT5, the
//! DiT and TAEHV resident for prompt-to-RGB text-to-video (what fv-serve's
//! TPU engine and `fastvideo tpu generate` run).
//!
//! Trust: the Wan program is held to diffusers' `WanTransformer3DModel` by
//! `scripts/tpu/check_wan_dit.py` (the exported program run by XLA's CPU
//! backend through jax). A TPU result is trusted only after `fastvideo tpu
//! selftest` and the same check pass on that chip.

pub mod compile_options;
pub mod io;
pub mod pipeline;
pub mod pjrt;
pub mod selftest;
pub mod shlo;
pub mod taehv;
pub mod umt5;
pub mod vsa;
pub mod wan;
pub mod wan_dit;
pub mod wan_vae;
pub mod weights;
