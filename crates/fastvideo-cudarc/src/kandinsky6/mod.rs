//! Kandinsky 6.0 device graph (scaffold). Spec: docs/ports/kandinsky6.md.

pub mod pipeline;

pub use pipeline::{piflow_step_pair, Kandinsky6Pipeline, Kandinsky6Request};
