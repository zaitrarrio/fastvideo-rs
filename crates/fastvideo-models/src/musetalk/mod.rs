//! MuseTalk v1.5 host configs. Spec: docs/ports/musetalk.md.
//!
//! Audio-driven lip-sync (dub): speech wav + a finished clip in, the same
//! clip with the mouth region re-rendered and the speech muxed in out.
//! Upstream `TMElyralab/MuseTalk` at
//! `c7513c27150a86d8c11222a5058940269fd06196`, v1.5 weights. The device
//! port is `fastvideo_cudarc::musetalk`; this module is dims, defaults,
//! the audio-window arithmetic and the v1 bbox-override parser (there is
//! no face detector in v1 — the caller supplies final crop boxes with
//! extra_margin already included, see `preset::parse_bboxes`).
//! The device pipeline does not consume this preset yet; it is host
//! config/tests/docs (follow-up: thread it through).

pub mod preset;

pub use preset::{
    audio_window, context_tokens, num_output_frames, parse_bboxes, parse_bboxes_text,
    whisper_positions, BiSeNetConfig, MuseTalkConfig, MuseTalkPreset, UnetConfig, VaeConfig,
    WhisperConfig,
};
