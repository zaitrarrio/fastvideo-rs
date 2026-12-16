//! MuseTalk v1.5 lip-sync (TMElyralab/MuseTalk): speech WAV + face video
//! -> mouth re-rendered per frame, speech muxed as AAC. Sidecar-first,
//! mirroring MMAudio; spec in `docs/ports/musetalk.md`.
//!
//! Pipeline: Whisper-tiny encoder hidden states (all 5 layers) windowed
//! to `[50, 384]` audio tokens per frame -> SD-VAE encode of the masked
//! and full 256 face crop -> UNet single step at t=0 (audio cross-
//! attention) -> VAE decode -> BiSeNet jaw-mask blend into the frame.
//!
//! **v1 detector gap, plainly:** there is no DWPose/S3FD/YuNet face
//! detector in this port. Callers supply face bboxes explicitly
//! (`MuseTalkRequest::bboxes`, or `FASTVIDEO_MUSETALK_BBOX` for the
//! sidecar); empty/missing bboxes are a loud error. Bbox quality drives
//! mouth openness upstream, so boxes should be upstream-style landmark
//! extents computed offline. A detector port is a follow-up milestone,
//! and its output will not be claimed at upstream parity without the
//! bbox-IoU gate in the port doc.
//!
//! Documented deviations from upstream inference: VAE latent mode instead
//! of stochastic `sample()`; Lanczos-3 instead of cv2 Lanczos4 for the
//! 256 crop; windowed-sinc resample instead of librosa/soxr; regenerated
//! Slaney mel filterbank; degenerate bboxes error instead of upstream's
//! frame-misaligning skip. Errors are the shared
//! `crate::wan::pipeline::{PipelineError, Result}`, as in MMAudio.

pub mod audio;
pub mod bisenet;
pub mod blend;
mod layers;
pub mod pipeline;
#[cfg(test)]
mod reference_tests;
pub mod sidecar;
pub mod unet;
pub mod vae;
pub mod whisper;

pub use pipeline::{MuseTalkOutput, MuseTalkPipeline, MuseTalkRequest};
pub use sidecar::{requested, run_on_mp4, weights_root, SidecarReport};
