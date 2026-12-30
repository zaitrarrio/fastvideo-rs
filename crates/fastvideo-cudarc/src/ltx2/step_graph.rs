//! CUDA graphs of the LTX graph-schedule denoise steps
//! (`ltx25-distill-graph-nvfp4`): one captured graph per step
//! (transformer forward + Euler update on persistent slots), captured
//! on the first request of a shape and replayed for later ones — the
//! Python recipe captures the transformer forward and asserts graph
//! replays == steps, so the first request here already launches
//! graphs (after one discarded warmup forward that warms lazy kernel
//! and GEMM-plan setup outside the capture).
//!
//! No silent fallback: a capture failure, an escaped allocation, or a
//! transformer state that would not replay faithfully
//! ([`Ltx2Transformer::graph_capture_blocker`]) is an error naming
//! the explicit opt-out (`FASTVIDEO_LTX2_GRAPHS=0`, eager Euler on
//! the same sigmas). This differs from the H3 cache, which gives up
//! to eager; the graph variant's contract is graphs or a named error.
//!
//! GPU-unverified until the pilot: no GPU was available where this
//! was written. The pilot must check capture on the first request,
//! replay on the second same-shape request, escaped == 0, and
//! graph-vs-eager output closeness before any timing claim.
//!
//! [`Ltx2Transformer::graph_capture_blocker`]: super::transformer::Ltx2Transformer::graph_capture_blocker

use fastvideo_models::ltx2::Ltx2Schedule;

#[cfg(feature = "cuda")]
use super::pipeline::StepObserver;
use super::transformer::TextConditioning;
#[cfg(feature = "cuda")]
use crate::wan::pipeline::{PipelineError, Result};

/// What a captured step depends on beside its inputs' values: the
/// latent grid, the audio token count, the text conditioning shapes,
/// the frame rate (the rope tables), and the schedule's sigmas. Two
/// requests with an equal key run the same kernels with the same
/// arguments, so a graph of one replays for the other (the slots and
/// ropes are refilled/kept per key).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphKey {
    pub grid: [usize; 3],
    pub audio_tokens: usize,
    pub text_video_shape: Vec<usize>,
    pub text_audio_shape: Vec<usize>,
    pub frame_rate_bits: u32,
    pub sigma_bits: Vec<u64>,
}

impl GraphKey {
    pub fn new(
        grid: [usize; 3],
        audio_tokens: usize,
        text: &TextConditioning,
        frame_rate: f32,
        schedule: &Ltx2Schedule,
    ) -> Self {
        Self {
            grid,
            audio_tokens,
            text_video_shape: text.video.shape.clone(),
            text_audio_shape: text.audio.shape.clone(),
            frame_rate_bits: frame_rate.to_bits(),
            sigma_bits: schedule.sigmas.iter().map(|s| s.to_bits()).collect(),
        }
    }
}

#[cfg(feature = "cuda")]
pub use imp::LtxGraphs;

#[cfg(not(feature = "cuda"))]
pub struct LtxGraphs;

#[cfg(feature = "cuda")]
mod imp {
    use std::time::Instant;

    use fastvideo_models::ltx2::Ltx2Schedule;

    use super::{GraphKey, PipelineError, Result, StepObserver};
    use crate::ltx2::pipeline::{euler_update, LatentState};
    use crate::ltx2::transformer::{Ltx2Stage2Attn, Ltx2Transformer, Ropes, TextConditioning};
    use crate::rt::graph::{assign, duplicate, Graph, GraphStream};
    use crate::rt::tensor::{CudaTensor, TensorError};

    /// Request shapes kept (each holds a graph per step, its slots and
    /// its ropes), as in the H3 cache: graph memory is the bound.
    const MAX_KEYS: usize = 2;

    fn err(s: impl Into<String>) -> PipelineError {
        PipelineError::Message(format!(
            "{} (FASTVIDEO_LTX2_GRAPHS=0 runs the graph schedule eager)",
            s.into()
        ))
    }

    fn tensor_err(e: impl std::fmt::Display) -> TensorError {
        TensorError::Message(e.to_string())
    }

    /// The persistent buffers a step graph reads and writes: the text
    /// conditioning and the latents, refilled in place per request;
    /// each step reads the latents and overwrites them with the next
    /// step's.
    struct Slots {
        text_video: CudaTensor,
        text_audio: CudaTensor,
        video: CudaTensor,
        audio: CudaTensor,
    }

    impl Slots {
        fn text(&self) -> TextConditioning {
            TextConditioning {
                video: self.text_video.clone(),
                audio: self.text_audio.clone(),
            }
        }
        fn fits(&self, text: &TextConditioning, video: &CudaTensor, audio: &CudaTensor) -> bool {
            let same =
                |a: &CudaTensor, b: &CudaTensor| a.shape == b.shape && a.dtype() == b.dtype();
            same(&self.text_video, &text.video)
                && same(&self.text_audio, &text.audio)
                && same(&self.video, video)
                && same(&self.audio, audio)
        }
    }

    struct Entry {
        key: GraphKey,
        /// The first request's rope tables: a captured graph reads
        /// their device buffers, so they must outlive every replay.
        ropes: Ropes,
        slots: Option<Slots>,
        graphs: Vec<Option<Graph>>,
    }

    /// The graph cache of one pipeline (see the module docs).
    pub struct LtxGraphs {
        gs: Option<GraphStream>,
        entries: Vec<Entry>,
    }

    impl Default for LtxGraphs {
        fn default() -> Self {
            Self::new()
        }
    }

    /// One step on the slots: the forward, the Euler update (bf16
    /// state, as the eager graph-schedule path), the new latents
    /// written back into the slots. What a step graph captures.
    fn step_body(
        model: &Ltx2Transformer,
        slots: &Slots,
        ropes: &Ropes,
        schedule: &Ltx2Schedule,
        step: usize,
    ) -> crate::rt::tensor::Result<()> {
        let (v_video, v_audio) = model.forward_sol(
            &slots.video,
            &slots.audio,
            &slots.text(),
            schedule.timestep_f32(step),
            ropes,
            None,
            Ltx2Stage2Attn::Off.at(step),
        )?;
        let video = euler_update(&slots.video, &v_video, schedule, step, LatentState::Bf16)
            .map_err(tensor_err)?;
        let audio = euler_update(&slots.audio, &v_audio, schedule, step, LatentState::Bf16)
            .map_err(tensor_err)?;
        if video.shape != slots.video.shape
            || audio.shape != slots.audio.shape
            || video.dtype() != slots.video.dtype()
            || audio.dtype() != slots.audio.dtype()
        {
            return Err(tensor_err(format!(
                "ltx2 graphs: step {step} latents {:?}/{:?} do not fit the slots {:?}/{:?}",
                (&video.shape, video.dtype()),
                (&audio.shape, audio.dtype()),
                (&slots.video.shape, slots.video.dtype()),
                (&slots.audio.shape, slots.audio.dtype()),
            )));
        }
        assign(&slots.video, &video)?;
        assign(&slots.audio, &audio)
    }

    impl LtxGraphs {
        pub fn new() -> Self {
            Self {
                gs: None,
                entries: Vec::new(),
            }
        }

        fn stream(&mut self) -> Result<GraphStream> {
            if self.gs.is_none() {
                self.gs = Some(GraphStream::new().map_err(|e| err(format!("ltx2 graphs: {e}")))?);
            }
            Ok(self.gs.as_ref().expect("graph stream").clone())
        }

        /// The graph-schedule denoise through the cache: capture (after
        /// one warmup forward) or replay one graph per step, launching
        /// every step. `observe` runs after each launch's synchronize,
        /// as the eager loop's record does.
        #[allow(clippy::too_many_arguments)]
        pub fn denoise(
            &mut self,
            model: &Ltx2Transformer,
            text: &TextConditioning,
            ropes: &Ropes,
            schedule: &Ltx2Schedule,
            key: GraphKey,
            video: CudaTensor,
            audio: CudaTensor,
            mut observe: Option<StepObserver<'_>>,
        ) -> Result<(CudaTensor, CudaTensor)> {
            if let Some(why) = model.graph_capture_blocker() {
                return Err(err(format!(
                    "ltx2 graphs: cannot capture faithfully: {why}"
                )));
            }
            let steps = schedule.num_steps();
            // Every step's modulations computed before any capture: a
            // captured forward only reads them.
            let timesteps: Vec<f32> = (0..steps).map(|i| schedule.timestep_f32(i)).collect();
            model.pin_modulations(&timesteps)?;
            let gs = self.stream()?;
            let index = match self.entries.iter().position(|e| e.key == key) {
                Some(i) => i,
                None => {
                    if self.entries.len() >= MAX_KEYS {
                        gs.synchronize()
                            .map_err(|e| err(format!("ltx2 graphs: {e}")))?;
                        self.entries.remove(0);
                    }
                    self.entries.push(Entry {
                        key,
                        ropes: ropes.clone(),
                        slots: None,
                        graphs: (0..steps).map(|_| None).collect(),
                    });
                    self.entries.len() - 1
                }
            };
            let out = gs.scope(|| {
                self.run(
                    model,
                    &gs,
                    index,
                    text,
                    schedule,
                    &video,
                    &audio,
                    &mut observe,
                )
            });
            if out.is_err() {
                // Whatever was queued finishes before the caller frees.
                let _ = gs.synchronize();
            }
            out
        }

        #[allow(clippy::too_many_arguments)]
        fn run(
            &mut self,
            model: &Ltx2Transformer,
            gs: &GraphStream,
            index: usize,
            text: &TextConditioning,
            schedule: &Ltx2Schedule,
            video: &CudaTensor,
            audio: &CudaTensor,
            observe: &mut Option<StepObserver<'_>>,
        ) -> Result<(CudaTensor, CudaTensor)> {
            let steps = schedule.num_steps();
            // Refill the slots (allocated outside any capture). A slot
            // set that no longer fits invalidates the entry's graphs.
            {
                let e = &mut self.entries[index];
                match &e.slots {
                    Some(s) if s.fits(text, video, audio) => {
                        assign(&s.text_video, &text.video)?;
                        assign(&s.text_audio, &text.audio)?;
                        assign(&s.video, video)?;
                        assign(&s.audio, audio)?;
                    }
                    _ => {
                        e.graphs.iter_mut().for_each(|g| *g = None);
                        e.slots = Some(Slots {
                            text_video: duplicate(&text.video)?,
                            text_audio: duplicate(&text.audio)?,
                            video: duplicate(video)?,
                            audio: duplicate(audio)?,
                        });
                    }
                }
            }
            let capturing = self.entries[index].graphs.iter().any(Option::is_none);
            if capturing {
                // One discarded eager forward on copies of the slots:
                // lazy kernel/GEMM/SDPA setup happens here, not inside
                // the capture. The slots themselves are untouched.
                let e = &self.entries[index];
                let slots = e.slots.as_ref().expect("ltx2 graphs: slots");
                let warm = Slots {
                    text_video: slots.text_video.clone(),
                    text_audio: slots.text_audio.clone(),
                    video: duplicate(&slots.video)?,
                    audio: duplicate(&slots.audio)?,
                };
                model.forward_sol(
                    &warm.video,
                    &warm.audio,
                    &warm.text(),
                    schedule.timestep_f32(0),
                    &e.ropes,
                    None,
                    Ltx2Stage2Attn::Off.at(0),
                )?;
                gs.synchronize()
                    .map_err(|e| err(format!("ltx2 graphs: warmup: {e}")))?;
            }
            let (mut replayed, mut captured) = (0usize, 0usize);
            for step in 0..steps {
                let timer = Instant::now();
                if self.entries[index].graphs[step].is_some() {
                    self.entries[index].graphs[step]
                        .as_ref()
                        .expect("ltx2 graphs: graph")
                        .launch()
                        .map_err(|e| err(format!("ltx2 graphs: step {step} launch: {e}")))?;
                    replayed += 1;
                } else {
                    let graph = {
                        let e = &self.entries[index];
                        let slots = e.slots.as_ref().expect("ltx2 graphs: slots");
                        gs.capture(|| step_body(model, slots, &e.ropes, schedule, step))
                            .map_err(|e| err(format!("ltx2 graphs: step {step} capture: {e}")))?
                    };
                    if graph.escaped() != 0 {
                        // Its memory is live and may be referenced by the
                        // launch below: never replayed, never destroyed.
                        // The bounded leak is the price of the error.
                        let escaped = graph.escaped();
                        graph
                            .launch()
                            .map_err(|e| err(format!("ltx2 graphs: step {step} launch: {e}")))?;
                        std::mem::forget(graph);
                        return Err(err(format!(
                            "ltx2 graphs: step {step} graph: {escaped} allocations outlive it; refusing to replay it"
                        )));
                    }
                    graph
                        .launch()
                        .map_err(|e| err(format!("ltx2 graphs: step {step} launch: {e}")))?;
                    crate::rt::log::info(format_args!(
                        "ltx2 graphs: step {step} captured: {:?}",
                        graph.stats
                    ));
                    self.entries[index].graphs[step] = Some(graph);
                    captured += 1;
                }
                gs.synchronize()
                    .map_err(|e| err(format!("ltx2 graphs: step {step}: {e}")))?;
                if let Some(obs) = observe.as_mut() {
                    let slots = self.entries[index]
                        .slots
                        .as_ref()
                        .expect("ltx2 graphs: slots");
                    obs(
                        step,
                        &slots.video,
                        &slots.audio,
                        timer.elapsed().as_secs_f64(),
                    )?;
                }
            }
            crate::rt::log::info(format_args!(
                "ltx2 graphs: {steps} steps: {replayed} replayed, {captured} captured, {} launched",
                replayed + captured
            ));
            let slots = self.entries[index]
                .slots
                .as_ref()
                .expect("ltx2 graphs: slots");
            let out = (duplicate(&slots.video)?, duplicate(&slots.audio)?);
            gs.synchronize()
                .map_err(|e| err(format!("ltx2 graphs: {e}")))?;
            Ok(out)
        }
    }

    impl Drop for LtxGraphs {
        fn drop(&mut self) {
            if let Some(gs) = &self.gs {
                let _ = gs.synchronize();
                self.entries.clear();
                gs.trim();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_key_separates_shape_fps_and_sigmas() {
        let schedule = Ltx2Schedule::distilled_graph_subset(4).unwrap();
        let text = TextConditioning {
            video: crate::rt::tensor::CudaTensor::zeros(&[1, 128, 4096]),
            audio: crate::rt::tensor::CudaTensor::zeros(&[1, 128, 2048]),
        };
        let a = GraphKey::new([16, 15, 24], 126, &text, 24.0, &schedule);
        let same = GraphKey::new([16, 15, 24], 126, &text, 24.0, &schedule);
        assert_eq!(a, same);
        // 16 fps (the 384x288x81 cell) is a different rope table.
        assert_ne!(a, GraphKey::new([16, 15, 24], 126, &text, 16.0, &schedule));
        assert_ne!(a, GraphKey::new([11, 9, 12], 127, &text, 24.0, &schedule));
        let other = Ltx2Schedule::distilled_graph_subset(8).unwrap();
        assert_ne!(a, GraphKey::new([16, 15, 24], 126, &text, 24.0, &other));
        assert_eq!(a.sigma_bits.len(), 5);
    }
}
