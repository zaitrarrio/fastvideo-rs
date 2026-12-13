//! Engine service: warm model pool, one executor thread per GPU, scheduler,
//! cancellation, progress events and the streaming cores (design §3.6, §5).
//!
//! - [`EngineService`] ([`service`]): the async API every protocol adapter
//!   uses: `start`, `caps`, `readiness`, `submit`, `cancel`, sessions, `drain`.
//! - [`executor`]: one OS thread per [`EngineBackend`]; never async.
//! - [`scheduler`]: `Priority::Stream` before `Priority::Batch`, queue
//!   positions, the exclusive causal lease.
//! - [`pool`]: residency and [`Readiness`].
//! - [`caps`]: the [`CapabilityTable`], recipes, technique profiles and the
//!   max/turbo [`Tier`]s.
//! - [`cancel`]: [`CancelToken`], [`StepControl`] and the [`StepHook`] seam the
//!   CUDA pipelines' step observers plug into (package E1).
//! - [`backend`]: the [`EngineBackend`] trait and its value types.
//! - [`fake`]: [`FakeBackend`], deterministic synthetic A/V (always built).
//! - [`clock`]: [`ManualClock`] for deterministic tests.
//! - [`device`]: the startup capability check (compute capability, FP8,
//!   memory) that keeps a model off a GPU it cannot run on.
//! - [`stream`]: [`ClipSession`] (clip-queue builds), [`CausalSession`]
//!   (SF-Wan block rollout) and [`DuplexSession`] (client input tracks; the
//!   loopback echo, [`EchoBackend`]).
//!
//! - [`cuda`]: the CUDA model catalog (tiers, recipes, caps; always built)
//!   and, with the `cuda` feature, `CudaBackend` over the fastvideo-cudarc
//!   pipelines (WP-11).
//! - `tpu` (feature `tpu`): `TpuBackend`, FastWan T2V on one Google TPU
//!   through `fastvideo_tpu::pipeline` (ADR-0025).
//!
//! Owned by WP-02 (docs/serve/design.md §8).

pub mod backend;
pub mod cancel;
pub mod caps;
pub mod clock;
pub mod cuda;
pub mod device;
pub(crate) mod executor;
pub mod fake;
pub mod pool;
pub mod scheduler;
pub mod service;
pub mod stitch;
pub mod stream;
#[cfg(feature = "tpu")]
pub mod tpu;

pub use backend::{
    BlockInput, BlockStats, CausalSpec, ClipOutput, ClipSink, CollectSink, DeviceInfo,
    EngineBackend, LoadEvent, NullSink, SessionId,
};
pub use cancel::{CancelToken, Deadline, OutputMode, StepControl, StepEvent, StepHook};
pub use caps::{
    default_profile, ltx_fps_caps, parse_tier_alias, tier_alias, CapabilityTable, ModelEntry,
    Recipe, TierBinding, LTX_FPS, PLUG_H3_4STEP_PROFILE, SOL_H3_4STEP_DENSE_PROFILE,
    SOL_H3_4STEP_PROFILE,
};
pub use clock::{Clock, ManualClock, SystemClock};
pub use fake::{
    FakeBackend, FakeConfig, FakeFaults, FakeModel, FakeTiming, FakeWarmup, JobValidator, Mp4Mode,
};
pub use fastvideo_protocol::Tier;
pub use pool::{ModelPool, Readiness, Residency, Warmup};
pub use scheduler::Priority;
pub use service::{
    CancelOutcome, EngineConfig, EngineCounters, EngineEvent, EngineService, EngineStats,
    JobHandle, StartNegotiatedError, EVENT_CHANNEL_DEPTH,
};
pub use stream::avatar::{
    AvatarConfig, AvatarEvent, AvatarOutputs, AvatarPlan, AvatarPlayer, AvatarStatus, AvatarTake,
    AvatarWindow, PlanInput, WindowKind, WindowReport,
};
pub use stream::causal::{
    CausalBlock, CausalCommand, CausalControl, CausalReply, CausalSession, CausalState,
    CausalStats, Ttff,
};
pub use stream::clip::{ClipBuild, ClipSession};
pub use stream::duplex::{
    draw_echo_overlay, echo_caps, read_echo_index, DuplexCommand, DuplexControl, DuplexReply,
    DuplexSession, DuplexState, EchoBackend, ECHO_BORDER, ECHO_MODEL,
};
pub use stream::pace::{
    spawn_causal_pacer, spawn_clip_pacer, CausalPacerConfig, ClipPacerConfig, IdlePolicy,
    MediaItem, MediaSlice, PaceStats, PacedStream, PlayOutcome, Tick, TickReceiver, TickStart,
};
pub use stream::player::{
    BuildReport, ClipCommand, ClipEvent, ClipOutputs, ClipPlayer, ClipPlayerConfig, ClipState,
};
pub use stream::queue::{ClipInfo, QueueName};
