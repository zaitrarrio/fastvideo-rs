//! `LTX2VideoTransformer3DModel`: the 19B dual-stream DiT.
//!
//! Two token streams of different widths — video (4096) and audio (2048) — run
//! through the *same* 48 blocks. Each block, in order:
//!
//! 1. self-attention per stream (AdaLN in, gate out, the stream's own rotary);
//! 2. text cross-attention per stream — no modulation, no gate, no rotary;
//! 3. audio↔video cross-attention in both directions, both computed from the
//!    states as they were *before* either update, each side rotated by its own
//!    time-only table so tokens at the same instant line up;
//! 4. feed-forward per stream (AdaLN in, gate out).
//!
//! Everything that depends on the timestep is a per-step constant *vector*
//! (T2AV has one sigma per stream and the two are equal), so modulation is
//! broadcast over tokens. Every block norm is a weightless RMSNorm; the
//! `rms(x)·(1 + scale)` of AdaLN is therefore the RMSNorm kernel with
//! `1 + scale` as its weight, followed by one broadcast add.
//!
//! LTX-2.0 is the default path (6-row AdaLN, caption projections, ungated
//! attention). LTX-2.5 adds gated SDPA, 9-row AdaLN + prompt K/V tables,
//! optional global `prompt_adaln`, and `ff_bias=false` on the video FFN.
//! Perturbed/STG attention is not wired in the forward path (distilled CFG=1).
//! See docs/ports/ltx2.md §e and docs/ports/ltx25.md.

use std::sync::{Arc, Mutex};

use fastvideo_models::ltx2::config::Ltx2TransformerConfig;
use fastvideo_models::ltx2::fbcache::FbCache;
use fastvideo_models::ltx2::Ltx2RopeTables;
use fastvideo_models::techniques::step_cache::{Lane, Refresh, Signal, StepCache};

use crate::rt::nn::{sinusoidal_timesteps, Linear};
use crate::rt::offload::{BlockWeights, OffloadBlock, Residency};
use crate::rt::tensor::{CudaTensor, Result};
use crate::rt::weights::{cuda_tensor_shaped, WeightMap};

use super::attention::{Attention, AttentionDims, DeviceRope, FeedForward, VideoAttnKernel};
use super::fuse;
use super::keys::Keys;
use super::nvfp4::{load_linear, resolve_key, DitFormat};
use super::{msg, ones};

/// `LTX2AdaLayerNormSingle`: sinusoid → MLP → (`embedded`, `rows` modulation
/// vectors).
struct AdaLnSingle {
    linear_1: Linear,
    linear_2: Linear,
    linear: Linear,
    dim: usize,
    rows: usize,
    sinusoid: usize,
}

impl AdaLnSingle {
    fn load_with_format(
        map: &WeightMap,
        keys: &Keys,
        name: &str,
        dim: usize,
        rows: usize,
        sinusoid: usize,
        format: DitFormat,
    ) -> Result<Self> {
        let lin = |suffix: &str, i: usize, o: usize| {
            load_linear(map, keys, &format!("{name}.{suffix}"), i, o, true, format)
        };
        Ok(Self {
            linear_1: lin("emb.timestep_embedder.linear_1", sinusoid, dim)?,
            linear_2: lin("emb.timestep_embedder.linear_2", dim, dim)?,
            linear: lin("linear", dim, rows * dim)?,
            dim,
            rows,
            sinusoid,
        })
    }

    /// `(modulation [rows, dim], embedded [1, dim])` from the sinusoidal
    /// embedding of one timestep (`1000·sigma`), [`timestep_sinusoid`].
    fn forward(&self, s: &CudaTensor) -> Result<(CudaTensor, CudaTensor)> {
        if s.shape != [1, self.sinusoid] {
            return Err(msg(format!(
                "ltx2 adaln: sinusoid {:?}, expected [1, {}]",
                s.shape, self.sinusoid
            )));
        }
        let e = self.linear_2.forward(&self.linear_1.forward(s)?.silu())?;
        let m = self
            .linear
            .forward(&e.silu())?
            .reshape(vec![self.rows, self.dim])?;
        Ok((m, e))
    }

    fn for_each_linear_mut(&mut self, f: &mut dyn FnMut(&mut Linear) -> Result<()>) -> Result<()> {
        f(&mut self.linear_1)?;
        f(&mut self.linear_2)?;
        f(&mut self.linear)
    }
}

/// The `[1, dim]` sinusoid of one timestep, uploaded once and shared by every
/// AdaLN of the forward (they all use `timestep_proj_dim`).
fn timestep_sinusoid(timestep: f32, dim: usize) -> Result<CudaTensor> {
    sinusoidal_timesteps(&CudaTensor::from_vec(vec![timestep], vec![1])?, dim)?.to_device()
}

/// `PixArtAlphaTextProjection`: `Linear → tanh-GELU → Linear`.
struct CaptionProjection {
    linear_1: Linear,
    linear_2: Linear,
}

impl CaptionProjection {
    fn load_with_format(
        map: &WeightMap,
        keys: &Keys,
        name: &str,
        caption: usize,
        dim: usize,
        format: DitFormat,
    ) -> Result<Self> {
        Ok(Self {
            linear_1: load_linear(
                map,
                keys,
                &format!("{name}.linear_1"),
                caption,
                dim,
                true,
                format,
            )?,
            linear_2: load_linear(
                map,
                keys,
                &format!("{name}.linear_2"),
                dim,
                dim,
                true,
                format,
            )?,
        })
    }

    fn forward(&self, x: &CudaTensor) -> Result<CudaTensor> {
        self.linear_2.forward(&self.linear_1.forward_gelu(x)?)
    }

    fn for_each_linear_mut(&mut self, f: &mut dyn FnMut(&mut Linear) -> Result<()>) -> Result<()> {
        f(&mut self.linear_1)?;
        f(&mut self.linear_2)
    }
}

/// Row `r` of a `[rows, dim]` table as `[1, dim]`.
fn row(t: &CudaTensor, r: usize) -> Result<CudaTensor> {
    t.narrow(0, r, 1)
}

/// `rms(x) · (1 + scale) + shift` with a weightless RMSNorm.
fn rms_adaln(
    x: &CudaTensor,
    scale: &CudaTensor,
    shift: &CudaTensor,
    eps: f32,
) -> Result<CudaTensor> {
    x.rms_norm(&scale.try_add_scalar(1.0)?, eps)?.add(shift)
}

/// `x · (1 + scale) + shift` with broadcast `[1, dim]` modulation rows.
fn scale_shift(x: &CudaTensor, scale: &CudaTensor, shift: &CudaTensor) -> Result<CudaTensor> {
    x.mul(&scale.try_add_scalar(1.0)?)?.add(shift)
}

/// [`rms_adaln`] with rows `scale` / `shift` of a `[rows, dim]` table: one
/// fused kernel with bf16 activations ([`fuse::norm_mod`]), else the ops.
fn adaln_rows(
    x: &CudaTensor,
    tab: &CudaTensor,
    scale: usize,
    shift: usize,
    eps: f32,
) -> Result<CudaTensor> {
    let m = fuse::Mod { tab, scale, shift };
    if let Some(n) = fuse::norm_mod(x, fuse::Norm::AdaLn(m), eps)? {
        return Ok(n);
    }
    rms_adaln(x, &row(tab, scale)?, &row(tab, shift)?, eps)
}

/// A stream's self-attention residual (`x + gate · u`, table row 2) and, on
/// LTX-2.5 (`cross_attn_mod`), the text cross-attention's modulated norm of
/// the result (rows 7 / 6) in the same kernel: `(residual, normed if fused)`.
fn gated_then_text_norm(
    stream: &StreamBlock,
    x: CudaTensor,
    u: CudaTensor,
    gates: &CudaTensor,
    tab: &CudaTensor,
    ones: &CudaTensor,
    eps: f32,
) -> Result<(CudaTensor, Option<CudaTensor>)> {
    if stream.cross_attn_mod {
        let res = fuse::Residual::Gated {
            u: &u,
            gates,
            row: 2,
        };
        let norm = fuse::Norm::ThenMod(
            ones,
            fuse::Mod {
                tab,
                scale: 7,
                shift: 6,
            },
        );
        if let Some((out, n)) = fuse::res_norm_mod(&x, res, norm, eps)? {
            return Ok((out, Some(n)));
        }
    }
    let out = x.residual_gate_add_e(&u, gates, 2)?;
    Ok((out, None))
}

/// A stream's text cross-attention (optional Q/KV AdaLN + output gate,
/// LTX-2.5); its residual carries the next norm (`next`) when fused.
#[allow(clippy::too_many_arguments)]
fn text_cross(
    stream: &StreamBlock,
    name: &str,
    x: CudaTensor,
    h: Option<CudaTensor>,
    ctx: &CudaTensor,
    tab: &CudaTensor,
    ones: &CudaTensor,
    prompt: Option<&CudaTensor>,
    dim: usize,
    eps: f32,
    tap: &mut Tap<'_, '_>,
    next: fuse::Norm<'_>,
    probed: bool,
) -> Result<(CudaTensor, Option<CudaTensor>)> {
    let h = match h {
        Some(h) => h,
        None => {
            let mut h = x.rms_norm(ones, eps)?;
            if stream.cross_attn_mod {
                h = scale_shift(&h, &row(tab, 7)?, &row(tab, 6)?)?;
            }
            h
        }
    };
    let mut enc = ctx.clone();
    if let Some(pt) = &stream.prompt_table {
        let tab_p = match prompt {
            Some(t) => pt.add(t)?,
            None => pt.clone(),
        };
        enc = scale_shift(&enc, &row(&tab_p, 1)?, &row(&tab_p, 0)?)?;
    }
    tap.emit(name, "attn2_in", &h)?;
    let u = stream.attn2.forward_owned(h, Some(&enc), None, None)?;
    drop(enc);
    if !probed {
        let res = if stream.cross_attn_mod {
            fuse::Residual::Gated {
                u: &u,
                gates: tab,
                row: 8,
            }
        } else {
            fuse::Residual::Plain(&u)
        };
        if let Some((out, n)) = fuse::res_norm_mod(&x, res, next, eps)? {
            drop((x, u));
            tap.emit(name, "attn2_after", &out)?;
            return Ok((out, Some(n)));
        }
    }
    let u = if stream.cross_attn_mod {
        let gated = u.mul(&row(tab, 8)?.reshape(vec![1, 1, dim])?)?;
        drop(u);
        gated
    } else {
        u
    };
    tap.emit(name, "attn2_out", &u)?;
    let out = x.add(&u)?;
    drop((x, u));
    tap.emit(name, "attn2_after", &out)?;
    Ok((out, None))
}

/// Stage-2 video self-attention for one denoise loop. The step index is applied
/// inside the loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ltx2Stage2Attn {
    Off,
    /// LTX-2.5 Sol: layer 0 dense, layers 1..=47 at that forward's tau.
    Sol,
    /// LTX-2.3 PISA: layers 0..=1 dense, later layers piecewise-sparse.
    Pisa,
}

/// One transformer forward's video self-attention plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ltx2VideoAttn {
    Off,
    Sol { step: usize },
    Pisa { step: usize },
}

impl Ltx2Stage2Attn {
    pub fn at(self, step: usize) -> Ltx2VideoAttn {
        match self {
            Self::Off => Ltx2VideoAttn::Off,
            Self::Sol => Ltx2VideoAttn::Sol { step },
            Self::Pisa => Ltx2VideoAttn::Pisa { step },
        }
    }
}

/// Video self-attention. Sol / PISA layers call the published kernels; the
/// dense prefix and `--sol-stage2`/`--pisa-stage2` off stay on today's SDPA.
fn video_self_attn(
    attn: &Attention,
    h: CudaTensor,
    rope: &DeviceRope,
    route: Ltx2VideoAttn,
    layer: usize,
) -> Result<CudaTensor> {
    let kernel = match route {
        Ltx2VideoAttn::Sol { step } => {
            match fastvideo_models::ltx2::route(step, layer).map_err(msg)? {
                fastvideo_models::ltx2::Ltx25SolRoute::Dense => VideoAttnKernel::Dense,
                fastvideo_models::ltx2::Ltx25SolRoute::Sol { tau } => VideoAttnKernel::Sol { tau },
            }
        }
        Ltx2VideoAttn::Pisa { step } => {
            match fastvideo_models::ltx2::pisa_route(step, layer).map_err(msg)? {
                fastvideo_models::ltx2::Ltx23PisaRoute::Dense => VideoAttnKernel::Dense,
                fastvideo_models::ltx2::Ltx23PisaRoute::Pisa { sparsity, .. } => {
                    VideoAttnKernel::Pisa { sparsity }
                }
            }
        }
        Ltx2VideoAttn::Off => VideoAttnKernel::Dense,
    };
    {
        use crate::rt::evalstats::{attn as record, AttnKind};
        let kind = match kernel {
            VideoAttnKernel::Dense => AttnKind::Dense,
            VideoAttnKernel::Sol { tau } => AttnKind::Sol { tau },
            VideoAttnKernel::Pisa { sparsity } => AttnKind::Pisa { sparsity },
        };
        record(None, layer, kind);
    }
    attn.forward_kernel_owned(h, None, Some(rope), None, kernel)
}

/// One stream's half of a block.
#[derive(Clone)]
struct StreamBlock {
    attn1: Attention,
    attn2: Attention,
    ff: FeedForward,
    /// `[6 or 9, dim]`: MSA/MLP AdaLN rows; optional rows 6..8 modulate text Q.
    scale_shift_table: CudaTensor,
    /// `[5, dim]`: a2v_scale, a2v_shift, v2a_scale, v2a_shift, gate.
    cross_table: CudaTensor,
    /// `[2, dim]` prompt K/V shift/scale when `cross_attn_mod`.
    prompt_table: Option<CudaTensor>,
    cross_attn_mod: bool,
}

#[derive(Clone)]
struct Block {
    video: StreamBlock,
    audio: StreamBlock,
    audio_to_video: Attention,
    video_to_audio: Attention,
}

/// The per-step modulation every block adds its own tables to.
#[derive(Clone)]
struct StepModulation {
    /// `[6 or 9, dim]` from `time_embed` / `audio_time_embed`.
    main: CudaTensor,
    /// `[4, dim]` from `av_cross_attn_*_scale_shift`.
    cross: CudaTensor,
    /// `[1, dim]` from the stream's a↔v gate embedder.
    gate: CudaTensor,
}

/// Everything of one forward that depends on the timestep only: computed
/// once per timestep and reused by a second forward at the same timestep.
#[derive(Clone)]
struct ForwardMods {
    video: StepModulation,
    audio: StepModulation,
    v_prompt: Option<CudaTensor>,
    a_prompt: Option<CudaTensor>,
    v_embedded: CudaTensor,
    a_embedded: CudaTensor,
}

/// Kept video tokens of a pruned forward: ascending indices on the host and,
/// with a device, the same indices uploaded once for every gather/scatter.
struct KeptTokens {
    host: Vec<usize>,
    #[cfg(feature = "cuda")]
    dev: Option<cudarc::driver::CudaSlice<u32>>,
}

/// `Σ|cur − prev| / Σ|prev|` (both over the same count): the FBCache signal
/// distance of [`fastvideo_models::ltx2::fbcache::relative_l1`], reduced on the
/// device when both live there (two f64 sums come back, not the tensors).
fn relative_l1(cur: &CudaTensor, prev: &CudaTensor) -> Result<f64> {
    if cur.shape != prev.shape {
        return Err(msg(format!(
            "ltx2 fbcache: signal {:?} vs previous {:?}",
            cur.shape, prev.shape
        )));
    }
    #[cfg(feature = "cuda")]
    if let (Some(a), Some(b)) = (cur.dev()?, prev.dev()?) {
        let (num, den) = crate::rt::ops::ltx_abs_diff_sums_device(&a, &b)?;
        return Ok(if den == 0.0 { f64::INFINITY } else { num / den });
    }
    Ok(fastvideo_models::ltx2::fbcache::relative_l1(
        &cur.host_cow()?,
        &prev.host_cow()?,
    ))
}

/// The four rotary tables of one request geometry, on the device.
/// Cloning shares the device buffers (the graph cache keeps the first
/// request's tables alive for replay).
#[derive(Clone)]
pub struct Ropes {
    pub video: DeviceRope,
    pub audio: DeviceRope,
    pub cross_video: DeviceRope,
    pub cross_audio: DeviceRope,
}

impl Ropes {
    pub fn new(
        cfg: &Ltx2TransformerConfig,
        grid: [usize; 3],
        audio_tokens: usize,
        fps: f32,
    ) -> Result<Self> {
        Self::with_conditioning(cfg, grid, &[], None, audio_tokens, fps)
    }

    /// [`Self::new`] with one appended `H·W` token block per keyframe at
    /// pixel frame `extra[i]` (keyframe image conditioning).
    pub fn with_keyframes(
        cfg: &Ltx2TransformerConfig,
        grid: [usize; 3],
        extra: &[usize],
        audio_tokens: usize,
        fps: f32,
    ) -> Result<Self> {
        Self::with_conditioning(cfg, grid, extra, None, audio_tokens, fps)
    }

    /// [`Self::with_keyframes`] plus an IC-LoRA reference block after the
    /// keyframe blocks.
    ///
    /// The tables are [`Ltx2RopeTables::with_conditioning`] (CUDA division)
    /// bit for bit, but built from their factored form
    /// ([`fastvideo_models::ltx2::Ltx2RopeLuts`]) and gathered on the device:
    /// the direct host build was a multi-second single-threaded job at 1080p
    /// (tens of millions of f64 cos/sin) plus a ~1.3 GB upload, all of it an
    /// idle GPU before stage 2. `FASTVIDEO_LTX2_HOST_ROPE=1` restores it.
    pub fn with_conditioning(
        cfg: &Ltx2TransformerConfig,
        grid: [usize; 3],
        extra: &[usize],
        reference: Option<fastvideo_models::ltx2::rope::ReferenceBlock>,
        audio_tokens: usize,
        fps: f32,
    ) -> Result<Self> {
        let division = fastvideo_models::ltx2::rope::ScalarDivision::Reciprocal;
        if crate::rt::envflag::bool_flag("FASTVIDEO_LTX2_HOST_ROPE", false) {
            return Self::upload(&Ltx2RopeTables::with_conditioning(
                cfg,
                grid,
                extra,
                reference,
                audio_tokens,
                fps,
                division,
            ));
        }
        let t = fastvideo_models::ltx2::Ltx2RopeLuts::with_conditioning(
            cfg,
            grid,
            extra,
            reference,
            audio_tokens,
            fps,
            division,
        );
        Ok(Self {
            video: DeviceRope::from_lut(&t.video)?,
            audio: DeviceRope::from_lut(&t.audio)?,
            cross_video: DeviceRope::from_lut(&t.cross_video)?,
            cross_audio: DeviceRope::from_lut(&t.cross_audio)?,
        })
    }

    pub fn upload(t: &Ltx2RopeTables) -> Result<Self> {
        Ok(Self {
            video: DeviceRope::upload(&t.video)?,
            audio: DeviceRope::upload(&t.audio)?,
            cross_video: DeviceRope::upload(&t.cross_video)?,
            cross_audio: DeviceRope::upload(&t.cross_audio)?,
        })
    }
}

/// The connector outputs after the DiT's caption projections: `[1, T, 4096]`
/// and `[1, T, 2048]`. Timestep-independent, so computed once per prompt.
pub struct TextConditioning {
    pub video: CudaTensor,
    pub audio: CudaTensor,
}

/// Called after each block with `(index, video, audio)`.
pub type BlockObserver<'a> = &'a mut dyn FnMut(usize, &CudaTensor, &CudaTensor) -> Result<()>;

/// Called with named intermediates, in the oracle's vocabulary
/// (`ltx2_oracle.py`, `install_taps`): `blockNN.{video,audio}.{attn1,attn2,av,ff}_{in,out}`
/// — a sub-layer's modulated-norm input and its output before the gate —
/// `…_after` for the residual stream right after it, and
/// `head.{video,audio}.{norm,modulated}`. Diagnostic only: it costs a closure
/// call per tap and, for the head, one extra LayerNorm.
pub type Probe<'a> = &'a mut dyn FnMut(&str, &CudaTensor) -> Result<()>;

/// A probe that may be absent, with the block's name prefix filled in.
struct Tap<'p, 'a> {
    probe: Option<&'p mut Probe<'a>>,
    block: usize,
}

impl Tap<'_, '_> {
    fn on(&self) -> bool {
        self.probe.is_some()
    }

    fn emit(&mut self, stream: &str, what: &str, t: &CudaTensor) -> Result<()> {
        match self.probe.as_mut() {
            Some(p) => p(&format!("block{:02}.{stream}.{what}", self.block), t),
            None => Ok(()),
        }
    }
}

pub struct Ltx2Transformer {
    cfg: Ltx2TransformerConfig,
    proj_in: Linear,
    audio_proj_in: Linear,
    caption_projection: Option<CaptionProjection>,
    audio_caption_projection: Option<CaptionProjection>,
    time_embed: AdaLnSingle,
    audio_time_embed: AdaLnSingle,
    prompt_adaln: Option<AdaLnSingle>,
    audio_prompt_adaln: Option<AdaLnSingle>,
    cross_video_scale_shift: AdaLnSingle,
    cross_audio_scale_shift: AdaLnSingle,
    cross_video_gate: AdaLnSingle,
    cross_audio_gate: AdaLnSingle,
    /// `[2, dim]`: shift, scale of the output head.
    scale_shift_table: CudaTensor,
    audio_scale_shift_table: CudaTensor,
    proj_out: Linear,
    audio_proj_out: Linear,
    /// Loaded when `use_keyframes_abs_pos_embedding`; keyframe pipelines only.
    #[expect(dead_code, reason = "T2AV forward does not take a keyframe mask yet")]
    keyframes_abs_pos_embedding: Option<CudaTensor>,
    blocks: BlockWeights<Block>,
    ones_video: CudaTensor,
    ones_audio: CudaTensor,
    fbcache: Arc<Mutex<Option<LtxFbRuntime>>>,
    prune: Arc<Mutex<Option<LtxPruneRuntime>>>,
    stage1: Arc<Mutex<Option<LtxStage1Runtime>>>,
    /// [`ForwardMods`] by (timestep bits, audio frozen, video frozen).
    /// A small map, not one slot: the graph variant pins every step's
    /// modulations before capture ([`Self::pin_modulations`]), and a
    /// captured forward must find its mods already computed — computing
    /// them inside the capture would allocate buffers that outlive the
    /// graph. Bounded by the distinct timesteps a pipeline runs.
    mods: Mutex<std::collections::HashMap<(u32, bool, bool), ForwardMods>>,
    /// Audio-to-video: the audio stream is clean conditioning
    /// ([`Self::set_audio_frozen`]).
    audio_frozen: std::sync::atomic::AtomicBool,
    /// Per-token video timesteps of a conditioned stage (I2V / keyframes):
    /// row ranges whose timestep is `mask * sigma` instead of `sigma`
    /// ([`Self::set_video_conditioning`]). `None`: every row at `sigma`.
    video_segments: Mutex<Option<Vec<VideoTimestepSegment>>>,
    /// Per-token audio timesteps (a retake of the audio): the same runs over
    /// the audio rows ([`Self::set_audio_conditioning`]).
    audio_segments: Mutex<Option<Vec<VideoTimestepSegment>>>,
    /// Retake `replace_audio`: the video stream is clean conditioning
    /// ([`Self::set_video_frozen`]).
    video_frozen: std::sync::atomic::AtomicBool,
    /// A guided pass's perturbation ([`Self::set_perturbation`]).
    perturbation: Mutex<Ltx2Perturbation>,
    /// The block fusions the load plan decided ([`Self::install_kernel_fusion`]);
    /// `None`: the process-wide settings (a DiT built outside a plan).
    kernel_fusion: Option<crate::rt::fuse::BlockFusion>,
}

/// One guided pass's perturbation (`ltx_core.guidance.perturbations`,
/// `PerturbationType`), applied by every following forward until reset.
/// The default perturbs nothing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Ltx2Perturbation {
    /// `SKIP_VIDEO_SELF_ATTN` on these blocks (the STG pass): the video
    /// self-attention output is its value projection
    /// ([`super::attention::Attention::forward_value_only`]).
    pub skip_video_self_attn: Vec<usize>,
    /// `SKIP_AUDIO_SELF_ATTN` on these blocks.
    pub skip_audio_self_attn: Vec<usize>,
    /// `SKIP_A2V_CROSS_ATTN` and `SKIP_V2A_CROSS_ATTN` on every block (the
    /// isolated-modality pass): neither stream adds the other's attention.
    pub skip_av_cross: bool,
}

impl Ltx2Perturbation {
    pub fn is_none(&self) -> bool {
        self == &Self::default()
    }
}

/// Rows `start .. start + len` of the packed video stream carry the
/// denoise mask `mask` (`1 - strength`): their per-token timestep is
/// `mask * sigma` (`timesteps_from_mask`, `ltx_pipelines/utils/helpers.py`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoTimestepSegment {
    pub start: usize,
    pub len: usize,
    pub mask: f32,
}

/// One contiguous run of video rows at one timestep, with its modulation.
struct VideoPiece {
    start: usize,
    len: usize,
    main: CudaTensor,
    cross: CudaTensor,
    embedded: CudaTensor,
}

/// A [`VideoPiece`] with one block's tables added.
struct PieceTabs {
    start: usize,
    len: usize,
    /// `[rows, dim]`: the block's AdaLN table + the piece's modulation.
    tab: CudaTensor,
    /// `tab` as `[1, rows, dim]` for the gated residuals.
    gates: CudaTensor,
    /// `[4, dim]`: a2v/v2a scale and shift rows.
    cross: CudaTensor,
}

/// The partition of `[0, rows)` into runs at one timestep each: the segments
/// at `mask · timestep`, the rows between them at `timestep`.
fn timestep_runs(
    segments: &[VideoTimestepSegment],
    rows: usize,
    timestep: f32,
    what: &str,
) -> Result<Vec<(usize, usize, f32)>> {
    let mut runs: Vec<(usize, usize, f32)> = Vec::new();
    let mut at = 0usize;
    for seg in segments {
        if seg.start < at || seg.start + seg.len > rows || seg.len == 0 {
            return Err(msg(format!(
                "ltx2 {what} segments {segments:?} do not fit {rows} rows"
            )));
        }
        if seg.start > at {
            runs.push((at, seg.start - at, timestep));
        }
        runs.push((seg.start, seg.len, seg.mask * timestep));
        at = seg.start + seg.len;
    }
    if at < rows {
        runs.push((at, rows - at, timestep));
    }
    Ok(runs)
}

/// One block's tables per piece of a stream.
fn piece_tabs(
    pieces: &[VideoPiece],
    table: &CudaTensor,
    cross_table: &CudaTensor,
    dim: usize,
) -> Result<Vec<PieceTabs>> {
    pieces
        .iter()
        .map(|p| {
            let tab = table.add(&p.main)?;
            let rows = tab.shape[0];
            Ok(PieceTabs {
                start: p.start,
                len: p.len,
                gates: tab.reshape(vec![1, rows, dim])?,
                tab,
                cross: cross_table.narrow(0, 0, 4)?.add(&p.cross)?,
            })
        })
        .collect()
}

/// `f` on each piece's rows of `x` (`[1, S, D]`), concatenated back.
fn per_piece(
    x: &CudaTensor,
    pieces: &[PieceTabs],
    mut f: impl FnMut(&CudaTensor, &PieceTabs) -> Result<CudaTensor>,
) -> Result<CudaTensor> {
    if let [p] = pieces {
        return f(x, p);
    }
    let mut outs = Vec::with_capacity(pieces.len());
    for p in pieces {
        outs.push(f(&x.narrow(1, p.start, p.len)?, p)?);
    }
    let refs: Vec<&CudaTensor> = outs.iter().collect();
    CudaTensor::cat(&refs, 1)
}

/// [`per_piece`] over two same-shaped streams (a residual and its update).
fn per_piece2(
    x: &CudaTensor,
    u: &CudaTensor,
    pieces: &[PieceTabs],
    mut f: impl FnMut(&CudaTensor, &CudaTensor, &PieceTabs) -> Result<CudaTensor>,
) -> Result<CudaTensor> {
    if let [p] = pieces {
        return f(x, u, p);
    }
    let mut outs = Vec::with_capacity(pieces.len());
    for p in pieces {
        outs.push(f(
            &x.narrow(1, p.start, p.len)?,
            &u.narrow(1, p.start, p.len)?,
            p,
        )?);
    }
    let refs: Vec<&CudaTensor> = outs.iter().collect();
    CudaTensor::cat(&refs, 1)
}

struct LtxFbRuntime {
    state: FbCache,
    armed: bool,
    signals: Vec<Option<CudaTensor>>,
    res_v: Vec<Option<CudaTensor>>,
    res_a: Vec<Option<CudaTensor>>,
    pending_v: Option<CudaTensor>,
    pending_a: Option<CudaTensor>,
    active_pass: Option<usize>,
}

struct LtxPruneRuntime {
    active: bool,
    step: Option<usize>,
    /// Forward ordinal within the armed step (0 cond, 1 uncond, …).
    pass: usize,
    /// Last full video hidden per pass: the compensation of one branch never
    /// comes from another (`token_prune.py:819-915` keys it by `cache_key`).
    prev: Vec<Option<CudaTensor>>,
}

struct LtxStage1Runtime {
    last_v: Option<CudaTensor>,
    last_a: Option<CudaTensor>,
}

fn table(map: &WeightMap, key: &str, rows: usize, dim: usize) -> Result<CudaTensor> {
    let t = cuda_tensor_shaped(map, key, &[rows, dim])?;
    // bf16 activations: the reference's tables are bf16 parameters, so
    // `table + modulation` (and `1 + scale`) round to bf16 as there.
    let mut t = if crate::rt::tensor::bf16_activations() {
        t.quantize_bf16()?
    } else {
        t
    };
    t.pin_device()?;
    Ok(t)
}

impl StreamBlock {
    fn for_each_linear_mut(&mut self, f: &mut dyn FnMut(&mut Linear) -> Result<()>) -> Result<()> {
        self.attn1.for_each_linear_mut(f)?;
        self.attn2.for_each_linear_mut(f)?;
        self.ff.for_each_linear_mut(f)
    }
}

impl OffloadBlock for Block {
    fn for_each_linear_mut(&mut self, f: &mut dyn FnMut(&mut Linear) -> Result<()>) -> Result<()> {
        self.video.for_each_linear_mut(f)?;
        self.audio.for_each_linear_mut(f)?;
        self.audio_to_video.for_each_linear_mut(f)?;
        self.video_to_audio.for_each_linear_mut(f)
    }
}

#[cfg(test)]
fn load_keyframes_abs_pos(
    map: &WeightMap,
    keys: &Keys,
    cfg: &Ltx2TransformerConfig,
    dv: usize,
) -> Result<Option<CudaTensor>> {
    load_keyframes_abs_pos_with(map, None, keys, cfg, dv, DitFormat::Dense)
}

/// [`load_keyframes_abs_pos`] with the comfy NVFP4 file's named fallback:
/// that file omits `keyframes_abs_pos_embedding` (the Python recipe reads
/// it from the bf16 transformer's folder), so `fallback` is that folder's
/// map. Missing from both is an explicit error naming both sources.
fn load_keyframes_abs_pos_with(
    map: &WeightMap,
    fallback: Option<&WeightMap>,
    keys: &Keys,
    cfg: &Ltx2TransformerConfig,
    dv: usize,
    format: DitFormat,
) -> Result<Option<CudaTensor>> {
    if !cfg.use_keyframes_abs_pos_embedding {
        return Ok(None);
    }
    let name = "keyframes_abs_pos_embedding";
    let mut t = match resolve_key(map, keys, name, format) {
        Ok(key) => cuda_tensor_shaped(map, &key, &[1, dv])?,
        Err(e) => match fallback {
            Some(fb) => {
                // The fallback folder spells keys its own way (diffusers
                // bare names), not the NVFP4 file's single-file spelling
                // `keys` carries — detect from the fallback map itself.
                let fb_keys = Keys::transformer(Keys::detect(fb));
                let key = resolve_key(fb, &fb_keys, name, DitFormat::Dense)?;
                if !fb.has_tensor(&key) {
                    return Err(msg(format!(
                        "ltx2 nvfp4: {name} is in neither the NVFP4 file nor the bf16 transformer fallback ({key})"
                    )));
                }
                crate::rt::log::info(format_args!(
                    "ltx2 nvfp4: {name} from the bf16 transformer fallback"
                ));
                cuda_tensor_shaped(fb, &key, &[1, dv])?
            }
            None => return Err(e),
        },
    };
    t.pin_device()?;
    Ok(Some(t))
}

impl Ltx2Transformer {
    /// Re-fuse attached LoRA linears at `s`. No disk, no DiT reload.
    pub fn set_lora_strength(&mut self, s: f32) -> Result<()> {
        // The AdaLN linears may carry the adapter: drop the cached modulations.
        self.mods.get_mut().expect("ltx2 mods").clear();
        self.for_each_linear_mut(&mut |lin| {
            if lin.has_lora() {
                lin.set_lora_strength(s)?;
            }
            Ok(())
        })
    }

    fn for_each_linear_mut(&mut self, f: &mut dyn FnMut(&mut Linear) -> Result<()>) -> Result<()> {
        f(&mut self.proj_in)?;
        f(&mut self.audio_proj_in)?;
        if let Some(c) = self.caption_projection.as_mut() {
            c.for_each_linear_mut(f)?;
        }
        if let Some(c) = self.audio_caption_projection.as_mut() {
            c.for_each_linear_mut(f)?;
        }
        self.time_embed.for_each_linear_mut(f)?;
        self.audio_time_embed.for_each_linear_mut(f)?;
        if let Some(p) = self.prompt_adaln.as_mut() {
            p.for_each_linear_mut(f)?;
        }
        if let Some(p) = self.audio_prompt_adaln.as_mut() {
            p.for_each_linear_mut(f)?;
        }
        self.cross_video_scale_shift.for_each_linear_mut(f)?;
        self.cross_audio_scale_shift.for_each_linear_mut(f)?;
        self.cross_video_gate.for_each_linear_mut(f)?;
        self.cross_audio_gate.for_each_linear_mut(f)?;
        f(&mut self.proj_out)?;
        f(&mut self.audio_proj_out)?;
        // Streamed blocks: the skeletons keep every linear that does not
        // stream, which includes each one carrying a LoRA.
        for block in self.blocks.skeletons_mut() {
            block.for_each_linear_mut(f)?;
        }
        Ok(())
    }

    /// Load every block onto the device (37.8 GB as bf16). `keys` names the
    /// checkpoint's layout: the diffusers `transformer/` folder or the single
    /// `ltx-2-19b-*.safetensors`.
    pub fn load(map: &WeightMap, keys: &Keys, cfg: &Ltx2TransformerConfig) -> Result<Self> {
        Self::load_with_residency(map, keys, cfg, Residency::Resident)
    }

    /// [`Self::load`] with the blocks resident or streamed
    /// ([`crate::rt::offload`]): streamed, each block leaves the device as
    /// soon as it is loaded and a forward holds `lookahead + 1` of them.
    pub fn load_with_residency(
        map: &WeightMap,
        keys: &Keys,
        cfg: &Ltx2TransformerConfig,
        residency: Residency,
    ) -> Result<Self> {
        Self::load_blocks_with(
            map,
            keys,
            cfg,
            &(0..cfg.num_layers).collect::<Vec<_>>(),
            residency,
            DitFormat::Dense,
            None,
        )
    }

    /// [`Self::load_with_residency`] under a DiT format. The comfy NVFP4
    /// single file is audited first (every linear classified, the split
    /// logged), its quantized linears placed on NVFP4 tensor cores, and
    /// `keyframes_abs_pos_embedding` taken from `fallback` (the bf16
    /// transformer folder) when the file omits it. Resident only: a
    /// streamed block ring cannot hold published-NVFP4 linears, and the
    /// graph capture needs stable weight addresses.
    pub fn load_with_format(
        map: &WeightMap,
        fallback: Option<&WeightMap>,
        keys: &Keys,
        cfg: &Ltx2TransformerConfig,
        residency: Residency,
        format: DitFormat,
    ) -> Result<Self> {
        if format.is_comfy_nvfp4() {
            if residency.is_streamed() {
                return Err(msg(
                    "ltx2 nvfp4: the comfy NVFP4 DiT loads resident only (dit offload 'resident'); streamed blocks cannot hold published-NVFP4 linears",
                ));
            }
            super::nvfp4::require_tensor_cores()?;
            let audit = super::nvfp4::audit(map, cfg)?;
            crate::rt::log::info(format_args!("{}", audit.describe()));
        }
        Self::load_blocks_with(
            map,
            keys,
            cfg,
            &(0..cfg.num_layers).collect::<Vec<_>>(),
            residency,
            format,
            fallback,
        )
    }

    /// [`Self::load`] with only the listed blocks (in that order) — the globals
    /// are always loaded. For the key-manifest tests, which check the loader at
    /// the production config without materialising 19B parameters; a model
    /// loaded this way is not the model.
    #[cfg(test)]
    pub(crate) fn load_blocks(
        map: &WeightMap,
        keys: &Keys,
        cfg: &Ltx2TransformerConfig,
        which: &[usize],
    ) -> Result<Self> {
        Self::load_blocks_with(
            map,
            keys,
            cfg,
            which,
            Residency::Resident,
            DitFormat::Dense,
            None,
        )
    }

    fn load_blocks_with(
        map: &WeightMap,
        keys: &Keys,
        cfg: &Ltx2TransformerConfig,
        which: &[usize],
        residency: Residency,
        format: DitFormat,
        fallback: Option<&WeightMap>,
    ) -> Result<Self> {
        // FASTVIDEO_NVFP4 on LTX-2 is sol-engine's video-FFN scope only.
        crate::rt::nvfp4::enter_ltx_video_ffn_scope();
        if cfg.norm_elementwise_affine
            || cfg.patch_size != 1
            || cfg.patch_size_t != 1
            || !cfg.attention_bias
            || !cfg.attention_out_bias
        {
            return Err(msg(
                "ltx2 dit: expected weightless block norms, 1x1x1 patches and biased attention",
            ));
        }
        if cfg.cross_attention_dim != cfg.inner_dim()
            || cfg.audio_cross_attention_dim != cfg.audio_inner_dim()
        {
            return Err(msg("ltx2 dit: cross_attention_dim must match each stream width (projected text or connector output)"));
        }
        let (dv, da, eps) = (cfg.inner_dim(), cfg.audio_inner_dim(), cfg.norm_eps as f32);
        let (hv, ha) = (cfg.num_attention_heads, cfg.audio_num_attention_heads);
        let video_dims = AttentionDims {
            query_dim: dv,
            context_dim: dv,
            heads: hv,
            head_dim: cfg.attention_head_dim,
        };
        let audio_dims = AttentionDims {
            query_dim: da,
            context_dim: da,
            heads: ha,
            head_dim: cfg.audio_attention_head_dim,
        };
        // Both directions attend in the audio head layout.
        let a2v_dims = AttentionDims {
            query_dim: dv,
            context_dim: da,
            ..audio_dims
        };
        let v2a_dims = AttentionDims {
            query_dim: da,
            context_dim: dv,
            ..audio_dims
        };
        let video_mod_rows = if cfg.cross_attn_mod { 9 } else { 6 };
        let audio_mod_rows = if cfg.audio_cross_attn_mod { 9 } else { 6 };
        let prompt_mod = cfg.cross_attn_mod || cfg.audio_cross_attn_mod;

        let mut blocks = BlockWeights::new("ltx2 dit", residency);
        for &i in which {
            if i >= cfg.num_layers {
                return Err(msg(format!(
                    "ltx2 dit: block {i} of a {}-block model",
                    cfg.num_layers
                )));
            }
            let p = format!("transformer_blocks.{i}");
            let attn = |name: &str, dims: AttentionDims, gated: bool| {
                Attention::load_with_format(
                    map,
                    keys,
                    &format!("{p}.{name}"),
                    dims,
                    eps,
                    gated,
                    format,
                )
            };
            let video_gated = cfg.gated_attn;
            let audio_gated = cfg.audio_gated_attn;
            blocks.push(Block {
                video: StreamBlock {
                    attn1: attn("attn1", video_dims, video_gated)?,
                    attn2: attn("attn2", video_dims, video_gated)?,
                    ff: FeedForward::load_scoped_with_format(
                        map,
                        keys,
                        &format!("{p}.ff"),
                        dv,
                        cfg.ff_inner_dim(),
                        cfg.ff_bias,
                        // The comfy file is already quantized; the
                        // quantize-at-load rule is the dense DiT's.
                        if format.is_comfy_nvfp4() {
                            None
                        } else {
                            crate::rt::nvfp4::ltx_video_ffn_rule()
                        },
                        format,
                    )?,
                    scale_shift_table: table(
                        map,
                        &resolve_key(map, keys, &format!("{p}.scale_shift_table"), format)?,
                        video_mod_rows,
                        dv,
                    )?,
                    cross_table: table(
                        map,
                        &resolve_key(
                            map,
                            keys,
                            &format!("{p}.video_a2v_cross_attn_scale_shift_table"),
                            format,
                        )?,
                        5,
                        dv,
                    )?,
                    prompt_table: if prompt_mod {
                        Some(table(
                            map,
                            &resolve_key(
                                map,
                                keys,
                                &format!("{p}.prompt_scale_shift_table"),
                                format,
                            )?,
                            2,
                            dv,
                        )?)
                    } else {
                        None
                    },
                    cross_attn_mod: cfg.cross_attn_mod,
                },
                audio: StreamBlock {
                    attn1: attn("audio_attn1", audio_dims, audio_gated)?,
                    attn2: attn("audio_attn2", audio_dims, audio_gated)?,
                    ff: FeedForward::load_with_format(
                        map,
                        keys,
                        &format!("{p}.audio_ff"),
                        da,
                        cfg.audio_ff_inner_dim(),
                        cfg.audio_ff_bias,
                        format,
                    )?,
                    scale_shift_table: table(
                        map,
                        &resolve_key(map, keys, &format!("{p}.audio_scale_shift_table"), format)?,
                        audio_mod_rows,
                        da,
                    )?,
                    cross_table: table(
                        map,
                        &resolve_key(
                            map,
                            keys,
                            &format!("{p}.audio_a2v_cross_attn_scale_shift_table"),
                            format,
                        )?,
                        5,
                        da,
                    )?,
                    prompt_table: if prompt_mod {
                        Some(table(
                            map,
                            &resolve_key(
                                map,
                                keys,
                                &format!("{p}.audio_prompt_scale_shift_table"),
                                format,
                            )?,
                            2,
                            da,
                        )?)
                    } else {
                        None
                    },
                    cross_attn_mod: cfg.audio_cross_attn_mod,
                },
                audio_to_video: attn("audio_to_video_attn", a2v_dims, video_gated)?,
                video_to_audio: attn("video_to_audio_attn", v2a_dims, audio_gated)?,
            })?;
            if (i + 1) % 8 == 0 || i + 1 == cfg.num_layers {
                let free = crate::rt::device::free_memory()
                    .map_or(-1.0, |(f, _)| f as f64 / f64::from(1u32 << 30));
                crate::rt::log::info(format_args!(
                    "ltx2 dit: loaded block {}/{} ({free:.1} GiB free)",
                    i + 1,
                    cfg.num_layers
                ));
            }
        }
        let ada = |name: &str, dim: usize, rows: usize| {
            AdaLnSingle::load_with_format(map, keys, name, dim, rows, cfg.timestep_proj_dim, format)
        };
        let caption =
            |name: &str, caption: usize, dim: usize| -> Result<Option<CaptionProjection>> {
                if cfg.use_prompt_embeddings {
                    Ok(Some(CaptionProjection::load_with_format(
                        map, keys, name, caption, dim, format,
                    )?))
                } else {
                    Ok(None)
                }
            };
        let prompt_ada = |name: &str, dim: usize| -> Result<Option<AdaLnSingle>> {
            if prompt_mod && cfg.use_prompt_adaln_single {
                Ok(Some(ada(name, dim, 2)?))
            } else {
                Ok(None)
            }
        };
        let keyframes = load_keyframes_abs_pos_with(map, fallback, keys, cfg, dv, format)?;
        crate::rt::log::info(format_args!("{}", blocks.describe()));
        Ok(Self {
            proj_in: load_linear(map, keys, "proj_in", cfg.in_channels, dv, true, format)?,
            audio_proj_in: load_linear(
                map,
                keys,
                "audio_proj_in",
                cfg.audio_in_channels,
                da,
                true,
                format,
            )?,
            caption_projection: caption("caption_projection", cfg.caption_channels, dv)?,
            audio_caption_projection: caption(
                "audio_caption_projection",
                cfg.caption_channels,
                da,
            )?,
            time_embed: ada("time_embed", dv, video_mod_rows)?,
            audio_time_embed: ada("audio_time_embed", da, audio_mod_rows)?,
            prompt_adaln: prompt_ada("prompt_adaln", dv)?,
            audio_prompt_adaln: prompt_ada("audio_prompt_adaln", da)?,
            cross_video_scale_shift: ada("av_cross_attn_video_scale_shift", dv, 4)?,
            cross_audio_scale_shift: ada("av_cross_attn_audio_scale_shift", da, 4)?,
            cross_video_gate: ada("av_cross_attn_video_a2v_gate", dv, 1)?,
            cross_audio_gate: ada("av_cross_attn_audio_v2a_gate", da, 1)?,
            scale_shift_table: table(
                map,
                &resolve_key(map, keys, "scale_shift_table", format)?,
                2,
                dv,
            )?,
            audio_scale_shift_table: table(
                map,
                &resolve_key(map, keys, "audio_scale_shift_table", format)?,
                2,
                da,
            )?,
            proj_out: load_linear(map, keys, "proj_out", dv, cfg.out_channels, true, format)?,
            audio_proj_out: load_linear(
                map,
                keys,
                "audio_proj_out",
                da,
                cfg.audio_out_channels,
                true,
                format,
            )?,
            keyframes_abs_pos_embedding: keyframes,
            blocks,
            ones_video: ones(dv)?,
            ones_audio: ones(da)?,
            fbcache: Default::default(),
            prune: Default::default(),
            stage1: Default::default(),
            mods: Mutex::new(std::collections::HashMap::new()),
            audio_frozen: std::sync::atomic::AtomicBool::new(false),
            perturbation: Mutex::new(Ltx2Perturbation::default()),
            kernel_fusion: None,
            video_segments: Mutex::new(None),
            audio_segments: Mutex::new(None),
            video_frozen: std::sync::atomic::AtomicBool::new(false),
            cfg: cfg.clone(),
        })
    }

    pub fn enable_fbcache(&self) {
        *self.fbcache.lock().expect("ltx2 fbcache") = Some(LtxFbRuntime {
            state: fastvideo_models::ltx2::fbcache::official(),
            armed: true,
            signals: Vec::new(),
            res_v: Vec::new(),
            res_a: Vec::new(),
            pending_v: None,
            pending_a: None,
            active_pass: None,
        });
        crate::rt::log::info(format_args!("{}", fastvideo_models::ltx2::fbcache::APPLIED));
    }

    pub fn begin_fbcache_step(&self, step: usize) {
        let mut slot = self.fbcache.lock().expect("ltx2 fbcache");
        if let Some(runtime) = slot.as_mut() {
            if runtime.armed {
                runtime.state.begin_step(step);
            }
            // Do not set armed=true. After [`Self::disarm_fbcache`] the
            // runtime stays off for stage 2 and the Spark refiner.
        }
    }

    pub fn disarm_fbcache(&self) {
        let mut slot = self.fbcache.lock().expect("ltx2 fbcache");
        if let Some(runtime) = slot.as_mut() {
            runtime.armed = false;
        }
    }

    /// Drop what the step caches hold from the stage that just ran — FBCache
    /// residuals and signals, the stage-1 velocity, the prune reference — so
    /// stage-1-sized buffers do not ride along into stage 2. Which caches are
    /// switched on is left as it is.
    pub fn clear_step_caches(&self) {
        if let Some(rt) = self.fbcache.lock().expect("ltx2 fbcache").as_mut() {
            rt.signals.clear();
            rt.res_v.clear();
            rt.res_a.clear();
            rt.pending_v = None;
            rt.pending_a = None;
            rt.active_pass = None;
        }
        if let Some(rt) = self.stage1.lock().expect("ltx2 stage1").as_mut() {
            rt.last_v = None;
            rt.last_a = None;
        }
        if let Some(rt) = self.prune.lock().expect("ltx2 prune").as_mut() {
            rt.prev.clear();
        }
    }

    pub fn enable_midpoint_prune(&self) {
        *self.prune.lock().expect("ltx2 prune") = Some(LtxPruneRuntime {
            active: false,
            step: None,
            pass: 0,
            prev: Vec::new(),
        });
        crate::rt::log::info(format_args!(
            "{}",
            fastvideo_models::ltx2::pisa::PRUNE_APPLIED
        ));
    }

    /// Start a denoise step: the next forward is pass 0 of `step`.
    pub fn arm_prune_step(&self, step: usize) {
        let mut slot = self.prune.lock().expect("ltx2 prune");
        if let Some(runtime) = slot.as_mut() {
            runtime.step = Some(step);
            runtime.pass = 0;
        }
    }

    pub fn set_prune_active(&self, active: bool) {
        let mut slot = self.prune.lock().expect("ltx2 prune");
        if let Some(runtime) = slot.as_mut() {
            runtime.active = active;
        }
    }

    /// Per-token video timesteps for the following forwards (a conditioned
    /// stage); `None` or empty restores the plain `sigma` everywhere. Segments
    /// must be sorted and disjoint. FBCache, the midpoint prune and the
    /// stage-1 cache are bypassed while segments are set.
    pub fn set_video_conditioning(&self, segments: Option<Vec<VideoTimestepSegment>>) {
        *self.video_segments.lock().expect("ltx2 video segments") =
            segments.filter(|s| !s.is_empty());
    }

    /// Audio-to-video (`ModalitySpec(frozen=True)`, `a2vid_two_stage.py`):
    /// every audio token is clean conditioning. Its per-token timesteps are 0
    /// (`denoise_mask` zeroed), and so is the audio `Modality.sigma`
    /// (`modality_from_latent_state`), which the audio prompt AdaLN and the
    /// video side's a->v gate read (`transformer_args.py`). The video stream,
    /// the audio side's v->a gate and the video prompt AdaLN keep the video
    /// sigma. `false` restores the joint T2AV modulation.
    pub fn set_audio_frozen(&self, frozen: bool) {
        self.audio_frozen
            .store(frozen, std::sync::atomic::Ordering::Relaxed);
    }

    /// The perturbation of the forwards that follow (a guided pass,
    /// `_guided_denoise`); [`Ltx2Perturbation::default`] restores the plain
    /// forward.
    pub fn set_perturbation(&self, p: Ltx2Perturbation) {
        *self.perturbation.lock().expect("ltx2 perturbation") = p;
    }

    fn perturbation(&self) -> Ltx2Perturbation {
        self.perturbation.lock().expect("ltx2 perturbation").clone()
    }

    /// Whether the audio stream is frozen ([`Self::set_audio_frozen`]).
    pub fn audio_frozen(&self) -> bool {
        self.audio_frozen.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Per-token audio timesteps for the following forwards (retake of the
    /// audio: `TemporalRegionMask` on the audio stream); `None` or empty
    /// restores the plain `sigma`. Segments must be sorted and disjoint. The
    /// forwards run [`Self::forward_segmented`] while they are set.
    pub fn set_audio_conditioning(&self, segments: Option<Vec<VideoTimestepSegment>>) {
        *self.audio_segments.lock().expect("ltx2 audio segments") =
            segments.filter(|s| !s.is_empty());
    }

    /// Retake `replace_audio` (`ModalitySpec(frozen=True)` on the video):
    /// the video `Modality.sigma` is 0, which the video prompt AdaLN and the
    /// audio side's v->a gate read. The per-token video timesteps are set as
    /// segments at mask 0 ([`Self::set_video_conditioning`]).
    pub fn set_video_frozen(&self, frozen: bool) {
        self.video_frozen
            .store(frozen, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether the video stream is frozen ([`Self::set_video_frozen`]).
    pub fn video_frozen(&self) -> bool {
        self.video_frozen.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Whether per-token video or audio timesteps are set.
    pub fn video_conditioned(&self) -> bool {
        self.video_segments
            .lock()
            .expect("ltx2 video segments")
            .is_some()
            || self
                .audio_segments
                .lock()
                .expect("ltx2 audio segments")
                .is_some()
    }

    pub fn enable_stage1_cache(&self) {
        *self.stage1.lock().expect("ltx2 stage1") = Some(LtxStage1Runtime {
            last_v: None,
            last_a: None,
        });
        crate::rt::log::info(format_args!(
            "{}",
            fastvideo_models::ltx2::pisa::STAGE1_CACHE_APPLIED
        ));
    }

    pub fn stage1_reuse(&self, step: usize) -> Option<(CudaTensor, CudaTensor)> {
        if !fastvideo_models::ltx2::stage1_skips_step(step) {
            return None;
        }
        let slot = self.stage1.lock().expect("ltx2 stage1");
        let runtime = slot.as_ref()?;
        Some((runtime.last_v.clone()?, runtime.last_a.clone()?))
    }

    pub fn stage1_store(&self, video: &CudaTensor, audio: &CudaTensor) {
        let mut slot = self.stage1.lock().expect("ltx2 stage1");
        if let Some(runtime) = slot.as_mut() {
            runtime.last_v = Some(video.clone());
            runtime.last_a = Some(audio.clone());
        }
    }

    fn index_video_ropes(&self, ropes: &Ropes, kept: &KeptTokens) -> Result<Ropes> {
        #[cfg(feature = "cuda")]
        if let Some(idx) = kept.dev.as_ref() {
            if let (Some(video), Some(cross_video)) = (
                ropes.video.index_tokens_device(idx)?,
                ropes.cross_video.index_tokens_device(idx)?,
            ) {
                return Ok(Ropes {
                    video,
                    audio: ropes.audio.clone(),
                    cross_video,
                    cross_audio: ropes.cross_audio.clone(),
                });
            }
        }
        Ok(Ropes {
            video: ropes.video.index_tokens(&kept.host)?,
            audio: ropes.audio.clone(),
            cross_video: ropes.cross_video.index_tokens(&kept.host)?,
            cross_audio: ropes.cross_audio.clone(),
        })
    }

    /// This forward's prune pass, and — on a prune step with that pass's
    /// previous hidden in hand — the kept tokens and their rows. The feature
    /// norm is reduced on the device; only the `[S]` scores come back for the
    /// top-k, and the kept indices go up once.
    #[allow(clippy::type_complexity)]
    fn gather_prune(
        &self,
        xv: &CudaTensor,
    ) -> Result<(Option<usize>, Option<(KeptTokens, CudaTensor)>)> {
        let mut slot = self.prune.lock().expect("ltx2 prune");
        let Some(runtime) = slot.as_mut() else {
            return Ok((None, None));
        };
        if !runtime.active {
            return Ok((None, None));
        }
        let Some(step) = runtime.step else {
            return Ok((None, None));
        };
        let pass = runtime.pass;
        runtime.pass += 1;
        let has_prev = runtime.prev.get(pass).is_some_and(Option::is_some);
        if !fastvideo_models::ltx2::prunes_step(step) || !has_prev {
            return Ok((Some(pass), None));
        }
        let (seq, dim) = (xv.shape[1], xv.shape[2]);
        let ratio = fastvideo_models::ltx2::pisa::PRUNE_RATIO;
        #[cfg(feature = "cuda")]
        if let Some(x) = xv.dev()? {
            let scores = crate::rt::ops::ltx_row_sumsq_device(&x, seq, dim)?;
            let scores = CudaTensor::from_device_slice(scores, vec![seq])?
                .host_cow()?
                .into_owned();
            let idx = fastvideo_models::ltx2::keep_indices_from_scores(&scores, ratio);
            if idx.len() >= seq {
                return Ok((Some(pass), None));
            }
            let dev = crate::rt::device::global_device()
                .ok_or_else(|| msg("ltx2 prune: no global CUDA device"))?;
            let idx32: Vec<u32> = idx.iter().map(|&i| i as u32).collect();
            let idx_dev = dev
                .stream
                .memcpy_stod(&idx32)
                .map_err(|e| msg(e.to_string()))?;
            crate::rt::stats::record_h2d(idx32.len());
            let rows = crate::rt::ops::index_select_rows_dev_idx(&x, dim, &idx_dev)?;
            let kept = xv.keep_dtype(CudaTensor::from_device_slice(
                rows,
                vec![1, idx.len(), dim],
            )?)?;
            return Ok((
                Some(pass),
                Some((
                    KeptTokens {
                        host: idx,
                        dev: Some(idx_dev),
                    },
                    kept,
                )),
            ));
        }
        let host = xv.reshape(vec![seq, dim])?.host_cow()?.into_owned();
        let idx = fastvideo_models::ltx2::feat_norm_keep_indices(&host, seq, dim, ratio);
        if idx.len() >= seq {
            return Ok((Some(pass), None));
        }
        let kept = xv
            .reshape(vec![seq, dim])?
            .index_select_rows(&idx)?
            .reshape(vec![1, idx.len(), dim])?;
        Ok((
            Some(pass),
            Some((
                KeptTokens {
                    host: idx,
                    #[cfg(feature = "cuda")]
                    dev: None,
                },
                kept,
            )),
        ))
    }

    /// Kept rows back into this pass's previous full hidden; that becomes the
    /// pass's new previous hidden.
    fn scatter_prune(&self, kept: CudaTensor, idx: &KeptTokens, pass: usize) -> Result<CudaTensor> {
        let mut slot = self.prune.lock().expect("ltx2 prune");
        let runtime = slot.as_mut().expect("ltx2 prune");
        let prev = runtime.prev[pass].as_ref().expect("ltx2 prune prev");
        let (seq, dim) = (prev.shape[1], prev.shape[2]);
        #[cfg(feature = "cuda")]
        if let (Some(idx_dev), Some(base), Some(src)) = (idx.dev.as_ref(), prev.dev()?, kept.dev()?)
        {
            let full = crate::rt::ops::ltx_index_copy_rows_device(&base, &src, idx_dev, dim)?;
            let out = prev.keep_dtype(CudaTensor::from_device_slice(full, vec![1, seq, dim])?)?;
            runtime.prev[pass] = Some(out.clone());
            return Ok(out);
        }
        let prev_host = prev.reshape(vec![seq, dim])?.host_cow()?.into_owned();
        let kept_host = kept
            .reshape(vec![idx.host.len(), dim])?
            .host_cow()?
            .into_owned();
        let full =
            fastvideo_models::ltx2::scatter_prev(&prev_host, seq, dim, &idx.host, &kept_host);
        let out = CudaTensor::from_vec(full, vec![1, seq, dim])?;
        runtime.prev[pass] = Some(out.clone());
        Ok(out)
    }

    fn store_prune_full(&self, xv: &CudaTensor, pass: Option<usize>) -> Result<()> {
        let Some(pass) = pass else {
            return Ok(());
        };
        let mut slot = self.prune.lock().expect("ltx2 prune");
        if let Some(runtime) = slot.as_mut() {
            if runtime.active {
                if runtime.prev.len() <= pass {
                    runtime.prev.resize(pass + 1, None);
                }
                runtime.prev[pass] = Some(xv.clone());
            }
        }
        Ok(())
    }

    fn begin_fb_pass(&self, xv: &CudaTensor, xa: &CudaTensor) -> Result<bool> {
        let mut slot = self.fbcache.lock().expect("ltx2 fbcache");
        let Some(runtime) = slot.as_mut() else {
            return Ok(false);
        };
        if !runtime.armed {
            return Ok(false);
        }
        runtime.pending_v = Some(xv.clone());
        runtime.pending_a = Some(xa.clone());
        Ok(true)
    }

    fn decide_fb_after_block0(&self, xv: &CudaTensor, xa: &CudaTensor) -> Result<bool> {
        let mut slot = self.fbcache.lock().expect("ltx2 fbcache");
        let runtime = slot.as_mut().expect("ltx2 fbcache");
        let v_in = runtime.pending_v.as_ref().expect("ltx2 fb v_in");
        let signal = xv.sub(v_in)?;
        let distance = if runtime.state.needs_signal_next() {
            let prev = runtime
                .signals
                .get(runtime.state.current_pass())
                .and_then(Option::as_ref)
                .ok_or_else(|| msg("ltx2 fbcache: no previous signal"))?;
            Signal::Distance(relative_l1(&signal, prev)?)
        } else {
            Signal::None
        };
        let decision = runtime
            .state
            .decide_next(distance)
            .map_err(|e| msg(e.to_string()))?;
        let pass = runtime.state.last_pass();
        while runtime.signals.len() <= pass {
            runtime.signals.push(None);
            runtime.res_v.push(None);
            runtime.res_a.push(None);
        }
        runtime.signals[pass] = Some(signal);
        runtime.active_pass = Some(pass);
        if decision.reuse() {
            runtime.state.note_reused(Lane(pass));
            crate::rt::log::debug(format_args!(
                "ltx2 fbcache reuse step pass {pass} reason {}",
                decision.reason
            ));
            Ok(true)
        } else {
            let _ = xa;
            Ok(false)
        }
    }

    fn reuse_fb_residual(&self) -> Result<(CudaTensor, CudaTensor)> {
        let slot = self.fbcache.lock().expect("ltx2 fbcache");
        let runtime = slot.as_ref().expect("ltx2 fbcache");
        let pass = runtime.active_pass.expect("ltx2 fb pass");
        let v_in = runtime.pending_v.as_ref().expect("ltx2 fb v_in");
        let a_in = runtime.pending_a.as_ref().expect("ltx2 fb a_in");
        let xv = v_in.add(runtime.res_v[pass].as_ref().expect("ltx2 fb res_v"))?;
        let xa = a_in.add(runtime.res_a[pass].as_ref().expect("ltx2 fb res_a"))?;
        Ok((xv, xa))
    }

    fn finish_fb(&self, xv: &CudaTensor, xa: &CudaTensor) -> Result<()> {
        let mut slot = self.fbcache.lock().expect("ltx2 fbcache");
        let runtime = slot.as_mut().expect("ltx2 fbcache");
        let pass = runtime.active_pass.take().expect("ltx2 fb pass");
        let v_in = runtime.pending_v.take().expect("ltx2 fb v_in");
        let a_in = runtime.pending_a.take().expect("ltx2 fb a_in");
        while runtime.res_v.len() <= pass {
            runtime.res_v.push(None);
            runtime.res_a.push(None);
        }
        runtime.res_v[pass] = Some(xv.sub(&v_in)?);
        runtime.res_a[pass] = Some(xa.sub(&a_in)?);
        runtime
            .state
            .note_computed(Lane(pass), Refresh::None)
            .map_err(|e| msg(e.to_string()))?;
        Ok(())
    }

    /// [`ForwardMods`] at `timestep`: the eight AdaLN MLPs share one uploaded
    /// sinusoid (two when the a↔v gate timestep differs), and a second forward
    /// at the same timestep (the uncond pass of CFG) reuses the result.
    fn modulations(&self, timestep: f32) -> Result<ForwardMods> {
        let key = timestep.to_bits();
        let frozen = self.audio_frozen();
        let vfrozen = self.video_frozen();
        if let Some(m) = self
            .mods
            .lock()
            .expect("ltx2 mods")
            .get(&(key, frozen, vfrozen))
        {
            return Ok(m.clone());
        }
        // The a↔v gate embedders see the timestep rescaled by
        // cross_attn_timestep_scale_multiplier / timestep_scale_multiplier (= 1).
        let gate_scale = (self.cfg.cross_attn_timestep_scale_multiplier
            / self.cfg.timestep_scale_multiplier) as f32;
        let gate_t = timestep * gate_scale;
        let s = timestep_sinusoid(timestep, self.cfg.timestep_proj_dim)?;
        let s_gate = if gate_t.to_bits() == key {
            s.clone()
        } else {
            timestep_sinusoid(gate_t, self.cfg.timestep_proj_dim)?
        };
        // Frozen audio (A2V): the audio stream's own timestep and its sigma are
        // 0 (`modality_from_latent_state`); the video's a->v gate reads the
        // audio sigma (`_prepare_cross_attention_timestep`, cross modality).
        let (s_audio, s_audio_gate) = if frozen {
            let z = timestep_sinusoid(0.0, self.cfg.timestep_proj_dim)?;
            (z.clone(), z)
        } else {
            (s.clone(), s_gate.clone())
        };
        // Frozen video (retake `replace_audio`): the video sigma is 0 for its
        // prompt AdaLN and for the audio side's v->a gate; its per-token
        // timesteps come from the segments.
        let (s_video_sigma, s_video_gate) = if vfrozen {
            let z = timestep_sinusoid(0.0, self.cfg.timestep_proj_dim)?;
            (z.clone(), z)
        } else {
            (s.clone(), s_gate.clone())
        };
        let (v_main, v_embedded) = self.time_embed.forward(&s)?;
        let (a_main, a_embedded) = self.audio_time_embed.forward(&s_audio)?;
        let (v_prompt, a_prompt) = match (&self.prompt_adaln, &self.audio_prompt_adaln) {
            (Some(p), Some(a)) => (
                Some(p.forward(&s_video_sigma)?.0),
                Some(a.forward(&s_audio)?.0),
            ),
            _ => (None, None),
        };
        let mods = ForwardMods {
            video: StepModulation {
                main: v_main,
                cross: self.cross_video_scale_shift.forward(&s)?.0,
                gate: self.cross_video_gate.forward(&s_audio_gate)?.0,
            },
            audio: StepModulation {
                main: a_main,
                cross: self.cross_audio_scale_shift.forward(&s_audio)?.0,
                gate: self.cross_audio_gate.forward(&s_video_gate)?.0,
            },
            v_prompt,
            a_prompt,
            v_embedded,
            a_embedded,
        };
        self.mods
            .lock()
            .expect("ltx2 mods")
            .insert((key, frozen, vfrozen), mods.clone());
        Ok(mods)
    }

    /// Compute (and keep) the modulations of every timestep in
    /// `timesteps`, outside any CUDA graph capture: a captured forward
    /// then only reads them. See the `mods` field.
    pub fn pin_modulations(&self, timesteps: &[f32]) -> Result<()> {
        for &t in timesteps {
            self.modulations(t)?;
        }
        Ok(())
    }

    /// Why a CUDA graph capture of [`Self::forward`] would not replay
    /// faithfully right now, or `None` when it would: streamed blocks
    /// (ring copies, cloned skeletons), the step caches (FBCache,
    /// prune, stage-1 reuse — host state and host reads inside the
    /// forward), per-token conditioning segments, frozen streams and
    /// guided perturbations. The graph denoise refuses with this
    /// reason rather than capturing a different computation.
    pub fn graph_capture_blocker(&self) -> Option<String> {
        if self.residency().is_streamed() {
            return Some("the DiT blocks are streamed (resident only)".into());
        }
        if self.fbcache.lock().expect("ltx2 fbcache").is_some() {
            return Some("FBCache is armed".into());
        }
        if self.prune.lock().expect("ltx2 prune").is_some() {
            return Some("the midpoint prune is armed".into());
        }
        if self.stage1.lock().expect("ltx2 stage1").is_some() {
            return Some("stage-1 velocity reuse is armed".into());
        }
        if self
            .video_segments
            .lock()
            .expect("ltx2 video segments")
            .is_some()
            || self
                .audio_segments
                .lock()
                .expect("ltx2 audio segments")
                .is_some()
        {
            return Some("per-token conditioning segments are set".into());
        }
        if self.audio_frozen() || self.video_frozen() {
            return Some("a stream is frozen (a2v / retake)".into());
        }
        if !self.perturbation().is_none() {
            return Some("a guided perturbation is set".into());
        }
        None
    }

    /// Where the blocks live for this run.
    pub fn residency(&self) -> Residency {
        self.blocks.residency()
    }

    /// Log (and reset) the block streaming counters: H2D throughput and how
    /// much of each copy the previous block's compute hid.
    pub fn report_offload(&self, what: &str) -> crate::rt::offload::OffloadStats {
        self.blocks.report(what)
    }

    /// Streamed: free the device slots until the next forward. Resident:
    /// nothing.
    pub fn release_offload_device(&self) {
        self.blocks.release_device();
    }

    pub fn config(&self) -> &Ltx2TransformerConfig {
        &self.cfg
    }

    /// Connector text at `[1, T, caption_channels]` or, when
    /// `use_prompt_embeddings` is false, already at each stream's width.
    pub fn project_text(&self, video: &CudaTensor, audio: &CudaTensor) -> Result<TextConditioning> {
        Ok(TextConditioning {
            video: match &self.caption_projection {
                Some(p) => p.forward(video)?,
                None => video.clone(),
            },
            audio: match &self.audio_caption_projection {
                Some(p) => p.forward(audio)?,
                None => audio.clone(),
            },
        })
    }

    /// One joint forward. `video`: packed latents `[1, S, 128]`; `audio`:
    /// `[1, L, 128]`; `timestep` = `1000·sigma`, shared by both streams.
    /// Returns the two velocities, same shapes.
    pub fn forward(
        &self,
        video: &CudaTensor,
        audio: &CudaTensor,
        text: &TextConditioning,
        timestep: f32,
        ropes: &Ropes,
        observer: Option<BlockObserver<'_>>,
    ) -> Result<(CudaTensor, CudaTensor)> {
        self.forward_sol(
            video,
            audio,
            text,
            timestep,
            ropes,
            observer,
            Ltx2VideoAttn::Off,
        )
    }

    /// [`Self::forward`] with a stage-2 video self-attention plan.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_sol(
        &self,
        video: &CudaTensor,
        audio: &CudaTensor,
        text: &TextConditioning,
        timestep: f32,
        ropes: &Ropes,
        observer: Option<BlockObserver<'_>>,
        route: Ltx2VideoAttn,
    ) -> Result<(CudaTensor, CudaTensor)> {
        self.forward_probed(video, audio, text, timestep, ropes, observer, None, route)
    }

    /// Run every following forward under the block fusions a load plan
    /// decided (the fuse stage, ADR-0017; `crate::rt::fuse::installed`).
    pub fn install_kernel_fusion(&mut self, fusion: crate::rt::fuse::BlockFusion) {
        self.kernel_fusion = Some(fusion);
    }

    /// [`Self::forward`] with sub-layer taps handed to `probe`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_probed(
        &self,
        video: &CudaTensor,
        audio: &CudaTensor,
        text: &TextConditioning,
        timestep: f32,
        ropes: &Ropes,
        observer: Option<BlockObserver<'_>>,
        probe: Option<Probe<'_>>,
        route: Ltx2VideoAttn,
    ) -> Result<(CudaTensor, CudaTensor)> {
        crate::rt::fuse::installed(self.kernel_fusion, || {
            self.forward_probed_inner(video, audio, text, timestep, ropes, observer, probe, route)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_probed_inner(
        &self,
        video: &CudaTensor,
        audio: &CudaTensor,
        text: &TextConditioning,
        timestep: f32,
        ropes: &Ropes,
        mut observer: Option<BlockObserver<'_>>,
        mut probe: Option<Probe<'_>>,
        route: Ltx2VideoAttn,
    ) -> Result<(CudaTensor, CudaTensor)> {
        if video.rank() != 3 || audio.rank() != 3 || video.shape[0] != 1 || audio.shape[0] != 1 {
            return Err(msg(format!(
                "ltx2 dit expects [1, S, C] and [1, L, C], got {:?} and {:?}",
                video.shape, audio.shape
            )));
        }
        let segments = self
            .video_segments
            .lock()
            .expect("ltx2 video segments")
            .clone();
        let audio_segments = self
            .audio_segments
            .lock()
            .expect("ltx2 audio segments")
            .clone();
        if segments.is_some() || audio_segments.is_some() || self.video_frozen() {
            return self.forward_segmented(
                video,
                audio,
                text,
                timestep,
                ropes,
                observer,
                segments.as_deref().unwrap_or(&[]),
                audio_segments.as_deref(),
                route,
            );
        }
        let eps = self.cfg.norm_eps as f32;
        let ForwardMods {
            video: v_mod,
            audio: a_mod,
            v_prompt,
            a_prompt,
            v_embedded,
            a_embedded,
        } = self.modulations(timestep)?;

        let mut xv = self.proj_in.forward(video)?;
        let mut xa = self.audio_proj_in.forward(audio)?;
        let (prune_pass, pruned) = self.gather_prune(&xv)?;
        let pruned_ropes = if let Some((idx, kept)) = &pruned {
            xv = kept.clone();
            Some(self.index_video_ropes(ropes, idx)?)
        } else {
            None
        };
        let ropes = pruned_ropes.as_ref().unwrap_or(ropes);
        let fb = self.begin_fb_pass(&xv, &xa)?;
        let mut skipped = false;
        // FASTVIDEO_DUMP_DIR, first step of a stage: the packed inputs and each
        // block's output (video every 64th row, audio whole).
        let dump_blocks = crate::rt::dump::blocks();
        if dump_blocks {
            use crate::rt::dump::{named, rows_strided, BLOCK_ROW_STRIDE};
            rows_strided(&named("step00_video_in"), &xv, BLOCK_ROW_STRIDE)?;
            rows_strided(&named("step00_audio_in"), &xa, 1)?;
        }
        for i in 0..self.blocks.len() {
            let tap = Tap {
                probe: probe.as_mut(),
                block: i,
            };
            (xv, xa) = self.blocks.with(i, |block| {
                self.block(
                    block,
                    xv,
                    xa,
                    text,
                    &v_mod,
                    &a_mod,
                    v_prompt.as_ref(),
                    a_prompt.as_ref(),
                    ropes,
                    eps,
                    tap,
                    route,
                )
            })?;
            if let Some(obs) = observer.as_mut() {
                obs(i, &xv, &xa)?;
            }
            if dump_blocks {
                use crate::rt::dump::{named, rows_strided, BLOCK_ROW_STRIDE};
                rows_strided(
                    &named(&format!("step00_video_block_{i}")),
                    &xv,
                    BLOCK_ROW_STRIDE,
                )?;
                rows_strided(&named(&format!("step00_audio_block_{i}")), &xa, 1)?;
            }
            if fb && i == 0 && self.decide_fb_after_block0(&xv, &xa)? {
                skipped = true;
                (xv, xa) = self.reuse_fb_residual()?;
                break;
            }
        }
        if fb && !skipped {
            self.finish_fb(&xv, &xa)?;
        }
        if let (Some((idx, _)), Some(pass)) = (pruned, prune_pass) {
            xv = self.scatter_prune(xv, &idx, pass)?;
        } else {
            self.store_prune_full(&xv, prune_pass)?;
        }
        let mut head = |stream: &str,
                        x: &CudaTensor,
                        tab: &CudaTensor,
                        e: &CudaTensor,
                        out: &Linear|
         -> Result<CudaTensor> {
            // (shift, scale) = table[2, D] + embedded; LayerNorm here, not RMSNorm.
            let dim = e.shape[1];
            let mods = tab.add(e)?.reshape(vec![1, 2, dim])?;
            let modulated = x.ln_adaln_e(&mods, 1, 0, eps)?;
            if let Some(p) = probe.as_mut() {
                p(
                    &format!("head.{stream}.norm"),
                    &x.layer_norm(eps, None, None)?,
                )?;
                p(&format!("head.{stream}.modulated"), &modulated)?;
            }
            out.forward(&modulated)
        };
        Ok((
            head(
                "video",
                &xv,
                &self.scale_shift_table,
                &v_embedded,
                &self.proj_out,
            )?,
            head(
                "audio",
                &xa,
                &self.audio_scale_shift_table,
                &a_embedded,
                &self.audio_proj_out,
            )?,
        ))
    }

    /// The video modulation at a per-token timestep: `(main, cross,
    /// embedded)` from `time_embed` and the video a<->v scale/shift embedder
    /// (the a<->v *gate* and the prompt AdaLN see the scalar `sigma`,
    /// `transformer_args.py:_prepare_cross_attention_timestep`).
    fn video_mods_at(&self, timestep: f32) -> Result<(CudaTensor, CudaTensor, CudaTensor)> {
        let s = timestep_sinusoid(timestep, self.cfg.timestep_proj_dim)?;
        let (main, embedded) = self.time_embed.forward(&s)?;
        let cross = self.cross_video_scale_shift.forward(&s)?.0;
        Ok((main, cross, embedded))
    }

    /// [`Self::forward_probed`] with per-token video timesteps: rows in a
    /// segment run at `mask * timestep`, the rest at `timestep`
    /// (`Modality.timesteps = denoise_mask * sigma`). Every video-side
    /// modulation (block AdaLN, text-query AdaLN and gate, a<->v scale/shift,
    /// output head) is applied per run of rows; attention and the FFN see the
    /// whole stream. The audio stream, the a<->v gates and the prompt AdaLN
    /// use the scalar timestep, as in the reference. FBCache and the
    /// midpoint prune do not run here.
    #[allow(clippy::too_many_arguments)]
    fn forward_segmented(
        &self,
        video: &CudaTensor,
        audio: &CudaTensor,
        text: &TextConditioning,
        timestep: f32,
        ropes: &Ropes,
        mut observer: Option<BlockObserver<'_>>,
        segments: &[VideoTimestepSegment],
        audio_segments: Option<&[VideoTimestepSegment]>,
        route: Ltx2VideoAttn,
    ) -> Result<(CudaTensor, CudaTensor)> {
        let eps = self.cfg.norm_eps as f32;
        let rows = video.shape[1];
        let base = self.modulations(timestep)?;
        let runs = timestep_runs(segments, rows, timestep, "video")?;
        // Per-token audio timesteps (a retake of the audio): the audio stream's
        // own modulations per run; `None` keeps the scalar path.
        let audio_pieces = match audio_segments {
            None => None,
            Some(segs) => {
                let mut cache: Vec<(u32, (CudaTensor, CudaTensor, CudaTensor))> = Vec::new();
                let mut pieces = Vec::new();
                for (start, len, t) in timestep_runs(segs, audio.shape[1], timestep, "audio")? {
                    let mods = if t.to_bits() == timestep.to_bits() {
                        (
                            base.audio.main.clone(),
                            base.audio.cross.clone(),
                            base.a_embedded.clone(),
                        )
                    } else if let Some((_, m)) = cache.iter().find(|(k, _)| *k == t.to_bits()) {
                        m.clone()
                    } else {
                        let m = self.audio_mods_at(t)?;
                        cache.push((t.to_bits(), m.clone()));
                        m
                    };
                    pieces.push(VideoPiece {
                        start,
                        len,
                        main: mods.0,
                        cross: mods.1,
                        embedded: mods.2,
                    });
                }
                Some(pieces)
            }
        };
        let mut cache: Vec<(u32, (CudaTensor, CudaTensor, CudaTensor))> = Vec::new();
        let mut pieces = Vec::with_capacity(runs.len());
        for (start, len, t) in runs {
            let mods = if t.to_bits() == timestep.to_bits() {
                (
                    base.video.main.clone(),
                    base.video.cross.clone(),
                    base.v_embedded.clone(),
                )
            } else if let Some((_, m)) = cache.iter().find(|(k, _)| *k == t.to_bits()) {
                m.clone()
            } else {
                let m = self.video_mods_at(t)?;
                cache.push((t.to_bits(), m.clone()));
                m
            };
            pieces.push(VideoPiece {
                start,
                len,
                main: mods.0,
                cross: mods.1,
                embedded: mods.2,
            });
        }

        let mut xv = self.proj_in.forward(video)?;
        let mut xa = self.audio_proj_in.forward(audio)?;
        let dump_blocks = crate::rt::dump::blocks();
        if dump_blocks {
            use crate::rt::dump::{named, rows_strided, BLOCK_ROW_STRIDE};
            rows_strided(&named("step00_video_in"), &xv, BLOCK_ROW_STRIDE)?;
            rows_strided(&named("step00_audio_in"), &xa, 1)?;
        }
        for i in 0..self.blocks.len() {
            (xv, xa) = self.blocks.with(i, |block| {
                self.block_segmented(
                    block,
                    xv,
                    xa,
                    text,
                    &pieces,
                    audio_pieces.as_deref(),
                    &base,
                    ropes,
                    eps,
                    i,
                    route,
                )
            })?;
            if let Some(obs) = observer.as_mut() {
                obs(i, &xv, &xa)?;
            }
            if dump_blocks {
                use crate::rt::dump::{named, rows_strided, BLOCK_ROW_STRIDE};
                rows_strided(
                    &named(&format!("step00_video_block_{i}")),
                    &xv,
                    BLOCK_ROW_STRIDE,
                )?;
                rows_strided(&named(&format!("step00_audio_block_{i}")), &xa, 1)?;
            }
        }
        let head = |x: &CudaTensor, tab: &CudaTensor, e: &CudaTensor| -> Result<CudaTensor> {
            let dim = e.shape[1];
            let mods = tab.add(e)?.reshape(vec![1, 2, dim])?;
            x.ln_adaln_e(&mods, 1, 0, eps)
        };
        let modulated = if pieces.len() == 1 {
            head(&xv, &self.scale_shift_table, &pieces[0].embedded)?
        } else {
            let mut outs = Vec::with_capacity(pieces.len());
            for p in &pieces {
                outs.push(head(
                    &xv.narrow(1, p.start, p.len)?,
                    &self.scale_shift_table,
                    &p.embedded,
                )?);
            }
            let refs: Vec<&CudaTensor> = outs.iter().collect();
            CudaTensor::cat(&refs, 1)?
        };
        drop(xv);
        let v_out = self.proj_out.forward(&modulated)?;
        drop(modulated);
        let a_modulated = match audio_pieces.as_deref() {
            None => head(&xa, &self.audio_scale_shift_table, &base.a_embedded)?,
            Some([p]) => head(&xa, &self.audio_scale_shift_table, &p.embedded)?,
            Some(ps) => {
                let mut outs = Vec::with_capacity(ps.len());
                for p in ps {
                    outs.push(head(
                        &xa.narrow(1, p.start, p.len)?,
                        &self.audio_scale_shift_table,
                        &p.embedded,
                    )?);
                }
                let refs: Vec<&CudaTensor> = outs.iter().collect();
                CudaTensor::cat(&refs, 1)?
            }
        };
        let a_out = self.audio_proj_out.forward(&a_modulated)?;
        Ok((v_out, a_out))
    }

    /// The audio modulation at a per-token timestep: `(main, cross,
    /// embedded)` from `audio_time_embed` and the audio a<->v scale/shift
    /// embedder (as [`Self::video_mods_at`] for the video).
    fn audio_mods_at(&self, timestep: f32) -> Result<(CudaTensor, CudaTensor, CudaTensor)> {
        let s = timestep_sinusoid(timestep, self.cfg.timestep_proj_dim)?;
        let (main, embedded) = self.audio_time_embed.forward(&s)?;
        let cross = self.cross_audio_scale_shift.forward(&s)?.0;
        Ok((main, cross, embedded))
    }

    /// One block of [`Self::forward_segmented`]: the unfused op order of
    /// [`Self::block`] with every video modulation applied per piece.
    #[allow(clippy::too_many_arguments)]
    fn block_segmented(
        &self,
        b: &Block,
        xv: CudaTensor,
        xa: CudaTensor,
        text: &TextConditioning,
        pieces: &[VideoPiece],
        audio_pieces: Option<&[VideoPiece]>,
        base: &ForwardMods,
        ropes: &Ropes,
        eps: f32,
        layer: usize,
        route: Ltx2VideoAttn,
    ) -> Result<(CudaTensor, CudaTensor)> {
        if let Some(ap) = audio_pieces {
            return self
                .block_segmented_av(b, xv, xa, text, pieces, ap, base, ropes, eps, layer, route);
        }
        let (dv, da) = (xv.shape[2], xa.shape[2]);
        let a_mod = &base.audio;
        let tabs = pieces
            .iter()
            .map(|p| {
                let tab = b.video.scale_shift_table.add(&p.main)?;
                let rows = tab.shape[0];
                Ok(PieceTabs {
                    start: p.start,
                    len: p.len,
                    gates: tab.reshape(vec![1, rows, dv])?,
                    tab,
                    cross: b.video.cross_table.narrow(0, 0, 4)?.add(&p.cross)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let a_tab = b.audio.scale_shift_table.add(&a_mod.main)?;
        let a_gates = a_tab.reshape(vec![1, a_tab.shape[0], da])?;
        let mut tap = Tap {
            probe: None,
            block: layer,
        };
        let pert = self.perturbation();

        // 1. self-attention.
        let xv = {
            let h = per_piece(&xv, &tabs, |x, t| adaln_rows(x, &t.tab, 1, 0, eps))?;
            let u = if pert.skip_video_self_attn.contains(&layer) {
                b.video.attn1.forward_value_only(h)?
            } else {
                video_self_attn(&b.video.attn1, h, &ropes.video, route, layer)?
            };
            let out = per_piece2(&xv, &u, &tabs, |x, u, t| {
                x.residual_gate_add_e(u, &t.gates, 2)
            })?;
            drop((xv, u));
            out
        };
        let (xa, a_h2) = {
            let h = adaln_rows(&xa, &a_tab, 1, 0, eps)?;
            let u = if pert.skip_audio_self_attn.contains(&layer) {
                b.audio.attn1.forward_value_only(h)?
            } else {
                b.audio
                    .attn1
                    .forward_owned(h, None, Some(&ropes.audio), None)?
            };
            gated_then_text_norm(&b.audio, xa, u, &a_gates, &a_tab, &self.ones_audio, eps)?
        };

        // 2. text cross-attention.
        let xv = {
            let h = per_piece(&xv, &tabs, |x, t| {
                let h = x.rms_norm(&self.ones_video, eps)?;
                if b.video.cross_attn_mod {
                    scale_shift(&h, &row(&t.tab, 7)?, &row(&t.tab, 6)?)
                } else {
                    Ok(h)
                }
            })?;
            let mut enc = text.video.clone();
            if let Some(pt) = &b.video.prompt_table {
                let tab_p = match &base.v_prompt {
                    Some(t) => pt.add(t)?,
                    None => pt.clone(),
                };
                enc = scale_shift(&enc, &row(&tab_p, 1)?, &row(&tab_p, 0)?)?;
            }
            let u = b.video.attn2.forward_owned(h, Some(&enc), None, None)?;
            drop(enc);
            let out = if b.video.cross_attn_mod {
                per_piece2(&xv, &u, &tabs, |x, u, t| {
                    x.add(&u.mul(&row(&t.tab, 8)?.reshape(vec![1, 1, dv])?)?)
                })?
            } else {
                xv.add(&u)?
            };
            drop((xv, u));
            out
        };
        let a_cross = b.audio.cross_table.narrow(0, 0, 4)?.add(&a_mod.cross)?;
        let (xa, a2v_kv) = text_cross(
            &b.audio,
            "audio",
            xa,
            a_h2,
            &text.audio,
            &a_tab,
            &self.ones_audio,
            base.a_prompt.as_ref(),
            da,
            eps,
            &mut tap,
            fuse::Norm::AdaLn(fuse::Mod {
                tab: &a_cross,
                scale: 0,
                shift: 1,
            }),
            false,
        )?;

        // 3. audio<->video, both directions from the same pre-update states
        // (skipped whole by the isolated-modality pass).
        let (xv, xa) = if pert.skip_av_cross {
            drop(a2v_kv);
            (xv, xa)
        } else {
            let a2v_gate = row(&b.video.cross_table, 4)?
                .add(&base.video.gate)?
                .reshape(vec![1, 1, dv])?;
            let v2a_gate = row(&b.audio.cross_table, 4)?
                .add(&a_mod.gate)?
                .reshape(vec![1, 1, da])?;
            let a2v = {
                let q = per_piece(&xv, &tabs, |x, t| adaln_rows(x, &t.cross, 0, 1, eps))?;
                let kv = match a2v_kv {
                    Some(kv) => kv,
                    None => adaln_rows(&xa, &a_cross, 0, 1, eps)?,
                };
                b.audio_to_video.forward_owned(
                    q,
                    Some(&kv),
                    Some(&ropes.cross_video),
                    Some(&ropes.cross_audio),
                )?
            };
            let v2a = {
                let q = adaln_rows(&xa, &a_cross, 2, 3, eps)?;
                let kv = per_piece(&xv, &tabs, |x, t| adaln_rows(x, &t.cross, 2, 3, eps))?;
                b.video_to_audio.forward_owned(
                    q,
                    Some(&kv),
                    Some(&ropes.cross_audio),
                    Some(&ropes.cross_video),
                )?
            };
            let xv = {
                let out = xv.residual_gate_add_e(&a2v, &a2v_gate, 0)?;
                drop((xv, a2v));
                out
            };
            let xa = {
                let out = xa.residual_gate_add_e(&v2a, &v2a_gate, 0)?;
                drop((xa, v2a));
                out
            };
            (xv, xa)
        };

        // 4. feed-forward.
        let xv = {
            let h = per_piece(&xv, &tabs, |x, t| adaln_rows(x, &t.tab, 4, 3, eps))?;
            let u = b.video.ff.forward_owned(h)?;
            let out = per_piece2(&xv, &u, &tabs, |x, u, t| {
                x.residual_gate_add_e(u, &t.gates, 5)
            })?;
            drop((xv, u));
            out
        };
        let xa = {
            let h = adaln_rows(&xa, &a_tab, 4, 3, eps)?;
            let u = b.audio.ff.forward_owned(h)?;
            let out = xa.residual_gate_add_e(&u, &a_gates, 5)?;
            drop((xa, u));
            out
        };
        Ok((xv, xa))
    }

    /// [`Self::block_segmented`] with per-token timesteps on both streams (a
    /// retake of the audio): every modulation of each stream is applied per
    /// run of its rows, with the unfused op order; attention, the FFN and the
    /// a<->v gates (the other stream's scalar sigma) see whole streams.
    #[allow(clippy::too_many_arguments)]
    fn block_segmented_av(
        &self,
        b: &Block,
        xv: CudaTensor,
        xa: CudaTensor,
        text: &TextConditioning,
        pieces: &[VideoPiece],
        audio_pieces: &[VideoPiece],
        base: &ForwardMods,
        ropes: &Ropes,
        eps: f32,
        layer: usize,
        route: Ltx2VideoAttn,
    ) -> Result<(CudaTensor, CudaTensor)> {
        let (dv, da) = (xv.shape[2], xa.shape[2]);
        let vt = piece_tabs(pieces, &b.video.scale_shift_table, &b.video.cross_table, dv)?;
        let at = piece_tabs(
            audio_pieces,
            &b.audio.scale_shift_table,
            &b.audio.cross_table,
            da,
        )?;

        // 1. self-attention.
        let xv = {
            let h = per_piece(&xv, &vt, |x, t| adaln_rows(x, &t.tab, 1, 0, eps))?;
            let u = video_self_attn(&b.video.attn1, h, &ropes.video, route, layer)?;
            let out = per_piece2(&xv, &u, &vt, |x, u, t| {
                x.residual_gate_add_e(u, &t.gates, 2)
            })?;
            drop((xv, u));
            out
        };
        let xa = {
            let h = per_piece(&xa, &at, |x, t| adaln_rows(x, &t.tab, 1, 0, eps))?;
            let u = b
                .audio
                .attn1
                .forward_owned(h, None, Some(&ropes.audio), None)?;
            let out = per_piece2(&xa, &u, &at, |x, u, t| {
                x.residual_gate_add_e(u, &t.gates, 2)
            })?;
            drop((xa, u));
            out
        };

        // 2. text cross-attention, per stream.
        let cross = |stream: &StreamBlock,
                     x: CudaTensor,
                     tabs: &[PieceTabs],
                     ones: &CudaTensor,
                     ctx: &CudaTensor,
                     prompt: Option<&CudaTensor>,
                     dim: usize|
         -> Result<CudaTensor> {
            let h = per_piece(&x, tabs, |x, t| {
                let h = x.rms_norm(ones, eps)?;
                if stream.cross_attn_mod {
                    scale_shift(&h, &row(&t.tab, 7)?, &row(&t.tab, 6)?)
                } else {
                    Ok(h)
                }
            })?;
            let mut enc = ctx.clone();
            if let Some(pt) = &stream.prompt_table {
                let tab_p = match prompt {
                    Some(t) => pt.add(t)?,
                    None => pt.clone(),
                };
                enc = scale_shift(&enc, &row(&tab_p, 1)?, &row(&tab_p, 0)?)?;
            }
            let u = stream.attn2.forward_owned(h, Some(&enc), None, None)?;
            drop(enc);
            let out = if stream.cross_attn_mod {
                per_piece2(&x, &u, tabs, |x, u, t| {
                    x.add(&u.mul(&row(&t.tab, 8)?.reshape(vec![1, 1, dim])?)?)
                })?
            } else {
                x.add(&u)?
            };
            Ok(out)
        };
        let xv = cross(
            &b.video,
            xv,
            &vt,
            &self.ones_video,
            &text.video,
            base.v_prompt.as_ref(),
            dv,
        )?;
        let xa = cross(
            &b.audio,
            xa,
            &at,
            &self.ones_audio,
            &text.audio,
            base.a_prompt.as_ref(),
            da,
        )?;

        // 3. audio<->video, both directions from the same pre-update states.
        let a2v_gate = row(&b.video.cross_table, 4)?
            .add(&base.video.gate)?
            .reshape(vec![1, 1, dv])?;
        let v2a_gate = row(&b.audio.cross_table, 4)?
            .add(&base.audio.gate)?
            .reshape(vec![1, 1, da])?;
        let a2v = {
            let q = per_piece(&xv, &vt, |x, t| adaln_rows(x, &t.cross, 0, 1, eps))?;
            let kv = per_piece(&xa, &at, |x, t| adaln_rows(x, &t.cross, 0, 1, eps))?;
            b.audio_to_video.forward_owned(
                q,
                Some(&kv),
                Some(&ropes.cross_video),
                Some(&ropes.cross_audio),
            )?
        };
        let v2a = {
            let q = per_piece(&xa, &at, |x, t| adaln_rows(x, &t.cross, 2, 3, eps))?;
            let kv = per_piece(&xv, &vt, |x, t| adaln_rows(x, &t.cross, 2, 3, eps))?;
            b.video_to_audio.forward_owned(
                q,
                Some(&kv),
                Some(&ropes.cross_audio),
                Some(&ropes.cross_video),
            )?
        };
        let xv = {
            let out = xv.residual_gate_add_e(&a2v, &a2v_gate, 0)?;
            drop((xv, a2v));
            out
        };
        let xa = {
            let out = xa.residual_gate_add_e(&v2a, &v2a_gate, 0)?;
            drop((xa, v2a));
            out
        };

        // 4. feed-forward.
        let xv = {
            let h = per_piece(&xv, &vt, |x, t| adaln_rows(x, &t.tab, 4, 3, eps))?;
            let u = b.video.ff.forward_owned(h)?;
            let out = per_piece2(&xv, &u, &vt, |x, u, t| {
                x.residual_gate_add_e(u, &t.gates, 5)
            })?;
            drop((xv, u));
            out
        };
        let xa = {
            let h = per_piece(&xa, &at, |x, t| adaln_rows(x, &t.tab, 4, 3, eps))?;
            let u = b.audio.ff.forward_owned(h)?;
            let out = per_piece2(&xa, &u, &at, |x, u, t| {
                x.residual_gate_add_e(u, &t.gates, 5)
            })?;
            drop((xa, u));
            out
        };
        Ok((xv, xa))
    }

    #[allow(clippy::too_many_arguments)]
    fn block(
        &self,
        b: &Block,
        xv: CudaTensor,
        xa: CudaTensor,
        text: &TextConditioning,
        v_mod: &StepModulation,
        a_mod: &StepModulation,
        v_prompt: Option<&CudaTensor>,
        a_prompt: Option<&CudaTensor>,
        ropes: &Ropes,
        eps: f32,
        mut tap: Tap<'_, '_>,
        route: Ltx2VideoAttn,
    ) -> Result<(CudaTensor, CudaTensor)> {
        let (dv, da) = (xv.shape[2], xa.shape[2]);
        // table + per-step modulation, kept as [1, rows, D] for the gated adds.
        // LTX-2.0: 6 rows; LTX-2.5 (`cross_attn_mod`): 9 rows (extra text-Q AdaLN + gate).
        let v_tab = b.video.scale_shift_table.add(&v_mod.main)?;
        let a_tab = b.audio.scale_shift_table.add(&a_mod.main)?;
        let (v_rows, a_rows) = (v_tab.shape[0], a_tab.shape[0]);
        let (v_gates, a_gates) = (
            v_tab.reshape(vec![1, v_rows, dv])?,
            a_tab.reshape(vec![1, a_rows, da])?,
        );

        // Every intermediate is dropped as soon as the next one exists: at
        // 130k stage-2 tokens each `[S, dv]` float32 is 2 GiB, and a shadowed
        // binding would live to the end of the block. Taps fire in the same
        // order with the same values; they just fire as soon as a value exists.

        // With bf16 activations each residual below is fused with the norm
        // that reads its output, and each modulated norm is one kernel
        // (super::fuse; bit-identical, FASTVIDEO_LTX_FUSE=0 runs the ops one
        // by one). A probe wants the gated text-cross update, which the fused
        // residual never stores, so a probed forward keeps that one unfused.
        let probed = tap.on();
        let pert = self.perturbation();

        // 1. self-attention; its residual carries the text cross-attention's
        // norm (LTX-2.5 modulates it).
        let (xv, v_h2) = {
            let h = adaln_rows(&xv, &v_tab, 1, 0, eps)?;
            tap.emit("video", "attn1_in", &h)?;
            let u = if pert.skip_video_self_attn.contains(&tap.block) {
                b.video.attn1.forward_value_only(h)?
            } else {
                video_self_attn(&b.video.attn1, h, &ropes.video, route, tap.block)?
            };
            tap.emit("video", "attn1_out", &u)?;
            let (out, h2) =
                gated_then_text_norm(&b.video, xv, u, &v_gates, &v_tab, &self.ones_video, eps)?;
            tap.emit("video", "attn1_after", &out)?;
            (out, h2)
        };
        let (xa, a_h2) = {
            let h = adaln_rows(&xa, &a_tab, 1, 0, eps)?;
            tap.emit("audio", "attn1_in", &h)?;
            let u = if pert.skip_audio_self_attn.contains(&tap.block) {
                b.audio.attn1.forward_value_only(h)?
            } else {
                b.audio
                    .attn1
                    .forward_owned(h, None, Some(&ropes.audio), None)?
            };
            tap.emit("audio", "attn1_out", &u)?;
            let (out, h2) =
                gated_then_text_norm(&b.audio, xa, u, &a_gates, &a_tab, &self.ones_audio, eps)?;
            tap.emit("audio", "attn1_after", &out)?;
            (out, h2)
        };

        // Rows 0..3 of each side's cross table: a2v_scale, a2v_shift,
        // v2a_scale, v2a_shift (scale first here); row 4 is the gate,
        // modulated by its own embedder.
        let v_cross = b.video.cross_table.narrow(0, 0, 4)?.add(&v_mod.cross)?;
        let a_cross = b.audio.cross_table.narrow(0, 0, 4)?.add(&a_mod.cross)?;

        // 2. text cross-attention (optional Q/KV AdaLN + output gate, LTX-2.5).
        // Its residual carries the audio↔video query norm (`side(x, cross, 0)`).
        let q_mod = |cross| {
            fuse::Norm::AdaLn(fuse::Mod {
                tab: cross,
                scale: 0,
                shift: 1,
            })
        };
        let (xv, a2v_q) = text_cross(
            &b.video,
            "video",
            xv,
            v_h2,
            &text.video,
            &v_tab,
            &self.ones_video,
            v_prompt,
            dv,
            eps,
            &mut tap,
            q_mod(&v_cross),
            probed,
        )?;
        let (xa, a2v_kv) = text_cross(
            &b.audio,
            "audio",
            xa,
            a_h2,
            &text.audio,
            &a_tab,
            &self.ones_audio,
            a_prompt,
            da,
            eps,
            &mut tap,
            q_mod(&a_cross),
            probed,
        )?;

        // 3. audio↔video, both directions from the same pre-update states.
        // The isolated-modality pass skips both (`SKIP_A2V_CROSS_ATTN`,
        // `SKIP_V2A_CROSS_ATTN`: each residual adds nothing), and the
        // feed-forward norms are then taken unfused below.
        let (xv, v_ff_in, xa, a_ff_in) = if pert.skip_av_cross {
            drop((a2v_q, a2v_kv));
            (xv, None, xa, None)
        } else {
            let a2v_gate = row(&b.video.cross_table, 4)?
                .add(&v_mod.gate)?
                .reshape(vec![1, 1, dv])?;
            let v2a_gate = row(&b.audio.cross_table, 4)?
                .add(&a_mod.gate)?
                .reshape(vec![1, 1, da])?;
            let side = |x: &CudaTensor, cross: &CudaTensor, first: usize| {
                adaln_rows(x, cross, first, first + 1, eps)
            };
            let a2v = {
                let a2v_q = match a2v_q {
                    Some(q) => q,
                    None => side(&xv, &v_cross, 0)?,
                };
                tap.emit("video", "av_in", &a2v_q)?;
                let kv = match a2v_kv {
                    Some(kv) => kv,
                    None => side(&xa, &a_cross, 0)?,
                };
                b.audio_to_video.forward_owned(
                    a2v_q,
                    Some(&kv),
                    Some(&ropes.cross_video),
                    Some(&ropes.cross_audio),
                )?
            };
            let v2a_q = side(&xa, &a_cross, 2)?;
            let v2a = b.video_to_audio.forward(
                &v2a_q,
                Some(&side(&xv, &v_cross, 2)?),
                Some(&ropes.cross_audio),
                Some(&ropes.cross_video),
            )?;
            // The a↔v residuals carry the feed-forward norms.
            let ff_norm = |tab| {
                fuse::Norm::AdaLn(fuse::Mod {
                    tab,
                    scale: 4,
                    shift: 3,
                })
            };
            let (xv, v_ff_in) = {
                tap.emit("video", "av_out", &a2v)?;
                let res = fuse::Residual::Gated {
                    u: &a2v,
                    gates: &a2v_gate,
                    row: 0,
                };
                let (out, h) = match fuse::res_norm_mod(&xv, res, ff_norm(&v_tab), eps)? {
                    Some((out, h)) => (out, Some(h)),
                    None => (xv.residual_gate_add_e(&a2v, &a2v_gate, 0)?, None),
                };
                drop((xv, a2v));
                tap.emit("video", "av_after", &out)?;
                (out, h)
            };
            let (xa, a_ff_in) = {
                tap.emit("audio", "av_in", &v2a_q)?;
                tap.emit("audio", "av_out", &v2a)?;
                let res = fuse::Residual::Gated {
                    u: &v2a,
                    gates: &v2a_gate,
                    row: 0,
                };
                let (out, h) = match fuse::res_norm_mod(&xa, res, ff_norm(&a_tab), eps)? {
                    Some((out, h)) => (out, Some(h)),
                    None => (xa.residual_gate_add_e(&v2a, &v2a_gate, 0)?, None),
                };
                drop((xa, v2a, v2a_q));
                tap.emit("audio", "av_after", &out)?;
                (out, h)
            };
            (xv, v_ff_in, xa, a_ff_in)
        };

        // 4. feed-forward. The FFN takes its input by value: once its
        // chunks are computed the input goes before they are concatenated.
        let xv = {
            let h = match v_ff_in {
                Some(h) => h,
                None => adaln_rows(&xv, &v_tab, 4, 3, eps)?,
            };
            tap.emit("video", "ff_in", &h)?;
            let u = b.video.ff.forward_owned(h)?;
            let out = xv.residual_gate_add_e(&u, &v_gates, 5)?;
            tap.emit("video", "ff_out", &u)?;
            drop((xv, u));
            out
        };
        let xa = {
            let h = match a_ff_in {
                Some(h) => h,
                None => adaln_rows(&xa, &a_tab, 4, 3, eps)?,
            };
            tap.emit("audio", "ff_in", &h)?;
            let u = b.audio.ff.forward_owned(h)?;
            let out = xa.residual_gate_add_e(&u, &a_gates, 5)?;
            tap.emit("audio", "ff_out", &u)?;
            drop((xa, u));
            out
        };
        Ok((xv, xa))
    }
}

/// `[1, C, F, H, W]` → `[1, F·H·W, C]`, tokens frame-major, then row, then column.
pub fn pack_video(latents: &CudaTensor) -> Result<CudaTensor> {
    let [b, c, f, h, w] = latents.shape[..] else {
        return Err(msg(format!(
            "pack_video expects [1, C, F, H, W], got {:?}",
            latents.shape
        )));
    };
    latents.reshape(vec![b, c, f * h * w])?.permute(&[0, 2, 1])
}

/// The inverse of [`pack_video`] for a `[frames, height, width]` grid.
pub fn unpack_video(tokens: &CudaTensor, grid: [usize; 3]) -> Result<CudaTensor> {
    let [b, s, c] = tokens.shape[..] else {
        return Err(msg(format!(
            "unpack_video expects [1, S, C], got {:?}",
            tokens.shape
        )));
    };
    let [f, h, w] = grid;
    if s != f * h * w {
        return Err(msg(format!(
            "unpack_video: {s} tokens for a {f}x{h}x{w} grid"
        )));
    }
    tokens.permute(&[0, 2, 1])?.reshape(vec![b, c, f, h, w])
}

#[cfg(test)]
mod tests {
    use super::super::attention::tests::{
        assert_close, attention_reference, get, linear, rms, rows, tensor, tokens, weights,
    };
    use super::super::keys::Layout;
    use super::*;
    use crate::rt::weights::WeightMap;

    fn tiny() -> Ltx2TransformerConfig {
        Ltx2TransformerConfig {
            in_channels: 6,
            out_channels: 6,
            num_attention_heads: 2,
            attention_head_dim: 8,
            cross_attention_dim: 16,
            audio_in_channels: 5,
            audio_out_channels: 5,
            audio_num_attention_heads: 2,
            audio_attention_head_dim: 4,
            audio_cross_attention_dim: 8,
            num_layers: 2,
            caption_channels: 12,
            timestep_proj_dim: 8,
            ..Ltx2TransformerConfig::ltx2_19b()
        }
    }

    fn add(a: &mut [f32], b: &[f32]) {
        a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
    }

    fn gelu(v: f32) -> f32 {
        0.5 * v * (1.0 + ((2.0 / std::f32::consts::PI).sqrt() * (v + 0.044_715 * v * v * v)).tanh())
    }

    fn silu(v: f32) -> f32 {
        v / (1.0 + (-v).exp())
    }

    fn lin(map: &WeightMap, prefix: &str, x: &[f32], o: usize) -> Vec<f32> {
        linear(
            x,
            &get(map, &format!("{prefix}.weight"), &[o, x.len()]),
            &get(map, &format!("{prefix}.bias"), &[o]),
        )
    }

    /// `(modulation rows, embedded)` of an AdaLN-single, from its definition.
    fn adaln(
        map: &WeightMap,
        name: &str,
        t: f32,
        dim: usize,
        rows_n: usize,
    ) -> (Vec<Vec<f32>>, Vec<f32>) {
        let half = 4;
        let s: Vec<f32> = (0..8)
            .map(|i| {
                let arg = t * (-(10000f32.ln()) * (i % half) as f32 / half as f32).exp();
                if i < half {
                    arg.cos()
                } else {
                    arg.sin()
                }
            })
            .collect();
        let h: Vec<f32> = lin(
            map,
            &format!("{name}.emb.timestep_embedder.linear_1"),
            &s,
            dim,
        )
        .into_iter()
        .map(silu)
        .collect();
        let e = lin(
            map,
            &format!("{name}.emb.timestep_embedder.linear_2"),
            &h,
            dim,
        );
        let m = lin(
            map,
            &format!("{name}.linear"),
            &e.iter().map(|v| silu(*v)).collect::<Vec<_>>(),
            rows_n * dim,
        );
        (m.chunks_exact(dim).map(<[f32]>::to_vec).collect(), e)
    }

    fn table_plus(
        map: &WeightMap,
        key: &str,
        rows_n: usize,
        dim: usize,
        m: &[Vec<f32>],
    ) -> Vec<Vec<f32>> {
        let t = get(map, key, &[rows_n, dim]);
        (0..m.len())
            .map(|r| {
                t[r * dim..(r + 1) * dim]
                    .iter()
                    .zip(&m[r])
                    .map(|(a, b)| a + b)
                    .collect()
            })
            .collect()
    }

    fn adaln_norm(x: &[Vec<f32>], scale: &[f32], shift: &[f32]) -> Vec<Vec<f32>> {
        x.iter()
            .map(|v| {
                rms(v, None, 1e-6)
                    .iter()
                    .enumerate()
                    .map(|(i, n)| n * (1.0 + scale[i]) + shift[i])
                    .collect()
            })
            .collect()
    }

    fn gated_add(x: &mut [Vec<f32>], update: &[Vec<f32>], gate: &[f32]) {
        for (v, u) in x.iter_mut().zip(update) {
            v.iter_mut()
                .enumerate()
                .for_each(|(i, a)| *a += u[i] * gate[i]);
        }
    }

    fn ff(map: &WeightMap, prefix: &str, x: &[Vec<f32>], dim: usize) -> Vec<Vec<f32>> {
        x.iter()
            .map(|v| {
                let up: Vec<f32> = lin(map, &format!("{prefix}.net.0.proj"), v, dim * 4)
                    .into_iter()
                    .map(gelu)
                    .collect();
                lin(map, &format!("{prefix}.net.2"), &up, dim)
            })
            .collect()
    }

    /// The whole model against the block order of docs/ports/ltx2.md §e written
    /// as loops: every modulation row, both a↔v directions from pre-update
    /// states, the four rotary tables, the LayerNorm heads.
    /// Streamed blocks run the same kernels on the same weights as resident
    /// ones: two forwards (the ring wraps between them) agree bit for bit.
    #[test]
    fn streamed_blocks_match_resident_bit_for_bit() {
        let cfg = tiny();
        let map = weights();
        let keys = Keys::transformer(Layout::Diffusers);
        let resident = Ltx2Transformer::load(&map, &keys, &cfg).unwrap();
        let streamed =
            Ltx2Transformer::load_with_residency(&map, &keys, &cfg, Residency::Streamed).unwrap();
        assert_eq!(streamed.residency(), Residency::Streamed);
        let (grid, l, t_len) = ([2usize, 1, 3], 4usize, 5usize);
        let ropes = Ropes::upload(&Ltx2RopeTables::new(&cfg, grid, l, 24.0)).unwrap();
        let (video, audio) = (tokens(6, 6, 0.41), tokens(l, 5, 0.83));
        let (ctx_v, ctx_a) = (tokens(t_len, 12, 0.29), tokens(t_len, 12, 0.57));
        let bits = |t: &CudaTensor| -> Vec<u32> {
            t.host_cow().unwrap().iter().map(|v| v.to_bits()).collect()
        };
        let run = |m: &Ltx2Transformer| {
            let text = m.project_text(&tensor(&ctx_v), &tensor(&ctx_a)).unwrap();
            let mut out = Vec::new();
            for timestep in [725.0f32, 312.5] {
                let (v, a) = m
                    .forward(
                        &tensor(&video),
                        &tensor(&audio),
                        &text,
                        timestep,
                        &ropes,
                        None,
                    )
                    .unwrap();
                out.push((bits(&v), bits(&a)));
            }
            out
        };
        assert_eq!(run(&resident), run(&streamed));
    }

    /// Host-side accounting of the video stream's live set: the peak of
    /// activation-sized blocks one forward holds, in units of one `[S, dv]`
    /// float32 residual. The geometry puts the dense score matrix (which the
    /// device chunks) outside the counted window.
    #[test]
    fn a_block_holds_the_planned_number_of_residual_sized_buffers() {
        let cfg = tiny();
        let map = weights();
        let model =
            Ltx2Transformer::load(&map, &Keys::transformer(Layout::Diffusers), &cfg).unwrap();
        let (grid, l, t_len) = ([4usize, 8, 8], 4usize, 5usize);
        let s = grid.iter().product::<usize>();
        let ropes = Ropes::upload(&Ltx2RopeTables::new(&cfg, grid, l, 24.0)).unwrap();
        let (video, audio) = (tokens(s, 6, 0.41), tokens(l, 5, 0.83));
        let (ctx_v, ctx_a) = (tokens(t_len, 12, 0.29), tokens(t_len, 12, 0.57));
        let text = model
            .project_text(&tensor(&ctx_v), &tensor(&ctx_a))
            .unwrap();
        let (video, audio) = (tensor(&video), tensor(&audio));
        let x = s * cfg.inner_dim() * 4;
        let scores = cfg.num_attention_heads * s * s * 4;
        assert!(scores > 6 * x);
        let (out, peak) = crate::alloc_track::peak_live(x / 4, 6 * x, || {
            model.forward(&video, &audio, &text, 725.0, &ropes, None)
        });
        out.unwrap();
        let units = peak as f64 / x as f64;
        eprintln!("ltx2 forward live peak: {units:.2} x [S, dv] f32");
        // The device plan of the same geometry (bf16 GEMM staging, fused
        // SDPA) bounds the host forward, which has no staging but copies Kᵀ.
        // Before intermediates were freed as they were consumed this was 16.
        let planned = fastvideo_models::ltx2::memory::video_block_peak_units(
            &cfg,
            s,
            fastvideo_models::ltx2::memory::FeedForwardChunking::RTX5090,
        );
        assert!(units <= planned, "{units:.2} live vs {planned:.2} planned");
        assert!(units <= 7.0, "{units:.2}");
    }

    /// The guided passes' perturbations (`_guided_denoise`): the modality
    /// pass cuts every audio↔video path, and with the video self-attention
    /// also skipped in every block each video token sees only itself.
    #[test]
    fn perturbations_cut_the_paths_they_name() {
        let cfg = tiny();
        let map = weights();
        let model =
            Ltx2Transformer::load(&map, &Keys::transformer(Layout::Diffusers), &cfg).unwrap();
        let (grid, l, t_len, timestep) = ([2usize, 1, 3], 4usize, 5usize, 725.0f32);
        let s = 6;
        let ropes = Ropes::upload(&Ltx2RopeTables::new(&cfg, grid, l, 24.0)).unwrap();
        let (ctx_v, ctx_a) = (tokens(t_len, 12, 0.29), tokens(t_len, 12, 0.57));
        let text = model
            .project_text(&tensor(&ctx_v), &tensor(&ctx_a))
            .unwrap();
        let video = tokens(s, 6, 0.41);
        let run = |v: &[Vec<f32>], a: &[Vec<f32>], p: Ltx2Perturbation| {
            model.set_perturbation(p);
            let out = model
                .forward(&tensor(v), &tensor(a), &text, timestep, &ropes, None)
                .unwrap();
            model.set_perturbation(Ltx2Perturbation::default());
            (rows(&out.0, 6), rows(&out.1, 5))
        };
        let (a1, a2) = (tokens(l, 5, 0.83), tokens(l, 5, 0.17));
        let plain = |a: &[Vec<f32>]| run(&video, a, Ltx2Perturbation::default());
        assert_ne!(
            plain(&a1).0,
            plain(&a2).0,
            "audio reaches video unperturbed"
        );
        let iso = Ltx2Perturbation {
            skip_av_cross: true,
            ..Ltx2Perturbation::default()
        };
        assert_eq!(
            run(&video, &a1, iso.clone()).0,
            run(&video, &a2, iso.clone()).0
        );
        // STG on block 1 changes the video, on a block the model lacks it does not.
        let stg = |blocks: Vec<usize>| Ltx2Perturbation {
            skip_video_self_attn: blocks,
            ..Ltx2Perturbation::default()
        };
        assert_ne!(run(&video, &a1, stg(vec![1])).0, plain(&a1).0);
        assert_eq!(run(&video, &a1, stg(vec![7])).0, plain(&a1).0);
        // Everything cut: row 0's output ignores the other rows.
        let local = Ltx2Perturbation {
            skip_video_self_attn: vec![0, 1],
            skip_audio_self_attn: vec![],
            skip_av_cross: true,
        };
        let mut other = video.clone();
        other[3] = other[3].iter().map(|x| -x * 2.0).collect();
        let (x, y) = (run(&video, &a1, local.clone()).0, run(&other, &a1, local).0);
        assert_eq!(x[0], y[0]);
        assert_ne!(x[3], y[3]);
    }

    #[test]
    fn forward_matches_a_loop_reference() {
        let cfg = tiny();
        let map = weights();
        let model =
            Ltx2Transformer::load(&map, &Keys::transformer(Layout::Diffusers), &cfg).unwrap();
        let (grid, l, t_len, timestep) = ([2usize, 1, 3], 4usize, 5usize, 725.0f32);
        let s = 6;
        let tables = Ltx2RopeTables::new(&cfg, grid, l, 24.0);
        let ropes = Ropes::upload(&tables).unwrap();
        let (video, audio) = (tokens(s, 6, 0.41), tokens(l, 5, 0.83));
        let (ctx_v, ctx_a) = (tokens(t_len, 12, 0.29), tokens(t_len, 12, 0.57));
        let text = model
            .project_text(&tensor(&ctx_v), &tensor(&ctx_a))
            .unwrap();
        let mut seen = Vec::new();
        let mut obs = |i: usize, v: &CudaTensor, a: &CudaTensor| -> Result<()> {
            seen.push((i, rows(v, 16), rows(a, 8)));
            Ok(())
        };
        let (got_v, got_a) = model
            .forward(
                &tensor(&video),
                &tensor(&audio),
                &text,
                timestep,
                &ropes,
                Some(&mut obs),
            )
            .unwrap();
        assert_eq!(
            (got_v.shape.clone(), got_a.shape.clone()),
            (vec![1, s, 6], vec![1, l, 5])
        );
        assert_eq!(seen.len(), 2, "one observation per block");

        let (dv, da) = (16usize, 8usize);
        let caption = |name: &str, x: &[Vec<f32>], d: usize| -> Vec<Vec<f32>> {
            x.iter()
                .map(|v| {
                    lin(
                        &map,
                        &format!("{name}.linear_2"),
                        &lin(&map, &format!("{name}.linear_1"), v, d)
                            .into_iter()
                            .map(gelu)
                            .collect::<Vec<_>>(),
                        d,
                    )
                })
                .collect()
        };
        let (tv, ta) = (
            caption("caption_projection", &ctx_v, dv),
            caption("audio_caption_projection", &ctx_a, da),
        );
        let (v_main, v_emb) = adaln(&map, "time_embed", timestep, dv, 6);
        let (a_main, a_emb) = adaln(&map, "audio_time_embed", timestep, da, 6);
        let v_cross = adaln(&map, "av_cross_attn_video_scale_shift", timestep, dv, 4).0;
        let a_cross = adaln(&map, "av_cross_attn_audio_scale_shift", timestep, da, 4).0;
        let v_gate = adaln(&map, "av_cross_attn_video_a2v_gate", timestep, dv, 1).0;
        let a_gate = adaln(&map, "av_cross_attn_audio_v2a_gate", timestep, da, 1).0;

        let mut xv: Vec<Vec<f32>> = video.iter().map(|v| lin(&map, "proj_in", v, dv)).collect();
        let mut xa: Vec<Vec<f32>> = audio
            .iter()
            .map(|v| lin(&map, "audio_proj_in", v, da))
            .collect();
        let vd = AttentionDims {
            query_dim: dv,
            context_dim: dv,
            heads: 2,
            head_dim: 8,
        };
        let ad = AttentionDims {
            query_dim: da,
            context_dim: da,
            heads: 2,
            head_dim: 4,
        };
        for (i, tap) in seen.iter().enumerate() {
            let p = format!("transformer_blocks.{i}");
            let vt = table_plus(&map, &format!("{p}.scale_shift_table"), 6, dv, &v_main);
            let at = table_plus(
                &map,
                &format!("{p}.audio_scale_shift_table"),
                6,
                da,
                &a_main,
            );
            // 1. self-attention: rows shift, scale, gate.
            let h = adaln_norm(&xv, &vt[1], &vt[0]);
            let u = attention_reference(
                &map,
                &format!("{p}.attn1"),
                vd,
                &h,
                &h,
                Some(&tables.video),
                None,
                false,
            );
            gated_add(&mut xv, &u, &vt[2]);
            let h = adaln_norm(&xa, &at[1], &at[0]);
            let u = attention_reference(
                &map,
                &format!("{p}.audio_attn1"),
                ad,
                &h,
                &h,
                Some(&tables.audio),
                None,
                false,
            );
            gated_add(&mut xa, &u, &at[2]);
            // 2. text cross-attention.
            let h: Vec<Vec<f32>> = xv.iter().map(|v| rms(v, None, 1e-6)).collect();
            let u =
                attention_reference(&map, &format!("{p}.attn2"), vd, &h, &tv, None, None, false);
            xv.iter_mut().zip(&u).for_each(|(a, b)| add(a, b));
            let h: Vec<Vec<f32>> = xa.iter().map(|v| rms(v, None, 1e-6)).collect();
            let u = attention_reference(
                &map,
                &format!("{p}.audio_attn2"),
                ad,
                &h,
                &ta,
                None,
                None,
                false,
            );
            xa.iter_mut().zip(&u).for_each(|(a, b)| add(a, b));
            // 3. a↔v from the same pre-update states; rows scale, shift per direction.
            let vc = table_plus(
                &map,
                &format!("{p}.video_a2v_cross_attn_scale_shift_table"),
                5,
                dv,
                &v_cross,
            );
            let ac = table_plus(
                &map,
                &format!("{p}.audio_a2v_cross_attn_scale_shift_table"),
                5,
                da,
                &a_cross,
            );
            let g_v: Vec<f32> = get(
                &map,
                &format!("{p}.video_a2v_cross_attn_scale_shift_table"),
                &[5, dv],
            )[4 * dv..]
                .iter()
                .zip(&v_gate[0])
                .map(|(a, b)| a + b)
                .collect();
            let g_a: Vec<f32> = get(
                &map,
                &format!("{p}.audio_a2v_cross_attn_scale_shift_table"),
                &[5, da],
            )[4 * da..]
                .iter()
                .zip(&a_gate[0])
                .map(|(a, b)| a + b)
                .collect();
            let a2v = attention_reference(
                &map,
                &format!("{p}.audio_to_video_attn"),
                AttentionDims {
                    query_dim: dv,
                    context_dim: da,
                    ..ad
                },
                &adaln_norm(&xv, &vc[0], &vc[1]),
                &adaln_norm(&xa, &ac[0], &ac[1]),
                Some(&tables.cross_video),
                Some(&tables.cross_audio),
                false,
            );
            let v2a = attention_reference(
                &map,
                &format!("{p}.video_to_audio_attn"),
                AttentionDims {
                    query_dim: da,
                    context_dim: dv,
                    ..ad
                },
                &adaln_norm(&xa, &ac[2], &ac[3]),
                &adaln_norm(&xv, &vc[2], &vc[3]),
                Some(&tables.cross_audio),
                Some(&tables.cross_video),
                false,
            );
            gated_add(&mut xv, &a2v, &g_v);
            gated_add(&mut xa, &v2a, &g_a);
            // 4. feed-forward.
            let u = ff(
                &map,
                &format!("{p}.ff"),
                &adaln_norm(&xv, &vt[4], &vt[3]),
                dv,
            );
            gated_add(&mut xv, &u, &vt[5]);
            let u = ff(
                &map,
                &format!("{p}.audio_ff"),
                &adaln_norm(&xa, &at[4], &at[3]),
                da,
            );
            gated_add(&mut xa, &u, &at[5]);
            assert_eq!(tap.0, i);
            assert_close(&tap.1, &xv, 2e-4, &format!("block {i} video"));
            assert_close(&tap.2, &xa, 2e-4, &format!("block {i} audio"));
        }
        let head = |x: &[Vec<f32>],
                    tab: &str,
                    e: &[f32],
                    out: &str,
                    d: usize,
                    c: usize|
         -> Vec<Vec<f32>> {
            let t = get(&map, tab, &[2, d]);
            x.iter()
                .map(|v| {
                    let mean = v.iter().sum::<f32>() / d as f32;
                    let var = v.iter().map(|a| (a - mean).powi(2)).sum::<f32>() / d as f32;
                    let n: Vec<f32> = v
                        .iter()
                        .enumerate()
                        .map(|(i, a)| {
                            (a - mean) / (var + 1e-6).sqrt() * (1.0 + t[d + i] + e[i]) + t[i] + e[i]
                        })
                        .collect();
                    lin(&map, out, &n, c)
                })
                .collect()
        };
        assert_close(
            &rows(&got_v, 6),
            &head(&xv, "scale_shift_table", &v_emb, "proj_out", dv, 6),
            2e-4,
            "video velocity",
        );
        assert_close(
            &rows(&got_a, 5),
            &head(
                &xa,
                "audio_scale_shift_table",
                &a_emb,
                "audio_proj_out",
                da,
                5,
            ),
            2e-4,
            "audio velocity",
        );
    }

    #[test]
    fn packing_is_frame_major_then_row_then_column() {
        let z =
            CudaTensor::from_vec((0..12).map(|i| i as f32).collect(), vec![1, 2, 2, 1, 3]).unwrap();
        let p = pack_video(&z).unwrap();
        assert_eq!(p.shape, vec![1, 6, 2]);
        // Token (f=1, h=0, w=2) = index 5: channel 0 → 5, channel 1 → 11.
        assert_eq!(&p.host_cow().unwrap()[10..12], &[5.0, 11.0]);
        let back = unpack_video(&p, [2, 1, 3]).unwrap();
        assert_eq!(&*back.host_cow().unwrap(), &*z.host_cow().unwrap());
        assert!(unpack_video(&p, [2, 2, 3]).is_err());
    }

    fn tiny_ltx25() -> Ltx2TransformerConfig {
        Ltx2TransformerConfig {
            in_channels: 6,
            out_channels: 6,
            num_attention_heads: 2,
            attention_head_dim: 8,
            cross_attention_dim: 16,
            audio_in_channels: 5,
            audio_out_channels: 5,
            audio_num_attention_heads: 2,
            audio_attention_head_dim: 4,
            audio_cross_attention_dim: 8,
            num_layers: 1,
            caption_channels: 12,
            timestep_proj_dim: 8,
            ff_bias: false,
            ..Ltx2TransformerConfig::ltx2_5_22b()
        }
    }

    #[test]
    fn load_blocks_accepts_ltx2_5_flags_on_one_block() {
        let cfg = tiny_ltx25();
        let model = Ltx2Transformer::load_blocks(
            &weights(),
            &Keys::transformer(Layout::Diffusers),
            &cfg,
            &[0],
        )
        .unwrap();
        assert_eq!(model.blocks.len(), 1);
        assert!(model.caption_projection.is_none());
        assert!(model.blocks.skeleton(0).video.prompt_table.is_some());
        assert_eq!(
            model.blocks.skeleton(0).video.scale_shift_table.shape,
            [9, 16]
        );
    }

    #[test]
    fn keyframes_abs_pos_missing_ok_when_flag_false() {
        let empty = WeightMap::from_f32_tensors([]);
        let keys = Keys::transformer(Layout::Diffusers);
        let off = Ltx2TransformerConfig::ltx2_23_22b();
        assert!(!off.use_keyframes_abs_pos_embedding);
        assert!(super::load_keyframes_abs_pos(&empty, &keys, &off, 16)
            .unwrap()
            .is_none());
        let on = Ltx2TransformerConfig::ltx2_5_22b();
        assert!(on.use_keyframes_abs_pos_embedding);
        let err = super::load_keyframes_abs_pos(&empty, &keys, &on, 16).unwrap_err();
        let s = err.to_string();
        assert!(
            s.contains("keyframes") || s.contains("missing") || s.contains("not found"),
            "{s}"
        );
    }
}
