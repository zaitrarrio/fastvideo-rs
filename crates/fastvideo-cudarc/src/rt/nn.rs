//! Layer primitives for the Wan graph.

use super::ops::host;
use super::stats;
use super::tensor::{CudaTensor, Result, TensorError};

fn msg(s: impl Into<String>) -> TensorError {
    TensorError::Message(s.into())
}

// ---- Q4 HQQ group-64 weight-only simulation (Kandinsky6 gate) ----
//
// `FASTVIDEO_K6_Q4_SIM=1`: DiT block linears (attention q/k/v/out,
// feed-forward in/out — video, audio, cross-modal and text-branch
// blocks) are quantize-dequantized at load: asymmetric 4-bit, group
// 64 along the input dim, per-group scale/zero fitted by HQQ-style
// iteratively reweighted least squares (Lp, p=0.7) instead of plain
// min-max. Modulation, norms, embeddings, timestep and output heads
// keep the dense path. Env unset: exactly `Linear::load`.
pub fn k6_q4_sim_enabled() -> bool {
    super::envflag::bool_flag("FASTVIDEO_K6_Q4_SIM", false)
}

/// Quantize-dequantize one `[out, in]` row-major weight in place.
#[allow(clippy::neg_cmp_op_on_partial_ord)] // a NaN must take these branches too
pub fn q4_hqq_group64_sim(w: &mut [f32], out_dim: usize, in_dim: usize) {
    const GROUP: usize = 64;
    const QMAX: f32 = 15.0;
    debug_assert_eq!(w.len(), out_dim * in_dim);
    for row in w.chunks_exact_mut(in_dim) {
        for group in row.chunks_mut(GROUP) {
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for &x in group.iter() {
                lo = lo.min(x);
                hi = hi.max(x);
            }
            if !(hi > lo) {
                continue; // constant group: exact at any scale
            }
            // w ~= scale * q + zero, q in [0, 15]. HQQ-style IRLS:
            // alternate q assignment with weighted least-squares refit
            // of (scale, zero), weights 1/(|err|+eps)^(1-p), p = 0.7.
            let (mut scale, mut zero) = ((hi - lo) / QMAX, lo);
            let mut q = [0f32; GROUP];
            for _ in 0..20 {
                for (i, &x) in group.iter().enumerate() {
                    q[i] = ((x - zero) / scale).round().clamp(0.0, QMAX);
                }
                let (mut sw, mut sq, mut sqq, mut swx, mut sqx) = (0f64, 0f64, 0f64, 0f64, 0f64);
                for (i, &x) in group.iter().enumerate() {
                    let err = (x - (scale * q[i] + zero)).abs() as f64;
                    let wt = 1.0 / (err + 1e-4).powf(0.3);
                    let (qq, xx) = (q[i] as f64, x as f64);
                    sw += wt;
                    sq += wt * qq;
                    sqq += wt * qq * qq;
                    swx += wt * xx;
                    sqx += wt * qq * xx;
                }
                let det = sqq * sw - sq * sq;
                if det.abs() < 1e-12 {
                    break;
                }
                let new_scale = ((sqx * sw - sq * swx) / det) as f32;
                let new_zero = ((sqq * swx - sq * sqx) / det) as f32;
                if !(new_scale > 0.0) || !new_zero.is_finite() {
                    break;
                }
                let done = (new_scale - scale).abs() <= 1e-6 * scale
                    && (new_zero - zero).abs() <= 1e-6 * scale;
                scale = new_scale;
                zero = new_zero;
                if done {
                    break;
                }
            }
            for x in group.iter_mut() {
                let qq = ((*x - zero) / scale).round().clamp(0.0, QMAX);
                *x = scale * qq + zero;
            }
        }
    }
}

/// A weight held as E4M3 codes with one dequantization scale per output row.
#[derive(Debug)]
pub struct Fp8Rows {
    rows: usize,
    cols: usize,
    /// CPU runs: codes and scales on the host.
    host: Option<(Vec<u8>, Vec<f32>)>,
    #[cfg(feature = "cuda")]
    dev: Option<(
        cudarc::driver::CudaSlice<u8>,
        cudarc::driver::CudaSlice<f32>,
    )>,
}

#[derive(Debug, Clone)]
pub struct Linear {
    /// `[out, in]` F32 weight. Empty (`[0, in]`) when the weight lives only
    /// as bfloat16 on the device (see [`Self::weight_bf16`]).
    pub weight: CudaTensor,
    pub bias: Option<CudaTensor>,
    in_dim: usize,
    out_dim: usize,
    /// Fast mode on a Tensor Core GPU: the weight as bfloat16 on the device.
    /// Activations are cast in, multiplied with bf16 buffers throughout (the
    /// only form cuBLAS runs as true bf16 kernels on every GPU generation),
    /// and cast back with the bias and activation fused.
    #[cfg(feature = "cuda")]
    weight_bf16: Option<std::sync::Arc<cudarc::driver::CudaSlice<half::bf16>>>,
    /// A reference FP8 recipe weight ([`super::quant`]): W8A8 tensorwise
    /// (`FASTVIDEO_FP8`, and the H3 recipe tables under `FASTVIDEO_H3_QUANT`)
    /// or MXFP8 block-scaled. The GEMM runs on FP8 tensor cores with f32
    /// accumulation and a bf16 output.
    quant: Option<super::quant::QuantWeight>,
    /// A module the reference keeps in f32 (`_keep_in_fp32_modules`): under
    /// `FASTVIDEO_BF16_ACT` its input is widened and its output not rounded.
    f32_island: bool,
    /// Weight-only FP8 ([`Linear::load_fp8_rows`]): a per-instance choice for
    /// models that must be resident and do not fit at bf16. Dequantized to bf16
    /// before each GEMM, so activations and the GEMM itself are untouched.
    weight_fp8_rows: Option<std::sync::Arc<Fp8Rows>>,
    /// FastVideo MLX affine (group-64 INT8/6/4). Fused dequant-in-tile GEMM;
    /// the bf16 weight is never materialized.
    weight_affine: Option<std::sync::Arc<super::affine::AffineWeight>>,
    /// LongLive NVFP4 W4A4 (`FASTVIDEO_NVFP4`). The weight was reconstructed
    /// at load. Each forward reconstructs the activation, then the existing
    /// GEMM runs. `None` is today's dense path.
    nvfp4_act: Option<fastvideo_models::nvfp4::ScaleRule>,
    /// A weight published pre-quantized as NVFP4 ([`Linear::from_nvfp4`],
    /// the FastH3 Trim NVFP4 release): W4A4 on NVFP4 tensor cores (cuBLASLt
    /// `VEC16_UE4M3`), the activation quantized on every call. No other
    /// weight form is held.
    #[cfg(feature = "cuda")]
    nvfp4_w: Option<std::sync::Arc<Nvfp4Weight>>,
    /// Resident LoRA: unfused base `W0` plus `A [rank, in]` / `B [out, rank]`.
    /// The live weight is `W0 + strength · B @ A`.
    lora: Option<LinearLora>,
    /// An unmerged low-rank branch, `y = W x + B (A x)`
    /// ([`Self::attach_branch`]): the base weight (whatever its form above)
    /// is untouched and every forward adds the branch.
    branch: Option<LinearBranch>,
}

/// The device NVFP4 weight of a [`Linear::from_nvfp4`] linear.
#[cfg(feature = "cuda")]
pub struct Nvfp4Weight(pub super::nvfp4_linear::Nvfp4Stack);

#[cfg(feature = "cuda")]
impl std::fmt::Debug for Nvfp4Weight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Nvfp4Weight([{}, {}], {} parts)",
            self.0.n,
            self.0.k,
            self.0.parts().len()
        )
    }
}

/// A linear's resident weight as bytes ([`Linear::snapshot`]).
#[derive(Clone, Debug)]
pub struct LinearSnapshot {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: SnapshotWeight,
    pub bias: Option<Vec<f32>>,
}

/// How a [`LinearSnapshot`] holds its weight.
#[derive(Clone, Debug)]
pub enum SnapshotWeight {
    /// Device bf16 `[out, in]`, little-endian bits.
    Bf16(Vec<u8>),
    /// f32 `[out, in]` (a host run, or a linear off the bf16 route).
    F32(Vec<f32>),
    /// A reference FP8 recipe weight: layout, per-section scales and the
    /// blob as the GEMM reads it.
    Quant {
        layout: super::quant::QuantLayout,
        scales: Vec<f32>,
        blob: Vec<u8>,
    },
}

/// A stored weight as [`Linear::from_snapshot`] takes it (borrowed bytes).
pub enum SnapshotRef<'a> {
    Bf16(&'a [u8]),
    F32(&'a [u8]),
    Quant {
        layout: super::quant::QuantLayout,
        scales: Vec<f32>,
        blob: &'a [u8],
    },
}

/// `benchmark.json` recipe name of a reference FP8 weight.
pub fn quant_label(kind: super::quant::QuantKind) -> &'static str {
    match kind {
        super::quant::QuantKind::W8A8 => "w8a8",
        super::quant::QuantKind::Mxfp8 => "mxfp8",
    }
}

/// Factors kept on the device (or host) so [`Linear::set_lora_strength`] can
/// re-fuse without touching disk. `W0` is snapshotted on the first
/// [`Linear::attach_lora`].
#[derive(Debug, Clone)]
struct LinearLora {
    /// Unfused base, same residency as [`Linear::weight`].
    w0: CudaTensor,
    #[cfg(feature = "cuda")]
    w0_bf16: Option<std::sync::Arc<cudarc::driver::CudaSlice<half::bf16>>>,
    /// The device bf16 base kept in pinned host memory instead
    /// ([`with_lora_base_on_host`]): each re-fuse uploads it.
    #[cfg(feature = "cuda")]
    w0_host: Option<HostBase>,
    a: CudaTensor,
    b: CudaTensor,
    strength: f32,
}

/// A pinned host copy of a device bf16 weight.
#[cfg(feature = "cuda")]
#[derive(Clone)]
struct HostBase(std::sync::Arc<cudarc::driver::PinnedHostSlice<half::bf16>>);

#[cfg(feature = "cuda")]
impl std::fmt::Debug for HostBase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HostBase({} bf16)", self.0.len())
    }
}

/// The factors of an unmerged low-rank branch ([`Linear::attach_branch`]),
/// held as bfloat16 on the device (`a16 [rank, in]`, `b16 [out, rank]`, the
/// scale folded into `b16`), or on a host run as the plain-Rust twin
/// ([`fastvideo_models::h3::lora::LowRankBranch`], the same bf16-valued
/// factors). Never both: a live device holds no host copy.
#[derive(Debug, Clone)]
struct LinearBranch {
    rank: usize,
    host: Option<std::sync::Arc<fastvideo_models::h3::lora::LowRankBranch>>,
    #[cfg(feature = "cuda")]
    a16: Option<std::sync::Arc<cudarc::driver::CudaSlice<half::bf16>>>,
    #[cfg(feature = "cuda")]
    b16: Option<std::sync::Arc<cudarc::driver::CudaSlice<half::bf16>>>,
    /// Bytes the factors hold (bf16, wherever they live).
    bytes: u64,
}

thread_local! {
    static LORA_BASE_HOST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` (a DiT load that attaches LoRAs) with every [`Linear::attach_lora`]
/// keeping the unfused device bf16 base in pinned host memory rather than a
/// second device copy: the device holds one copy of the weights, and each
/// [`Linear::set_lora_strength`] uploads the base and fuses into a fresh
/// buffer (strength 0 is the upload alone, the base exactly). For a DiT
/// that switches between its base and a fused adapter per request (the
/// LTX-2.5 dev transformer: the base at stage 1, the distilled LoRA at
/// stage 2) without holding the base twice on the device.
pub fn with_lora_base_on_host<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = LORA_BASE_HOST.with(|c| c.replace(on));
    let out = f();
    LORA_BASE_HOST.with(|c| c.set(prev));
    out
}

/// LongLive NVFP4 on every prefix of a fused linear. Conservative: one
/// filtered module (time/head/norm) keeps the whole stack dense.
fn nvfp4_rule_for(prefixes: &[&str], in_dim: usize) -> Option<fastvideo_models::nvfp4::ScaleRule> {
    if !super::nvfp4::generic_scope() {
        return None;
    }
    let rule = fastvideo_models::nvfp4::from_env()?;
    if in_dim == 0 || !in_dim.is_multiple_of(fastvideo_models::nvfp4::BLOCK) {
        return None;
    }
    if prefixes
        .iter()
        .any(|p| fastvideo_models::nvfp4::linear_stays_dense(p))
    {
        return None;
    }
    Some(rule)
}

/// Snapshot `W0` plus `(A, B)` when an LTX-2 LoRA install is live. Single-prefix
/// linears only — fused QKV stacks are not in the distilled adapter.
fn maybe_attach_ltx2_lora(prefixes: &[&str], lin: &mut Linear) -> Result<()> {
    if prefixes.len() != 1 {
        return Ok(());
    }
    let key = super::weights::join_key(prefixes[0], "weight");
    if crate::ltx2::lora::factors(&key)?.is_none() {
        return Ok(());
    }
    crate::ltx2::lora::attach_linear(&key, lin)
}

/// FP8 linears are opt-in and never a default.
///
/// Per-tensor E4M3 is coarse — one scalar across a 1536x8960 weight — and a
/// stock checkpoint has no reason to survive it. A QAD checkpoint does, because
/// quantization-aware distillation trained it against exactly this error. So
/// this is a flag the caller sets knowing which weights are loaded, not
/// something inferred from the device.
#[cfg(feature = "cuda")]
fn fp8_linears() -> bool {
    static FLAG: super::envflag::CachedBool = super::envflag::CachedBool::new();
    FLAG.get_or_init(|| super::envflag::bool_flag("FASTVIDEO_FP8", false))
        && stats::device_expected()
}

/// bfloat16 linears apply when the context runs bf16 GEMM math.
#[cfg(feature = "cuda")]
fn bf16_linears() -> bool {
    stats::device_expected()
        && super::device::global_device()
            .is_some_and(|d| d.gemm_math == super::device::GemmMath::Bf16)
}

/// Whether `Linear` weights load as device bfloat16 (2 bytes per parameter)
/// rather than f32: what a memory estimate needs to know.
pub fn bf16_linears_active() -> bool {
    #[cfg(feature = "cuda")]
    {
        bf16_linears()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// A linear's weight while [`super::offload`] streams it: taken out of the
/// linear at load, handed back (shared) for one forward.
pub(crate) enum StreamedWeight {
    /// The bf16 device weight of the fast path.
    #[cfg(feature = "cuda")]
    Bf16(std::sync::Arc<cudarc::driver::CudaSlice<half::bf16>>),
    /// Host runs: the f32 weight tensor.
    Tensor(CudaTensor),
}

impl Linear {
    /// Whether the weight may leave the linear between forwards: a plain bf16
    /// device weight, or on a host run a plain f32 one. Quantized, LoRA and
    /// nvfp4 linears keep their weight where it is.
    pub(crate) fn is_streamable(&self) -> bool {
        if self.lora.is_some()
            || self.weight_fp8_rows.is_some()
            || self.weight_affine.is_some()
            || self.nvfp4_act.is_some()
        {
            return false;
        }
        #[cfg(feature = "cuda")]
        {
            if let Some(q) = &self.quant {
                // The quantized blob streams like a bf16 weight.
                return q.has_blob();
            }
            if self.weight_bf16.is_some() {
                return true;
            }
        }
        if self.quant.is_some() {
            return false;
        }
        !super::device::has_live_device() && self.weight.numel() == self.in_dim * self.out_dim
    }

    /// Take the weight out for streaming; `None` when [`Self::is_streamable`]
    /// says no. The linear cannot run until [`Self::put_streamed_weight`].
    pub(crate) fn take_streamed_weight(&mut self) -> Option<StreamedWeight> {
        if !self.is_streamable() {
            return None;
        }
        #[cfg(feature = "cuda")]
        if let Some(q) = self.quant.as_mut() {
            return q.take_blob().map(StreamedWeight::Bf16);
        }
        #[cfg(feature = "cuda")]
        if let Some(w) = self.weight_bf16.take() {
            return Some(StreamedWeight::Bf16(w));
        }
        let empty = CudaTensor::from_vec(Vec::new(), vec![0, self.in_dim]).ok()?;
        Some(StreamedWeight::Tensor(std::mem::replace(
            &mut self.weight,
            empty,
        )))
    }

    /// Install a streamed weight for one forward.
    pub(crate) fn put_streamed_weight(&mut self, w: StreamedWeight) {
        match w {
            #[cfg(feature = "cuda")]
            StreamedWeight::Bf16(w) => match self.quant.as_mut() {
                Some(q) => q.put_blob(w),
                None => self.weight_bf16 = Some(w),
            },
            StreamedWeight::Tensor(t) => self.weight = t,
        }
    }

    /// Wrap weight/bias and keep them on the device (a no-op on CPU runs).
    pub fn from_tensors(weight: CudaTensor, bias: Option<CudaTensor>) -> Result<Self> {
        Self::from_tensors_with(weight, bias, None)
    }

    fn from_tensors_with(
        mut weight: CudaTensor,
        mut bias: Option<CudaTensor>,
        nvfp4_act: Option<fastvideo_models::nvfp4::ScaleRule>,
    ) -> Result<Self> {
        if weight.rank() != 2 || bias.as_ref().is_some_and(|b| b.numel() != weight.shape[0]) {
            return Err(msg(format!(
                "linear weight {:?} bias {:?}",
                weight.shape,
                bias.as_ref().map(|b| &b.shape)
            )));
        }
        let (out_dim, in_dim) = (weight.shape[0], weight.shape[1]);
        if let Some(b) = &mut bias {
            b.pin_device()?;
        }
        #[cfg(feature = "cuda")]
        if nvfp4_act.is_none() && fp8_linears() {
            let dev = super::device::global_device().ok_or_else(|| msg("no device"))?;
            // FastVideo's W8A8 recipe (`fp8_config.py`, tensorwise) on every
            // linear. A shape cuBLASLt cannot serve falls back to bf16/F32 and
            // says so once: a silent fallback would let an FP8 benchmark
            // quietly measure something else.
            let layout = super::fp8::fp8_gemm_supported(&dev, out_dim, 16, in_dim).and_then(|()| {
                super::quant::QuantLayout::new(
                    super::quant::QuantKind::W8A8,
                    in_dim,
                    vec![super::quant::Section {
                        rows: out_dim,
                        quantized: true,
                    }],
                )
                .map_err(|e| e.to_string())
            });
            match layout {
                Ok(layout) => {
                    let host = to_bf16_par(&weight.host_cow()?);
                    let w16 = dev
                        .stream
                        .memcpy_stod(&host)
                        .map_err(|e| msg(e.to_string()))?;
                    stats::record_h2d(host.len() / 2);
                    let q = super::quant::QuantWeight::from_device_bf16(layout, &w16)?;
                    static SAID: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    super::log::info_once(
                        &SAID,
                        format_args!(
                            "FASTVIDEO_FP8: FastVideo W8A8 tensorwise recipe on every linear"
                        ),
                    );
                    return Ok(Self {
                        weight: CudaTensor::from_vec(Vec::new(), vec![0, in_dim])?,
                        bias,
                        in_dim,
                        out_dim,
                        weight_bf16: None,
                        quant: Some(q),
                        f32_island: false,
                        weight_fp8_rows: None,
                        weight_affine: None,
                        nvfp4_act: None,
                        #[cfg(feature = "cuda")]
                        nvfp4_w: None,
                        lora: None,
                        branch: None,
                    });
                }
                Err(why) => {
                    static WARNED: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    super::log::info_once(&WARNED, format_args!("fp8 linear disabled: {why}"));
                }
            }
        }
        #[cfg(feature = "cuda")]
        if bf16_linears() {
            let dev = super::device::global_device().ok_or_else(|| msg("no device"))?;
            let host = to_bf16_par(&weight.host_cow()?);
            let slice = match super::stage_upload::upload_bf16_values(&host)? {
                Some(slice) => slice,
                None => {
                    let t = std::time::Instant::now();
                    let slice = dev
                        .stream
                        .memcpy_stod(&host)
                        .map_err(|e| msg(e.to_string()))?;
                    fastvideo_loader::prefetch::add_consumer_time(
                        fastvideo_loader::prefetch::ConsumerTime::H2dPageable,
                        t.elapsed(),
                    );
                    stats::record_h2d(host.len() / 2);
                    slice
                }
            };
            super::dump::digest_bf16_device("lin:host", &slice)?;
            return Ok(Self {
                weight: CudaTensor::from_vec(Vec::new(), vec![0, in_dim])?,
                bias,
                in_dim,
                out_dim,
                weight_bf16: Some(std::sync::Arc::new(slice)),
                quant: None,
                f32_island: false,
                weight_fp8_rows: None,
                weight_affine: None,
                nvfp4_act,
                #[cfg(feature = "cuda")]
                nvfp4_w: None,
                lora: None,
                branch: None,
            });
        }
        weight.pin_device()?;
        Ok(Self {
            weight,
            bias,
            in_dim,
            out_dim,
            #[cfg(feature = "cuda")]
            weight_bf16: None,
            quant: None,
            f32_island: false,
            weight_fp8_rows: None,
            weight_affine: None,
            nvfp4_act,
            #[cfg(feature = "cuda")]
            nvfp4_w: None,
            lora: None,
            branch: None,
        })
    }

    pub fn zeros(in_dim: usize, out_dim: usize, bias: bool) -> Self {
        Self::from_tensors(
            CudaTensor::zeros(&[out_dim, in_dim]),
            bias.then(|| CudaTensor::zeros(&[out_dim])),
        )
        .expect("zero linear")
    }

    pub fn load(
        map: &super::weights::WeightMap,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        has_bias: bool,
    ) -> Result<Self> {
        Self::load_fused(map, &[prefix], in_dim, out_dim, has_bias)
    }

    /// [`Self::load`], but under `FASTVIDEO_K6_Q4_SIM=1` the weight is
    /// Q4 HQQ group-64 quantize-dequantized at load (weight-only
    /// simulation; activations and the GEMM are untouched). Env unset:
    /// exactly the dense load, bf16 lazy path included.
    pub fn load_q4_sim(
        map: &super::weights::WeightMap,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        has_bias: bool,
    ) -> Result<Self> {
        if !k6_q4_sim_enabled() {
            return Self::load(map, prefix, in_dim, out_dim, has_bias);
        }
        let wt = super::weights::cuda_tensor_shaped(
            map,
            &super::weights::join_key(prefix, "weight"),
            &[out_dim, in_dim],
        )?;
        let mut w = wt.host_cow()?.into_owned();
        q4_hqq_group64_sim(&mut w, out_dim, in_dim);
        let bias = if has_bias {
            let bt = super::weights::cuda_tensor_shaped(
                map,
                &super::weights::join_key(prefix, "bias"),
                &[out_dim],
            )?;
            Some(CudaTensor::from_vec(
                bt.host_cow()?.into_owned(),
                vec![out_dim],
            )?)
        } else {
            None
        };
        Self::from_tensors(CudaTensor::from_vec(w, vec![out_dim, in_dim])?, bias)
    }

    /// Several same-input projections as one linear with rows stacked in
    /// `prefixes` order (fused QKV / KV): one GEMM instead of one per prefix.
    pub fn load_fused(
        map: &super::weights::WeightMap,
        prefixes: &[&str],
        in_dim: usize,
        out_dim: usize,
        has_bias: bool,
    ) -> Result<Self> {
        let nvfp4 = nvfp4_rule_for(prefixes, in_dim);
        #[cfg(feature = "cuda")]
        if nvfp4.is_none() && bf16_linears() && !fp8_linears() {
            if let Some(l) = Self::load_fused_bf16(map, prefixes, in_dim, out_dim, has_bias)? {
                return Ok(l);
            }
        }
        if let Some(rule) = nvfp4 {
            let mut w = Vec::with_capacity(prefixes.len() * out_dim * in_dim);
            let mut b = Vec::with_capacity(prefixes.len() * out_dim);
            for prefix in prefixes {
                let wt = super::weights::cuda_tensor_shaped(
                    map,
                    &super::weights::join_key(prefix, "weight"),
                    &[out_dim, in_dim],
                )?;
                let rec =
                    fastvideo_models::nvfp4::reconstruct(&wt.host_cow()?, out_dim, in_dim, rule)
                        .map_err(msg)?;
                w.extend_from_slice(&rec);
                if has_bias {
                    let bt = super::weights::cuda_tensor_shaped(
                        map,
                        &super::weights::join_key(prefix, "bias"),
                        &[out_dim],
                    )?;
                    b.extend_from_slice(&bt.host_cow()?);
                }
            }
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            super::log::info_once(
                &SAID,
                format_args!(
                    "longlive nvfp4: W4A4 {} dequant beforehand, then the existing GEMM ({})",
                    rule.as_str(),
                    fastvideo_models::nvfp4::ENV
                ),
            );
            let rows = prefixes.len() * out_dim;
            return Self::from_tensors_with(
                CudaTensor::from_vec(w, vec![rows, in_dim])?,
                if has_bias {
                    Some(CudaTensor::from_vec(b, vec![rows])?)
                } else {
                    None
                },
                Some(rule),
            );
        }
        let mut w = Vec::with_capacity(prefixes.len() * out_dim * in_dim);
        let mut b = Vec::with_capacity(prefixes.len() * out_dim);
        for prefix in prefixes {
            let wt = super::weights::cuda_tensor_shaped(
                map,
                &super::weights::join_key(prefix, "weight"),
                &[out_dim, in_dim],
            )?;
            w.extend_from_slice(&wt.host_cow()?);
            if has_bias {
                let bt = super::weights::cuda_tensor_shaped(
                    map,
                    &super::weights::join_key(prefix, "bias"),
                    &[out_dim],
                )?;
                b.extend_from_slice(&bt.host_cow()?);
            }
        }
        let rows = prefixes.len() * out_dim;
        let mut lin = Self::from_tensors_with(
            CudaTensor::from_vec(w, vec![rows, in_dim])?,
            if has_bias {
                Some(CudaTensor::from_vec(b, vec![rows])?)
            } else {
                None
            },
            None,
        )?;
        maybe_attach_ltx2_lora(prefixes, &mut lin)?;
        Ok(lin)
    }

    /// A lazily mapped checkpoint straight to a device bf16 weight: no f32
    /// copy of the weight ever exists, on the host or the device, and the host
    /// holds one tensor at a time. `None` when the map is not lazy, so eager
    /// and generated maps keep their path.
    #[cfg(feature = "cuda")]
    fn load_fused_bf16(
        map: &super::weights::WeightMap,
        prefixes: &[&str],
        in_dim: usize,
        out_dim: usize,
        has_bias: bool,
    ) -> Result<Option<Self>> {
        if map.lazy().is_none() {
            return Ok(None);
        }
        let dev = super::device::global_device().ok_or_else(|| msg("no device"))?;
        let staged = Self::stage_bf16_weights(map, prefixes, in_dim, out_dim)?;
        // FASTVIDEO_VERIFY_UPLOAD=1: build the plain path's buffer as well and
        // require the staged device bytes to equal it (an identity check).
        let verify = staged.is_some() && super::stage_upload::verify_enabled();
        let mut host: Vec<half::bf16> = Vec::new();
        for prefix in prefixes.iter().filter(|_| staged.is_none() || verify) {
            let key = super::weights::join_key(prefix, "weight");
            let (shape, values) = map
                .lazy_bf16(&key)?
                .ok_or_else(|| msg("lazy map lost its store"))?;
            if shape != [out_dim, in_dim] {
                return Err(msg(format!(
                    "key {key}: shape {shape:?} != expected {:?}",
                    [out_dim, in_dim]
                )));
            }
            let mut values = values;
            crate::ltx2::lora::apply_bf16(&key, &mut values, &shape)?;
            if prefixes.len() == 1 {
                host = values;
            } else {
                host.extend_from_slice(&values);
            }
        }
        if let (true, Some(slice)) = (verify, staged.as_ref()) {
            let got = dev
                .stream
                .memcpy_dtov(slice)
                .map_err(|e| msg(e.to_string()))?;
            super::stage_upload::record_verify(
                prefixes.first().copied().unwrap_or(""),
                got.iter()
                    .map(|v| v.to_bits())
                    .eq(host.iter().map(|v| v.to_bits())),
            );
        }
        let slice = match staged {
            Some(slice) => slice,
            None => {
                let t = std::time::Instant::now();
                let slice = dev
                    .stream
                    .memcpy_stod(&host)
                    .map_err(|e| msg(e.to_string()))?;
                fastvideo_loader::prefetch::add_consumer_time(
                    fastvideo_loader::prefetch::ConsumerTime::H2dPageable,
                    t.elapsed(),
                );
                stats::record_h2d(host.len() / 2);
                slice
            }
        };
        drop(host);
        super::dump::digest_bf16_device(&format!("lin:{}", prefixes.join("+")), &slice)?;
        let rows = prefixes.len() * out_dim;
        let bias = if has_bias {
            let mut b = Vec::with_capacity(rows);
            for prefix in prefixes {
                let bt = super::weights::cuda_tensor_shaped(
                    map,
                    &super::weights::join_key(prefix, "bias"),
                    &[out_dim],
                )?;
                b.extend_from_slice(&bt.host_cow()?);
            }
            let mut b = CudaTensor::from_vec(b, vec![rows])?;
            b.pin_device()?;
            Some(b)
        } else {
            None
        };
        let mut lin = Self {
            weight: CudaTensor::from_vec(Vec::new(), vec![0, in_dim])?,
            bias,
            in_dim,
            out_dim: rows,
            weight_bf16: Some(std::sync::Arc::new(slice)),
            quant: None,
            f32_island: false,
            weight_fp8_rows: None,
            weight_affine: None,
            nvfp4_act: None,
            #[cfg(feature = "cuda")]
            nvfp4_w: None,
            lora: None,
            branch: None,
        };
        maybe_attach_ltx2_lora(prefixes, &mut lin)?;
        Ok(Some(lin))
    }

    /// E12: the bf16-on-disk weights of `prefixes`, stacked, uploaded through
    /// pinned staging straight from the mapping ([`super::stage_upload`]).
    /// `None` (take the plain path) unless every part is bf16 of the expected
    /// shape and no LTX-2 LoRA fuses into it on the host.
    #[cfg(feature = "cuda")]
    fn stage_bf16_weights(
        map: &super::weights::WeightMap,
        prefixes: &[&str],
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Option<cudarc::driver::CudaSlice<half::bf16>>> {
        use fastvideo_loader::LazyDType;
        let Some(lazy) = map.lazy() else {
            return Ok(None);
        };
        if !super::stage_upload::enabled() {
            return Ok(None);
        }
        let mut parts = Vec::with_capacity(prefixes.len());
        for prefix in prefixes {
            let key = map.resolved_key(&super::weights::join_key(prefix, "weight"));
            if crate::ltx2::lora::wants(&key) {
                return Ok(None);
            }
            let Ok(v) = lazy.view(&key) else {
                return Ok(None);
            };
            if *v.dtype != LazyDType::BF16 || v.shape != [out_dim, in_dim] {
                return Ok(None);
            }
            parts.push(v.bytes);
        }
        super::stage_upload::upload_bf16_parts(&parts)
    }

    /// A bias-free linear around a bf16 weight that is already on the device
    /// (`[out_dim, in_dim]`, row-major): what the text-encoder prefetcher hands
    /// over after staging a layer on its copy stream.
    #[cfg(feature = "cuda")]
    pub(crate) fn from_device_bf16(
        weight: cudarc::driver::CudaSlice<half::bf16>,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Self> {
        if weight.len() != in_dim * out_dim {
            return Err(msg(format!(
                "bf16 weight of {} elements for a {out_dim}x{in_dim} linear",
                weight.len()
            )));
        }
        Ok(Self {
            weight: CudaTensor::from_vec(Vec::new(), vec![0, in_dim])?,
            bias: None,
            in_dim,
            out_dim,
            weight_bf16: Some(std::sync::Arc::new(weight)),
            quant: None,
            f32_island: false,
            weight_fp8_rows: None,
            weight_affine: None,
            nvfp4_act: None,
            #[cfg(feature = "cuda")]
            nvfp4_w: None,
            lora: None,
            branch: None,
        })
    }

    /// Whether [`Self::from_tensors`] of an f32 weight ends as a plain device
    /// bf16 weight (bf16 GEMM math, no process-wide FP8): the linears a
    /// caller may instead build with [`Self::from_device_bf16_bias`] from a
    /// weight it rounded to bf16 on the device the same way.
    #[cfg(feature = "cuda")]
    pub(crate) fn device_bf16_route() -> bool {
        !fp8_linears() && bf16_linears()
    }

    /// What [`Self::from_tensors`] builds on the [`Self::device_bf16_route`]
    /// when its f32 weight rounds to `weight` (`[out_dim, in_dim]` bf16).
    #[cfg(feature = "cuda")]
    pub(crate) fn from_device_bf16_bias(
        weight: cudarc::driver::CudaSlice<half::bf16>,
        mut bias: Option<CudaTensor>,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Self> {
        if weight.len() != in_dim * out_dim || bias.as_ref().is_some_and(|b| b.numel() != out_dim) {
            return Err(msg(format!(
                "bf16 weight of {} elements for a {out_dim}x{in_dim} linear, bias {:?}",
                weight.len(),
                bias.as_ref().map(|b| &b.shape)
            )));
        }
        if let Some(b) = &mut bias {
            b.pin_device()?;
        }
        super::dump::digest_bf16_device("lin:host", &weight)?;
        Ok(Self {
            weight: CudaTensor::from_vec(Vec::new(), vec![0, in_dim])?,
            bias,
            in_dim,
            out_dim,
            weight_bf16: Some(std::sync::Arc::new(weight)),
            quant: None,
            f32_island: false,
            weight_fp8_rows: None,
            weight_affine: None,
            nvfp4_act: None,
            #[cfg(feature = "cuda")]
            nvfp4_w: None,
            lora: None,
            branch: None,
        })
    }

    /// Load `prefix.weight` as weight-only FP8: E4M3 codes, one scale per output
    /// row, one byte per parameter on the device. Quantized on the device, so a
    /// 130M-element weight costs a transient upload rather than seconds of host
    /// arithmetic. A per-instance choice, unlike the process-wide `FASTVIDEO_FP8`
    /// (which also quantizes activations and would reach the DiT loaded beside it).
    pub fn load_fp8_rows(
        map: &super::weights::WeightMap,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        has_bias: bool,
    ) -> Result<Self> {
        let key = super::weights::join_key(prefix, "weight");
        let mut bias = if has_bias {
            Some(super::weights::cuda_tensor_shaped(
                map,
                &super::weights::join_key(prefix, "bias"),
                &[out_dim],
            )?)
        } else {
            None
        };
        if let Some(b) = &mut bias {
            b.pin_device()?;
        }
        let mut rows = Fp8Rows {
            rows: out_dim,
            cols: in_dim,
            host: None,
            #[cfg(feature = "cuda")]
            dev: None,
        };
        // E13: a pre-quantized tree stores exactly the codes and row scales
        // the device quantization below produces; upload them as they are.
        let prequant = fp8_rows_prequantized(map, prefix, in_dim, out_dim)?;
        #[cfg(feature = "cuda")]
        if let (Some((codes, scales)), true) = (&prequant, stats::device_expected()) {
            let dev = super::device::global_device().ok_or_else(|| msg("no device"))?;
            let c = match super::stage_upload::upload_u8(&codes[..])? {
                Some(c) => c,
                None => {
                    stats::record_h2d(codes.len() / 4);
                    dev.stream
                        .memcpy_stod(&codes[..])
                        .map_err(|e| msg(e.to_string()))?
                }
            };
            let s = dev
                .stream
                .memcpy_stod(&scales[..])
                .map_err(|e| msg(e.to_string()))?;
            stats::record_h2d(scales.len());
            rows.dev = Some((c, s));
        }
        #[cfg(feature = "cuda")]
        if rows.dev.is_none() && prequant.is_none() && stats::device_expected() {
            let dev = super::device::global_device().ok_or_else(|| msg("no device"))?;
            let staged = Self::stage_bf16_weights(map, &[prefix], in_dim, out_dim)?;
            let wf = match staged {
                Some(w16) => super::ops::cast_bf16_f32_bias_act_device(&w16, None, false)?,
                None => match map.lazy_bf16(&key)? {
                    // bf16 on disk: upload 2 bytes/param and widen on the device.
                    Some((shape, values)) => {
                        if shape != [out_dim, in_dim] {
                            return Err(msg(format!(
                                "key {key}: shape {shape:?} != expected {:?}",
                                [out_dim, in_dim]
                            )));
                        }
                        let w16 = dev
                            .stream
                            .memcpy_stod(&values)
                            .map_err(|e| msg(e.to_string()))?;
                        stats::record_h2d(values.len() / 2);
                        super::ops::cast_bf16_f32_bias_act_device(&w16, None, false)?
                    }
                    None => {
                        let w = super::weights::cuda_tensor_shaped(map, &key, &[out_dim, in_dim])?;
                        let host = w.host_cow()?;
                        stats::record_h2d(host.len());
                        dev.stream
                            .memcpy_stod(&host[..])
                            .map_err(|e| msg(e.to_string()))?
                    }
                },
            };
            rows.dev = Some(super::ops::fp8_rows_quantize_device(&wf, out_dim, in_dim)?);
        }
        #[cfg(feature = "cuda")]
        let on_device = rows.dev.is_some();
        #[cfg(not(feature = "cuda"))]
        let on_device = false;
        if !on_device {
            rows.host = Some(match prequant {
                Some((codes, scales)) => (codes.to_vec(), scales),
                None => {
                    let w = super::weights::cuda_tensor_shaped(map, &key, &[out_dim, in_dim])?;
                    host::fp8_rows_quantize(&w.host_cow()?, out_dim, in_dim)
                }
            });
        }
        fp8_capture_push(prefix, &rows)?;
        Ok(Self {
            weight: CudaTensor::from_vec(Vec::new(), vec![0, in_dim])?,
            bias,
            in_dim,
            out_dim,
            #[cfg(feature = "cuda")]
            weight_bf16: None,
            quant: None,
            f32_island: false,
            weight_fp8_rows: Some(std::sync::Arc::new(rows)),
            weight_affine: None,
            nvfp4_act: None,
            #[cfg(feature = "cuda")]
            nvfp4_w: None,
            lora: None,
            branch: None,
        })
    }

    /// Bytes this linear holds for its weight(s) and bias, wherever they live
    /// (the device on GPU runs): what a memory ledger books, from the buffers
    /// themselves rather than from the shapes it was asked to load.
    pub fn held_bytes(&self) -> u64 {
        let mut b =
            self.weight.stored_bytes() + self.bias.as_ref().map_or(0, CudaTensor::stored_bytes);
        #[cfg(feature = "cuda")]
        {
            b += self.weight_bf16.as_ref().map_or(0, |w| w.len() as u64 * 2);
            b += self.nvfp4_w.as_ref().map_or(0, |w| w.0.held_bytes() as u64);
        }
        b += self
            .quant
            .as_ref()
            .map_or(0, super::quant::QuantWeight::held_bytes);
        if let Some(r) = self.weight_fp8_rows.as_deref() {
            b += (r.rows * r.cols + r.rows * 4) as u64;
        }
        if let Some(a) = self.weight_affine.as_deref() {
            let groups = a.cols.div_ceil(a.group.max(1));
            b += (a.rows * a.cols * a.bits as usize).div_ceil(8) as u64
                + 2 * (a.rows * groups * 4) as u64;
        }
        if let Some(l) = self.lora.as_ref() {
            b += l.w0.stored_bytes() + l.a.stored_bytes() + l.b.stored_bytes();
            #[cfg(feature = "cuda")]
            {
                b += l.w0_bf16.as_ref().map_or(0, |w| w.len() as u64 * 2);
            }
        }
        b += self.branch.as_ref().map_or(0, |br| br.bytes);
        b
    }

    /// Whether this linear holds its weight as per-row FP8.
    pub fn is_fp8_rows(&self) -> bool {
        self.weight_fp8_rows.is_some()
    }

    /// Whether this linear holds an MLX affine (group-64) weight.
    pub fn is_affine(&self) -> bool {
        self.weight_affine.is_some()
    }

    /// LongLive NVFP4 W4A4 (`FASTVIDEO_NVFP4`) is active on this linear.
    pub fn is_nvfp4(&self) -> bool {
        self.nvfp4_act.is_some()
    }

    /// Whether this linear runs a published NVFP4 weight ([`Self::from_nvfp4`]).
    pub fn is_nvfp4_published(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.nvfp4_w.is_some()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    /// A bias-free linear over a published NVFP4 weight, already on the
    /// device: `[stack.n, stack.k]`.
    #[cfg(feature = "cuda")]
    pub fn from_nvfp4(stack: super::nvfp4_linear::Nvfp4Stack) -> Result<Self> {
        let (in_dim, out_dim) = (stack.k, stack.n);
        super::evalstats::quant_module("nvfp4_published");
        Ok(Self {
            weight: CudaTensor::from_vec(Vec::new(), vec![0, in_dim])?,
            bias: None,
            in_dim,
            out_dim,
            weight_bf16: None,
            quant: None,
            f32_island: false,
            weight_fp8_rows: None,
            weight_affine: None,
            nvfp4_act: None,
            nvfp4_w: Some(std::sync::Arc::new(Nvfp4Weight(stack))),
            lora: None,
            branch: None,
        })
    }

    /// [`Self::from_nvfp4`] with the checkpoint's bias beside it (the LTX
    /// comfy NVFP4 file keeps attention / audio-FFN biases in bf16 next to
    /// the quantized weights). The bias runs in the quantized epilogue
    /// ([`Self::quant_epilogue`]), so it must be device-resident; a host
    /// bias is refused rather than silently dropped or copied per call.
    #[cfg(feature = "cuda")]
    pub fn from_nvfp4_with_bias(
        stack: super::nvfp4_linear::Nvfp4Stack,
        bias: Option<CudaTensor>,
    ) -> Result<Self> {
        let mut l = Self::from_nvfp4(stack)?;
        if let Some(b) = &bias {
            if b.shape != [l.out_dim] {
                return Err(msg(format!(
                    "nvfp4 linear bias {:?}, expected [{}]",
                    b.shape, l.out_dim
                )));
            }
            if b.dev()?.is_none() {
                return Err(msg(
                    "nvfp4 linear bias is not device-resident (pin it at load)",
                ));
            }
        }
        l.bias = bias;
        Ok(l)
    }

    /// The published NVFP4 weight, when this linear runs one.
    #[cfg(feature = "cuda")]
    pub fn nvfp4_stack(&self) -> Option<&super::nvfp4_linear::Nvfp4Stack> {
        self.nvfp4_w.as_deref().map(|w| &w.0)
    }

    /// The published-NVFP4 forward on an activation its producer already
    /// wrote as the GEMM's operand (the same bytes [`Self::forward`]'s
    /// quantizer writes); `out_shape` ends in `out_dim`.
    #[cfg(feature = "cuda")]
    pub fn forward_nvfp4_operand(
        &self,
        a: &super::nvfp4_linear::Nvfp4Operand,
        out_shape: Vec<usize>,
    ) -> Result<CudaTensor> {
        let w = self
            .nvfp4_w
            .as_deref()
            .ok_or_else(|| msg("forward_nvfp4_operand on a linear without an NVFP4 weight"))?;
        self.refuse_branch("forward_nvfp4_operand")?;
        super::evalstats::quant_call("nvfp4_published");
        let y = w.0.gemm_operand(a)?;
        let out = CudaTensor::from_device_slice_bf16(y, out_shape)?;
        self.quant_epilogue(out, false)
    }

    /// The published-NVFP4 forward: the activation (bf16 on the device) is
    /// quantized once per call, every stacked part's GEMM writes its columns.
    #[cfg(feature = "cuda")]
    fn forward_nvfp4(&self, w: &Nvfp4Weight, xs: &CudaTensor, gelu: bool) -> Result<CudaTensor> {
        self.refuse_branch("forward_nvfp4")?;
        super::evalstats::quant_call("nvfp4_published");
        let (m, _, out_shape) = self.out_shape(xs)?;
        let x16 = xs
            .dev_bf16()?
            .ok_or_else(|| msg("nvfp4 linear without a device tensor"))?;
        let y = w.0.forward_bf16(super::quant::ptr(x16.as_ref()), m)?;
        drop(x16);
        let out = CudaTensor::from_device_slice_bf16(y, out_shape)?;
        self.quant_epilogue(out, gelu)
    }

    /// Load `prefix.weight` as MLX affine INT8/6/4 (group 64). Prefers a
    /// pre-quantized `{weight, weight.scales, weight.biases}` triple; otherwise
    /// quantizes the float weight on load. Weight-only: activations stay F32.
    pub fn load_affine(
        map: &super::weights::WeightMap,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        has_bias: bool,
        bits: u8,
    ) -> Result<Self> {
        Self::load_fused_affine(map, &[prefix], in_dim, out_dim, has_bias, bits)
    }

    /// Several same-input projections stacked as one affine linear (fused QKVG).
    pub fn load_fused_affine(
        map: &super::weights::WeightMap,
        prefixes: &[&str],
        in_dim: usize,
        out_dim: usize,
        has_bias: bool,
        bits: u8,
    ) -> Result<Self> {
        let aff = super::affine::load_fused(map, prefixes, in_dim, out_dim, bits)?;
        let rows = prefixes.len() * out_dim;
        let bias = if has_bias {
            let mut b = Vec::with_capacity(rows);
            for prefix in prefixes {
                let bt = super::weights::cuda_tensor_shaped(
                    map,
                    &super::weights::join_key(prefix, "bias"),
                    &[out_dim],
                )?;
                b.extend_from_slice(&bt.host_cow()?);
            }
            let mut b = CudaTensor::from_vec(b, vec![rows])?;
            b.pin_device()?;
            Some(b)
        } else {
            None
        };
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        super::log::info_once(
            &SAID,
            format_args!("h3 affine: MLX group-64 INT{bits} fused GEMM"),
        );
        Ok(Self {
            weight: CudaTensor::from_vec(Vec::new(), vec![0, in_dim])?,
            bias,
            in_dim,
            out_dim: rows,
            #[cfg(feature = "cuda")]
            weight_bf16: None,
            quant: None,
            f32_island: false,
            weight_fp8_rows: None,
            weight_affine: Some(std::sync::Arc::new(aff)),
            nvfp4_act: None,
            #[cfg(feature = "cuda")]
            nvfp4_w: None,
            lora: None,
            branch: None,
        })
    }

    /// Whether this linear runs a reference FP8 recipe GEMM (W8A8 / MXFP8).
    pub fn is_fp8_gemm(&self) -> bool {
        self.quant.is_some()
    }

    /// The recipe this linear's weight is quantized with, if any.
    pub fn quant_kind(&self) -> Option<super::quant::QuantKind> {
        self.quant.as_ref().map(super::quant::QuantWeight::kind)
    }

    /// Whether [`Self::forward_mx`] takes this linear's whole input: an
    /// MXFP8 weight with every section quantized, on the device.
    pub fn mx_whole(&self) -> bool {
        self.branch.is_none()
            && self.quant.as_ref().is_some_and(|q| {
                q.kind() == super::quant::QuantKind::Mxfp8
                    && q.layout_all_quantized()
                    && q.is_device()
            })
    }

    /// Mark a module the reference keeps in f32 (`_keep_in_fp32_modules`).
    pub fn set_f32_island(&mut self) {
        self.f32_island = true;
    }

    /// Quantize this (loaded, possibly LoRA-merged) weight with a reference
    /// recipe. `sections` split the output rows (a fused QKV keeps one W8A8
    /// scale per original tensor; `quantized: false` rows stay bf16). The
    /// weight is rounded to bf16 first, as the reference quantizes after its
    /// bf16 LoRA merge; on a device the quantizer is the activation kernel.
    pub fn quantize(
        &mut self,
        kind: super::quant::QuantKind,
        sections: Vec<super::quant::Section>,
    ) -> Result<()> {
        if self.lora.is_some()
            || self.weight_affine.is_some()
            || self.weight_fp8_rows.is_some()
            || self.nvfp4_act.is_some()
            || self.is_nvfp4_published()
            || self.quant.is_some()
        {
            return Err(msg(
                "quantize: only a plain bf16/f32 linear can take an FP8 recipe",
            ));
        }
        let layout = super::quant::QuantLayout::new(kind, self.in_dim, sections)?;
        if layout.out_dim != self.out_dim {
            return Err(msg(format!(
                "quantize: sections cover {} of {} rows",
                layout.out_dim, self.out_dim
            )));
        }
        super::evalstats::quant_module(quant_label(kind));
        let empty = CudaTensor::from_vec(Vec::new(), vec![0, self.in_dim])?;
        #[cfg(feature = "cuda")]
        if let Some(w16) = self.weight_bf16.take() {
            self.quant = Some(super::quant::QuantWeight::from_device_bf16(layout, &w16)?);
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if stats::device_expected() && self.weight.numel() == self.in_dim * self.out_dim {
            if let Some(w16) = self.weight.dev_bf16()? {
                self.quant = Some(super::quant::QuantWeight::from_device_bf16(layout, &w16)?);
                self.weight = empty;
                return Ok(());
            }
        }
        let w = self.weight.host_cow()?.into_owned();
        self.quant = Some(super::quant::QuantWeight::from_host(layout, &w)?);
        self.weight = empty;
        Ok(())
    }

    /// FastVideo's NVFP4 QAT inference recipe (`nvfp4_qat_config.py`,
    /// `NVFP4QATQuantizeMethod`): the weight quantized once to NVFP4 (E2M1
    /// codes, an E4M3 scale per 16 values, one tensor scale per part of a
    /// fused stack: `parts` row counts, e.g. `[dim; 3]` for a fused QKV, the
    /// way upstream quantizes `to_q`, `to_k`, `to_v` one by one), the
    /// activation on every call with the static tensor scale `act_scale`
    /// (upstream's `x_global_sf = 1.0` is `act_scale = 1 / 1.0`), the GEMM
    /// on NVFP4 tensor cores (cuBLASLt `VEC16_UE4M3`), bf16 out, the bias in
    /// the epilogue. The bf16 weight is dropped, as upstream pops it. Needs
    /// a device with NVFP4 tensor cores (sm_100+) and a plain linear.
    #[cfg(feature = "cuda")]
    pub fn quantize_nvfp4_qat(&mut self, parts: &[usize], act_scale: f32) -> Result<()> {
        use super::nvfp4_linear::{Nvfp4Linear, Nvfp4Stack};
        use cudarc::driver::DevicePtr;
        if self.lora.is_some()
            || self.branch.is_some()
            || self.weight_affine.is_some()
            || self.weight_fp8_rows.is_some()
            || self.nvfp4_act.is_some()
            || self.is_nvfp4_published()
            || self.quant.is_some()
        {
            return Err(msg(
                "quantize_nvfp4_qat: only a plain bf16/f32 linear can take the NVFP4 QAT recipe",
            ));
        }
        if !super::nvfp4_linear::tensor_cores() {
            return Err(msg(
                "quantize_nvfp4_qat: the NVFP4 QAT recipe needs NVFP4 tensor cores (sm_100+)",
            ));
        }
        if parts.iter().sum::<usize>() != self.out_dim || parts.is_empty() {
            return Err(msg(format!(
                "quantize_nvfp4_qat: parts {parts:?} do not cover {} rows",
                self.out_dim
            )));
        }
        let dev = super::device::global_device().ok_or_else(|| msg("no device"))?;
        let w16 = match self.weight_bf16.take() {
            Some(w) => w,
            None => {
                let host = to_bf16_par(&self.weight.host_cow()?);
                std::sync::Arc::new(
                    dev.stream
                        .memcpy_stod(&host)
                        .map_err(|e| msg(e.to_string()))?,
                )
            }
        };
        let rule = fastvideo_models::nvfp4::ScaleRule::Static6;
        let mut stack = Vec::with_capacity(parts.len());
        {
            let (base, _guard) = w16.as_ref().device_ptr(&dev.stream);
            let mut row = 0usize;
            for &rows in parts {
                let ptr = base + (row * self.in_dim * 2) as cudarc::driver::sys::CUdeviceptr;
                stack.push(Nvfp4Linear::from_bf16(ptr, rows, self.in_dim, None, rule)?);
                row += rows;
            }
        }
        // Stream-ordered free: the quantizer has read it by then.
        drop(w16);
        let stack = Nvfp4Stack::new(stack)?.with_static_act_scale(act_scale)?;
        super::evalstats::quant_module("nvfp4_qat");
        self.weight = CudaTensor::from_vec(Vec::new(), vec![0, self.in_dim])?;
        self.nvfp4_w = Some(std::sync::Arc::new(Nvfp4Weight(stack)));
        Ok(())
    }

    /// What this linear holds, as bytes: the pre-quantized DiT tree
    /// ([`crate::h3::dit_tree`]) stores it and [`Self::from_snapshot`]
    /// rebuilds the same linear from it without reading the checkpoint,
    /// merging an adapter or quantizing. Only plain (bf16 / f32) and
    /// reference-recipe (W8A8 / MXFP8) linears have one; weight-only FP8,
    /// affine, NVFP4 and resident-LoRA linears are refused.
    pub fn snapshot(&self) -> Result<LinearSnapshot> {
        if self.branch.is_some() {
            return Err(msg(
                "snapshot: a linear with an unmerged low-rank branch is not stored (the branch is attached at load)",
            ));
        }
        if self.lora.is_some()
            || self.weight_affine.is_some()
            || self.weight_fp8_rows.is_some()
            || self.nvfp4_act.is_some()
            || self.is_nvfp4_published()
        {
            return Err(msg(
                "snapshot: only plain bf16/f32 and W8A8/MXFP8 linears can be stored",
            ));
        }
        let bias = self
            .bias
            .as_ref()
            .map(|b| b.host_cow().map(|v| v.into_owned()))
            .transpose()?;
        let weight = if let Some(q) = &self.quant {
            SnapshotWeight::Quant {
                layout: (*q.layout).clone(),
                scales: q.scales.clone(),
                blob: q.blob_bytes()?,
            }
        } else {
            #[cfg(feature = "cuda")]
            let bf16 = match &self.weight_bf16 {
                Some(w) => {
                    let dev = super::device::global_device().ok_or_else(|| msg("no device"))?;
                    let v = dev
                        .stream
                        .memcpy_dtov(w.as_ref())
                        .map_err(|e| msg(e.to_string()))?;
                    Some(v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect())
                }
                None => None,
            };
            #[cfg(not(feature = "cuda"))]
            let bf16: Option<Vec<u8>> = None;
            match bf16 {
                Some(b) => SnapshotWeight::Bf16(b),
                None => {
                    if self.weight.numel() != self.in_dim * self.out_dim {
                        return Err(msg("snapshot: the weight is streamed out"));
                    }
                    SnapshotWeight::F32(self.weight.host_cow()?.into_owned())
                }
            }
        };
        Ok(LinearSnapshot {
            in_dim: self.in_dim,
            out_dim: self.out_dim,
            weight,
            bias,
        })
    }

    /// The linear a [`Self::snapshot`] describes. `weight` borrows the stored
    /// bytes (a view into the mapped tree); a bf16 or quantized weight goes
    /// straight to the device through the pinned stage on a device run.
    pub fn from_snapshot(
        in_dim: usize,
        out_dim: usize,
        weight: SnapshotRef<'_>,
        bias: Option<Vec<f32>>,
    ) -> Result<Self> {
        if bias.as_ref().is_some_and(|b| b.len() != out_dim) {
            return Err(msg(format!("snapshot bias for {out_dim} rows")));
        }
        let mut bias = bias
            .map(|b| CudaTensor::from_vec(b, vec![out_dim]))
            .transpose()?;
        match weight {
            SnapshotRef::Quant {
                layout,
                scales,
                blob,
            } => {
                if layout.in_dim != in_dim || layout.out_dim != out_dim {
                    return Err(msg(format!(
                        "snapshot layout [{}, {}] for a {out_dim}x{in_dim} linear",
                        layout.out_dim, layout.in_dim
                    )));
                }
                if let Some(b) = &mut bias {
                    b.pin_device()?;
                }
                Ok(Self {
                    weight: CudaTensor::from_vec(Vec::new(), vec![0, in_dim])?,
                    bias,
                    in_dim,
                    out_dim,
                    #[cfg(feature = "cuda")]
                    weight_bf16: None,
                    quant: Some(super::quant::QuantWeight::from_blob(layout, scales, blob)?),
                    f32_island: false,
                    weight_fp8_rows: None,
                    weight_affine: None,
                    nvfp4_act: None,
                    #[cfg(feature = "cuda")]
                    nvfp4_w: None,
                    lora: None,
                    branch: None,
                })
            }
            SnapshotRef::Bf16(bytes) => {
                if bytes.len() != 2 * in_dim * out_dim {
                    return Err(msg(format!(
                        "snapshot bf16 weight of {} bytes for {out_dim}x{in_dim}",
                        bytes.len()
                    )));
                }
                #[cfg(feature = "cuda")]
                if Self::device_bf16_route() {
                    let dev = super::device::global_device().ok_or_else(|| msg("no device"))?;
                    let slice = match super::stage_upload::upload_bf16_bytes(bytes)? {
                        Some(s) => s,
                        None => {
                            let host: Vec<half::bf16> = bytes
                                .chunks_exact(2)
                                .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])))
                                .collect();
                            stats::record_h2d(host.len() / 2);
                            dev.stream
                                .memcpy_stod(&host)
                                .map_err(|e| msg(e.to_string()))?
                        }
                    };
                    return Self::from_device_bf16_bias(slice, bias, in_dim, out_dim);
                }
                let w: Vec<f32> = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                    .collect();
                Self::from_tensors(CudaTensor::from_vec(w, vec![out_dim, in_dim])?, bias)
            }
            SnapshotRef::F32(bytes) => {
                if bytes.len() != 4 * in_dim * out_dim {
                    return Err(msg(format!(
                        "snapshot f32 weight of {} bytes for {out_dim}x{in_dim}",
                        bytes.len()
                    )));
                }
                let w: Vec<f32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                Self::from_tensors(CudaTensor::from_vec(w, vec![out_dim, in_dim])?, bias)
            }
        }
    }

    /// Whether this linear runs in f32 under bf16 activations.
    pub fn is_f32_island(&self) -> bool {
        self.f32_island
    }

    /// The quantized linear on an MXFP8 activation a fused producer already
    /// wrote (RMSNorm+modulate, residual+norm+modulate, SwiGLU). bf16 output.
    #[cfg(feature = "cuda")]
    pub fn forward_mx(
        &self,
        act: &super::quant::MxAct,
        out_shape: Vec<usize>,
    ) -> Result<CudaTensor> {
        let q = self
            .quant
            .as_ref()
            .filter(|q| q.kind() == super::quant::QuantKind::Mxfp8)
            .ok_or_else(|| msg("forward_mx on a linear without an MXFP8 weight"))?;
        if self.branch.is_some() {
            // The branch runs on the bf16 activation; a producer that hands
            // over its MXFP8 codes has nothing for it (`mx_whole` is false
            // with a branch, so no producer should).
            return Err(msg(
                "forward_mx on a linear with a low-rank branch: the branch needs the bf16 activation",
            ));
        }
        super::evalstats::quant_call("mxfp8");
        if act.k != self.in_dim || out_shape.last() != Some(&self.out_dim) {
            return Err(msg("forward_mx: activation / output shape mismatch"));
        }
        let y = q.forward_device(None, Some(act), act.rows)?;
        let out = CudaTensor::from_device_slice_bf16(y, out_shape)?;
        self.quant_epilogue(out, false)
    }

    /// bias and GELU on a quantized GEMM's bf16 output, each rounding once
    /// (`_scaled_mm(...) + bias` in bf16), then the caller's activation dtype.
    ///
    /// On the device this is one launch from the GEMM's bf16 output (or none:
    /// bf16 activations, no bias, no GELU). It used to be `add_bias` on the
    /// bf16 output, which had no bf16 device branch: every biased quantized
    /// linear downloaded its output, added the bias on one CPU thread and
    /// uploaded it again (LTX-2.5 4K FASTVIDEO_FP8: 255 s per stage-1 step
    /// against 7 s).
    fn quant_epilogue(&self, mut out: CudaTensor, gelu: bool) -> Result<CudaTensor> {
        let act16 = super::tensor::bf16_activations() && !self.f32_island;
        #[cfg(feature = "cuda")]
        if let Some(y16) = out.device_slice_bf16() {
            if act16 && self.bias.is_none() && !gelu {
                return Ok(out);
            }
            let bias = match &self.bias {
                Some(b) => Some(
                    b.dev()?
                        .ok_or_else(|| msg("quantized linear bias off the device"))?,
                ),
                None => None,
            };
            let shape = out.shape.clone();
            return match super::ops::quant_linear_epilogue_device(
                y16,
                bias.as_deref(),
                gelu,
                act16,
            )? {
                Ok(y16) => CudaTensor::from_device_slice_bf16(y16, shape),
                Err(y32) => CudaTensor::from_dev_result(y32, shape),
            };
        }
        // Guard: a device run never finishes a quantized linear on the host.
        stats::host_fallback("quantized linear epilogue", format_args!("{:?}", out.shape))?;
        let bias = self.bias.as_ref().map(CudaTensor::host_cow).transpose()?;
        let y = host::quant_linear_epilogue(&out.host_cow()?, bias.as_deref(), gelu);
        out = CudaTensor::host_only_dtype(y, out.shape.clone(), super::tensor::TensorDType::Bf16);
        if act16 {
            Ok(out)
        } else {
            out.to_f32_act()
        }
    }

    fn forward_quant(&self, xs: &CudaTensor, gelu: bool) -> Result<CudaTensor> {
        let q = self
            .quant
            .as_ref()
            .ok_or_else(|| msg("forward_quant without a quant weight"))?;
        super::evalstats::quant_call(quant_label(q.kind()));
        let (m, _, out_shape) = self.out_shape(xs)?;
        #[cfg(feature = "cuda")]
        if q.is_device() {
            let pre = if q.kind() == super::quant::QuantKind::W8A8 {
                super::quant::w8_cached_act(xs, m, self.in_dim)?
            } else {
                None
            };
            let y = match &pre {
                // Q/K/V (and cross-attention K/V) read one activation: its
                // tensorwise quantization is shared, no bf16 view needed.
                Some(a) if q.layout_all_quantized() => {
                    q.forward_device_with(None, None, Some(a), m)?
                }
                _ => {
                    let x16 = xs
                        .dev_bf16()?
                        .ok_or_else(|| msg("quantized linear without a device tensor"))?;
                    q.forward_device_with(
                        Some(super::quant::ptr(x16.as_ref())),
                        None,
                        pre.as_deref(),
                        m,
                    )?
                }
            };
            let mut y = y;
            if self.branch.is_some() {
                // The branch reads the un-quantized bf16 activation.
                let x16 = xs
                    .dev_bf16()?
                    .ok_or_else(|| msg("quantized linear branch without a device tensor"))?;
                self.branch_add_bf16(&x16, &mut y, m)?;
            }
            let out = CudaTensor::from_device_slice_bf16(y, out_shape)?;
            return self.quant_epilogue(out, gelu);
        }
        stats::host_fallback(
            "quantized linear",
            format_args!("host weight, input {:?}", xs.shape),
        )?;
        let x: Vec<f32> = xs
            .host_cow()?
            .iter()
            .map(|&v| super::quant::bf16_round(v))
            .collect();
        let mut y = q.forward_host(&x, m)?;
        if let Some(br) = self.branch_host()? {
            // As the device: the branch accumulated into the bf16 output.
            br.add_into(&mut y, &x, m).map_err(msg)?;
            for v in &mut y {
                *v = super::quant::bf16_round(*v);
            }
        }
        let out = CudaTensor::host_only_dtype(y, out_shape, super::tensor::TensorDType::Bf16);
        self.quant_epilogue(out, gelu)
    }

    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    pub fn in_dim(&self) -> usize {
        self.in_dim
    }

    /// Whether [`Self::attach_lora`] has snapshotted `W0` and `(A, B)`.
    pub fn has_lora(&self) -> bool {
        self.lora.is_some()
    }

    /// Strength last written by [`Self::set_lora_strength`], if any.
    pub fn lora_strength(&self) -> Option<f32> {
        self.lora.as_ref().map(|l| l.strength)
    }

    /// Keep `(A, B)` on device (or host) and snapshot the live weight as `W0`
    /// the first time this is called. `A` is `[rank, in]`, `B` is `[out, rank]`.
    /// The live buffer is left unchanged (strength 0) until
    /// [`Self::set_lora_strength`].
    pub fn attach_lora(&mut self, mut a: CudaTensor, mut b: CudaTensor) -> Result<()> {
        if self.weight_fp8_rows.is_some() || self.weight_affine.is_some() || self.is_fp8_gemm() {
            return Err(msg(
                "attach_lora: only dense bf16/f32 weights (not FP8/affine/NVFP4)",
            ));
        }
        if a.rank() != 2 || b.rank() != 2 {
            return Err(msg(format!(
                "attach_lora: A {:?} B {:?} must be rank-2",
                a.shape, b.shape
            )));
        }
        let rank = a.shape[0];
        if a.shape[1] != self.in_dim || b.shape[0] != self.out_dim || b.shape[1] != rank {
            return Err(msg(format!(
                "attach_lora: A {:?} B {:?} for weight [{}, {}]",
                a.shape, b.shape, self.out_dim, self.in_dim
            )));
        }
        a.pin_device()?;
        b.pin_device()?;
        if let Some(slot) = self.lora.as_mut() {
            slot.a = a;
            slot.b = b;
            return self.refuse_from_w0();
        }
        let mut snap = self.snapshot_w0()?;
        snap.a = a;
        snap.b = b;
        self.lora = Some(snap);
        Ok(())
    }

    /// Re-fuse the live weight: `W = W0 + s · B @ A`. One GEMM plus add; does
    /// not touch disk. No-op when `s` matches the last applied strength.
    pub fn set_lora_strength(&mut self, s: f32) -> Result<()> {
        if !s.is_finite() {
            return Err(msg("set_lora_strength: strength must be finite"));
        }
        let Some(slot) = self.lora.as_mut() else {
            return Err(msg("set_lora_strength without attach_lora"));
        };
        if slot.strength == s {
            return Ok(());
        }
        slot.strength = s;
        self.refuse_from_w0()
    }

    fn snapshot_w0(&self) -> Result<LinearLora> {
        #[cfg(feature = "cuda")]
        if let Some(w16) = &self.weight_bf16 {
            if LORA_BASE_HOST.with(|c| c.get()) {
                return Ok(LinearLora {
                    w0: CudaTensor::from_vec(Vec::new(), vec![0, self.in_dim])?,
                    w0_bf16: None,
                    w0_host: Some(HostBase(std::sync::Arc::new(pin_bf16_slice(w16)?))),
                    a: CudaTensor::from_vec(Vec::new(), vec![0, 0])?,
                    b: CudaTensor::from_vec(Vec::new(), vec![0, 0])?,
                    strength: 0.0,
                });
            }
            return Ok(LinearLora {
                w0: CudaTensor::from_vec(Vec::new(), vec![0, self.in_dim])?,
                w0_bf16: Some(std::sync::Arc::new(clone_bf16_slice(w16)?)),
                w0_host: None,
                a: CudaTensor::from_vec(Vec::new(), vec![0, 0])?,
                b: CudaTensor::from_vec(Vec::new(), vec![0, 0])?,
                strength: 0.0,
            });
        }
        Ok(LinearLora {
            w0: self.weight.clone(),
            #[cfg(feature = "cuda")]
            w0_bf16: None,
            #[cfg(feature = "cuda")]
            w0_host: None,
            a: CudaTensor::from_vec(Vec::new(), vec![0, 0])?,
            b: CudaTensor::from_vec(Vec::new(), vec![0, 0])?,
            strength: 0.0,
        })
    }

    fn refuse_from_w0(&mut self) -> Result<()> {
        let Some(lora) = self.lora.as_ref() else {
            return Err(msg("set_lora_strength without attach_lora"));
        };
        let s = lora.strength;
        let (out, inn) = (self.out_dim, self.in_dim);
        #[cfg(feature = "cuda")]
        if let Some(w0_16) = lora.w0_bf16.clone() {
            let fused = fuse_w0_plus_sba_bf16(&w0_16, &lora.a, &lora.b, s, out, inn)?;
            self.weight_bf16 = Some(std::sync::Arc::new(fused));
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if let Some(HostBase(host)) = lora.w0_host.clone() {
            // The live buffer goes first: at most one extra weight (and the
            // fuse's f32 temporaries) exists at a time.
            self.weight_bf16 = None;
            let w0 = upload_pinned_bf16(&host)?;
            let live = if s == 0.0 {
                w0
            } else {
                fuse_w0_plus_sba_bf16(&w0, &lora.a, &lora.b, s, out, inn)?
            };
            self.weight_bf16 = Some(std::sync::Arc::new(live));
            return Ok(());
        }
        self.weight = fuse_w0_plus_sba(&lora.w0, &lora.a, &lora.b, s, out, inn)?;
        Ok(())
    }

    /// Attach an unmerged low-rank branch: every forward computes
    /// `y = W x + B (A x)` with the factors of `branch` (`A [rank, in]`,
    /// `B [out, rank]` with the scale folded in; built by
    /// [`fastvideo_models::h3::lora::LowRankBranch::new`], or
    /// [`LowRankBranch::stack`](fastvideo_models::h3::lora::LowRankBranch::stack)
    /// for a fused stack). The base weight is untouched, so a later
    /// [`Self::quantize`] rounds the base alone. On a device run the factors
    /// go up as bfloat16 and the branch is two bf16 GEMMs (f32 accumulate)
    /// added into the GEMM's output in its dtype; on a host run the
    /// plain-Rust twin. Refused on a linear with a re-fuse LoRA
    /// ([`Self::attach_lora`]), a weight-only FP8 / affine / NVFP4 weight,
    /// or a branch already attached (stack the pairs first).
    pub fn attach_branch(
        &mut self,
        branch: fastvideo_models::h3::lora::LowRankBranch,
    ) -> Result<()> {
        if branch.inn != self.in_dim || branch.out != self.out_dim {
            return Err(msg(format!(
                "attach_branch: factors for [{}, {}] on a [{}, {}] linear",
                branch.out, branch.inn, self.out_dim, self.in_dim
            )));
        }
        if self.branch.is_some() {
            return Err(msg(
                "attach_branch: a branch is attached already (stack the pairs into one)",
            ));
        }
        if self.lora.is_some()
            || self.weight_fp8_rows.is_some()
            || self.weight_affine.is_some()
            || self.nvfp4_act.is_some()
            || self.is_nvfp4_published()
        {
            return Err(msg(
                "attach_branch: only plain bf16/f32 and W8A8/MXFP8 linears take a low-rank branch",
            ));
        }
        let bytes = branch.held_bytes();
        let rank = branch.rank;
        #[cfg(feature = "cuda")]
        if stats::device_expected() {
            let dev = super::device::global_device().ok_or_else(|| msg("no device"))?;
            let up = |v: &[f32]| -> Result<cudarc::driver::CudaSlice<half::bf16>> {
                let host = to_bf16_par(v);
                stats::record_h2d(host.len() / 2);
                dev.stream
                    .memcpy_stod(&host)
                    .map_err(|e| msg(format!("low-rank branch upload: {e}")))
            };
            let a16 = up(&branch.a)?;
            let b16 = up(&branch.b)?;
            self.branch = Some(LinearBranch {
                rank,
                host: None,
                a16: Some(std::sync::Arc::new(a16)),
                b16: Some(std::sync::Arc::new(b16)),
                bytes,
            });
            return Ok(());
        }
        self.branch = Some(LinearBranch {
            rank,
            host: Some(std::sync::Arc::new(branch)),
            #[cfg(feature = "cuda")]
            a16: None,
            #[cfg(feature = "cuda")]
            b16: None,
            bytes,
        });
        Ok(())
    }

    /// Whether [`Self::attach_branch`] attached an unmerged low-rank branch.
    pub fn has_branch(&self) -> bool {
        self.branch.is_some()
    }

    /// The branch's (summed) rank, if one is attached.
    pub fn branch_rank(&self) -> Option<usize> {
        self.branch.as_ref().map(|b| b.rank)
    }

    /// Bytes the branch's factors hold (bfloat16), 0 without one.
    pub fn branch_bytes(&self) -> u64 {
        self.branch.as_ref().map_or(0, |b| b.bytes)
    }

    #[cfg(feature = "cuda")]
    fn refuse_branch(&self, what: &str) -> Result<()> {
        if self.branch.is_some() {
            return Err(msg(format!(
                "{what}: this path has no low-rank branch; the linear's branch would be skipped"
            )));
        }
        Ok(())
    }

    /// The host twin's factors; an error on a live device (no host fallback).
    fn branch_host(&self) -> Result<Option<&fastvideo_models::h3::lora::LowRankBranch>> {
        let Some(br) = &self.branch else {
            return Ok(None);
        };
        stats::host_fallback(
            "low-rank branch",
            format_args!("rank {} on [{}, {}]", br.rank, self.out_dim, self.in_dim),
        )?;
        br.host
            .as_deref()
            .map(Some)
            .ok_or_else(|| msg("low-rank branch: the factors are not on the host"))
    }

    /// The device factors `(A, B, rank)`; an error when the branch's factors
    /// are not on the device (a live device never falls back to the host).
    #[cfg(feature = "cuda")]
    #[allow(clippy::type_complexity)]
    fn branch_device(
        &self,
    ) -> Result<
        Option<(
            &cudarc::driver::CudaSlice<half::bf16>,
            &cudarc::driver::CudaSlice<half::bf16>,
            usize,
        )>,
    > {
        let Some(br) = &self.branch else {
            return Ok(None);
        };
        match (&br.a16, &br.b16) {
            (Some(a), Some(b)) => Ok(Some((a.as_ref(), b.as_ref(), br.rank))),
            _ => Err(msg(
                "low-rank branch: the factors are not on the device (no host fallback on a live device)",
            )),
        }
    }

    /// `c16 += B (A x16)`: `t = A x` as one bf16 GEMM (`[m, rank]`, f32
    /// accumulate, bf16 out), then `B t` accumulated into the bf16 output
    /// with cuBLAS `beta = 1` (f32 inside, one rounding into `c16`).
    #[cfg(feature = "cuda")]
    fn branch_add_bf16(
        &self,
        x16: &cudarc::driver::CudaSlice<half::bf16>,
        c16: &mut cudarc::driver::CudaSlice<half::bf16>,
        m: usize,
    ) -> Result<()> {
        let Some((a16, b16, rank)) = self.branch_device()? else {
            return Ok(());
        };
        let (k, n) = (self.in_dim, self.out_dim);
        let dev = super::device::global_device().ok_or_else(|| msg("no device"))?;
        // SAFETY: fully written by the first GEMM before the second reads it.
        let mut t16 = unsafe { dev.stream.alloc::<half::bf16>((m * rank).max(1)) }
            .map_err(|e| msg(e.to_string()))?;
        super::device::matmul_linear_wt_bf16(x16, a16, &mut t16, m, k, rank)
            .map_err(|e| msg(e.to_string()))?;
        super::device::matmul_linear_wt_bf16_acc(&t16, b16, c16, m, rank, n)
            .map_err(|e| msg(e.to_string()))?;
        Ok(())
    }

    /// [`Self::branch_add_bf16`] into an f32 output (the f32-weight path):
    /// the activation as bf16, `B t` accumulated with `beta = 1` into `c`.
    #[cfg(feature = "cuda")]
    fn branch_add_f32(
        &self,
        xs: &CudaTensor,
        c: &mut cudarc::driver::CudaSlice<f32>,
        m: usize,
    ) -> Result<()> {
        let Some((a16, b16, rank)) = self.branch_device()? else {
            return Ok(());
        };
        let (k, n) = (self.in_dim, self.out_dim);
        let x16 = xs
            .dev_bf16()?
            .ok_or_else(|| msg("low-rank branch without a device activation"))?;
        let dev = super::device::global_device().ok_or_else(|| msg("no device"))?;
        // SAFETY: fully written by the first GEMM before the second reads it.
        let mut t16 = unsafe { dev.stream.alloc::<half::bf16>((m * rank).max(1)) }
            .map_err(|e| msg(e.to_string()))?;
        super::device::matmul_linear_wt_bf16(&x16, a16, &mut t16, m, k, rank)
            .map_err(|e| msg(e.to_string()))?;
        super::device::matmul_linear_wt_bf16_f32_acc(&t16, b16, c, m, rank, n)
            .map_err(|e| msg(e.to_string()))?;
        Ok(())
    }

    fn out_shape(&self, xs: &CudaTensor) -> Result<(usize, usize, Vec<usize>)> {
        let k = *xs.shape.last().ok_or_else(|| msg("linear on scalar"))?;
        if xs.rank() < 2 || k != self.in_dim {
            return Err(msg(format!(
                "linear input {:?} for weight [{}, {}]",
                xs.shape, self.out_dim, self.in_dim
            )));
        }
        let mut shape = xs.shape.clone();
        *shape.last_mut().unwrap() = self.out_dim();
        Ok((xs.numel() / k, k, shape))
    }

    pub fn forward(&self, xs: &CudaTensor) -> Result<CudaTensor> {
        self.forward_act(xs, false)
    }

    /// The plain device bf16 weight ([`Self::has_bf16_gemm`]), shared.
    #[cfg(feature = "cuda")]
    pub(crate) fn weight_bf16_shared(
        &self,
    ) -> Option<std::sync::Arc<cudarc::driver::CudaSlice<half::bf16>>> {
        // A caller that multiplies by the raw weight would skip the branch.
        self.weight_bf16
            .clone()
            .filter(|_| self.has_bf16_gemm() && self.branch.is_none())
    }

    /// Drop the device bf16 weight (a caller that now holds the weight in
    /// another form, e.g. [`super::nvfp4_linear::Nvfp4Linear`]). The linear
    /// cannot run afterwards.
    #[cfg(feature = "cuda")]
    pub(crate) fn release_weight_bf16(&mut self) {
        self.weight_bf16 = None;
    }

    /// Whether [`Self::gemm_bf16`] can run: the weight is a plain device
    /// bfloat16 matrix (fast mode), not FP8, affine, NVFP4 or row-FP8.
    #[cfg(feature = "cuda")]
    pub fn has_bf16_gemm(&self) -> bool {
        self.weight_bf16.is_some()
            && self.quant.is_none()
            && self.weight_fp8_rows.is_none()
            && self.weight_affine.is_none()
            && self.nvfp4_act.is_none()
    }

    /// The fast path's GEMM alone, for a caller that keeps activations in
    /// bfloat16 between linears: `x16` `[m, in]` bf16 to `[m, out]` bf16 with
    /// the **bias not applied** (the caller fuses it into its next kernel,
    /// reading [`Self::bias`]). The product is the one [`Self::forward`]
    /// computes before its cast back to f32. `None` without
    /// [`Self::has_bf16_gemm`].
    #[cfg(feature = "cuda")]
    pub fn gemm_bf16(
        &self,
        x16: &cudarc::driver::CudaSlice<half::bf16>,
        m: usize,
    ) -> Result<Option<cudarc::driver::CudaSlice<half::bf16>>> {
        let Some(w16) = self.weight_bf16.as_ref().filter(|_| self.has_bf16_gemm()) else {
            return Ok(None);
        };
        let (k, n) = (self.in_dim, self.out_dim());
        if x16.len() != m * k {
            return Err(msg(format!(
                "bf16 gemm input of {} elements for [{m}, {k}]",
                x16.len()
            )));
        }
        let dev = super::device::global_device().ok_or_else(|| msg("no device"))?;
        let mut c16 = unsafe { dev.stream.alloc::<half::bf16>((m * n).max(1)) }
            .map_err(|e| msg(e.to_string()))?;
        super::device::matmul_linear_wt_bf16(x16, w16, &mut c16, m, k, n)
            .map_err(|e| msg(e.to_string()))?;
        self.branch_add_bf16(x16, &mut c16, m)?;
        Ok(Some(c16))
    }

    /// [`Self::gemm_bf16`] for a published NVFP4 weight ([`Self::from_nvfp4`]):
    /// the bf16 `x16 [m, in]` quantized once (the stack's static activation
    /// scale when it has one), bf16 `[m, out]` out, **bias not applied**.
    /// `None` on any other linear.
    #[cfg(feature = "cuda")]
    pub fn gemm_nvfp4_bf16(
        &self,
        x16: &cudarc::driver::CudaSlice<half::bf16>,
        m: usize,
    ) -> Result<Option<cudarc::driver::CudaSlice<half::bf16>>> {
        let Some(w) = self.nvfp4_w.as_deref() else {
            return Ok(None);
        };
        self.refuse_branch("gemm_nvfp4_bf16")?;
        if x16.len() < m * self.in_dim {
            return Err(msg(format!(
                "nvfp4 gemm input of {} elements for [{m}, {}]",
                x16.len(),
                self.in_dim
            )));
        }
        super::evalstats::quant_call("nvfp4_published");
        Ok(Some(w.0.forward_bf16(super::quant::ptr(x16), m)?))
    }

    /// `gelu_tanh(W x + b)` with the bias add and activation in one launch.
    pub fn forward_gelu(&self, xs: &CudaTensor) -> Result<CudaTensor> {
        self.forward_act(xs, true)
    }

    /// Whether this call produces a bf16 activation (`FASTVIDEO_BF16_ACT`,
    /// except in f32 islands).
    fn act16(&self) -> bool {
        super::tensor::bf16_activations() && !self.f32_island
    }

    fn maybe_act_out(&self, out: CudaTensor) -> Result<CudaTensor> {
        if self.act16() {
            out.quantize_bf16()
        } else {
            Ok(out)
        }
    }

    fn forward_act(&self, xs: &CudaTensor, gelu: bool) -> Result<CudaTensor> {
        #[cfg(feature = "cuda")]
        if let Some(w) = self.nvfp4_w.as_deref() {
            return self.forward_nvfp4(w, xs, gelu);
        }
        if self.quant.is_some() {
            return self.forward_quant(xs, gelu);
        }
        if self.nvfp4_act.is_some() {
            super::evalstats::quant_call("nvfp4_w4a4");
        } else if self.weight_fp8_rows.is_some() {
            super::evalstats::quant_call("fp8_rows_weight_only");
        } else if self.weight_affine.is_some() {
            super::evalstats::quant_call("affine_weight_only");
        }
        let owned;
        let act_owned;
        let xs = if let Some(rule) = self.nvfp4_act {
            owned = super::nvfp4::dequant_beforehand(xs, rule)?;
            &owned
        } else if self.act16() {
            // A bf16 activation passes through untouched (no copy).
            act_owned = xs.quantize_bf16()?;
            &act_owned
        } else if self.f32_island && xs.is_bf16() {
            act_owned = xs.to_f32_act()?;
            &act_owned
        } else {
            xs
        };
        let (m, k, out_shape) = self.out_shape(xs)?;
        let n = self.out_dim();
        if let Some(aff) = self.weight_affine.as_deref() {
            let mut c = {
                #[cfg(feature = "cuda")]
                {
                    if aff.is_device() {
                        let x = xs
                            .dev()?
                            .ok_or_else(|| msg("affine linear without a device"))?;
                        CudaTensor::from_dev_result(aff.gemm_device(&x, m)?, out_shape)?
                    } else {
                        CudaTensor::from_vec(aff.gemm_host(&xs.host_cow()?, m)?, out_shape)?
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    CudaTensor::from_vec(aff.gemm_host(&xs.host_cow()?, m)?, out_shape)?
                }
            };
            if let Some(b) = &self.bias {
                let dim = c.rank() - 1;
                c = c.add_bias(b, dim)?;
            }
            let c = if gelu { c.gelu_tanh() } else { c };
            return self.maybe_act_out(c);
        }
        #[cfg(feature = "cuda")]
        let dequantized = match self.weight_fp8_rows.as_deref() {
            Some(Fp8Rows {
                dev: Some((q, scales)),
                cols,
                ..
            }) => Some(std::sync::Arc::new(
                super::ops::fp8_rows_dequant_bf16_device(q, scales, *cols)?,
            )),
            _ => None,
        };
        #[cfg(feature = "cuda")]
        if let Some(w16) = dequantized.as_ref().or(self.weight_bf16.as_ref()) {
            // Borrowed when the activation is already bf16: the GEMM consumes
            // it directly, no f32 -> bf16 cast in front.
            let x16 = xs
                .dev_bf16()?
                .ok_or_else(|| msg("bf16 linear without a device"))?;
            if self.act16() {
                return self.forward_bf16_native(&x16, w16, m, k, n, gelu, out_shape);
            }
            let mut c16 = unsafe {
                super::device::global_device()
                    .ok_or_else(|| msg("no device"))?
                    .stream
                    .alloc::<half::bf16>((m * n).max(1))
            }
            .map_err(|e| msg(e.to_string()))?;
            super::device::matmul_linear_wt_bf16(&x16, w16, &mut c16, m, k, n)
                .map_err(|e| msg(e.to_string()))?;
            self.branch_add_bf16(&x16, &mut c16, m)?;
            drop(x16);
            let bias = match &self.bias {
                Some(b) => Some(b.dev()?.ok_or_else(|| msg("bias"))?),
                None => None,
            };
            let c = super::ops::cast_bf16_f32_bias_act_device(&c16, bias.as_deref(), gelu)?;
            return self.maybe_act_out(CudaTensor::from_dev_result(c, out_shape)?);
        }
        #[cfg(feature = "cuda")]
        if let (Some(x), Some(w)) = (xs.dev()?, self.weight.dev()?) {
            let mut c = super::ops::alloc((m * n).max(1))?;
            super::device::matmul_linear_wt_device(&x, &w, &mut c, m, k, n)
                .map_err(|e| msg(e.to_string()))?;
            self.branch_add_f32(xs, &mut c, m)?;
            match (&self.bias, gelu) {
                (Some(b), true) => {
                    let b = b.dev()?.ok_or_else(|| msg("bias"))?;
                    super::ops::bias_gelu_inplace_device(&mut c, &b)?
                }
                (Some(b), false) => {
                    let b = b.dev()?.ok_or_else(|| msg("bias"))?;
                    super::ops::add_bias_inplace_device(&mut c, &b, 1)?
                }
                (None, true) => c = super::ops::unary_device(&c, super::ops::ElemUnary::GeluTanh)?,
                (None, false) => {}
            }
            return self.maybe_act_out(CudaTensor::from_dev_result(c, out_shape)?);
        }
        let x = xs.host_cow()?;
        let w: std::borrow::Cow<'_, [f32]> = match self.weight_fp8_rows.as_deref() {
            Some(Fp8Rows {
                host: Some((q, scales)),
                cols,
                ..
            }) => std::borrow::Cow::Owned(host::fp8_rows_dequant(q, scales, *cols)),
            Some(_) => {
                return Err(msg(
                    "fp8 linear: device weight but no device tensor to multiply",
                ))
            }
            None => self.weight.host_cow()?,
        };
        let b = self.bias.as_ref().map(|b| b.host_cow()).transpose()?;
        // The plain-Rust twin of the device branch: `B (A x)` added before
        // the bias and the activation, as the device adds it into the GEMM's
        // output.
        let delta = match self.branch_host()? {
            Some(br) => Some(br.delta(&x, m).map_err(msg)?),
            None => None,
        };
        use rayon::prelude::*;
        let mut out = vec![0.0f32; m * n];
        out.par_chunks_mut(n.max(1))
            .enumerate()
            .for_each(|(i, row)| {
                let xi = &x[i * k..(i + 1) * k];
                for (j, o) in row.iter_mut().enumerate() {
                    let wj = &w[j * k..(j + 1) * k];
                    let mut acc = 0.0f32;
                    for t in 0..k {
                        acc += xi[t] * wj[t];
                    }
                    if let Some(d) = &delta {
                        acc += d[i * n + j];
                    }
                    if let Some(b) = &b {
                        acc += b[j];
                    }
                    *o = if gelu { host::gelu_tanh(acc) } else { acc };
                }
            });
        self.maybe_act_out(CudaTensor::from_vec(out, out_shape)?)
    }

    /// bf16 in, bf16 out: the GEMM writes bf16, the bias rides the cuBLASLt
    /// epilogue (one rounding, as torch's addmm), GELU is its own bf16 op.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_bf16_native(
        &self,
        x16: &cudarc::driver::CudaSlice<half::bf16>,
        w16: &cudarc::driver::CudaSlice<half::bf16>,
        m: usize,
        k: usize,
        n: usize,
        gelu: bool,
        out_shape: Vec<usize>,
    ) -> Result<CudaTensor> {
        let dev = super::device::global_device().ok_or_else(|| msg("no device"))?;
        let mut fused_bias = false;
        let mut c16 = None;
        if let Some(b) = &self.bias {
            let b16 = b.dev_bf16()?.ok_or_else(|| msg("bias without a device"))?;
            if let Some(c) = super::quant::linear_bf16_bias(x16, w16, &b16, m, k, n)? {
                c16 = Some(c);
                fused_bias = true;
            }
        }
        let mut c16 = match c16 {
            Some(c) => c,
            None => {
                let mut c = unsafe { dev.stream.alloc::<half::bf16>((m * n).max(1)) }
                    .map_err(|e| msg(e.to_string()))?;
                super::device::matmul_linear_wt_bf16(x16, w16, &mut c, m, k, n)
                    .map_err(|e| msg(e.to_string()))?;
                c
            }
        };
        self.branch_add_bf16(x16, &mut c16, m)?;
        let mut out = CudaTensor::from_device_slice_bf16(c16, out_shape)?;
        if let (Some(b), false) = (&self.bias, fused_bias) {
            // Fallback: bias after the bf16 GEMM output (a second rounding).
            let b16 = b.quantize_bf16()?;
            out = out.add(&b16)?;
        }
        if gelu {
            out = out.gelu_tanh();
        }
        Ok(out)
    }
}

/// `W = W0 + s · B @ A` with `A: [rank, in]`, `B: [out, rank]`. Device path
/// is one GEMM plus add; host path is the same product [`fastvideo_models::ltx2::lora::fuse_into`]
/// uses for load-time [`crate::ltx2::lora::apply_bf16`].
fn fuse_w0_plus_sba(
    w0: &CudaTensor,
    a: &CudaTensor,
    b: &CudaTensor,
    s: f32,
    out: usize,
    inn: usize,
) -> Result<CudaTensor> {
    #[cfg(feature = "cuda")]
    if stats::device_expected() {
        if s == 0.0 {
            return Ok(w0.clone());
        }
        let delta = b.matmul(a)?;
        return CudaTensor::lincomb(&[(1.0, w0), (s, &delta)]);
    }
    let mut w = w0.host_cow()?.into_owned();
    fastvideo_models::ltx2::lora::fuse_into(&mut w, out, inn, &b.host_cow()?, &a.host_cow()?, s)
        .map_err(msg)?;
    CudaTensor::from_vec(w, vec![out, inn])
}

#[cfg(feature = "cuda")]
fn clone_bf16_slice(
    src: &cudarc::driver::CudaSlice<half::bf16>,
) -> Result<cudarc::driver::CudaSlice<half::bf16>> {
    let dev = super::device::global_device().ok_or_else(|| msg("no device"))?;
    let host = dev
        .stream
        .memcpy_dtov(src)
        .map_err(|e| msg(e.to_string()))?;
    stats::record_d2h(host.len());
    let out = dev
        .stream
        .memcpy_stod(&host)
        .map_err(|e| msg(e.to_string()))?;
    stats::record_h2d(host.len() / 2);
    Ok(out)
}

/// A pinned host copy of a device bf16 buffer.
#[cfg(feature = "cuda")]
fn pin_bf16_slice(
    src: &cudarc::driver::CudaSlice<half::bf16>,
) -> Result<cudarc::driver::PinnedHostSlice<half::bf16>> {
    let dev = super::device::global_device().ok_or_else(|| msg("no device"))?;
    let err = |e: cudarc::driver::DriverError| msg(format!("lora base to host: {e}"));
    // Every element is written by the copy before it is read.
    let mut pinned = unsafe { dev.ctx.alloc_pinned::<half::bf16>(src.len()) }.map_err(err)?;
    {
        let host = pinned.as_mut_slice().map_err(err)?;
        dev.stream.memcpy_dtoh(src, host).map_err(err)?;
    }
    dev.stream.synchronize().map_err(err)?;
    stats::record_d2h(src.len() / 2);
    Ok(pinned)
}

/// A device copy of a pinned host bf16 buffer.
#[cfg(feature = "cuda")]
fn upload_pinned_bf16(
    src: &cudarc::driver::PinnedHostSlice<half::bf16>,
) -> Result<cudarc::driver::CudaSlice<half::bf16>> {
    let dev = super::device::global_device().ok_or_else(|| msg("no device"))?;
    let err = |e: cudarc::driver::DriverError| msg(format!("lora base to device: {e}"));
    // Every element is written by the copy before it is read.
    let mut out = unsafe { dev.stream.alloc::<half::bf16>(src.len()) }.map_err(err)?;
    dev.stream.memcpy_htod(src, &mut out).map_err(err)?;
    stats::record_h2d(src.len() / 2);
    Ok(out)
}

#[cfg(feature = "cuda")]
fn fuse_w0_plus_sba_bf16(
    w0: &cudarc::driver::CudaSlice<half::bf16>,
    a: &CudaTensor,
    b: &CudaTensor,
    s: f32,
    out: usize,
    inn: usize,
) -> Result<cudarc::driver::CudaSlice<half::bf16>> {
    let w0_f32 = super::ops::cast_bf16_f32_bias_act_device(w0, None, false)?;
    let w0_t = CudaTensor::from_dev_result(w0_f32, vec![out, inn])?;
    let fused = fuse_w0_plus_sba(&w0_t, a, b, s, out, inn)?;
    let dev = fused
        .dev()?
        .ok_or_else(|| msg("lora fuse: fused weight left the device"))?;
    super::ops::cast_f32_bf16_device(&dev)
}

pub fn silu(xs: &CudaTensor) -> CudaTensor {
    xs.silu()
}

pub fn gelu_tanh(xs: &CudaTensor) -> CudaTensor {
    xs.gelu_tanh()
}

/// Approximate GELU via tanh variant (sufficient for CLIP MLP).
pub fn gelu(xs: &CudaTensor) -> CudaTensor {
    xs.gelu_tanh()
}

pub fn rms_norm(xs: &CudaTensor, weight: &CudaTensor, eps: f32) -> Result<CudaTensor> {
    xs.rms_norm(weight, eps)
}

pub fn layer_norm(
    xs: &CudaTensor,
    eps: f32,
    weight: Option<&CudaTensor>,
    bias: Option<&CudaTensor>,
) -> Result<CudaTensor> {
    xs.layer_norm(eps, weight, bias)
}

pub fn softmax(xs: &CudaTensor, dim: isize) -> Result<CudaTensor> {
    xs.softmax(dim)
}

/// `[cos(t·f_i), sin(t·f_i)]` embedding. Built on host from scalar timesteps
/// (an input boundary, uploaded once per step by the first linear).
pub fn sinusoidal_timesteps(timesteps: &CudaTensor, dim: usize) -> Result<CudaTensor> {
    let half = dim / 2;
    let host = timesteps.host_cow()?;
    let n = host.len();
    let mut out = vec![0.0f32; n * dim];
    for (ti, &t) in host.iter().enumerate() {
        for i in 0..half {
            let freq = (-(10000f32.ln()) * (i as f32) / half as f32).exp();
            let arg = t * freq;
            out[ti * dim + i] = arg.cos();
            out[ti * dim + half + i] = arg.sin();
        }
    }
    CudaTensor::from_vec(out, vec![n, dim])
}

static VSA_CACHE: super::envflag::CachedBool = super::envflag::CachedBool::new();

pub fn vsa_enabled() -> bool {
    VSA_CACHE.get_or_init(|| super::envflag::bool_flag("FASTVIDEO_VSA", false))
}

pub fn conv2d(
    xs: &CudaTensor,
    kernel: &CudaTensor,
    padding: usize,
    stride: usize,
) -> Result<CudaTensor> {
    xs.conv2d(kernel, None, padding, stride)
}

#[cfg(test)]
mod fp8_rows_tests {
    use super::*;
    use crate::rt::weights::WeightMap;

    fn map() -> WeightMap {
        WeightMap::generated(|key, shape| {
            let n: usize = shape.iter().product();
            let seed = key.len() as f32;
            // Rows of very different magnitude: what per-row scales are for.
            (0..n)
                .map(|i| ((i * 37 % 101) as f32 / 101.0 - 0.5) * (1.0 + (i / 7) as f32 * seed))
                .collect()
        })
    }

    /// The forward is a plain matmul with the dequantized weight, exactly; the
    /// dequantized weight is within E4M3's step of the original, per row; and a
    /// dead row neither divides by zero nor produces a NaN.
    #[test]
    fn fp8_rows_is_a_matmul_with_the_dequantized_weight() {
        let (i, o) = (7usize, 5usize);
        let lin = Linear::load_fp8_rows(&map(), "p", i, o, true).unwrap();
        assert!(lin.is_fp8_rows());
        let w = crate::rt::weights::cuda_tensor_shaped(&map(), "p.weight", &[o, i])
            .unwrap()
            .host_cow()
            .unwrap()
            .into_owned();
        let b = crate::rt::weights::cuda_tensor_shaped(&map(), "p.bias", &[o])
            .unwrap()
            .host_cow()
            .unwrap()
            .into_owned();
        let (q, scales) = host::fp8_rows_quantize(&w, o, i);
        let wd = host::fp8_rows_dequant(&q, &scales, i);
        for r in 0..o {
            let amax = w[r * i..(r + 1) * i]
                .iter()
                .fold(0f32, |a, v| a.max(v.abs()));
            for c in 0..i {
                let (orig, deq) = (w[r * i + c], wd[r * i + c]);
                assert!(
                    (orig - deq).abs() <= amax * 0.07 + 1e-6,
                    "row {r} col {c}: {orig} -> {deq}"
                );
            }
        }
        let x: Vec<f32> = (0..3 * i).map(|k| (k as f32 * 0.37).sin()).collect();
        let y = lin
            .forward(&CudaTensor::from_vec(x.clone(), vec![3, i]).unwrap())
            .unwrap();
        let got = y.host_cow().unwrap();
        for t in 0..3 {
            for r in 0..o {
                let want: f32 = (0..i).map(|c| x[t * i + c] * wd[r * i + c]).sum::<f32>() + b[r];
                assert!(
                    (got[t * o + r] - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "token {t} row {r}"
                );
            }
        }
        let (qz, sz) = host::fp8_rows_quantize(&[0.0; 6], 2, 3);
        assert_eq!((qz, sz), (vec![0u8; 6], vec![1.0, 1.0]));
    }

    #[test]
    fn affine_int8_forward_is_dequant_matmul() {
        let (i, o) = (64usize, 8usize);
        let map = WeightMap::generated(move |_, shape| {
            let n: usize = shape.iter().product();
            (0..n)
                .map(|k| ((k as f32 * 0.19).sin()) * (0.4 + (k % 9) as f32 * 0.05))
                .collect()
        });
        let lin = Linear::load_affine(&map, "p", i, o, true, 8).unwrap();
        assert!(lin.is_affine());
        let w = crate::rt::weights::cuda_tensor_shaped(&map, "p.weight", &[o, i])
            .unwrap()
            .host_cow()
            .unwrap()
            .into_owned();
        let b = crate::rt::weights::cuda_tensor_shaped(&map, "p.bias", &[o])
            .unwrap()
            .host_cow()
            .unwrap()
            .into_owned();
        let (q, s, bi) = crate::rt::affine::quantize(&w, o, i, 8).unwrap();
        let wd = crate::rt::affine::dequant(&q, &s, &bi, i, 8).unwrap();
        let x: Vec<f32> = (0..3 * i).map(|k| (k as f32 * 0.37).sin()).collect();
        let y = lin
            .forward(&CudaTensor::from_vec(x.clone(), vec![3, i]).unwrap())
            .unwrap();
        let got = y.host_cow().unwrap();
        for t in 0..3 {
            for r in 0..o {
                let want: f32 = (0..i).map(|c| x[t * i + c] * wd[r * i + c]).sum::<f32>() + b[r];
                assert!(
                    (got[t * o + r] - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "token {t} row {r}"
                );
            }
        }
    }

    #[test]
    fn nvfp4_stays_off_when_the_flag_is_unset() {
        fastvideo_models::nvfp4::with_env(None, || {
            let lin = Linear::load(&map(), "blocks.0.attn1.to_q", 16, 8, true).unwrap();
            assert!(!lin.is_nvfp4());
        });
    }

    #[test]
    fn nvfp4_on_dequants_beforehand_and_matches_reconstructed_gemm() {
        fastvideo_models::nvfp4::with_env(Some("1"), || {
            let (i, o) = (16usize, 8usize);
            let lin = Linear::load(&map(), "blocks.0.attn1.to_q", i, o, true).unwrap();
            assert!(lin.is_nvfp4());
            assert_eq!(lin.weight.shape, vec![o, i]);
            let w = crate::rt::weights::cuda_tensor_shaped(
                &map(),
                "blocks.0.attn1.to_q.weight",
                &[o, i],
            )
            .unwrap()
            .host_cow()
            .unwrap()
            .into_owned();
            let b =
                crate::rt::weights::cuda_tensor_shaped(&map(), "blocks.0.attn1.to_q.bias", &[o])
                    .unwrap()
                    .host_cow()
                    .unwrap()
                    .into_owned();
            let rec_w = fastvideo_models::nvfp4::reconstruct(
                &w,
                o,
                i,
                fastvideo_models::nvfp4::ScaleRule::Static6,
            )
            .unwrap();
            let stored = lin.weight.host_cow().unwrap();
            for (a, b) in rec_w.iter().zip(stored.iter()) {
                assert!((a - b).abs() <= 1e-6, "stored weight {b} vs dequant {a}");
            }
            let x: Vec<f32> = (0..2 * i).map(|k| (k as f32 * 0.37).sin()).collect();
            let rec_x = fastvideo_models::nvfp4::reconstruct(
                &x,
                2,
                i,
                fastvideo_models::nvfp4::ScaleRule::Static6,
            )
            .unwrap();
            let y = lin
                .forward(&CudaTensor::from_vec(x, vec![2, i]).unwrap())
                .unwrap();
            let got = y.host_cow().unwrap();
            for t in 0..2 {
                for r in 0..o {
                    let want: f32 = (0..i)
                        .map(|c| rec_x[t * i + c] * rec_w[r * i + c])
                        .sum::<f32>()
                        + b[r];
                    assert!(
                        (got[t * o + r] - want).abs() <= 1e-4 * want.abs().max(1.0),
                        "token {t} row {r}"
                    );
                }
            }
        });
    }
}

#[cfg(test)]
mod lora_runtime_tests {
    use super::*;

    /// `W0 + 0.8·B@A` from [`Linear::set_lora_strength`] matches the host
    /// [`crate::ltx2::lora::apply_bf16`] product (bf16 round-trip + `fuse_into`).
    #[test]
    fn set_lora_strength_matches_host_apply_bf16() {
        let (out, inn, rank) = (4usize, 3usize, 2usize);
        let w0: Vec<f32> = (0..out * inn).map(|i| (i as f32) * 0.1 + 0.25).collect();
        let a: Vec<f32> = (0..rank * inn).map(|i| (i as f32 + 1.0) * 0.2).collect();
        let b: Vec<f32> = (0..out * rank).map(|i| (i as f32 + 2.0) * 0.3).collect();

        // Same input `apply_bf16` sees after a bf16 checkpoint load.
        let w0_bf: Vec<half::bf16> = w0.iter().copied().map(half::bf16::from_f32).collect();
        let w0_host: Vec<f32> = w0_bf.iter().map(|v| v.to_f32()).collect();
        let mut apply = w0_bf.clone();
        crate::ltx2::lora::apply_bf16_values(&mut apply, &[out, inn], &b, &a, 0.8).unwrap();

        let mut lin = Linear::from_tensors(
            CudaTensor::from_vec(w0_host.clone(), vec![out, inn]).unwrap(),
            None,
        )
        .unwrap();
        lin.attach_lora(
            CudaTensor::from_vec(a, vec![rank, inn]).unwrap(),
            CudaTensor::from_vec(b, vec![out, rank]).unwrap(),
        )
        .unwrap();
        assert!(lin.has_lora());
        assert_eq!(lin.lora_strength(), Some(0.0));
        lin.set_lora_strength(0.8).unwrap();
        assert_eq!(lin.lora_strength(), Some(0.8));
        let got_bf: Vec<half::bf16> = lin
            .weight
            .host_cow()
            .unwrap()
            .iter()
            .map(|&v| half::bf16::from_f32(v))
            .collect();
        assert_eq!(got_bf, apply);

        lin.set_lora_strength(0.0).unwrap();
        let back = lin.weight.host_cow().unwrap();
        for (g, w) in back.iter().zip(&w0_host) {
            assert!((g - w).abs() <= 1e-6, "strength 0 must restore W0");
        }
        lin.set_lora_strength(0.4).unwrap();
        lin.set_lora_strength(0.8).unwrap();
        let again: Vec<half::bf16> = lin
            .weight
            .host_cow()
            .unwrap()
            .iter()
            .map(|&v| half::bf16::from_f32(v))
            .collect();
        assert_eq!(again, apply);
    }
}

#[cfg(test)]
mod bf16_act_tests {
    use super::*;
    use crate::rt::sdpa::{sdpa, Plan};
    use crate::rt::tensor::{with_bf16_act, TensorDType};

    fn psnr_db(actual: &[f32], reference: &[f32]) -> f64 {
        let peak = reference.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        // Same convention as gpucheck: range 2.0 for a [-1, 1] signal; scale with peak.
        let range = f64::from(2.0 * peak.max(1.0));
        let mut mse = 0.0f64;
        for (&a, &r) in actual.iter().zip(reference) {
            let (a, r) = (f64::from(a), f64::from(r));
            mse += (a - r) * (a - r);
        }
        mse /= actual.len() as f64;
        if mse == 0.0 {
            return f64::INFINITY;
        }
        10.0 * ((range * range) / mse).log10()
    }

    fn seeded(n: usize, k: f32) -> Vec<f32> {
        (0..n).map(|i| (i as f32 * k + 0.3).sin()).collect()
    }

    fn lin(out: usize, inn: usize, k: f32, bias: bool) -> Linear {
        Linear::from_tensors(
            CudaTensor::from_vec(seeded(out * inn, k), vec![out, inn]).unwrap(),
            bias.then(|| CudaTensor::from_vec(seeded(out, k + 0.7), vec![out]).unwrap()),
        )
        .unwrap()
    }

    /// Pre-norm residual block: rms → qkv → SDPA → proj → residual → rms → ff → residual.
    fn tiny_dit_block(
        x: &CudaTensor,
        heads: usize,
        w_norm: &CudaTensor,
        qkv: &Linear,
        proj: &Linear,
        ff: &Linear,
    ) -> CudaTensor {
        let dim = *x.shape.last().unwrap();
        let s = x.shape[1];
        let d = dim / heads;
        let n = x.rms_norm(w_norm, 1e-6).unwrap();
        let packed = qkv.forward(&n).unwrap();
        let bhsd = packed
            .reshape(vec![1, s, 3, heads, d])
            .unwrap()
            .permute(&[2, 0, 3, 1, 4])
            .unwrap();
        let q = bhsd.narrow(0, 0, 1).unwrap().squeeze(0).unwrap();
        let k = bhsd.narrow(0, 1, 1).unwrap().squeeze(0).unwrap();
        let v = bhsd.narrow(0, 2, 1).unwrap().squeeze(0).unwrap();
        let a = sdpa(&q, &k, &v, &Plan::dense(None)).unwrap();
        let a = a
            .permute(&[0, 2, 1, 3])
            .unwrap()
            .reshape(vec![1, s, dim])
            .unwrap();
        let a = proj.forward(&a).unwrap();
        let y = x.add(&a).unwrap();
        let n = y.rms_norm(w_norm, 1e-6).unwrap();
        let f = ff.forward(&n).unwrap();
        y.add(&f).unwrap()
    }

    fn block_weights(dim: usize, _heads: usize) -> (CudaTensor, Linear, Linear, Linear) {
        (
            CudaTensor::from_vec(seeded(dim, 0.11), vec![dim]).unwrap(),
            lin(3 * dim, dim, 0.19, true),
            lin(dim, dim, 0.23, true),
            lin(dim, dim, 0.29, true),
        )
    }

    fn run_family(name: &str, dim: usize, heads: usize, seq: usize) -> f64 {
        let x = CudaTensor::from_vec(seeded(seq * dim, 0.41), vec![1, seq, dim]).unwrap();
        let (wn, qkv, proj, ff) = block_weights(dim, heads);
        let f32_y = with_bf16_act(false, || tiny_dit_block(&x, heads, &wn, &qkv, &proj, &ff));
        assert_eq!(f32_y.dtype(), TensorDType::F32);
        // The model's residual stream enters bf16 (torch promotion keeps an
        // f32 + bf16 sum f32).
        let x16 = x.quantize_bf16().unwrap();
        let act_y = with_bf16_act(true, || tiny_dit_block(&x16, heads, &wn, &qkv, &proj, &ff));
        assert_eq!(act_y.dtype(), TensorDType::Bf16);
        let p = psnr_db(&act_y.host_cow().unwrap(), &f32_y.host_cow().unwrap());
        eprintln!("bf16-act {name}: residual-bf16 PSNR {p:.2} dB (host)");
        assert!(p >= 35.0, "{name} bf16-act PSNR {p:.2} dB < 35");
        p
    }

    #[test]
    fn linear_flag_off_is_bit_identical() {
        let lin = lin(8, 6, 0.17, true);
        let x = CudaTensor::from_vec(seeded(2 * 6, 0.5), vec![2, 6]).unwrap();
        let a = with_bf16_act(false, || lin.forward(&x).unwrap());
        let b = lin.forward(&x).unwrap();
        assert_eq!(a.dtype(), TensorDType::F32);
        assert_eq!(&*a.host_cow().unwrap(), &*b.host_cow().unwrap());
    }

    #[test]
    fn linear_bf16_act_psnr_and_dtype() {
        let lin = lin(8, 6, 0.17, true);
        let x = CudaTensor::from_vec(seeded(4 * 6, 0.37), vec![4, 6]).unwrap();
        let f32_y = with_bf16_act(false, || lin.forward(&x).unwrap());
        let bf_y = with_bf16_act(true, || lin.forward(&x).unwrap());
        assert_eq!(bf_y.dtype(), TensorDType::Bf16);
        let p = psnr_db(&bf_y.host_cow().unwrap(), &f32_y.host_cow().unwrap());
        assert!(p >= 35.0, "linear bf16-act PSNR {p:.2} dB < 35");
    }

    #[test]
    fn tiny_h3_ltx_wan_one_block_psnr() {
        let h3 = run_family("h3", 12, 3, 8);
        let ltx = run_family("ltx25", 16, 2, 6);
        let wan = run_family("wan", 16, 2, 5);
        assert!(
            crate::rt::tensor::with_bf16_act(true, crate::rt::tensor::bf16_residual),
            "residual-as-bf16 adopted after ≥ 35 dB (h3 {h3:.2}, ltx {ltx:.2}, wan {wan:.2})"
        );
    }
}

/// Key of the per-row scales a pre-quantized FP8 tree stores beside each
/// linear's E4M3 `weight` (E13).
pub const FP8_ROWS_SCALE_SUFFIX: &str = "weight_scale_rows";

/// `(codes, scales)` of `prefix` when `map` holds it pre-quantized: an
/// `F8_E4M3` `weight` of `[out, in]` plus an F32 `weight_scale_rows` of
/// `[out]`. `None` for a float checkpoint.
fn fp8_rows_prequantized<'a>(
    map: &'a super::weights::WeightMap,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
) -> Result<Option<(&'a [u8], Vec<f32>)>> {
    use fastvideo_loader::LazyDType;
    let Some(lazy) = map.lazy() else {
        return Ok(None);
    };
    let scale_key = super::weights::join_key(prefix, FP8_ROWS_SCALE_SUFFIX);
    if !lazy.contains(&scale_key) {
        return Ok(None);
    }
    let key = super::weights::join_key(prefix, "weight");
    let w = lazy.view(&key).map_err(|e| msg(e.to_string()))?;
    let sc = lazy.view(&scale_key).map_err(|e| msg(e.to_string()))?;
    if *w.dtype != LazyDType::F8E4M3 || w.shape != [out_dim, in_dim] {
        return Err(msg(format!(
            "{key}: pre-quantized weight is {:?} {:?}, expected F8_E4M3 [{out_dim}, {in_dim}]",
            w.dtype, w.shape
        )));
    }
    if *sc.dtype != LazyDType::F32 || sc.shape != [out_dim] {
        return Err(msg(format!(
            "{scale_key}: {:?} {:?}, expected F32 [{out_dim}]",
            sc.dtype, sc.shape
        )));
    }
    let scales = sc
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok(Some((w.bytes, scales)))
}

/// Per-linear FP8 rows `(prefix, codes, scales)` recorded by
/// [`capture_fp8_rows`].
pub type Fp8Capture = Vec<(String, Vec<u8>, Vec<f32>)>;

thread_local! {
    static FP8_CAPTURE: std::cell::RefCell<Option<Fp8Capture>> =
        const { std::cell::RefCell::new(None) };
}

/// Run `f` and return, beside its result, the codes and scales of every
/// [`Linear::load_fp8_rows`] it made on this thread, in load order, read back
/// from wherever they live: what the offline quantizer writes and what its
/// identity check hashes.
pub fn capture_fp8_rows<R>(f: impl FnOnce() -> Result<R>) -> Result<(R, Fp8Capture)> {
    FP8_CAPTURE.with(|c| *c.borrow_mut() = Some(Vec::new()));
    let out = f();
    let captured = FP8_CAPTURE
        .with(|c| c.borrow_mut().take())
        .unwrap_or_default();
    Ok((out?, captured))
}

fn fp8_capture_push(prefix: &str, rows: &Fp8Rows) -> Result<()> {
    if !FP8_CAPTURE.with(|c| c.borrow().is_some()) {
        return Ok(());
    }
    let (codes, scales) = if let Some((c, s)) = &rows.host {
        (c.clone(), s.clone())
    } else {
        #[cfg(feature = "cuda")]
        {
            let (c, s) = rows
                .dev
                .as_ref()
                .ok_or_else(|| msg("fp8 rows: no codes on host or device"))?;
            let dev = super::device::global_device().ok_or_else(|| msg("no device"))?;
            let c = dev.stream.memcpy_dtov(c).map_err(|e| msg(e.to_string()))?;
            let s = dev.stream.memcpy_dtov(s).map_err(|e| msg(e.to_string()))?;
            (c, s)
        }
        #[cfg(not(feature = "cuda"))]
        return Err(msg("fp8 rows: no codes on the host"));
    };
    FP8_CAPTURE.with(|c| {
        if let Some(v) = c.borrow_mut().as_mut() {
            v.push((prefix.to_string(), codes, scales));
        }
    });
    Ok(())
}

/// `half::bf16::from_f32` of every value, across the rayon pool. The rounding
/// is per element, so the result is the sequential one bit for bit.
#[cfg(feature = "cuda")]
fn to_bf16_par(values: &[f32]) -> Vec<half::bf16> {
    use rayon::prelude::*;
    let t = std::time::Instant::now();
    let out = values
        .par_iter()
        .map(|&v| half::bf16::from_f32(v))
        .collect();
    fastvideo_loader::prefetch::add_consumer_time(
        fastvideo_loader::prefetch::ConsumerTime::Convert,
        t.elapsed(),
    );
    out
}

#[cfg(test)]
mod branch_tests {
    use super::*;
    use fastvideo_models::h3::lora::{add_low_rank, LowRankBranch};

    fn ramp(n: usize, seed: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 + seed) * 0.37).sin() * 0.5)
            .collect()
    }

    /// `W x + B (A x)` from the branch equals `(W + s B A) x` from the merge
    /// on the host twin (with the bias and GELU on top), up to the branch's
    /// bf16 roundings; the branch is booked in `held_bytes`.
    #[test]
    fn branch_forward_matches_the_merged_weight_on_the_host() {
        let (out, inn, rank, m, s) = (6usize, 8usize, 2usize, 5usize, 0.8f32);
        let (w, a, b, bias, x) = (
            ramp(out * inn, 1.0),
            ramp(rank * inn, 2.0),
            ramp(out * rank, 3.0),
            ramp(out, 4.0),
            ramp(m * inn, 5.0),
        );
        let lin = |weight: Vec<f32>| {
            Linear::from_tensors(
                CudaTensor::from_vec(weight, vec![out, inn]).unwrap(),
                Some(CudaTensor::from_vec(bias.clone(), vec![out]).unwrap()),
            )
            .unwrap()
        };
        let mut merged = w.clone();
        add_low_rank(&mut merged, out, inn, &b, &a, s).unwrap();
        let base = lin(w.clone());
        let fused = lin(merged);
        let mut branched = lin(w);
        let before = branched.held_bytes();
        branched
            .attach_branch(LowRankBranch::new(&a, &b, out, inn, s).unwrap())
            .unwrap();
        assert!(branched.has_branch());
        assert_eq!(branched.branch_rank(), Some(rank));
        assert_eq!(
            branched.branch_bytes(),
            2 * (rank * inn + out * rank) as u64
        );
        assert_eq!(branched.held_bytes(), before + branched.branch_bytes());
        let xs = CudaTensor::from_vec(x, vec![m, inn]).unwrap();
        for gelu in [false, true] {
            let run = |l: &Linear| {
                let y = if gelu {
                    l.forward_gelu(&xs)
                } else {
                    l.forward(&xs)
                }
                .unwrap();
                y.host_cow().unwrap().into_owned()
            };
            let (y0, y1, y2) = (run(&base), run(&fused), run(&branched));
            let moved = y0
                .iter()
                .zip(&y1)
                .fold(0.0f32, |acc, (p, q)| acc.max((p - q).abs()));
            assert!(moved > 0.05, "the adapter moves the output ({moved})");
            for (g, want) in y2.iter().zip(&y1) {
                assert!(
                    (g - want).abs() <= 2e-2 * moved + 1e-6,
                    "gelu {gelu}: {g} vs {want}"
                );
            }
        }
    }

    /// A linear with a branch refuses what would skip it: a snapshot (the
    /// stored tree has no branch), a second branch, a raw-weight GEMM; the
    /// factors must fit the linear.
    #[test]
    fn a_branch_refuses_paths_and_factors_that_do_not_fit() {
        let (out, inn) = (4usize, 6usize);
        let mut lin = Linear::from_tensors(
            CudaTensor::from_vec(ramp(out * inn, 1.0), vec![out, inn]).unwrap(),
            None,
        )
        .unwrap();
        assert!(lin.snapshot().is_ok());
        let wrong = LowRankBranch::new(
            &ramp(2 * (inn + 1), 2.0),
            &ramp(out * 2, 3.0),
            out,
            inn + 1,
            1.0,
        )
        .unwrap();
        assert!(lin.attach_branch(wrong).is_err());
        assert!(!lin.has_branch());
        let branch =
            LowRankBranch::new(&ramp(2 * inn, 2.0), &ramp(out * 2, 3.0), out, inn, 1.0).unwrap();
        lin.attach_branch(branch.clone()).unwrap();
        assert!(lin.attach_branch(branch).is_err(), "one branch per linear");
        assert!(lin.snapshot().is_err(), "a branch is not stored");
        assert!(!lin.mx_whole());
        #[cfg(feature = "cuda")]
        assert!(lin.weight_bf16_shared().is_none());
    }

    /// The branch over a quantized base: the base's codes are the plain
    /// quantized linear's (the branch never touches the weight), and the
    /// output is the quantized GEMM plus the branch's delta.
    #[test]
    fn a_branch_rides_a_quantized_base_untouched() {
        let (out, inn, rank, m) = (16usize, 64usize, 2usize, 3usize);
        let (w, a, b, x) = (
            ramp(out * inn, 1.0),
            ramp(rank * inn, 2.0),
            ramp(out * rank, 3.0),
            ramp(m * inn, 4.0),
        );
        let section = || {
            vec![super::super::quant::Section {
                rows: out,
                quantized: true,
            }]
        };
        let mut plain = Linear::from_tensors(
            CudaTensor::from_vec(w.clone(), vec![out, inn]).unwrap(),
            None,
        )
        .unwrap();
        plain
            .quantize(super::super::quant::QuantKind::Mxfp8, section())
            .unwrap();
        let mut branched =
            Linear::from_tensors(CudaTensor::from_vec(w, vec![out, inn]).unwrap(), None).unwrap();
        let branch = LowRankBranch::new(&a, &b, out, inn, 1.0).unwrap();
        branched.attach_branch(branch.clone()).unwrap();
        branched
            .quantize(super::super::quant::QuantKind::Mxfp8, section())
            .unwrap();
        assert!(branched.has_branch() && branched.is_fp8_gemm());
        let xs = CudaTensor::from_vec(x.clone(), vec![m, inn]).unwrap();
        let y_plain = plain.forward(&xs).unwrap().host_cow().unwrap().into_owned();
        let y_branch = branched
            .forward(&xs)
            .unwrap()
            .host_cow()
            .unwrap()
            .into_owned();
        let x16: Vec<f32> = x
            .iter()
            .map(|&v| super::super::quant::bf16_round(v))
            .collect();
        let delta = branch.delta(&x16, m).unwrap();
        let moved = delta.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
        assert!(moved > 0.05, "{moved}");
        for ((g, p), d) in y_branch.iter().zip(&y_plain).zip(&delta) {
            // One bf16 rounding of the sum.
            assert!(
                (g - (p + d)).abs() <= 1e-2 * (p + d).abs() + 1e-3,
                "{g} vs {p} + {d}"
            );
        }
    }
}

#[cfg(test)]
mod q4_sim_tests {
    use super::q4_hqq_group64_sim;

    #[test]
    fn q4_hqq_group64_sim_error_is_4bit_scale() {
        // Deterministic pseudo-gaussian weights with outliers.
        let (out_dim, in_dim) = (64usize, 512usize);
        let mut state = 0x1234_5678u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32 / u32::MAX as f32) - 0.5
        };
        let orig: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| {
                let g = next() + next() + next();
                if i % 997 == 0 {
                    g * 0.16
                } else {
                    g * 0.02
                }
            })
            .collect();
        let mut w = orig.clone();
        q4_hqq_group64_sim(&mut w, out_dim, in_dim);
        let num: f64 = w
            .iter()
            .zip(&orig)
            .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
            .sum();
        let den: f64 = orig.iter().map(|b| (*b as f64).powi(2)).sum();
        let rel = (num / den).sqrt();
        assert!(rel > 0.03 && rel < 0.13, "rel L2 {rel}");
        // Every dequantized value sits on a 16-level grid per group:
        // at most 16 distinct values in the first group.
        let mut vals: Vec<u32> = w[..64].iter().map(|v| v.to_bits()).collect();
        vals.sort_unstable();
        vals.dedup();
        assert!(vals.len() <= 16, "{} distinct", vals.len());
    }
}
