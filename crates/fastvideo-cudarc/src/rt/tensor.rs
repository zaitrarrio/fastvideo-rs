//! Owned N-D tensors for the cudarc CUDA Wan backend (`f32` or `bf16` storage).
//!
//! **Storage.** A tensor holds a host buffer, a device buffer, or both:
//! - `data` is valid only while `host_valid`; device results leave it empty, so
//!   cloning or reshaping a device tensor copies nothing on the host.
//! - `device` is always current when present; mutating the host copy through
//!   [`CudaTensor::host_mut`] drops it.
//! - [`CudaTensor::pin_device`] uploads and frees the host copy (weights).
//!
//! **Dispatch.** With a live CUDA device and residency on, every op runs on the
//! device: host-only inputs are uploaded (counted as transfers in
//! [`super::stats`]) and results stay on device until [`CudaTensor::host_cow`]
//! or [`CudaTensor::ensure_host`] reads them. Without a device the same ops run
//! the plain-Rust twins in [`super::ops::host`], which are the CPU reference.
//! A host computation with a device live is a recorded fallback.

use std::borrow::Cow;
use std::cell::Cell;

use thiserror::Error;

use super::ops::{host, BcastOp};
use super::stats;

/// Logical storage dtype. Host buffers stay `f32` (the oracle); `Bf16` means
/// values have been rounded through [`half::bf16`] and, on device, may live
/// as a `CudaSlice<bf16>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorDType {
    F32,
    Bf16,
}

thread_local! {
    static BF16_ACT_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// `FASTVIDEO_BF16_ACT` as set in the environment; `None` when unset.
static BF16_ACT_ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();

/// Set by pipelines whose bf16 path is validated on a GPU (H3, LTX-2).
static BF16_ACT_PIPELINE_DEFAULT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Make bf16 activations the default for this process when
/// `FASTVIDEO_BF16_ACT` is unset. Called by the H3 and LTX-2 pipelines, the
/// ones measured end to end with it; other models keep f32 until they are.
pub fn default_bf16_activations() {
    BF16_ACT_PIPELINE_DEFAULT.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// bf16 activations, as the reference runs them (`FASTVIDEO_BF16_ACT`).
///
/// Unset, this is on for the H3 and LTX-2 pipelines (see
/// [`default_bf16_activations`]) whenever ops run on a live device, and off on
/// CPU runs, so the host oracle and host tests keep the f32 path.
/// `FASTVIDEO_BF16_ACT=0` restores f32 activations; `=1` forces bf16 for every
/// model. The unset default is not cached: it depends on whether a device is
/// live yet. Independent of [`super::bf16_gemm::bf16_enabled`]
/// (`FASTVIDEO_BF16` still selects the cuBLAS compute type).
pub fn bf16_activations() -> bool {
    if let Some(v) = BF16_ACT_OVERRIDE.with(|c| c.get()) {
        return v;
    }
    let env = BF16_ACT_ENV.get_or_init(|| {
        fastvideo_models::techniques::settings::var("FASTVIDEO_BF16_ACT")
            .map(|_| super::envflag::bool_flag("FASTVIDEO_BF16_ACT", true))
    });
    match env {
        Some(v) => *v,
        None => {
            BF16_ACT_PIPELINE_DEFAULT.load(std::sync::atomic::Ordering::Relaxed)
                && stats::device_expected()
        }
    }
}

/// Residual stream follows activations: host one-block PSNR vs f32 was
/// H3 57.46 / LTX-2.5 51.64 / Wan 51.12 dB (≥ 35 dB gate).
pub fn bf16_residual() -> bool {
    bf16_activations()
}

/// Run `f` with [`bf16_activations`] forced on or off (test / host-oracle).
pub fn with_bf16_act<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = BF16_ACT_OVERRIDE.with(|c| c.replace(Some(on)));
    let out = f();
    BF16_ACT_OVERRIDE.with(|c| c.set(prev));
    out
}

#[derive(Debug, Error)]
pub enum TensorError {
    #[error("{0}")]
    Message(String),
}

pub type Result<T> = std::result::Result<T, TensorError>;

fn msg(s: impl Into<String>) -> TensorError {
    TensorError::Message(s.into())
}

/// Identity of a tensor's device buffer, for caches of values derived from
/// it (a quantized activation). Weak: it keeps no memory alive, and while it
/// exists the buffer cannot be mutated in place (`Arc::get_mut` fails) nor
/// its allocation identity be reused, so a live match means the same values.
#[cfg(feature = "cuda")]
#[derive(Clone)]
pub(crate) enum ActKey {
    F32(std::sync::Weak<cudarc::driver::CudaSlice<f32>>),
    Bf16(std::sync::Weak<cudarc::driver::CudaSlice<half::bf16>>),
}

#[cfg(feature = "cuda")]
impl ActKey {
    /// Same, still-live buffer.
    pub(crate) fn matches(&self, other: &ActKey) -> bool {
        match (self, other) {
            (Self::F32(a), Self::F32(b)) => a.ptr_eq(b) && a.strong_count() > 0,
            (Self::Bf16(a), Self::Bf16(b)) => a.ptr_eq(b) && a.strong_count() > 0,
            _ => false,
        }
    }
}

/// `(big, small, op, inner, period, out_shape)` of a broadcast binary op.
#[cfg(feature = "cuda")]
type BcastPlan<'a> = (
    &'a CudaTensor,
    &'a CudaTensor,
    BcastOp,
    usize,
    usize,
    Vec<usize>,
);

/// A tensor's device storage in its own dtype (see [`CudaTensor::dev_any`]).
#[cfg(feature = "cuda")]
pub(crate) enum DevAny<'a> {
    F32(DevRef<'a>),
    Bf16(std::sync::Arc<cudarc::driver::CudaSlice<half::bf16>>),
}

/// Shareable device buffer (cudarc `CudaSlice<f32>`).
#[cfg(feature = "cuda")]
#[derive(Clone)]
pub struct DeviceBuffer {
    pub(crate) slice: std::sync::Arc<cudarc::driver::CudaSlice<f32>>,
}

/// Shareable device buffer for bf16 activations.
#[cfg(feature = "cuda")]
#[derive(Clone)]
pub struct DeviceBufferBf16 {
    pub(crate) slice: std::sync::Arc<cudarc::driver::CudaSlice<half::bf16>>,
}

#[cfg(feature = "cuda")]
impl std::fmt::Debug for DeviceBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceBuffer")
            .field("len", &self.slice.len())
            .finish()
    }
}

#[cfg(feature = "cuda")]
impl std::fmt::Debug for DeviceBufferBf16 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceBufferBf16")
            .field("len", &self.slice.len())
            .finish()
    }
}

/// A device view of a tensor for one op: borrowed when the tensor lives on
/// the device, or a temporary upload of a host-only tensor.
#[cfg(feature = "cuda")]
pub(crate) enum DevRef<'a> {
    Borrowed(&'a cudarc::driver::CudaSlice<f32>),
    Owned(cudarc::driver::CudaSlice<f32>),
}

#[cfg(feature = "cuda")]
impl std::ops::Deref for DevRef<'_> {
    type Target = cudarc::driver::CudaSlice<f32>;
    fn deref(&self) -> &Self::Target {
        match self {
            DevRef::Borrowed(s) => s,
            DevRef::Owned(s) => s,
        }
    }
}

/// The conditioning of one in-place LTX latent step
/// ([`CudaTensor::euler_step_inplace`]): the conditioned token-row runs and
/// their clean latents concatenated in segment order (`[1, rows, width]`),
/// built once per denoise stage so a step allocates nothing. The device
/// segment table is uploaded on first use and kept.
pub struct LtxStepConditioning {
    segments: Vec<super::ops::LtxCondSegment>,
    clean: CudaTensor,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    table: std::sync::Mutex<Option<CudaTensor>>,
}

impl std::fmt::Debug for LtxStepConditioning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LtxStepConditioning")
            .field("segments", &self.segments)
            .field("clean_shape", &self.clean.shape)
            .finish()
    }
}

impl LtxStepConditioning {
    /// `segments` sorted and disjoint, each segment's `clean_row` its first
    /// row in `clean` (the segments' clean latents concatenated in order).
    pub fn new(segments: Vec<super::ops::LtxCondSegment>, clean: CudaTensor) -> Result<Self> {
        let mut at = 0usize;
        let mut clean_at = 0usize;
        for s in &segments {
            if s.start < at || s.len == 0 || s.clean_row != clean_at {
                return Err(msg(format!(
                    "ltx step conditioning segment {s:?} out of order"
                )));
            }
            if s.start >= (1 << 24) || s.len >= (1 << 24) || s.clean_row >= (1 << 24) {
                return Err(msg(format!(
                    "ltx step conditioning segment {s:?} past the f32 table's exact range"
                )));
            }
            at = s.start + s.len;
            clean_at += s.len;
        }
        if clean.shape.len() != 3 || clean.shape[0] != 1 || clean.shape[1] != clean_at {
            return Err(msg(format!(
                "ltx step conditioning clean {:?} for {clean_at} segment rows",
                clean.shape
            )));
        }
        Ok(Self {
            segments,
            clean,
            table: std::sync::Mutex::new(None),
        })
    }

    pub fn segments(&self) -> &[super::ops::LtxCondSegment] {
        &self.segments
    }

    pub fn clean(&self) -> &CudaTensor {
        &self.clean
    }

    /// The device segment table, uploaded once (a clone shares the buffer).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fn table(&self) -> Result<CudaTensor> {
        let mut slot = self.table.lock().expect("ltx step table");
        if let Some(t) = slot.as_ref() {
            // Uploaded once; a table built before a device was expected
            // uploads on the first device step and stays resident.
            let mut t = t.clone();
            t.ensure_device()?;
            *slot = Some(t.clone());
            return Ok(t);
        }
        let flat: Vec<f32> = self
            .segments
            .iter()
            .flat_map(|s| [s.start as f32, s.len as f32, s.mask, s.clean_row as f32])
            .collect();
        let t = CudaTensor::from_vec(flat, vec![self.segments.len() * 4])?.to_device()?;
        *slot = Some(t.clone());
        Ok(t)
    }
}

#[derive(Debug)]
pub struct CudaTensor {
    /// Host copy; valid only while `host_valid` (empty for device results).
    /// Always f32: the oracle. `dtype == Bf16` means these values have been
    /// rounded through [`half::bf16`].
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
    pub dtype: TensorDType,
    #[cfg(feature = "cuda")]
    device: Option<DeviceBuffer>,
    #[cfg(feature = "cuda")]
    device_bf16: Option<DeviceBufferBf16>,
    #[cfg(feature = "cuda")]
    host_valid: bool,
}

impl Clone for CudaTensor {
    fn clone(&self) -> Self {
        #[cfg(feature = "cuda")]
        {
            if let Some(dev) = &self.device_bf16 {
                return Self::device_only_bf16(dev.clone(), self.shape.clone());
            }
            if let Some(dev) = &self.device {
                let mut t = Self::device_only(dev.clone(), self.shape.clone());
                t.dtype = self.dtype;
                return t;
            }
        }
        Self::host_only_dtype(self.data.clone(), self.shape.clone(), self.dtype)
    }
}

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

/// Broadcast `small` against `big` when `small`'s non-singleton dims form one
/// contiguous block matching `big`: then `small[(i / inner) % period]` pairs
/// with `big[i]`. Returns `(inner, period)`.
fn repeat_plan(big: &[usize], small: &[usize]) -> Option<(usize, usize)> {
    if small.len() > big.len() {
        return None;
    }
    let pad = big.len() - small.len();
    let padded: Vec<usize> = std::iter::repeat_n(1, pad)
        .chain(small.iter().copied())
        .collect();
    let non_one: Vec<usize> = (0..padded.len()).filter(|&i| padded[i] != 1).collect();
    let (lo, hi) = match (non_one.first(), non_one.last()) {
        (Some(&lo), Some(&hi)) => (lo, hi + 1),
        _ => return Some((1, 1)),
    };
    if (lo..hi).any(|i| padded[i] != big[i]) {
        return None;
    }
    Some((numel(&big[hi..]), numel(&big[lo..hi])))
}

fn broadcast_shapes(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![1; rank];
    for (i, o) in out.iter_mut().enumerate() {
        let da = if i < rank - a.len() {
            1
        } else {
            a[i - (rank - a.len())]
        };
        let db = if i < rank - b.len() {
            1
        } else {
            b[i - (rank - b.len())]
        };
        if da == db || da == 1 || db == 1 {
            *o = da.max(db);
        } else {
            return Err(msg(format!("broadcast {a:?} vs {b:?}")));
        }
    }
    Ok(out)
}

impl CudaTensor {
    pub fn new(data: Vec<f32>, shape: Vec<usize>) -> Result<Self> {
        if data.len() != numel(&shape) {
            return Err(msg(format!("data len {} != shape {:?}", data.len(), shape)));
        }
        Ok(Self::host_only(data, shape))
    }

    pub fn zeros(shape: &[usize]) -> Self {
        Self::host_only(vec![0.0; numel(shape)], shape.to_vec())
    }

    pub fn ones(shape: &[usize]) -> Self {
        Self::host_only(vec![1.0; numel(shape)], shape.to_vec())
    }

    pub fn from_vec(data: Vec<f32>, shape: Vec<usize>) -> Result<Self> {
        Self::new(data, shape)
    }

    pub fn from_slice(data: &[f32], shape: &[usize]) -> Result<Self> {
        Self::new(data.to_vec(), shape.to_vec())
    }

    pub(crate) fn host_only(data: Vec<f32>, shape: Vec<usize>) -> Self {
        Self::host_only_dtype(data, shape, TensorDType::F32)
    }

    pub(crate) fn host_only_dtype(data: Vec<f32>, shape: Vec<usize>, dtype: TensorDType) -> Self {
        Self {
            data,
            shape,
            dtype,
            #[cfg(feature = "cuda")]
            device: None,
            #[cfg(feature = "cuda")]
            device_bf16: None,
            #[cfg(feature = "cuda")]
            host_valid: true,
        }
    }

    #[cfg(feature = "cuda")]
    fn device_only(device: DeviceBuffer, shape: Vec<usize>) -> Self {
        Self {
            data: Vec::new(),
            shape,
            dtype: TensorDType::F32,
            device: Some(device),
            device_bf16: None,
            host_valid: false,
        }
    }

    #[cfg(feature = "cuda")]
    fn device_only_bf16(device: DeviceBufferBf16, shape: Vec<usize>) -> Self {
        Self {
            data: Vec::new(),
            shape,
            dtype: TensorDType::Bf16,
            device: None,
            device_bf16: Some(device),
            host_valid: false,
        }
    }

    /// Wrap a device buffer (no host copy).
    #[cfg(feature = "cuda")]
    pub fn from_device_slice(
        slice: cudarc::driver::CudaSlice<f32>,
        shape: Vec<usize>,
    ) -> Result<Self> {
        if slice.len() != numel(&shape) {
            return Err(msg(format!(
                "device len {} != shape {:?}",
                slice.len(),
                shape
            )));
        }
        Ok(Self::device_only(
            DeviceBuffer {
                slice: std::sync::Arc::new(slice),
            },
            shape,
        ))
    }

    /// Wrap a bf16 device buffer (no host copy).
    #[cfg(feature = "cuda")]
    pub fn from_device_slice_bf16(
        slice: cudarc::driver::CudaSlice<half::bf16>,
        shape: Vec<usize>,
    ) -> Result<Self> {
        if slice.len() != numel(&shape) {
            return Err(msg(format!(
                "device bf16 len {} != shape {:?}",
                slice.len(),
                shape
            )));
        }
        Ok(Self::device_only_bf16(
            DeviceBufferBf16 {
                slice: std::sync::Arc::new(slice),
            },
            shape,
        ))
    }

    /// An identity of this tensor's device storage, shared by its clones
    /// (the buffer is reference counted), so a holder of a clone keeps the
    /// identity from being reused. `None` for host-only tensors, whose
    /// clones copy.
    pub fn storage_id(&self) -> Option<usize> {
        #[cfg(feature = "cuda")]
        {
            if let Some(d) = &self.device {
                return Some(std::sync::Arc::as_ptr(&d.slice) as usize);
            }
            if let Some(d) = &self.device_bf16 {
                return Some(std::sync::Arc::as_ptr(&d.slice) as usize);
            }
        }
        None
    }

    #[cfg(feature = "cuda")]
    pub fn device_slice(&self) -> Option<&cudarc::driver::CudaSlice<f32>> {
        self.device.as_ref().map(|b| b.slice.as_ref())
    }

    #[cfg(feature = "cuda")]
    pub fn device_slice_bf16(&self) -> Option<&cudarc::driver::CudaSlice<half::bf16>> {
        self.device_bf16.as_ref().map(|b| b.slice.as_ref())
    }

    #[cfg(feature = "cuda")]
    pub fn is_device_fresh(&self) -> bool {
        self.device.is_some() || self.device_bf16.is_some()
    }

    /// Round each host value through [`half::bf16`] and tag the tensor `Bf16`.
    /// Device path stores a real `CudaSlice<bf16>`.
    pub fn quantize_bf16(&self) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if self.device_bf16.is_some() && self.dtype == TensorDType::Bf16 {
            return Ok(self.clone());
        }
        #[cfg(feature = "cuda")]
        if let Some(src) = self.dev()? {
            let y16 = super::ops::cast_f32_bf16_device(&src)?;
            return Self::from_device_slice_bf16(y16, self.shape.clone());
        }
        Ok(Self::host_only_dtype(
            host::quantize_bf16(&self.host_cow()?),
            self.shape.clone(),
            TensorDType::Bf16,
        ))
    }

    /// Widen to an `F32` tensor (host oracle already stores f32).
    pub fn to_f32_act(&self) -> Result<Self> {
        if self.dtype == TensorDType::F32 {
            #[cfg(feature = "cuda")]
            if self.device_bf16.is_none() {
                return Ok(self.clone());
            }
            #[cfg(not(feature = "cuda"))]
            {
                return Ok(self.clone());
            }
        }
        #[cfg(feature = "cuda")]
        if let Some(b) = &self.device_bf16 {
            let y = super::ops::cast_bf16_f32_device(b.slice.as_ref())?;
            return Self::from_dev_result(y, self.shape.clone());
        }
        Ok(Self::host_only(
            self.host_cow()?.into_owned(),
            self.shape.clone(),
        ))
    }

    pub fn dtype(&self) -> TensorDType {
        self.dtype
    }

    fn has_host(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.host_valid
        }
        #[cfg(not(feature = "cuda"))]
        {
            true
        }
    }

    /// Host values, downloading (without caching) when the tensor lives on device.
    /// Always f32: a bf16 device buffer is widened (the host oracle).
    pub fn host_cow(&self) -> Result<Cow<'_, [f32]>> {
        #[cfg(feature = "cuda")]
        if !self.host_valid {
            let dev = super::device::global_device()
                .ok_or_else(|| msg("host_cow: device tensor but no global CUDA device"))?;
            if let Some(buf) = &self.device_bf16 {
                let v16 = dev
                    .stream
                    .memcpy_dtov(buf.slice.as_ref())
                    .map_err(|e| msg(e.to_string()))?;
                stats::record_d2h(v16.len());
                let v: Vec<f32> = v16.iter().map(|x| x.to_f32()).collect();
                return Ok(Cow::Owned(v));
            }
            let buf = self
                .device
                .as_ref()
                .ok_or_else(|| msg("tensor has neither host nor device data"))?;
            let v = dev
                .stream
                .memcpy_dtov(buf.slice.as_ref())
                .map_err(|e| msg(e.to_string()))?;
            stats::record_d2h(v.len());
            return Ok(Cow::Owned(v));
        }
        Ok(Cow::Borrowed(self.data.as_slice()))
    }

    /// Make `data` valid (download once); the device copy stays current.
    pub fn ensure_host(&mut self) -> Result<()> {
        if !self.has_host() {
            self.data = self.host_cow()?.into_owned();
            #[cfg(feature = "cuda")]
            {
                self.host_valid = true;
            }
        }
        Ok(())
    }

    pub fn to_host(&mut self) -> Result<()> {
        self.ensure_host()
    }

    /// Mutable host values; invalidates the device copy.
    pub fn host_mut(&mut self) -> Result<&mut Vec<f32>> {
        self.ensure_host()?;
        #[cfg(feature = "cuda")]
        {
            self.device = None;
            self.device_bf16 = None;
        }
        Ok(&mut self.data)
    }

    /// Upload when a device is expected and the tensor is host-only.
    pub fn ensure_device(&mut self) -> Result<()> {
        #[cfg(feature = "cuda")]
        if self.device.is_none() && self.device_bf16.is_none() && stats::device_expected() {
            let dev = super::device::global_device().ok_or_else(|| msg("no global CUDA device"))?;
            if self.dtype == TensorDType::Bf16 {
                let host: Vec<half::bf16> =
                    self.data.iter().map(|&v| half::bf16::from_f32(v)).collect();
                let slice = dev
                    .stream
                    .memcpy_stod(&host)
                    .map_err(|e| msg(e.to_string()))?;
                stats::record_h2d(host.len() / 2);
                self.device_bf16 = Some(DeviceBufferBf16 {
                    slice: std::sync::Arc::new(slice),
                });
            } else {
                let slice = dev
                    .stream
                    .memcpy_stod(&self.data)
                    .map_err(|e| msg(e.to_string()))?;
                stats::record_h2d(self.data.len());
                self.device = Some(DeviceBuffer {
                    slice: std::sync::Arc::new(slice),
                });
            }
        }
        Ok(())
    }

    /// Owned [`Self::ensure_device`].
    pub fn to_device(mut self) -> Result<Self> {
        self.ensure_device()?;
        Ok(self)
    }

    /// Keep this tensor on the device only (weights): upload, then free the
    /// host copy. A no-op on CPU runs.
    pub fn pin_device(&mut self) -> Result<()> {
        self.ensure_device()?;
        #[cfg(feature = "cuda")]
        if self.device.is_some() || self.device_bf16.is_some() {
            self.data = Vec::new();
            self.host_valid = false;
        }
        Ok(())
    }

    /// Device buffer for an op, uploading a host-only tensor temporarily.
    /// `None` when ops should run on host.
    #[cfg(feature = "cuda")]
    pub(crate) fn dev(&self) -> Result<Option<DevRef<'_>>> {
        if let Some(buf) = &self.device {
            return Ok(Some(DevRef::Borrowed(buf.slice.as_ref())));
        }
        if let Some(buf) = &self.device_bf16 {
            let y = super::ops::cast_bf16_f32_device(buf.slice.as_ref())?;
            return Ok(Some(DevRef::Owned(y)));
        }
        if !stats::device_expected() {
            return Ok(None);
        }
        let dev = super::device::global_device().ok_or_else(|| msg("no global CUDA device"))?;
        let slice = dev
            .stream
            .memcpy_stod(&self.data)
            .map_err(|e| msg(e.to_string()))?;
        stats::record_h2d(self.data.len());
        Ok(Some(DevRef::Owned(slice)))
    }

    /// Device storage as it is: a bf16 buffer stays bf16 (no widening copy),
    /// an f32 buffer (or a temporary upload of a host tensor) stays f32.
    #[cfg(feature = "cuda")]
    pub(crate) fn dev_any(&self) -> Result<Option<DevAny<'_>>> {
        if let Some(buf) = &self.device_bf16 {
            return Ok(Some(DevAny::Bf16(buf.slice.clone())));
        }
        Ok(self.dev()?.map(DevAny::F32))
    }

    /// Whether this tensor's values are bf16 (device bf16 storage or a
    /// bf16-tagged host copy).
    pub fn is_bf16(&self) -> bool {
        self.dtype == TensorDType::Bf16
    }

    /// With `FASTVIDEO_BF16_ACT`, an op on a bf16 activation yields bf16:
    /// round a result that came back f32 (host path or f32 kernel).
    pub(crate) fn keep_dtype(&self, out: CudaTensor) -> Result<CudaTensor> {
        if bf16_activations() && self.is_bf16() && !out.is_bf16() {
            out.quantize_bf16()
        } else {
            Ok(out)
        }
    }

    /// Whether ops on this tensor take the bf16-native device kernels.
    #[cfg(feature = "cuda")]
    pub(crate) fn act16_device(&self) -> bool {
        bf16_activations()
            && (self.device_bf16.is_some() || (self.is_bf16() && stats::device_expected()))
    }

    /// [`ActKey`] of the buffer [`Self::dev_bf16`] reads (`None` host-only).
    #[cfg(feature = "cuda")]
    pub(crate) fn act_key(&self) -> Option<ActKey> {
        if let Some(b) = &self.device_bf16 {
            return Some(ActKey::Bf16(std::sync::Arc::downgrade(&b.slice)));
        }
        self.device
            .as_ref()
            .map(|b| ActKey::F32(std::sync::Arc::downgrade(&b.slice)))
    }

    /// Device bf16 view: borrowed when stored as bf16, else a temporary cast.
    #[cfg(feature = "cuda")]
    pub(crate) fn dev_bf16(
        &self,
    ) -> Result<Option<std::sync::Arc<cudarc::driver::CudaSlice<half::bf16>>>> {
        if let Some(buf) = &self.device_bf16 {
            return Ok(Some(buf.slice.clone()));
        }
        if let Some(src) = self.dev()? {
            return Ok(Some(std::sync::Arc::new(super::ops::cast_f32_bf16_device(
                &src,
            )?)));
        }
        Ok(None)
    }

    /// Wrap an op result: device buffer, or host data.
    #[cfg(feature = "cuda")]
    pub(crate) fn from_dev_result(
        slice: cudarc::driver::CudaSlice<f32>,
        shape: Vec<usize>,
    ) -> Result<Self> {
        Self::from_device_slice(slice, shape)
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub fn numel(&self) -> usize {
        numel(&self.shape)
    }

    /// Bytes of the storage this tensor holds: 2 per element as a bf16
    /// device buffer, 4 otherwise (host f32 or device f32).
    pub fn stored_bytes(&self) -> u64 {
        #[cfg(feature = "cuda")]
        if self.device_bf16.is_some() {
            return self.numel() as u64 * 2;
        }
        self.numel() as u64 * 4
    }

    pub fn dim(&self, axis: usize) -> Result<usize> {
        self.shape
            .get(axis)
            .copied()
            .ok_or_else(|| msg(format!("axis {axis} out of range {:?}", self.shape)))
    }

    fn axis(&self, axis: isize) -> Result<usize> {
        let rank = self.rank() as isize;
        let a = if axis < 0 { rank + axis } else { axis };
        if a < 0 || a >= rank {
            Err(msg(format!(
                "axis {axis} invalid for shape {:?}",
                self.shape
            )))
        } else {
            Ok(a as usize)
        }
    }

    /// Same storage, new shape (no copy).
    fn with_shape(&self, shape: Vec<usize>) -> Self {
        let mut t = self.clone();
        t.shape = shape;
        t
    }

    pub fn reshape(&self, shape: Vec<usize>) -> Result<CudaTensor> {
        if numel(&shape) != self.numel() {
            return Err(msg(format!("reshape {:?} -> {:?}", self.shape, shape)));
        }
        Ok(self.with_shape(shape))
    }

    pub fn reshape_owned(mut self, shape: Vec<usize>) -> Result<CudaTensor> {
        if numel(&shape) != self.numel() {
            return Err(msg(format!("reshape {:?} -> {:?}", self.shape, shape)));
        }
        self.shape = shape;
        Ok(self)
    }

    pub fn squeeze(&self, dim: usize) -> Result<CudaTensor> {
        if self.dim(dim)? != 1 {
            return Err(msg(format!(
                "squeeze expected size 1 at {dim}, got {:?}",
                self.shape
            )));
        }
        let mut shape = self.shape.clone();
        shape.remove(dim);
        Ok(self.with_shape(shape))
    }

    pub fn unsqueeze(&self, dim: usize) -> Result<CudaTensor> {
        if dim > self.rank() {
            return Err(msg("unsqueeze out of range"));
        }
        let mut shape = self.shape.clone();
        shape.insert(dim, 1);
        Ok(self.with_shape(shape))
    }

    pub fn flatten_from(&self, dim: usize) -> Result<CudaTensor> {
        let mut shape = self.shape[..dim].to_vec();
        shape.push(numel(&self.shape[dim..]));
        self.reshape(shape)
    }

    pub fn permute(&self, dims: &[usize]) -> Result<CudaTensor> {
        let rank = self.rank();
        let mut seen = vec![false; rank];
        if dims.len() != rank
            || dims
                .iter()
                .any(|&d| d >= rank || std::mem::replace(&mut seen[d], true))
        {
            return Err(msg(format!(
                "invalid permute {dims:?} for {:?}",
                self.shape
            )));
        }
        let out_shape: Vec<usize> = dims.iter().map(|&d| self.shape[d]).collect();
        if dims.iter().enumerate().all(|(i, &d)| i == d) {
            return Ok(self.clone());
        }
        // Moving only singleton axes is a reshape.
        let non_one: Vec<usize> = dims
            .iter()
            .copied()
            .filter(|&d| self.shape[d] != 1)
            .collect();
        if non_one.windows(2).all(|w| w[0] < w[1]) {
            return Ok(self.with_shape(out_shape));
        }
        // Any rank: the device paths plan the permute as rank-≤6 gathers
        // (see `ops::permute_plan`); rank 7 patchify folds collapse to one.
        #[cfg(feature = "cuda")]
        if self.device_bf16.is_some() {
            if let Some(t) = super::act16::permute(self, dims, out_shape.clone())? {
                return Ok(t);
            }
        }
        #[cfg(feature = "cuda")]
        {
            if let Some(src) = self.dev()? {
                let out = super::ops::gather_nd_device(&src, &self.shape, dims)?;
                return self.keep_dtype(Self::from_dev_result(out, out_shape)?);
            }
        }
        stats::host_fallback("permute", format_args!("{:?} {dims:?}", self.shape))?;
        Ok(Self::host_only_dtype(
            host::permute(&self.host_cow()?, &self.shape, dims),
            out_shape,
            self.dtype,
        ))
    }

    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<CudaTensor> {
        let mut dims: Vec<usize> = (0..self.rank()).collect();
        dims.swap(dim0, dim1);
        self.permute(&dims)
    }

    /// Block geometry for copies along `dim`: `(outer, inner)`.
    fn blocks(&self, dim: usize) -> (usize, usize) {
        (numel(&self.shape[..dim]), numel(&self.shape[dim + 1..]))
    }

    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Result<CudaTensor> {
        let d = self.dim(dim)?;
        if start + len > d {
            return Err(msg(format!(
                "narrow dim={dim} start={start} len={len} of {:?}",
                self.shape
            )));
        }
        if start == 0 && len == d {
            return Ok(self.clone());
        }
        let mut out_shape = self.shape.clone();
        out_shape[dim] = len;
        let (outer, inner) = self.blocks(dim);
        // A bf16 buffer is copied as bf16: never widened through f32.
        #[cfg(feature = "cuda")]
        if self.device_bf16.is_some() {
            if let Some(x) = super::act16::operand(self)? {
                let mut out = super::act16::OutBuf::new(numel(&out_shape), true)?;
                super::act16::block_copy_into(
                    &x,
                    &mut out,
                    outer,
                    len * inner,
                    d * inner,
                    len * inner,
                    start * inner,
                    0,
                )?;
                return out.into_tensor(out_shape);
            }
        }
        #[cfg(feature = "cuda")]
        if let Some(src) = self.dev()? {
            let mut out = super::ops::alloc(numel(&out_shape).max(1))?;
            super::ops::block_copy_device(
                &src,
                &mut out,
                outer,
                len * inner,
                d * inner,
                len * inner,
                start * inner,
                0,
            )?;
            return Self::from_dev_result(out, out_shape);
        }
        stats::host_fallback("narrow", format_args!("{:?} dim={dim}", self.shape))?;
        let src = self.host_cow()?;
        let mut out = Vec::with_capacity(numel(&out_shape));
        for o in 0..outer {
            let base = o * d * inner + start * inner;
            out.extend_from_slice(&src[base..base + len * inner]);
        }
        Ok(Self::host_only_dtype(out, out_shape, self.dtype))
    }

    pub fn chunk(&self, chunks: usize, dim: usize) -> Result<Vec<CudaTensor>> {
        let d = self.dim(dim)?;
        if chunks == 0 || d % chunks != 0 {
            return Err(msg("chunk size not divisible"));
        }
        let size = d / chunks;
        (0..chunks)
            .map(|i| self.narrow(dim, i * size, size))
            .collect()
    }

    pub fn cat(tensors: &[&CudaTensor], dim: usize) -> Result<CudaTensor> {
        let first = tensors.first().ok_or_else(|| msg("cat empty"))?;
        let rank = first.rank();
        let mut out_shape = first.shape.clone();
        let mut cat_len = 0usize;
        for t in tensors {
            if t.rank() != rank
                || t.shape
                    .iter()
                    .zip(&first.shape)
                    .enumerate()
                    .any(|(i, (a, b))| i != dim && a != b)
            {
                return Err(msg(format!(
                    "cat shape mismatch at dim {dim}: {:?} vs {:?}",
                    t.shape, first.shape
                )));
            }
            cat_len += t.shape[dim];
        }
        out_shape[dim] = cat_len;
        if tensors.len() == 1 {
            return Ok((*first).clone());
        }
        let (outer, inner) = first.blocks(dim);
        // With bf16 activations a cat that includes a bf16 part is bf16 (the
        // reference casts every part to the activation dtype); a bf16-only
        // cat is bf16 regardless of the flag, since that is what is stored.
        let any16 = tensors.iter().any(|t| t.is_bf16());
        let out16 = (any16 && bf16_activations()) || tensors.iter().all(|t| t.is_bf16());
        #[cfg(feature = "cuda")]
        if stats::device_expected() && out16 {
            let mut out = super::act16::OutBuf::new(numel(&out_shape), true)?;
            let mut offset = 0usize;
            for t in tensors {
                let len = t.shape[dim] * inner;
                let x = super::act16::operand(t)?
                    .ok_or_else(|| msg("cat: part has no device storage"))?;
                super::act16::block_copy_into(
                    &x,
                    &mut out,
                    outer,
                    len,
                    len,
                    cat_len * inner,
                    0,
                    offset,
                )?;
                offset += len;
            }
            return out.into_tensor(out_shape);
        }
        #[cfg(feature = "cuda")]
        if stats::device_expected() {
            let mut out = super::ops::alloc(numel(&out_shape).max(1))?;
            let mut offset = 0usize;
            for t in tensors {
                let len = t.shape[dim] * inner;
                if let Some(src) = t.dev()? {
                    super::ops::block_copy_device(
                        &src,
                        &mut out,
                        outer,
                        len,
                        len,
                        cat_len * inner,
                        0,
                        offset,
                    )?;
                }
                offset += len;
            }
            return Self::from_dev_result(out, out_shape);
        }
        let hosts = tensors
            .iter()
            .map(|t| t.host_cow())
            .collect::<Result<Vec<_>>>()?;
        let mut out = Vec::with_capacity(numel(&out_shape));
        for o in 0..outer {
            for (t, h) in tensors.iter().zip(&hosts) {
                let len = t.shape[dim] * inner;
                out.extend_from_slice(&h[o * len..(o + 1) * len]);
            }
        }
        let out = Self::host_only(out, out_shape);
        if out16 {
            out.quantize_bf16()
        } else {
            Ok(out)
        }
    }

    /// Pad one axis with zeros, a reflection, or the edge sample — `torch`'s
    /// `constant`, `reflect` and `replicate`. Pad several axes by calling it
    /// once per axis: for these modes the result is the same in any order.
    pub fn pad(
        &self,
        dim: usize,
        left: usize,
        right: usize,
        mode: super::ops::PadMode,
    ) -> Result<CudaTensor> {
        if left == 0 && right == 0 {
            return Ok(self.clone());
        }
        let d = self.dim(dim)?;
        if d == 0 || (mode == super::ops::PadMode::Reflect && left.max(right) >= d) {
            return Err(msg(format!(
                "pad: {mode:?} by ({left}, {right}) on an axis of {d}"
            )));
        }
        let mut out_shape = self.shape.clone();
        out_shape[dim] = d + left + right;
        let (_, inner) = self.blocks(dim);
        #[cfg(feature = "cuda")]
        if let Some(src) = self.dev()? {
            return Self::from_dev_result(
                super::ops::pad_axis_device(&src, d, inner, left, right, mode)?,
                out_shape,
            );
        }
        Ok(Self::host_only(
            host::pad_axis(&self.host_cow()?, d, inner, left, right, mode),
            out_shape,
        ))
    }

    /// GroupNorm over `[N, C, ...]` with affine `weight`/`bias` of `[C]`.
    /// `silu` folds the activation that follows it in every ResNet block here.
    pub fn group_norm(
        &self,
        groups: usize,
        weight: &CudaTensor,
        bias: &CudaTensor,
        eps: f32,
        silu: bool,
    ) -> Result<CudaTensor> {
        if self.rank() < 2 {
            return Err(msg(format!(
                "group_norm expects [N, C, ...], got {:?}",
                self.shape
            )));
        }
        let c = self.shape[1];
        let spatial = numel(&self.shape[2..]);
        #[cfg(feature = "cuda")]
        let n = self.shape[0];
        if groups == 0
            || !c.is_multiple_of(groups)
            || weight.numel() != c
            || bias.numel() != c
            || self.numel() == 0
        {
            return Err(msg(format!(
                "group_norm: {:?} in {groups} groups, weight {:?}",
                self.shape, weight.shape
            )));
        }
        #[cfg(feature = "cuda")]
        if let (Some(x), Some(w), Some(b)) = (self.dev()?, weight.dev()?, bias.dev()?) {
            return Self::from_dev_result(
                super::ops::group_norm_device(&x, &w, &b, n, c, spatial, groups, eps, silu)?,
                self.shape.clone(),
            );
        }
        Ok(Self::host_only(
            host::group_norm(
                &self.host_cow()?,
                &weight.host_cow()?,
                &bias.host_cow()?,
                c,
                spatial,
                groups,
                eps,
                silu,
            ),
            self.shape.clone(),
        ))
    }

    pub fn pad_zeros(&self, dim: usize, left: usize, right: usize) -> Result<CudaTensor> {
        if left == 0 && right == 0 {
            return Ok(self.clone());
        }
        let d = self.dim(dim)?;
        let mut out_shape = self.shape.clone();
        out_shape[dim] = d + left + right;
        let (outer, inner) = self.blocks(dim);
        #[cfg(feature = "cuda")]
        if let Some(src) = self.dev()? {
            let mut out = super::ops::fill_device(numel(&out_shape).max(1), 0.0)?;
            super::ops::block_copy_device(
                &src,
                &mut out,
                outer,
                d * inner,
                d * inner,
                out_shape[dim] * inner,
                0,
                left * inner,
            )?;
            return Self::from_dev_result(out, out_shape);
        }
        let src = self.host_cow()?;
        let mut out = vec![0.0f32; numel(&out_shape)];
        for o in 0..outer {
            let dst = o * out_shape[dim] * inner + left * inner;
            out[dst..dst + d * inner].copy_from_slice(&src[o * d * inner..(o + 1) * d * inner]);
        }
        Ok(Self::host_only(out, out_shape))
    }

    #[cfg(feature = "cuda")]
    /// `(big, small, op, inner, period, out_shape)`: `small[(i / inner) %
    /// period]` pairs with `big[i]` (ops swapped when `big` is `other`).
    fn bcast_plan<'a>(
        &'a self,
        other: &'a CudaTensor,
        op: BcastOp,
    ) -> Result<Option<BcastPlan<'a>>> {
        if self.shape == other.shape {
            return Ok(Some((
                self,
                other,
                op,
                1,
                self.numel().max(1),
                self.shape.clone(),
            )));
        }
        let out_shape = broadcast_shapes(&self.shape, &other.shape)?;
        Ok(if self.shape == out_shape {
            repeat_plan(&self.shape, &other.shape).map(|(i, p)| (self, other, op, i, p, out_shape))
        } else if other.shape == out_shape {
            let swapped = match op {
                BcastOp::Sub => BcastOp::RSub,
                BcastOp::Div => BcastOp::RDiv,
                o => o,
            };
            repeat_plan(&other.shape, &self.shape)
                .map(|(i, p)| (other, self, swapped, i, p, out_shape))
        } else {
            None
        })
    }

    /// Elementwise binary op. With `FASTVIDEO_BF16_ACT` and a bf16 operand the
    /// device kernel reads both operands as stored and the result is bf16 iff
    /// both are (torch type promotion), rounded once.
    fn binary(&self, other: &CudaTensor, op: BcastOp) -> Result<CudaTensor> {
        if !(bf16_activations() && (self.is_bf16() || other.is_bf16())) {
            return self.binary_f32(other, op);
        }
        let out16 = self.is_bf16() && other.is_bf16();
        #[cfg(feature = "cuda")]
        if self.act16_device() || other.act16_device() {
            if let Some((big, small, op, inner, period, shape)) = self.bcast_plan(other, op)? {
                if let Some(t) = super::act16::binary(big, small, op, inner, period, out16, shape)?
                {
                    return Ok(t);
                }
            }
        }
        let out = self.binary_f32(other, op)?;
        if out16 {
            out.quantize_bf16()
        } else {
            Ok(out)
        }
    }

    fn binary_f32(&self, other: &CudaTensor, op: BcastOp) -> Result<CudaTensor> {
        if self.shape == other.shape && matches!(op, BcastOp::Add | BcastOp::Sub | BcastOp::Mul) {
            #[cfg(feature = "cuda")]
            if let (Some(a), Some(b)) = (self.dev()?, other.dev()?) {
                let kind = match op {
                    BcastOp::Add => super::ops::ElemBinary::Add,
                    BcastOp::Sub => super::ops::ElemBinary::Sub,
                    _ => super::ops::ElemBinary::Mul,
                };
                return Self::from_dev_result(
                    super::ops::elem_binary_device(&a, &b, kind)?,
                    self.shape.clone(),
                );
            }
            let (a, b) = (self.host_cow()?, other.host_cow()?);
            return Ok(Self::host_only(
                host::map2(&a, &b, |x, y| op.apply(x, y)),
                self.shape.clone(),
            ));
        }
        let out_shape = broadcast_shapes(&self.shape, &other.shape)?;
        // `big` carries the full output shape; ops are swapped when it is `other`.
        let plan = if self.shape == out_shape {
            repeat_plan(&self.shape, &other.shape).map(|p| (self, other, op, p))
        } else if other.shape == out_shape {
            let swapped = match op {
                BcastOp::Sub => BcastOp::RSub,
                BcastOp::Div => BcastOp::RDiv,
                o => o,
            };
            repeat_plan(&other.shape, &self.shape).map(|p| (other, self, swapped, p))
        } else {
            None
        };
        if let Some((big, small, op, (inner, period))) = plan {
            #[cfg(feature = "cuda")]
            if let (Some(a), Some(b)) = (big.dev()?, small.dev()?) {
                let out = super::ops::bcast_binary_device(&a, &b, inner, period, op)?;
                return Self::from_dev_result(out, out_shape);
            }
            let (a, b) = (big.host_cow()?, small.host_cow()?);
            return Ok(Self::host_only(
                host::bcast_binary(&a, &b, inner, period, op),
                out_shape,
            ));
        }
        stats::host_fallback(
            "broadcast",
            format_args!("{:?} {op:?} {:?}", self.shape, other.shape),
        )?;
        let (a, b) = (self.host_cow()?, other.host_cow()?);
        let (sa, sb, so) = (
            strides(&self.shape),
            strides(&other.shape),
            strides(&out_shape),
        );
        let (pa, pb) = (
            out_shape.len() - self.rank(),
            out_shape.len() - other.rank(),
        );
        let mut out = vec![0.0f32; numel(&out_shape)];
        for (i, o) in out.iter_mut().enumerate() {
            let (mut ia, mut ib, mut rem) = (0usize, 0usize, i);
            for k in 0..out_shape.len() {
                let c = rem / so[k];
                rem %= so[k];
                if k >= pa && self.shape[k - pa] != 1 {
                    ia += c * sa[k - pa];
                }
                if k >= pb && other.shape[k - pb] != 1 {
                    ib += c * sb[k - pb];
                }
            }
            *o = op.apply(a[ia], b[ib]);
        }
        Ok(Self::host_only(out, out_shape))
    }

    pub fn add(&self, other: &CudaTensor) -> Result<CudaTensor> {
        self.binary(other, BcastOp::Add)
    }

    pub fn sub(&self, other: &CudaTensor) -> Result<CudaTensor> {
        self.binary(other, BcastOp::Sub)
    }

    pub fn mul(&self, other: &CudaTensor) -> Result<CudaTensor> {
        self.binary(other, BcastOp::Mul)
    }

    pub fn div(&self, other: &CudaTensor) -> Result<CudaTensor> {
        self.binary(other, BcastOp::Div)
    }

    /// `Σ coef·tensor` over same-shaped tensors (sampler updates, CFG).
    pub fn lincomb(terms: &[(f32, &CudaTensor)]) -> Result<CudaTensor> {
        let (_, first) = terms.first().ok_or_else(|| msg("lincomb: no terms"))?;
        if terms.iter().any(|(_, t)| t.shape != first.shape) {
            return Err(msg("lincomb: shape mismatch"));
        }
        #[cfg(feature = "cuda")]
        if stats::device_expected() {
            let refs = terms
                .iter()
                .map(|(_, t)| t.dev())
                .collect::<Result<Vec<_>>>()?;
            if refs.iter().all(Option::is_some) {
                let slices: Vec<(f32, &cudarc::driver::CudaSlice<f32>)> = terms
                    .iter()
                    .zip(&refs)
                    .map(|((c, _), r)| (*c, &**r.as_ref().unwrap()))
                    .collect();
                return Self::from_dev_result(
                    super::ops::lincomb_device(&slices)?,
                    first.shape.clone(),
                );
            }
        }
        let hosts = terms
            .iter()
            .map(|(_, t)| t.host_cow())
            .collect::<Result<Vec<_>>>()?;
        let pairs: Vec<(f32, &[f32])> = terms
            .iter()
            .zip(&hosts)
            .map(|((c, _), h)| (*c, &h[..]))
            .collect();
        Ok(Self::host_only(host::lincomb(&pairs), first.shape.clone()))
    }

    /// One Euler sampler update in place over this latent buffer
    /// (`[1, rows, width]`): the fused form of the pipeline's
    /// `euler_update_cond`, one pass, no latent allocation. The arithmetic
    /// is `fastvideo_models::ltx2::schedule::ltx_euler_step_ref` element
    /// for element, including the bf16 stores when `bf16_state` (the
    /// LTX-2.5 state; the buffer then holds bf16 values in whatever
    /// storage it already has). A buffer shared with a clone is copied
    /// once (copy-on-write); the denoise loop's own buffer is mutated in
    /// its existing allocation. `cond`'s clean latents must not alias
    /// this buffer.
    pub fn euler_step_inplace(
        &mut self,
        v: &CudaTensor,
        sigma: f32,
        sigma_next: f32,
        bf16_state: bool,
        cond: Option<&LtxStepConditioning>,
    ) -> Result<()> {
        self.ltx_step_inplace(
            v,
            None,
            cond,
            super::ops::LtxStepParams::euler(sigma, sigma_next, bf16_state),
        )
    }

    /// The guided loop's Euler tail in place: through a given `x0`
    /// (already combined and blended), `ltx_euler_from_x0_ref` element
    /// for element. See [`Self::euler_step_inplace`].
    pub fn euler_from_x0_inplace(
        &mut self,
        x0: &CudaTensor,
        sigma: f32,
        sigma_next: f32,
        bf16_state: bool,
    ) -> Result<()> {
        self.ltx_step_inplace(
            x0,
            None,
            None,
            super::ops::LtxStepParams::euler_from_x0(sigma, sigma_next, bf16_state),
        )
    }

    /// One ancestral sampler update in place over this latent buffer: the
    /// fused form of the pipeline's `ancestral_update_cond` (terminal
    /// step, `eta ≤ 0` and the noise mix with its second blend),
    /// `ltx_ancestral_step_ref` element for element. `noise` is required
    /// when `eta > 0` on a non-terminal step. See
    /// [`Self::euler_step_inplace`].
    #[allow(clippy::too_many_arguments)]
    pub fn ancestral_step_inplace(
        &mut self,
        v: &CudaTensor,
        noise: Option<&CudaTensor>,
        sigma: f32,
        sigma_next: f32,
        eta: f32,
        s_noise: f32,
        bf16_state: bool,
        cond: Option<&LtxStepConditioning>,
    ) -> Result<()> {
        let (params, needs_noise) =
            super::ops::LtxStepParams::ancestral(sigma, sigma_next, eta, s_noise, bf16_state);
        if needs_noise && noise.is_none() {
            return Err(msg(
                "ltx ancestral step in place: eta > 0 needs a noise draw",
            ));
        }
        self.ltx_step_inplace(v, noise, cond, params)
    }

    fn ltx_step_inplace(
        &mut self,
        v: &CudaTensor,
        noise: Option<&CudaTensor>,
        cond: Option<&LtxStepConditioning>,
        params: super::ops::LtxStepParams,
    ) -> Result<()> {
        if self.shape.len() != 3 || self.shape[0] != 1 {
            return Err(msg(format!(
                "ltx step in place: latents {:?}, expected [1, rows, width]",
                self.shape
            )));
        }
        let (rows, width) = (self.shape[1], self.shape[2]);
        if v.shape != self.shape || noise.is_some_and(|t| t.shape != self.shape) {
            return Err(msg(format!(
                "ltx step in place: velocity {:?} / noise {:?} for latents {:?}",
                v.shape,
                noise.map(|t| &t.shape),
                self.shape
            )));
        }
        if let Some(c) = cond {
            if c.clean.shape[2] != width || c.segments.iter().any(|s| s.start + s.len > rows) {
                return Err(msg(format!(
                    "ltx step in place: conditioning {:?} (clean {:?}) for latents {:?}",
                    c.segments, c.clean.shape, self.shape
                )));
            }
        }
        #[cfg(feature = "cuda")]
        if self.device.is_some() || self.device_bf16.is_some() || stats::device_expected() {
            return self.ltx_step_inplace_device(v, noise, cond, params, width);
        }
        // Host twin over the host buffer.
        let v_host = v.host_cow()?.into_owned();
        let noise_host = noise.map(|t| t.host_cow()).transpose()?;
        let clean_host = cond.map(|c| c.clean.host_cow()).transpose()?;
        let segments: &[super::ops::LtxCondSegment] = cond.map_or(&[], |c| c.segments.as_slice());
        let bf16_storage = self.dtype == TensorDType::Bf16;
        let data = self.host_mut()?;
        host::ltx_latent_step_inplace(
            data,
            &v_host,
            noise_host.as_deref(),
            clean_host.as_deref(),
            segments,
            width,
            params,
        );
        if bf16_storage && !params.bf16_state {
            // A bf16-stored buffer rounds on write, as the kernel does.
            for y in data.iter_mut() {
                *y = half::bf16::from_f32(*y).to_f32();
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn ltx_step_inplace_device(
        &mut self,
        v: &CudaTensor,
        noise: Option<&CudaTensor>,
        cond: Option<&LtxStepConditioning>,
        params: super::ops::LtxStepParams,
        width: usize,
    ) -> Result<()> {
        use super::ops::{LtxOperand, LtxOperandMut};
        // A host-only latent uploads once and is the buffer from then on.
        self.ensure_device()?;
        // Copy-on-write: a clone sharing the buffer keeps the old values.
        let dev = super::device::global_device()
            .ok_or_else(|| msg("ltx step in place: no global CUDA device"))?;
        if let Some(buf) = self.device.as_mut() {
            if std::sync::Arc::get_mut(&mut buf.slice).is_none() {
                let mut copy = super::ops::alloc(buf.slice.len())?;
                dev.stream
                    .memcpy_dtod(buf.slice.as_ref(), &mut copy)
                    .map_err(|e| msg(e.to_string()))?;
                buf.slice = std::sync::Arc::new(copy);
            }
        }
        if let Some(buf) = self.device_bf16.as_mut() {
            if std::sync::Arc::get_mut(&mut buf.slice).is_none() {
                let mut copy = unsafe { dev.stream.alloc::<half::bf16>(buf.slice.len()) }
                    .map_err(|e| msg(e.to_string()))?;
                dev.stream
                    .memcpy_dtod(buf.slice.as_ref(), &mut copy)
                    .map_err(|e| msg(e.to_string()))?;
                buf.slice = std::sync::Arc::new(copy);
            }
        }
        // Operands in their stored dtype; temporaries (host uploads, bf16
        // widenings of a host tensor) stay alive across the launch.
        enum Keep<'a> {
            F32(DevRef<'a>),
            Bf16(std::sync::Arc<cudarc::driver::CudaSlice<half::bf16>>),
        }
        impl Keep<'_> {
            fn operand(&self) -> LtxOperand<'_> {
                match self {
                    Self::F32(s) => LtxOperand::F32(s),
                    Self::Bf16(s) => LtxOperand::Bf16(s.as_ref()),
                }
            }
        }
        macro_rules! keep {
            ($t:expr) => {
                match $t.dev_any()? {
                    Some(DevAny::F32(s)) => Keep::F32(s),
                    Some(DevAny::Bf16(s)) => Keep::Bf16(s),
                    None => {
                        return Err(msg("ltx step in place: operand has no device storage"));
                    }
                }
            };
        }
        let v_keep = keep!(v);
        let noise_keep = match noise {
            Some(t) => Some(keep!(t)),
            None => None,
        };
        let clean_keep = match cond {
            Some(c) => Some(keep!(&c.clean)),
            None => None,
        };
        let table = cond.map(|c| c.table()).transpose()?;
        let table_ref = table.as_ref().map(|t| t.dev()).transpose()?.flatten();
        let n_segments = cond.map_or(0, |c| c.segments.len());
        let x = if let Some(buf) = self.device.as_mut() {
            LtxOperandMut::F32(std::sync::Arc::get_mut(&mut buf.slice).expect("made unique above"))
        } else if let Some(buf) = self.device_bf16.as_mut() {
            LtxOperandMut::Bf16(std::sync::Arc::get_mut(&mut buf.slice).expect("made unique above"))
        } else {
            return Err(msg("ltx step in place: latents have no device storage"));
        };
        super::ops::ltx_latent_step_inplace_device(
            x,
            v_keep.operand(),
            noise_keep.as_ref().map(Keep::operand),
            clean_keep.as_ref().map(Keep::operand),
            table_ref.as_deref(),
            n_segments,
            width,
            params,
        )?;
        // The host copy (if any) no longer matches the device buffer.
        self.data = Vec::new();
        self.host_valid = false;
        Ok(())
    }

    fn unary_op(
        &self,
        #[cfg(feature = "cuda")] device: impl FnOnce(
            &cudarc::driver::CudaSlice<f32>,
        ) -> Result<cudarc::driver::CudaSlice<f32>>,
        #[cfg(not(feature = "cuda"))] _device: impl FnOnce(&()) -> Result<()>,
        host_fn: impl Fn(f32) -> f32 + Sync,
    ) -> Result<CudaTensor> {
        #[cfg(feature = "cuda")]
        if let Some(a) = self.dev()? {
            return self.keep_dtype(Self::from_dev_result(device(&a)?, self.shape.clone())?);
        }
        self.keep_dtype(Self::host_only(
            host::map1(&self.host_cow()?, host_fn),
            self.shape.clone(),
        ))
    }

    pub fn add_scalar(&self, s: f32) -> CudaTensor {
        self.try_add_scalar(s).expect("add_scalar")
    }

    /// The bf16-native unary kernel for a bf16 activation (`None` otherwise).
    #[cfg(feature = "cuda")]
    fn act16_unary(
        &self,
        kind: super::act16::Unary,
        p0: f32,
        p1: f32,
    ) -> Result<Option<CudaTensor>> {
        if !(self.act16_device() && self.is_bf16()) {
            return Ok(None);
        }
        super::act16::unary(self, kind, p0, p1, true)
    }

    pub fn try_add_scalar(&self, s: f32) -> Result<CudaTensor> {
        #[cfg(feature = "cuda")]
        if let Some(t) = self.act16_unary(super::act16::Unary::AddScalar, s, 0.0)? {
            return Ok(t);
        }
        self.unary_op(
            #[cfg(feature = "cuda")]
            |a| super::ops::add_scalar_device(a, s),
            #[cfg(not(feature = "cuda"))]
            |_| Ok(()),
            move |x| x + s,
        )
    }

    pub fn mul_scalar(&self, s: f32) -> CudaTensor {
        self.try_mul_scalar(s).expect("mul_scalar")
    }

    pub fn try_mul_scalar(&self, s: f32) -> Result<CudaTensor> {
        #[cfg(feature = "cuda")]
        if let Some(t) = self.act16_unary(super::act16::Unary::MulScalar, s, 0.0)? {
            return Ok(t);
        }
        self.unary_op(
            #[cfg(feature = "cuda")]
            |a| super::ops::mul_scalar_device(a, s),
            #[cfg(not(feature = "cuda"))]
            |_| Ok(()),
            move |x| x * s,
        )
    }

    pub fn clamp(&self, lo: f32, hi: f32) -> CudaTensor {
        #[cfg(feature = "cuda")]
        if let Some(t) = self
            .act16_unary(super::act16::Unary::Clamp, lo, hi)
            .expect("clamp")
        {
            return t;
        }
        self.unary_op(
            #[cfg(feature = "cuda")]
            |a| super::ops::clamp_device(a, lo, hi),
            #[cfg(not(feature = "cuda"))]
            |_| Ok(()),
            move |x| x.clamp(lo, hi),
        )
        .expect("clamp")
    }

    pub fn silu(&self) -> CudaTensor {
        #[cfg(feature = "cuda")]
        if let Some(t) = self
            .act16_unary(super::act16::Unary::Silu, 0.0, 0.0)
            .expect("silu")
        {
            return t;
        }
        self.unary_op(
            #[cfg(feature = "cuda")]
            |a| super::ops::unary_device(a, super::ops::ElemUnary::Silu),
            #[cfg(not(feature = "cuda"))]
            |_| Ok(()),
            host::silu,
        )
        .expect("silu")
    }

    /// Element-wise σ(x). Small tensors (e.g. per-head gate logits) only.
    pub fn try_sigmoid(&self) -> Result<CudaTensor> {
        // On the device (LTX-2.3's per-head gates are [S, heads]: no host trip).
        #[cfg(feature = "cuda")]
        if self.is_device_fresh() {
            if let Some(t) =
                super::act16::unary(self, super::act16::Unary::Sigmoid, 0.0, 0.0, self.is_bf16())?
            {
                return Ok(t);
            }
        }
        let out = super::ops::host::map1(&self.host_cow()?, |x| 1.0 / (1.0 + (-x).exp()));
        let mut t = Self::host_only(out, self.shape.clone());
        t.pin_device()?;
        Ok(t)
    }

    /// Value-first SwiGLU: last dim is `(v, g)` and the result is `v * silu(g)`.
    /// One pass over the packed buffer — last-dim [`Self::narrow`] copies each half.
    pub fn swiglu_value_first(&self) -> Result<CudaTensor> {
        let last = *self
            .shape
            .last()
            .ok_or_else(|| msg("swiglu_value_first: empty shape"))?;
        if last == 0 || last % 2 != 0 {
            return Err(msg(format!(
                "swiglu_value_first: last dim {last} is not 2*H"
            )));
        }
        let half = last / 2;
        let mut out_shape = self.shape.clone();
        *out_shape.last_mut().unwrap() = half;
        // bf16 activations: Sol-H3's fused SwiGLU, value * (gate * sigmoid(gate))
        // in f32 with one rounding, reading the bf16 GEMM output as stored.
        #[cfg(feature = "cuda")]
        if self.act16_device() && self.is_bf16() {
            if let Some(t) = super::act16::swiglu(self, half, out_shape.clone())? {
                return Ok(t);
            }
        }
        if bf16_activations() && self.is_bf16() {
            let x = self.host_cow()?;
            let out: Vec<f32> = x
                .chunks_exact(2 * half)
                .flat_map(super::quant::swiglu_row)
                .collect();
            return Ok(Self::host_only_dtype(out, out_shape, TensorDType::Bf16));
        }
        #[cfg(feature = "cuda")]
        if let Some(x) = self.dev()? {
            return Self::from_dev_result(
                super::ops::swiglu_value_first_device(&x, half)?,
                out_shape,
            );
        }
        Ok(Self::host_only(
            host::swiglu_value_first(&self.host_cow()?, half),
            out_shape,
        ))
    }

    /// Exact GELU (erf). `gelu_tanh` is the approximation; a checkpoint means
    /// one or the other and they differ by ~1e-3.
    pub fn gelu_erf(&self) -> CudaTensor {
        #[cfg(feature = "cuda")]
        if let Some(t) = self
            .act16_unary(super::act16::Unary::GeluErf, 0.0, 0.0)
            .expect("gelu_erf")
        {
            return t;
        }
        self.unary_op(
            #[cfg(feature = "cuda")]
            |a| super::ops::unary_device(a, super::ops::ElemUnary::GeluErf),
            #[cfg(not(feature = "cuda"))]
            |_| Ok(()),
            host::gelu_erf,
        )
        .expect("gelu_erf")
    }

    pub fn leaky_relu(&self, slope: f32) -> CudaTensor {
        self.unary_op(
            #[cfg(feature = "cuda")]
            |a| super::ops::leaky_relu_device(a, slope),
            #[cfg(not(feature = "cuda"))]
            |_| Ok(()),
            move |x| host::leaky_relu(x, slope),
        )
        .expect("leaky_relu")
    }

    /// Snake / SnakeBeta over `[N, C, L]`: `x + inv_beta[c] * sin^2(alpha[c] x)`.
    /// `alpha` and `inv_beta` are `[C]`, already out of log space and with the
    /// `1 / (beta + eps)` taken, so every Snake variant is this one call.
    pub fn snake_beta(&self, alpha: &CudaTensor, inv_beta: &CudaTensor) -> Result<CudaTensor> {
        let [_, c, l] = self.shape[..] else {
            return Err(msg(format!(
                "snake_beta expects [N, C, L], got {:?}",
                self.shape
            )));
        };
        if alpha.numel() != c || inv_beta.numel() != c {
            return Err(msg(format!(
                "snake_beta: {} alphas for {c} channels",
                alpha.numel()
            )));
        }
        #[cfg(feature = "cuda")]
        if let (Some(a), Some(al), Some(ib)) = (self.dev()?, alpha.dev()?, inv_beta.dev()?) {
            return Self::from_dev_result(
                super::ops::snake_beta_device(&a, &al, &ib, c, l)?,
                self.shape.clone(),
            );
        }
        Ok(Self::host_only(
            host::snake_beta(
                &self.host_cow()?,
                &alpha.host_cow()?,
                &inv_beta.host_cow()?,
                c,
                l,
            ),
            self.shape.clone(),
        ))
    }

    /// rotate_half rotary embedding (HF Llama / Qwen / Gemma convention) on
    /// `[B, H, S, D]` with explicit `[S, R]` cos/sin tables; channels `[R, D)`
    /// pass through. Positions are whatever built the tables.
    pub fn rope_half(&self, cos: &CudaTensor, sin: &CudaTensor) -> Result<CudaTensor> {
        let [_, _, s, d] = self.shape[..] else {
            return Err(msg(format!(
                "rope_half expects [B, H, S, D], got {:?}",
                self.shape
            )));
        };
        let r = match cos.shape[..] {
            [cs, r] if cs == s && cos.shape == sin.shape && r % 2 == 0 && r > 0 && r <= d => r,
            _ => {
                return Err(msg(format!(
                    "rope_half tables {:?}/{:?} for S={s} D={d}",
                    cos.shape, sin.shape
                )))
            }
        };
        #[cfg(feature = "cuda")]
        if self.act16_device() && self.is_bf16() {
            if let Some(t) = super::act16::rope_half(self, cos, sin, s, d, r)? {
                return Ok(t);
            }
        }
        #[cfg(feature = "cuda")]
        if let (Some(x), Some(c), Some(sn)) = (self.dev()?, cos.dev()?, sin.dev()?) {
            return self.keep_dtype(Self::from_dev_result(
                super::ops::rope_half_device(&x, &c, &sn, s, d, r)?,
                self.shape.clone(),
            )?);
        }
        self.keep_dtype(Self::host_only(
            host::rope_half(
                &self.host_cow()?,
                &cos.host_cow()?,
                &sin.host_cow()?,
                s,
                d,
                r,
            ),
            self.shape.clone(),
        ))
    }

    /// Grouped-query attention's key/value expansion: `[B, Hkv, S, D]` →
    /// `[B, Hkv * rep, S, D]`, each kv head repeated `rep` times in place.
    pub fn repeat_kv(&self, rep: usize) -> Result<CudaTensor> {
        let [b, hkv, s, d] = self.shape[..] else {
            return Err(msg(format!(
                "repeat_kv expects [B, Hkv, S, D], got {:?}",
                self.shape
            )));
        };
        if rep == 1 {
            return Ok(self.clone());
        }
        if rep == 0 {
            return Err(msg("repeat_kv by zero"));
        }
        let shape = vec![b, hkv * rep, s, d];
        #[cfg(feature = "cuda")]
        if let Some(x) = self.dev()? {
            return Self::from_dev_result(
                super::ops::repeat_kv_device(&x, hkv, rep, s * d)?,
                shape,
            );
        }
        Ok(Self::host_only(
            host::repeat_kv(&self.host_cow()?, hkv, rep, s * d),
            shape,
        ))
    }

    pub fn gelu_tanh(&self) -> CudaTensor {
        #[cfg(feature = "cuda")]
        if let Some(t) = self
            .act16_unary(super::act16::Unary::GeluTanh, 0.0, 0.0)
            .expect("gelu_tanh")
        {
            return t;
        }
        self.unary_op(
            #[cfg(feature = "cuda")]
            |a| super::ops::unary_device(a, super::ops::ElemUnary::GeluTanh),
            #[cfg(not(feature = "cuda"))]
            |_| Ok(()),
            host::gelu_tanh,
        )
        .expect("gelu_tanh")
    }

    /// Host-only elementwise math with no device kernel (not on any hot path).
    fn host_unary(&self, op: &'static str, f: impl Fn(f32) -> f32 + Sync) -> Result<CudaTensor> {
        stats::host_fallback(op, format_args!("{:?}", self.shape))?;
        Ok(Self::host_only(
            host::map1(&self.host_cow()?, f),
            self.shape.clone(),
        ))
    }

    pub fn sqrt(&self) -> Result<CudaTensor> {
        self.host_unary("sqrt", f32::sqrt)
    }

    pub fn sqr(&self) -> Result<CudaTensor> {
        self.host_unary("sqr", |x| x * x)
    }

    pub fn mean_keepdim(&self, dim: isize) -> Result<CudaTensor> {
        let axis = self.axis(dim)?;
        stats::host_fallback("mean_keepdim", format_args!("{:?}", self.shape))?;
        let (outer, inner) = self.blocks(axis);
        let d = self.shape[axis];
        let src = self.host_cow()?;
        let mut out = vec![0.0f32; outer * inner];
        for o in 0..outer {
            for a in 0..d {
                for i in 0..inner {
                    out[o * inner + i] += src[(o * d + a) * inner + i];
                }
            }
        }
        out.iter_mut().for_each(|v| *v /= d as f32);
        let mut shape = self.shape.clone();
        shape[axis] = 1;
        Ok(Self::host_only(out, shape))
    }

    pub fn matmul(&self, other: &CudaTensor) -> Result<CudaTensor> {
        if self.rank() < 2 || other.rank() < 2 {
            return Err(msg("matmul needs rank >= 2"));
        }
        let (m, k) = (self.shape[self.rank() - 2], self.shape[self.rank() - 1]);
        let (k2, n) = (other.shape[other.rank() - 2], other.shape[other.rank() - 1]);
        if k != k2 {
            return Err(msg(format!("matmul inner {k} vs {k2}")));
        }
        let a_batch = &self.shape[..self.rank() - 2];
        let b_batch = &other.shape[..other.rank() - 2];
        let batch_shape = broadcast_shapes(a_batch, b_batch)?;
        let batch = numel(&batch_shape);
        let mut out_shape = batch_shape.clone();
        out_shape.extend([m, n]);
        #[cfg(feature = "cuda")]
        if numel(a_batch) == batch && numel(b_batch) == batch {
            if let (Some(a), Some(b)) = (self.dev()?, other.dev()?) {
                let mut c = super::ops::alloc((batch * m * n).max(1))?;
                super::device::matmul_2d_strided_batched(&a, &b, &mut c, batch, m, k, n)
                    .map_err(|e| msg(e.to_string()))?;
                return Self::from_dev_result(c, out_shape);
            }
        }
        stats::host_fallback(
            "matmul",
            format_args!("{:?} @ {:?}", self.shape, other.shape),
        )?;
        let (a, b) = (self.host_cow()?, other.host_cow()?);
        let (a_n, b_n) = (numel(a_batch), numel(b_batch));
        let mut out = vec![0.0f32; batch * m * n];
        use rayon::prelude::*;
        out.par_chunks_mut((m * n).max(1))
            .enumerate()
            .for_each(|(bi, o)| {
                let (ai, bj) = (if a_n == 1 { 0 } else { bi }, if b_n == 1 { 0 } else { bi });
                let (a, b) = (&a[ai * m * k..][..m * k], &b[bj * k * n..][..k * n]);
                for i in 0..m {
                    let row = &mut o[i * n..(i + 1) * n];
                    for t in 0..k {
                        let av = a[i * k + t];
                        for (r, &bv) in row.iter_mut().zip(&b[t * n..(t + 1) * n]) {
                            *r += av * bv;
                        }
                    }
                }
            });
        Ok(Self::host_only(out, out_shape))
    }

    pub fn softmax(&self, dim: isize) -> Result<CudaTensor> {
        let axis = self.axis(dim)?;
        if axis + 1 != self.rank() {
            let mut perm: Vec<usize> = (0..self.rank()).collect();
            perm.swap(axis, self.rank() - 1);
            return self.permute(&perm)?.softmax(-1)?.permute(&perm);
        }
        let width = self.shape[axis];
        #[cfg(feature = "cuda")]
        if let Some(a) = self.dev()? {
            return Self::from_dev_result(
                super::ops::softmax_last_device(&a, width)?,
                self.shape.clone(),
            );
        }
        Ok(Self::host_only(
            host::softmax_last(&self.host_cow()?, width),
            self.shape.clone(),
        ))
    }

    /// RMS norm over the last dim. With `FASTVIDEO_BF16_ACT` a bf16 input is
    /// read as bf16, the mean-square accumulates in f32 and `x * r * w` rounds
    /// once to a bf16 result.
    pub fn rms_norm(&self, weight: &CudaTensor, eps: f32) -> Result<CudaTensor> {
        let x = self;
        let width = *x.shape.last().ok_or_else(|| msg("rms_norm on scalar"))?;
        if weight.numel() != width {
            return Err(msg("rms_norm weight size"));
        }
        #[cfg(feature = "cuda")]
        if x.act16_device() && x.is_bf16() {
            if let Some(t) = super::act16::rms_norm(x, Some(weight), eps)? {
                return Ok(t);
            }
        }
        #[cfg(feature = "cuda")]
        if let (Some(a), Some(w)) = (x.dev()?, weight.dev()?) {
            let out = Self::from_dev_result(
                super::ops::rms_norm_last_device(&a, &w, eps)?,
                x.shape.clone(),
            )?;
            return x.keep_dtype(out);
        }
        let out = Self::host_only(
            host::rms_norm_last(&x.host_cow()?, &weight.host_cow()?, eps),
            x.shape.clone(),
        );
        x.keep_dtype(out)
    }

    pub fn layer_norm(
        &self,
        eps: f32,
        weight: Option<&CudaTensor>,
        bias: Option<&CudaTensor>,
    ) -> Result<CudaTensor> {
        let src = self.clone();
        let width = *src
            .shape
            .last()
            .ok_or_else(|| msg("layer_norm on scalar"))?;
        let affine = match (weight, bias) {
            (Some(w), Some(b)) => Some((w, b)),
            (None, None) => None,
            _ => return Err(msg("layer_norm needs both weight and bias, or neither")),
        };
        #[cfg(feature = "cuda")]
        if src.act16_device() && src.is_bf16() {
            if let Some(t) = super::act16::layer_norm(&src, affine, eps)? {
                return Ok(t);
            }
        }
        #[cfg(feature = "cuda")]
        if let Some(a) = src.dev()? {
            let out = match affine {
                Some((w, b)) => {
                    let (w, b) = (
                        w.dev()?.ok_or_else(|| msg("weight"))?,
                        b.dev()?.ok_or_else(|| msg("bias"))?,
                    );
                    super::ops::layer_norm_last_device(&a, Some((&w, &b)), width, eps)?
                }
                None => super::ops::layer_norm_last_device(&a, None, width, eps)?,
            };
            let out = Self::from_dev_result(out, src.shape.clone())?;
            return src.keep_dtype(out);
        }
        let x = src.host_cow()?;
        let out = match affine {
            Some((w, b)) => {
                host::layer_norm_last(&x, width, Some((&w.host_cow()?, &b.host_cow()?)), eps)
            }
            None => host::layer_norm_last(&x, width, None, eps),
        };
        src.keep_dtype(Self::host_only(out, src.shape.clone()))
    }

    /// Add `bias` along `dim` (channel bias for NC… tensors, last dim for linears).
    pub fn add_bias(mut self, bias: &CudaTensor, dim: usize) -> Result<CudaTensor> {
        let c = self.dim(dim)?;
        if bias.numel() != c {
            return Err(msg(format!(
                "bias len {} != dim {dim} of {:?}",
                bias.numel(),
                self.shape
            )));
        }
        let inner = numel(&self.shape[dim + 1..]);
        #[cfg(feature = "cuda")]
        if let Some(DeviceBuffer { slice }) = self.device.as_mut() {
            if let Some(buf) = std::sync::Arc::get_mut(slice) {
                let b = bias.dev()?.ok_or_else(|| msg("bias upload"))?;
                super::ops::add_bias_inplace_device(buf, &b, inner)?;
                return Ok(self);
            }
        }
        // A bf16 device tensor (or a host one on a device run) takes the
        // broadcast add on the device too. It used to fall through to the
        // host loop below: a download, a single-threaded add and an upload
        // per call, silently (see `Linear::quant_epilogue`).
        #[cfg(feature = "cuda")]
        if self.device.is_some() || self.device_bf16.is_some() || stats::device_expected() {
            return self.add(&bias.reshape(bias_shape(self.rank(), dim, c))?);
        }
        let b = bias.host_cow()?.into_owned();
        let data = self.host_mut()?;
        for (i, v) in data.iter_mut().enumerate() {
            *v += b[(i / inner) % c];
        }
        Ok(self)
    }

    /// Cross-correlation of NCHW `self` with OIHW `weight`.
    /// 1-D convolution, PyTorch `Conv1d` semantics. `self`: `[N, C, L]`,
    /// `weight`: `[C_out, C / groups, K]`. The device route is
    /// [`super::conv_direct::conv1d`]: a pointwise conv is a GEMM, a wide
    /// dense one the implicit GEMM with `D = H = 1`, the rest the direct
    /// f32 kernel.
    pub fn conv1d(
        &self,
        weight: &CudaTensor,
        bias: Option<&CudaTensor>,
        padding: usize,
        stride: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<CudaTensor> {
        let ([n, c, l], [oc, cg, k]) =
            (self.dims3("conv1d input")?, weight.dims3("conv1d weight")?);
        if stride == 0
            || dilation == 0
            || groups == 0
            || k == 0
            || c % groups != 0
            || oc % groups != 0
            || cg * groups != c
        {
            return Err(msg(format!(
                "conv1d: x={:?} w={:?} groups={groups}",
                self.shape, weight.shape
            )));
        }
        if l + 2 * padding < dilation * (k - 1) + 1 {
            return Err(msg(format!("conv1d: kernel reach exceeds input: x={:?} w={:?} pad={padding} dilation={dilation}", self.shape, weight.shape)));
        }
        #[cfg(feature = "cuda")]
        if let (Some(x), Some(w)) = (self.dev()?, weight.dev()?) {
            let (y, ys) = super::conv_direct::conv1d(
                &x,
                &[n, c, l],
                &w,
                &[oc, cg, k],
                padding,
                stride,
                dilation,
                groups,
            )
            .map_err(|e| msg(e.to_string()))?;
            let y = Self::from_dev_result(y, ys)?;
            return match bias {
                Some(b) => y.add_bias(b, 1),
                None => Ok(y),
            };
        }
        let (y, lo) = host::conv1d(
            &self.host_cow()?,
            (n, c, l),
            &weight.host_cow()?,
            (oc, k),
            padding,
            stride,
            dilation,
            groups,
        );
        let y = Self::host_only(y, vec![n, oc, lo]);
        match bias {
            Some(b) => y.add_bias(b, 1),
            None => Ok(y),
        }
    }

    /// 1-D transposed convolution, PyTorch `ConvTranspose1d` semantics. `self`:
    /// `[N, C, L]`, `weight`: `[C, C_out / groups, K]`; output length
    /// `(L - 1) * stride - 2 * padding + dilation * (K - 1) + output_padding + 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose1d(
        &self,
        weight: &CudaTensor,
        bias: Option<&CudaTensor>,
        padding: usize,
        stride: usize,
        dilation: usize,
        groups: usize,
        output_padding: usize,
    ) -> Result<CudaTensor> {
        let ([n, c, l], [wc, og, k]) = (
            self.dims3("conv_transpose1d input")?,
            weight.dims3("conv_transpose1d weight")?,
        );
        if stride == 0
            || dilation == 0
            || groups == 0
            || k == 0
            || l == 0
            || wc != c
            || c % groups != 0
        {
            return Err(msg(format!(
                "conv_transpose1d: x={:?} w={:?} groups={groups}",
                self.shape, weight.shape
            )));
        }
        if (l - 1) * stride + dilation * (k - 1) + output_padding < 2 * padding {
            return Err(msg(format!(
                "conv_transpose1d: padding {padding} leaves no output for x={:?} w={:?}",
                self.shape, weight.shape
            )));
        }
        let oc = og * groups;
        #[cfg(feature = "cuda")]
        if let (Some(x), Some(w)) = (self.dev()?, weight.dev()?) {
            let (y, ys) = super::conv_direct::conv_transpose_direct(
                &x,
                &[n, c, l],
                &w,
                &[c, og, k],
                &[padding],
                &[stride],
                &[dilation],
                groups,
                &[output_padding],
            )
            .map_err(|e| msg(e.to_string()))?;
            let y = Self::from_dev_result(y, ys)?;
            return match bias {
                Some(b) => y.add_bias(b, 1),
                None => Ok(y),
            };
        }
        let (y, lo) = host::conv_transpose1d(
            &self.host_cow()?,
            (n, c, l),
            &weight.host_cow()?,
            (og, k),
            padding,
            stride,
            dilation,
            groups,
            output_padding,
        );
        let y = Self::host_only(y, vec![n, oc, lo]);
        match bias {
            Some(b) => y.add_bias(b, 1),
            None => Ok(y),
        }
    }

    fn dims3(&self, what: &str) -> Result<[usize; 3]> {
        match self.shape[..] {
            [a, b, c] => Ok([a, b, c]),
            _ => Err(msg(format!("{what} must be rank 3, got {:?}", self.shape))),
        }
    }

    pub fn conv2d(
        &self,
        weight: &CudaTensor,
        bias: Option<&CudaTensor>,
        padding: usize,
        stride: usize,
    ) -> Result<CudaTensor> {
        self.conv_nd(
            weight,
            bias,
            &[padding, padding],
            &[stride.max(1), stride.max(1)],
            false,
        )
    }

    /// [`Self::conv2d`] for a VAE's 2-D convolution: under
    /// `FASTVIDEO_CONV3D=igemm` it takes the implicit GEMM as the `kd = 1`
    /// case (WO-3b-iv B1). In a `cudnn-ref` build [`Self::conv2d`] stays on
    /// cuDNN f32; in a served build both follow the knob (ADR-0024 step 3d),
    /// and the denoiser's patch embedding is a GEMM before either (WO-3c).
    pub fn conv2d_vae(
        &self,
        weight: &CudaTensor,
        bias: Option<&CudaTensor>,
        padding: usize,
        stride: usize,
    ) -> Result<CudaTensor> {
        self.conv_nd(
            weight,
            bias,
            &[padding, padding],
            &[stride.max(1), stride.max(1)],
            true,
        )
    }

    /// [`Self::conv2d`] with groups (`weight` is `[C_out, C_in / groups, k, k]`).
    /// On the device this is one direct grouped convolution
    /// (`conv_direct`); the host path (the reference, CPU runs only)
    /// convolves each group separately.
    pub fn conv2d_groups(
        &self,
        weight: &CudaTensor,
        bias: Option<&CudaTensor>,
        padding: usize,
        stride: usize,
        groups: usize,
    ) -> Result<CudaTensor> {
        if groups == 1 {
            return self.conv2d(weight, bias, padding, stride);
        }
        if groups == 0 || self.rank() != 4 || weight.rank() != 4 {
            return Err(msg(format!(
                "conv2d groups {groups}: x={:?} w={:?}",
                self.shape, weight.shape
            )));
        }
        let cin = self.shape[1];
        let cout = weight.shape[0];
        if !cin.is_multiple_of(groups)
            || !cout.is_multiple_of(groups)
            || weight.shape[1] != cin / groups
        {
            return Err(msg(format!(
                "conv2d groups {groups}: x={:?} w={:?}",
                self.shape, weight.shape
            )));
        }
        let stride = stride.max(1);
        #[cfg(feature = "cuda")]
        if let (Some(x), Some(w)) = (self.dev()?, weight.dev()?) {
            let (y, y_shape) = super::conv_direct::conv_direct(
                &x,
                &self.shape,
                &w,
                &weight.shape,
                &[padding, padding],
                &[stride, stride],
                &[1, 1],
                groups,
            )
            .map_err(|e| msg(e.to_string()))?;
            let y = Self::from_dev_result(y, y_shape)?;
            return match bias {
                Some(b) => y.add_bias(b, 1),
                None => Ok(y),
            };
        }
        let cin_g = cin / groups;
        let cout_g = cout / groups;
        let mut parts = Vec::with_capacity(groups);
        for g in 0..groups {
            let xg = self.narrow(1, g * cin_g, cin_g)?;
            let wg = weight.narrow(0, g * cout_g, cout_g)?;
            parts.push(xg.conv2d(&wg, None, padding, stride)?);
        }
        let refs: Vec<&CudaTensor> = parts.iter().collect();
        let y = Self::cat(&refs, 1)?;
        match bias {
            Some(b) => y.add_bias(b, 1),
            None => Ok(y),
        }
    }

    /// Cross-correlation of NCDHW `self` with OIDHW `weight`, symmetric
    /// zero padding `pad` per spatial axis (causal time padding is the caller's).
    pub fn conv3d(
        &self,
        weight: &CudaTensor,
        bias: Option<&CudaTensor>,
        pad: [usize; 3],
        stride: [usize; 3],
    ) -> Result<CudaTensor> {
        self.conv_nd(weight, bias, &pad, &stride, false)
    }

    /// [`Self::conv3d`] with groups. Depthwise filters use `groups == channels`
    /// and a weight of `[C, 1, k, 1, 1]`.
    pub fn conv3d_groups(
        &self,
        weight: &CudaTensor,
        bias: Option<&CudaTensor>,
        pad: [usize; 3],
        stride: [usize; 3],
        groups: usize,
    ) -> Result<CudaTensor> {
        if groups == 1 {
            return self.conv3d(weight, bias, pad, stride);
        }
        if groups == 0 || self.rank() != 5 || weight.rank() != 5 {
            return Err(msg(format!(
                "conv3d groups {groups}: x={:?} w={:?}",
                self.shape, weight.shape
            )));
        }
        let cin = self.shape[1];
        let cout = weight.shape[0];
        if !cin.is_multiple_of(groups)
            || !cout.is_multiple_of(groups)
            || weight.shape[1] != cin / groups
        {
            return Err(msg(format!(
                "conv3d groups {groups}: x={:?} w={:?}",
                self.shape, weight.shape
            )));
        }
        #[cfg(feature = "cuda")]
        if let (Some(x), Some(w)) = (self.dev()?, weight.dev()?) {
            let (y, y_shape) = super::conv_direct::conv_direct(
                &x,
                &self.shape,
                &w,
                &weight.shape,
                &pad,
                &stride,
                &[1, 1, 1],
                groups,
            )
            .map_err(|e| msg(e.to_string()))?;
            let y = Self::from_dev_result(y, y_shape)?;
            return match bias {
                Some(b) => y.add_bias(b, 1),
                None => Ok(y),
            };
        }
        let cin_g = cin / groups;
        let cout_g = cout / groups;
        let mut parts = Vec::with_capacity(groups);
        for g in 0..groups {
            let xg = self.narrow(1, g * cin_g, cin_g)?;
            let wg = weight.narrow(0, g * cout_g, cout_g)?;
            parts.push(xg.conv3d(&wg, None, pad, stride)?);
        }
        let refs: Vec<&CudaTensor> = parts.iter().collect();
        let y = Self::cat(&refs, 1)?;
        match bias {
            Some(b) => y.add_bias(b, 1),
            None => Ok(y),
        }
    }

    /// `vae_2d`: only a `cudnn-ref` build looks at it (a rank-4 conv may take
    /// the implicit GEMM under the knob only as [`Self::conv2d_vae`]); in a
    /// served build every rank-4 conv follows the knob like the rank-5 ones.
    fn conv_nd(
        &self,
        weight: &CudaTensor,
        bias: Option<&CudaTensor>,
        pad: &[usize],
        stride: &[usize],
        vae_2d: bool,
    ) -> Result<CudaTensor> {
        #[cfg(not(feature = "cuda"))]
        let _ = vae_2d;
        let spatial = self.rank().saturating_sub(2);
        if !(2..=3).contains(&spatial)
            || weight.rank() != self.rank()
            || weight.shape[1] != self.shape[1]
        {
            return Err(msg(format!(
                "conv shapes: x={:?} w={:?}",
                self.shape, weight.shape
            )));
        }
        #[cfg(feature = "cuda")]
        let one_by_one = weight.shape[2..].iter().all(|&k| k == 1)
            && pad.iter().all(|&p| p == 0)
            && stride.iter().all(|&s| s == 1);
        let (n, c, oc) = (self.shape[0], self.shape[1], weight.shape[0]);
        #[cfg(feature = "cuda")]
        if let (Some(x), Some(w)) = (self.dev()?, weight.dev()?) {
            let (y, y_shape) = if one_by_one {
                let s = numel(&self.shape[2..]);
                let mut y = super::ops::alloc((n * oc * s).max(1))?;
                super::device::matmul_shared_left(&w, &x, &mut y, n, oc, c, s)
                    .map_err(|e| msg(e.to_string()))?;
                let mut shape = self.shape.clone();
                shape[1] = oc;
                (y, shape)
            } else if super::conv_direct::is_patch_conv(&weight.shape, pad, stride) {
                // WO-3c: k = s, pad 0 (a patch embed) is a GEMM over
                // space-to-depth blocks, in the GEMM's f32 / TF32 math.
                super::conv_direct::conv_patch_gemm(&x, &self.shape, &w, &weight.shape)
                    .map_err(|e| msg(e.to_string()))?
            } else if spatial == 3 {
                super::conv::conv3d(
                    &x,
                    &self.shape,
                    &w,
                    &weight.shape,
                    [pad[0], pad[1], pad[2]],
                    [stride[0], stride[1], stride[2]],
                )
                .map_err(|e| msg(e.to_string()))?
            } else {
                super::conv::conv2d(&x, &self.shape, &w, &weight.shape, pad, stride, vae_2d)
                    .map_err(|e| msg(e.to_string()))?
            };
            let y = Self::from_dev_result(y, y_shape)?;
            return match bias {
                Some(b) => y.add_bias(b, 1),
                None => Ok(y),
            };
        }
        let x = self.host_cow()?;
        let w = weight.host_cow()?;
        let (data, shape) = if spatial == 2 {
            let (h, wd) = (self.shape[2], self.shape[3]);
            let (kh, kw) = (weight.shape[2], weight.shape[3]);
            let (y, oh, ow) = host::conv2d(
                &x,
                &w,
                n,
                c,
                h,
                wd,
                oc,
                kh,
                kw,
                [pad[0], pad[1]],
                [stride[0], stride[1]],
            );
            (y, vec![n, oc, oh, ow])
        } else {
            // Reference 3-D conv: pad time explicitly, unfold, conv2d, permute back.
            let padded = if pad[0] > 0 {
                self.pad_zeros(2, pad[0], pad[0])?
            } else {
                self.clone()
            };
            let px = padded.host_cow()?;
            let (t, h, wd) = (padded.shape[2], padded.shape[3], padded.shape[4]);
            let (kt, kh, kw) = (weight.shape[2], weight.shape[3], weight.shape[4]);
            let (unfolded, ot) = host::temporal_unfold(&px, n, c, t, h, wd, kt, stride[0]);
            let (y, oh, ow) = host::conv2d(
                &unfolded,
                &w,
                n * ot,
                c * kt,
                h,
                wd,
                oc,
                kh,
                kw,
                [pad[1], pad[2]],
                [stride[1], stride[2]],
            );
            (
                host::permute(&y, &[n, ot, oc, oh, ow], &[0, 2, 1, 3, 4]),
                vec![n, oc, ot, oh, ow],
            )
        };
        let y = Self::host_only(data, shape);
        match bias {
            Some(b) => y.add_bias(b, 1),
            None => Ok(y),
        }
    }

    pub fn upsample_nearest2d(&self, out_h: usize, out_w: usize) -> Result<CudaTensor> {
        if self.rank() != 4 {
            return Err(msg("upsample_nearest2d NCHW"));
        }
        let (n, c, h, w) = (self.shape[0], self.shape[1], self.shape[2], self.shape[3]);
        if !out_h.is_multiple_of(h) || !out_w.is_multiple_of(w) {
            return Err(msg(format!(
                "upsample_nearest2d needs integer factors: {h}x{w} -> {out_h}x{out_w}"
            )));
        }
        let (fy, fx) = (out_h / h, out_w / w);
        let out_shape = vec![n, c, out_h, out_w];
        #[cfg(feature = "cuda")]
        if let Some(x) = self.dev()? {
            return Self::from_dev_result(
                super::ops::upsample_nearest_device(&x, n * c, h, w, fy, fx)?,
                out_shape,
            );
        }
        Ok(Self::host_only(
            host::upsample_nearest(&self.host_cow()?, n * c, h, w, fy, fx),
            out_shape,
        ))
    }

    /// Embedding lookup for a table kept in host memory: gather the rows on
    /// the host and upload only them. This is input preparation (a prompt's
    /// few hundred rows out of a 250k-row UMT5 vocabulary), so a 4 GB table
    /// never has to occupy device memory. A device table uses the kernel.
    pub fn embedding_rows(&self, indices: &[usize]) -> Result<CudaTensor> {
        #[cfg(feature = "cuda")]
        if self.device.is_some() {
            return self.index_select_rows(indices);
        }
        if self.rank() != 2 {
            return Err(msg("embedding_rows expects [V, D]"));
        }
        let (v, d) = (self.shape[0], self.shape[1]);
        let mut data = Vec::with_capacity(indices.len() * d);
        for &i in indices {
            if i >= v {
                return Err(msg(format!("index {i} out of range {v}")));
            }
            data.extend_from_slice(&self.data[i * d..(i + 1) * d]);
        }
        Self::host_only(data, vec![indices.len(), d]).to_device()
    }

    /// Rows of a `[V, D]` table.
    pub fn index_select_rows(&self, indices: &[usize]) -> Result<CudaTensor> {
        if self.rank() != 2 {
            return Err(msg("index_select_rows expects 2D"));
        }
        let (v, d) = (self.shape[0], self.shape[1]);
        if let Some(&bad) = indices.iter().find(|&&i| i >= v) {
            return Err(msg(format!("index {bad} out of range {v}")));
        }
        let out_shape = vec![indices.len(), d];
        #[cfg(feature = "cuda")]
        if let Some(table) = self.dev()? {
            let idx: Vec<u32> = indices.iter().map(|&i| i as u32).collect();
            return Self::from_dev_result(
                super::ops::index_select_rows_device(&table, d, &idx)?,
                out_shape,
            );
        }
        let host = self.host_cow()?;
        let mut data = Vec::with_capacity(indices.len() * d);
        for &i in indices {
            data.extend_from_slice(&host[i * d..(i + 1) * d]);
        }
        Ok(Self::host_only(data, out_shape))
    }
}

#[cfg(feature = "cuda")]
fn bias_shape(rank: usize, dim: usize, c: usize) -> Vec<usize> {
    let mut s = vec![1; rank];
    s[dim] = c;
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(data: Vec<f32>, shape: &[usize]) -> CudaTensor {
        CudaTensor::from_vec(data, shape.to_vec()).unwrap()
    }

    fn seq(n: usize) -> Vec<f32> {
        (0..n).map(|i| i as f32 * 0.5 - 3.0).collect()
    }

    #[test]
    fn matmul_2d() {
        let a = t(vec![1., 2., 3., 4.], &[2, 2]);
        let b = t(vec![5., 6., 7., 8.], &[2, 2]);
        assert_eq!(a.matmul(&b).unwrap().data, vec![19., 22., 43., 50.]);
    }

    #[test]
    fn repeat_plan_shapes() {
        assert_eq!(repeat_plan(&[2, 6, 4], &[1, 6, 4]), Some((1, 24)));
        assert_eq!(repeat_plan(&[2, 3, 5, 7], &[1, 3, 1, 1]), Some((35, 3)));
        assert_eq!(repeat_plan(&[2, 3, 5], &[5]), Some((1, 5)));
        assert_eq!(repeat_plan(&[2, 3, 5], &[1]), Some((1, 1)));
        assert_eq!(repeat_plan(&[2, 3, 5, 7], &[1, 3, 1, 7]), None);
    }

    #[test]
    fn broadcast_matches_generic() {
        let a = t(seq(2 * 3 * 4), &[2, 3, 4]);
        let b = t(vec![1.0, -2.0, 0.5], &[1, 3, 1]);
        let fast = a.add(&b).unwrap();
        let rsub = b.sub(&a).unwrap();
        for i in 0..24 {
            let bi = (i / 4) % 3;
            assert_eq!(fast.data[i], a.data[i] + b.data[bi]);
            assert_eq!(rsub.data[i], b.data[bi] - a.data[i]);
        }
        // Non-contiguous broadcast goes through the generic path.
        let c = t(vec![1.0, 2.0], &[2, 1, 1]);
        let d = t(vec![10.0, 20.0, 30.0, 40.0], &[1, 1, 4]);
        let g = c.mul(&d).unwrap();
        assert_eq!(g.shape, vec![2, 1, 4]);
        assert_eq!(g.data, vec![10.0, 20.0, 30.0, 40.0, 20.0, 40.0, 60.0, 80.0]);
    }

    #[test]
    fn narrow_cat_pad_any_dim_roundtrip() {
        let x = t(seq(2 * 3 * 4 * 5), &[2, 3, 4, 5]);
        for dim in 0..4 {
            let d = x.shape[dim];
            let a = x.narrow(dim, 0, 1).unwrap();
            let b = x.narrow(dim, 1, d - 1).unwrap();
            let back = CudaTensor::cat(&[&a, &b], dim).unwrap();
            assert_eq!(back.data, x.data, "dim {dim}");
            let p = x.pad_zeros(dim, 2, 1).unwrap();
            assert_eq!(p.narrow(dim, 2, d).unwrap().data, x.data);
            assert!(p.narrow(dim, 0, 2).unwrap().data.iter().all(|&v| v == 0.0));
        }
    }

    #[test]
    fn permute_matches_index_math() {
        let x = t(seq(2 * 3 * 4 * 5 * 2), &[2, 3, 4, 5, 2]);
        let perm = [0, 2, 1, 4, 3];
        let y = x.permute(&perm).unwrap();
        assert_eq!(y.shape, vec![2, 4, 3, 2, 5]);
        let s = strides(&x.shape);
        let so = strides(&y.shape);
        for (i, &v) in y.data.iter().enumerate() {
            let mut rem = i;
            let mut src = 0;
            for k in 0..5 {
                src += (rem / so[k]) * s[perm[k]];
                rem %= so[k];
            }
            assert_eq!(v, x.data[src]);
        }
    }

    #[test]
    fn permute_rank7_matrixgame3_patch_fold_matches_host() {
        // Exact GKE failure shape/perm (MG3 patch embed, 704x1280): rank 7
        // used to fall through to the host-fallback refusal on device. The
        // device plan for it is asserted in `ops::permute_plan_tests`; here
        // the tensor op itself is checked against the host reference.
        let shape = [1, 48, 15, 22, 2, 40, 2];
        let perm = [0, 2, 3, 5, 1, 4, 6];
        let x = t(seq(shape.iter().product()), &shape);
        let y = x.permute(&perm).unwrap();
        assert_eq!(y.shape, vec![1, 15, 22, 40, 48, 2, 2]);
        assert_eq!(y.data, host::permute(&x.data, &shape, &perm));
        // And the rank-7 unpatchify inverse direction.
        let z = y
            .reshape(vec![1, 15, 22, 40, 48, 2, 2])
            .unwrap()
            .permute(&[0, 4, 1, 2, 5, 3, 6])
            .unwrap();
        assert_eq!(z.shape, vec![1, 48, 15, 22, 2, 40, 2]);
        assert_eq!(z.data, x.data);
    }

    #[test]
    fn lincomb_matches_formula() {
        let a = t(vec![1.0, 2.0], &[2]);
        let b = t(vec![3.0, -1.0], &[2]);
        let c = t(vec![0.5, 0.5], &[2]);
        let d = t(vec![2.0, 4.0], &[2]);
        let y = CudaTensor::lincomb(&[(2.0, &a), (-1.0, &b), (4.0, &c), (0.25, &d)]).unwrap();
        assert_eq!(y.data, vec![2.0 - 3.0 + 2.0 + 0.5, 4.0 + 1.0 + 2.0 + 1.0]);
    }

    #[test]
    fn conv3d_reference_matches_naive() {
        let (n, c, tt, h, w, oc) = (1usize, 2usize, 4usize, 5usize, 6usize, 3usize);
        let x = t(seq(n * c * tt * h * w), &[n, c, tt, h, w]);
        let wt = t(
            (0..oc * c * 27)
                .map(|i| ((i * 7) % 11) as f32 * 0.1 - 0.5)
                .collect(),
            &[oc, c, 3, 3, 3],
        );
        let bias = t(vec![0.1, -0.2, 0.3], &[oc]);
        let y = x.conv3d(&wt, Some(&bias), [0, 1, 1], [1, 1, 1]).unwrap();
        assert_eq!(y.shape, vec![n, oc, tt - 2, h, w]);
        for o in 0..oc {
            for ot in 0..tt - 2 {
                for yy in 0..h {
                    for xx in 0..w {
                        let mut acc = bias.data[o];
                        for ci in 0..c {
                            for dt in 0..3 {
                                for dy in 0..3 {
                                    for dx in 0..3 {
                                        let (iy, ix) = (yy + dy, xx + dx);
                                        if iy < 1 || ix < 1 || iy > h || ix > w {
                                            continue;
                                        }
                                        acc += x.data
                                            [((ci * tt + ot + dt) * h + iy - 1) * w + ix - 1]
                                            * wt.data[((o * c + ci) * 3 + dt) * 9 + dy * 3 + dx];
                                    }
                                }
                            }
                        }
                        let got = y.data[((o * (tt - 2) + ot) * h + yy) * w + xx];
                        assert!((got - acc).abs() < 1e-4, "{got} vs {acc}");
                    }
                }
            }
        }
    }

    #[test]
    fn host_mut_and_pin_without_device() {
        let mut x = t(vec![1.0, 2.0], &[2]);
        x.pin_device().unwrap();
        x.host_mut().unwrap()[0] = 5.0;
        assert_eq!(x.host_cow().unwrap().as_ref(), &[5.0, 2.0]);
    }

    #[test]
    fn dtype_defaults_to_f32_and_quantize_matches_half() {
        let x = t(vec![0.1, -3.5, 1e-4, 12.25], &[4]);
        assert_eq!(x.dtype(), TensorDType::F32);
        let y = x.quantize_bf16().unwrap();
        assert_eq!(y.dtype(), TensorDType::Bf16);
        let got = y.host_cow().unwrap();
        for (g, &v) in got.iter().zip(&x.data) {
            assert_eq!(*g, half::bf16::from_f32(v).to_f32());
        }
        let back = y.to_f32_act().unwrap();
        assert_eq!(back.dtype(), TensorDType::F32);
        assert_eq!(&*back.host_cow().unwrap(), &*got);
    }

    #[test]
    fn softmax_non_last_axis() {
        let x = t(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let y = x.softmax(0).unwrap();
        let e = (2.0f32).exp();
        let p = 1.0 / (1.0 + e);
        assert!((y.data[0] - p).abs() < 1e-6 && (y.data[2] - (1.0 - p)).abs() < 1e-6);
    }
}

#[cfg(test)]
mod encoder_op_tests {
    use super::*;

    #[test]
    fn erf_matches_known_values() {
        for (x, want) in [
            (0.0, 0.0),
            (0.1, 0.112_462_916_018_284_9),
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (2.0, 0.995_322_265_018_952_7),
            (3.5, 0.999_999_256_901_627_7),
            (5.0, 0.999_999_999_998_462_5),
        ] {
            assert!(
                (host::erf(x) - want).abs() < 1e-14,
                "erf({x}) = {}",
                host::erf(x)
            );
            assert!((host::erf(-x) + want).abs() < 1e-14, "erf is odd");
        }
        // Phi(1) * 1: the value every GELU table quotes.
        assert!((f64::from(host::gelu_erf(1.0)) - 0.841_344_746_068_542_9).abs() < 1e-7);
        // And it is not the tanh approximation.
        assert!((host::gelu_erf(1.0) - host::gelu_tanh(1.0)).abs() > 1e-5);
    }

    /// HF `apply_rotary_pos_emb`: x * cos + rotate_half(x) * sin, tables built
    /// as cat(freqs, freqs). Written out per element, independently of the op.
    #[test]
    fn rope_half_matches_the_hf_formula_and_passes_the_tail_through() {
        let (b, h, s, d, r) = (2usize, 3usize, 5usize, 8usize, 6usize);
        let x: Vec<f32> = (0..b * h * s * d)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) / 5.0)
            .collect();
        let half = r / 2;
        let (mut cos, mut sin) = (vec![0f32; s * r], vec![0f32; s * r]);
        for p in 0..s {
            for k in 0..half {
                let ang = (p as f32 + 2.0) * 10000f32.powf(-(2.0 * k as f32) / r as f32);
                for j in [k, k + half] {
                    cos[p * r + j] = ang.cos();
                    sin[p * r + j] = ang.sin();
                }
            }
        }
        let xt = CudaTensor::from_vec(x.clone(), vec![b, h, s, d]).unwrap();
        let out = xt
            .rope_half(
                &CudaTensor::from_vec(cos.clone(), vec![s, r]).unwrap(),
                &CudaTensor::from_vec(sin.clone(), vec![s, r]).unwrap(),
            )
            .unwrap();
        let got = out.host_cow().unwrap();
        for bi in 0..b * h {
            for p in 0..s {
                let base = (bi * s + p) * d;
                for j in 0..d {
                    let want = if j >= r {
                        x[base + j]
                    } else {
                        let rot = if j < half {
                            -x[base + j + half]
                        } else {
                            x[base + j - half]
                        };
                        x[base + j] * cos[p * r + j] + rot * sin[p * r + j]
                    };
                    assert!((got[base + j] - want).abs() < 1e-6, "b{bi} p{p} j{j}");
                }
            }
        }
        // A rotation preserves the norm of the rotated channels.
        let n0: f32 = x[..r].iter().map(|v| v * v).sum();
        let n1: f32 = got[..r].iter().map(|v| v * v).sum();
        assert!((n0 - n1).abs() < 1e-4);
        assert!(
            xt.rope_half(&CudaTensor::zeros(&[s, 5]), &CudaTensor::zeros(&[s, 5]))
                .is_err(),
            "odd R"
        );
    }

    #[test]
    fn repeat_kv_is_repeat_interleave_on_heads() {
        let (b, hkv, s, d, rep) = (2usize, 2usize, 3usize, 2usize, 4usize);
        let x: Vec<f32> = (0..b * hkv * s * d).map(|i| i as f32).collect();
        let out = CudaTensor::from_vec(x.clone(), vec![b, hkv, s, d])
            .unwrap()
            .repeat_kv(rep)
            .unwrap();
        assert_eq!(out.shape, vec![b, hkv * rep, s, d]);
        let got = out.host_cow().unwrap();
        for bi in 0..b {
            for ho in 0..hkv * rep {
                for k in 0..s * d {
                    let want = x[(bi * hkv + ho / rep) * s * d + k];
                    assert_eq!(got[(bi * hkv * rep + ho) * s * d + k], want);
                }
            }
        }
    }

    #[test]
    fn snake_and_leaky_relu() {
        let (n, c, l) = (2usize, 3usize, 4usize);
        let x: Vec<f32> = (0..n * c * l).map(|i| (i as f32 - 10.0) / 4.0).collect();
        let alpha = [0.5f32, 1.0, 2.0];
        let inv_beta = [2.0f32, 1.0, 0.25];
        let out = CudaTensor::from_vec(x.clone(), vec![n, c, l])
            .unwrap()
            .snake_beta(
                &CudaTensor::from_vec(alpha.to_vec(), vec![c]).unwrap(),
                &CudaTensor::from_vec(inv_beta.to_vec(), vec![c]).unwrap(),
            )
            .unwrap();
        for (i, (&g, &v)) in out.host_cow().unwrap().iter().zip(&x).enumerate() {
            let ch = (i / l) % c;
            let want = v + inv_beta[ch] * (alpha[ch] * v).sin().powi(2);
            assert!((g - want).abs() < 1e-6);
        }
        let lr = CudaTensor::from_vec(vec![-2.0, 0.0, 3.0], vec![3])
            .unwrap()
            .leaky_relu(0.1);
        assert_eq!(&*lr.host_cow().unwrap(), &[-0.2, 0.0, 3.0]);
    }
}

#[cfg(test)]
mod conv1d_tests {
    use super::*;

    fn seq(n: usize, mul: usize, modulo: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * mul) % modulo) as f32 / modulo as f32 - 0.4)
            .collect()
    }

    fn dot(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum()
    }

    /// PyTorch's documented example shapes, worked by hand.
    #[test]
    fn small_cases_by_hand() {
        let x = CudaTensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0], vec![1, 1, 5]).unwrap();
        let w = CudaTensor::from_vec(vec![1.0, 0.0, -1.0], vec![1, 1, 3]).unwrap();
        // Same padding, dilation 2: reach 5, pad 2.
        let y = x.conv1d(&w, None, 2, 1, 2, 1).unwrap();
        assert_eq!(y.shape, vec![1, 1, 5]);
        assert_eq!(&*y.host_cow().unwrap(), &[-3.0, -4.0, -4.0, 2.0, 3.0]);
        // Stride 2, no padding.
        let y = x.conv1d(&w, None, 0, 2, 1, 1).unwrap();
        assert_eq!(&*y.host_cow().unwrap(), &[-2.0, -2.0]);

        // Transposed, stride 2, kernel [1, 1]: every sample held for two.
        let x3 = CudaTensor::from_vec(vec![1.0, 2.0, 3.0], vec![1, 1, 3]).unwrap();
        let w2 = CudaTensor::from_vec(vec![1.0, 1.0], vec![1, 1, 2]).unwrap();
        let bias = CudaTensor::from_vec(vec![0.5], vec![1]).unwrap();
        let y = x3
            .conv_transpose1d(&w2, Some(&bias), 0, 2, 1, 1, 0)
            .unwrap();
        assert_eq!(&*y.host_cow().unwrap(), &[1.5, 1.5, 2.5, 2.5, 3.5, 3.5]);
        // output_padding appends a position no input reaches: bias only.
        let y = x3
            .conv_transpose1d(&w2, Some(&bias), 0, 2, 1, 1, 1)
            .unwrap();
        assert_eq!(y.shape, vec![1, 1, 7]);
        assert_eq!(y.host_cow().unwrap()[6], 0.5);
        // HiFi-GAN style upsampler: kernel 4, stride 2, padding 1 doubles the length.
        let w4 = CudaTensor::from_vec(vec![1.0; 4], vec![1, 1, 4]).unwrap();
        assert_eq!(
            x3.conv_transpose1d(&w4, None, 1, 2, 1, 1, 0).unwrap().shape,
            vec![1, 1, 6]
        );
    }

    /// A transposed convolution is the adjoint of the convolution with the same
    /// weight: <conv(x), y> = <x, conv_T(y)>. Holds for every stride, dilation,
    /// padding and grouping, and neither side is written in terms of the other.
    #[test]
    fn transpose_is_the_adjoint_of_conv() {
        for (c, oc, k, pad, stride, dil, groups, l) in [
            (
                4usize, 6usize, 3usize, 1usize, 1usize, 1usize, 1usize, 9usize,
            ),
            (4, 6, 4, 1, 2, 1, 2, 10),
            (6, 6, 5, 4, 1, 2, 6, 11),
            (3, 9, 7, 3, 3, 1, 3, 13),
        ] {
            let lo = (l + 2 * pad - dil * (k - 1) - 1) / stride + 1;
            // Pick the output_padding that makes conv_T map length lo back to l.
            let out_pad = l - ((lo - 1) * stride + dil * (k - 1) + 1 - 2 * pad);
            let x = CudaTensor::from_vec(seq(2 * c * l, 7, 31), vec![2, c, l]).unwrap();
            let w =
                CudaTensor::from_vec(seq(oc * (c / groups) * k, 11, 29), vec![oc, c / groups, k])
                    .unwrap();
            let y = CudaTensor::from_vec(seq(2 * oc * lo, 13, 37), vec![2, oc, lo]).unwrap();
            let ax = x.conv1d(&w, None, pad, stride, dil, groups).unwrap();
            assert_eq!(ax.shape, vec![2, oc, lo]);
            let aty = y
                .conv_transpose1d(&w, None, pad, stride, dil, groups, out_pad)
                .unwrap();
            assert_eq!(aty.shape, vec![2, c, l]);
            let lhs = dot(&ax.host_cow().unwrap(), &y.host_cow().unwrap());
            let rhs = dot(&x.host_cow().unwrap(), &aty.host_cow().unwrap());
            assert!(
                (lhs - rhs).abs() < 1e-4 * lhs.abs().max(1.0),
                "c={c} oc={oc} k={k} g={groups}: {lhs} vs {rhs}"
            );
        }
    }

    #[test]
    fn bad_shapes_are_errors() {
        let x = CudaTensor::zeros(&[1, 4, 8]);
        assert!(
            x.conv1d(&CudaTensor::zeros(&[6, 3, 3]), None, 1, 1, 1, 1)
                .is_err(),
            "channel mismatch"
        );
        assert!(
            x.conv1d(&CudaTensor::zeros(&[6, 2, 3]), None, 1, 1, 1, 4)
                .is_err(),
            "groups do not divide"
        );
        assert!(
            x.conv1d(&CudaTensor::zeros(&[6, 4, 3]), None, 0, 1, 8, 1)
                .is_err(),
            "reach exceeds input"
        );
        assert!(x
            .conv_transpose1d(&CudaTensor::zeros(&[3, 2, 3]), None, 0, 1, 1, 1, 0)
            .is_err());
    }
}

#[cfg(test)]
mod vae_op_tests {
    use super::*;
    use crate::rt::ops::PadMode;

    #[test]
    fn pad_modes_match_torch() {
        let x = CudaTensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![1, 2, 3]).unwrap();
        let pad = |mode| {
            x.pad(2, 2, 1, mode)
                .unwrap()
                .host_cow()
                .unwrap()
                .into_owned()
        };
        // torch.nn.functional.pad(x, (2, 1), mode=...)
        assert_eq!(
            pad(PadMode::Reflect),
            vec![3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 6.0, 5.0, 4.0, 5.0, 6.0, 5.0]
        );
        assert_eq!(
            pad(PadMode::Replicate),
            vec![1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0, 5.0, 6.0, 6.0]
        );
        assert_eq!(
            pad(PadMode::Zeros),
            x.pad_zeros(2, 2, 1)
                .unwrap()
                .host_cow()
                .unwrap()
                .into_owned()
        );
        // A middle axis: rows move as whole blocks.
        let rows = x.pad(1, 1, 0, PadMode::Reflect).unwrap();
        assert_eq!(rows.shape, vec![1, 3, 3]);
        assert_eq!(
            &*rows.host_cow().unwrap(),
            &[4.0, 5.0, 6.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
        assert!(
            x.pad(2, 3, 0, PadMode::Reflect).is_err(),
            "reflect needs pad < len"
        );
        assert!(x.pad(2, 3, 0, PadMode::Replicate).is_ok());
    }

    #[test]
    fn group_norm_normalizes_each_group() {
        let (n, c, sp, g) = (2usize, 4usize, 5usize, 2usize);
        let x: Vec<f32> = (0..n * c * sp)
            .map(|i| ((i * 37 % 19) as f32 - 7.0) * 0.3 + (i / (2 * sp)) as f32)
            .collect();
        let xt = CudaTensor::from_vec(x.clone(), vec![n, c, sp]).unwrap();
        let ones = CudaTensor::ones(&[c]);
        let zeros = CudaTensor::zeros(&[c]);
        let y = xt.group_norm(g, &ones, &zeros, 1e-6, false).unwrap();
        let yv = y.host_cow().unwrap();
        for grp in yv.chunks(c / g * sp) {
            let m: f32 = grp.iter().sum::<f32>() / grp.len() as f32;
            let v: f32 = grp.iter().map(|a| (a - m).powi(2)).sum::<f32>() / grp.len() as f32;
            assert!(m.abs() < 1e-5 && (v - 1.0).abs() < 1e-4, "mean {m} var {v}");
        }
        // Affine is per channel, and SiLU is applied after it.
        let w = CudaTensor::from_vec(vec![2.0, 1.0, 0.5, 3.0], vec![c]).unwrap();
        let b = CudaTensor::from_vec(vec![0.1, -0.2, 0.3, 0.0], vec![c]).unwrap();
        let ya = xt.group_norm(g, &w, &b, 1e-6, false).unwrap();
        let ys = xt.group_norm(g, &w, &b, 1e-6, true).unwrap();
        let (wv, bv) = ([2.0f32, 1.0, 0.5, 3.0], [0.1f32, -0.2, 0.3, 0.0]);
        for (i, ((a, s), base)) in ya
            .host_cow()
            .unwrap()
            .iter()
            .zip(ys.host_cow().unwrap().iter())
            .zip(yv.iter())
            .enumerate()
        {
            let ch = (i / sp) % c;
            assert!((a - (base * wv[ch] + bv[ch])).abs() < 1e-5);
            assert!((s - a / (1.0 + (-a).exp())).abs() < 1e-6);
        }
        assert!(xt.group_norm(3, &ones, &zeros, 1e-6, false).is_err());
    }

    /// The in-place LTX steps on the host twin match the schedule
    /// references element for element, conditioned rows included, in both
    /// states; the buffer is the same host allocation across steps.
    #[test]
    fn ltx_steps_inplace_match_references() {
        use fastvideo_models::ltx2::schedule::{
            ltx_ancestral_step_ref, ltx_euler_from_x0_ref, ltx_euler_step_ref,
        };
        fn t(data: Vec<f32>, shape: &[usize]) -> CudaTensor {
            CudaTensor::from_vec(data, shape.to_vec()).unwrap()
        }
        let (rows, width) = (6usize, 4usize);
        let vals = |k: f32, n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((i as f32 * k).sin() * 2.7) + i as f32 * 0.031)
                .collect()
        };
        let (x0, v, noise) = (
            vals(0.37, rows * width),
            vals(0.53, rows * width),
            vals(0.71, rows * width),
        );
        // Rows 0..2 pinned clean (mask 0), rows 4..6 at mask 0.5.
        let clean = vals(0.91, 4 * width);
        let cond = LtxStepConditioning::new(
            vec![
                crate::rt::ops::LtxCondSegment {
                    start: 0,
                    len: 2,
                    mask: 0.0,
                    clean_row: 0,
                },
                crate::rt::ops::LtxCondSegment {
                    start: 4,
                    len: 2,
                    mask: 0.5,
                    clean_row: 2,
                },
            ],
            t(clean.clone(), &[1, 4, width]),
        )
        .unwrap();
        let cond_of = |i: usize| -> Option<(f32, f32)> {
            let (row, col) = (i / width, i % width);
            match row {
                0..=1 => Some((0.0, clean[row * width + col])),
                4..=5 => Some((0.5, clean[(2 + row - 4) * width + col])),
                _ => None,
            }
        };
        for bf16 in [true, false] {
            for (sigma, next) in [(0.909375f32, 0.725f32), (0.421875, 0.0)] {
                let mut x = t(x0.clone(), &[1, rows, width]);
                let ptr = x.data.as_ptr();
                x.euler_step_inplace(
                    &t(v.clone(), &[1, rows, width]),
                    sigma,
                    next,
                    bf16,
                    Some(&cond),
                )
                .unwrap();
                assert_eq!(x.data.as_ptr(), ptr, "same host allocation");
                for (i, &got) in x.data.iter().enumerate() {
                    let want = ltx_euler_step_ref(x0[i], v[i], cond_of(i), sigma, next, bf16);
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "euler bf16={bf16} {sigma}->{next} i={i}"
                    );
                }
                for eta in [1.0f32, 0.0] {
                    let mut x = t(x0.clone(), &[1, rows, width]);
                    x.ancestral_step_inplace(
                        &t(v.clone(), &[1, rows, width]),
                        Some(&t(noise.clone(), &[1, rows, width])),
                        sigma,
                        next,
                        eta,
                        1.0,
                        bf16,
                        Some(&cond),
                    )
                    .unwrap();
                    for (i, &got) in x.data.iter().enumerate() {
                        let want = ltx_ancestral_step_ref(
                            x0[i],
                            v[i],
                            noise[i],
                            cond_of(i),
                            sigma,
                            next,
                            eta,
                            1.0,
                            bf16,
                        );
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "ancestral bf16={bf16} eta={eta} {sigma}->{next} i={i}"
                        );
                    }
                }
                let mut x = t(x0.clone(), &[1, rows, width]);
                x.euler_from_x0_inplace(&t(v.clone(), &[1, rows, width]), sigma, next, bf16)
                    .unwrap();
                for (i, &got) in x.data.iter().enumerate() {
                    let want = ltx_euler_from_x0_ref(x0[i], v[i], sigma, next, bf16);
                    assert_eq!(got.to_bits(), want.to_bits(), "from_x0 bf16={bf16} i={i}");
                }
            }
        }
        // Ancestral eta > 0 without a noise draw is an error, not a fallback.
        let mut x = t(x0.clone(), &[1, rows, width]);
        assert!(x
            .ancestral_step_inplace(
                &t(v, &[1, rows, width]),
                None,
                0.9,
                0.7,
                1.0,
                1.0,
                true,
                None
            )
            .is_err());
    }
}
