//! CUDA device context (cudarc driver + cuBLAS + NVRTC kernels; cuDNN only in
//! a `cudnn-ref` build).

use thiserror::Error;

#[cfg(feature = "cuda")]
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Debug, Error)]
pub enum DeviceError {
    #[error("{0}")]
    Message(String),
    #[cfg(feature = "cuda")]
    #[error(transparent)]
    Cuda(#[from] cudarc::driver::DriverError),
    #[cfg(feature = "cuda")]
    #[error(transparent)]
    Cublas(#[from] cudarc::cublas::result::CublasError),
    #[cfg(feature = "cudnn-ref")]
    #[error(transparent)]
    Cudnn(#[from] cudarc::cudnn::CudnnError),
}

pub type Result<T> = std::result::Result<T, DeviceError>;

/// Floating-point math cuBLAS may use for F32 GEMMs.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmMath {
    /// Plain FP32: the reference (`FASTVIDEO_BF16=0 FASTVIDEO_TF32=0`).
    F32,
    /// TF32 Tensor Core math on F32 buffers (`FASTVIDEO_BF16=0`).
    Tf32,
    /// bfloat16 compute on F32 buffers (default): the same math as upstream's
    /// bf16 autocast, without keeping a second weight copy or casting kernels.
    Bf16,
}

#[cfg(feature = "cuda")]
impl GemmMath {
    pub fn compute_type(self) -> cudarc::cublas::sys::cublasComputeType_t {
        use cudarc::cublas::sys::cublasComputeType_t as C;
        match self {
            GemmMath::F32 => C::CUBLAS_COMPUTE_32F,
            GemmMath::Tf32 => C::CUBLAS_COMPUTE_32F_FAST_TF32,
            GemmMath::Bf16 => C::CUBLAS_COMPUTE_32F_FAST_16BF,
        }
    }
}

#[cfg(feature = "cuda")]
pub struct DeviceContext {
    pub ctx: Arc<cudarc::driver::CudaContext>,
    pub stream: Arc<cudarc::driver::CudaStream>,
    pub cublas: cudarc::cublas::CudaBlas,
    /// The cuDNN handle (`cudnn-ref` builds only: fv-gpucheck's reference).
    #[cfg(feature = "cudnn-ref")]
    pub cudnn: Arc<cudarc::cudnn::Cudnn>,
    pub kernels: super::kernels::KernelFns,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub gemm_math: GemmMath,
    /// Convolution plan caches (cuDNN plans in a `cudnn-ref` build) keyed by
    /// shape, and the shared growable workspace.
    pub conv: Mutex<super::conv::ConvCache>,
}

// cudarc's `Cudnn` and descriptors are `!Send`/`!Sync` (raw handles). This
// crate drives one device from one thread at a time (the SP path gives each
// rank its own context), and the conv cache is behind a `Mutex`.
#[cfg(feature = "cuda")]
unsafe impl Send for DeviceContext {}
#[cfg(feature = "cuda")]
unsafe impl Sync for DeviceContext {}

#[cfg(feature = "cuda")]
impl DeviceContext {
    pub fn new(device_index: usize) -> Result<Self> {
        // A live GPU always runs the device path. `FASTVIDEO_RESIDENT=0` used to
        // route every op to the host reference with a context present; that is
        // a CPU run wearing a GPU banner, so it is refused here instead.
        if !super::resident::residency_enabled() {
            return Err(DeviceError::Message(
                "FASTVIDEO_RESIDENT=0 would run every op on the CPU with a CUDA device live; \
                 unset it (or pass --device cpu for a CPU run)"
                    .into(),
            ));
        }
        refuse_cudnn_knobs()?;
        let ctx = cudarc::driver::CudaContext::new(device_index)?;
        // One stream, synchronized explicitly: per-buffer CudaEvents would add
        // two event objects to every allocation and a record to every launch.
        unsafe { ctx.disable_event_tracking() };
        // Sleep instead of spinning while the host waits on the GPU.
        if let Err(e) = ctx.set_blocking_synchronize() {
            super::log::info(format_args!("blocking synchronize unavailable: {e}"));
        }
        keep_memory_pool(&ctx);
        let (sm_major, sm_minor) = ctx.compute_capability().unwrap_or((0, 0));
        let stream = ctx.default_stream();
        let cublas = cudarc::cublas::CudaBlas::new(stream.clone())?;
        let gemm_math =
            if super::bf16_gemm::bf16_enabled() && super::hopper::is_tensor_core_gpu(sm_major) {
                GemmMath::Bf16
            } else if super::hopper::tf32_enabled() && super::hopper::is_tensor_core_gpu(sm_major) {
                GemmMath::Tf32
            } else {
                GemmMath::F32
            };
        #[cfg(feature = "cudnn-ref")]
        let cudnn = cudarc::cudnn::Cudnn::new(stream.clone())?;
        let (kernels, origin) = super::kernels::KernelFns::load_for(&ctx, sm_major, sm_minor)?;
        let oxide = kernels.oxide_summary();
        super::log::info(format_args!(
            "cuda device={device_index} sm_{sm_major}{sm_minor} kernels={origin:?} gemm={gemm_math:?} resident={} sdpa={} \
             sdpa_chunk={} oxide=[{oxide}] oxide_embedded={}",
            super::resident::residency_enabled(),
            super::sdpa_rule::backend_setting(),
            super::hopper::sdpa_query_chunk(sm_major),
            super::kernels::oxide_cubins().len(),
        ));
        Ok(Self {
            ctx,
            stream,
            cublas,
            #[cfg(feature = "cudnn-ref")]
            cudnn,
            kernels,
            sm_major,
            sm_minor,
            gemm_math,
            conv: Mutex::new(super::conv::ConvCache::default()),
        })
    }

    /// A second context on the same device and CUDA context with a new
    /// non-blocking stream of its own, and its own cuBLAS (and, in a `cudnn-ref`
    /// build, cuDNN) handles on it: loaded kernels are shared, the convolution plan cache starts
    /// empty. What `rt::graph` captures on (the default stream cannot be
    /// captured). Work on it is not ordered with this context's stream:
    /// synchronize at the boundaries.
    pub fn on_new_stream(&self) -> Result<Self> {
        let stream = self.ctx.new_stream()?;
        let cublas = cudarc::cublas::CudaBlas::new(stream.clone())?;
        #[cfg(feature = "cudnn-ref")]
        let cudnn = cudarc::cudnn::Cudnn::new(stream.clone())?;
        Ok(Self {
            ctx: self.ctx.clone(),
            stream,
            cublas,
            #[cfg(feature = "cudnn-ref")]
            cudnn,
            kernels: self.kernels.clone(),
            sm_major: self.sm_major,
            sm_minor: self.sm_minor,
            gemm_math: self.gemm_math,
            conv: Mutex::new(super::conv::ConvCache::default()),
        })
    }

    /// Block until every queued kernel has finished. Timing code must call
    /// this before reading a clock: launches return as soon as they are queued.
    pub fn synchronize(&self) -> Result<()> {
        Ok(self.stream.synchronize()?)
    }
}

/// The cuDNN knobs a build without `cudnn-ref` refuses (ADR-0024 step 3d):
/// `FASTVIDEO_FLASH_KERNEL=cudnn` (or `[kernels] dense_attention = "cudnn"`),
/// `FASTVIDEO_H3_VAE_SDPA=cudnn` and `FASTVIDEO_CONV3D=cudnn|cudnn-bf16|unfold`
/// (the unfold route runs a cuDNN conv2d) or `FASTVIDEO_CONV3D_TIMED=1` (times
/// cuDNN against the others). A silent fallback would let a diagnosis run
/// measure something other than the name it asked for. The message names the
/// knob, its value and the cargo feature.
#[cfg(not(feature = "cudnn-ref"))]
pub fn cudnn_refusal(attn: &str, h3_vae: &str, conv3d: &str, conv3d_timed: bool) -> Option<String> {
    let refuse = |knob: &str, value: &str| {
        Some(format!(
            "{knob}={value} needs cuDNN, which this build does not carry: rebuild with the \
             `cudnn-ref` cargo feature (`fastvideo-cudarc/cudnn-ref`, fv-gpucheck only; ADR-0024 step 3d)"
        ))
    };
    if attn.trim() == "cudnn" {
        return refuse("FASTVIDEO_FLASH_KERNEL", "cudnn");
    }
    if h3_vae.trim() == "cudnn" {
        return refuse("FASTVIDEO_H3_VAE_SDPA", "cudnn");
    }
    if matches!(conv3d.trim(), "cudnn" | "cudnn-bf16" | "unfold") {
        return refuse("FASTVIDEO_CONV3D", conv3d.trim());
    }
    if conv3d_timed {
        return refuse("FASTVIDEO_CONV3D_TIMED", "1");
    }
    None
}

#[cfg(all(feature = "cuda", not(feature = "cudnn-ref")))]
fn refuse_cudnn_knobs() -> Result<()> {
    use fastvideo_models::techniques::kernels::{choice, KernelOp};
    let attn = choice(KernelOp::DenseAttention);
    let h3 = super::envflag::string_flag("FASTVIDEO_H3_VAE_SDPA", "auto");
    let conv = choice(KernelOp::Conv3d);
    let timed = super::envflag::bool_flag("FASTVIDEO_CONV3D_TIMED", false);
    match cudnn_refusal(&attn, &h3, &conv, timed) {
        Some(why) => Err(DeviceError::Message(why)),
        None => Ok(()),
    }
}

#[cfg(feature = "cudnn-ref")]
fn refuse_cudnn_knobs() -> Result<()> {
    Ok(())
}

/// Keep freed device memory in the driver's default pool instead of returning
/// it to the OS: `malloc_async` then acts as a size-bucketed caching allocator
/// across denoise steps.
#[cfg(feature = "cuda")]
fn keep_memory_pool(ctx: &Arc<cudarc::driver::CudaContext>) {
    use cudarc::driver::sys;
    if ctx.bind_to_thread().is_err() {
        return;
    }
    unsafe {
        let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
        if sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device())
            .result()
            .is_err()
            || pool.is_null()
        {
            return;
        }
        let mut threshold = u64::MAX;
        let _ = sys::cuMemPoolSetAttribute(
            pool,
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            (&mut threshold as *mut u64).cast(),
        );
    }
}

/// Return the pool's freed blocks to the OS. The pool is kept hot across
/// denoise steps (`keep_memory_pool`), but a phase change (denoise →
/// VAE decode) has a different allocation shape: on a 48 GiB card the
/// retained denoise blocks plus the tiled decode's peak stage OOM even
/// though each phase fits alone (Kandinsky6 oracle run, 2026-12-19).
/// Trimming at the boundary costs one reallocation ramp in the next
/// phase. No-op without a device.
pub fn trim_memory_pool() {
    #[cfg(feature = "cuda")]
    {
        use cudarc::driver::sys;
        let Some(dev) = global_device() else { return };
        if dev.ctx.bind_to_thread().is_err() {
            return;
        }
        let _ = dev.stream.synchronize();
        unsafe {
            let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
            if sys::cuDeviceGetDefaultMemPool(&mut pool, dev.ctx.cu_device())
                .result()
                .is_err()
                || pool.is_null()
            {
                return;
            }
            let _ = sys::cuMemPoolTrimTo(pool, 0).result();
        }
    }
}

#[cfg(feature = "cuda")]
static GLOBAL_DEVICE: OnceLock<Mutex<Option<Arc<DeviceContext>>>> = OnceLock::new();

/// Bumped whenever the global device changes, so threads can cache the Arc.
#[cfg(feature = "cuda")]
static GLOBAL_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[cfg(feature = "cuda")]
fn global_slot() -> &'static Mutex<Option<Arc<DeviceContext>>> {
    GLOBAL_DEVICE.get_or_init(|| Mutex::new(None))
}

#[cfg(feature = "cuda")]
fn set_global(dev: Option<Arc<DeviceContext>>) {
    *global_slot().lock().expect("device lock") = dev;
    GLOBAL_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(feature = "cuda")]
pub fn set_global_device(ctx: DeviceContext) {
    set_global(Some(Arc::new(ctx)));
    if let Err(e) = apply_device_budget() {
        super::log::info(format_args!("device budget: {e}"));
    }
}

#[cfg(feature = "cuda")]
thread_local! {
    /// Per-thread device override. Every `CudaTensor` op reads its device via
    /// [`global_device`], which checks this before the process-wide default.
    /// Multi-GPU sequence-parallel dispatch (see [`super::sp`]) spawns one OS
    /// thread per rank and sets this to that rank's own `DeviceContext`.
    static THREAD_DEVICE: std::cell::RefCell<Option<Arc<DeviceContext>>> =
        const { std::cell::RefCell::new(None) };

    /// `(generation, device)` snapshot of the global slot, refreshed only when
    /// the generation changes: the per-op lookup is a TLS read, not a mutex.
    static GLOBAL_CACHE: std::cell::RefCell<(u64, Option<Arc<DeviceContext>>)> =
        const { std::cell::RefCell::new((0, None)) };
}

/// Set (or clear, with `None`) the calling thread's device override. Callers
/// must clear it before the thread is reused for unrelated work.
#[cfg(feature = "cuda")]
pub fn set_thread_device(ctx: Option<Arc<DeviceContext>>) {
    THREAD_DEVICE.with(|d| *d.borrow_mut() = ctx);
}

/// [`set_thread_device`] returning the override it replaced, so a scope can
/// put it back (`rt::graph` runs a block on its own stream this way).
#[cfg(feature = "cuda")]
pub fn replace_thread_device(ctx: Option<Arc<DeviceContext>>) -> Option<Arc<DeviceContext>> {
    THREAD_DEVICE.with(|d| std::mem::replace(&mut *d.borrow_mut(), ctx))
}

/// `(free, total)` bytes of the global device, or `None` without one. What a
/// pipeline asks before deciding whether a text encoder can stay resident
/// beside the DiT or has to be streamed.
///
/// Under a device budget ([`device_budget`]) this is the card being emulated:
/// `total` is the budget and `free` is the budget minus what this process
/// (and anything else on the card) already uses, never more than the driver
/// reports. Every auto policy asks here, so each decides as it would on that
/// card.
pub fn free_memory() -> Option<(u64, u64)> {
    let (free, total) = raw_free_memory()?;
    Some(budgeted_free(free, total, ballast_bytes(), device_budget()))
}

/// Total memory of CUDA device `index` without creating a context (a
/// server deciding what to offer before its executor owns the device), capped
/// at [`device_budget`] when one is set. `None` without a driver or device.
pub fn device_total_memory(index: usize) -> Option<u64> {
    #[cfg(feature = "cuda")]
    {
        use cudarc::driver::result;
        result::init().ok()?;
        let dev = result::device::get(i32::try_from(index).ok()?).ok()?;
        let total = unsafe { result::device::total_mem(dev) }.ok()? as u64;
        Some(device_budget().map_or(total, |b| b.min(total)))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = index;
        None
    }
}

/// Name and compute capability `(major, minor)` of CUDA device `index`
/// without creating a context (the startup capability check decides which
/// models this GPU can run before the executor owns it). `None` without a
/// driver or device.
pub fn device_identity(index: usize) -> Option<(String, (i32, i32))> {
    #[cfg(feature = "cuda")]
    {
        use cudarc::driver::{result, sys};
        result::init().ok()?;
        let dev = result::device::get(i32::try_from(index).ok()?).ok()?;
        let attr = |a| unsafe { result::device::get_attribute(dev, a) }.ok();
        let major = attr(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let minor = attr(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        let name = result::device::get_name(dev).unwrap_or_else(|_| format!("cuda:{index}"));
        Some((name, (major, minor)))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = index;
        None
    }
}

/// `(free, total)` as the driver reports them, ballast included.
pub fn raw_free_memory() -> Option<(u64, u64)> {
    #[cfg(feature = "cuda")]
    {
        let dev = global_device()?;
        dev.ctx.bind_to_thread().ok()?;
        let (free, total) = cudarc::driver::result::mem_get_info().ok()?;
        Some((free as u64, total as u64))
    }
    #[cfg(not(feature = "cuda"))]
    {
        None
    }
}

/// `FASTVIDEO_DEVICE_BUDGET_GIB`: decide and run as if the device had only
/// this many GiB (a 96 GB card emulating a 32 GB one).
pub const BUDGET_ENV: &str = "FASTVIDEO_DEVICE_BUDGET_GIB";

/// `None`: not set yet (read the environment). `Some(None)`: explicitly off.
static BUDGET_OVERRIDE: std::sync::Mutex<Option<Option<u64>>> = std::sync::Mutex::new(None);

/// Parse a budget in GiB (fractions allowed): `None` for empty / `0` / `off`.
pub fn parse_budget_gib(v: &str) -> std::result::Result<Option<u64>, String> {
    let v = v.trim();
    if v.is_empty() || v == "0" || v.eq_ignore_ascii_case("off") {
        return Ok(None);
    }
    let gib: f64 = v
        .parse()
        .map_err(|_| format!("{BUDGET_ENV}={v}: expected GiB, e.g. 32 or 31.5"))?;
    if !(gib.is_finite() && gib > 0.0) {
        return Err(format!(
            "{BUDGET_ENV}={v}: expected a positive number of GiB"
        ));
    }
    Ok(Some((gib * (1u64 << 30) as f64) as u64))
}

/// The device budget in bytes: [`set_device_budget`] if called, else
/// [`BUDGET_ENV`]. An unparsable variable is reported once and ignored.
pub fn device_budget() -> Option<u64> {
    if let Some(v) = *BUDGET_OVERRIDE.lock().expect("budget lock") {
        return v;
    }
    static ENV: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| match fastvideo_models::settings::env_var(BUDGET_ENV) {
        Ok(v) => parse_budget_gib(&v).unwrap_or_else(|e| {
            super::log::info(format_args!("{e}; no budget"));
            None
        }),
        Err(_) => None,
    })
}

/// Set (or clear) the budget for this process, overriding the environment
/// (`--device-budget-gib`). Applied to a live device at once.
pub fn set_device_budget(bytes: Option<u64>) -> Result<u64> {
    *BUDGET_OVERRIDE.lock().expect("budget lock") = Some(bytes);
    apply_device_budget()
}

/// `(free, total)` of the emulated card: `total = budget`, `free` = the budget
/// minus what is in use outside the ballast, clamped to what the driver has.
pub fn budgeted_free(free: u64, total: u64, ballast: u64, budget: Option<u64>) -> (u64, u64) {
    let Some(budget) = budget.filter(|&b| b < total) else {
        return (free, total);
    };
    let used = total.saturating_sub(free).saturating_sub(ballast);
    (budget.saturating_sub(used).min(free), budget)
}

/// Device bytes held by the ballast of a budget (not in the pool).
pub fn ballast_bytes() -> u64 {
    BALLAST
        .lock()
        .expect("ballast lock")
        .as_ref()
        .map_or(0, |b| b.bytes)
}

/// Memory taken from the driver so the rest of the process sees only the
/// budget: allocations then fail where they would on the smaller card.
struct Ballast {
    bytes: u64,
    #[cfg(feature = "cuda")]
    ptr: cudarc::driver::sys::CUdeviceptr,
    #[cfg(feature = "cuda")]
    ctx: Arc<cudarc::driver::CudaContext>,
}

impl Drop for Ballast {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        if self.ctx.bind_to_thread().is_ok() {
            let _ = unsafe { cudarc::driver::result::free_sync(self.ptr) };
        }
    }
}

// The pointer is a device address owned by this value alone.
unsafe impl Send for Ballast {}

static BALLAST: std::sync::Mutex<Option<Ballast>> = std::sync::Mutex::new(None);

/// Size the ballast of the global device to the current budget: `total -
/// budget` bytes (as much as is free when less is), outside the allocator
/// pool. No budget, or no device: none. Returns the ballast size.
pub fn apply_device_budget() -> Result<u64> {
    let mut slot = BALLAST.lock().expect("ballast lock");
    // Measure without the old ballast.
    drop(slot.take());
    #[cfg(feature = "cuda")]
    {
        let (Some(budget), Some(dev)) = (device_budget(), global_device()) else {
            return Ok(0);
        };
        let Some((free, total)) = raw_free_memory() else {
            return Ok(0);
        };
        alloc_ballast(&mut slot, dev, budget, free, total)
    }
    #[cfg(not(feature = "cuda"))]
    {
        Ok(0)
    }
}

#[cfg(feature = "cuda")]
fn alloc_ballast(
    slot: &mut Option<Ballast>,
    dev: Arc<DeviceContext>,
    budget: u64,
    free: u64,
    total: u64,
) -> Result<u64> {
    const GIB: f64 = (1u64 << 30) as f64;
    if budget >= total {
        super::log::info(format_args!(
            "device budget {:.2} GiB >= the card's {:.2} GiB: nothing to hold back",
            budget as f64 / GIB,
            total as f64 / GIB
        ));
        return Ok(0);
    }
    // Leave 256 MiB the driver may need for the context's own growth.
    let want = total - budget;
    let bytes = want.min(free.saturating_sub(256 << 20));
    dev.ctx.bind_to_thread()?;
    let ptr = unsafe { cudarc::driver::result::malloc_sync(bytes as usize) }?;
    *slot = Some(Ballast {
        bytes,
        ptr,
        ctx: dev.ctx.clone(),
    });
    super::log::info(format_args!(
        "device budget {:.2} GiB of {:.2} GiB ({BUDGET_ENV}): {:.2} GiB held back{}",
        budget as f64 / GIB,
        total as f64 / GIB,
        bytes as f64 / GIB,
        if bytes < want {
            " (less than asked: the card was not empty; free_memory() still reports the budget)"
        } else {
            ""
        }
    ));
    Ok(bytes)
}

/// Device bytes in use outside the allocator pool (context, cuBLAS/cuDNN
/// workspaces, other processes), the ballast excluded.
pub fn non_pool_bytes() -> Option<u64> {
    let (free, total) = raw_free_memory()?;
    let reserved = pool_usage().map_or(0, |u| u.reserved);
    Some(
        total
            .saturating_sub(free)
            .saturating_sub(ballast_bytes())
            .saturating_sub(reserved),
    )
}

/// The budget check a phase ends with: `Err` names the phase and every term
/// when the pool's peak plus what lives outside the pool exceeds the budget.
pub fn check_budget(
    phase: &str,
    peak_used: u64,
    non_pool: u64,
    budget: Option<u64>,
) -> std::result::Result<(), String> {
    let Some(budget) = budget else {
        return Ok(());
    };
    let peak = peak_used + non_pool;
    if peak <= budget {
        return Ok(());
    }
    const GIB: f64 = (1u64 << 30) as f64;
    Err(format!(
        "device budget exceeded in phase '{phase}': peak {:.2} GiB (allocator peak {:.2} GiB + {:.2} GiB outside the pool) > budget {:.2} GiB ({BUDGET_ENV} / --device-budget-gib); this run would not fit that card",
        peak as f64 / GIB,
        peak_used as f64 / GIB,
        non_pool as f64 / GIB,
        budget as f64 / GIB
    ))
}

#[cfg(feature = "cuda")]
pub fn global_device() -> Option<Arc<DeviceContext>> {
    if let Some(dev) = THREAD_DEVICE.with(|d| d.borrow().clone()) {
        return Some(dev);
    }
    let generation = GLOBAL_GENERATION.load(std::sync::atomic::Ordering::Relaxed);
    GLOBAL_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.0 != generation {
            *cache = (
                generation,
                global_slot().lock().expect("device lock").clone(),
            );
        }
        cache.1.clone()
    })
}

/// True when a live CUDA device is available on this thread. Defined without
/// the `cuda` feature too (always `false`) so callers need no `cfg`.
#[cfg(feature = "cuda")]
pub fn has_live_device() -> bool {
    if THREAD_DEVICE.with(|d| d.borrow().is_some()) {
        return true;
    }
    let generation = GLOBAL_GENERATION.load(std::sync::atomic::Ordering::Relaxed);
    GLOBAL_CACHE.with(|cache| {
        let cache = cache.borrow();
        if cache.0 == generation {
            return cache.1.is_some();
        }
        drop(cache);
        global_device().is_some()
    })
}

#[cfg(not(feature = "cuda"))]
pub fn has_live_device() -> bool {
    false
}

/// Wait for the live device (if any) to finish queued work.
pub fn synchronize() -> Result<()> {
    #[cfg(feature = "cuda")]
    if let Some(dev) = global_device() {
        return dev.synchronize();
    }
    Ok(())
}

/// Bytes of the global device's default memory pool, which every
/// `malloc_async` allocation of this crate comes from. `used_high` /
/// `reserved_high` are high-water marks since the last [`reset_pool_peaks`]
/// (the equivalent of `torch.cuda.max_memory_allocated` / `_reserved`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PoolUsage {
    pub used: u64,
    pub used_high: u64,
    pub reserved: u64,
    pub reserved_high: u64,
}

#[cfg(feature = "cuda")]
fn default_pool() -> Option<cudarc::driver::sys::CUmemoryPool> {
    use cudarc::driver::sys;
    let dev = global_device()?;
    dev.ctx.bind_to_thread().ok()?;
    let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
    unsafe { sys::cuDeviceGetDefaultMemPool(&mut pool, dev.ctx.cu_device()) }
        .result()
        .ok()?;
    (!pool.is_null()).then_some(pool)
}

/// The default pool's counters, or `None` without a live device.
pub fn pool_usage() -> Option<PoolUsage> {
    #[cfg(feature = "cuda")]
    {
        use cudarc::driver::sys::CUmemPool_attribute as A;
        let pool = default_pool()?;
        let get = |attr: A| -> Option<u64> {
            let mut v: u64 = 0;
            unsafe {
                cudarc::driver::sys::cuMemPoolGetAttribute(pool, attr, (&mut v as *mut u64).cast())
            }
            .result()
            .ok()?;
            Some(v)
        };
        Some(PoolUsage {
            used: get(A::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?,
            used_high: get(A::CU_MEMPOOL_ATTR_USED_MEM_HIGH)?,
            reserved: get(A::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?,
            reserved_high: get(A::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH)?,
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        None
    }
}

/// Restart both high-water marks from the current usage.
pub fn reset_pool_peaks() {
    #[cfg(feature = "cuda")]
    if let Some(pool) = default_pool() {
        use cudarc::driver::sys::CUmemPool_attribute as A;
        for attr in [
            A::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
            A::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH,
        ] {
            // Only 0 is accepted: "reset to the current value".
            let mut zero: u64 = 0;
            let _ = unsafe {
                cudarc::driver::sys::cuMemPoolSetAttribute(
                    pool,
                    attr,
                    (&mut zero as *mut u64).cast(),
                )
            };
        }
    }
}

/// Wait for queued work, then hand every freed-but-cached pool byte back to
/// the driver (`torch.cuda.empty_cache()` after a pipeline block). The pool
/// keeps freed memory otherwise (see `keep_memory_pool`), and a model freed
/// in many pieces leaves fragments the next large allocation cannot use.
pub fn trim_pool() -> Result<()> {
    #[cfg(feature = "cuda")]
    super::quant::clear_w8_act_cache();
    synchronize()?;
    #[cfg(feature = "cuda")]
    if let Some(pool) = default_pool() {
        unsafe { cudarc::driver::sys::cuMemPoolTrimTo(pool, 0) }.result()?;
    }
    Ok(())
}

/// Registry of lazily-created `DeviceContext`s keyed by CUDA device index,
/// for multi-GPU dispatch (as opposed to the single process-wide device).
#[cfg(feature = "cuda")]
static DEVICE_REGISTRY: OnceLock<Mutex<std::collections::HashMap<usize, Arc<DeviceContext>>>> =
    OnceLock::new();

#[cfg(feature = "cuda")]
fn device_registry() -> &'static Mutex<std::collections::HashMap<usize, Arc<DeviceContext>>> {
    DEVICE_REGISTRY.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

/// Get-or-create the `DeviceContext` for CUDA device `index`.
#[cfg(feature = "cuda")]
pub fn device_for_index(index: usize) -> Result<Arc<DeviceContext>> {
    let mut reg = device_registry().lock().expect("device registry lock");
    if let Some(dev) = reg.get(&index) {
        return Ok(dev.clone());
    }
    let dev = Arc::new(DeviceContext::new(index)?);
    reg.insert(index, dev.clone());
    Ok(dev)
}

#[cfg(feature = "cuda")]
fn no_device() -> DeviceError {
    DeviceError::Message("no global CUDA device context".into())
}

/// Column-major `cublasGemmStridedBatchedEx` over F32 buffers with the
/// context's [`GemmMath`]. `batch == 1` issues a plain `cublasGemmEx`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_raw(
    dev: &DeviceContext,
    transa: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: cudarc::driver::sys::CUdeviceptr,
    lda: usize,
    stride_a: usize,
    b: cudarc::driver::sys::CUdeviceptr,
    ldb: usize,
    stride_b: usize,
    c: cudarc::driver::sys::CUdeviceptr,
    ldc: usize,
    stride_c: usize,
    batch: usize,
) -> Result<()> {
    let r32 = cudarc::cublas::sys::cudaDataType_t::CUDA_R_32F;
    gemm_raw_ty(
        dev, transa, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, c, ldc, stride_c, batch,
        r32, None,
    )
}

/// [`gemm_raw`] with the A/B element type spelled out (C stays F32). bf16
/// inputs cost nothing numerically under `GemmMath::Bf16`, which already
/// rounds F32 operands to bf16 for the tensor-core op.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_raw_ty(
    dev: &DeviceContext,
    transa: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: cudarc::driver::sys::CUdeviceptr,
    lda: usize,
    stride_a: usize,
    b: cudarc::driver::sys::CUdeviceptr,
    ldb: usize,
    stride_b: usize,
    c: cudarc::driver::sys::CUdeviceptr,
    ldc: usize,
    stride_c: usize,
    batch: usize,
    ab_ty: cudarc::cublas::sys::cudaDataType_t,
    math: Option<GemmMath>,
) -> Result<()> {
    use cudarc::cublas::sys;
    let op_a = if transa {
        sys::cublasOperation_t::CUBLAS_OP_T
    } else {
        sys::cublasOperation_t::CUBLAS_OP_N
    };
    let beta = 0.0f32;
    let r32 = sys::cudaDataType_t::CUDA_R_32F;
    let algo = sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP;
    let compute = math.unwrap_or(dev.gemm_math).compute_type();
    if batch == 1 {
        cudarc::cublas::result::gemm_ex(
            *dev.cublas.handle(),
            op_a,
            sys::cublasOperation_t::CUBLAS_OP_N,
            m as i32,
            n as i32,
            k as i32,
            (&alpha as *const f32).cast(),
            a as *const _,
            ab_ty,
            lda as i32,
            b as *const _,
            ab_ty,
            ldb as i32,
            (&beta as *const f32).cast(),
            c as *mut _,
            r32,
            ldc as i32,
            compute,
            algo,
        )?;
    } else {
        cudarc::cublas::result::gemm_strided_batched_ex(
            *dev.cublas.handle(),
            op_a,
            sys::cublasOperation_t::CUBLAS_OP_N,
            m as i32,
            n as i32,
            k as i32,
            (&alpha as *const f32).cast(),
            a as *const _,
            ab_ty,
            lda as i32,
            stride_a as i64,
            b as *const _,
            ab_ty,
            ldb as i32,
            stride_b as i64,
            (&beta as *const f32).cast(),
            c as *mut _,
            r32,
            ldc as i32,
            stride_c as i64,
            batch as i32,
            compute,
            algo,
        )?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn size_check(what: &str, ok: bool, detail: impl FnOnce() -> String) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(DeviceError::Message(format!(
            "{what} size mismatch: {}",
            detail()
        )))
    }
}

/// Row-major `(m, k) @ (k, n) -> (m, n)` on device buffers.
#[cfg(feature = "cuda")]
pub fn matmul_2d_f32_device(
    a: &cudarc::driver::CudaSlice<f32>,
    b: &cudarc::driver::CudaSlice<f32>,
    out: &mut cudarc::driver::CudaSlice<f32>,
    m: usize,
    k: usize,
    n: usize,
) -> Result<()> {
    matmul_2d_strided_batched(a, b, out, 1, m, k, n)
}

/// `X [m,k] @ W^T` where `W` is row-major `[n, k]` (Linear weight).
#[cfg(feature = "cuda")]
pub fn matmul_linear_wt_device(
    x: &cudarc::driver::CudaSlice<f32>,
    w: &cudarc::driver::CudaSlice<f32>,
    out: &mut cudarc::driver::CudaSlice<f32>,
    m: usize,
    k: usize,
    n: usize,
) -> Result<()> {
    use cudarc::driver::{DevicePtr, DevicePtrMut};
    let dev = global_device().ok_or_else(no_device)?;
    size_check(
        "matmul_linear_wt",
        x.len() == m * k && w.len() == n * k && out.len() == m * n,
        || {
            format!(
                "x={} w={} out={} m={m} k={k} n={n}",
                x.len(),
                w.len(),
                out.len()
            )
        },
    )?;
    let (wp, _rw) = w.device_ptr(&dev.stream);
    let (xp, _rx) = x.device_ptr(&dev.stream);
    let (cp, _rc) = out.device_ptr_mut(&dev.stream);
    unsafe { gemm_raw(&dev, true, n, m, k, 1.0, wp, k, 0, xp, k, 0, cp, n, 0, 1) }
}

/// [`matmul_linear_wt_device`] with an explicit [`GemmMath`] instead of the
/// context's (math-mode probes).
#[cfg(feature = "cuda")]
pub fn matmul_linear_wt_math(
    x: &cudarc::driver::CudaSlice<f32>,
    w: &cudarc::driver::CudaSlice<f32>,
    out: &mut cudarc::driver::CudaSlice<f32>,
    m: usize,
    k: usize,
    n: usize,
    math: GemmMath,
) -> Result<()> {
    use cudarc::cublas::sys;
    use cudarc::driver::{DevicePtr, DevicePtrMut};
    let dev = global_device().ok_or_else(no_device)?;
    size_check(
        "matmul_linear_wt_math",
        x.len() == m * k && w.len() == n * k && out.len() == m * n,
        || {
            format!(
                "x={} w={} out={} m={m} k={k} n={n}",
                x.len(),
                w.len(),
                out.len()
            )
        },
    )?;
    let (wp, _rw) = w.device_ptr(&dev.stream);
    let (xp, _rx) = x.device_ptr(&dev.stream);
    let (cp, _rc) = out.device_ptr_mut(&dev.stream);
    let (alpha, beta) = (1.0f32, 0.0f32);
    let r32 = sys::cudaDataType_t::CUDA_R_32F;
    unsafe {
        cudarc::cublas::result::gemm_ex(
            *dev.cublas.handle(),
            sys::cublasOperation_t::CUBLAS_OP_T,
            sys::cublasOperation_t::CUBLAS_OP_N,
            n as i32,
            m as i32,
            k as i32,
            (&alpha as *const f32).cast(),
            wp as *const _,
            r32,
            k as i32,
            xp as *const _,
            r32,
            k as i32,
            (&beta as *const f32).cast(),
            cp as *mut _,
            r32,
            n as i32,
            math.compute_type(),
            sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        )?;
    }
    Ok(())
}

/// `X [m,k] @ W^T` with bfloat16 buffers throughout (the PyTorch bf16 linear:
/// 16BF A/B/C, `CUBLAS_COMPUTE_32F` scaling).
#[cfg(feature = "cuda")]
pub fn matmul_linear_wt_bf16(
    x: &cudarc::driver::CudaSlice<half::bf16>,
    w: &cudarc::driver::CudaSlice<half::bf16>,
    out: &mut cudarc::driver::CudaSlice<half::bf16>,
    m: usize,
    k: usize,
    n: usize,
) -> Result<()> {
    matmul_linear_wt_bf16_beta(x, w, out, m, k, n, 0.0)
}

/// [`matmul_linear_wt_bf16`] accumulating into `out`: `out = X @ W^T + out`
/// (cuBLAS `beta = 1`, the bf16 `out` read and written once, f32 inside the
/// kernel). The up-projection of an unmerged low-rank branch
/// (`rt::nn::Linear::attach_branch`) adds `B (A x)` into the linear's bf16
/// output this way.
#[cfg(feature = "cuda")]
pub fn matmul_linear_wt_bf16_acc(
    x: &cudarc::driver::CudaSlice<half::bf16>,
    w: &cudarc::driver::CudaSlice<half::bf16>,
    out: &mut cudarc::driver::CudaSlice<half::bf16>,
    m: usize,
    k: usize,
    n: usize,
) -> Result<()> {
    matmul_linear_wt_bf16_beta(x, w, out, m, k, n, 1.0)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn matmul_linear_wt_bf16_beta(
    x: &cudarc::driver::CudaSlice<half::bf16>,
    w: &cudarc::driver::CudaSlice<half::bf16>,
    out: &mut cudarc::driver::CudaSlice<half::bf16>,
    m: usize,
    k: usize,
    n: usize,
    beta: f32,
) -> Result<()> {
    use cudarc::cublas::sys;
    use cudarc::driver::{DevicePtr, DevicePtrMut};
    let dev = global_device().ok_or_else(no_device)?;
    size_check(
        "matmul_linear_wt_bf16",
        x.len() == m * k && w.len() == n * k && out.len() == m * n,
        || {
            format!(
                "x={} w={} out={} m={m} k={k} n={n}",
                x.len(),
                w.len(),
                out.len()
            )
        },
    )?;
    let (wp, _rw) = w.device_ptr(&dev.stream);
    let (xp, _rx) = x.device_ptr(&dev.stream);
    let (cp, _rc) = out.device_ptr_mut(&dev.stream);
    let alpha = 1.0f32;
    let bf = sys::cudaDataType_t::CUDA_R_16BF;
    unsafe {
        cudarc::cublas::result::gemm_ex(
            *dev.cublas.handle(),
            sys::cublasOperation_t::CUBLAS_OP_T,
            sys::cublasOperation_t::CUBLAS_OP_N,
            n as i32,
            m as i32,
            k as i32,
            (&alpha as *const f32).cast(),
            wp as *const _,
            bf,
            k as i32,
            xp as *const _,
            bf,
            k as i32,
            (&beta as *const f32).cast(),
            cp as *mut _,
            bf,
            n as i32,
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        )?;
    }
    Ok(())
}

/// `out = X @ W^T + out` with bfloat16 `x` / `w` and an f32 `out` (16BF A/B,
/// 32F C, `CUBLAS_COMPUTE_32F`, `beta = 1`): the up-projection of an
/// unmerged low-rank branch added into a linear's f32 output.
#[cfg(feature = "cuda")]
pub fn matmul_linear_wt_bf16_f32_acc(
    x: &cudarc::driver::CudaSlice<half::bf16>,
    w: &cudarc::driver::CudaSlice<half::bf16>,
    out: &mut cudarc::driver::CudaSlice<f32>,
    m: usize,
    k: usize,
    n: usize,
) -> Result<()> {
    use cudarc::cublas::sys;
    use cudarc::driver::{DevicePtr, DevicePtrMut};
    let dev = global_device().ok_or_else(no_device)?;
    size_check(
        "matmul_linear_wt_bf16_f32_acc",
        x.len() == m * k && w.len() == n * k && out.len() == m * n,
        || {
            format!(
                "x={} w={} out={} m={m} k={k} n={n}",
                x.len(),
                w.len(),
                out.len()
            )
        },
    )?;
    let (wp, _rw) = w.device_ptr(&dev.stream);
    let (xp, _rx) = x.device_ptr(&dev.stream);
    let (cp, _rc) = out.device_ptr_mut(&dev.stream);
    let (alpha, beta) = (1.0f32, 1.0f32);
    let bf = sys::cudaDataType_t::CUDA_R_16BF;
    let r32 = sys::cudaDataType_t::CUDA_R_32F;
    unsafe {
        cudarc::cublas::result::gemm_ex(
            *dev.cublas.handle(),
            sys::cublasOperation_t::CUBLAS_OP_T,
            sys::cublasOperation_t::CUBLAS_OP_N,
            n as i32,
            m as i32,
            k as i32,
            (&alpha as *const f32).cast(),
            wp as *const _,
            bf,
            k as i32,
            xp as *const _,
            bf,
            k as i32,
            (&beta as *const f32).cast(),
            cp as *mut _,
            r32,
            n as i32,
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        )?;
    }
    Ok(())
}

/// Strided-batched `X [batch,m,k] @ W^T * scale` where each `W` tile is row-major
/// `[n,k]`: attention scores `Q @ K^T` with `batch = B*H`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn matmul_linear_wt_strided_batched(
    x: &cudarc::driver::CudaSlice<f32>,
    w: &cudarc::driver::CudaSlice<f32>,
    out: &mut cudarc::driver::CudaSlice<f32>,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    scale: f32,
) -> Result<()> {
    use cudarc::driver::{DevicePtr, DevicePtrMut};
    let dev = global_device().ok_or_else(no_device)?;
    size_check(
        "strided wt gemm",
        x.len() == batch * m * k && w.len() == batch * n * k && out.len() == batch * m * n,
        || {
            format!(
                "x={} w={} out={} batch={batch} m={m} k={k} n={n}",
                x.len(),
                w.len(),
                out.len()
            )
        },
    )?;
    let (wp, _rw) = w.device_ptr(&dev.stream);
    let (xp, _rx) = x.device_ptr(&dev.stream);
    let (cp, _rc) = out.device_ptr_mut(&dev.stream);
    unsafe {
        gemm_raw(
            &dev,
            true,
            n,
            m,
            k,
            scale,
            wp,
            k,
            n * k,
            xp,
            k,
            m * k,
            cp,
            n,
            m * n,
            batch,
        )
    }
}

/// [`matmul_linear_wt_strided_batched`] pinned to F32 math regardless of the
/// context's [`GemmMath`]. VSA's coarse scores decide which tiles the fine
/// stage attends to, and that choice is discrete: letting bf16 rounding flip a
/// near-tie changes the output far more than the rounding itself.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn matmul_linear_wt_strided_batched_f32(
    x: &cudarc::driver::CudaSlice<f32>,
    w: &cudarc::driver::CudaSlice<f32>,
    out: &mut cudarc::driver::CudaSlice<f32>,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    scale: f32,
) -> Result<()> {
    use cudarc::driver::{DevicePtr, DevicePtrMut};
    let dev = global_device().ok_or_else(no_device)?;
    size_check(
        "strided wt gemm (f32-pinned)",
        x.len() == batch * m * k && w.len() == batch * n * k && out.len() == batch * m * n,
        || {
            format!(
                "x={} w={} out={} batch={batch} m={m} k={k} n={n}",
                x.len(),
                w.len(),
                out.len()
            )
        },
    )?;
    let (wp, _rw) = w.device_ptr(&dev.stream);
    let (xp, _rx) = x.device_ptr(&dev.stream);
    let (cp, _rc) = out.device_ptr_mut(&dev.stream);
    let r32 = cudarc::cublas::sys::cudaDataType_t::CUDA_R_32F;
    unsafe {
        gemm_raw_ty(
            &dev,
            true,
            n,
            m,
            k,
            scale,
            wp,
            k,
            n * k,
            xp,
            k,
            m * k,
            cp,
            n,
            m * n,
            batch,
            r32,
            Some(GemmMath::F32),
        )
    }
}

/// [`matmul_2d_strided_batched`] pinned to F32 math, for VSA's coarse `P @ V`.
#[cfg(feature = "cuda")]
pub fn matmul_2d_strided_batched_f32(
    a: &cudarc::driver::CudaSlice<f32>,
    b: &cudarc::driver::CudaSlice<f32>,
    out: &mut cudarc::driver::CudaSlice<f32>,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Result<()> {
    use cudarc::driver::{DevicePtr, DevicePtrMut};
    let dev = global_device().ok_or_else(no_device)?;
    size_check(
        "strided gemm (f32-pinned)",
        a.len() == batch * m * k && b.len() == batch * k * n && out.len() == batch * m * n,
        || {
            format!(
                "a={} b={} out={} batch={batch} ({m},{k})@({k},{n})",
                a.len(),
                b.len(),
                out.len()
            )
        },
    )?;
    let (bp, _rb) = b.device_ptr(&dev.stream);
    let (ap, _ra) = a.device_ptr(&dev.stream);
    let (cp, _rc) = out.device_ptr_mut(&dev.stream);
    let r32 = cudarc::cublas::sys::cudaDataType_t::CUDA_R_32F;
    unsafe {
        gemm_raw_ty(
            &dev,
            false,
            n,
            m,
            k,
            1.0,
            bp,
            n,
            k * n,
            ap,
            k,
            m * k,
            cp,
            n,
            m * n,
            batch,
            r32,
            Some(GemmMath::F32),
        )
    }
}

/// [`matmul_linear_wt_strided_batched`] with bf16 operands and an F32 result:
/// VSA's `Q @ K^T` over gathered tiles.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn matmul_linear_wt_strided_batched_bf16(
    x: &cudarc::driver::CudaSlice<half::bf16>,
    w: &cudarc::driver::CudaSlice<half::bf16>,
    out: &mut cudarc::driver::CudaSlice<f32>,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    scale: f32,
) -> Result<()> {
    use cudarc::driver::{DevicePtr, DevicePtrMut};
    let dev = global_device().ok_or_else(no_device)?;
    size_check(
        "strided wt gemm (bf16)",
        x.len() == batch * m * k && w.len() == batch * n * k && out.len() == batch * m * n,
        || {
            format!(
                "x={} w={} out={} batch={batch} m={m} k={k} n={n}",
                x.len(),
                w.len(),
                out.len()
            )
        },
    )?;
    let (wp, _rw) = w.device_ptr(&dev.stream);
    let (xp, _rx) = x.device_ptr(&dev.stream);
    let (cp, _rc) = out.device_ptr_mut(&dev.stream);
    let bf = cudarc::cublas::sys::cudaDataType_t::CUDA_R_16BF;
    unsafe {
        gemm_raw_ty(
            &dev,
            true,
            n,
            m,
            k,
            scale,
            wp,
            k,
            n * k,
            xp,
            k,
            m * k,
            cp,
            n,
            m * n,
            batch,
            bf,
            None,
        )
    }
}

/// Strided-batched row-major `(m,k) @ (k,n)` over `batch` tiles (attention `P @ V`).
#[cfg(feature = "cuda")]
pub fn matmul_2d_strided_batched(
    a: &cudarc::driver::CudaSlice<f32>,
    b: &cudarc::driver::CudaSlice<f32>,
    out: &mut cudarc::driver::CudaSlice<f32>,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Result<()> {
    use cudarc::driver::{DevicePtr, DevicePtrMut};
    let dev = global_device().ok_or_else(no_device)?;
    size_check(
        "strided gemm",
        a.len() == batch * m * k && b.len() == batch * k * n && out.len() == batch * m * n,
        || {
            format!(
                "a={} b={} out={} batch={batch} ({m},{k})@({k},{n})",
                a.len(),
                b.len(),
                out.len()
            )
        },
    )?;
    let (bp, _rb) = b.device_ptr(&dev.stream);
    let (ap, _ra) = a.device_ptr(&dev.stream);
    let (cp, _rc) = out.device_ptr_mut(&dev.stream);
    unsafe {
        gemm_raw(
            &dev,
            false,
            n,
            m,
            k,
            1.0,
            bp,
            n,
            k * n,
            ap,
            k,
            m * k,
            cp,
            n,
            m * n,
            batch,
        )
    }
}

/// `W [oc, ic] @ X [ic, s]` repeated over `batch` inputs with one shared `W`
/// (stride 0): 1×1 convolutions over channel-first activations, no permute.
#[cfg(feature = "cuda")]
pub fn matmul_shared_left(
    w: &cudarc::driver::CudaSlice<f32>,
    x: &cudarc::driver::CudaSlice<f32>,
    out: &mut cudarc::driver::CudaSlice<f32>,
    batch: usize,
    oc: usize,
    ic: usize,
    s: usize,
) -> Result<()> {
    use cudarc::driver::{DevicePtr, DevicePtrMut};
    let dev = global_device().ok_or_else(no_device)?;
    size_check(
        "shared-left gemm",
        w.len() == oc * ic && x.len() == batch * ic * s && out.len() == batch * oc * s,
        || {
            format!(
                "w={} x={} out={} batch={batch} oc={oc} ic={ic} s={s}",
                w.len(),
                x.len(),
                out.len()
            )
        },
    )?;
    let (xp, _rx) = x.device_ptr(&dev.stream);
    let (wp, _rw) = w.device_ptr(&dev.stream);
    let (cp, _rc) = out.device_ptr_mut(&dev.stream);
    // Column-major: C[s×oc] = X[s×ic] * W[ic×oc]; W is shared (stride 0).
    unsafe {
        gemm_raw(
            &dev,
            false,
            s,
            oc,
            ic,
            1.0,
            xp,
            s,
            ic * s,
            wp,
            ic,
            0,
            cp,
            s,
            oc * s,
            batch,
        )
    }
}

/// Minimum element count a strided-batched view needs: `batch` tiles of
/// `per_batch_len` elements each, `outer_stride` elements apart.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn strided_view_required_len(batch: usize, outer_stride: usize, per_batch_len: usize) -> usize {
    batch.saturating_sub(1) * outer_stride + per_batch_len
}

/// Chunked-attention variant of [`matmul_linear_wt_strided_batched`]: `x` is
/// a view into a larger `[batch, outer_rows, k]` buffer with `outer_stride_x`
/// elements between consecutive batches, so a query chunk is addressed in
/// place with no gather copy.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn matmul_linear_wt_strided_batched_x_view(
    x: &cudarc::driver::CudaView<'_, f32>,
    outer_stride_x: usize,
    w: &cudarc::driver::CudaSlice<f32>,
    out: &mut cudarc::driver::CudaSlice<f32>,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    scale: f32,
) -> Result<()> {
    use cudarc::driver::{DevicePtr, DevicePtrMut};
    let dev = global_device().ok_or_else(no_device)?;
    let x_required = strided_view_required_len(batch, outer_stride_x, m * k);
    size_check(
        "strided wt gemm (x-view)",
        x.len() >= x_required && w.len() == batch * n * k && out.len() == batch * m * n,
        || {
            format!(
                "x={} (need >= {x_required}) w={} out={} batch={batch} m={m} k={k} n={n}",
                x.len(),
                w.len(),
                out.len()
            )
        },
    )?;
    let (wp, _rw) = w.device_ptr(&dev.stream);
    let (xp, _rx) = x.device_ptr(&dev.stream);
    let (cp, _rc) = out.device_ptr_mut(&dev.stream);
    unsafe {
        gemm_raw(
            &dev,
            true,
            n,
            m,
            k,
            scale,
            wp,
            k,
            n * k,
            xp,
            k,
            outer_stride_x,
            cp,
            n,
            m * n,
            batch,
        )
    }
}

/// Chunked-attention variant of [`matmul_2d_strided_batched`]: `out` is a view
/// into a larger `[batch, outer_rows, n]` buffer, so a chunk's `P@V` lands in
/// place with no scatter copy.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn matmul_2d_strided_batched_out_view(
    a: &cudarc::driver::CudaSlice<f32>,
    b: &cudarc::driver::CudaSlice<f32>,
    out: &mut cudarc::driver::CudaViewMut<'_, f32>,
    outer_stride_c: usize,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Result<()> {
    use cudarc::driver::{DevicePtr, DevicePtrMut};
    let dev = global_device().ok_or_else(no_device)?;
    let out_required = strided_view_required_len(batch, outer_stride_c, m * n);
    size_check(
        "strided gemm (out-view)",
        a.len() == batch * m * k && b.len() == batch * k * n && out.len() >= out_required,
        || {
            format!(
                "a={} b={} out={} (need >= {out_required}) batch={batch} ({m},{k})@({k},{n})",
                a.len(),
                b.len(),
                out.len()
            )
        },
    )?;
    let (bp, _rb) = b.device_ptr(&dev.stream);
    let (ap, _ra) = a.device_ptr(&dev.stream);
    let (cp, _rc) = out.device_ptr_mut(&dev.stream);
    unsafe {
        gemm_raw(
            &dev,
            false,
            n,
            m,
            k,
            1.0,
            bp,
            n,
            k * n,
            ap,
            k,
            m * k,
            cp,
            n,
            outer_stride_c,
            batch,
        )
    }
}

/// Attention `P [batch,m,k] @ V [batch,k,n]` with bfloat16 operands and an F32
/// result: the `P@V` half of dense SDPA once the probabilities are stored as
/// bf16.
#[cfg(feature = "cuda")]
pub fn matmul_2d_strided_batched_bf16(
    a: &cudarc::driver::CudaSlice<half::bf16>,
    b: &cudarc::driver::CudaSlice<half::bf16>,
    out: &mut cudarc::driver::CudaSlice<f32>,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Result<()> {
    use cudarc::driver::{DevicePtr, DevicePtrMut};
    let dev = global_device().ok_or_else(no_device)?;
    size_check(
        "strided gemm (bf16)",
        a.len() == batch * m * k && b.len() == batch * k * n && out.len() == batch * m * n,
        || {
            format!(
                "a={} b={} out={} batch={batch} ({m},{k})@({k},{n})",
                a.len(),
                b.len(),
                out.len()
            )
        },
    )?;
    let (bp, _rb) = b.device_ptr(&dev.stream);
    let (ap, _ra) = a.device_ptr(&dev.stream);
    let (cp, _rc) = out.device_ptr_mut(&dev.stream);
    let bf = cudarc::cublas::sys::cudaDataType_t::CUDA_R_16BF;
    unsafe {
        gemm_raw_ty(
            &dev,
            false,
            n,
            m,
            k,
            1.0,
            bp,
            n,
            k * n,
            ap,
            k,
            m * k,
            cp,
            n,
            m * n,
            batch,
            bf,
            None,
        )
    }
}

/// [`matmul_2d_strided_batched_bf16`] writing into a strided view of a larger
/// output (the chunked attention path).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn matmul_2d_strided_batched_out_view_bf16(
    a: &cudarc::driver::CudaSlice<half::bf16>,
    b: &cudarc::driver::CudaSlice<half::bf16>,
    out: &mut cudarc::driver::CudaViewMut<'_, f32>,
    outer_stride_c: usize,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Result<()> {
    use cudarc::driver::{DevicePtr, DevicePtrMut};
    let dev = global_device().ok_or_else(no_device)?;
    let out_required = strided_view_required_len(batch, outer_stride_c, m * n);
    size_check(
        "strided gemm (bf16, out-view)",
        a.len() == batch * m * k && b.len() == batch * k * n && out.len() >= out_required,
        || {
            format!(
                "a={} b={} out={} (need >= {out_required}) batch={batch} ({m},{k})@({k},{n})",
                a.len(),
                b.len(),
                out.len()
            )
        },
    )?;
    let (bp, _rb) = b.device_ptr(&dev.stream);
    let (ap, _ra) = a.device_ptr(&dev.stream);
    let (cp, _rc) = out.device_ptr_mut(&dev.stream);
    let bf = cudarc::cublas::sys::cudaDataType_t::CUDA_R_16BF;
    unsafe {
        gemm_raw_ty(
            &dev,
            false,
            n,
            m,
            k,
            1.0,
            bp,
            n,
            k * n,
            ap,
            k,
            m * k,
            cp,
            n,
            outer_stride_c,
            batch,
            bf,
            None,
        )
    }
}

/// Resolve device from CLI spec (`cpu`, `cuda`, `cuda:0`).
pub fn resolve_device(spec: &str) -> Result<()> {
    let s = spec.trim().to_ascii_lowercase();
    #[cfg(feature = "cuda")]
    {
        if s == "cpu" {
            set_global(None);
            super::log::info(format_args!("device=cpu (no global CUDA context)"));
            return Ok(());
        }
        if s == "cuda" || s == "cuda:0" {
            set_global_device(DeviceContext::new(0)?);
            return Ok(());
        }
        if let Some(rest) = s.strip_prefix("cuda:") {
            let idx: usize = rest
                .parse()
                .map_err(|_| DeviceError::Message(format!("invalid cuda device `{spec}`")))?;
            set_global_device(DeviceContext::new(idx)?);
            return Ok(());
        }
        Err(DeviceError::Message(format!(
            "unknown device `{spec}` (expected cpu, cuda, or cuda:N)"
        )))
    }
    #[cfg(not(feature = "cuda"))]
    {
        if s.starts_with("cuda") {
            return Err(DeviceError::Message(
                "CUDA requested but fastvideo-cudarc was built without `--features cuda`".into(),
            ));
        }
        super::log::info(format_args!("device={spec} (cuda feature off)"));
        Ok(())
    }
}

#[cfg(test)]
mod strided_view_tests {
    use super::strided_view_required_len;

    /// Replays `attn::device_dense_sdpa`'s chunked loop on the index
    /// arithmetic only: every offset-view read of `Q` and write of `out` must
    /// stay inside the real buffer, for chunks that do and don't divide `sq`.
    fn assert_chunk_loop_stays_in_bounds(bh: usize, sq: usize, d: usize, chunk: usize) {
        let buf_len = bh * sq * d;
        let mut start = 0usize;
        let mut iterations = 0usize;
        while start < sq {
            let qlen = chunk.min(sq - start);
            assert!(qlen > 0);
            let required = strided_view_required_len(bh, sq * d, qlen * d);
            assert!(
                start * d + required <= buf_len,
                "view out of bounds: start={start} qlen={qlen} sq={sq} bh={bh} d={d}"
            );
            start += qlen;
            iterations += 1;
            assert!(iterations <= sq + 1, "loop did not terminate");
        }
        assert_eq!(start, sq);
    }

    #[test]
    fn chunk_evenly_divides_sequence() {
        assert_chunk_loop_stays_in_bounds(4, 1024, 64, 256);
    }

    #[test]
    fn chunk_does_not_evenly_divide_sequence() {
        assert_chunk_loop_stays_in_bounds(4, 1000, 64, 256);
    }

    #[test]
    fn chunk_larger_than_sequence_is_one_iteration() {
        assert_chunk_loop_stays_in_bounds(2, 100, 128, 1024);
    }

    #[test]
    fn many_batch_heads_small_chunk() {
        assert_chunk_loop_stays_in_bounds(40, 4097, 64, 64);
    }
}

#[cfg(all(test, not(feature = "cudnn-ref")))]
mod tests {
    use super::cudnn_refusal;

    #[test]
    fn cudnn_knobs_are_refused_naming_the_feature() {
        for (attn, h3, conv, timed, knob) in [
            (
                "cudnn",
                "auto",
                "auto",
                false,
                "FASTVIDEO_FLASH_KERNEL=cudnn",
            ),
            (
                "auto",
                "cudnn",
                "auto",
                false,
                "FASTVIDEO_H3_VAE_SDPA=cudnn",
            ),
            ("auto", "auto", "cudnn", false, "FASTVIDEO_CONV3D=cudnn"),
            (
                "auto",
                "auto",
                "cudnn-bf16",
                false,
                "FASTVIDEO_CONV3D=cudnn-bf16",
            ),
            ("auto", "auto", "unfold", false, "FASTVIDEO_CONV3D=unfold"),
            ("auto", "auto", "auto", true, "FASTVIDEO_CONV3D_TIMED=1"),
        ] {
            let why = cudnn_refusal(attn, h3, conv, timed).unwrap_or_else(|| panic!("{knob}"));
            assert!(why.starts_with(knob), "{why}");
            assert!(why.contains("`cudnn-ref`"), "{why}");
        }
    }

    #[test]
    fn the_served_knob_values_pass() {
        for attn in ["auto", "v1", "v2", "v3", "v3s", "dc", " v2 "] {
            assert_eq!(cudnn_refusal(attn, "auto", "auto", false), None, "{attn}");
        }
        for conv in ["auto", "igemm"] {
            assert_eq!(cudnn_refusal("auto", "v2", conv, false), None, "{conv}");
        }
    }
}
