//! The implicit-GEMM conv's warpgroup kernel (WO-3b-v K3b, `conv_igemm_wg.cu`):
//! `setmaxnreg` (a producer warpgroup at 56 registers, two consumer
//! warpgroups at 224 on 128 x 128 tiles as 2 x 2 warps of 64 x 64) exists on
//! the arch-specific targets only, so the kernel is its own module, built
//! for sm_90a / sm_100a / sm_120a and loaded here beside the main kernels
//! module; `rt::conv`'s variant `tma_wg` launches it. No NVRTC fallback: a
//! device without an embedded cubin has no `tma_wg` (the plan's `tma` stays).

use std::sync::{Arc, OnceLock};

use cudarc::driver::CudaFunction;

use super::device::{DeviceContext, DeviceError, Result};

mod aot {
    include!(concat!(env!("OUT_DIR"), "/aot_conv_wg.rs"));
}

/// The embedded cubin for SM `sm`, if built.
pub fn cubin(sm: u32) -> Option<&'static [u8]> {
    aot::AOT_CONV_WG
        .iter()
        .find(|(s, _)| *s == sm)
        .map(|(_, c)| *c)
}

/// SMs with an embedded cubin, for reports.
pub fn sms() -> Vec<u32> {
    aot::AOT_CONV_WG.iter().map(|(s, _)| *s).collect()
}

struct Loaded {
    _module: Arc<cudarc::driver::CudaModule>,
    func: CudaFunction,
}

static LOADED: OnceLock<std::result::Result<Option<Loaded>, String>> = OnceLock::new();

/// `conv_igemm_bf16_tma_wg` for this device: loaded once per process (one
/// device per process is the serving shape; a second device of another SM
/// would see the first's answer). `None` when no cubin is embedded for it.
pub fn kernel(dev: &DeviceContext) -> Result<Option<&'static CudaFunction>> {
    let sm = (dev.sm_major * 10 + dev.sm_minor) as u32;
    let r = LOADED.get_or_init(|| {
        let Some(bytes) = cubin(sm) else {
            return Ok(None);
        };
        let path = std::env::temp_dir().join(format!(
            "fv-conv-igemm-wg-{}-sm{sm}.cubin",
            std::process::id()
        ));
        std::fs::write(&path, bytes).map_err(|e| format!("write {}: {e}", path.display()))?;
        let loaded = dev.ctx.load_module(cudarc::nvrtc::Ptx::from_file(&path));
        let _ = std::fs::remove_file(&path);
        let module = loaded.map_err(|e| e.to_string())?;
        let func = module
            .load_function("conv_igemm_bf16_tma_wg")
            .map_err(|e| e.to_string())?;
        Ok(Some(Loaded {
            _module: module,
            func,
        }))
    });
    match r {
        Ok(Some(l)) => Ok(Some(&l.func)),
        Ok(None) => Ok(None),
        Err(e) => Err(DeviceError::Message(format!("conv_igemm_wg sm{sm}: {e}"))),
    }
}
