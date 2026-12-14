//! NVRTC-compiled CUDA kernels.
//!
//! Compiled once into [`crate::rt::device::DeviceContext`] when CUDA is initialized.
//! Every kernel has a plain-Rust twin in [`super::ops`] (the CPU path) and a
//! parity check in `fv-gpucheck kernels`. Indices are `long` so no tensor this
//! crate sees can overflow them.

#![cfg(feature = "cuda")]

use std::sync::Arc;

use cudarc::driver::{CudaFunction, LaunchConfig};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

use super::device::{DeviceError, Result};

/// The NVRTC / nvcc source: one string, two consumers. build.rs compiles it
/// ahead of time with nvcc when a toolkit is present (per-SM cubins embedded
/// in the binary); the runtime falls back to NVRTC from this same string
/// when it is not. The string is the region files (`rt/kernels/*.cu`, the
/// family `kernels/*.cu`) concatenated in build.rs's `KERNEL_PARTS` order,
/// and [`super::kernel_src`]'s tests pin its bytes, which is what makes the
/// two paths provably the same code.
pub(crate) use super::kernel_src::KERNEL_SRC;

/// Declares [`KernelFns`] and [`KERNEL_NAMES`] from one list, so a kernel
/// can't be compiled but not loaded (or vice versa).
macro_rules! kernel_fns {
    ($($name:ident),+ $(,)?) => {
        /// Cloneable (function handles into the loaded module): a second
        /// [`super::device::DeviceContext`] on another stream shares them.
        #[derive(Clone)]
        pub struct KernelFns {
            $(pub $name: CudaFunction,)+
            /// Tile-IR NVFP4 GEMMs (fv-oxide-aot) embedded for this SM, one
            /// per compiled tile shape / output type. Empty when none was
            /// embedded or the driver refused them (`oxide_error`).
            #[cfg(feature = "oxide")]
            pub oxide_gemms: Vec<OxideGemm>,
            /// Why embedded oxide cubins for this SM failed to load, if they did.
            #[cfg(feature = "oxide")]
            pub oxide_error: Option<String>,
        }

        /// Every `__global__` entry point in [`KERNEL_SRC`], in load order.
        pub const KERNEL_NAMES: &[&str] = &[$(stringify!($name)),+];

        impl KernelFns {
            fn load(module: &Arc<cudarc::driver::CudaModule>) -> Result<Self> {
                Ok(Self {
                    $($name: module.load_function(stringify!($name))?,)+
                    #[cfg(feature = "oxide")]
                    oxide_gemms: Vec::new(),
                    #[cfg(feature = "oxide")]
                    oxide_error: None,
                })
            }
        }
    };
}

kernel_fns!(
    fp8_row_scales,
    fp8_rows_quantize,
    fp8_rows_dequant_bf16,
    affine_quantize,
    affine_dequant,
    affine_w16_gemm,
    nvfp4_w4a4_gemm,
    nvfp4_kv_dequant,
    nvfp4_reconstruct,
    nvfp4_quantize_pack,
    nvfp4_scales_swizzle,
    nvfp4_amax_bf16,
    nvfp4_quant_bf16_sw,
    nvfp4_alpha,
    fill_hash_uniform,
    ln_adaln_e_rope_half,
    pad_axis,
    group_norm_stats,
    group_norm_apply,
    gelu_erf,
    leaky_relu,
    snake_beta,
    rope_half,
    apply_rotary_bshd,
    repeat_kv,
    pack_rgb_u8,
    bias_prelu_inplace,
    esrgan_pack_rgb8,
    vsa_mma_attn,
    vsa_mma_attn_tma,
    vsa_tile_qkv,
    tanh_scaled,
    quantize_e4m3,
    dequantize_e4m3,
    amax_abs,
    abs_diff_sum,
    e4m3_scale_from_amax,
    elem_add,
    elem_mul,
    elem_sub,
    mul_scalar,
    add_scalar,
    silu,
    swiglu_value_first,
    gelu_tanh,
    clamp_f,
    fill_f,
    lincomb3,
    bcast_binary,
    add_bias_inplace,
    bias_gelu_inplace,
    cast_f32_bf16,
    cast_bf16_f32_bias_act,
    quant_linear_epilogue,
    residual_gate_add_e,
    softmax_last,
    softmax_last_bf16,
    rms_norm_last,
    layer_norm_last,
    ln_adaln_e,
    qk_norm_rope_bhsd,
    split_heads_bhsd,
    merge_heads,
    gather_nd,
    block_copy,
    upsample_nearest,
    rms_norm_channels,
    temporal_unfold,
    conv_nchw_to_nhwc_bf16,
    conv_nhwc_to_nchw_f32,
    conv_weight_bf16,
    conv_unfold_nhwc_bf16,
    conv_igemm_bf16,
    conv_igemm_bf16_w64,
    conv_igemm_bf16_ws,
    conv_igemm_bf16_ws2,
    conv_igemm_bf16_tma,
    conv_igemm_bf16_tma_probe_noepi,
    conv_igemm_bf16_tma_p,
    conv_igemm_bf16_tma_n64,
    conv_igemm_bf16_tma_pp,
    conv_igemm_bf16_ws_probe_noepi,
    conv_igemm_bf16_probe_dense,
    conv_igemm_bf16_probe_noload,
    conv_sum_planes_bf16,
    conv_space_to_depth_f32,
    conv_direct_f32,
    conv_transpose_direct_f32,
    index_select_rows,
    flash_attn_f32,
    flash_mma_fwd_d64,
    flash_mma_fwd_d128,
    vsa_tile_mean,
    vsa_topk,
    vsa_gather_kv,
    vsa_gather_q,
    vsa_fused_attn,
    vsa_mask_pad,
    vsa_combine,
    vsa_h3_expand_sel,
    sol_tile_sum,
    sol_diag_threshold,
    sol_exact_lists,
    sol_fine_partials,
    sol_coarse_partials,
    sol_lse_combine,
    sol_lse_merge,
    sol_normalize_partials,
    sol_global_h_bar,
    sol_pisa_first_order,
    sol_mma_attn_partials,
    sol_prep_kv,
    sol_prep_kstats,
    sol_prep_kgram,
    sol_prep_q,
    sol_mma_fwd,
    sol_mma_fwd_x4,
    sol_mma_fwd_x4f,
    pisa_mma_fwd,
    pisa_sel_bits,
    pisa_h_partial,
    pisa_h_reduce,
    // ---- attn2 region (Phase 3b attention kernels) ----
    flash_mma_fwd2_d64,
    flash_mma_fwd2_d128,
    flash_mma_fwd2_causal_d64,
    flash_mma_fwd2_causal_d128,
    flash_mma_fwd2_window_d128,
    vsa_mma_attn_tma2,
    sol_mma_fwd2,
    sol_split_combine,
    // ---- attn3 region (sm_120 dense tuning) ----
    flash_mma_fwd3_d128,
    flash_mma_fwd3s_d128,
    vsa_tile_mean_b16,
    vsa_tile_qkv_b16,
    vsa_combine_g16,
    vsa_topk2,
    // ---- ltx2 region (ltx2/kernels/dit.cu) ----
    ltx_abs_diff_sums,
    ltx_row_sumsq,
    ltx_index_copy_rows,
    ltx_rope_rows,
    ltx_split_rope,
    // ---- bf16 activations + reference FP8 recipes ----
    mx_binary,
    mx_unary,
    mx_swiglu,
    mx_rms_norm,
    mx_layer_norm,
    mx_ln_adaln_e,
    mx_residual_gate,
    mx_split_heads,
    mx_merge_heads,
    mx_gather_nd,
    mx_block_copy,
    mx_rope_half,
    h3_norm_mod,
    h3_res_gate_norm_mod,
    h3_gate_residual,
    h3_qk_norm_rope,
    h3_swiglu_mx,
    mxfp8_quantize,
    mxfp8_dequantize,
    amax_abs_mixed,
    w8a8_quantize,
    w8a8_dequantize,
    // ---- h3 video vae region (h3/kernels/video_vae.cu) ----
    h3v_residual_norm_bf16,
    h3v_qkv_heads_bf16,
    h3v_merge_heads_bf16,
    h3v_swiglu_bf16,
    h3v_merge_heads_bf16_v,
    h3v_swiglu_bf16_v,
    h3v_qkv_heads_bf16_v,
    h3v_residual_norm_mx,
    h3v_merge_heads_mx,
    h3v_swiglu_mx,
    // ---- ltx video vae region (ltx2/kernels/video_vae.cu) ----
    ltxv_norm_silu,
    ltxv_latent_in,
    ltxv_d2s_bias,
    ltxv_out_unpatch,
    // ---- DiT block fusions (rt/kernels/dit_fusions.cu) ----
    fvf_ltx_qk_norm_rope,
    fvf_ltx_res_norm_mod,
    fvf_ltx_gate_merge,
    fvf_merge_heads_mx,
    fvf_h3_gate_res_norm_mod,
    fvf_split_heads_rows,
    fvf_h3_qkvg_heads,
    fvf_h3_swiglu_nvfp4,
    fvf_amax_f32_r16,
    fvf_h3_merge_heads_nvfp4,
    // ---- Wan block, bf16 activations (wan/kernels/block.cu) ----
    wan_res_ln,
    wan_res_gate,
    wan_ln,
    wan_qk_norm_rope16,
    // ---- adapter fuse on the device (rt/kernels/lora_fuse.cu) ----
    lora_fuse_bf16,
    // ---- Wan VAE channels-last decoder (wan/kernels/vae_fast.cu) ----
    wan_rms_silu_nhwc,
    wan_ncdhw_to_nhwc_bf16,
    wan_nhwc_to_ncdhw_f32,
    wan_upsample_nhwc,
    wan_dup_up_nhwc,
    wan_out_frames_f32,
    // ---- LTX latent step in place (rt/kernels/ltx_step.cu) ----
    ltx_latent_step_inplace,
);

/// NVRTC-compile the kernel module for `sm_major.sm_minor` without touching a
/// GPU. NVRTC only needs `libnvrtc`, so this runs on any Linux box with the
/// CUDA runtime libraries — a free gate before renting hardware.
/// NVRTC-compile the source for a device. Tries the device's native arch
/// first; an NVRTC too old to know it (libnvrtc 12.x on Blackwell) gets the
/// forward-compatible fallback instead of an error, and the arch actually used
/// is returned so the banner can say so.
/// NVRTC options for `kernels.cu`. Parity with PyTorch's CUDA build: IEEE
/// div/sqrt, denormals kept, FMA contraction on. Must match build.rs's nvcc flags.
fn reference_options() -> CompileOptions {
    CompileOptions {
        use_fast_math: Some(false),
        ftz: Some(false),
        prec_div: Some(true),
        prec_sqrt: Some(true),
        fmad: Some(true),
        ..Default::default()
    }
}

pub fn compile_ptx(sm_major: i32, sm_minor: i32) -> Result<(cudarc::nvrtc::Ptx, &'static str)> {
    let mut last = None;
    for arch in super::hopper::nvrtc_arches(sm_major, sm_minor) {
        let opts = CompileOptions {
            arch: Some(arch),
            ..reference_options()
        };
        match compile_ptx_with_opts(KERNEL_SRC, opts) {
            Ok(ptx) => return Ok((ptx, arch)),
            Err(e) => last = Some(format!("arch={arch}: {e}")),
        }
    }
    Err(DeviceError::Message(format!(
        "nvrtc compile failed for sm_{sm_major}{sm_minor} ({})",
        last.unwrap_or_else(|| "no candidate arch".into())
    )))
}

/// One ahead-of-time compiled target, embedded by build.rs.
pub struct AotKernel {
    /// `sm_major * 10 + sm_minor`, e.g. 89 for Ada, 120 for consumer Blackwell.
    pub sm: u32,
    /// SASS for exactly that SM — no JIT.
    pub cubin: &'static [u8],
    /// PTX for `compute_{sm}`: a forward-compatible fallback for a newer SM
    /// with the same major.
    pub ptx: &'static str,
}

/// Tile-IR NVFP4 GEMM cubin from `fv-oxide-aot` (see
/// `fastvideo_oxide_kernels::Variant` for the launch ABI).
pub struct OxideCubin {
    pub sm: u32,
    /// Output element type: `"bf16"` or `"f32"`.
    pub out: &'static str,
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    /// Entry symbol in the cubin.
    pub entry: &'static str,
    pub cubin: &'static [u8],
}

/// A loaded [`OxideCubin`].
#[cfg(feature = "oxide")]
#[derive(Debug, Clone)]
pub struct OxideGemm {
    pub out: &'static str,
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    pub func: CudaFunction,
}

#[cfg(feature = "oxide")]
impl OxideGemm {
    pub fn label(&self) -> String {
        format!("{}_{}x{}x{}", self.out, self.bm, self.bn, self.bk)
    }
}

mod aot {
    use super::{AotKernel, OxideCubin};
    include!(concat!(env!("OUT_DIR"), "/aot.rs"));
}

/// Every embedded oxide cubin, e.g. `sm120 bf16 128x128x128`, for reports.
pub fn oxide_cubins() -> Vec<String> {
    aot::OXIDE_AOT
        .iter()
        .map(|k| format!("sm{} {} {}x{}x{}", k.sm, k.out, k.bm, k.bn, k.bk))
        .collect()
}

#[cfg(feature = "oxide")]
fn load_oxide_gemms(
    ctx: &Arc<cudarc::driver::CudaContext>,
    want: u32,
) -> (Vec<OxideGemm>, Option<String>) {
    let mut out = Vec::new();
    for (i, k) in aot::OXIDE_AOT.iter().filter(|k| k.sm == want).enumerate() {
        let path = std::env::temp_dir().join(format!(
            "fv-oxide-{}-sm{want}-{i}.cubin",
            std::process::id()
        ));
        if let Err(e) = std::fs::write(&path, k.cubin) {
            return (out, Some(format!("write {}: {e}", path.display())));
        }
        let loaded = ctx.load_module(cudarc::nvrtc::Ptx::from_file(&path));
        let _ = std::fs::remove_file(&path);
        let func = loaded
            .map_err(|e| e.to_string())
            .and_then(|m| m.load_function(k.entry).map_err(|e| e.to_string()));
        match func {
            Ok(func) => out.push(OxideGemm {
                out: k.out,
                bm: k.bm,
                bn: k.bn,
                bk: k.bk,
                func,
            }),
            Err(e) => {
                let why = format!("sm{want} {} {}x{}x{}: {e}", k.out, k.bm, k.bn, k.bk);
                return (out, Some(why));
            }
        }
    }
    (out, None)
}

impl KernelFns {
    #[cfg(feature = "oxide")]
    fn attach_oxide(mut self, ctx: &Arc<cudarc::driver::CudaContext>, want: u32) -> Self {
        let (gemms, error) = load_oxide_gemms(ctx, want);
        self.oxide_gemms = gemms;
        self.oxide_error = error;
        self
    }

    /// Without the `oxide` feature no Tile-IR cubin is embedded.
    #[cfg(not(feature = "oxide"))]
    fn attach_oxide(self, _ctx: &Arc<cudarc::driver::CudaContext>, _want: u32) -> Self {
        self
    }

    /// The loaded oxide GEMMs for the device banner (`error(..)` when the
    /// driver refused them; empty without the `oxide` feature).
    pub fn oxide_summary(&self) -> String {
        #[cfg(feature = "oxide")]
        {
            match &self.oxide_error {
                Some(e) => format!("error({e})"),
                None => self
                    .oxide_gemms
                    .iter()
                    .map(|g| g.label())
                    .collect::<Vec<_>>()
                    .join(","),
            }
        }
        #[cfg(not(feature = "oxide"))]
        {
            String::new()
        }
    }
}

/// Where the loaded kernels came from — reported in the device banner so a
/// run says whether it ran SASS, forward-compatible PTX, or a runtime compile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelOrigin {
    /// Embedded cubin for exactly this SM.
    Cubin(u32),
    /// Embedded PTX for `compute_{n}`, JIT-compiled by the driver.
    Ptx(u32),
    /// NVRTC at run time, for the given NVRTC arch.
    Nvrtc(&'static str),
}

/// The embedded attn_dc.cu cubin (sm_90a / sm_100a) for SM `sm`, if built.
pub fn dc_cubin(sm: u32) -> Option<&'static [u8]> {
    aot::DC_AOT.iter().find(|(s, _)| *s == sm).map(|(_, c)| *c)
}

/// SMs with an embedded cubin, for the compile gate to report.
pub fn aot_sms() -> Vec<u32> {
    aot::AOT.iter().map(|k| k.sm).collect()
}

impl KernelFns {
    /// Load the kernels for a device: exact-SM cubin if one is embedded, else
    /// the highest same-major embedded PTX at or below the device, else NVRTC
    /// from source. `FASTVIDEO_KERNELS=nvrtc` forces the last, so the source
    /// path stays exercised on hardware even once every SM ships a cubin.
    pub fn load_for(
        ctx: &Arc<cudarc::driver::CudaContext>,
        sm_major: i32,
        sm_minor: i32,
    ) -> Result<(Self, KernelOrigin)> {
        let want = (sm_major * 10 + sm_minor) as u32;
        let force_nvrtc = super::envflag::string_flag("FASTVIDEO_KERNELS", "auto") == "nvrtc";
        if !force_nvrtc {
            if let Some(k) = aot::AOT.iter().find(|k| k.sm == want) {
                // cuModuleLoad takes a path; the bytes go through a per-process
                // temp file that is removed once the module is resident.
                let path = std::env::temp_dir()
                    .join(format!("fv-gpucheck-{}-sm{want}.cubin", std::process::id()));
                std::fs::write(&path, k.cubin)
                    .map_err(|e| DeviceError::Message(format!("write {}: {e}", path.display())))?;
                let loaded = ctx.load_module(cudarc::nvrtc::Ptx::from_file(&path));
                let _ = std::fs::remove_file(&path);
                let module = loaded?;
                let fns = Self::load(&module)?.attach_oxide(ctx, want);
                return Ok((fns, KernelOrigin::Cubin(want)));
            }
            if let Some(k) = aot::AOT
                .iter()
                .filter(|k| k.sm / 10 == sm_major as u32 && k.sm <= want)
                .max_by_key(|k| k.sm)
            {
                let module = ctx.load_module(cudarc::nvrtc::Ptx::from_src(k.ptx))?;
                let fns = Self::load(&module)?.attach_oxide(ctx, want);
                return Ok((fns, KernelOrigin::Ptx(k.sm)));
            }
        }
        // SASS for this SM first, PTX second (`nvrtc_sass`): a driver older
        // than the image's NVRTC cannot JIT that NVRTC's PTX.
        let (module, origin) = super::nvrtc_sass::load_for_device(
            ctx,
            sm_major,
            sm_minor,
            KERNEL_SRC,
            &reference_options(),
            "kernels",
        )
        .map_err(DeviceError::Message)?;
        let fns = Self::load(&module)?.attach_oxide(ctx, want);
        Ok((fns, KernelOrigin::Nvrtc(origin.arch)))
    }

    /// NVRTC only — what the compile gate exercises for each named arch.
    pub fn compile(
        ctx: &Arc<cudarc::driver::CudaContext>,
        sm_major: i32,
        sm_minor: i32,
    ) -> Result<Self> {
        let (ptx, _) = compile_ptx(sm_major, sm_minor)?;
        let module = ctx.load_module(ptx)?;
        Self::load(&module)
    }
}

/// One thread per element, 1024 threads per block.
pub fn cfg_n(n: usize) -> LaunchConfig {
    LaunchConfig::for_num_elems(n.max(1) as u32)
}

/// One block per row, `ROW_BLOCK_THREADS` threads/block, with dynamic shared
/// memory for the tree reduction. 256 is a power of two (the reduction needs
/// one) and a good fit for the hidden widths this crate sees.
pub const ROW_BLOCK_THREADS: u32 = 256;

pub fn cfg_rows(rows: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (rows.max(1) as u32, 1, 1),
        block_dim: (ROW_BLOCK_THREADS, 1, 1),
        shared_mem_bytes: ROW_BLOCK_THREADS * std::mem::size_of::<f32>() as u32,
    }
}

/// Reduction scratch plus one row of `width` floats (AdaLN+RoPE fusion).
pub fn cfg_rows_with_row(rows: usize, width: usize) -> LaunchConfig {
    let mut cfg = cfg_rows(rows);
    cfg.shared_mem_bytes += width.max(1) as u32 * std::mem::size_of::<f32>() as u32;
    cfg
}

/// Tiled flash attention: grid = bh*sq blocks, block = d threads.
pub fn cfg_flash(bh: usize, sq: usize, d: usize) -> LaunchConfig {
    let d_u = d as u32;
    let smem_bytes = (2 * 32 * d_u + 32 * (d_u / 32)) * std::mem::size_of::<f32>() as u32;
    LaunchConfig {
        grid_dim: ((bh * sq).max(1) as u32, 1, 1),
        block_dim: (d_u, 1, 1),
        shared_mem_bytes: smem_bytes,
    }
}

/// Launch `$f` on `$stream` with `$cfg`, pushing each argument in order.
/// Scalars are passed by reference (`&n`), buffers as `&slice`/`&mut slice`.
macro_rules! launch {
    ($stream:expr, $f:expr, $cfg:expr; $($arg:expr),+ $(,)?) => {
        ({
            use cudarc::driver::PushKernelArg as _;
            super::stats::record_launch();
            let mut builder = $stream.launch_builder($f);
            $( builder.arg($arg); )+
            unsafe { builder.launch($cfg) }.map(|_| ()).map_err(super::device::DeviceError::from)
        })
    };
}
pub(crate) use launch;
