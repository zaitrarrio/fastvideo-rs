//! The NVRTC kernel source as one string, assembled by `build.rs` from the
//! region files (`rt/kernels/*.cu` and the family `kernels/*.cu`, listed in
//! its `KERNEL_PARTS`) in a fixed order. The concatenation is byte for byte
//! the former `src/wan/kernels.cu` (plan B1), which the tests below check on
//! every build, CUDA feature or not: the same bytes nvcc compiled ahead of
//! time are what NVRTC compiles at run time, as before the split.

include!(concat!(env!("OUT_DIR"), "/kernel_src.rs"));

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    /// sha256 of the concatenated region files: the former
    /// `crates/fastvideo-cudarc/src/wan/kernels.cu` at main `42da2570` plus
    /// `rt/kernels/conv_igemm.cu` (ADR-0024 WO-3a) and
    /// `wan/kernels/vae_fast.cu` (WO-3b-iv B2) and `rt/kernels/conv_direct.cu`
    /// (WO-3c) and `rt/kernels/ltx_step.cu` (the in-place LTX latent
    /// step) and `vsa_h3_expand_sel` in `rt/kernels/core.cu` (FastH3 Omni's
    /// VSA-H3 segment plan), and the `conv_nhwc_to_nchw_f32` grid swap
    /// (spatial tiles to grid.x; Kandinsky 6 chunk 2 overflowed grid.y).
    /// Changing a kernel changes this on purpose; update it in the same
    /// commit.
    const KERNELS_CU_SHA256: &str =
        "321b24e256e25fd773931e8970417c39c06ba1356d7c8d0009f4a120c13590d4";

    fn sha256_hex(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    /// The NVRTC string (the `concat!` of the region files) is the old file.
    #[test]
    fn nvrtc_source_is_the_former_kernels_cu() {
        assert_eq!(sha256_hex(super::KERNEL_SRC.as_bytes()), KERNELS_CU_SHA256);
    }

    /// nvcc's input (`$OUT_DIR/kernels.cu`, written by `build.rs` from the same
    /// list) is the same bytes, so the ahead-of-time path sees what NVRTC sees.
    /// Embedded at compile time: CI runs the test binaries on other runners,
    /// where the build's `OUT_DIR` does not exist.
    #[test]
    fn nvcc_input_is_the_same_bytes() {
        let bytes: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.cu"));
        assert_eq!(sha256_hex(bytes), KERNELS_CU_SHA256);
        assert_eq!(bytes, super::KERNEL_SRC.as_bytes());
    }
}
