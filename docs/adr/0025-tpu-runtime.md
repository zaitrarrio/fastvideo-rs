# ADR-0025: A Google TPU runtime (PJRT C API + StableHLO programs)

- Status: Accepted (2026-12-12). Implemented, checked against diffusers on
  XLA:CPU, and the trust gate passed on a Cloud TPU v5e-1
  (`docs/runs/2026-12-12-gcp-tpu-v5e-fastwan`).
- Date: 2026-12-12
- Decision-id: FVID-2026-12-12-tpu-runtime
- Source: owner request, 2026-12-12 ("Implement support in fastvideo-rs for
  google TPU")
- Code: `crates/fastvideo-tpu/`, `crates/fastvideo-cli/src/tpu.rs`,
  `scripts/tpu/`; usage in `docs/tpu/README.md`

## Context

Every model in this repository runs through `fastvideo-cudarc` (ADR-0001:
cudarc is the sole runtime, model code calls `rt` directly, hand-written
CUDA kernels compiled by NVRTC). A TPU has none of that: no CUDA, no
per-op kernel launches. The supported way to drive a TPU without Python is
the **PJRT C API** (`xla/pjrt/c/pjrt_c_api.h`), which `libtpu.so` exports
through `GetPjrtApi()`: a client compiles a whole program (StableHLO /
MLIR) with XLA and executes it on device buffers. JAX and PyTorch/XLA use
the same plugin.

Two consequences follow. A TPU port cannot reuse the CUDA op vocabulary
(XLA fuses whole graphs; issuing one PJRT execution per op would be
host-bound), and it cannot be held to the CUDA kernels' numerics. It has
to emit one program per model forward and be held to the PyTorch
reference directly.

## Decision

1. **A separate crate, `fastvideo-tpu`, with no CUDA dependency**, built in
   every workspace build. It does not touch `fastvideo-cudarc`; ADR-0001
   stays true for the CUDA path.
2. **Runtime: the PJRT C API, dlopened** (`libloading`), in the spirit of
   ADR-0024's driver-only runtime: nothing is linked; the plugin is found
   at `--plugin`, `FASTVIDEO_PJRT_PLUGIN`, `TPU_LIBRARY_PATH` or the pip
   `libtpu` package's `libtpu/libtpu.so`. The `repr(C)` structs are
   transcribed from the header (major 0, minor 120); a layout test pins
   every offset used to the C compiler's. `CompileOptionsProto` is the
   17-byte single-device message, hand-encoded (no protobuf dependency).
   Any PJRT plugin works in principle (the XLA:CPU and GPU plugins too);
   only libtpu is the target.
3. **Programs: StableHLO text emitted from Rust** (`shlo.rs`, the generic
   op form). The Wan 2.1 T2V DiT (`wan_dit.rs`, diffusers 0.43.0's
   `WanTransformer3DModel`) is one `@main` with the 30 blocks as a private
   `@wan_block` function called per block; attention is query-chunked in a
   `stablehlo.while` (`--attn-chunk`, default 1024 rows) so 32,760-token
   scores never materialise whole. Weights are arguments (bf16 by default,
   f32 for checks), uploaded once; the timestep sinusoid and the RoPE
   tables are computed on the host in f64 like diffusers.
4. **UMT5 on the device too** (`umt5.rs`, transformers' `UMT5EncoderModel`):
   one program at Wan's fixed 512 tokens, the 24 layers as a called
   function. The 256k × 4096 embedding table stays on the host (rows
   gathered per prompt, as on the CUDA path); padding keys are masked with
   transformers' `finfo(f32).min` and the rows past the prompt zeroed, as
   `WanPipeline` pads its embeddings, so one compiled program serves every
   prompt. Each layer's relative-position bias is a one-hot `[512², 32]` ×
   `[32, 64]` product at HIGHEST precision (an exact lookup); the buckets use
   transformers' f32 log arithmetic. bf16 weights (9.3 GB) by default: f32
   (18.5 GB) does not fit one v5e chip. `wan-denoise --prompt` encodes,
   frees the encoder's buffers and then loads the DiT.
5. **Sampler on the host.** FastWan's DMD loop (timesteps 1000 / 757 /
   522) runs on the host around the device forward, with the CUDA path's
   seeds (`initial_latents`, `dmd_noise`), so latents can be compared
   across backends seed for seed.
6. **Oracle.** `scripts/tpu/check_wan_dit.py` builds a tiny random-weight
   diffusers model, has the CLI export the program with its arguments
   (`fastvideo tpu export-wan-dit`), and runs it through jax's PJRT client
   (XLA:CPU here, `--backend tpu` on a TPU VM) against diffusers' own
   forward. `fastvideo tpu selftest` checks five op patterns on the device
   against host results. `scripts/tpu/check_umt5.py` does the same for UMT5
   against transformers (150 tokens padded to 160: every bucket regime and
   the mask). `--reuse` runs either from a reference built elsewhere, so a
   TPU VM needs only jax.
7. **Trust gate** (as for every backend here): the TPU path is trusted on
   a chip only after `fastvideo tpu selftest` and `check_wan_dit.py
   --backend tpu --plugin …` pass on that chip, recorded under
   `docs/runs/`. No speed claim before a measurement on a named TPU
   (generation, chip count, libtpu version).

## Scope

In: device info, op self-test, the UMT5-XXL text encoder, the Wan 2.1 /
FastWan T2V DiT forward (1.3B, and the 14B preset's program), the DMD
loop, prompt → latents (`.f32` dump), the Wan 2.1 VAE decoder (prompt →
mp4, `--video`) and an optional Pallas flash attention kernel
(`--attn-kernel`); since 2026-12-13 also VSA (`--vsa-sparsity`, XLA or a
Pallas fine stage), the DMD loop as one device program (`--device-loop`)
and the TAEHV decoder (`tpu taehv`, `--decoder taehv`). Out, as follow-ups: multi-chip
sharding (the 14B's bf16 weights, 28 GB, exceed one v5e chip's 16 GB HBM),
I2V / Wan 2.2 MoE, LTX / H3. Serving followed on 2026-12-13: fv-serve's
`tpu` engine (one compiled canvas, FastWan 1.3B T2V) and fv-deploy's
`--kind tpu` (a Cloud TPU node running it; docs/tpu/README.md "fv-serve").

## Consequences

- Checked: on XLA:CPU the program matches diffusers at rel-L2 1.8e-7 (f32
  weights, HIGHEST precision, chunked and unchunked attention) and 3.0e-3
  (bf16 weights). UMT5 matches transformers at rel-L2 2.7e-7 (f32) and
  3.9e-3 (bf16 weights); the check fails at 0.22 with the bucket halves
  swapped. The full 1.3B DiT program at 832×480×81 and the UMT5-XXL program
  at 512 tokens compile on XLA:CPU.
  The ABI handshake ran against the real libtpu 0.0.54 (PJRT C API 0.119):
  it loads, initialises and fails cleanly at client creation with "No
  jellyfish device found" on a machine without a TPU.
- Off GCP, libtpu probes the metadata server for minutes before it fails:
  set `TPU_SKIP_MDS_QUERY=1` there (not needed on a TPU VM).
- A second numeric path to maintain: changes to the Wan DiT's contract
  (diffusers) must be mirrored in `wan_dit.rs` and keep
  `check_wan_dit.py` green.
- On a TPU v5e-1 (libtpu 0.0.53.3, PJRT 0.117;
  `docs/runs/2026-12-12-gcp-tpu-v5e-fastwan`): selftest 5 / 5, the tiny
  DiT at rel-L2 1.6e-6 (f32) / 3.0e-3 (bf16 weights) and the tiny UMT5 at
  7.7e-6 / 3.8e-3, identical to jax on the same chip; UMT5-XXL against
  transformers f32 at rel-L2 6.9e-3 (cosine 0.99998); FastWan 1.3B at
  832×480×81 from a prompt denoised in 23.7 s (3 DMD steps of 7.9 s,
  compile 10.6 s), decoded by diffusers' VAE into a clean clip. The first
  readbacks came back in the device's column-major layout for some
  outputs: every readback now asks for a dense row-major host layout.
- The whole pipeline on a TPU v5e-1
  (`docs/runs/2026-12-12-gcp-tpu-v5e-fastwan-e2e`): prompt → mp4 with the Wan
  VAE decoded on the chip in 6.6 s (diffusers on the host CPU: 494 s), within
  59.6 dB of diffusers f32 (bf16 weights). The Pallas flash kernel brings a
  DiT forward from 7.92 s to 2.42 s and the 3-step denoise from 23.7 s to
  7.2 s; the clip is the same scene as the chunked one (latents rel-L2 2.8e-2,
  bf16). The tiny VAE in f32 was at 3.2e-5 from diffusers on the TPU (1.4e-6
  on XLA:CPU): the TPU's f32 `exp` is tens of ulp off, and `x · logistic(x)`
  compiles to a less exact form inside the decoder. The VAE now builds `exp`
  from adds, multiplies and exponent bits (`Body::exp_exact`, ≤ 1 ulp) and
  writes SiLU as `x / (1 + exp(−x))`: tiny VAE 1.05e-6, FastWan VAE in f32
  1.36e-6 of diffusers (131 dB), same decode time
  (`docs/runs/2026-12-12-gcp-tpu-v5e-vae-numerics`). The same form may suit
  the DiT's softmax / GELU and UMT5; not measured there yet.
- The TPU VM image's own libtpu 0.0.17 (PJRT 0.69) refused the StableHLO
  text; the job runs the current libtpu from `jax[tpu]` in a Python 3.12
  venv. Older plugins are not supported.
- On a TPU v6e-1 (`docs/runs/2026-12-13-gcp-tpu-v6e-fastwan-fast`): VSA,
  the device DMD loop and TAEHV pass their tiny references on the chip
  (VSA f32 1.9e-7, TAEHV f32 4.4e-7) and the device loop matches diffusers
  driven through the DMD loop on XLA:CPU (1.1e-7). Speed: flash 1.60 s per
  forward, the Pallas VSA kernel 1.88 s (slower than flash: opt-in), the
  device loop no faster than the host loop, TAEHV 0.31 s against the Wan
  VAE's 4.0 s.
