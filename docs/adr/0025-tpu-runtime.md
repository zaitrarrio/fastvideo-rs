# ADR-0025: A Google TPU runtime (PJRT C API + StableHLO programs)

- Status: Proposed (2026-12-12). Implemented and checked against diffusers
  on XLA:CPU; **not yet run on a TPU**: the trust gate below is open.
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
4. **Sampler on the host.** FastWan's DMD loop (timesteps 1000 / 757 /
   522) runs on the host around the device forward, with the CUDA path's
   seeds (`initial_latents`, `dmd_noise`), so latents can be compared
   across backends seed for seed.
5. **Oracle.** `scripts/tpu/check_wan_dit.py` builds a tiny random-weight
   diffusers model, has the CLI export the program with its arguments
   (`fastvideo tpu export-wan-dit`), and runs it through jax's PJRT client
   (XLA:CPU here, `--backend tpu` on a TPU VM) against diffusers' own
   forward. `fastvideo tpu selftest` checks five op patterns on the device
   against host results.
6. **Trust gate** (as for every backend here): the TPU path is trusted on
   a chip only after `fastvideo tpu selftest` and `check_wan_dit.py
   --backend tpu --plugin …` pass on that chip, recorded under
   `docs/runs/`. No speed claim before a measurement on a named TPU
   (generation, chip count, libtpu version).

## Scope

In: device info, op self-test, the Wan 2.1 / FastWan T2V DiT forward
(1.3B, and the 14B preset's program), the DMD loop, latents out (`.f32`
dump). Out, as follow-ups: the UMT5 text encoder and the Wan VAE decoder
on the TPU (until then prompt embeddings come from a file, and latents are
decoded by the CUDA path or diffusers), a device-side DMD step, multi-chip
sharding (the 14B's bf16 weights, 28 GB, exceed one v5e chip's 16 GB HBM),
I2V / Wan 2.2 MoE, LTX / H3, serving.

## Consequences

- Checked: on XLA:CPU the program matches diffusers at rel-L2 1.8e-7 (f32
  weights, HIGHEST precision, chunked and unchunked attention) and 3.0e-3
  (bf16 weights). The full 1.3B program at 832×480×81 compiles on XLA:CPU.
  The ABI handshake ran against the real libtpu 0.0.54 (PJRT C API 0.119):
  it loads, initialises and fails cleanly at client creation with "No
  jellyfish device found" on a machine without a TPU.
- Off GCP, libtpu probes the metadata server for minutes before it fails:
  set `TPU_SKIP_MDS_QUERY=1` there (not needed on a TPU VM).
- A second numeric path to maintain: changes to the Wan DiT's contract
  (diffusers) must be mirrored in `wan_dit.rs` and keep
  `check_wan_dit.py` green.
- Open: the first TPU run (it needs a TPU VM in the owner's GCP project,
  which costs money and is the owner's decision).
