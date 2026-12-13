# 2026-12-12: first run on a Cloud TPU (v5e-1)

The first run of `fastvideo tpu` on TPU hardware (ADR-0025): the op
selftest, the tiny parity checks, UMT5-XXL on real weights against
transformers, and a FastWan 1.3B clip from a prompt with UMT5 and the DiT on
the TPU.

## Hardware and software

- Google Cloud TPU VM `v5litepod-1` (one TPU v5 lite chip, 16 GB HBM),
  spot, `us-east1-c`, runtime `v2-alpha-tpuv5-lite` (Ubuntu 22.04, 24 vCPU,
  47 GB RAM). Created with `scripts/tpu/gcp_run.sh`'s recipe (REST calls
  from the agent sandbox), job `scripts/tpu/tpu_job.py`.
- libtpu 0.0.53.3 (PJRT C API 0.117, "TFRT TPU v5 lite", built
  2026-12-08), from `jax[tpu]==0.12.1` in a Python 3.12 venv (uv); the
  references with torch 2.15.0+cpu, diffusers 0.43.0, transformers 5.27.1.
- `fastvideo` at 2a9ac05, built with `cargo zigbuild --target
  x86_64-unknown-linux-gnu.2.31`. Log: `job.log` (URLs scrubbed).

## Results

All on the TPU unless noted. Linear weights bf16, default matmul precision
(bf16 passes) for the real-weights runs.

| check | result |
|---|---|
| `tpu info` | 1 device, `TPU v5 lite` |
| `tpu selftest` | 5 / 5 (elementwise 1.6e-5, transposed dot 4.8e-7, softmax 2.8e-7, while 0, bf16 mat-vec 5.0e-3) |
| tiny Wan DiT vs diffusers (f32, chunked / one chunk) | rel_l2 1.600e-6 / 1.602e-6, Rust PJRT client and jax identical |
| tiny Wan DiT, bf16 weights | rel_l2 3.017e-3 (XLA CPU: 2.970e-3) |
| tiny UMT5 vs transformers (f32 / bf16 weights) | rel_l2 7.73e-6 / 3.81e-3, Rust client and jax identical |
| UMT5-XXL, real weights (bf16) vs transformers f32 on the VM's CPU, 28-token prompt | rel_l2 6.9e-3, cosine 0.999976, max_abs 5.7e-3 |
| FastWan 1.3B `wan-denoise --prompt`, 832×480×81, seed 1024 | finite latents, mean −0.028, std 0.939; decoded clip clean (frames below) |

Prompt: "A red fox trotting through fresh snow in a birch forest at sunrise,
soft golden light, shallow depth of field".

| frame 0 | frame 40 | frame 80 |
|---|---|---|
| ![](frame_00.jpg) | ![](frame_40.jpg) | ![](frame_80.jpg) |

`fastwan_tpu.mp4` is the clip (16 fps), decoded by diffusers'
`AutoencoderKLWan` on the VM's CPU (494 s; the VAE is not ported to the
TPU).

## Times (TPU v5e-1, spot, the run above)

- UMT5-XXL 512-token program: compile 3.5 s, encode 0.059 s.
- Wan DiT 832×480×81 (32760 tokens) program: compile 10.6 s; DMD steps
  7.95 / 7.86 / 7.85 s, denoise 23.65 s for 3 steps.
- `wan-denoise` end to end (load, upload, both compiles, encode, denoise):
  52 s. FastWan download from the Hub 268 s (28 GB).

One chip, bf16 weights, no sharding or kernel tuning; these are first
numbers, not a comparison with the CUDA path.

## What the earlier attempts found

- The image's own Python 3.10 environment carries libtpu 0.0.17 (PJRT
  0.69), which refused the StableHLO text ("Failed to parse using StableHLO
  v1.10.10", at a line past the 12-line program); the program buffer is now
  NUL-terminated (16b6395), untested on that plugin since. The job uses the
  current libtpu.
- `PJRT_Buffer_ToHostBuffer` with no host layout copies in the device
  layout, which the TPU chose column-major for the selftest's transposed
  dot (8.6 off) and the tiny UMT5's `[160, 32]` output (rel_l2 1.43) while
  jax ran the same programs correctly. Fixed in 2a9ac05 (a dense row-major
  host layout); this run is the check.
- TPU v5e's exp / tanh are ~30 f32 ulps off at |y| ≈ 4.5, and it rounds a
  bf16 matrix-vector dot's f32 output to about bf16; the selftest
  tolerances record both.
- Spot capacity: `us-west4-a` had none once; one VM there disappeared after
  a maintenance event minutes in.
