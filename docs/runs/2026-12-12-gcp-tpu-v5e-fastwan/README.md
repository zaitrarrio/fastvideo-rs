# 2026-12-12: first TPU run, FastWan 1.3B on a Cloud TPU v5e-1

ADR-0025's trust gate on a chip. Run `20261212-182738` of
`scripts/tpu/gcp_run.sh` (spot `v5litepod-1`, runtime
`v2-alpha-tpuv5-lite`, us-west4-a, project `fast-video-517513`; log and
outputs at `gs://fastvideo-fast-video-517513/fv-tpu/20261212-182738/`).
The VM deleted itself when the job ended; no TPU VM was left in the
project afterwards.

## Machine

- TPU: one TPU v5 lite chip (`TFRT TPU v5 lite`), 16 GB HBM.
- Host: 24 vCPUs, 47 GB RAM, Ubuntu 22.04.3, kernel 6.5.0-1013-gcp.
- libtpu 0.0.53.3 (PJRT C API 0.117, built Dec 8 2026), from
  `jax[tpu]==0.12.1` in a Python 3.12 venv. jaxlib 0.12.1, torch
  2.15.0+cpu, diffusers 0.43.0, transformers 5.27.1, numpy 2.5.5.
- Binary: `fastvideo` built with the row-major readback of `2a9ac05`
  (`cargo zigbuild --release -p fastvideo-cli`, glibc 2.31).

## Results (all stages passed)

| Stage | Result |
|---|---|
| `tpu info` | platform `tpu`, one device `TPU v5 lite` |
| `tpu selftest` | 5 / 5: elementwise max_abs 1.6e-5 (tol 5e-5), dot_general HIGHEST 4.8e-7, softmax 2.8e-7, while + dynamic slices exact, bf16 dot in a called function 5.0e-3 (tol 1e-2) |
| `check_wan_dit.py --backend tpu` (tiny diffusers model) | Rust PJRT and jax identical: f32 chunked rel-L2 1.600e-6, f32 one chunk 1.602e-6, bf16 weights 3.017e-3 |
| `check_umt5.py --backend tpu` (tiny transformers model, 150 tokens padded to 160) | Rust PJRT and jax identical: f32 rel-L2 7.73e-6, bf16 weights 3.81e-3 |
| UMT5-XXL, real weights, one prompt (28 tokens) | TPU (bf16 weights) vs transformers f32 on the host CPU: rel-L2 6.9e-3, cosine 0.999976, max_abs 5.7e-3 |
| `wan-denoise --prompt`, FastWan2.1-T2V-1.3B, 832×480×81, seed 1024 | latents `[16, 21, 60, 104]`, all finite, mean −0.028, std 0.939 |
| diffusers Wan VAE decode on the host CPU | clean 81-frame clip: the prompt's fox in snow, the same animal and light in every frame (`frames-00-40-80.jpg`) |

The XLA:CPU figures in ADR-0025 (rel-L2 1.8e-7 for the DiT in f32) are
tighter than the chip's 1.6e-6: the TPU emulates f32 matmuls with several
bf16 passes even at HIGHEST precision, and jax on the same chip gives the same numbers to all
printed digits, so the difference is the hardware's, not the program's.

## Timings (TPU v5e-1, libtpu 0.0.53.3)

- UMT5-XXL: program compiled in 3.5 s, encode 0.059 s for 28 tokens
  (weights bf16 on the device; load not timed separately: the command took
  13 s end to end).
- Wan DiT 1.3B at 832×480×81 (32,760 tokens): compiled in 10.6 s; DMD
  steps 7.95 / 7.86 / 7.85 s (t = 1000 / 757 / 522), denoise 23.65 s. The
  whole `wan-denoise --prompt` command (load, UMT5, DiT) took 52 s.
- The Wan VAE decode on the host CPU (24 vCPUs, f32) took 494 s; it is not
  on the TPU yet.

No comparison with a GPU is claimed from this run.

## Earlier attempts the same day

- `20261212-172211`: the image's Python 3.10 could not install the pinned
  libraries, and libtpu 0.0.17 failed to parse the selftest program past
  its end. Fixed by `16b6395` (NUL-terminated program text, a Python 3.12
  venv).
- `20261212-182146`: 2 / 5 selftest cases and the tiny UMT5 through the
  Rust client failed (dot_general max_abs 8.6, UMT5 rel-L2 1.43) while jax
  passed the same programs: `PJRT_Buffer_ToHostBuffer` copied in the
  device's own layout, column-major for some v5e outputs. Fixed by
  `2a9ac05` (a dense row-major host layout on every readback), which this
  run used.

`job.log` here is the run's log with URLs scrubbed and libtpu's
`hugepage_text.cc` alignment warnings (one per process, harmless) removed.
