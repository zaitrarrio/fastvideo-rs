# 2026-12-12: the TPU Wan VAE's f32 numerics, made exact

Two short `FV_JOB=numerics` runs of `scripts/tpu/tpu_job.py` on a spot Cloud TPU
v5e-1 (`v5litepod-1`, `v2-alpha-tpuv5-lite`), europe-west4-b, libtpu 0.0.53.3,
jax 0.12.1, diffusers 0.43.0:

- `job-1.log`: run `fv-tpu/20261212-221200` (binary 23e2d9f). The op probe and the
  tiny VAE with `none`, `rsqrt-newton`, `silu-div` and both.
- `job-2.log`: run `fv-tpu/20261212-222530` (binary 082b2cb). The tiny VAE with
  `none`, `silu-div`, `exp-poly`, then the FastWan 1.3B VAE on random latents.

Both VMs deleted themselves. Logs have URLs scrubbed.

## Why

In `../2026-12-12-gcp-tpu-v5e-fastwan-e2e` the tiny Wan VAE in f32 landed at
rel-L2 3.2e-5 from diffusers on the TPU, against 1.4e-6 on XLA:CPU, and jax gave
the same number on the same chip. The aim is diffusers' numbers, so the
tolerance stayed at 1e-5 and the loose op had to be found.

## The TPU's f32 ops against float64 (`scripts/tpu/probe_f32_ops.py`)

Inputs N(0, 4²) for the elementwise ops, (0, 1000] for rsqrt / divide; a 3×3×3
32→32 conv on [1, 32, 4, 32, 48]:

| op | max rel | rel-L2 |
|---|---|---|
| `exp` | 5.2e-6 | 1.4e-6 |
| `tanh` | 8.1e-5 | 1.4e-5 |
| `rsqrt`, `1/sqrt` | 1.4e-7 | 4.2e-8 |
| divide | 1.2e-7 | 5.4e-8 |
| `logistic`, `1/(1+exp(-x))` | 5.2e-6 | 3.2e-7 |
| conv3d HIGHEST | 1.9e-3 | 1.0e-7 |
| conv3d HIGH / DEFAULT | 2.3 / 590 | 1.3e-5 / 2.4e-3 |
| dot HIGHEST | 9.3e-3 | 8.6e-8 |

(The convs' and dot's max rel comes from outputs near zero; rel-L2 is the
measure.) XLA:CPU gives ~1e-7 on every row. On the TPU, adds, multiplies,
divide, rsqrt and HIGHEST matmuls / convs are f32-exact; `exp` is tens of ulp
off and `tanh` worse.

## The tiny VAE in f32 per form (`scripts/tpu/check_wan_vae.py`, tol 1e-5)

| `FASTVIDEO_TPU_VAE_NUMERICS` | TPU | XLA:CPU |
|---|---|---|
| `none` (`x · logistic(x)`, device `exp`) | 3.24e-5 FAIL | 1.36e-6 |
| `rsqrt-newton` | 3.24e-5 FAIL | 1.36e-6 |
| `silu-div` (`x / (1 + exp(−x))`) | 1.78e-6 | 1.38e-6 |
| `rsqrt-newton,silu-div` | 1.79e-6 | 1.37e-6 |
| **`exp-poly`** | **1.05e-6** | 1.39e-6 |

The Rust client and jax agree on every digit. The probe measures `logistic` and
`1/(1+exp(-x))` alike in isolation, but inside the whole decoder XLA compiles
`x · logistic(x)` a less exact way. Writing SiLU out as a division removes most
of the loss. `exp-poly` (`shlo::Body::exp_exact`: Cephes `expf` from adds,
multiplies and exponent bits, ≤ 0.96 ulp in f32 against float64) also replaces
the device `exp` in SiLU and in the mid-block softmax.

## The FastWan 1.3B VAE vs diffusers f32 (17 frames, 480×832, random latents)

diffusers decoded the 5 latent frames on the VM's CPU in 108 s.

| form, kernels | rel-L2 | max abs | PSNR | TPU decode | compile |
|---|---|---|---|---|---|
| `none`, f32 | 2.0e-5 | 8.1e-5 | 107.8 dB | 4.55 s | 66.3 s |
| `none`, bf16 | 3.4e-3 | 2.0e-2 | 63.0 dB | 1.66 s | 32.2 s |
| `silu-div`, f32 | 1.6e-6 | 7.0e-6 | 129.7 dB | 4.51 s | 66.3 s |
| **`exp-poly`, f32** | **1.36e-6** | **5.4e-6** | **131.1 dB** | 4.52 s | 69.5 s |

`exp-poly` is now the default (`Numerics::default`; `none` restores the device
ops). With f32 kernels it costs nothing in decode time. bf16 kernels with
`exp-poly` are not measured yet; their error is dominated by the bf16 weights
(3.4e-3).
