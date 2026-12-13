# 2026-12-13: FastWan 1.3B on a Cloud TPU v6e-1: VSA, the device DMD loop, TAEHV

Run `fv-tpu/20261213-010714`: one spot Cloud TPU v6e-1 (Trillium, `v6e-1`, runtime
`v2-alpha-tpuv6e`, 32 GB HBM) in us-east1-d, project `fast-video-517513`.
It was launched with `scripts/tpu/gcp_run.sh` and `FV_JOB=fast scripts/tpu/tpu_job.py`, using the portable `fastvideo` binary at 5230e27 plus the TAEHV URL fix 7a4f086.
Software: libtpu 0.0.53.3, PJRT C API 0.117, jax 0.12.1, torch 2.15.0+cpu, diffusers 0.43.0.
The VM ran from 01:09 to 01:25 UTC and then deleted itself.
`job.log` holds the log, with URLs scrubbed and libtpu's hugepage warnings dropped.

The first attempt (`fv-tpu/20261213-005509`, same zone) was preempted while downloading the weights. Its tiny-parity results were the same as this run's.

The v6e-1 is the counterpart of the RTX PRO 6000 that the upstream and CUDA numbers in `docs/ports/wan.md` come from: one current-generation accelerator per box. The two are still different machines. Only the TPU v5e-1 → v6e-1 comparison is like for like.

## What this run measures

- **VSA**: upstream's video sparse attention at sparsity 0.8 (624 tiles, top 125 per query tile at 480p). The fine stage runs either as XLA gathers or as the Pallas kernel `scripts/tpu/make_vsa_attention.py`.
- **Device loop**: `wan-denoise --device-loop`, the three DMD steps in one device program.
- **TAEHV**: the `taew2_1` decoder on the device (`tpu taehv`, `wan-denoise --decoder taehv`), producing RGB8.

## Times (TPU v6e-1, 832×480×81, bf16 weights)

The first call to a compiled program carries one-time costs, so every number below is the second, steady-state call. The first calls were 2–6 % slower; see the log.

| stage | time |
|---|---|
| one DiT forward, dense Pallas flash | **1.60 s** (v5e-1: 2.42 s) |
| one DiT forward, VSA Pallas fine stage | 1.88 s |
| one DiT forward, VSA XLA fine stage | 5.26 s |
| denoise, flash, host loop (3 steps) | **4.86 s** (v5e-1: 7.17 s) |
| denoise, flash, device loop | 4.85 s |
| denoise, VSA Pallas, host loop | 5.67 s |
| denoise, VSA Pallas, device loop | 5.66 s |
| decode, Wan VAE (bf16 kernels) | 4.00 s (v5e-1: 6.56 s) |
| decode, **TAEHV** (21 latent frames → 81 RGB8 frames) | **0.31–0.33 s** |
| compile: DiT flash / DiT VSA / DMD program / TAEHV / VAE | 12.3 / 28.5 / 11.5–28.3 / 21.8 / 46.1 s |
| UMT5-XXL encode (28 tokens) | 0.035 s |

End to end, from prompt to mp4 (UMT5, VSA, device loop, TAEHV): denoise 5.66 s and decode 0.33 s. The whole command took 110 s, almost all of it compilation (UMT5 4.8 s, DiT 28.6 s, DMD 28.3 s, TAEHV 21.4 s).

**Fastest combination on the v6e: flash + TAEHV, 4.85 + 0.33 s ≈ 5.2 s** of denoise and decode.
For comparison on the RTX PRO 6000 (`docs/ports/wan.md`):
- upstream: 3.48 s denoise + 3.43 s Wan VAE decode;
- fastvideo-rs CUDA: 1.96 s denoise (VSA) + 0.31 s TAEHV.

With the full Wan VAE on both sides, the v6e is 4.86 + 4.00 s against upstream's 3.48 + 3.43 s.

### What did not pay

- **The Pallas VSA kernel is slower than dense flash** on this chip: 1.88 s against 1.60 s per forward, even though its fine stage does a fifth of the score work. The kernel works on 64-row query tiles. It gathers each tile's 125 selected key / value tiles inside VMEM, then runs `[8000 × 128] × [128 × 64]` matmuls: small, gather-bound work for the MXU. This explanation is unconfirmed: no profile was taken. The XLA fine stage is worse still, at 5.26 s.
  VSA therefore stays opt-in on the TPU, and flash remains the fast path. Making it pay would take a kernel that batches query tiles sharing selections, or that streams the key tiles through a pipelined grid (as the flash kernel does) instead of copying them in VMEM.
- **The device loop saves nothing measurable** (4.85 against 4.86 s). The host loop's per-step cost (one latent upload, one download, noise drawn on the host) is already small next to a 1.6 s forward. The device loop stays as an option: it shares the forward program's resident weights, costs one more compile, and gives the same samples (below).

## Accuracy

| check | result |
|---|---|
| selftest | 5 / 5 |
| VSA fine kernel, interpret mode vs numpy (3 shapes) | rel-L2 1.6e-3 – 1.7e-3 |
| tiny DiT f32 chunked / one chunk; bf16; bf16 flash | 1.6e-7 / 1.6e-7; 3.0e-3; 3.0e-3 |
| **tiny DiT VSA** (torch VSA reference, 8 tiles, half partial, top 2): f32 XLA / bf16 XLA / bf16 Pallas | 1.9e-7 / 3.8e-3 / 3.8e-3 |
| **tiny TAEHV** (torch transcription of taehv.py, parallel schedule): f32 chunks 1, 2, 6 / bf16 | 4.4e-7 / 5.2e-3 |

Each tiny check passes through both the Rust PJRT client and jax on the TPU.

| real weights | result |
|---|---|
| DiT forward, VSA Pallas vs VSA XLA (bf16 both) | rel-L2 2.9e-2 |
| DiT forward, VSA 0.8 vs dense flash | rel-L2 0.38 (an approximation of attention, by design) |
| final latents, device loop vs host loop: flash / VSA | 2.9e-2 / 8.1e-2 |
| final latents, VSA vs flash | 0.87 (a different sample of the same prompt) |
| TAEHV vs Wan VAE on the same latents | 31.4 dB over 81 frames |

The device loop's math is held to an independent loop on the CPU. `check_wan_dit.py --dmd` drives diffusers' model in f32 through FastWan's DMD loop, using the run directory's own latents, noise and sigmas, and compares it with `export-wan-dmd` on XLA:CPU: 1.1e-7 dense, 1.2e-7 VSA.
The 2.9e-2 between the two loops on the TPU is therefore bf16 sensitivity: x0 in f32 on the device against f64 on the host flips a few bf16 roundings, and three steps amplify them. The v5e run measured the same level between flash and chunked attention (2.8e-2 after 3 steps, `../2026-12-12-gcp-tpu-v5e-fastwan-e2e`).

## Clips

Prompt: "A red fox trotting through fresh snow in a birch forest at sunrise, soft golden light, shallow depth of field". Seed 1024, 81 frames, 832×480, 16 fps.
The clips are in the run's bucket folder (`out/`), not in git:
- `fastwan_tpu_taehv.mp4`: VSA latents, TAEHV decode.
- `fastwan_tpu_vae.mp4`: the same latents through the Wan VAE.
- `fastwan_tpu_e2e.mp4`: prompt → mp4 in one command, byte-identical to the TAEHV clip.

`frames-taehv-vs-vae.jpg` shows frames 0 / 40 / 80, TAEHV on top and the Wan VAE below. Both are clean, the same fox and scene, and nearly indistinguishable at this size.
