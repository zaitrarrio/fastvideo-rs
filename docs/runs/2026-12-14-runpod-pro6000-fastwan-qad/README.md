# 2026-12-14: FastWan-QAD variants on an RTX PRO 6000 Server Edition

The first run of the three FastWan-QAD served variants (`families/wan.toml`):
`fastwan-qad-1.3b`, `fastwan-qad-1.3b-sa2` and `fastwan-qad-fp8-1.3b`, with
`fastwan21-1.3b-taehv` as the baseline on the same pod.

## Hardware and setup

- One RunPod secure-cloud pod (`vctlm1j5kdapjc`, $2.69/hr; RunPod reported no
  data centre id) with an **NVIDIA RTX PRO 6000 Blackwell Server Edition**
  (sm_120, 97887 MiB, VBIOS 98.02.AF.00.01).
  - **Driver 595.112.07** (CUDA 13.2), **power limit 600 W** (the maximum).
  - Host CPU: AMD EPYC 9554, 256 threads.
- Image: `ghcr.io/zaitrarrio/fastvideo-rs-build-base:bb-d124c1066ca42695`, plus
  `libcublas-13-4=13.8.0.4-1` (`scripts/gpu/cuda-13.pins`).
- Build: `fv-gpucheck` from branch `qad-work`, built on the pod with
  `cargo build --release -p fastvideo-gpucheck --features cuda`
  (CUDA 13.4 nvcc / NVRTC, no oxide cubins, no cuDNN), plus the
  `engine_stage.rs` residency fix from the same branch.
- No network volume. The weights came from R2 `fv-weights` through a presigned
  plan (`r2-weights.py plan` → `r2-fetch.py`): `fastwan21-1.3b`, the three
  `fastwan-qad-*` transformer trees and `auxiliary/tae`, 46.37 GB in 68.8 s
  (674 MB/s).
- The pod ran from 17:03 to 17:59 UTC and was then deleted. After the GPU runs it also built and ran the branch's `cargo test` suites. Two earlier
  pods were deleted within minutes and ran nothing:
  - one secure-cloud pod: its exec server's auth header was rewritten by the
    agent proxy;
  - one community pod: its driver was 570.211.01, older than the 580 that CUDA 13 needs.

`job.log` holds the run log, with URLs scrubbed. Its first
`weights INCOMPLETE` lines are `verify-weights.sh` looking at its default
`/workspace/weights` before `FV_WEIGHTS=/root/w` was set. The variant cells
then pass (`weights ok: variant:fastwan-qad-*`).

## Workload

This is the gold cell's workload (`lab/cells/gold-<id>.toml`):
- runpod-matrix.sh's default prompt, seed 7, 832×480, 81 frames, 3 steps;
- each variant's served recipe, one `fv-gpucheck --mode fast engine` job per
  process;
- every arm run twice.

The two runs of each arm are byte-identical: PSNR between run 1 and run 2 is
inf for all three variants.

## Recipes

Every variant runs FastVideo's own inference for its checkpoint, which
resolves to `WanT2V480PConfig`: FlowUniPC, 3 steps, flow shift 3,
guidance 1. All three decode with TAEHV (`taew2_1`). The engine's log
confirms each recipe (`job.log`).

| variant | sampler | linears | self-attention |
|---|---|---|---|
| fastwan-qad-1.3b | UniPC 3, shift 3, guidance 1 | NVFP4 QAT W4A4 on all 30 blocks | FP4 (attn_fp4, all 624 tiles selected, single-level P) |
| fastwan-qad-1.3b-sa2 | the same | NVFP4 QAT W4A4 | SageAttention2 INT8 QK / FP8 PV (Sq = Sk = 32760) |
| fastwan-qad-fp8-1.3b | the same | tensorwise FP8 W8A8 | SageAttention2 |
| fastwan21-1.3b-taehv (baseline) | DMD 3, shift 8 | bf16 | dense bf16 |

## Times (RTX PRO 6000 Server Edition, 600 W, 595.112.07)

The times come from the pipeline's own line in the log (`wrote 81 png frames (text, denoise, decode+mp4, png)`). Each cell gives run 1 / run 2.

| variant | denoise s | decode+mp4 s | text s | engine load s | device peak MiB |
|---|---|---|---|---|---|
| fastwan21-1.3b-taehv | 2.69 / 2.73 | 0.44 / 0.50 | 0.83 / 0.88 | 58.6 / 55.1 | 19927 |
| fastwan-qad-1.3b | 2.22 / 2.22 | 0.44 / 0.40 | 0.77 / 0.87 | 58.9 / 57.4 | 19063 |
| fastwan-qad-1.3b-sa2 | 2.11 / 2.11 | 0.42 / 0.42 | 0.97 / 0.81 | 57.2 / 59.9 | 17911 |
| fastwan-qad-fp8-1.3b | 2.36 / 2.35 | 0.55 / 0.50 | 0.83 / 0.85 | 60.2 / 54.8 | 19959 |

Notes on the columns:
- **Device peak** is the most `nvidia-smi` reported for `memory.used`, sampled every 100 ms during the process. It is whole-device memory, not the pipeline's own count: the Wan pipeline reports no peak.
- **Engine load** is the engine's `load_s` (`engine.json`). The weights were on local disk, read cold on the first run of each arm and warm on the second.

On the same recipe and seed, `fastwan-qad-1.3b` with bf16 linears and dense attention (A/B below) denoised in 2.69 s. NVFP4 linears plus FP4 attention therefore take 18 % off the denoise (2.69 → 2.22 s).

The bf16 numbers above are this pod's. The gold file of `fastwan21-1.3b-taehv` cites other measurements.

## A/B: sampler and quantization (`FV_FAMILIES_DIR`, recipes edited on the pod)

Each A/B arm is one run: the same prompt and seed with one recipe field changed.

| arm | change | denoise s | PSNR vs the served arm |
|---|---|---|---|
| ab-dmd | fastwan-qad-1.3b, DMD 3 steps at shift 8 (FastWan2.1's sampler) | 2.23 | 17.4 dB (min 16.0) |
| ab-bf16 | fastwan-qad-1.3b, bf16 linears + dense bf16 attention | 2.69 | 11.8 dB (min 11.4) |
| ab-dmdbf16 | both changes | 2.70 | not computed |
| ab-dmdfp8 | fastwan-qad-fp8-1.3b, DMD 3 at shift 8 | 2.35 | 17.7 dB (min 15.0) |

Under DMD at shift 8 each checkpoint gives the same scene as under its served UniPC recipe; the frames differ slightly. Under bf16, `fastwan-qad-1.3b` gives a different sample of the prompt, with another face and room. The pictures are in `ab-*.jpg`.

## Quality

The frames checked are 0, 40 and 80 of run 2 of each arm (`<variant>.jpg`, three frames side by side).

All three clips are clean, with no noise, banding, blocky artefacts or broken anatomy:
- one coherent talking man in a living room;
- consistent identity across the clip;
- hands and gestures well formed.

All three QAD checkpoints have a harder, more saturated look than FastWan2.1:
- `fastwan-qad-1.3b`: strong contrast and teal light.
- `fastwan-qad-1.3b-sa2` and `fastwan-qad-fp8-1.3b`: neon-green or cyan windows, and more animated "vlog" gestures.

This look is the checkpoints' own, not the recipe's:
- `ab-bf16` and `ab-dmdbf16` (no low-bit kernels) have it too;
- so do the DMD arms.

No oracle (upstream FastVideo) run was made, so there are no PSNR or LPIPS numbers against upstream.

## Cost

| pod | time | cost |
|---|---|---|
| this pod | 56 min at $2.69/hr (GPU runs and the branch's tests) | ≈ $2.51 |
| two aborted pods | ~8 min | ≈ $0.37 |
| **total** | | **≈ $2.88** |

Every pod was deleted.
