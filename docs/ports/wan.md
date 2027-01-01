# Wan 2.1 / 2.2 (FastWan, SF-Wan)

Code: `crates/fastvideo-cudarc/src/wan/`. Reference: FastVideo
`fastvideo/models/wan/transformer.py` (DiT), `layers/layernorm.py`.

## Serving path: harness, TAEHV, caches, sparse routes

### Harness

`fv-gpucheck wan gen` runs a prompt set through one resident `WanPipeline`
(UMT5, DiT and decoder on the device) and writes `benchmark.json` beside the
clip directory, as the H3 and LTX-2 cells do. `--warm` runs one untimed
generation first. The timed span (`total_s`) is text + denoise + decode
through a finished mp4. PNG frames for `compare-clips` are written after the
mp4 and are not in it. `frames_sha256` (SHA-256 over the PNG frames) is the
byte-identity check. `peak_memory_mb` is device memory in use, weights
included. `WanPipeline::generate_to` is `generate()` with timings: the decode
streams each chunk through the H3/LTX frame drain into `wan/writer.rs`'s
`VideoWriter`.

Matrix: the fv-lab tier `wan` (`lab/cells/wan-*.toml`; it was `runpod-matrix.sh
wan` until ADR-0019 §22.17, and the script went in §22.20; `docs/dev/fv-lab.md`). Each
Wan tree is R2-only since 2026-10-13 (fetched before the arms that read it).
Until then: FastWan 1.3B cells ran on
`fv-weights-h3-ltx-hy`; 14B, TI2V-5B and SF-Wan cells on
`fv-weights-b200-us`. Upstream: `scripts/gpu/upstream/bench_fastwan.py`
(FastVideo `basic_dmd.py` recipe: VSA 0.8, text encoder on the GPU, Triton
VSA on sm_120; one excluded warm-up, then the median of 3 per prompt and the
median over prompts), run by the `pod.sh` cells `fv-fastwan13-dmd`,
`fv-wan21-14b`, `fv-wan22-5b` and `fv-sfwan13`.

### Defaults and switches

| What | Default | Opt-out / switch |
|---|---|---|
| Decoder for distilled requests (DMD, rCM, causal DMD) | TAEHV (`taew2_1`) when found (`FASTVIDEO_TAEHV_WEIGHTS`, `FASTVIDEO_TAE_DIR`, `<weights>/taehv`, `<weights>/../taehv`, `~/.cache/fastvideo/taehv`; fetch with `scripts/gpu/fetch_taehv.sh`) | `FASTVIDEO_WAN_VAE=full` (`wan gen --full-vae`); `taehv` forces it |
| Full Wan VAE latent frames per pass | 2 | `FASTVIDEO_VAE_CHUNK=1` |
| Full Wan VAE decoder pass | the channels-last bf16 pass where the implicit GEMM is the served conv route (`wan/vae_fast.rs`: bf16 `[t, h, w, c]` frame rings between the convs, the TMA kernel's NDHWC entry, no cat / pad / narrow copies; WO-3b-iv B2, on by default since the oracle gate: 63.97 dB) | `FASTVIDEO_WAN_VAE_FAST=0`: f32 NCDHW (`Tensor::conv3d`, cuDNN or the implicit GEMM per `FASTVIDEO_CONV3D`) |
| Text K/V, text embedding, time modulation | computed once (per denoise, per timestep vector) | `FASTVIDEO_WAN_COND_CACHE=0` |
| UMT5 prompt disk cache | `wan gen`: `<clip dir>/../text-cache`; CLI: `~/.cache/fastvideo/wan-text` | `--no-text-cache`, `FASTVIDEO_WAN_TEXT_CACHE=off` |
| Negative prompt | encoded only when a sampler reads it (not for DMD, rCM or guidance 1) | |
| FastWan attention | dense at every length (`fastwan21-1.3b`, `fastwan21-1.3b-taehv`: `vsa = false` in `families/wan.toml`) | VSA opt-in only, lossy: `FASTVIDEO_VSA=1` / `fv-gpucheck --vsa` (`FASTVIDEO_VSA_SPARSITY`, default 0.8); see "Attention default" below |
| Sol-Attn | off | `FASTVIDEO_WAN_SOL_ATTN=1` (14B: 10 dense transformer calls and layer 0; 1.3B: layer 0 only) |
| SF-Wan sampling | block by block through the KV cache (FastVideo's causal DMD), flash attention | `FASTVIDEO_WAN_CAUSAL_AR=0` (whole clip, masked), `FASTVIDEO_WAN_CAUSAL_FLASH=0` (composed reference) |
| TeaCache / Sol caches | off | `FASTVIDEO_TEACACHE=1`, `FASTVIDEO_WAN_SOL_CACHE=teacache\|easycache\|taylorseer` |

### Attention default: dense; VSA is lossy opt-in (2026-12-13)

FastWan serves **dense attention by default at every length**. The
`fastwan21-1.3b` and `fastwan21-1.3b-taehv` variants previously defaulted
to VSA at sparsity 0.8 (`vsa = true`, recipes `fastwan21-1.3b-dmd3-vsa*`);
they now serve dense (`fastwan21-1.3b-dmd3-dense*`, `FASTVIDEO_VSA=0` in
the process plan). VSA remains available as an explicit opt-in only
(`FASTVIDEO_VSA=1`, `fv-gpucheck --vsa`, a VSA checkpoint id with the flag
set) and is labelled lossy wherever it is offered. No sparsity default
replaces dense: lowering sparsity is not the fix (below).

Why, measured 2026-12-13 in the fastwan-rs track (RTX 4090, native
weights, 832x480x81, seed 7; fastwan-rs PR #25 mirrors this change there):

- VSA@0.8 **duplicates subjects**: two trains morphing into each other,
  2-3 red balls on a morphing table. Dense attention renders one coherent
  subject in both prompts.
- It is faithful-but-lossy upstream VSA, not a kernel bug: the CUDA VSA
  kernel matches the CPU reference at the real grid (rel-L2 0.00227), and
  an exact-semantics torch VSA oracle duplicates subjects the same way.
  Gate weights are negligible.
- Sparsity 0.6 still duplicates; 0.4 fixes the train but not the ball, at
  dense-level cost. So no sparsity setting is a safe default.
- Cost of the dense default, fastwan-rs measurements at 81 frames on a
  4090 (not fastvideo-rs timings): dense about 1.97 s/step against VSA
  1.12 s/step. The gold latencies for `fastwan21-1.3b*`
  (`lab/gold/fastwan21-1.3b*.toml`, `docs/perf/tiers.md`) were measured
  under the old VSA default and are stale for the served default until a
  dense gold run replaces them.

The historical cells below ran VSA 0.8 as labelled; their numbers stand
as measurements of that route, not of the current default.

Other fixes in the same pass:

- A model id containing `vsa` no longer sets `FASTVIDEO_SDPA=sparse`. That
  setting sent cross-attention to the host-only `attn::block_sparse_sdpa`.
  `FASTVIDEO_VSA=1` alone enables the device VSA kernels, in self-attention
  only.
- The TeaCache, Sol TeaCache, EasyCache and A14B decision metrics reduce on
  the device (`ops::abs_diff_sums_device`); only two scalars come back.
- The Sol-Attn dense-step guard counts transformer calls (cond, then uncond),
  as the reference's per-forward step clock does. It no longer counts denoise
  steps, which gave 14B twice the intended dense steps.
- The Morton3D reorder is a device row gather over an index buffer uploaded
  once per grid. Before, each call gathered q/k/v/out through `host_cow`.
- `tokenizer.json` (16 MB) is parsed and hashed once per process. Before, it
  cost ~0.45 s on every request.

### FastWan 1.3B: before and after

DMD 3 steps (1000/757/522), 480x832, 81 frames, VSA 0.8 (the default at
the time; dense since 2026-12-13, see "Attention default" above), one
RTX PRO 6000 (sm_120). Each cell is warm, medians over the 5 prompts of
`prompts-eval.json`.
Times are in seconds. LPIPS(alex) is the median over prompts of each clip's
mean against the reference cell's clip.

| Cell (run) | Text | Denoise | Decode | Total | Peak MiB | vs | LPIPS | PSNR dB |
|---|---|---|---|---|---|---|---|---|
| **Baseline**: pre-change code, Wan VAE chunk 1 (`425784e-09270342` `wan13-dmd`) | 1.28 | 2.49 | 3.16 | **6.95** | 23 908 | | | |
| Dense attention, pre-change (`wan13-dmd-dense`) | 1.25 | 3.29 | 3.16 | 7.71 | 23 876 | baseline | 0.539 | 12.3 |
| After this pass, f32 activations (`35607a6-09270404` `wan13-dmd`: TAEHV, caches) | 0.50 | 2.50 | 0.34 | **3.35** | 23 044 | full VAE | 0.033 | 32.8 |
| same, full VAE chunk 1 (`wan13-dmd-fullvae-chunk1`) | 0.45 | 2.50 | 3.14 | 6.11 | 24 004 | | byte-identical to the baseline's frames | |
| same, full VAE chunk 2 (`wan13-dmd-fullvae`) | 0.52 | 2.50 | 2.97 | 6.05 | 29 540 | chunk 1 | 0.000 | 61.4 |
| same, caches off (`wan13-dmd-nocache`) | 0.49 | 2.50 | 0.34 | 3.33 | 23 428 | cached | byte-identical (5/5 sha) | |
| **Final** with the bf16 DiT kernels merged (`d18eae2-09270447` `wan13-dmd`) | 0.04 | 1.96 | 0.31 | **2.32** | 23 044 | | | |
| final, caches off (`wan13-dmd-nocache`) | 0.06 | 1.96 | 0.31 | 2.34 | 23 044 | final | byte-identical (5/5 sha) | |
| final, full VAE (`wan13-dmd-fullvae`) | 0.04 | 1.96 | 2.92 | 4.93 | 29 700 | final | TAEHV vs VAE 0.032 | 32.8 |
| final + Sol-Attn 1.3B (`wan13-dmd-sol`, lossy) | 0.04 | 1.80 | 0.31 | 2.17 | 23 140 | final | 0.476 | 13.1 |
| final + TeaCache 1.3B (`wan13-dmd-teacache`, lossy) | 0.04 | 1.96 | 0.31 | 2.32 | 23 428 | final | 0 (never reuses in 3 steps) | |
| final, dense attention (`wan13-dmd-dense`) | 0.04 | 2.64 | 0.30 | 2.99 | 23 108 | final | 0.547 | 12.1 |
| **Upstream FastVideo** (`e90be598`, `a535bf3-09270324` `fv-fastwan13-dmd`) | 0.09 | 3.48 | 3.43 (+0.08 post, +0.40 mp4) | **7.63** | 30 246 (torch) / 34 388 (smi) | | | |

What each change bought (same process state, same run unless noted):

- **TAEHV by default**: the decode drops from 2.97–3.14 s to 0.31–0.34 s. The
  frames stay close to the full VAE: LPIPS 0.03, PSNR 32.8 dB. They are
  softer, with sharpness ratio 0.73 on `h3-demo` and 1.02 median. The gate
  fails that one prompt's sharpness, and its performance check uses
  `denoise_s`, which TAEHV does not change. The full VAE stays one switch away.
- **Full-VAE chunk 2**: decode 3.14 → 2.97 s (−5%). Peak goes up 5.5 GiB. The
  frames are not byte-identical to chunk 1 (PSNR 61 dB, LPIPS 0.000).
- **Streaming writer**: the mp4 is finished inside the decode (the upstream
  column adds 0.4 s of VideoSave after its decode). It lands in the harness
  commit, so the baseline already has it.
- **Text**: skipping the unused negative prompt took text from 1.28 to
  0.50 s. Parsing `tokenizer.json` once took it to 0.04 s. A disk-cache hit
  costs 0.009 s, against 0.02–0.26 s to encode (`h3-demo`, the only prompt
  seen twice per cell, is the hit).
- **Invariant caches** (text K/V, text and time embeddings): byte-identical,
  and no measurable denoise change at this shape (1.96 vs 1.96 s). The
  cross-attention K/V over 512 text tokens is small next to 32 760-token
  self-attention.
- **Sol-Attn on 1.3B** (lossy, opt-in): denoise −8%. LPIPS 0.48 against the
  VSA baseline is about the same distance as dense vs VSA (0.55): a different
  sparse approximation of a VSA-trained student gives a different sample.
  Not a default.
- **TeaCache (1.3B poly, threshold 0.08)**: a 3-step DMD schedule gives it no
  step to skip (it always computes the first step, and the accumulator
  crosses the threshold). The output is byte-identical to the baseline.

Against upstream FastVideo on the same card, the final is 2.32 s vs 7.63 s
(3.3x). Denoise is 1.96 vs 3.48 s, decode + mp4 is 0.31 vs 3.9 s (their
full VAE, then VideoSave), and text is 0.04 vs 0.09 s. Upstream's torch peak
is 30.2 GiB, ours 22.5 GiB in use.

### Wan2.1 T2V-14B on H100 (2026-09-27)

480x832, 81 frames, UniPC 50 steps, CFG 5, flow shift 3.0 (FastVideo
`WanT2V480PConfig`), the matrix prompt, seed 1024. One **NVIDIA H100 80GB
HBM3** in US-CA-2 (`fv-weights-b200-us`). The RTX PRO 6000 had no stock
there from 11:33 to 11:55 UTC. Image `sha-d18eae2`, run
`wan/d18eae2-09271156`. The 50-step cells run one cold generation each (no
`--warm`), with the load excluded. Upstream: `fv-wan21-14b`, run
`upstream/36ce5a2-09271156`, on the same GPU type. It used image
`fastvideo-rs-upstream-fastvideo:sha-7a0f247` (FastVideo `e90be598`),
`FLASH_ATTN` requested, and fell back to Torch SDPA because the image has no
`flash_attn` wheel. It ran one excluded warm-up, then the median of 3.
LPIPS(alex), PSNR and sharpness are against `wan14`.

| Cell | Text s | Denoise s | Decode s | Total s | Peak MiB | Steps computed | LPIPS mean / max | PSNR dB | Denoise speedup | Gate (lossy) |
|---|---|---|---|---|---|---|---|---|---|---|
| `wan14` (baseline) | 0.64 | 432.27 | 2.52 | **435.45** | 57 246 | 50/50 | — | — | 1.00x | — |
| `wan14-easycache` (0.036, retain 7) | 0.62 | 185.17 | 2.63 | 188.43 | 56 478 | 21/50 | 0.037 / 0.050 | 26.1 | 2.33x | fail: warm; sharpness 0.949 (min 0.95) |
| `wan14-teacache` (Sol TeaCache 0.12) | 0.63 | 69.90 | 2.52 | 73.08 | 57 982 | 8/50 | **0.561 / 0.571** | 15.1 | 6.18x | fail: warm; sharpness 0.81; jitter 1.58; LPIPS |
| `wan14-sol` (Sol-Attn tau 1.0) | 0.65 | 292.05 | 2.52 | 295.24 | 57 758 | 50/50 | 0.164 / 0.179 | 20.0 | 1.48x | fail: warm only (sharpness 0.978) |
| `wan14-fullstack` (EasyCache + Sol-Attn) | 0.65 | 133.96 | 2.57 | **137.20** | 56 702 | 21/50 | 0.150 / 0.172 | 20.6 | 3.23x | fail: warm; sharpness 0.920 |
| `wan14-4step` | 0.67 | 34.61 | 2.56 | 37.85 | 56 254 | 4/4 | | | | |
| `wan14-4step-nocache` (`WAN_COND_CACHE=0`, no text cache) | 0.59 | 34.61 | 2.51 | 37.73 | 56 254 | 4/4 | 0.0001 vs `wan14-4step` | 63.5 | | **off-identity fails**: frames differ |
| **Upstream FastVideo** `fv-wan21-14b` | 0.06 | 499.79 | 2.32 (+0.06 post, +0.29 save) | **502.63** | 76 227 (torch) | 50/50 | | | | |

What the run shows:

- **Baseline vs upstream**: 435.5 s vs 502.6 s, 1.15x. Denoise is 8.65
  s/step vs 10.0 s/step. Peak memory is 55.9 GiB vs 74.4 GiB (torch).
  Ours is a single cold generation and upstream is a warm median, so the
  comparison does not favour ours. The fullstack arm is 3.66x upstream's
  total.
- **The gate fails every lossy arm on `performance/warm`**. The 50-step
  cells are cold by design (see the matrix comment), and
  `gate-policy.toml` requires a warm-up for promotion. Apart from that
  check, Sol-Attn passes (LPIPS 0.16, sharpness 0.98). EasyCache misses
  sharpness by 0.001 (0.949), and fullstack misses it at 0.92.
- **Sol TeaCache (threshold 0.12) is far too aggressive on 14B**. It
  computes 8 of 50 steps, and LPIPS is 0.56. Do not use it at this
  threshold.
- **The exact-cache identity does not hold on 14B**. `wan14-4step` and
  `wan14-4step-nocache` differ (`frames_sha256` `5211920c…` vs
  `2d36a122…`, PSNR 63.5 dB, LPIPS 0.0001). The same pair was
  byte-identical on 1.3B. It is not yet known whether this comes from the
  invariant caches under CFG batching or from run-to-run nondeterminism on
  sm_90. A repeat of `wan14-4step` would tell them apart. Reported, not
  fixed (model code).
- Load (not in the totals): ours about 150–190 s per cell from the network
  volume (UMT5 f32 and the fp32 DiT converted to bf16). Upstream 147.6 s.
- 720p (FastVideo's registry default for this checkpoint:
  `WanT2V720PConfig`, 720x1280, shift 5.0) was not run. It costs about
  4x per generation.

### Wan2.2 TI2V-5B

What runs (2026-09-27):

- **VAE** (`wan/vae22.rs`): Diffusers `AutoencoderKLWan` with the Wan 2.2
  config, read from `vae/config.json` (`WanVaeConfig::from_dir`: z 48,
  encoder base 160, decoder base 256, `is_residual`, `patch_size` 2, the
  48 latent means / stds). Around the network: `patchify` / `unpatchify`
  (2×2 space-to-channel, 12 channels in and out, 16× spatial in all).
  Encoder: residual down blocks (resnets + downsampler + `AvgDown3D`
  shortcut); the downsampler pads right/bottom only and runs its stride-2
  time conv after the spatial conv. Diffusers' chunked encode (frame 0,
  then 4 frames per pass, feat cache). Decoder: residual up blocks (3
  resnets, an upsampler that keeps the width, a `DupUp3D` shortcut that
  drops `factor_t - 1` frames on the first chunk). The decode reuses the
  Wan 2.1 streaming loop (2 latent frames per pass, f32 activations, cuDNN
  convs picked per shape). A causal conv or upsample conv whose tensor
  would pass cuDNN's 4 GB limit is split along frames (the 704x1280 last
  stage at 2 latents per pass is 4.6 GB).
- **Geometry**: latents `[48, (F-1)/4+1, H/16, W/16]` from the VAE config
  (704x1280x121 → 48x31x44x80, 27 280 tokens).
- **TI2V image-to-video** (`--image`): the image is resized to the request,
  encoded (posterior mean), normalized, and pinned to latent frame 0 before
  the first step and after every step (FastVideo
  `WanDenoisingStage.finish_step`). Its tokens run at timestep 0: the DiT
  takes one timestep per (batch row, latent frame) — Diffusers'
  per-token `expand_timesteps` input is constant over a frame's tokens — and
  every modulated op sees the tokens as `[b·T, S/T, dim]`, so the fused
  AdaLN / residual kernels are unchanged. CFG stays one batch-2 forward.
- **TAEHV `taew2_2`** (48 channels, patch 2, the taeh3 network with Wan's
  plain trim) is fetched by `fetch_taehv.sh` and opt-in for the base
  checkpoint (`FASTVIDEO_WAN_VAE=taehv`).
- Defaults (FastVideo `WAN_2_2_TI2V_5B` preset, Diffusers scheduler config):
  704x1280, 121 frames at 24 fps, 50 UniPC steps, CFG 5, flow shift 5, the
  Chinese negative prompt. FastVideo generates an image-to-video request at
  the 480x832 area whatever the requested size (`input_validation.py`
  `best_output_size`), so the I2V cells run 480x832 with an 832x480 image
  (`scripts/gpu/fixtures/ti2v-beach-832x480.jpg`, from FastVideo's assets).

Parity (`fv-gpucheck wan oracle` against `scripts/gpu/upstream/oracle_wan22.py`,
Diffusers 0.40.0, H100 80GB; runtime `wan/cfce899-09271307`, upstream dump
`cfce899-09271304`). The same inputs go to both sides.

| Tensor | Production (`--mode fast`) | Exact f32 (`--mode exact`) |
|---|---|---|
| VAE encode, 9 frames 704x1280 → `[48, 3, 44, 80]` | rel-L2 1.85e-3, max-abs 8.2e-3 | 1.81e-3, 1.7e-2 |
| VAE decode of those latents → `[3, 9, 704, 1280]` | rel-L2 1.78e-3, **PSNR 65.7 dB**, max-abs 2.5e-2 | rel-L2 1.37e-4, max-abs 1.8e-3 |
| DiT patch embedding | 3.7e-3 | |
| DiT time projection (t2v / i2v per frame) | 2.8e-3 / 2.7e-3 | |
| DiT block 0 / 15 / 29 (t2v) | 3.4e-3 / 5.6e-2 / 2.1e-2 | |
| DiT output, t2v (t = 781) | rel-L2 2.69e-2, cosine 0.99964 | |
| DiT output, i2v (frame 0 at t = 0) | rel-L2 1.47e-2, cosine 0.99990 | |

- Production mode picks bf16 cuDNN convolutions for most VAE shapes; exact
  f32 decode is 10x closer.
- The encode stays at 1.8e-3 in both modes. That is smaller than any
  latent-space effect, but it does not come from our conv precision. The
  likely source is TF32 in the reference's convs: PyTorch allows TF32 for
  cuDNN convs by default. Not bisected.
- The DiT's error starts at the bf16 level: 3e-3 at the input and block 0.
  It grows to 2–5e-2 through the middle blocks and ends at 2.7e-2
  (t2v) / 1.5e-2 (i2v). No block jumps. This is the depth-amplified bf16
  profile seen on H3 (docs/oracle.md), not a systematic error.
- TAEHV `taew2_2` on the same latents: PSNR 35.5 dB against the Diffusers
  VAE decode.

Timings, H100 80GB HBM3. No RTX PRO 6000 or H200 was in stock in US-CA-2,
so both sides ran on H100. Warm; medians over the five prompts of
`prompts-eval.json`; seconds. Ours: run `wan/cfce899-09271307`. Upstream:
`upstream/f5d6595-09271218`, one run per prompt after one warm-up.

| Cell | Text | Denoise | Decode (incl. mp4) | Total | Peak |
|---|---|---|---|---|---|
| **Ours T2V** 704x1280x121, full VAE (`wan5b`) | 0.07 | 141.5 | 9.47 | **151.1** | 62 272 MiB in use |
| Ours T2V, TAEHV `taew2_2` (`wan5b-taehv`) | 0.07 | 140.6 | 0.70 | **141.4** | 32 416 MiB |
| Upstream FastVideo T2V (`fv-wan22-5b`) | 0.10 | 166.6 | 6.89 + 0.23 post + 1.24 mp4 | **175.2** | 44 229 MiB torch / 67 016 MiB smi |
| **Ours I2V** 480x832x121 (`wan5b-i2v`, one prompt) | 0.02 | 41.0 | 3.92 | **45.0** | 51 856 MiB |
| Upstream FastVideo I2V (`fv-wan22-5b-i2v`) | 0.06 | 62.8 | 3.13 + 0.09 + 0.54 | **66.7** | 40 762 MiB torch / 51 325 MiB smi |

- **Denoise.** Ours is 2.83 s per step against upstream's 3.33 s (both are
  one batched CFG forward pair at 27 280 tokens), 15% faster. I2V is 35%
  faster, at 11 700 tokens.
- **Decode.** Our full VAE (f32 activations, cuDNN picking bf16 convs per
  shape) takes 9.5 s against FastVideo's 6.9 s decode + 1.5 s post/mp4. It is
  the one stage where upstream is faster; FastVideo runs its decode in
  bf16 (`vae_decode_precision`).
- **Totals.** Ours is 1.16x faster on T2V (151.1 vs 175.2 s) and 1.48x on
  I2V (45.0 vs 66.7 s).
- **TAEHV.** It cuts decode to 0.7 s and peak memory to 32 GB (the full VAE's
  2-latent chunks at 704x1280 are the 62 GB peak). Against our full-VAE clips:
  LPIPS 0.035–0.104 (median 0.064), PSNR 27.7–36.6 dB (median 31.8). It stays
  opt-in for the base checkpoint.
- **Peak memory.** Ours is higher than upstream's torch peak because UMT5 stays
  resident in f32 and the full VAE decodes 2 latent frames per pass.
- **I2V check.** The I2V clip is checked for frame count and a non-flat
  middle frame only. Its first frame was not compared against the input
  image here.

To rerun (since ADR-0019 §22.17, the fv-lab tier `wan`; the run above was on
`fv-weights-b200-us`, deleted 2026-10, and the trees are R2-only since 2026-10-13):
`fv-lab oracle --family wan --sha <7> --cells wan5b-oracle,wan5b-oracle-diff,wan5b-oracle-exact,wan5b-oracle-exact-diff --yes`
(the `fastvideo` upstream pod makes the `wan22-ti2v` reference from the R2 tree
and is deleted once it is fetched), and the recipe arms with
`fv-lab pod up --sha <7> --family wan --cells wan5b,wan5b-taehv,wan5b-i2v --yes --wait`
(`fv-lab oracle --cells` takes reference cells' arms only). The
five-prompt medians (`FV_PROMPTS=5`) have no fv-lab form yet (fv-lab refuses
`FV_PROMPTS`; a prompt set is a cell's workload). The script path that ran
them (`runpod-matrix.sh wan` with `FV_PROMPTS=5`) went in S8 (ADR-0019
§22.20): a 5-prompt cell is the way to rerun them. The upstream bench cells `fv-wan22-5b,fv-wan22-5b-i2v` are `pod.sh` cells, run
apart (`scripts/gpu/upstream/`).

Not ported here: the one-pass Wan 2.1 encoder (`WanEncoder::load_wan_2_1`)
still pads its stride-2 downsampler symmetrically, runs the time conv before
the spatial conv, and encodes the clip in one pass; Diffusers pads
right/bottom, runs the time conv after, and skips it on the first frame. The
2.2 encoder does it the Diffusers way, and so does the chunked Wan 2.1 encoder
(`wan/vae21_encode.rs`), which the Wan pipeline's I2V conditioning uses since
2027-01-01 (next section). The one-pass encoder is left to gen3c and Cosmos,
unchanged and untested against Diffusers.

### Wan 2.2 I2V-A14B (LightX2V 4-step)

Variants `wan22-i2v-a14b-4step` (the Wan 2.1 VAE) and
`wan22-i2v-a14b-4step-taehv` (`taew2_1`), `families/wan.toml`; served by
`configs/serve/runpod-wan22-i2v.toml` (pool and preset `wan22-i2v`).
Image-to-video only: a request without a first frame is refused.

- **Weights.** `wan22-i2v-a14b-lightx2v-4step` holds LightX2V's two step-
  distilled experts (`lightx2v/Wan2.2-Distill-Models` @ 5269908, Apache-2.0),
  one safetensors file each, bf16, 1095 tensors under the original Wan names.
  `wan/experts.rs` maps a file and answers Diffusers names over it, so the
  loader that reads a Diffusers transformer reads these unchanged
  (`WanPipeline::load_with_experts`, `[variants.engine.experts]` in the family
  file). The text encoder, tokenizer and VAE are Wan 2.1's, from
  `fastwan21-1.3b`.
- **DiT.** The A14B architecture with 36 input channels: 16 of noise, 4 of
  mask, 16 of the encoded clip. No CLIP image encoder and no image
  cross-attention (`image_dim` and `added_kv_proj_dim` are null, unlike Wan
  2.1 I2V).
- **Conditioning.** The VAE encodes the image followed by zero frames, for the
  whole clip, as the release does; the mask is 1 on latent frame 0. The
  chunked encoder (`encode_opening_frame`) gives the same latents as encoding
  that clip of zeros (`an_opening_frame_encodes_as_its_clip_of_zeros`).
- **Sampler.** LightX2V step-distill Euler, `[1000, 750, 500, 250]` at shift 5
  (1000 / 937.5 / 833.3 / 625), no CFG. The expert boundary is 0.9 (900 on the
  timestep scale), so the high-noise expert runs steps 1-2 and the low-noise
  one steps 3-4.
- **Memory.** An expert is 26.6 GiB. `FASTVIDEO_WAN_MOE=auto` keeps both on
  the GPU when they fit and otherwise swaps them at the boundary, the idle one
  in pinned host memory (about 54 GB for the pair).
- **Limits.** Up to 1280x720 and 81 frames at 16 fps; short edges 720 and 480.

`fv-gpucheck engine --model wan22-i2v-a14b-4step --image <png|jpeg>` runs one
serve job. Not compared with the release's own pipeline on the same noise.


## DiT kernels (bf16 activations, fusion, FP8, block-causal attention)

### bf16 activations (default)

`WanPipeline::load_with` makes bf16 activations the process default, as the
H3 and LTX-2 pipelines do. FastVideo runs the Wan DiT in bf16
(`dit_precision`), UMT5 and the VAE in fp32 (`text_encoder_precisions`,
`vae_precision`): `Umt5Encoder::forward` and `AutoencoderKlWan`'s encode /
decode run inside `with_bf16_act(false)`, and the residual stream becomes
bf16 after the patch embedding. `FASTVIDEO_BF16_ACT=0` restores f32
activations everywhere (the numerics before this change).

The block keeps FastVideo's rounding points (`wan::fuse`):

| Step | Reference | Here |
|---|---|---|
| norm1 + AdaLN | `bf16(LN(h.float()) * (1 + scale) + shift)` | `ln_adaln_e` (one rounding) |
| self-attn residual + norm2 | `ScaleResidualLayerNormScaleShift`, f32 compute: hidden `h + a * gate` in f32; norm2 (affine) reads the **unrounded** sum; both cast to bf16 | `fuse::self_residual_norm` |
| cross residual + FFN norm | `h + a` in bf16; `FP32LayerNorm` rounds to bf16, then `* (1 + scale) + shift` in f32, rounded | `fuse::cross_residual_norm_mod` |
| FFN residual | `ScaleResidual`: `h + ff * gate` (bf16 x f32 → f32), rounded once | `fuse::gate_residual` |
| q/k norm (across heads) | `RMSNorm.forward_native`: `bf16(x * rsqrt(mean(x²) + eps))`, then `* w` in bf16; RoPE in f32, rounded once | `fuse::qk_norm_rope` (`wan_qk_norm_rope16`) |
| bias + GELU | `addmm` with the bias in the epilogue, then GELU-tanh in bf16 | unchanged: cuBLASLt bias epilogue + bf16 `mx_unary` (both were already bf16 in / out) |

Every step reads bf16 operands directly (no widening copies); the previous
f32-activation path is untouched.

### Residual + norm fusion (`FASTVIDEO_WAN_FUSE`, default on)

The two residual + norm steps run as one kernel each (`wan_res_ln`). `=0`
runs the same math as two kernels (`wan_res_gate` stores what `wan_ln`
reads: the f32 sum for the self-attention residual, the bf16 hidden for the
cross one). All three kernels spell every operation with `_rn` intrinsics, so
no FMA contraction separates them: fused and unfused clips are byte-identical
(`frames_sha256` equal, compare-clips off-identity pass on all 5 prompts).

### FP8 (`FASTVIDEO_WAN_QUANT=off|w8a8|mxfp8`)

`WanQuantPlan` quantizes every block's attention (self and cross) and FFN
linears — FastVideo `fp8_config._FP8_SUFFIXES` for Wan: `to_q/k/v`,
`to_out`, `ffn.fc_in/fc_out`. W8A8 keeps one tensor scale per original
linear (fused QKV / KV are sections); MXFP8 takes each stack whole. The I2V
image K/V, the VSA gate, embedders and the head stay bf16. Unset: MXFP8 on
sm_100-class GPUs (block-scaled FP8 tensor cores, the H3 default there),
off elsewhere — on RTX PRO 6000 neither recipe won speed and quality (below).
`FASTVIDEO_FP8` (W8A8 on every linear) still applies and takes precedence
per linear.

### Datacenter dense attention (`attn_dc.cu`, default on B200 and H100 / H200)

Dense SDPA at head dim 128 on a 10.0 (B200) or 9.0 (H100 / H200) device runs
`attn_dc.cu`; every other GPU keeps the mma.sync kernels (sm_120 unchanged).

- `fa_dc100_fwd_d128` (sm_100a): tcgen05 MMA into tensor memory, TMA loads,
  warp-specialised in the FlashAttention-4 / CUTLASS sm100 FMHA order (256
  queries per CTA as two 128-row tiles; one MMA thread; TMEM S0 | S1 | O0 |
  O1; P written over S and read by the P.V MMA from TMEM; one thread per
  query row for the softmax, which also rescales O in TMEM when a row's max
  grows).
- `fa_dc90_fwd_d128` (sm_90a): wgmma + TMA, FlashAttention-3 structure (a
  producer warpgroup, two consumer warpgroups of 64 rows; QK of tile j and
  PV of tile j-1 in flight while the softmax of tile j runs).

Same per-row arithmetic as `flash_mma_fwd2` except the max advances per 128
keys, so both agree with V2 to bf16-P rounding (rel L2 1e-4 to 8e-4), not
bit for bit. `fv-gpucheck kernels` (group `attn_bench`, Rust path, bf16 out):

| GPU | shape | V2 TFLOPS | dc TFLOPS | cuDNN SDPA (torch) |
|---|---|---|---|---|
| B200 | H3 768p | 369 | 1173 | 1490 |
| B200 | LTX 1080p 20 s | 372 | 1148 | 1401 |
| B200 | LTX 4K 5 s | 373 | 1152 | 1405 |
| H100 SXM | H3 768p | 303 | 616 | 598 |
| H100 SXM | LTX 1080p 20 s | 326 | 565 | 587 |
| H100 SXM | LTX 4K 5 s | 321 | 570 | 632 |

Escape hatch everywhere: `FASTVIDEO_FLASH_KERNEL=v2` (or `[kernels]
dense_attention = "nvcc:v2"`). build.rs builds the arch-specific cubins
(sm_90a, sm_100a) next to the per-SM kernels.cu cubins.
`scripts/gpu/upstream/attn_dc_bench.cu` (pod step `bench:attn_dc`, dev loop
`dev:attn_dc`) is the standalone parity / timing harness; `fv-gpucheck
kernels --groups attn_dc` the Rust parity group. Sol, VSA and block-causal
still run mma.sync on these GPUs.

### Block-causal flash attention (SF-Wan, `FASTVIDEO_WAN_CAUSAL_FLASH`, default on)

SF-Wan's self-attention takes one of two routes (see "SF-Wan: FastVideo's
causal inference" below). The default, block by block through the KV cache,
is unmasked attention of a block's queries against the cache window: the
dense flash kernel with `Sq != Sk` (`rt::sdpa::Plan::kv_window`). The whole-clip
route (`FASTVIDEO_WAN_CAUSAL_AR=0`) uses the masked kernel
`flash_mma_fwd2_causal_d{64,128}`. It takes the mask as parameters
(`BlockCausal`: tokens per block, window in blocks counting the query's
own, sink blocks). It walks only the sink tiles and the causal band of key
tiles that a 128-query CTA can see. Tiles that straddle the boundary are
masked per score with `-inf`, which the online softmax treats as an absent
key. The arithmetic is the dense V2 kernel's, and that kernel's code is
unchanged. `FASTVIDEO_WAN_CAUSAL_FLASH=0` sends both routes to
`sdpa_composed` (f32 scores and softmax; the whole-clip route materializes
the `[S, S]` mask), the reference path. So do CPU runs,
sequence-parallel shards and unsupported head dims.

The whole-clip mask is FastVideo's `_prepare_blockwise_causal_attn_mask`
(`causal_temporal_mask`). Blocks are `num_frames_per_block` (3) latent
frames, and a query sees keys before the end of its block. A window of
`local_attn_size` frames counts back from that end, token-granular. The
query always sees itself, and there is no sink. The kernel takes windows of
whole blocks, and any other window is refused
(`attn::block_causal_for`). FastVideo's inference never uses this mask.

### Measurements: FastWan 1.3B, 480x832, 81 frames, RTX PRO 6000 (sm_120)

DMD 3 steps, VSA (the checkpoint's gates), warm, medians over the 5 prompts
of `prompts-eval.json`, one pod (image `sha-f6e8c66`, run
`wan/f6e8c66-09270353`). Baseline `wan13-f32act` = `FASTVIDEO_BF16_ACT=0`,
the pre-change numerics. LPIPS is the mean over prompts of each clip's mean
LPIPS against the baseline clip (per prompt in brackets). Gate: `fv-gpucheck
gate`, `scripts/gpu/gate-policy.toml`.

| Arm | Denoise s | Decode s | Total s | Peak MiB | LPIPS vs f32act | Gate vs f32act |
|---|---|---|---|---|---|---|
| f32act (pre-change) | 2.498 | 3.107 | 6.90 | 24 036 | — | — |
| bf16act (`WAN_FUSE=0`) | 2.008 | 3.110 | 6.37 | 23 908 | 0.107 (0.021 / 0.184 / 0.113 / 0.121 / 0.096) | pass, 1.24x |
| **fuse (default)** | **1.961** | 3.105 | 6.12 | 24 036 | 0.107 (identical to bf16act) | pass, 1.27x |
| mxfp8 | 2.025 | 3.110 | 6.41 | 23 428 | 0.215 | pass, 1.23x |
| w8a8 | 2.190 | 3.110 | 6.29 | 23 332 | 0.207 | **fail** (sharpness 0.94 on spark-mountain-lake) |

Against their own parent: fuse vs bf16act is byte-identical (exact gate:
off-identity pass; performance 1.024x, under the 1.03 experimental bar — the
fusion saves ~45 ms of 2 s here; the kernel-level win is below). mxfp8 vs
fuse: 0.968x, LPIPS 0.202 → fail (performance). w8a8 vs fuse: 0.896x,
LPIPS 0.215 → fail (performance and quality). Text-encoder time varies
0.98–1.28 s between cells (UMT5 is f32 in all arms).

What changed the default: bf16 activations and the fusion (both pass, and
bf16 is how FastVideo runs the DiT). FP8 stays off on sm_120: at 32 760
tokens x 1536 the 1.3B's GEMMs are too small for FP8 to beat bf16 once the
activation quantize pass is paid, and both recipes move LPIPS twice as far
as bf16 does. MXFP8 remains the sm_100 default by analogy with H3 (not
measured on B200 in this change).

Kernel timings (`fv-gpucheck kernels --groups wan_fusion`, 32 760 x 1536):
self-attention residual + norm2 0.369 ms fused vs 0.679 ms unfused; cross
residual + FFN norm 0.363 vs 0.572 ms; the f32-activation chain for the
same two steps 1.42 ms.

### Block-causal attention checks (`fv-gpucheck kernels --groups wan_causal_attn`)

RTX PRO 6000, image `sha-f6e8c66` (run `wankernels/f6e8c66-09270420`,
exact GEMM math). Synthetic bf16 Q/K/V (std 1); limit 2e-2 max abs error.

Before blocks: the window then counted frames back from the query's frame,
and the kernel now counts blocks, the query's own included.

| Case (b, h, S, d; frame tokens, window, sink) | vs f64 SDPA | vs `sdpa_composed` |
|---|---|---|
| 1, 2, 300, 128; 60, 0, 0 | 1.27e-3 | 1.27e-3 |
| 2, 3, 257, 128; 37, 2, 0 | 1.56e-3 | 1.56e-3 |
| 1, 2, 511, 128; 50, 3, 1 | 1.69e-3 | 1.69e-3 |
| 1, 4, 190, 64; 19, 0, 2 | 1.46e-3 | 1.46e-3 |
| 1, 1, 129, 128; 1, 0, 0 (per-token causal) | 2.02e-3 | 2.02e-3 |
| 1, 2, 640, 128; 128, 1, 0 | 9.1e-4 | 9.1e-4 |
| 1, 2, 96, 64; 200, 0, 0 (one frame) | 9.6e-4 | 9.6e-4 |

All pass (the composed path itself is within 1e-6 of f64 in exact math; the
kernel's error is its bf16 P). With one frame spanning the sequence the
causal kernel equals the dense V2 kernel bit for bit (d = 64 and 128). The
`*_routed_bf16` checks in that run failed by construction: in an exact-math
context `rt::sdpa::Plan::block_causal` takes the composed fallback, not the
kernel; the check now runs only where the fused kernels are the default.

Timing, 12 heads x d 128, 1560 tokens per frame (SF-Wan 1.3B 480x832):

| Frames (tokens) | Causal flash | Dense flash (V2) | `sdpa_composed` (f32 math) |
|---|---|---|---|
| 7 (10 920) | 1.57 ms | 2.32 ms | 40.0 ms |
| 21 (32 760) | 10.91 ms | 17.98 ms | does not fit (two 51 GB f32 `[12, S, S]` buffers) |

The TI2V-5B / T2V-14B arms are in the `wan` tier (`runpod-matrix.sh wan`) but were not run:
see "Not measured" below. SF-Wan is measured in the next section.


### Not measured

- Wan2.2 TI2V-5B kernel arms (`wan5b-{f32act,bf16act,mxfp8}`; the recipe
  cells are measured in "Wan2.2 TI2V-5B" above) and Wan2.1 T2V-14B (bf16act / mxfp8): the cells are in the `wan` family
  (`wan5b-{f32act,bf16act,mxfp8}`, `wan14b-{f32act,bf16act,mxfp8}`; image
  `sha-d18eae2` carries them). Their weights are on `fv-weights-b200-us`
  (US-CA-2) only, and that datacenter had no RTX PRO 6000 for the whole
  hour the driver retried (2026-09-27 04:53–05:53 UTC). The US volume was
  deleted 2026-10; the trees are R2-only since 2026-10-13. To run (the fv-lab
  tier `wan`, fetching each tree from R2 before its arms):
  `fv-lab pod up --sha <7> --family wan --cells wan5b-bf16act,... --yes --wait`.
- SF-Wan on RTX PRO 6000: none was in stock in US-CA-2, so the numbers
  below are from H100. To rerun (the US volume was deleted 2026-10 and
  `sfwan21-1.3b` is R2-only since 2026-10-13; the `sfwan` family and
  `scripts/gpu/oracle.sh` went with `runpod-matrix.sh`, ADR-0019 §22.20):
  the oracle is the `oracle-r2` tier, `fv-lab oracle --family oracle-r2
  --sha <sha> --yes` (its upstream step `r2:sfwan21-1.3b`, its runtime pod's
  merged weight root, ADR-0019 §21), and the SF-Wan cells are the `wan`
  tier's, `fv-lab pod up --sha <sha> --family wan --cells kernels-wan
  sfwan13-81f-flash sfwan13-81f-composed sfwan13-81f-wholeclip
  sfwan13-81f-fullvae --yes --wait`. The upstream bench is `runpod-http.sh
  upstream` with `UP_STEPS=cells:fv-sfwan13` (`UP_IMAGE_TARGET=fastvideo`).
  The 5-prompt medians below need a cell with that prompt set (fv-lab refuses
  `FV_PROMPTS`, ADR-0019 §7).
- MXFP8 on sm_100 (B200): default by analogy with H3, not measured here.
- The fused norm kernels do not yet write MXFP8 activations directly (H3's
  `NormOut::Mx`); with FP8 off on sm_120 they have no consumer there.

## SF-Wan: FastVideo's causal inference (parity)

Reference: FastVideo e90be59, `models/wan/causal_transformer.py`
(`CausalWanSelfAttention`, `_forward_inference`) and
`pipelines/basic/wan/stages/causal_denoising.py`
(`CausalDMDDenosingStage`, run by `WanCausalDMDPipeline`). Checkpoint:
`wlsaidhi/SFWan2.1-T2V-1.3B-Diffusers`. Its `transformer/config.json` sets
none of the causal fields, so `WanVideoArchConfig` defaults apply. Its
scheduler is `SelfForcingFlowMatchScheduler` (shift 5, 1000 steps,
`extra_one_step`).

| | FastVideo | This port before | Now |
|---|---|---|---|
| Generation | Block by block. 3 latent frames per block (`num_frames_per_block`), 7 blocks for 81 frames. | The whole clip (21 latent frames) denoised at once. | As FastVideo (`wan/pipeline.rs causal_dmd_denoise`). |
| Self-attention in inference | A block's queries attend, unmasked, to the KV cache window `[max(0, end - max_attention), end)` up to the end of the block, their own block included (both ways within the block). | A per-latent-frame causal mask over the whole clip: a frame saw itself and earlier frames, not the rest of its block. | As FastVideo (`wan/causal.rs`, `forward_kv`). |
| Window / sink | `local_attn_size` -1 for this checkpoint: a 21-frame cache (`sliding_window_num_frames`), and more frames is an error. `sink_size` 0. With a window, a full cache drops its oldest tokens after the sink frames (`num_evicted_tokens`). | `local_attn_size` 21 frames (no effect up to 21 frames), sink in the mask. | `local_attn_size` -1, sink 0. Rolling eviction ported and unit-tested. |
| KV cache | Per layer: roped K and V in bf16. The next step of the same block overwrites the block's slots. After the last step, a context pass at `t = context_noise` (0) on the clean latents rewrites them. | None. The NVFP4-only host cache (`ar_cache.rs`) went frame by frame. | As FastVideo. |
| RoPE | Absolute, table from `start_frame` (the block's first frame). The `relativistic` policy is opt-in and unused. | Whole-clip table. | Absolute from `start_frame`. `relativistic` not ported. |
| Timesteps | `[1000, 750, 500, 250]` warped through the scheduler table (`timesteps[1000 - t]`): 1000, 937.5, 833.3, 625, fractional into the DiT. sigma(t) = t/1000. | 1000/750/500/250 unwarped, sigmas from FastWan's shift-8 table: 1.0, 0.96, 0.889, 0.727. | As FastVideo (`schedulers::SelfForcingSchedule`). |
| Per step | x0 = x - sigma * v (f64, cast to bf16). Re-noise to the next sigma with a fresh `[B, 3, C, H, W]` bf16 draw from the request generator (3 draws per block). The last step keeps x0. | The same update on the whole clip, one draw per step. | As FastVideo, including the bf16 rounding points. |
| Whole-clip mask (training forward) | 3-frame blocks, token window from the block end, self always visible, no sink. | Per frame. | As FastVideo (kernel for windows of whole blocks). |

`FASTVIDEO_WAN_CAUSAL_AR=0` keeps the whole-clip sampler. With
`FASTVIDEO_WAN_CAUSAL_FPB=1` added, it is exactly the path before this change.
Unit tests (`wan::causal`) cover the cache pointer arithmetic (append,
overwrite, eviction with a sink). They also check that running blocks
through the cache at one timestep gives the whole clip under the blockwise
mask (tiny DiT, CPU, max abs error <= 1e-4).

Not covered: SF-Wan 2.2 A14B / I2V (`sf_wan_2_2_*` presets). They still map
to the non-causal MoE configs, and FastVideo runs them with a 1-frame first
block and two caches.

### Oracle (`scripts/gpu/oracle.sh`, target `sfwan13`; the `oracle-r2` tier since ADR-0019 §21)

This run was on H100 80GB HBM3, because US-CA-2 had no RTX PRO 6000. Both
sides ran on the same GPU type. Runtime image `sha-fadb6f1` (run
`sfwan/fadb6f1-09271211`), upstream `fastvideo-rs-upstream-fastvideo:latest`
(FastVideo e90be59, attention backend TORCH_SDPA; the image has no
flash-attn). Settings: the matrix prompt, seed 1024, 480x832x81.
`oracle_dump.py` hooks the stage and the causal DiT. Our run injects the
initial latents (`sf_latents_in`), the text states (`text_hidden`) and all
21 re-noise draws (`sf_noise_*`), and decodes with the full Wan VAE.

rel-L2 of ours against FastVideo:

| | Before (whole clip, per-frame mask) | Now (flash) | Now (composed) | Floor: ours bf16 vs ours f32 |
|---|---|---|---|---|
| Block 0, step 1, DiT block 0 / 15 / 29 output | — | 7.2e-3 / 2.5e-2 / 1.7e-2 | 7.3e-3 / — / 1.7e-2 | 4.9e-3 / 4.3e-2 / 2.0e-2 |
| Block 0, step 1 prediction (frames 0-2, t = 1000) | **0.403** | 1.9e-2 | 1.9e-2 | 2.3e-2 |
| Block 0 final latents | — | 8.4e-2 | | 9.7e-2 |
| Block 1, step 1: layer 0 / 29 K window (6 frames) | — | 1.3e-2 / 2.7e-2 | | |
| Block 1, step 1 prediction (first read of the cache) | — | 8.2e-2 | 6.8e-2 | 9.6e-2 |
| Block 3 / 6 final latents | — | 0.140 / 0.234 | — / 0.259 | 0.166 / 0.310 |
| Final latents (21 frames) | **0.971** | 0.165 | 0.198 | 0.216 |
| Frames vs FastVideo's mp4: PSNR / LPIPS mean | **11.9 dB / 0.650** | 28.5 dB / 0.071 | | |

The frames-vs-mp4 comparison has its own codec floor: our PNGs against our
own mp4 score 39.0 dB and LPIPS 0.023.

Divergence before the fix starts at the first forward. At t = 1000, with
identical noise and text, frames 0-2 differ by 0.40, because the per-frame
mask hides frames 1-2 from frame 0 and FastVideo's block does not. It then
compounds through the different timesteps (750 vs 937.5), sigmas and
sampling order to 0.97 on the final latents, a different video (LPIPS 0.65).

After the fix, the first forward matches block by block. DiT block outputs
grow smoothly from 7e-3 to 3e-2, with no jump. The first read of the cache
(block 1) is at 8e-2, because the context carries block 0's accumulated
difference. Each K window has FastVideo's length: 74 strided rows for block
0 and 147 for block 1, which is 3 and 6 frames. Every number is at or under
our own bf16-vs-f32 floor. The residual grows block over block as the
chaotic amplification of bf16 rounding, as in the H3 oracle. Layer 15's
attention output sits at 0.26 in both our floor and our comparison with
FastVideo: a large-activation layer, not a divergence. Flash vs composed
(ours against ours) is 1.7e-2 at the first prediction and 0.21 at the end,
the same floor.

### SF-Wan 1.3B timings (H100 80GB HBM3, warm, medians over the 5 prompts)

`runpod-matrix.sh wan` cells (the fv-lab tier `wan` since ADR-0019 §22.17; run by the `sfwan` family until §22.20), 4 steps,
480x832x81, bf16. Upstream: `bench_fastwan.py` (`pod.sh fv-sfwan13`: one
excluded warm-up, then the median of 3 per prompt, median over the same 5
prompts). FastVideo defaults: full VAE (bf16 decode), then VideoSave.

| Cell | Total s | Denoise s | Decode (+ mp4) s | Peak |
|---|---|---|---|---|
| `sfwan13-81f-flash` (default: KV cache, flash, TAEHV) | **4.41** | 3.83 | 0.46 | 22.6 GiB |
| `sfwan13-81f-fullvae` (full Wan VAE) | 6.12 | 3.83 | 2.20 | 31.2 GiB |
| `sfwan13-81f-composed` (`FASTVIDEO_WAN_CAUSAL_FLASH=0`) | 21.0 | 19.85 | 1.08 | 42.2 GiB |
| `sfwan13-81f-wholeclip` (`FASTVIDEO_WAN_CAUSAL_AR=0`, not FastVideo's algorithm) | 2.92 | 2.52 | 0.30 | 21.0 GiB |
| FastVideo `fv-sfwan13` | 7.62 | 4.73 | 2.32 + 0.34 save | 29.5 GiB (torch) |

Against FastVideo, our full-VAE cell (same decoder) is 1.25x faster end to
end, and denoise is 1.24x (3.83 vs 4.73 s). The default with TAEHV is 1.73x.
Text is 0.07 vs 0.09 s.

Flash vs composed, over the 5 prompts: LPIPS 0.040 / 0.053 / 0.469 / 0.206
/ 0.245 (h3-demo, frogyoga, multishot, newsbroadcast, spark-mountain-lake),
PSNR 18-32 dB. The gate passes (lossy). This is the rounding floor above:
the two routes round the attention differently, and the autoregressive
rollout amplifies that across 7 blocks. Flash is 5.2x faster on denoise.
The whole-clip route is faster, but it is a different sampler (LPIPS
0.48-0.72 against the flash cell), kept only as a diagnostic.

TAEHV against the full VAE on the same latents: LPIPS 0.016-0.103, PSNR
28-33 dB.

Kernel checks on this run (`kernels-wan`, H100) all pass: the whole-clip
causal kernel against f64 and the composed path (max abs <= 2.0e-3), and
unmasked causal equal to dense V2 (0 ulps). In this run the
`kv_window_flash_vs_sdpa_composed` check and the `kv_window_timing_3x21f`
note went through the routed entry point. In the exact-math `kernels`
context that entry point takes cuBLAS, not the mma kernel (0.0 difference,
42.9 vs 47.5 ms). Both now call `attn::device_mma_sdpa` directly; not
re-run. The flash route's speed is measured end to end above. Whole-clip
timing (12 heads, 1560 tokens per frame, 3-frame blocks): causal kernel
12.6 ms vs dense flash 20.4 ms at 21 frames, and 1.97 vs 2.38 ms (composed
42.2 ms) at 7 frames.

## SF-Wan open-ended streaming (`wan::stream`, serve E6)

`wan::stream::CausalRollout` runs the causal DMD block loop until stopped:

- `open(&pipe, RolloutConfig)` encodes the prompt and sets up an empty
  rolling cache;
- `next_block()` / `next_block_with_hooks(Hooks)` denoises one 3-latent
  block (4 Self-Forcing steps, then the clean-context pass), decodes it with
  TAEHV and returns a `StreamBlock` (`[n, 3, H, W]` frames on the device,
  RGB8 on the host, latents, per-phase timings). Block 0 yields 9 frames and
  every later block 12;
- `run(max, sink)` loops with a callback; `run_into(max, &SyncSender)` feeds
  a bounded channel (`HostBlock`, the design's depth-4 hand-off);
- `set_prompt` encodes at once and applies from the next block: the cache is
  kept (`PromptSwitch::Keep`, default) or cleared with a restart at block 0
  (`PromptSwitch::Reset`); `reset(seed)` restarts explicitly;
- E1 hooks: a denoise step event per step (with the block), a frames event
  per block, cancel checked between steps. A cancelled block is generated
  again by the next call (its cache slots are overwritten in place).

The cache rolls at `local_attn_frames` (default 21, the training window) and
keeps `sink_frames` at its head: default 15 (a deep sink, five of the seven
blocks; it was 3 until the long-run quality study below showed that one
block of sink falls apart within a minute). Three RoPE policies
(`causal::KvRope`):

| Policy | Keys in the cache | Cost | Offsets seen by attention |
|---|---|---|---|
| `Absolute` (bounded path) | roped at their frame | baseline | the sink drifts ever further from the queries |
| `Relativistic` (FastVideo `rope_cache_policy`) | un-roped; whole window roped from 0 each forward | +0.10 s per block | window `[0, 21)`, queries at the tail |
| `RebasedSink` (default) | roped; the sink re-roped once per block, from an f32 un-roped copy, to just before the rolled part | +0.015 s per block | same as relativistic |

Only the sink separates the relativistic geometry from the absolute one: the
rolled part of the window is contiguous up to the queries either way, and
attention sees only relative positions. The CPU tests check that rebased
equals relativistic after the cache rolls (tiny DiT, f32, max abs <= 1e-4 of
scale) and that absolute does not, and that all three run past the
checkpoint's 1024-frame RoPE table in constant cache memory (the temporal
rows continue with the same formula; below 1024 nothing changed).

Noise: latent frames `21g .. 21g+21` start from a `StdRng` draw seeded with
`seed` for g = 0 (the bounded path's own draw) and a derived seed after;
re-noise draw k is the bounded path's `causal_noise(seed, k)`.

### Decode: per block with carried TAEHV state

TAEHV's temporal memory is one saved frame per MemBlock, so
`TaeHv::decode_state` / `decode_step` carry it across calls; the whole-clip
decode now runs through the same step (unchanged: same ops). No latent
overlap is needed. H100, the 81-frame clip (seed 1024):

| Comparison | Result |
|---|---|
| 7 streamed blocks (absolute, sink 0) vs the bounded 81-frame latents | bitwise equal |
| Per-block decode vs whole-clip decode, chunk 3 (the block size) | bitwise equal |
| Per-block decode vs whole-clip decode, default chunk 4 | max abs 0.0065 of range 2, PSNR 81.4 dB; in RGB8, 1.3% of values differ, by 1 level at most |

The chunk-4 difference is the convolutions running on different frame
counts (cuDNN algorithm choice), not the carried state.

### Throughput and memory (H100 80GB HBM3, US-CA-2, 832x480, 16 fps video)

`runpod-matrix.sh sfstream` (`fv-gpucheck wan stream`), warm process,
steady state = blocks 8 onward (full 21-frame window). That family is the
fv-lab tier `sfstream` now (`lab/cells/sfstream-rollout.toml`: `sfstream-main`,
the parity check, the 120 s rebased sink-15 run and the keep / reset prompt
switches; `sfstream-10min`, the memory-growth run): `fv-lab pod up --sha <sha>
--family sfstream --yes --wait` (`--cells sfstream-main` for one arm), or
`FV_FAMILY=sfstream scripts/gpu/runpod-http.sh run <sha>`, which runs the same.
Its script branch was deleted after the tier's GPU check passed (ADR-0019
§22.14, §22.19); its run lists and prompts (`FV_SFSTREAM_RUNS`, `FV_SF_PROMPT`,
`FV_SF_SWITCH`) are the cell's and are refused as settings: another run list is
another cell, or `fv-gpucheck wan stream --run <spec>` by hand.

| Policy | Block s (denoise / context / decode) | Frames/s | TTFF |
|---|---|---|---|
| Absolute, sink 0 | 0.597 (0.457 / 0.114 / 0.026) | 20.0 | 0.30 s |
| Relativistic, sink 3 | 0.712 (0.551 / 0.134 / 0.026) | 16.8 | 0.32 s |
| **RebasedSink, sink 3** (default) | **0.624** (0.483 / 0.113 / 0.026) | **19.2** | **0.30 s** |

TTFF is prompt encode (UMT5 resident, 10 ms) plus the first block (0.29 s,
the window is empty); the first stream of a fresh process took 1.41 s (0.60
+ 0.81, cold kernels and allocator). Early blocks are cheaper as the window
fills (block 1: 0.33 s). RGB8 packing is 1 ms per block.

strobe's 22.8 fps (H100, torch.compile, TRT VAE) is a 0.503 s block with
decode 187 ms; ours decodes in 26 ms and loses in denoise + context (0.60
vs 0.32 s). These are the eager numbers (`FASTVIDEO_WAN_GRAPH=0`); graph
mode (E7, below) takes the default block to 0.504 s.

Memory: 10 minutes (9609 frames, 801 blocks) with the rebased sink: device
memory in use was 26302 MiB at block 20 and 26462 MiB from block 50 to the
end; the KV cache holds 5758 MiB (30 layers, 21 frames, bf16) from block 6
on. The relativistic 10-minute run: 25182 MiB at block 7, 25342-25374 MiB
from block 100 on, one allocator high-water of 25870 MiB.

### CUDA graphs and the static KV cache (serve E7, `wan::graph`)

Graph mode is the default (`RolloutConfig::graphs`, from
`FASTVIDEO_WAN_GRAPH`, on; `=0` is the eager path above, unchanged).
`CausalRollout`'s API is unchanged apart from that field and
`graph_report()`.

- **Stream.** The device stream is the legacy default stream, which cannot
  be captured. `graph::GraphStream` is a second `DeviceContext` on the same
  CUDA context (`DeviceContext::on_new_stream`): a non-blocking stream, its
  own cuBLAS handle with an explicit 32 MiB workspace
  (`FASTVIDEO_WAN_GRAPH_CUBLAS_WS_MIB`), its own cuDNN handle (the shared
  cuDNN SDPA handle now takes the caller's stream on every call). A block's
  denoise and context pass run on it, with the thread's device pointed at
  it; the legacy stream is drained on entry and the graph stream before the
  TAEHV decode, which stays on the legacy stream.
- **Static KV cache** (`CausalKvCache::new_static`): one `[B, H, 21·1560,
  D]` K/V buffer pair per layer, written in place (the roll moves tokens
  down inside it, the rebased sink's un-roped copy is a persistent f32
  buffer), kept across `reset`. The allocating cache rebuilt every layer's
  window with a `cat` per forward.
- **Persistent inputs**, refilled in place before each launch: the block's
  initial noise, the three re-noise draws, the RoPE tables of the block
  (and of the sink's rebase), the text conditioning (text embedding and the
  30 layers' cross-attention K/V: a prompt switch copies the new prompt's
  into the same buffers, so graphs survive it), and the time conditioning of
  each of the five timesteps (computed once per rollout: timesteps are
  device data, never host scalars inside a graph). The denoised latents are
  a persistent buffer too (the denoise graph's output, the context graph's
  input); each block's latents are a copy of it.
- **One graph pair per cache state** (`causal::KvBlockKey`: valid tokens,
  append or overwrite, evicted tokens, sink rebase, first rebase; plus the
  table layout). The first block of a state runs eagerly on the graph
  stream (it warms every lazy cache and allocates the buffers), the second
  captures the denoise steps and the context pass
  (`CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`) and launches them, later ones
  replay and move only the cache's host pointers (`CausalKvCache::advance`).
  The default window has 9 states (8 while it fills, one steady); graphs
  are kept across `reset`, so a restarted stream replays its fill blocks
  too. Every graph allocation must be freed inside the graph (the node list
  is checked); a capture error or an escaping allocation drops the rollout
  to eager blocks for good (`GraphReport::failed`). Denoise graph 3715-3836
  kernels, context graph 824 (rebased sink).
- Host work off the critical path: the RoPE axis tables are memoized, and
  the next block's noise is drawn on the host while the context pass runs.
  The step hook events of a graph block fire together after the denoise
  graph (a cancel is seen then, as between steps before).

H100 80GB HBM3 (US-CA-2), 832x480, `fv-gpucheck wan stream --parity
--run reb-sink3-60s,seconds=60,rope=rebased,sink=3`, image `sha-551beb4`:

| Policy | Eager block s (steady) | Graph block s (steady) |
|---|---|---|
| **RebasedSink, sink 3** (default) | 0.624 | **0.496** (60 s run: **0.504**: denoise 0.382, context 0.094, decode 0.027) |
| Relativistic, sink 3 | 0.715 | 0.594 |
| Absolute, sink 3 | 0.611 | 0.493 |

The 60 s run: 23.8 frames/s steady (19.2 eager), TTFF 0.33 s, block p90
0.507 s; device memory 26532 MiB at block 7 and 26980 MiB from block 9
(the steady graph's capture) to the end, flat (eager: 26462 MiB).

Most of the gain is the static cache, not the replay: the eager blocks of
graph mode (static cache, graph stream) already take 0.49-0.51 s in the
steady state, and the replayed ones 0.50 s. The device is busy through a
block either way: 94 ms per forward at the full window is the kernels
themselves (attention of 4680 queries over 32760 keys in 30 layers is most
of it), so the 350 ms target is not reached by graphs; it needs faster
attention and GEMMs. Blocks whose graph is being captured cost 0.03-0.06 s
more once (0.54-0.57 s).

**Parity** (`parity/graph_bitwise_equals_eager/*`, both pods): graph mode
against the eager path, every block's latents and decoded frames compared
bit for bit. Rebased sink: 29 blocks through the fill, the rolls, a prompt
switch (keep) and two resets (9 blocks eager, 9 captured, 11 replayed);
relativistic and absolute: 20 blocks with a reset. No bit differs. The
bounded-path parity (absolute, sink 0, now in graph mode) stays bitwise
equal.

### Long-run stability (single prompt and seed; statistics, not a visual review)

> Superseded by the visual study in the next section. These statistics
> (whole-frame luma, contrast, motion) missed the banding: the E2E rerun
> and the contact sheets below show sink 3 degrading from 30-60 s.

Per 10 s (30 s for the 10-minute run) of video: mean luma, frame std, mean
temporal MAD between consecutive frames and across block seams (0-255),
gradient sharpness, fraction of clipped pixels. Seam MAD tracks in-block MAD
everywhere (no visible block boundary).

- **RebasedSink, sink 3, 120 s:** stable: MAD 2.6-4.1, sharpness 11.6-15.6,
  luma 45-66, clipping <= 0.08 in every window after the first.
- **Relativistic, sink 3, 120 s:** stable to about 60 s, then MAD rises
  (6 at 70 s, 12-15 at 90-120 s) with sharpness (18-26): growing flicker.
- **Sink 0 (relativistic or absolute), 60 s:** darkens and clips within
  10-30 s (luma 21-41 against 58, clipped 0.13-0.57); the relativistic run
  also flickers by 40-60 s (MAD 13-17). A sink is needed.
- **RebasedSink, 10 minutes:** stable for 2 minutes (MAD 3.4-4.2); a
  turbulent stretch from 2.5 to 5.5 min (MAD 6-25, sharpness up to 27); then
  low contrast and little motion to the end (std 18-25 against about 45,
  MAD 1.5-3.5). It does not blow up, but by these statistics a single prompt
  loses contrast and motion after about 6 minutes. Two runs of the same
  settings differ (the rollout amplifies rounding), so these are single
  samples.

Prompt switch at a block boundary: the new prompt is encoded in 9-10 ms
between blocks. Keep changes the scene over the next few seconds (luma 46
to 80 in the window after the switch, no MAD spike); Reset is a hard cut
(mean seam MAD over that 20 s run 9.3 against 6.1 in-block) and restarts
the window from empty.

Not measured: quality with a reference metric (LPIPS or CLIP against a
bounded clip), several prompts and seeds for the long runs, and RTX PRO
6000 (none in stock in US-CA-2 during these runs).

### Long-run quality: the R12 study (sink size decides it)

The E2E rerun (`docs/serve/e2e/wan.md`) showed a glow from about 30 s and
horizontal bands growing down from the top rows from about 45 s with the
rebased sink 3. `runpod-matrix.sh sfquality` (`fv-gpucheck wan stream`,
no server) reproduced it and isolated it; that family is retired with no tier
since the study ended (ADR-0019 §22, S1). Its run specs are in
`git show 4f8822a0:scripts/gpu/runpod-matrix.sh`, and `fv-gpucheck wan stream --run
<spec>` runs one by hand. RTX PRO 6000 (EUR-IS-1), the E2E
prompt, 832x480, 16 fps. Images `sha-f2b3180` (matrix) and `sha-2c987e8`
(long and second-seed runs). Every run records, per 10 s window, the
picture statistics above plus the **top band** (first eighth of the rows)
against the rest: mean saturation, and `hu`, the variance along a row over
the variance of the band (about 1 for texture, near 0 for horizontal
stripes). The same is recorded on the **DiT latents**, along with a hash of
the latents per window. At the start of each window, a **fresh-state
TAEHV decode** of the last four blocks is compared with the streamed
(carried-state) frames. Each run also writes a contact sheet: one tile per
10 s, the streamed frame over its fresh-state decode. Reports and sheets
are in `artifacts/serve/e2e/wan/r12/`.

**It is not the decoder, graphs or precision.** It is the DiT's
extrapolation under a small sink.

| Check | Result |
|---|---|
| Fresh-state TAEHV decode vs the carried state, every 10 s over 180-300 s | MAD 0.02-0.07 of 255, max 1-10 levels, the same in the top band. The bands are in both rows of every sheet. |
| Whole-clip decode (4-latent chunks, one state) vs the streamed 3-latent blocks, first 60 s (969 frames) | 1.9-3.2% of RGB8 values differ, by at most 4 levels. The top band and the rest are equal (mean 0.02-0.03). |
| DiT latents, top band | `hu` falls from 0.25-0.55 to **0.01-0.05**, with the top-band std rising 0.64 → 1.2, as the picture bands. The stripes are in the latents. |
| Graph vs eager (rebased sink 3, 90 s) | the per-window latent hashes are identical: bit for bit over 1440 frames |
| f32 activations and KV cache (`FASTVIDEO_BF16_ACT=0`, eager, 60 s) | also darkens, and the top band starts from 40-50 s. Rounding is not the cause. |
| Bounded parity (absolute, sink 0 vs the 81-frame path), graph parity (3 policies) | still bitwise |

No positional, padding or decoder-state bug was found. The RoPE geometry
matches FastVideo's `relativistic` policy: the rebased sink equals it up to
rounding, and after a minute the two rollouts differ only as chaotic
trajectories do. FastVideo's reference was not run (its SF-Wan pipeline
refuses more than 21 frames without `local_attn_size`, and
`relativistic` + sink there is this same geometry).

**Sink size** (rebased, window 21; seed 1024 unless noted; top-band
saturation 0-255, about 30 on a clean picture, 150-220 once banded):

| Sink (frames) | Seconds | What happens |
|---|---|---|
| 1 | 90 | top band from 30-40 s, off-colour glowing scene by 60 s |
| 3 (old default) | 180 | dark at 10-20 s, glow and top bands from 50-60 s; top band saturated (130-220) and latent `hu` 0.01 from 90 s; the picture is mostly bands by 2 min (`before-reb-sink3-180s-seed1024.jpg`) |
| 3, seed 7 | 120 | smeared, repeated shapes by 50 s, then bands (`before-reb-sink3-120s-seed7.jpg`) |
| 6 | 120 | top band from 70 s (latent `hu` 0.06-0.11) |
| 9 | 300 | coherent to about 3 min, then bands (top sat 170-215 from 190 s) |
| 12 | 300 | coherent content to 5 min, but a thin coloured strip in the top rows from about 2 min, on and off (`reb-sink12-300s.jpg`); seed 7, 120 s: clean |
| **15 (new default)** | 300 | clean to 2 min (top sat 20-44, latent `hu` 0.11-0.39); from 2 to 4 min a thin strip in the top 3-5% of rows comes and goes, with one banded-water scene at 3:20-3:50; clean again by 4:10. It never spreads down the frame (`after-reb-sink15-300s-seed1024.jpg`). |
| **15**, seed 7 | 180 | clean throughout (`after-reb-sink15-180s-seed7.jpg`) |
| 15, prompt switch (keep) at 60 s | 120 | clean; the new scene takes over within 10 s |

Other levers, sink 3 (none helps):

| Setting | Result |
|---|---|
| Relativistic (FastVideo) | the same failure on a different trajectory: dark at 60-70 s, a top band after that (`rel-sink3-120s.jpg`) |
| Absolute | no bands, but dark and clipped (clipped fraction 0.13-0.47 from 10 s): positions past the training window |
| Window 12 | fewer bands in 90 s, but the picture wanders (MAD up to 14); 1.4x faster |
| Window 27 | darker, and bands by 60 s |
| Periodic KV re-cache (`RolloutConfig::recache`, new, off by default): every 7 blocks, 9 frames kept, and every 14 blocks, 18 frames kept | worse: the content goes green and dark, with streaks, within 20 s (`recache-7-9-120s.jpg`). An ordinary latent at position 0 is off-distribution, the same failure as sink 0 (strobe's live Wan default resets the whole cache every 21 latents instead: a hard cut every 5 s). |

Reading: a Self-Forcing rollout past its 21-frame training horizon drifts.
A sink made of the first, clean frames anchors it, and the anchor has to
be most of the window ("deep sink": the rebased geometry puts it just
before the two recent blocks). One block of sink is too weak an anchor.
The bands grow from the top rows of the latents. The mechanism is in the
DiT, not in any code path found here.

**Cost:** 15 sink frames re-rope five times the tokens of 3: on RTX PRO
6000 the steady block is 0.809 s against 0.788 s (14.8 against 15.2
frames/s, graphs). Recent context is 6 frames: the previous block and the
current one. Motion stays continuous (MAD 4-15, seam MAD tracks in-block).

**Recommendation:** default sink 15 (`RolloutConfig::default`, the serve
SF-Wan recipe). A single prompt is reliably clean for **2 minutes**. Up to
5 minutes the content stays coherent, but it may show a thin artefact strip
along the top edge. Keep `max_seconds` at 120 s for unattended sessions, or
up to 300 s where a transient top-edge artefact is acceptable. A prompt
switch (keep) does not reset this: the sink keeps the first prompt's
frames. `PromptSwitch::Reset` or `reset()` renews the anchor.

**Served (decided 2026-09-28: cap SF-Wan streams).** fv-serve enforces this
on every live causal session (`docs/serve/design.md` §5.2): 120 s of video
by default, a request may ask for another length up to a hard ceiling of
300 s (`[streams] causal_default_max_s` / `causal_hard_max_s`, env
`FV_CAUSAL_DEFAULT_MAX_S` / `FV_CAUSAL_HARD_MAX_S`). A `reset` restarts the
clock, since it renews the anchor, but the whole session never exceeds the
300 s ceiling; a kept prompt switch does not restart it. Native
`/fv/v1/streams` ends with `end_reason: "session_limit"`, Reactor causal
mode with `session_ended{reason}`; the fal director serves clip models
only, so the limit never applies there.

Device memory rose 0.5-1.6 GiB over these runs, against flat in E7. That
growth is from the diagnostics (a 12-latent fresh decode every 10 s and the
kept latents), not the rollout: the sink 15 runs, which had no `keep_s`, passed the
growth check.

## History Forcing

Date: 2026-11-18. Status: ported, **no GPU run yet** (every number in
`lab/gold/history-forcing-1.3b.toml` is a gap). Sources: the code repo
`github.com/ziplab/History-Forcing` (`main`, read 2026-11-18: `README.md`,
`configs/long_video/{dmd_ar10s_bi1p3b,default_config,inference}.yaml`,
`dmd/pipeline/causal_inference.py`, `dmd/evaluation/generator.py`,
`dmd/long_video/inference_memrope.py`), the Hub repo
`xzxxntxdy/History-Forcing` @ `8604aafe4fada0311c7f5a993e7e620473c8e7ac`
(`README.md`, `dmd/model.pt`), arXiv 2611.02782, and the checkpoint itself
(converted and read on a CPU box, below). The fastwan-rs run notes of its own
History Forcing port (an RTX 4090, 2026-11-17) are summarised under
"Unverified"; they measure another implementation.

### What it is

History Forcing (Kuang, Wang et al., arXiv 2611.02782, 2026-11-03) is an
on-policy distillation recipe for few-step autoregressive video generators:
the teacher predicts the student's noisy chunk with and without extra
history, and the weighted residual is added to the DMD score (or velocity)
target, so the student learns to keep what earlier chunks established (one
subject, one scene) instead of drifting. The released long-video generator
(`dmd/model.pt`) is **Wan2.1-T2V-1.3B made causal and few-step the
Self-Forcing way**: the same architecture, the same 4 DMD steps
`[1000, 750, 500, 250]` warped by shift 5, 3-latent-frame blocks, trained
from Causal-Forcing's `causal_ode.pt` with a 1.3B bidirectional teacher and
a 10-second AR teacher. It differs from LongLive-1.3B in three ways that
matter here: the generator was trained with a **21-frame window and a
3-frame sink** (`model_kwargs.local_attn_size: 21, sink_size: 3`), it is a
full checkpoint (**no LoRA**), and its inference has **no prompt-switch
KV re-cache** (one prompt per rollout). Its code repo is Apache-2.0; its
weights carry **no stated licence** (nothing on the Hub card, nothing in the
README or the repo): **evaluation only** until the authors state one. The
served summary says so (`caps.rs` `LongLivePreset::summary_name`).

### Inference contract (read from the configs, 2026-11-18)

`scripts/long_video/inference.sh` runs `dmd/long_video/inference_memrope.py
--config configs/long_video/dmd_ar10s_bi1p3b.yaml --checkpoint
models/History-Forcing/dmd/model.pt`; `utils/paths.py load_config` merges
that file over `configs/long_video/default_config.yaml`.

| Setting | Value | Where |
|---|---|---|
| `denoising_step_list` | `[1000, 750, 500, 250]`, `warp_denoising_step: true` (through the shift-5 scheduler table, as SF-Wan) | `dmd_ar10s_bi1p3b.yaml` |
| `timestep_shift` | 5.0 (`model_kwargs.timestep_shift` too) | same |
| `num_frame_per_block` | 3 | same |
| `model_kwargs.local_attn_size` / `sink_size` | **21** / **3** (`CausalInferencePipeline`: `kv_cache_size = local_attn_size * frame_seq_length`) | same |
| `context_noise` | 0 (the clean pass after the last step, `causal_inference.py` step 3.3) | `default_config.yaml` |
| weights | `generator_ema` (`inference.yaml` `generation.weights: ema`; `evaluation/generator.py load_generator` strips `model._fsdp_wrapped_module.` to `model.`) | `inference.yaml` |
| canvas | 832x480, 16 fps, 252 latent frames (60 s) per prompt, one prompt per rollout | `inference.yaml` |
| MemRoPE | `cache_frames 12, sink_frames 3, recent_frames 4, long/short EMA memory 1 + 1, use_block_rope` | `inference.yaml` `memrope:` |

**MemRoPE is not implemented.** It is the demo's optional cache (compressed
EMA memory frames with a re-roped cache, `dmd/long_video/memrope.py` +
`third_party/memrope/attention.py`, vendored code under CC-BY-NC-SA-4.0).
This port runs the generator under the plain rolling cache it was trained
with: window 21, sink 3, absolute RoPE, the cache kept at a prompt switch,
which is fastwan-rs's reading too (`--cache-frames 21 --sink-frames 3`).
In code: `wan::longlive::LongLiveConfig::history_forcing()` (unit-tested
against the table above), laid over the SF-Wan engine exactly as LongLive's
`interactive()` is (`wan/longlive.rs`; `recache = false` is
`PromptSwitch::Keep`; a family file may set `recache = true` to borrow
LongLive's re-cache, untested on these weights).

### Weights

`dmd/model.pt` (11 352 569 509 bytes, sha256
`9fd236f48acaa0cc4d8115c7b1adb05781945c213a24e028e05227cbf50f9ae3`) is a
training checkpoint: `{"generator": ..., "generator_ema": ...}`, 825 **f32**
tensors each (5 675 987 200 bytes per generator), original Wan names behind
`model.` (raw) / `model._fsdp_wrapped_module.` (EMA), every tensor saved
with attributes (`torch._tensor._rebuild_from_type_v2`). No `freqs` buffer.
The Hub repo's `ar_teacher/model.pt` and `opsd/model.pt` (DreamX-World-5B)
are out of scope and not fetched.

Two ways to read it, both without torch:

- **`scripts/gpu/convert-history-forcing.py`** (stdlib only, ported from
  fastwan-rs `scripts/convert_self_forcing.py`): reads `generator_ema`
  (fallback `generator`), strips the wrappers, **keeps the original Wan
  names** (the Rust loader renames to Diffusers, as for LongLive's
  `longlive_base.safetensors`), streams the tensors out of the zip in 16 MiB
  chunks, reads the file back against the source, and writes
  `<out>/generator_ema.safetensors` + `keys.txt` + `sha256.txt` +
  `.complete` add-only (`<out>.partial-<stamp>`, renamed at the end; an
  existing `<out>` is refused). Dtypes as stored: **f32** for this
  checkpoint. The header's `__metadata__` names the Hub path, the source's
  SHA-256, the Hub revision and the licence note, so the output is the same
  file wherever it is converted. Run on the real checkpoint (2026-11-18, a
  4-core CPU box):

  ```
  python3 -I scripts/gpu/convert-history-forcing.py dmd/model.pt \
      <weights>/history-forcing-1.3b-safetensors \
      --revision 8604aafe4fada0311c7f5a993e7e620473c8e7ac \
      --expect-sha256 9fd236f48acaa0cc4d8115c7b1adb05781945c213a24e028e05227cbf50f9ae3
  # wrote generator_ema.safetensors: 825 tensors, 5675987200 tensor bytes, 5676070768 bytes, dtypes ['F32']
  # read back: 825 tensors equal the source
  # c3ae7ceaca552dbbd72f3b2dcd3d24101a6fafbec06eaf3bc25ab5abdbb2a723  generator_ema.safetensors
  # done in 35 s   (16 s of it the source's SHA-256)
  ```

  Recorded as the derived tree `history-forcing-1.3b-safetensors`
  (`weights-sha256.tsv`, `verify-weights.sh sha:history-forcing-1.3b-safetensors`
  and the composite cell `history-forcing-1.3b`); the raw tree
  `history-forcing-1.3b` is the Hub row of `weights-manifest.tsv` (`README.md
  dmd/model.pt`, revision in `weights-revisions.tsv`). **Neither is on R2 or
  the EU volume yet**: the owner publishes (`r2-weights.py publish-hub`
  for the raw tree, `publish-dir` for the derived one) and then adds the
  `weights-r2.tsv` rows; until then the gold tier's test lists the derived
  tree as pending (`tests/gold_tier.rs`).
- **The Rust `.pt` reader** (`wan::longlive::PthSource`, over
  `fastvideo_loader::pth::read_pth_nested(path, ["generator_ema",
  "generator"])`): `LongLiveWeights::in_dir` / `from_file` / `at` accept,
  in this order, `longlive_base.safetensors`, `generator_ema.safetensors`,
  `generator.safetensors`, `model.pt`, `dmd/model.pt` (`BASE_FILES`), or a
  bare file path, and look for `lora.safetensors` only when the config has a
  LoRA (`LongLiveConfig::has_lora`), so a LongLive dir resolves exactly as
  before. The `.pt` path reads the EMA generator whole as f32 (5.7 GB of host
  memory) and `build_transformer_tensors` narrows the 2-D weights to bf16.
  On the real file (`cargo test -p fastvideo-cudarc --features cuda
  history_forcing_checkpoint_loads -- --ignored --nocapture` with
  `FV_HISTORY_FORCING_PT=.../dmd/model.pt`, a **debug** build, the same CPU
  box): 825 tensors, 23.0 s to read the pickle and storages, 267.5 s for
  the rename and bf16 narrowing (unoptimised per-element code; the engine
  runs a release build), output 307 bf16 + 518 f32 tensors = 2 840 506 624
  bytes, host high-water mark 8.5 GB. The converted safetensors is the
  cheaper path to load (lazy, 5.7 GB mapped, no f32 round trip); the `.pt`
  path is for a pod that has only the Hub tree.

### First GPU run (2026-11-18)

On an RTX PRO 6000 Server Edition (docs/perf/variants-2026-11-18.md): the
generator read from `dmd/model.pt` in 18 s, 30 s of 832×480 at 15.4 fps
(block p50 0.78 s, 29.7 GB), the same as SF-Wan at window 21; clean at
15 s where SF-Wan had gone dark, degraded by 30 s under absolute RoPE
(saturated light streaks) as SF-Wan degrades (a dark melt). The rebased-sink
arms of the second run test the served policy on this generator.

### Running it

- **`fv-gpucheck wan stream`** (`crates/fastvideo-gpucheck/src/wan_stream.rs`):
  `--longlive <dir or file> --longlive-no-lora` loads the checkpoint
  (`generator_ema.safetensors` dir, or `dmd/model.pt` as a file or its dir;
  without `--longlive-no-lora` the error names History Forcing), and the run
  key `preset=history-forcing` (first in the run, like `longlive=1`; later
  keys override it) applies window 21, sink 3, absolute RoPE and
  `switch=keep`. The lab cell `lab/cells/history-forcing.toml` (not in a
  tier until the derived tree is staged on the pod) runs it for 30 s with
  every frame dumped, and plain SF-Wan at the same window / sink / RoPE for
  comparison:

  ```
  fv-gpucheck --keep-going --mode fast wan stream --weights $W/sfwan21-1.3b --prompt "<the sfstream prompt>" \
      --seed 1024 --width 832 --height 480 --longlive $W/history-forcing-1.3b-safetensors --longlive-no-lora \
      --run hf-30s,preset=history-forcing,seconds=30,dump=1          # env FASTVIDEO_TAE_DIR=$TAE
  fv-gpucheck --keep-going --mode fast wan stream --weights $W/sfwan21-1.3b --prompt "<the sfstream prompt>" \
      --seed 1024 --width 832 --height 480 --run sf-w21-30s,seconds=30,window=21,sink=3,rope=abs,dump=1
  ```
- **Serve** (`families/wan.toml` variant `history-forcing-1.3b`, served
  names `history-forcing-1.3b` and `history-forcing`; trees
  `auxiliary/tae/taew2_1.safetensors`, `history-forcing-1.3b-safetensors`,
  `sfwan21-1.3b`): the SF-Wan recipe with `local_attn_frames = 21`,
  `sink_frames = 3` and an `[engine.longlive]` table `preset =
  "history-forcing"`, `lora = false`, `recache = false`, `global_sink =
  true`, `relative_rope = false`, `weights =
  "${weights}/history-forcing-1.3b-safetensors"`. The engine loads the
  tree's `generator_ema.safetensors` in place of `sfwan21-1.3b/transformer`
  (`backend.rs longlive_dit`, through `LongLiveWeights::at`); a `[[models]]`
  entry may point it elsewhere with `longlive = "<dir or file>"`, including
  the Hub's `dmd/model.pt` itself (`longlive = "$W/history-forcing-1.3b/dmd/model.pt"`),
  and `longlive_recache = true` borrows LongLive's re-cache. The recipe
  summary reads `History Forcing (weights with no stated licence: evaluation
  only) causal rollout, 4 Self-Forcing steps per block, KV window 21 latent
  frames, sink 3`. The standalone causal backend takes
  `FV_SFWAN_WEIGHTS=$W/sfwan21-1.3b FV_LONGLIVE_WEIGHTS=<dir or file>
  FV_LONGLIVE_PRESET=history-forcing` (`FV_LONGLIVE_RECACHE=1` for the
  re-cache). No serve config or deployment preset serves it (no pool, no
  fal app): docs/serve/director-causal.md §5.
- **fv-cli**: no path. `fv-cli` runs the bounded 81-frame SF-Wan clip from
  a Diffusers tree and has no `--longlive`; the open-ended rollout is the
  engine's and fv-gpucheck's.

### Unverified (no GPU run of this port yet)

- Nothing above was run on a GPU: no throughput, latency, memory or picture
  of this port; no parity against ziplab's inference (which runs MemRoPE;
  a plain-cache oracle would come from its `evaluation/generator.py` path).
  The gold file lists every field as a gap and the cell has no tier.
- What fastwan-rs measured with **its own** implementation
  (`docs/runs/2026-11-17-runpod-4090-history-forcing` there; an RTX 4090,
  832x480, 60 s, CUDA, 21 / 3): 122 s per 60 s of video, **7.9 fps**, the
  same speed as Self-Forcing at 21 / 3 (a 21-frame cache costs about 30%
  more than 12); more faithful to the prompt (one astronaut, as prompted,
  where Self-Forcing adds a second) and more camera motion, but more
  saturated and with glowing vertical light streaks around 24-30 s and
  42-48 s. Expect the same character here, not the same numbers.
- The LongLive-style re-cache (`recache = true`) and relative RoPE on these
  weights are untested; the generator was trained with neither.
- The loader's bf16 narrowing of the f32 checkpoint is the same as for
  LongLive's f32 `longlive_base.safetensors` (bit-identical to the Diffusers
  bf16 load path, `renamed_map_loads_the_tiny_dit`); whether History Forcing
  is any more sensitive to it is unmeasured.
