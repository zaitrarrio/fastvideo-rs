# Kandinsky 6 Lite pi-Flow — oracle plan + softness/I2VA audit

Phase-7 follow-up to the phase-6 GPU run (tip `7074648`): T2VA 55 s +
I2VA 58 s pipeline PASS at 121f 864x480, audio wav 44.1 kHz mono
5.06 s quiet (mean −26.1/−36.9 dB), frames grainy/soft, I2VA dragon
degrades, oracle fail. This file is (1) the oracle plan that
separates *which* subsystem diverges from upstream, and (2) the
host-side audit of the softness/I2VA-degrade hypotheses, checked
line-by-line against the Diffusers 0.43.0 sources
(`pipeline_kandinsky6_ti2va.py`, `transformer_kandinsky6.py`,
`scheduling_piflow.py`, `autoencoder_kl_hunyuan_video.py`,
`autoencoder_mmaudio.py`, `image_processor.py`).

License reminder: audio VAE/vocoder provenance is unresolved and
treated as CC BY-NC 4.0 — no commercial claim, whatever the oracle
shows (kandinsky6-integration.md).

## Why the phase-6 oracle failed, and what changes

`scripts/gpu/kandinsky6-verify.sh` case 03 imports `torch` +
`diffusers`, but the lane image is the CUDA base + `python3` only
(`Dockerfile.gke`) — no torch, no diffusers, no ffmpeg guarantee.
The oracle job therefore installs its Python stack in-job (see the
job YAML in the cookbook scratch dir) and runs
`scripts/gpu/kandinsky6-oracle.py` instead of the inline heredoc.

Second, same prompt/seed is **not** a controlled comparison: torch
Philox and Rust `StdRng` draw different initial latents, and the
I2VA posterior sample consumes the generator before the latents
upstream. The oracle therefore injects identical inputs:

- Ours runs first with `FASTVIDEO_DUMP_DIR` set; the pipeline dumps
  `k6_text_hidden`, `k6_pooled`, `k6_reference_tail` (I2VA),
  `k6_video_step00_in`, `k6_audio_step00_in`,
  `k6_video_step00_velocity`, `k6_audio_step00_velocity`,
  `k6_video_final`, `k6_audio_final` (raw f32 + `.shape`, the
  `rt::dump` format).
- Upstream (`kandinsky6-oracle.py upstream --inject-dir <ours>`)
  feeds those latents through the pipeline's public
  `latents=`/`audio_latents=` arguments (layout-converted), patches
  `pipe.encode_image` to return the dumped tail (the public API has
  no tail-injection seam), captures conditioning + step-0 velocity
  at the transformer seam, runs `output_type="latent"`, then decodes
  manually exactly as the pipeline does (`vae.decode(latents /
  scaling_factor)`, audio `/ 0.417` → mel → vocoder).
- Decode isolation: upstream also decodes **ours' final latents**
  (`frames-upstream-decode/`, `audio-upstream-decode.wav`), so a
  frame/audio difference with matching final latents is decode-only.
- The reverse direction is wired too: `FASTVIDEO_INJECT_DIR` makes
  ours take initial latents / tail / text conditioning from a
  reference dump (text unless `FASTVIDEO_INJECT_TEXT=0`).

Both sides: same prompt (verify-script T2VA/I2VA prompts), seed
1024, 480x864, 121 frames, 24 fps, 10 pi-Flow steps, guidance
exactly 1.0. Upstream bf16, ours f32 — gates below allow for that.

## Compared quantities and gates

`kandinsky6-oracle.py compare` writes `oracle-compare.json` and
exits nonzero on a gated failure.

| quantity | gate | isolates |
|---|---|---|
| `k6_text_hidden` (valid prefix) | rel L2 ≤ 0.05, cos ≥ 0.995 | Qwen template/crop/tap, padding |
| `k6_pooled` | rel L2 ≤ 0.02, cos ≥ 0.999 | CLIP pooled |
| `k6_video_step00_velocity` | rel L2 ≤ 0.03, cos ≥ 0.998 | CrossDiT forward (patchify, RoPE, blocks, heads) |
| `k6_audio_step00_velocity` | rel L2 ≤ 0.03, cos ≥ 0.998 | audio stream + cross-modal |
| `k6_video_final` / `k6_audio_final` | rel L2 ≤ 0.10, cos ≥ 0.99 | pi-Flow integration over 10 steps |
| decoded frames | PSNR ≥ 20 dB mean; sharpness ratio reported | VAE decode on top of latent drift |
| frames vs upstream-decode-of-ours | reported (PSNR, sharpness, luma-step at tile boundaries) | VAE decode context (now tile-matched; residual is dtype/weights) |
| audio wav | reported (RMS dB, peak, corr, RMS ratio) | audio gain |
| audio vs upstream-decode-of-ours | reported | audio VAE/vocoder gain alone |
| reference tail vs upstream posterior mean/std | reported | encode-sample noise in I2VA conditioning |

Decision tree: text fails → conditioning; text ok + step-0 velocity
fails → DiT forward; velocity ok + final fails → pi-Flow step;
final ok + frames fail but decode-isolation clean → latent drift is
the softness; decode-isolation dirty → VAE decode (weights/dtype,
context now tile-matched); audio latent
ok + wav quiet but decode-isolation loud → our audio decode gain.

Extra arms in the job: ours T2VA again with `FASTVIDEO_VAE_CHUNK=2`
(reproduces the phase-6 streaming decode) and `FASTVIDEO_VAE_CHUNK=8`
(same seed) — frame metrics vs the tiled default and vs upstream
decode price the streaming-chunk deviation directly. The default
(no env var) is now the upstream temporal-tile decode, so the
chunk=2 arm is what isolates the phase-6 suspect.

## Softness / I2VA-degrade audit (host, vs Diffusers 0.43.0)

Verdicts: **FIXED** = clear bug fixed in this change; **OPEN** =
real deviation, oracle arm decides; **CLEAR** = matches upstream.

1. **Reference-image resize filter — FIXED.**
   Ours used `FilterType::Triangle`; upstream
   `VideoProcessor.preprocess(resize_mode="crop")` uses PIL Lanczos
   (processor default `resample="lanczos"`, image_processor.py).
   Triangle downscaling softens the conditioning frame — a direct
   I2VA-degrade contributor. Now Lanczos3 with upstream's exact
   `_resize_and_crop` integer geometry (floor, not round;
   `crates/fastvideo-cudarc/src/kandinsky6/pipeline.rs:452`
   `resize_crop_geometry`, host-tested).

2. **VAE decode context — FIXED (audit premise corrected).** The
   phase-6 decode streamed latent chunks of 2 (frame 0 alone):
   causal convs and mid-attention exact across chunks, GroupNorm
   statistics per chunk. The earlier audit called this the prime
   softness suspect on the premise that upstream decodes the full
   clip in one pass (`use_tiling=False`). That premise is wrong:
   `AutoencoderKLHunyuanVideo` hardcodes
   `use_framewise_decoding = True` (autoencoder_kl_hunyuan_video.py,
   Diffusers 0.43.0), so `_decode` routes any clip over
   16/4 = 4 latent frames to `_temporal_tiled_decode` regardless of
   spatial tiling, and the Kandinsky 6 pipeline never disables it.
   Upstream default decode is therefore overlapping tiles of
   5 latent frames at stride 3, each tile fresh — per-tile
   GroupNorm, replicate causal-conv padding reset, mid-attention
   confined to the tile, first-frame upsample treatment per tile —
   with the first pixel frame of later tiles dropped, 4-frame
   `blend_t`, appends of 13 then 12, trimmed to 121. Ours differed
   in every one of those contexts (GN every 8 pixel frames vs
   17-frame tiles, attention over the full history vs 5 latent
   frames, exact conv history vs replicate reset, no blend), so
   decode-isolation could never have come back clean and the
   deviation from the validated upstream output was real, whatever
   its share of the grain/softness. Decode now reproduces the
   upstream tile layout by default (`kandinsky5/vae.rs`
   `decode_tiled`/`tile_plan`/`blend_t`, host-tested against the
   manual composition and against both streaming and full-clip
   contexts on patterned weights). `FASTVIDEO_VAE_CHUNK=<n>` keeps
   the streaming path as the lower-memory A/B arm (chunk 2 peak
   late-stage tensor 256ch x 8f x 480x864 f32 = 3.4 GB vs tile
   256 x 17 = 7.2 GB; tiles also recompute the overlap, ~1.6x
   decode passes), and streaming remains the fallback when a tile's
   peak stage exceeds 2^31 elements. Whether tile-matching fixes
   the viewed grain/softness is the oracle's call: decode-isolation
   should now differ only by dtype (bf16 vs f32) and weights, and
   the chunk=2 arm prices the phase-6 context directly. Note the
   shared-VAE blast radius: Kandinsky 5 decode takes the same
   default (its upstream is the same Diffusers class), with the
   same env escape hatch.

3. **VAE decode scale — CLEAR.** Ours divides by
   `scaling_factor` 0.476986 before decode
   (`kandinsky6/pipeline.rs:384`, config
   `crates/fastvideo-models/src/kandinsky6/config.rs:255`),
   exactly upstream `vae.decode(latents / scaling_factor)`.
   Frame packing `(v+1)*127.5` truncates instead of rounding
   (`crates/fastvideo-cudarc/src/wan/pipeline.rs:2459`) — a
   −0.5 LSB bias, not softness; left alone (shared writer).

4. **pi-Flow `final_step_size_scale` / scheduler — CLEAR.**
   Config 0.5 / shift 5 / n_grid 10 / eps 1e-6 / 128 substeps
   (`crates/fastvideo-models/src/kandinsky6/piflow.rs:33-41`)
   and the step math (segment walk, `_to_grid` grouping
   `g*C+c`, DX policy interpolation, `round(delta_raw*128)`
   substeps, rollout stopping at eps while the policy segment
   ends at 0; piflow.rs:107-257) match scheduling_piflow.py
   line-for-line. One dtype note: upstream casts the sample to
   f32 per step and back to bf16; ours keeps f32 latents — more
   precise, not a softness source.

5. **Conditioning image encode scale / posterior — CLEAR.**
   Posterior **sample** (not mode) with logvar clamp [-30, 20],
   scaled by `scaling_factor`, channel-last tail
   (`kandinsky6/pipeline.rs:209-223`,
   `crates/fastvideo-cudarc/src/kandinsky6/vae_encode.rs:535-560`)
   matches upstream `retrieve_latents(...) * scaling_factor`.
   Tail reset every step is via `pack_visual_cond`
   (pipeline.rs:300; plan.rs pack), mask=1 + token type 1 +
   rotary position 0 on the tail, conditioning channels zero —
   all as upstream. The sampled (noisy) tail is upstream
   behaviour; its magnitude vs the posterior mean is reported by
   the oracle, not "fixed" to the mean.

6. **CrossDiT forward — CLEAR on host read.** Patchify/
   unpatchify permutes, RoPE freqs (`exp(-ln10000*i/(dim/2))`,
   audio x0.144, video angles /scale_factor (1,2,2)), fused-block
   order (video text residual held until after cross-modal,
   audio applied immediately), `fix_modulation` time routing,
   `cross_gates` gate swap, `ca_rope` q/k tables, AdaLN
   shift/scale/gate splits, audio double-norm head, LN eps 1e-5,
   q/k RMSNorm eps 1e-6 (upstream `nn.RMSNorm` default eps is
   finfo(bf16).eps ≈ 7.8e-3 — a ≤0.4% q/k shrink, negligible),
   GELU-erf FFN, timestep sinusoid + pooled add — all match
   transformer_kandinsky6.py. Step-0 velocity gate is the proof.

7. **Text conditioning — CLEAR on host read.** Template verbatim
   (incl. "promt"), pad to 1024+129, last hidden layer, crop 129,
   boolean mask; ours trims the true-prefix padding instead of
   masked SDPA (exact for right-padding). CLIP pooled 77 tokens.
   `k6_text_hidden`/`k6_pooled` gates are the proof.

8. **Audio gain — CLEAR on host read, oracle confirms.**
   Latents / 0.417 (`kandinsky6/audio.rs:74`, config.rs:283),
   Diffusers-layout VAE weights applied directly (already
   magnitude-normalized; re-normalizing would double-apply
   1/sqrt(fan_in)), `learnable_gain + 1` on conv_out, mel
   `* data_std + data_mean` from checkpoint buffers
   (`crates/fastvideo-cudarc/src/mmaudio/vae.rs:177-180,242,299`),
   BigVGAN clamp [-1,1], wav PCM16 no normalization gain
   (wan/pipeline.rs:2497) — all as upstream (pipeline vocoder
   output taken raw, `[:, 0].float()`). Quiet audio is therefore
   either the model's own level for this prompt/seed or latent
   drift; the decode-isolation arm (upstream decode of ours'
   audio latent) decides. No gain is added without that evidence.

## Job recipe

Cookbook scratch `job-kandinsky6-oracle.yaml` (verify-job pattern:
weights sync GCS FUSE → local emptyDir, serial 1x PRO 6000,
artifacts to `runs/kandinsky6/oracle/`):

1. Ours T2VA + I2VA with `FASTVIDEO_DUMP_DIR` (seed 1024), default
   tiled VAE decode (no `FASTVIDEO_VAE_CHUNK` in the environment).
2. Ours T2VA streaming arms `FASTVIDEO_VAE_CHUNK=2` (phase-6
   context) and `FASTVIDEO_VAE_CHUNK=8`.
3. In-job Python stack: torch (cu128) + diffusers==0.43.0 +
   transformers + accelerate (the lane image has none).
4. Upstream T2VA + I2VA injected from ours' dumps, with
   decode-isolation arms.
5. `compare` both; metrics + frames + wavs to artifacts.

Needs an image rebuilt at the tip carrying the dump/inject hooks,
the Lanczos fix and the tiled-decode default; the YAML image tag is
a placeholder for the coordinator's build-lane step. Watch peak
VRAM on the tiled default (7.2 GB peak stage tensor vs 3.4 GB
streaming chunk 2, plus overlap recompute in decode time). No
pushes/PRs/spend from this lane.
