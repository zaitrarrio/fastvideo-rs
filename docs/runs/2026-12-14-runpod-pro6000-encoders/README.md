# 2026-12-14: `fasth3-omni-8step-taeh3` on an RTX PRO 6000 Server Edition

The first GPU run of the served variant `fasth3-omni-8step-taeh3` (branch
`fv-enc-work`, 844c8a0: FastH3 Omni with the video decoded by TAEH3). It
shared one pod with h3-rs's encoder round, which has the pod's other
commands: h3-rs `docs/runs/2026-12-14-runpod-pro6000-encoders`.

## Pod

- **Card**: NVIDIA RTX PRO 6000 Blackwell Server Edition, driver 595.112.07,
  power limit 600 W, 97887 MiB, SM clock max 2430 MHz.
- **Pod**: RunPod `4fayaffkgts2nk`, SECURE, US-NE-1, $2.69/hr. It had 128
  vCPUs, 2 TB of RAM and a 400 GB container disk.
- **Volume**: none; the EU volume was not mounted.
- **Image**: the build base image `ghcr.io/zaitrarrio/fastvideo-rs-build-base:bb-d124c1066ca42695`.
- **Boot**: h3-rs's `scripts/runpod/make_boot.py`, an R2 command channel
  that ran the queued commands.
- **Setup**: cuBLAS 13.8.0.4 (`scripts/gpu/cuda-13.pins`) was installed at
  setup (`cmd1-setup-build.sh`).
- **Build**: `cargo build --release --locked -p fastvideo-gpucheck
  --features cuda` took 5 min 40 s, with nvcc 13.4 from the image.
- **Lifetime**: created 20:20 UTC, ended by its own `terminate` at 21:43
  UTC, with a 3 h backstop. GraphQL lists no pod of this round afterwards.

## Weights

From R2 `fv-weights` (presigned plan, weights-rs `plan -j 32`, before the
pod was ready; 200.5 GB in total with h3-rs's trees, at 0.12 GB/s in this
data centre):

- `h3-base` @ 42ed227 (`text_encoder`, `tokenizer`, `vae`, `audio_vae`);
- `fasth3-omni-8step-v1` @ `main-20261112` (`transformer_ref/` and the
  contract files);
- `auxiliary/tae` @ `eu-20261011` (`taeh3.safetensors`).

The Omni tree **is** in R2, under `weights/fasth3-omni-8step-v1/main-20261112/`
(70.1 GB). It was loaded from there and gave the earlier run's numbers to
the MiB (below). `gold_tier.rs` still lists it in `PENDING_R2`: that entry
is about the pinned Hub revision (`weights-r2.tsv`), which this run did not
check against R2's folder.

## Clips

Both clips used `fv-gpucheck --keep-going --mode fast h3 gen --weights
h3-base --ref-root fasth3-omni-8step-v1 --h3-recipe fasth3-omni-8step --ref
<the frog yoga studio image> --prompt <the earlier run's prompt> --seed 1024
--width 1344 --height 768 --num-frames 124` (`cmd6.sh`). The first adds
`--taeh3-weights auxiliary/tae/taeh3.safetensors`, which is the variant's
engine block (`taeh3 = "${tae}/taeh3.safetensors"`). The second is the same
run without it, the `fasth3-omni-8step` decode. The recipe is the engine's
sm_120 defaults, as in the earlier run: MXFP8 DiT, FP8 text encoder
resident, bf16 activations, VSA 0.9 at tile 128 with the reference region.

| | `taeh3` (`fasth3-omni-8step-taeh3`) | `official` (`fasth3-omni-8step`) |
| --- | ---: | ---: |
| Text (Qwen3-VL multimodal, image at 3584×2048) | 26.7 s | 26.3 s |
| Per forward | 12.61–12.78 s | 12.64–12.80 s |
| Denoise (8 forwards) | 101.8 s | 101.9 s |
| Decode (video + audio 0.24 s, mp4) | 0.89 s (TAEH3 0.36 s) | 5.03 s (VAE 4.70 s) |
| End to end after load (`e2e_seconds`) | **133.3 s** | 137.2 s |
| Load (container disk) | 31.1 s (first run, cold page cache) | 21.0 s |
| Peak device memory (`max_device_memory_used_mib`) | **69654 MiB (68.0 GiB)** | 76854 MiB (75.1 GiB) |
| MP4 | h264 1344×768 124 frames, AAC 32 kHz stereo 5.15 s | same |
| Audio level (volumedetect) | mean −20.2 dB, max −1.6 dB | same |
| Checks | `h3/frames` 124, `middle_frame_not_flat`, `mp4_written`: PASS | PASS |

- **The official run reproduces the earlier one**: its numbers are
  `docs/runs/2026-12-14-runpod-pro6000-fasth3-omni`'s to the MiB
  (76854 MiB, 136.5 → 137.2 s).
- **TAEH3 saves memory and decode time**: it saves the official decoder's
  6.84 GiB of resident weights (the memory ledger's `vae` line, 6.84 →
  0.04 GiB) and 4.1 s of decode.
- **The rest is the same work**: text, denoise and audio are the same
  computation in both runs.

Quality (`sheet.jpg`: frames 0 / 60 / 120, official above, TAEH3 below):

- **Clean**: both clips are clean and the same frog, mat, incense and studio.
- **TAEH3 against the official decoder**: on the same latents (the
  soundtracks are equal to the dB) the TAEH3 mp4 is **32.8 dB Y / 34.4 avg**.
  Per frame it runs 28–36 dB, except frame 68 at 23.2 dB, where neither
  decode shows an artifact. This is the TAEH3 band: h3-rs's roundtrip of a
  QAD-v2 clip put TAEH3 at 27.4 dB from the released decoder, and its Omni
  clip at 32.4 dB Y.

One clip at this price: $2.69 × 133.3 s / 3600 = $0.100.

## Gaps

- **No serve-engine run**: the gold cell's path (`fv-gpucheck engine`) sends
  a text-only request, which a ref2v-only variant refuses (as for
  `fasth3-omni-8step`). The served path with references was not run.
- **n = 1**, so there is no min or max.
- **No upstream comparison**: there is no comparison with FastVideo's own
  pipeline on the same noise, so there is no PSNR / LPIPS against upstream.
- **Wrong task label**: `benchmark.json` labels the task `t2va` for these
  Ref2VA runs (as before).
