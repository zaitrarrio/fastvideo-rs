# 2026-12-14: FastH3 Omni (`fasth3-omni-8step`) on an RTX PRO 6000 Server Edition

This was the first GPU run of the FastH3 Omni port, on branch `omni-work`. The run covered two pieces of work:

- **The port**: PDD heads and schedule, plus the VSA-H3 segment plan at tile 128 with reference-video regions.
- **The served variant**: `families/h3.toml` `fasth3-omni-8step`.

## Pod

- **Card**: NVIDIA RTX PRO 6000 Blackwell Server Edition, driver 595.112.07, power limit 600 W (max 600 W), 97887 MiB, SM clock max 2430 MHz (`nvidia-smi`).
- **Pod**: RunPod `uro71yqj64qlvo` (`fv-omni-gpu`), SECURE, US-NC-3, $2.69/hr. It had 16 vCPUs (13.6 usable), 188 GB of RAM and a 400 GB container disk.
- **Volume**: none. The EU volume was not mounted.
- **Image**: the build base image `ghcr.io/zaitrarrio/fastvideo-rs-build-base:bb-d124c1066ca42695`, running the build-pod server. Its SCRIPTS list was extended for this pod only with `scripts/gpu/omni-pod.sh`, and that change was not committed.
- **Setup**: cuBLAS 13.8.0.4 (`scripts/gpu/cuda-13.pins`) and ffmpeg were installed at setup.
- **Backstop**: `FV_BUILD_MAX_HOURS=2.5` with 15 min of grace, plus the start command's curl backstop. The pod was deleted at the end of the run.

## Weights

| Tree | Source | Bytes | Time |
| --- | --- | ---: | --- |
| `h3-base` | R2 `fv-weights` (`r2-weights.py plan h3-base --pin weights-r2.tsv` + `r2-fetch.py`, the pod's read key) | 144.0 GB | complete by 11 min after the start (seen on disk at 17:34; the phase log was lost when the Hub half was killed) |
| `fasth3-omni-8step-v1` | Hugging Face `FastVideo/FastVideo-FastH3-Omni-8-Step-V1` @ `53e0d26` (8 parallel `curl`s) | 70.1 GB | ~38 min |

The Hub fetch ran at about 50 MB/s, and one shard stalled for 25 minutes at 4.87 of 5.32 GB. Killing that curl and rerunning the phase resumed it with `-C -` (the phase skips files already at their size). Every Omni file matched its `weights-sha256.tsv` row: Hub LFS SHA-256 for the shards, SHA-256 at the pinned revision for the small files.

Omni is not in R2. Nothing was published (see "Gaps").

## Unit tests on the card

`cargo test --release -p fastvideo-cudarc -p fastvideo-gpucheck --features fastvideo-cudarc/cuda,fastvideo-gpucheck/cuda --lib -- h3::`:

```
test h3::pipeline::tests::omni_hub_files_parse_into_the_omni_contract ... ok
test h3::transformer::tests::pdd_heads_fuse_each_steps_block_of_heads ... ok
test h3::vsa::tests::the_region_mask_keeps_a_top_k_of_each_region ... ok
test h3::vsa::tests::the_segment_plan_and_mask_match_fastvideo ... ok
test h3::vsa::tests::the_segment_plan_tiles_128_with_reference_regions ... ok
test h3::vsa::tests::the_segment_plan_at_sparsity_zero_without_the_gate_is_dense_attention ... ok
test h3::vsa::tests::the_segment_plan_on_the_device_matches_the_oracle ... ok
test result: ok. 132 passed; 0 failed; 0 ignored; 0 measured; 598 filtered out; finished in 7.53s
```

`the_segment_plan_on_the_device_matches_the_oracle` is the one that checks only on a GPU. It runs the device path of the segment plan (tile 128, two regions, gate) against the plain-loop oracle at relative 2e-2.

## Clips

Both clips used `fv-gpucheck --mode fast h3 gen --weights h3-base --ref-root fasth3-omni-8step-v1 --h3-recipe fasth3-omni-8step` at 1344×768×124, seed 1024. The recipe was the defaults the engine picks on sm_120, all in the log:

- the DiT linears in MXFP8 (blocks 2..=46, the Sol-H3 recipe; 180 modules);
- the text encoder resident in FP8;
- the VAE with MXFP8 linears;
- bf16 activations;
- the DiT resident.

The 32 PDD heads per modality were fused per step at install. Recipe line: `recipe=fasth3-omni-8step steps=8 video_shift=12 vsa=0.9 dense=false`.

The reference image was `artifacts/serve/e2e/gpu-check-2026-10-13/director-turbo-image/opening-image.jpg`, the frog yoga studio, encoded at 3584×2048.

| | `img`: one image | `imgvid`: image + video (the first clip, with its soundtrack) |
| --- | ---: | ---: |
| Sequence rows (text tokens) | 52130 (7252) | 95921 (13333) |
| VSA plan | 117 prefix + 360 tiles of 128, 1 region keeping 36; 14834 rows dense | 169 prefix + 720 tiles, 2 regions keeping [36, 36]; 21329 rows dense |
| VSA density (all tiles / video) | 0.487 / 0.10 | 0.377 / 0.05 |
| Text (Qwen3-VL multimodal) | 26.4 s | 51.2 s |
| Per forward | 12.54–12.62 s | 31.09–31.24 s |
| Denoise (8 forwards) | 100.8 s | 249.7 s |
| Decode (video 4.71 + audio 0.24) | 4.95 s | 4.96 s |
| End to end after load (`e2e_seconds`) | 136.5 s | 352.1 s |
| Load (container disk) | 19.5 s | 18.5 s |
| Peak device memory (`max_device_memory_used_mib`) | 76854 MiB (75.1 GiB) | 92534 MiB (90.4 GiB) |
| MP4 | h264 1344×768 124 frames, AAC 32 kHz stereo 5.15 s | same |
| Audio level (ffmpeg volumedetect) | mean −20.2 dB, max −1.6 dB | mean −23.0 dB, max −1.3 dB |

Quality, from the frames (`artifacts/ports/h3-omni/img-f000-031-062-093-123.jpg` and `imgvid-…`, frames 0 / 31 / 62 / 93 / 123):

- **`img`**: clean, with no artifacts. It keeps the reference's subject: the green frog with gold eyes on a purple yoga mat, the incense bowl, the wooden studio with its windows. The frog's mouth opens mid-clip for the line.
- **`imgvid`**: clean. It continues the first clip's set (same frog, mat, incense and room) and adds the other meditating frogs. The frog raises its arms over its head as prompted.

The soundtracks are non-silent at speech-like levels. Nobody listened to them, so speech content is not verified.

### The fix the second clip needed

The first `imgvid` attempt failed with `h3 dit: interleaved Ref2VA condition audio needs dense attention (VSA prefix assumes contiguous layout)`. A reference video carries its soundtrack, so the condition audio rows sit between the reference segments. That guard was written for the contiguous 64-tile plan. Omni's segment plan (`ref2va_vsa_segments`) follows the packed order: the soundtrack is a dense segment before its video's region, as `packing.rs` lays them out. The guard now applies only to the contiguous plan (e9f7801), and the rerun gave the clip above.

## Cost

| Item | Cost |
| --- | --- |
| GPU pod, about 1.1 h at $2.69/hr | ~$3.0 |
| CPU build pod `fv-omni-build` (cpu3c 32 vCPU, $0.96/hr, about 0.5 h) | ~$0.5 |

One clip at this price: $2.69 × 136.5 s / 3600 = $0.102 (`img`), $0.263 (`imgvid`).

## Gaps

- **No upstream comparison**: there is no comparison against FastVideo's own Omni pipeline on the same noise, so there is no PSNR or LPIPS. The math is held to FastVideo's builders by fixtures (`pdd_plan_matches_fastvideo`, bit-exact; `the_segment_plan_and_mask_match_fastvideo`). The full forward is not.
- **No BF16 run**: the release is a BF16 checkpoint, and this run used the engine's MXFP8 DiT, FP8 encoder and MXFP8 VAE defaults. No dense-attention twin was run either.
- **h3-rs's measurement does not compare**: h3-rs measured Omni Ref2VA at 8 × 14.1 s per forward on a 600 W Server Edition (`docs/runs/2026-11-08-vast-pro6000-server-variants` in that repo). Its reference and recipe are not this run's.
- **Only one sample of each**: n = 1 per workload, so there is no min or max.
- **Wrong task label**: `benchmark.json` labels the task `t2va` for these Ref2VA runs.
- **No serve-engine run**: `fv-gpucheck engine` (the gold cell's path) sends a text-only request, which a ref2v-only variant refuses. That is the same as `h3-ref2v-turbo` (`docs/perf/tiers.md`: failed, exit 2). The variant's served path was not run with references.
- **Not published to R2**: `fasth3-omni-8step-v1` is not in R2. This session had only the pods' read key, and it stays in `gold_tier.rs` `PENDING_R2` until the owner runs `r2-weights.py publish-hub fasth3-omni-8step-v1`.
- **Audio reference not run**: no reference audio was given, only a video's soundtrack.
