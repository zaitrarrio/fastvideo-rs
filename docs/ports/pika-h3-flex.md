# Pika H3 Flex

Status: host-side port landed 2026-12-14 (lane 1 of the FastVideo
cookbook parallel-ports program). **No GPU run of this path yet** —
real-weight generation, oracle comparison and gold measurements are the
GKE checklist in `docs/ports/pika-integration.md`. Nothing here is a
completion or commercial-readiness claim.

Upstream: `Pika-Labs/Pika-H3-Flex` (Hugging Face), a MiniMax-H3
derivative by Mellis, Inc. FastVideo cookbook family page:
<https://haoailab.com/FastVideo/cookbook/minimax-h3> (BF16 resident
about 129 GiB on GB200, lazy offload fits smaller, NVFP4
decoder/text-encoder optional on Blackwell).

## Recipe

MiniMax-H3 plus one rank-128 task adapter per trunk, run as an
**unmerged LoRA branch** `y = W x + B (A x)` through the LongLive-Plug
branch infrastructure (`fastvideo_cudarc::h3::lora`, `LoraMode::Branch`
is the default for the Pika recipes; `FASTVIDEO_H3_LORA_BRANCH=0`
merges instead). The base is quantized alone (MXFP8 in the served
profiles); the branch factors are held in bf16 (about 1.29 GiB).

| task | trunk | adapter | conditioning |
|---|---|---|---|
| T2VA | `transformer` | `fl2va/adapter.safetensors` | prompt only |
| I2VA | `transformer` | `fl2va/adapter.safetensors` | first frame |
| L2VA | `transformer` | `fl2va/adapter.safetensors` | last frame |
| FL2VA | `transformer` | `fl2va/adapter.safetensors` | first + last frames |
| Ref2VA | `transformer_ref` | `ref2va/adapter.safetensors` | up to 9 images / 3 videos / 3 audios, 12 total |

Adapter layout, verified 2026-12-14 against the HF file listing and
the safetensors headers (no weights downloaded): each adapter is
2,767,274,120 bytes of F32, 624 tensors = 312 PEFT pairs
`<module>.lora_{A,B}.default.weight` (`A [128, in]`, `B [out, 128]`,
alpha = rank = 128 so the multiplier is 1) over the 50 transformer
blocks and 2 token-refiner blocks, target modules `to_q`, `to_k`,
`to_v`, `to_out.0`, `ff.net.0.proj`, `ff.net.2`. The manifests
(`fl2va/manifest.json`, `ref2va/manifest.json`) pin base
`MiniMaxAI/MiniMax-H3@42ed227ee7df40d41602854ae760620d6eb651fe`,
release ids `pika-flex-fl2va-v1` / `pika-flex-ref2va-v1`, adapter
SHA-256 `8ed6115d…b9327` / `eef684ba…61b5`, and conditioning numerics
`bf16_conditioning_v1` (FL2VA) / `fp32_conditioning_v1` (Ref2VA) —
recorded in `fastvideo_models::h3::pika`, not yet branched on.

Sampler: **six forwards on the re-noise ladder** — knots
1000/750/500/250/100/40 on the 1000-step clock (terminal 0), video
shift 12, audio shift 3, no CFG, dense attention (the release ships no
VSA gate; VSA is not part of this recipe and any future VSA variant is
explicit opt-in, labelled lossy). Each step predicts
`x0 = x + sigma * v` and re-noises to the next knot,
`x' = (1 - sigma') x0 + sigma' eps`, fresh noise per step, video rows
drawn before audio rows. This is exactly the existing `fresh_noise`
transition (`H3FreshNoise4` for the Plug student) over a DMD-rung
ladder, so the contract is `H3InferenceContract::pika_h3_flex()`:
rungs as knots, `fresh_noise: true`. Generic six-step Euler is **not**
equivalent (release README).

Canvas: native 480p / 768p buckets only, 11 aspect families
(21:9, 16:9, 3:2, 4:3, 5:4, 1:1, 4:5, 3:4, 2:3, 9:16, 9:21) on the
32-pixel lattice; 16:9 is 832x480 / 1344x768. Tier area caps
832x480 / 1344x768; reference-image short edges 1024 (480p) / 2048
(768p). Durations 5–15 s at 24 fps on the `17n + 5` grid: 5 s → 124
frames, 10 s → 243, 15 s → 362. Geometry lives in
`fastvideo_models::h3::pika` (`canvas_for_aspect`, `resolve_canvas`,
`duration_frames`, `check_request`); the served caps in
`families/h3.toml` carry the 124-frame floor. Note: the engine still
admits off-bucket canvases within the generic H3 caps — bucket
snapping/refusal at the serving edge is an integration item
(manifest), not silently assumed.

## Served variants

| variant | recipe | profile | tasks |
|---|---|---|---|
| `pika-h3-flex` (alias `pika-flex`) | `pika-h3-flex` | `h3/pika_h3_flex_dense` | t2v, i2v, keyframes |
| `pika-h3-flex-ref2va` (alias `pika-flex-ref2va`) | `pika-h3-flex-ref2va` | `h3/pika_h3_flex_ref2va_dense` | ref2v |

Adapter resolution: explicit `--adapter`, else
`$FASTVIDEO_PIKA_ROOT/<task>/adapter.safetensors`, else
`<weights>/pika-h3-flex/<task>/adapter.safetensors` beside `h3-base`.
The loader refuses a recipe/trunk mismatch and any adapter that is not
312 pairs at rank 128. Pre-quantized DiT trees are not used for these
recipes (the branch is not in the tree), as with Plug.

Model size, DiT-only: the base transformer is about 33.1B parameters
(66,280,507,528 bytes BF16 per trunk in the release repo); each task
adapter adds 312 rank-128 pairs (2.58 GiB F32 on disk, about 1.29 GiB
bf16 resident as a branch).

## Memory plan (RTX PRO 6000, 96 GB)

BF16-resident upstream (about 129 GiB on GB200: DiT 61.7 GiB +
text encoder 62.1 GiB + VAEs about 10.3 GiB) **will not fit** 96 GB.
The served path is the existing H3 residency story: MXFP8-quantized
base DiT (quantized alone, branch unmerged), streamed/offloaded text
encoder, lazy component offload; NVFP4 decoder/text-encoder is the
Blackwell option noted upstream if residency still binds. Peak memory
is a gold gap until measured on GKE — no number is claimed here.

## Provenance

Semantics copied from the verified h3-rs reference (`pika-flex` in
`crates/h3-core/src/variant.rs`, `schedule::PIKA_KNOTS` /
`StepRule::Renoise`, `packing::pika` buckets; read via the GitHub API
2026-12-14, no local checkout) and from the release manifests/README
above. One deliberate deviation: h3-rs admits an aligned 120 frames;
the release README rounds 5 s up to 124, so the served floor is 124.

## Licence

MiniMax H3 Community License (Model Derivative of MiniMax H3).
Territory excludes the US, EU, UK and South Korea (separate MiniMax
authorization needed there); royalty-free commercial use in-territory
up to $20M/year; "MiniMax H3" must be displayed in commercial UI;
outputs/weights may not be used to improve another AI model; hosted
generation needs safeguards and a violation-report mechanism. Same
terms as the existing H3 paths. See the integration manifest.
