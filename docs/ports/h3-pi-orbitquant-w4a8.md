# pi-H3 OrbitQuant W4A8 (2-step)

Status: **surface implemented, checkpoint layout and schedule unverified;
the recipes refuse at load by name.** Nothing in this port serves a clip
yet, and no latency claim is made for Rust. The Python numbers below are
the target cells from the fastvideo-ots receipts, not Rust gold.

Variants (exact ids, no aliases):

| id | checkpoint | mode | Python cell (ots, RTX PRO 6000) |
|---|---|---|---|
| `h3-pi-orbitquant-w4a8-2step` | `transformer_2step/` | T2V | 832x480x124@24, 4.627 s median wall, peak alloc 24,425 MiB |
| `h3-pi-orbitquant-w4a8-ref2step` | `transformer_ref_2step/` | Ref2VA, exactly 1 reference | 832x480x124@24, 6.403 s median wall, peak alloc 25,896 MiB, `reference_edge` 1024 |

Source: `WaveCut/pi-H3-OrbitQuant-W4A8` at
`cd2133134359ba8c0dae6d52cebd0876bb1e407a`, run in ots through the opaque
hash-pinned `h3video_runtime.py` (SHA-256
`56250221bd4d5a5c92417a18361fcf4628d1485ea74d793f5f78b18ca98138e6`) plus
the `orbitquant-packed-matmul` wheel and lakonlab. This port never
executes that runtime and links no AGPL fastvideo-dwd code; if the
runtime needs a DWD/pixel head internally (unverified), that head belongs
in fastvideo-dwd, not in this Apache tree.

## Documented facts (ots receipts)

From `weights-manifest.json`, `fastvideo_ots/h3.py`, `layout.py`,
`summary.md` and the `orbit2` / `orefsingle` / `orbit4` run records:

- Four transformer checkpoints (`transformer_2step`, `transformer_4step`,
  `transformer_ref_2step`, `transformer_ref_4step`), each
  11,356,372,632 bytes; quantized `text_encoder/model.safetensors`
  14,951,591,216 bytes; `vae_encoder/model.safetensors` 360,689,424 bytes.
  Exact sizes/digests for every required file are pinned in
  `fastvideo_models::h3::orbitquant::required_files`.
- Each transformer directory carries `config.json` (798 B),
  `fused_layout.json` (60 B), `quantization_config.json` (1,681 B) and
  `quantized_modules.json` (11,334 B), byte-identical across all four
  directories: the layout description is shared between the plain and
  reference checkpoints. The text encoder carries `config.json` (2,790 B)
  and `fused_linears.json` (15,130 B). Contents are **not** in the ots
  repo; they live on the weights volume.
- Canvases 832x480 ("480p") and 1024x576 ("576p"), either orientation;
  124-243 frames (`17n+5`) at 24 fps; 2 or 4 steps. The ots adapter also
  accepts first/last keyframes or up to nine references, separately.
- The base snapshot `MiniMaxAI/MiniMax-H3` at
  `12253298adb81e36757eabebb81d2ba1c0cc70cc` supplies tokenizer, processor
  and `audio_vae/` in the ots download. Which tree supplies the video VAE
  *decoder* is not documented (the bundle ships a `vae_encoder` only).
- Weights tree name: `h3-pi-orbitquant-w4a8` (flat taxonomy), beside
  `h3-base`. `FASTVIDEO_H3_PI_ORBITQUANT_ROOT` overrides the tree root.
- 4-step T2V measured 8.149 s in Python vs Rust NVFP4 7.613 s: Rust
  already wins that cell, so the 4-step checkpoints are out of scope.

## Named exclusions

- 4-step checkpoints (above). 768p canvases (the release ships
  832x480/1024x576 only). Keyframe (FL2VA) conditioning and
  multi-reference Ref2VA on these variant ids (the measured cells are
  T2V and single-reference; the ots adapter's wider surface has no Rust
  variant yet). The DWD head inside fastvideo-rs (AGPL). Nunchaku (a
  different lane/cell entirely).

## What is implemented

- `fastvideo_models::h3::orbitquant`: recipe/trunk ids, documented file
  inventory with sizes/digests, tree resolution, request validation
  (canvas/frames/fps/steps/reference count, exclusions refused by name),
  and the unverified 2-step contract + joint schedule.
- `H3InferenceContract::named` resolves both recipe ids to that contract;
  `fastvideo_cudarc::h3::orbitquant::pipeline_options` wires
  `H3PipelineOptions::schedule` (explicit joint schedule) and `ref2va`
  for the reference trunk, reusing the existing H3 Ref2VA conditioning
  surface.
- `fastvideo_cudarc::h3::orbitquant`: safetensors header parsing and
  inventory validation (header bytes only), sidecar-JSON structure
  inspection, `inspect_tree` against the documented manifest, and the
  named refusals (`OrbitQuantLayoutUnknown`,
  `OrbitQuantScheduleUnverified`,
  `OrbitQuantTextEncoderLayoutUnknown`,
  `OrbitQuantW4A8KernelUnavailable`,
  `OrbitQuantDequantPathGroupMismatch`). The H3 load plan refuses both
  recipes before any resolution can mistake the bundle for a bf16
  snapshot; there is no silent fallback to another checkpoint or to the
  bf16/FP8 text encoder.
- CPU W4A8 reference: GPTQ-style packed int4 (row-major nibbles, both
  orders, and GPTQ i32-column packing), per-group scales and integer
  zero-points, per-row symmetric int8 activations, integer-accumulation
  GEMM, parity-tested against dequant-then-f32. The
  dequant-to-existing-GEMM correctness path converts to the affine INT4
  weight (group 64 only, exact; other groups refuse rather than
  requantize). Neither path is the performance path: activations are not
  int8 on the affine route, and no packed W4A8 CUDA kernel exists here.
- INT8 attention: SageAttention2-style INT8 `Q K^T` / FP8 `P V` already
  exists (`rt::attn_sage`, sm_89+, head dim 128). It is **not** enabled
  for these recipes: OrbitQuant's attention numerics are undocumented,
  and the contract runs dense (no VSA gate) until verified.

## Unknown, in pilot inspection order

The GPU/volume pilot must settle these, in this order, recording each
answer here before flipping `ORBITQUANT_LAYOUT_VERIFIED` /
`ORBITQUANT_SCHEDULE_VERIFIED`:

1. `manifest.json` (1,477 B) at the tree root: what it declares (files,
   hashes, sizes, any schedule/layout fields).
2. `transformer_2step/quantization_config.json` (1,681 B): quant method,
   bits, group size, activation scheme (per-token/per-group/static),
   scale/zero dtypes, excluded modules.
3. `transformer_2step/quantized_modules.json` (11,334 B): the exact
   module list; cross-check count against the safetensors inventory
   suffix histogram (`inspect_tree` summary).
4. `transformer_2step/fused_layout.json` (60 B): fused QKV/FFN row order
   and any gate rows.
5. `transformer_2step/config.json` (798 B) vs the base H3 transformer
   config: layers, hidden size, AdaLN rank, head shapes; any DWD/pixel
   head fields (the DWD-head question: if a pixel head exists in the
   checkpoint, its serving belongs in fastvideo-dwd).
6. Safetensors header inventory of `transformer_2step/model.safetensors`:
   tensor names/dtypes/shapes; first checks: one block's q/k/v/out and
   ff shapes against H3 dims (hidden 5376, inner 7168, ffn 14336), the
   packed tensor's shape class (`[in/8, out]` i32 GPTQ vs `[out, in/2]`
   u8 nibbles), scale/zero shapes (group size), non-quantized tensors
   (norms, AdaLN, patch/text projections, output heads) and their
   precision, token-refiner presence.
7. `text_encoder/config.json` + `fused_linears.json` + header inventory:
   Qwen3-VL dims, which linears are packed, vision tower precision,
   layer-50 hidden-state tap equivalence with the existing encoder.
8. `vae_encoder/config.json` + inventory: whether it matches the
   existing H3 VAE encoder (reference/keyframe encoding), and where the
   video VAE decoder comes from.
9. The 2-step ladder: sigmas/timesteps, video/audio shifts, guidance,
   Euler vs fresh-noise transition, initial noise scale. Sources, in
   order: `manifest.json`, the sidecar JSONs, then (read-only, for facts
   only; never copied into this tree) the runtime's schedule constants.
10. Reference fitting: what `reference_edge` 1024 means (long-edge cap,
    short-edge fit, or pad) vs the existing Rust 2048 short-edge fit;
    reference token packing/order vs the existing Ref2VA path.
11. Attention route: dense vs VSA (gate tensors present?) vs INT8, and
    its scales/smoothing if INT8.

Only after 1-11: implement the tensor mapping in
`open_checkpoint` / `load_text_encoder`, set the verified flags with the
evidence, then run the exact-cell pilot (832x480x124@24 T2V and
single-reference, frame strip + audio check) before any latency claim.
The packed W4A8 CUDA GEMM is separate GPU work; until it exists and is
verified on device, even a correct loader runs the dequant correctness
path and must not be quoted against the 4.627 s / 6.403 s cells.
