# Open-H3-Regenerate-2K

A 768p H3 draft regenerated at a 1440-pixel short edge (2560x1440 at 16:9):
the 3-D latent upscaler, a rank-576 LoRA run as an unmerged branch, the
Sharp curve AdaLN branches, three Euler forwards on explicit sigmas, and
the base model's VAE decode. Silent output: encoded silence only
conditions the DiT.

Status: host semantics, recipe contract, adapter branch, Sharp AdaLN
folding, the upscaler device entry and the draft-conditioning generate
entry are implemented and host-tested (2026-12-14): draft decode/fit/pad,
base-VAE encode, latent upscale, initial-state mix, encoded silence,
3 forwards, base-VAE 2K decode cut to 121 silent frames, wired through
`H3Pipeline::generate_hooked`, the protocol task `regen` (native
`draft_video_url`, one draft video reference), `fv-gpucheck h3 gen
--draft-video` and `fastvideo generate --draft-video`. Every GPU number
is still pending; see `docs/ports/regen2k-integration.md` for the GKE
verification plan. Nothing here is verified on a GPU in this repository
yet, and no completion is claimed from host tests. Licence: MiniMax H3
Community License, territory excludes US/EU/UK/South Korea; no
commercial-readiness claim.

## Sources

- Release: `Efficient-Large-Model/Open-H3-Regenerate-2K` @
  `50c09cf1df5f9262b9279868c1c666bd5fe3476b` (HF API + `config.json`,
  `lora/lora_config.json`, safetensors headers checked 2026-12-14,
  metadata only). Code: NVlabs/Sana `sol-engine/models/Open-H3-Regenerate-2K`.
- Verified reference: h3-rs `regen-2k` (`crates/h3-model/src/regen.rs`,
  `upscaler.rs`, `crates/h3-core/src/schedule.rs` `regen_sigmas` @
  `fb373db3`). Its runs on an RTX PRO 6000 Server Edition: 3 x 98.8-99.6 s
  forwards + 160 s prepare + 30.7 s base-VAE decode at 2560x1440
  (`docs/runs/2026-11-12-runpod-pro6000-variants`), ~446-450 s end to end
  in the earlier round. Those are h3-rs numbers (LoRA merged), not
  fastvideo-rs numbers.
- FastVideo cookbook (haoailab.com/FastVideo/cookbook/minimax-h3, checked
  2026-12-14): no Regen-2K recipe; two-pass refine is "not wired" there.
  The release + h3-rs are the primary sources.

## Recipe

| piece | value |
|---|---|
| draft | 768 short edge (1344x768 at 16:9), 121 frames @ 24 fps, padded to 124 by holding the last frame |
| draft latent | base VAE encode, posterior sampled (fixed keyframe-encode seed in h3-rs), normalised; 37 x 48x84 at 16:9 |
| upscaler | `LatentResizer3D` conv_v1 (512 ch, 12+12 res blocks, temporal conv every 2nd, scale embedding), author-node N/D around it, scale 1.8899 at 16:9, latent 90x160 |
| LoRA | rank 576, 312 linears (50 blocks + 2 token-refiner, 6 each), FP32 file, strengths + Turbo alpha/rank folded into B (`alpha == rank`, multiplier = strength), run as an unmerged branch `y = W x + B (A x)`, base MXFP8 alone |
| Sharp curve | per block `curve_A [64, 8]`, `curve_B [96768, 64]`, FP32; delta `B A interp(adaln_t_table, t)` added to `adaln_proj.linear` output before the `1 + scale` fold |
| sampler | 3 Euler forwards, explicit sigmas `[0.909375, 6/7, 2/3, 0]`, guidance 1.0, dense attention (no VSA); initial state `(1 - sigma0) * upscaled + sigma0 * noise`; video/text rows at `t = 1 - sigma`, audio rows clean at `t = 1`, never stepped |
| decode | base VAE (36-block), 121 frames delivered; the release's `vae_fast/` 24-block decoder is not implemented (h3-rs verified it paints a 16-pixel grid through the base path; it needs its own windowed-attention decoder) |

2-step and explicit-start grids exist in the host module
(`regen_sigmas`: 2 steps from 0.7 on the shift-6 grid; any count from an
explicit start), matching h3-rs; the served recipe is the released
3-step tuple.

DiT-only size reporting: the adapter is 3.11 B parameters (12.45 GB FP32
on disk, ~5.8 GiB as bf16 branch factors); Sharp branches 0.31 B
(1.24 GB FP32); upscaler 0.35 B (0.69 GB bf16). Text encoder and VAE are
excluded from DiT figures, as elsewhere.

## Draft-conditioning contract

`fastvideo_models::h3::regen::RegenDraft` -> `RegenPlan`:

- Input: the draft's prompt (re-encoded; no text conditioning is
  inherited), draft pixel geometry, 121 frames (or 124 pre-padded), seed,
  steps (3 released, 2 allowed), optional explicit start sigma.
- Canvas rules: `regen_canvases(w, h)` snaps the draft aspect to the
  nearest standard family within 3 % (832x480 and 480x272 are both 16:9),
  else keeps the draft ratio; draft canvas is the 768-short-edge canvas,
  output the 1440-short-edge canvas, both on the 32-pixel grid, aspect
  within 1:4..4:1. The draft is fitted to the draft canvas before encode.
- Composition: any 768p-bucket served draft feeds this directly
  (`sol-h3`, `fasth3-4step-vsa`, and the draft tier `h3-plug-4step` at
  121 frames). Audio is not carried: the output is silent, so a draft
  with audio loses it. Keyframes/references are not carried either; the
  refine is prompt + draft latent only.
- Refusals name the clause: empty prompt, frame count other than
  121/124, aspect outside 1:4..4:1, steps other than 2/3 without an
  explicit start.

## Weights

Tree `open-h3-regenerate-2k` beside `h3-base` (the release's
`base_model/` is unmodified MiniMax-H3 @ `6818f6c3`, already the
`h3-base` tree; do not duplicate it):

| file | bytes | notes |
|---|---:|---|
| `lora/open_h3_regenerate_2k_lora.safetensors` | 12,452,449,080 | FP32, rank 576 x 312, sha256 `8e36a091...` |
| `lora/sharp_curve_branches.safetensors` | 1,238,746,768 | FP32, 50 branches, sha256 `26ff1c4e...` |
| `latent_upsampler/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors` | 690,592,992 | same checkpoint name the Spark bridge loads |
| `adaln_t_table.bin` | 32,840 | 1025x8 f32, base-derived, fetched at setup from Comfy-Org/MiniMax-H3 @ `e5eb578a` by byte range, sha256 `c02a6c11...`; not redistributed with the release |
| `vae_fast/fast_h3_vae_noncausal_24l.safetensors` | 6,471,256,328 | excluded deliberately (not implemented) |

Resolution: `$FASTVIDEO_H3_REGEN_ROOT`, else
`<weights>/open-h3-regenerate-2k` beside the base snapshot
(`RegenWeights::resolve`); every file is checked present, the curve
table's size exact, before any load.

## Licence

MiniMax H3 Community License (the release's `license_name:
minimax-h3-community`, base MiniMaxAI/MiniMax-H3), the same terms as the
existing H3 paths:

- Applicable Territory excludes the US, EU, UK and South Korea; use there
  needs a separate MiniMax authorization.
- Royalty-free commercial use inside the territory up to $20M/year
  revenue; above that needs prior written authorization.
- Commercial UI must prominently display "MiniMax H3".
- Outputs/weights may not be used to improve another AI model.
- Hosted generation requires safeguards and a violation-report mechanism.

The licence + territory must be recorded in the variant catalog / gold
cell at integration (the gold file carries it in its header now). This
variant is not claimed commercial-ready. Component licences differ for
the pieces the release did not train (latent upscaler, LightX2V Turbo
folded into the LoRA, LMS Sharp); see the release README.

## Implemented here

- `crates/fastvideo-models/src/h3/regen.rs`: canvases, sigma grids,
  draft contract + plan, Sharp curve host math, LoRA/upscaler specs,
  weight resolution. Host-tested against the h3-rs cases.
- `H3SigmaSource::Explicit` + `h3-regen-2k` contract (dense, 3 forwards)
  and joint schedule with clean audio rows.
- LoRA key planning strips the release's `transformer.` prefix (312
  pairs plan to base modules); adapter plan `Regen2k` opens the fuse,
  validates 312 pairs at rank 576, branch by default
  (`FASTVIDEO_H3_LORA_BRANCH` overrides, merge available for comparison).
- Sharp curve loaded and folded into the AdaLN table
  (`AdaLnTable::precompute_with_sharp`); never served from the AdaLN
  cache. No pre-quantized DiT tree form.
- `crates/fastvideo-cudarc/src/h3/regen.rs`: Sharp loader and the
  upscaler device entry at Regen geometry, reusing the Spark bridge's
  `LatentResizer3D` graph.
- Denoise loop skips the audio step when the schedule is audio-clean.
- Served variant `h3-regen-2k` (families/h3.toml), profile
  `h3/regen_2k_dense`, gold file and comparison cell with honest gaps.

## Not implemented / exclusions

- Draft-latent input (a pre-encoded latent instead of a draft video):
  not wired; the entry takes a draft video only.
- The 2-step and explicit-start grids are host contract only; the served
  recipe is fixed at the released 3 forwards (the Sharp/AdaLN table is
  built for that ladder), so no steps knob is served.
- Torch-RNG noise parity: the initial mix uses this repo's seeded noise
  rows, as elsewhere in H3; oracle comparison is visual/metric, not
  bit-exact.
- `vae_fast/` fast decoder (above).
- Audio carry-over, keyframe/reference carry-over.
- VSA at 2K (not trained; dense only, labelled as such).
- Every GPU number: load, prepare, per-forward, decode, peak memory,
  quality vs the h3-rs oracle. GKE plan in the integration manifest.
