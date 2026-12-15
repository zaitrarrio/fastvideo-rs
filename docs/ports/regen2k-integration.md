# Regen-2K lane manifest (integration)

Lane 3, branch `feat/h3-regen-2k`, base main `9564df5`. Port doc:
`docs/ports/h3-regen-2k.md`. This file lists exactly what integration
must do in shared files, what remains to implement, and the GKE
verification plan. The lane edited no shared bookkeeping.

## Licence / territory (must land in catalog + gold cell)

MiniMax H3 Community License. Territory excludes US/EU/UK/South Korea
(separate MiniMax authorization needed there); royalty-free commercial
use in-territory up to $20M/yr; "MiniMax H3" display in commercial UI;
no using outputs/weights to improve another AI model; hosted generation
needs safeguards + violation-report mechanism. Same terms as existing
H3 paths. Do not claim commercial readiness. Record licence + territory
in the variant catalog entry and the gold cell at integration (the gold
file header already carries it).

## Shared-file changes for integration (exact)

1. `lab/cells/gold-h3-regen-2k.toml`: generate (`fv-lab gold cells
   --write`) from `lab/gold/h3-regen-2k.toml` + `families/h3.toml`.
2. `lab/tiers.toml`: add `gold-h3-regen-2k` to the gold tier cell list,
   in gold-file order.
3. `scripts/gpu/verify-weights.sh`: add `h3-regen-2k` to
   `FV_VARIANT_IDS` and a variant cell with trees
   `h3-base open-h3-regenerate-2k`.
4. Catalog / variant counts: +1 H3 variant (`h3-regen-2k`, untiered);
   regenerate generated family configs (families-gen output) and tier
   control counts.
5. `EMBEDDED_GOLD` (`crates/fastvideo-serve/src/gold.rs`): add
   `lab/gold/h3-regen-2k.toml`.
6. `docs/perf/tiers.md`: add the variant row once a gold run exists
   (honest pending row until then).
7. Tests that enumerate variants/trees and will fail until updated:
   `crates/fastvideo-engine-service/tests/families.rs` (variant/trees
   list: add `("h3-regen-2k", &["h3-base", "open-h3-regenerate-2k"])`),
   `crates/fastvideo-lab/tests/gold_tier.rs` (satisfied by 1-3 above),
   any catalog-count assertions.
8. Weight trees / R2 publication: publish tree `open-h3-regenerate-2k`
   (files + sizes below, excluding `vae_fast/` and `base_model/`) to the
   weights volume / R2 with `.complete` + revision markers
   (`50c09cf1df5f9262b9279868c1c666bd5fe3476b`), and stage
   `adaln_t_table.bin` into the tree root at setup (byte-range fetch
   from Comfy-Org/MiniMax-H3 @ `e5eb578a`, sha256
   `c02a6c11888297688c1e6278185ea1f947023acfc69f9003bbcdcec9a229a8e7`;
   verify the hash before publishing). `h3-base` is reused as-is.

## Weights to stage (GCS cache, never this VM)

Bucket: `gs://gia-os-509918-fastvideo-weights` (stage under
`open-h3-regenerate-2k/` + the shared `h3-base/`); cluster
`fastvideo-cookbook` (gia-os-509918/us-central1-b), 1x RTX PRO 6000 Spot,
serial GPU verification queued by readiness. Mount/copy to `/weights`
in the job; outputs to `/out` then back to the bucket.

From `Efficient-Large-Model/Open-H3-Regenerate-2K` @ `50c09cf1`:

| file | bytes |
|---|---:|
| `lora/open_h3_regenerate_2k_lora.safetensors` | 12,452,449,080 |
| `lora/sharp_curve_branches.safetensors` | 1,238,746,768 |
| `lora/lora_config.json`, `lora/module_ranks.json`, `lora/MERGE_VERIFY.json`, `config.json` | ~45 KB |
| `latent_upsampler/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors` | 690,592,992 |
| `adaln_t_table.bin` (setup fetch, above) | 32,840 |

Excluded: `base_model/` (~144 GB, = `h3-base`), `vae_fast/`
(6,471,256,328, not implemented). Plus the existing `h3-base` tree
(transformer, VAE, audio VAE, text encoder) from the shared cache.
Total new staging: ~14.4 GB.

## Image recipe (GKE job)

- Base: `nvidia/cuda:12.8.1-runtime-ubuntu24.04` (the image the h3-rs
  reference runs used) with a Rust toolchain stage, or the program's
  shared build image if one exists by then.
- Build: `cargo build --release -p fastvideo-cli -p fastvideo-gpucheck`
  (CUDA arch sm_120 for RTX PRO 6000; confirm the workspace's arch env
  knob at integration).
- Runtime deps: ffmpeg/ffprobe (clip write + probe), python3 (metrics
  JSON), the weights cache mounted at `/weights`, output at `/out`.
- Verify entry: `scripts/gpu/regen2k-verify.sh` (this lane), env
  `WEIGHTS=/weights OUT=/out`.

## Remaining implementation (before the GPU run can pass)

Done host-side (2026-12-14, this branch): the draft-conditioning generate
entry in `H3Pipeline::generate_hooked` (draft decode/fit/pad to 124,
base-VAE encode at the fixed posterior seed, `RegenUpscaler::forward`,
initial mix, encoded silence, 3 forwards, base-VAE decode cut to 121
silent frames; recipe/draft pairing and dense-only refusals), the
1440-short-edge canvas caps for this recipe only, the serve task
(protocol `Task::Regen`, family tasks `["regen"]`, native
`draft_video_url` carrying the draft as the single video reference), and
the CLI flags (`fv-gpucheck h3 gen --draft-video`, `fastvideo generate
--draft-video`). Host tests cover geometry/sigma/mix/pad/fps, the
pairing refusals, a stub-draft decode/fit/pad, negotiate canvas/shape,
and native normalize. What remains is the GPU run below plus the
shared-file integration above; no GPU number exists yet.

## GKE verification plan (front-load one full case)

`scripts/gpu/regen2k-verify.sh`, well inside 2 h on one RTX PRO 6000
Spot (reference: ~450 s/run in h3-rs; budget load + draft + regen +
decode + oracle at < 30 min, leaving the rest for a second seed /
branch-vs-merge arm only if the first case passes):

1. First: one complete draft -> 2K case. Draft from `h3-plug-4step`
   (1344x768, 121 frames, fixed prompt/seed) or a staged draft file;
   regen to 2560x1440; timing + peak-memory capture per stage
   (load / draft encode / upscale / forwards / decode), `nvidia-smi`
   sampling.
2. ffprobe the output (2560x1440, 121 frames, 24 fps, silent), extract
   frames (first/middle/last + 1:1 crop), check for the 16-pixel grid
   artifact the fast decoder produced in h3-rs.
3. Oracle comparison vs h3-rs `regen-2k` on the same draft/prompt/seed:
   frame PSNR/LPIPS if the oracle clip is staged, else side-by-side
   frames. Note the known numeric differences: branch bf16 factors vs
   h3-rs merge, MXFP8 base vs its bf16.
4. `metrics.json` to `/out` incrementally (written after the first case,
   updated after each later arm): stage timings, peak GiB, ffprobe
   summary, oracle metrics or their absence.
5. Only then, if time remains: branch-vs-merge arm
   (`FASTVIDEO_H3_LORA_BRANCH=0`), second aspect (9:16 -> 1440x2560),
   2-step grid. Gold measurements (p50/min/max, denoise, decode, load,
   peak) fill `lab/gold/h3-regen-2k.toml` gaps from these runs.

## Exclusions / blockers (named)

- No GPU verification yet; host tests only. No completion claimed. The
  generate entry, serve task and CLI flags are wired host-side; the
  variant can be requested, it has not run on a GPU.
- Served steps fixed at the released 3; 2-step / explicit-start grids
  are host contract only (the verify script's twostep arm stays
  skipped). Draft-latent input is not wired (draft video only).
  Torch-RNG noise parity is not claimed.
- `vae_fast/` decoder not implemented; base-VAE decode only (~30 s at
  2K in the reference).
- Audio and keyframe/reference carry-over: none; silent output.
- Dense attention only at 2K (no VSA; labelled).
- Shared bookkeeping still integration's (not edited on this branch):
  catalog/variant counts (`variant_counts` fails 42 vs 41 until updated),
  families-gen, `EMBEDDED_GOLD`, tiers.md, verify-weights.sh, gold cell.
  The serve capabilities/param goldens could not run here:
  `crates/fastvideo-serve/tests/compat/serve.toml` is absent on the base
  commit, so both golden tests fail NotFound before comparing; regenerate
  them for the `regen` task / `draft_video_url` surface at integration.
- Branch residency ~5.8 GiB bf16 factors on top of the MXFP8 base;
  bf16 base + branch is expected to exceed 96 GiB (h3-rs merged peaked
  92.5/97.9 GB) — served profile is MXFP8.
