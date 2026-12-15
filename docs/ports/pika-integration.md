# Pika H3 Flex — lane manifest (integration handoff)

Lane 1 of the FastVideo cookbook parallel-ports program
(`feat/pika-h3-flex`, base main `9564df5`). This file lists what the
lane landed, the exact shared-file changes the coordinator must apply
at integration, the licence/territory record, and the GKE GPU
verification checklist. Per the shared-file rule the lane did **not**
edit catalog/variant counts, generated family configs, tier control
counts, `EMBEDDED_GOLD`, `docs/perf/tiers.md`, or
`scripts/gpu/verify-weights.sh`.

## Landed in this lane

- `crates/fastvideo-models/src/h3/pika.rs` (new): tasks
  T2VA/I2VA/L2VA/FL2VA/Ref2VA → trunk/adapter mapping, adapter specs
  (rank/alpha 128, 312 pairs, sizes, SHA-256, release ids, numerics
  policy), knots, 480p/768p bucket geometry (11 aspects), duration →
  frames (5/10/15 s → 124/243/362), request validation, adapter path
  resolution. Registered in `h3/mod.rs` (additive).
- `crates/fastvideo-models/src/h3/config.rs`: `pika_h3_flex()` contract
  (6 forwards, DMD rungs = knots 1000/750/500/250/100/40, shifts
  12/3, dense, `fresh_noise` re-noise transition reused from the Plug
  student) + recipe names `pika-h3-flex` / `pika-h3-flex-ref2va`
  (+ `pika-flex` aliases) in `named()`, with a contract test.
- `crates/fastvideo-cudarc/src/h3/pipeline.rs` + `pipeline/load.rs`:
  `H3AdapterPlan::Pika(trunk)`; recipe/trunk mismatch refused; adapter
  opened through the existing LoRA fuse and run as an unmerged branch
  by default (`FASTVIDEO_H3_LORA_BRANCH` overrides, merge on `0`);
  pair count/rank validated (312 @ 128); pre-quantized DiT tree
  excluded for these recipes (as Plug).
- `crates/fastvideo-models/src/techniques/settings/table.rs`:
  `FASTVIDEO_PIKA_ROOT` row; branch-default text updated.
- `profiles/h3/pika_h3_flex_dense.toml`,
  `profiles/h3/pika_h3_flex_ref2va_dense.toml` + builtin registry
  entries (additive).
- `families/h3.toml`: variants `pika-h3-flex` and
  `pika-h3-flex-ref2va` (untiered, dense, steps 6, frames 124–362,
  trees below). This is the lane's served-variant definition; the
  generated projections of it are integration-owned (next section).
- `lab/gold/pika-h3-flex.toml`, `lab/gold/pika-h3-flex-ref2va.toml`:
  gold files with **all latency/quality/cost numbers as honest gaps**
  (no copied numbers; h3-rs timings explicitly not copied).
- `lab/cells/gold-pika-h3-flex.toml`,
  `lab/cells/gold-pika-h3-flex-ref2va.toml`: hand-written to the
  generated format (regenerate at integration to confirm byte
  equality).
- `docs/ports/pika-h3-flex.md`: port page. This manifest.

Semantics provenance: h3-rs `pika-flex` (`variant.rs`,
`schedule::PIKA_KNOTS`/`StepRule::Renoise`, `packing::pika`) read via
GitHub API 2026-12-14; release manifests/README and safetensors
headers from `Pika-Labs/Pika-H3-Flex` (adapter layout verified, no
weights downloaded; total lane download well under 2 GiB).

## Shared-file changes for the coordinator (exact)

1. **Variant/gold counts 41 → 43**: `crates/fastvideo-engine-service/tests/families.rs`
   `variant_counts` (`assert_eq!(total, 41)`), `crates/fastvideo-lab/tests/gold_tier.rs`
   (`plan.arms.len() == 41`), and any other 41-count assertions the
   integration wave touches for all lanes.
2. **Catalog**: `control/src/cluster/catalog.json` entries for
   `pika-h3-flex`, `pika-flex` (alias), `pika-h3-flex-ref2va`,
   `pika-flex-ref2va` (alias), following the `h3-plug-4step`/`h3-plug`
   pattern; `control/test/unit/catalog.test.ts` serve list.
3. **Generated family configs**: regenerate `control/src/families-gen.ts`
   (and any `configs/serve` projections) from `families/h3.toml` so
   both variants, their recipe names (`pika-h3-flex-6step-dense`,
   `pika-h3-flex-ref2va-6step-dense`), profiles and trees appear.
4. **Gold registration**: add both gold files to `EMBEDDED_GOLD` in
   `crates/fastvideo-serve/src/gold.rs` (41 → 43 entries); add
   `gold-pika-h3-flex` and `gold-pika-h3-flex-ref2va` to the gold tier
   cell list (lab tiers file) in gold-file order; regenerate gold
   cells (`fv-lab gold cells --write`) and the gold dry-run fixture;
   update `docs/perf/tiers.md` rows (pending/gap state, no numbers).
5. **verify-weights**: add `pika-h3-flex` and `pika-h3-flex-ref2va`
   to `FV_VARIANT_IDS` in `scripts/gpu/verify-weights.sh` with their
   tree checks (below), or `gold_tier.rs` fails.
6. **Weight trees / manifest / R2**: publish tree `pika-h3-flex` with
   `fl2va/adapter.safetensors` + `fl2va/manifest.json` and
   `ref2va/adapter.safetensors` + `ref2va/manifest.json` from
   `Pika-Labs/Pika-H3-Flex` (each adapter 2,767,274,120 bytes; SHA-256
   fl2va `8ed6115d647ab11c1b38d04e63c4c6e1594128ae312f7b5635cd50563b7b9327`,
   ref2va `eef684ba1258f0cdbbbda6128188ad2688417f2eb17ff875375e74a32b6d61b5`);
   add to `weights-manifest.tsv` and R2 publication; until published,
   the trees are PENDING_R2 in `gold_tier.rs` terms (2 readers, one
   per variant) — coordinator decides list vs publish-first. Base
   trees `h3-base` / `h3-ref2va` already exist; do **not** publish the
   release repo's duplicated base components (about 210 GB) — only the
   two adapter directories (about 5.16 GiB total).
7. **Tier decision**: both variants are untiered; coordinator assigns
   tiers (or leaves untiered like Plug) and updates any tier-binding
   tests.
8. **Serving-edge bucket enforcement** (follow-up, not done): engine
   caps admit generic H3 canvases; snap/refuse off-bucket requests for
   these variants using `pika::resolve_canvas` / `check_request`, and
   enforce the 124-frame floor at the API edge (caps already carry
   min 124).

## Licence / territory (must be recorded at integration)

Pika H3 Flex inherits the **MiniMax H3 Community License** (adapters
are Model Derivatives of MiniMax H3, distributed by Mellis, Inc.).
Territory **excludes the US, EU, UK and South Korea** — use there
needs separate MiniMax authorization. Royalty-free commercial use
in-territory up to $20M/year revenue; commercial UI must prominently
display "MiniMax H3"; outputs/weights may not be used to improve
another AI model; hosted generation requires safeguards and a
violation-report mechanism. Same terms as existing H3 paths. The
licence + territory must be recorded in the variant catalog and gold
cells at integration (gold files already carry the note). **No
commercial-readiness claim is made by this lane.**

## Memory plan (RTX PRO 6000 96 GB)

BF16-resident upstream about 129 GiB (GB200) will not fit. Served
path: MXFP8 base DiT quantized alone + bf16 branch factors (about
1.29 GiB), streamed/offloaded text encoder, lazy offload; NVFP4
decoder/text-encoder optional on Blackwell if residency binds. Peak
is unmeasured (gold gap).

## GKE GPU verification checklist (exactly what remains)

Weights to fetch (into the GCS/R2 weight cache, verify SHA-256):
`fl2va/adapter.safetensors` (2,767,274,120 B) and
`ref2va/adapter.safetensors` (2,767,274,120 B) plus both
`manifest.json`; existing `h3-base` and `h3-ref2va` trees. No other
Pika repo files.

1. CUDA compile of the branch on the GKE CPU/GPU job; host tests green.
2. Load both variants on RTX PRO 6000: log shows
   `h3 pika-h3-flex fl2va/ref2va: fuse 312 pairs rank=128 alpha=128`,
   `h3 lora mode: branch`, contract 6 forwards shifts 12/3
   `fresh_noise=true`; record load time and peak GiB.
3. Generation matrix (real weights, ffprobe + viewed frames + audio
   check on every clip: 24 fps, frame count, 32 kHz stereo AAC,
   duration):
   - T2VA 768p 16:9 5 s (1344x768x124), 480p 16:9 5 s (832x480x124),
     768p 9:16 10 s (768x1344x243), 480p 1:1 15 s (480x480x362).
   - I2VA, L2VA, FL2VA at 768p 16:9 5 s with endpoint frames;
     verify first/last frame adherence visually.
   - Ref2VA 768p 16:9 5 s with image references; one run with a video
     reference and one with an audio reference; verify identity/audio
     adherence. Ref limits: 9/3/3, 12 total.
   - One 21:9 bucket run (area-capped canvas) per tier.
4. Oracle comparison: same prompt/seed/canvas against (a) h3-rs
   `pika-flex` on the same GPU class and (b) if feasible the release
   Diffusers example; report PSNR/LPIPS or state why not. Note the
   conditioning numerics difference (bf16 FL2VA / fp32 Ref2VA) when
   interpreting deltas. Branch vs merge (`FASTVIDEO_H3_LORA_BRANCH=0`)
   sanity clip.
5. Gold runs: `fv-lab run gold` for both variants at 1344x768x124;
   fill latency/peak/cost from the run record only.
6. Negative checks: recipe/trunk mismatch refused; off-bucket canvas
   and <124-frame requests behave as decided in item 8 above;
   missing adapter error names the fetch source.

## Exclusions / blockers (explicit)

- No GPU verification yet (budget approval pending): no generation,
  oracle, latency, peak-memory or quality number exists for this path.
- Bucket snapping at the serving edge not wired (item 8).
- `numerics_policy` recorded, not branched on; if the oracle shows a
  Ref2VA conditioning-precision delta, that is follow-up work.
- ComfyUI BF16 LoRA files (`comfy/loras/`, 1,956,172,176 B each) not
  used; the FP32 PEFT adapters are the canonical layout.
- Hosted Pika API extensions (1080p/2K/4K draft-to-video, audio stems,
  prompt rewriter) out of scope: local open-weight inference only.
- NVFP4 path noted, not implemented for this variant.

## GKE job image recipe (build immediately at integration)

- Base: the repo's existing gpucheck runtime image
  (`docker/gpucheck.Dockerfile`, target `runtime`): Ubuntu 22.04 +
  pinned CUDA 13.4 libraries (`scripts/gpu/cuda-13.pins`) + CUPTI +
  ssh/rsync/curl/hf-fm + `fv-gpucheck` built `--features cuda,cudnn-ref`.
  No new system deps for this lane; `ffmpeg`/`ffprobe`, `python3`,
  `curl`, `sha256sum` are required by the verify script (present in
  the runtime image; verify at image build).
- Build: build the lane commit with the standard path
  (`scripts/gpu/docker.sh`, or CI `gpucheck-runtime-image.yml`) so
  `fv-gpucheck` and `fastvideo` (CLI, `--features cuda`) carry the
  Pika recipe; no lane-specific build flags.
- Job command: `bash scripts/gpu/pika-verify.sh` with
  `WEIGHTS=/weights` (GCS cache `gs://gia-os-509918-fastvideo-weights/weights/`
  mounted), `OUT=/out`. Smoke case first, incremental
  `/out/metrics.json` after every case; designed well inside 2 h on
  one RTX PRO 6000. Optional oracle: stage an h3-rs binary and set
  `H3RS_BIN`/`H3RS_WEIGHTS`.

## Weights to stage (exact)

Into `gs://gia-os-509918-fastvideo-weights/weights/`:

| tree | source | files | size |
|---|---|---|---|
| `h3-base` | existing tree (`MiniMaxAI/MiniMax-H3`) | as published | existing |
| `h3-ref2va` | existing tree | as published | existing |
| `pika-h3-flex/fl2va` | `Pika-Labs/Pika-H3-Flex` | `adapter.safetensors`, `manifest.json` | 2,767,274,120 B + 1,034 B |
| `pika-h3-flex/ref2va` | `Pika-Labs/Pika-H3-Flex` | `adapter.safetensors`, `manifest.json` | 2,767,274,120 B + 1,040 B |

Adapter SHA-256 in the shared-file section above. Do not stage the
release repo's duplicated base components (about 210 GB) or the
ComfyUI LoRAs. The verify script fetches the adapters from HF itself
if the cache lacks them, so staging is an optimisation, not a blocker.
