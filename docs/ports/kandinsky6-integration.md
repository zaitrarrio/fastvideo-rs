# Kandinsky 6 Lite pi-Flow — lane integration manifest

Lane 2 of the FastVideo cookbook parallel-ports program. Branch
`feat/kandinsky6-lite-piflow`, base main
`9564df5789a22d318f49d8135b86b81afc5ab81b`. This file lists every
shared-file change integration must make, the license/territory
record, exact weights to stage, and the GKE verification recipe.
Port spec: [kandinsky6.md](kandinsky6.md).

## What this lane added (own files)

- `crates/fastvideo-models/src/kandinsky6/{mod,config,piflow,plan,keys,checkpoint}.rs`
  — Lite distilled configs, faithful host pi-Flow scheduler, request
  plan/geometry/conditioning pack, generated transformer key/shape
  table (param total matches Hub metadata), checkpoint config
  validation + pinned file table.
- `crates/fastvideo-core/src/family/kandinsky6.rs` — family + variant
  `k6_lite_distill_5s` (T2VA/I2VA).
- `crates/fastvideo-cudarc/src/kandinsky6/{mod,pipeline,transformer,text,vae_encode,audio}.rs`
  — device slice: CrossDiT forward (dense attention, strict
  key-table diff at load), Qwen2.5-VL last-layer encode with the K6
  template/crop/padding + CLIP pooled reuse, HunyuanVideo VAE
  encoder for I2VA (decoder reused from kandinsky5), Diffusers-layout
  MMAudio VAE + BigVGAN decode wiring; `generate` runs the full
  pi-Flow loop and writes frame PNGs + `audio.wav`.
- `crates/fastvideo-models/src/kandinsky6/rope.rs` — 1-D/3-D RoPE
  cos/sin tables (audio freq scaling, video scale_factor division,
  explicit temporal positions for the I2VA tail).
- Additive touches outside the lane dirs:
  `crates/fastvideo-cudarc/src/mmaudio/vae.rs`
  `MmAudioVaeDecoder::load_diffusers` (Diffusers `vae.decoder.*`
  keys, pre-normalized weights, checkpoint mel stats; native loader
  unchanged), and `crates/fastvideo-core/src/family/kandinsky6.rs`
  now reports frame paths + wav in `Output` for mp4 muxing.
- `docs/ports/kandinsky6.md`, this manifest.
- `lab/cells/oracle-kandinsky6-lite-distill.toml` — honest pending
  gaps, no measured numbers. (The lane's gold file was removed before
  merge: goldcheck requires the variant to resolve against
  `families/*.toml`, and the served-catalog entry is integration
  step 2 below, gated on licensing. Restore the gold file with it.)
- `scripts/gpu/kandinsky6-verify.sh` — GKE job script (below).
- `scripts/gpu/kandinsky6-oracle.py` + `docs/ports/kandinsky6-oracle.md`
  — Diffusers oracle (injected identical latents/tail; first-step
  velocity + final latent + decoded frame/audio metrics, decode-
  isolation arms) and the softness/I2VA audit. Pipeline dump/inject
  hooks ride `FASTVIDEO_DUMP_DIR` / `FASTVIDEO_INJECT_DIR`.

## Minimal additive registry touches already made (compile-required)

These are in the lane branch; integration should keep them and
regenerate everything downstream once, for all lanes:

1. `crates/fastvideo-models/src/lib.rs`: `pub mod kandinsky6;`
2. `crates/fastvideo-cudarc/src/lib.rs`: `pub mod kandinsky6;`
3. `crates/fastvideo-core/src/family/mod.rs`: `pub mod kandinsky6;`,
   `&kandinsky6::Kandinsky6` in `FAMILIES` (after kandinsky5), test
   counts 21→22 families, 83→84 Hub ids.
4. `crates/fastvideo-models/src/techniques/registry.rs`:
   `"kandinsky6"` in `SMALL_FAMILIES` (after kandinsky5) and a
   `family_spec` arm `small_spec("kandinsky6", &[RT, F::TextEncoder])`.

## Shared-file changes for integration (NOT done in this lane)

1. **CLI/core goldens re-bless** (CHECKLIST step 1):
   `FV_GOLDEN_BLESS=1 cargo test -p fastvideo-cli -p fastvideo-core`,
   copy `$CARGO_TARGET_TMPDIR/b2-goldens/*` over `tests/golden/`;
   diff must be only the `kandinsky6` lines in
   `crates/fastvideo-cli/tests/golden/{list-models,models}.txt` and
   `crates/fastvideo-core/tests/golden/resolve.tsv`
   (`kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers  kandinsky6
   k6_lite_distill_5s  t2av  ltx_line=None`).
2. **Served catalog**: add `families/kandinsky6.toml` (variant
   `kandinsky6-lite-distill-5s`, tree `kandinsky6-lite-distill`,
   GPU/VRAM caps from the GKE run, license/territory fields from the
   section below), then regenerate catalog/variant counts,
   families-gen output, serve configs and control-plane projections.
   Do not serve before the license gate below is resolved.
3. **Gold/cells/tiers**: restore `lab/gold/kandinsky6-lite-distill-5s.toml`
   once the families entry exists for goldcheck to resolve against;
   regenerate
   `lab/cells/gold-kandinsky6-lite-distill-5s.toml` via
   `fv-lab gold cells --write`, update tier control counts,
   `EMBEDDED_GOLD`, and `docs/perf/tiers.md` from measured numbers
   only. The lane's `lab/cells/oracle-kandinsky6-lite-distill.toml`
   references gate/tree `kandinsky6-lite-distill`, which integration
   must add to the weights manifest + `scripts/gpu/verify-weights.sh`
   (coordinator-owned) with the sha256 table below.
4. **Weights publishing**: stage the bundle (below) to the GCS cache
   `gs://gia-os-509918-fastvideo-weights/weights/kandinsky6-lite-distill/`
   and, if serving, the R2 weight tree + the four
   `scripts/gpu/weights-{manifest,r2,revisions,sha256}.tsv` rows.
5. **gpucheck/oracle**: add the `kandinsky6` stage + oracle script
   wiring if the family graduates from research port (CHECKLIST
   step 3); the lane verify script covers the first GKE pass.
6. **Workload enum**: consider `WorkloadType::I2VA`; the lane maps
   image conditioning to the `I2V` tag meanwhile.
7. `docs/scope.md` row for the family.

## License / territory (verified 2026-12-14, primary sources; not legal advice)

The stack is **not** clean MIT end-to-end. Do not claim commercial
readiness.

| component | license | evidence |
|---|---|---|
| Kandinsky 6 code + DiT/checkpoints | MIT | `kandinskylab/kandinsky-6` LICENSE (MIT, © 2026 Kandinsky Lab); HF card `license: mit`; arXiv 2610.05608 "release the code, model checkpoints, and diffusers integration under the MIT license". Note: the Diffusers bundle itself ships no LICENSE file. |
| HunyuanVideo VAE (`vae/`) | **Tencent Hunyuan Community License** | Paper: "Both versions use the Hunyuan VAE"; license text (FastVideo/hunyuan LICENSE, HunyuanVideo release 2024-12-03): **does not apply in the EU, UK and South Korea** — Territory is worldwide excluding EU/UK/South Korea (US is in-territory); >100M MAU needs a separate Tencent license; no using outputs to improve other AI models; distribution needs the Notice file. Serving must geo-exclude EU/UK/Korea or swap the VAE. |
| Audio VAE + vocoder (`audio_vae/`, `vocoder/`) | **UNRESOLVED — treat as CC BY-NC 4.0** | See provenance finding below. |
| Qwen2.5-VL-7B-Instruct | Apache-2.0 | HF `Qwen/Qwen2.5-VL-7B-Instruct` card `license: apache-2.0`. |
| CLIP ViT-L/14 text | MIT | OpenAI CLIP MIT (model card / repo). |
| Diffusers integration code | Apache-2.0 | File headers in diffusers v0.43.0. |

### Audio VAE provenance finding (the commercial gate)

Question: is the bundled `audio_vae/` + `vocoder/` MMAudio's official
weights (CC BY-NC 4.0) or Kandinsky Lab's own MIT retrain?

Evidence gathered from primary sources:

- Paper (arXiv 2610.05608 §3): "Both versions use the Hunyuan VAE for
  video encoding and decoding and **the MMAudio autoencoder**, which
  supports a sampling rate of 44 kHz, for audio." No retraining of
  the audio autoencoder is described anywhere in the paper; the
  audio *stream* of the DiT is trained from scratch, the autoencoder
  is adopted.
- Official repo `kandinskylab/kandinsky-6` vendors MMAudio code
  (`kandinsky/core/components/mmaudio/ext/autoencoder`, BigVGAN v2)
  and calls it "TOD-VAE" in the ComfyUI loader; no statement that
  the VAE/vocoder weights were retrained.
- Official MMAudio weights are CC BY-NC 4.0 (`hkchengrex/MMAudio`
  card `license: cc-by-nc-4.0`; code MIT, checkpoints non-commercial).
- Sizes differ from the official files, which proves only
  re-packaging/conversion, not retraining: Kandinsky
  `audio_vae` safetensors 1,711,158,920 B (encoder+decoder, F32)
  vs official `ext_weights/v1-44.pth` 1,221,942,998 B; Kandinsky
  `vocoder` 488,692,656 B vs official `ext_weights/best_netG.pt`
  449,217,313 B. A tensor-level hash/value comparison has **not**
  been run (would need both downloads; GKE step, ~2.2 GB total).

Conclusion: **provenance is not verified as an MIT retrain; primary
sources point to adopted MMAudio components.** Until Kandinsky Lab
confirms retraining in writing (or a tensor comparison proves
different weights *and* a license basis is established), treat
`audio_vae/` + `vocoder/` as CC BY-NC 4.0: research/eval and
non-commercial use only, no commercial serving of the joint
audio-video stack. The catalog/gold license fields must carry:
`MIT (DiT) + Tencent Hunyuan (VAE, excl. EU/UK/Korea) + CC BY-NC
(audio VAE/vocoder, provenance unresolved)`.

## Weights to stage (exact)

Repo `kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers`,
revision `4c487e8b4aeeb9059e5a77905aa2ddb59ec28f81`, ungated.
Stage the whole bundle minus `assets/` (keep `assets/i2va_input.jpg`,
559,731 B, for the I2VA case) to
`gs://gia-os-509918-fastvideo-weights/weights/kandinsky6-lite-distill/`,
mounted at `/weights/kandinsky6-lite-distill` in the job.

| file | bytes | sha256 |
|---|---:|---|
| transformer/diffusion_pytorch_model.safetensors | 6,381,599,096 | b1b52668561d9138d93bb4da13c9999e615bf569be9f8cf65732d54652447f53 |
| vae/diffusion_pytorch_model.safetensors | 985,943,868 | 7c68a6295f9034a88225fbafb1f3258291a08d57a1fdb938233fa57b1b8f4883 |
| audio_vae/diffusion_pytorch_model.safetensors | 1,711,158,920 | dfccdf9d0d8d3de270a23b097400f21adb91f4ec683bdc26369cb65b08a5af87 |
| vocoder/diffusion_pytorch_model.safetensors | 488,692,656 | abf0536824bdce8dcf8ee10b815770111f4b5d05d0122e1bab4b5719324edca7 |
| text_encoder/model-00001-of-00005.safetensors | 3,900,233,256 | e97b877e47fde53a6c6e77aafb36e58e91ee9d95c4a3eeac6f1b5c0e6a1c986e |
| text_encoder/model-00002-of-00005.safetensors | 3,864,726,320 | a9a300a43b4724eee2abe7c18ceb26768d0ab011eb0cad19d9bfd2476a24d024 |
| text_encoder/model-00003-of-00005.safetensors | 3,864,726,424 | 111223d173e00bbee81cba1216fad28668df3476706b7fd26f4d5b50f8b3a507 |
| text_encoder/model-00004-of-00005.safetensors | 3,864,733,680 | ef47f634fa57d46ee134edcc09f34085a47da1e16c12a2abe0d67118be6d72ed |
| text_encoder/model-00005-of-00005.safetensors | 1,089,994,880 | 0c859795ad3a627a9b95bcb762e059d5b768a4a36fdd4affeff269d93fdecc67 |
| text_encoder_2/model.safetensors | 492,263,008 | 5f02387099a844470dcf7e621cb0af6106bb7ce428666e3bdffbd80b777b458a |

Weight files total 26,644,072,108 B; DiT-only 6.4 GB, Qwen ~16.6 GB.
Plus the small JSON configs/tokenizers from the same revision
(model_index, per-component config.json, tokenizer files). For the
provenance tensor comparison only: `hkchengrex/MMAudio`
`ext_weights/v1-44.pth` (1,221,942,998 B, sha256
ab6cc15dc31947675f75c950c41f4dcfd0d6d1817555ac871f809ec388e4651a) and
`ext_weights/best_netG.pt` (449,217,313 B, sha256
970ca75ee4d5ce583e9396a4534acb14971ea2b4f1c22e038f476680c868a789) —
CC BY-NC, comparison/research use only.

## GKE verification recipe

- **Image**: CUDA devel base matching the repo's cuda pins
  (`scripts/gpu/cuda-13.pins`), e.g. `nvidia/cuda:13.x-devel-ubuntu24.04`
  with Rust stable, Python 3.12 + `torch` (CUDA), `diffusers>=0.43`
  (Kandinsky6 + PiflowScheduler), `transformers`, `huggingface_hub`,
  `ffmpeg` (ffprobe), `google-cloud-cli` for the GCS sync. The
  `cuda-cudarc` build dlopens CUDA libs at runtime (link-dynamic), so
  the runtime image must carry them.
- **Build**: `cargo build --release -p fastvideo-cli --features cuda-cudarc`
  (in-image or `SKIP_BUILD=1` with `FV_BIN` prebuilt).
- **Job**: cluster `fastvideo-cookbook` (gia-os-509918/us-central1-b),
  1x RTX PRO 6000 Spot, serial across lanes (LEAN envelope: $100 cap,
  72h TTL to 2026-12-17 20:52 CST, <=40 GPU-hours total; this lane
  <=2h), `/weights` from the GCS cache, `/out` artifact dir,
  run `scripts/gpu/kandinsky6-verify.sh`. Cases: env/build smoke,
  weights sha256, host tests, Diffusers oracle T2VA, ours T2VA,
  ours I2VA, ffprobe/frames/audio-sync checks; `metrics.json`
  updated per case, incremental outputs, ~well inside 2h.
- **Expected today**: the device slice is landed (host-compiled,
  tiny-config tests), so cases 00–06 are all expected to run;
  04/05 have never run on GPU — first-run failures there are the
  honest state, recorded in metrics, not masked.

## Remaining for GPU verification (exact)

Device slice landed host-side; all of the following still need the
serial GPU slot. Stage the exact file table above (26,644,072,108 B
of weights + configs/tokenizers + `assets/i2va_input.jpg`) to
`gs://gia-os-509918-fastvideo-weights/weights/kandinsky6-lite-distill/`.

1. Key diff vs `expected_transformer_tensors` on the real header
   (the loader now enforces it and names the first differences),
   plus Qwen/CLIP/VAE/audio key layouts on the real bundle.
2. T2VA + I2VA real-weight generation at 480x864x121, 10 steps,
   guidance 1.0; ffprobe (121 frames, 24 fps, 44.1 kHz audio),
   viewed frames, audio-sync (stream duration delta ≤ 1 frame).
3. Oracle parity vs Diffusers per docs/ports/kandinsky6-oracle.md
   (injected latents/tail, gated velocity/final-latent/frame
   metrics; the verify image has no torch, so the oracle job
   installs its Python stack in-job).
4. Gold measurements: load/denoise/decode timings, peak VRAM,
   p50 latency on RTX PRO 6000; fill gold gaps from those runs only.
5. Audio VAE provenance tensor comparison (above) + license decision
   before any serving. Until then `audio_vae/` + `vocoder/` are
   treated as CC BY-NC 4.0 and no commercial claim is made.
