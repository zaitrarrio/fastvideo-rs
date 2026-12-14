# MuseTalk

FastVideo family `musetalk`: MuseTalk v1.5 (TMElyralab/MuseTalk,
`c7513c27`), audio-driven lip-sync — a speech wav plus a finished clip
in, the same clip with the mouth region re-rendered to the speech and
the speech muxed in out. It runs as an opt-in dub stage after the
video-only Wan family (`--lipsync <speech.wav>`), mirroring the MMAudio
sidecar in the inverse direction, and standalone through the core
family / `fv-gpucheck musetalk dub`.

It is **not a served variant**: no `families/*.toml` row, no
`lab/gold/*.toml`, no `EMBEDDED_GOLD` entry — the same shape as
MMAudio. Promotion to a served variant is a separate project (dub is
not t2v; the serving caps schema does not fit it today).

## Pipeline

One UNet step per output frame, no scheduler, no CFG. Per frame:

```text
speech 16 kHz mono -> log-mel [80, 3000] per 30 s segment
  -> Whisper-tiny encoder, all 5 hidden layers stacked [T, 5, 384] at 50 Hz
  -> per-frame window [50, 384] (+ sinusoidal PE)     (audio cross-attn context)
frame -> face crop box (caller-supplied in v1, below) -> crop resized 256x256
  -> SD-VAE encode masked (lower half = -1) [4, 32, 32]
     ++ SD-VAE encode full crop            [4, 32, 32]
  = UNet input [8, 32, 32], t = 0, context [50, 384]
  -> predicted clean latent [4, 32, 32]  (ONE step)
  -> SD-VAE decode [3, 256, 256] -> resize to box
  -> BiSeNet jaw-mask blend into the original frame
```

| Piece | Weights (`safetensors/`) | Notes |
|---|---|---|
| Whisper-tiny encoder | `whisper` | encoder only (decoder stripped at fetch); 4 layers, d 384, 6 heads; mel 80 bins, n_fft 400, hop 160; hidden stack is embedding output + 4 layers |
| SD-VAE-ft-mse | `vae` | AutoencoderKL encode **and** decode; latent 4, scale 0.18215, block_out [128, 256, 512, 512] |
| UNet | `unet` | diffusers `UNet2DConditionModel`, in 8 / out 4, cross-attention dim 384, block_out [320, 640, 1280, 1280], 16 transformer blocks, ~850M params |
| BiSeNet face parsing | `bisenet` | ResNet18 context path, 19 CelebAMask-HQ classes at 512x512; jaw mask for the blend |

Audio windowing (`get_whisper_chunk`): output frames =
`floor(duration_s * fps)`; each frame takes 10 whisper positions
(a +-2-video-frame window at 25 fps, `audio_padding_length_left/right
2`), rearranged time-major-then-hidden-layer to `[50, 384]`, plus
sinusoidal positional encoding. Zero-padded edge tokens still receive
PE. Source frames ping-pong cycle (`frames + frames[::-1]`) when the
clip is shorter than the audio. Upstream trains at 25 fps and does not
resample for you; the sidecar passes the Wan clip's fps through, so a
16 fps Wan clip gets window stride `50/16` — sync under fps mismatch
is a measured gate (lipsync proxy lag), not an assumption.

Deliberate deviations from upstream inference:

- **VAE latent mode, not sample.** Upstream's inference wrapper calls
  `.sample()` (stochastic); the port uses the posterior mean for
  determinism and parity fixtures.
- **No-face policy is the caller's.** Upstream drops no-face frames
  from the latent list but keeps them in the coord list, misaligning
  everything after; the port takes explicit boxes and never guesses.
- **fp16 weights.** Upstream default inference is fp32
  (`--use_float16` is opt-in); the oracle ran fp16 and the converted
  tree stores fp16. Parity tolerances are set against the fp16 oracle
  first; an fp32 tree is a fetch-time variant, not a code change.

### Face boxes

Upstream derives the crop box from DWPose 68 face landmarks (jaw
extent, chin, nose-bridge mirror for the top, `extra_margin +10` below
the chin in v1.5), gated by an S3FD detection. **v1 ports neither
detector.** The caller supplies FINAL crop boxes
(`x1,y1,x2,y2`, one static box or a per-frame file): landmark extent
with the v1.5 `extra_margin +10` already included in `y2`, exactly as
upstream's saved coords / the oracle fixtures record them (frame0
`[221,276,464,524]`). The port never adds the margin itself — adding
it twice would shift the crop. Boxes come via
`FASTVIDEO_MUSETALK_BBOX` / `--bbox`; without them the dub refuses,
loudly, rather than guessing a crop. Avatar preparation can run
upstream DWPose once offline and cache coords, exactly like upstream
realtime mode.

This is the v1 quality gap, stated plainly: raw video with no prepared
boxes cannot be dubbed yet. The deferred options, in preference
order: YuNet (MIT, tiny) plus a calibrated 5-point-to-landmark-extent
mapping and temporal smoothing — an estimate, not upstream parity,
weakest on profile/occluded/small faces; then a DWPose RTMPose-l port
(Apache-2.0) as the parity milestone. SCRFD/RetinaFace weights are
non-commercial-research only and are rejected for a shippable sidecar.
Bbox accuracy matters: upstream warns the face-region center
"significantly" affects results, and v1's `bbox_shift` of +-9 px
visibly changes mouth openness.

## Weights

`scripts/gpu/fetch-musetalk.sh` (CPU pod, REST API only) runs
`scripts/gpu/fetch-musetalk.py` onto the pod's **local disk** under
`weights/musetalk-v15/`:

- `upstream/`: the original checkpoints at pinned revisions, each
  size- and sha256-checked (table below). DWPose and S3FD are excluded
  in v1 (no detector); `resnet18-5c106cde.pth` is kept for oracle
  fidelity only and not converted.
- `safetensors/{unet,vae,whisper,bisenet}.safetensors`: upstream keys
  verbatim, float tensors cast to fp16, Whisper stripped to
  `encoder.*` keys, round-trip equality checked. Converted footprint
  is about 1.94 GB (UNet ~1.70 GB dominates).
- `MANIFEST.json` (sources, hashes, converted summary) and a
  `.complete` marker, written last.

The fetch is add-only. It stops if the tree already has files, and
`FETCH_ADD_ONLY=0` re-fetches in place. **No volume or R2 upload
happens yet**: publishing the tree needs owner approval (pending
2026-12-13), so the fetched tree dies with the pod and the lab tier
cannot run until the tree lands on a volume. After approval the same
script runs with `MUSETALK_ROOT` on the volume, then
`verify-weights.sh musetalk-v15` is the gate and the R2 publish +
`weights-r2.tsv` row follow the usual route.

| File (`upstream/…`) | Bytes | sha256 | Source (pinned revision) |
|---|---:|---|---|
| `musetalkV15/unet.pth` | 3,400,074,924 | `7ebf6c98c181e20838e4c0054e96e944ac60d5d692cc01db42839fe11b787007` | `TMElyralab/MuseTalk` @ `b32b9e5e` |
| `musetalkV15/musetalk.json` | 748 | `5b6923aee04d71692e0e9846c471e0a4ea07a4f686d39545e472bd4ba17e1b47` | `TMElyralab/MuseTalk` @ `b32b9e5e` |
| `sd-vae/diffusion_pytorch_model.bin` | 334,707,217 | `1b4889b6b1d4ce7ae320a02dedaeff1780ad77d415ea0d744b476155c6377ddc` | `stabilityai/sd-vae-ft-mse` @ `31f26fde` |
| `sd-vae/config.json` | 547 | `92d3dfb746fca211a2c9e019e285f8597412211728dce3c5bcf4eda0f2d62e7e` | `stabilityai/sd-vae-ft-mse` @ `31f26fde` |
| `whisper/pytorch_model.bin` | 151,095,027 | `9607f98a2b22d9e229ae43c52ecea79dcede9e0c5cfae67e8da6eda86d8aac1d` | `openai/whisper-tiny` @ `169d4a43` |
| `whisper/config.json` | 1,983 | `ffdccec4f3211f4c63310f2b7098f309fe70f3952cedc5e4d11e43f5b2379b98` | `openai/whisper-tiny` @ `169d4a43` |
| `whisper/preprocessor_config.json` | 184,990 | `9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666` | `openai/whisper-tiny` @ `169d4a43` |
| `face-parse-bisent/79999_iter.pth` | 53,289,463 | `468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567` | HF mirror `ManyOtherFunctions/face-parse-bisent` @ `0073b233` (hash = upstream's Google Drive original) |
| `face-parse-bisent/resnet18-5c106cde.pth` | 46,827,520 | `5c106cde386e87d4033832f2996f5493238eda96ccf559d1d62760c4de0613f8` | download.pytorch.org (oracle only) |

Licences: MuseTalk code and v1.5 weights MIT — **with a caveat**:
upstream's NOTICE/README say the model was trained on HDTF plus a
private dataset and to communicate with the HDTF owner about
commercialization; that dataset-rights caveat survives the MIT grant
and needs owner/legal eyes before a commercial ship. SD-VAE-ft-mse
MIT; Whisper MIT code / Apache-2.0 weights card; BiSeNet
face-parsing MIT (the HF mirror's card says WTFPL — inconsistent; the
fetch relies on the hash matching upstream's Drive original and keeps
attribution). No non-commercial component, unlike MMAudio's CC-BY-NC.

The host preset (`fastvideo_models::musetalk::MuseTalkPreset::V15`)
carries dims/defaults, the audio-window math and the bbox parser; the
device pipeline does not consume it yet (dims are constants in
`fastvideo_cudarc::musetalk`, verified against the preset by review,
not by construction) — wiring it through is a follow-up.

## Running it

- Wan sidecar: `--lipsync <speech.wav>` (CLI and `fv-gpucheck wan
  gen`), or `FASTVIDEO_WAN_LIPSYNC=<speech.wav>`, plus
  `FASTVIDEO_MUSETALK_BBOX`. After the video mp4 is finished and
  before the PNG frames are written, the clip is dubbed in place
  (video re-encoded, speech muxed as AAC). PNG frames are the
  original undubbed frames. `benchmark.json` gains the `lipsync`
  video / dub / end-to-end split and the dub real-time factor.
  `--lipsync` and `--audio mmaudio` together are refused in v1: both
  fight over the audio track (MMAudio's mux would discard the speech).
  Mixing speech + generated ambience is a named follow-up.
- `fv-gpucheck musetalk dub --weights <root> --video clip.mp4 --audio
  speech.wav --bbox x1,y1,x2,y2 [--fps 25] [--runs N] --out <dir>`
  times N dubs standalone. It writes `dubbed.mp4` and
  `musetalk.json`.
- Standalone family: `--model TMElyralab/MuseTalk --image clip.mp4
  --lipsync speech.wav` with `FASTVIDEO_MUSETALK_BBOX` set.

| Env | Effect |
|---|---|
| `FASTVIDEO_WAN_LIPSYNC` | speech wav path; turns the Wan dub stage on (same as `--lipsync`) |
| `FASTVIDEO_MUSETALK_BBOX` | face crop box(es): `x1,y1,x2,y2` or a per-frame box file (required in v1) |
| `FASTVIDEO_MUSETALK_WEIGHTS`, `MUSETALK_MODEL_PATH` | weight root (default `$FV_WEIGHTS/musetalk-v15`, then `/workspace/weights/musetalk-v15`) |

A sidecar failure fails the generation (mirroring MMAudio), even
though the silent mp4 already exists. No mp4 (no ffmpeg / `mp4=false`
/ fps 0) skips the dub, as it skips MMAudio.

## Oracle

`scripts/gpu/musetalk_oracle.py` runs upstream MuseTalk v1.5 on a pod
(timed inference through `scripts.inference`, the full
DWPose+S3FD+BiSeNet path) and dumps stage fixtures (`mt_*`, the
`docs/oracle.md` format): mel, whisper chunk 0, PE output, bbox coords,
VAE latent, UNet pred latent, recon crop. Stage dump/inject hooks are **not implemented** in the Rust port
yet — parity is final-frame comparison plus the host reference tests
until they land. `scripts/gpu/musetalk_tiny_reference.py` writes the seeded
random-weight host fixtures for `reference_tests.rs`
(`FV_MUSETALK_FIXTURES`). `scripts/gpu/lipsync_proxy.py` is the sync
acceptance metric (pooled multi-clip; a single clip proves nothing,
below).

Environment traps, all hit by the 2026-12-13 oracle run:
`PYTHONPATH` must include `<checkout>/musetalk/utils` (top-level
`from face_detection import ...`); numpy 1.26.4 +
opencv-python-headless 4.9 (numpy 2.x / opencv 5.x break mmpose);
`face_detection` auto-downloads `s3fd-619a316812.pth` (~85.7 MB) to
the torch hub cache; upstream inference swallows per-task exceptions
and exits 0, so check the output file, not the return code.

## Results

### Upstream oracle (2026-12-13)

Upstream v1.5, fp16, batch 8, on an RTX 2000 Ada (RunPod SECURE
EU-RO-1, $0.24/hr; pod deleted after, ~$0.064 spend). Input: upstream
example `yongen.mp4` (704x1216, 25 fps, 268 frames, anime-style,
mouth mostly closed) + `eng.wav` trimmed to 10.0 s.

- **Wall 159.85 s for 252 output frames, including model load.**
  Per stage: landmark/bbox extraction (DWPose+S3FD per frame) 50 s /
  268 frames (5.3 fps, dominant — and the stage v1 does not port);
  VAE encode 3 s / 268; UNet + VAE decode 15 s / 32 batches of 8
  (16.8 fps); face-parse blending 26 s / 252 (9.7 fps); remainder
  load, whisper, ffmpeg mux.
- **Peak VRAM 7,302 MiB** sampled (fixtures process peak allocated
  6,845 MB) — above upstream's ~4 GB figure, which likely excludes
  DWPose/face-parse/whisper co-resident.
- Output: 704x1216, 25 fps, 252 frames, 10.112 s, audio muxed; mouth
  visibly articulates where the input stays closed.
- Lipsync proxy on this single clip is **not a clean win** and is not
  sync proof either way: input control best lag -2 f, r_best 0.233,
  r_lag0 0.087, confidence 0.095, speech contrast 0.278; MuseTalk
  output best lag +5 f (outside the +-2 f in-sync band), r_best 0.152,
  r_lag0 0.135, confidence 0.031, contrast 0.343. r at lag 0 and
  contrast improve; best-lag correlation does not. One 10 s
  anime-style clip with a Haar box on a stylised face — pooled
  multi-clip on real faces is the gate.

### Parity against upstream

No Rust-side parity number exists yet, and none is claimed. The
2026-12-14 pod run (RTX PRO 4500 Blackwell, sm_120) proved the
compile/fetch/load path up to three checkpoint-key corrections, each
found by a loud missing-key error and fixed in this PR: Whisper's HF
checkpoint keys are `model.encoder.*` (fetch strips `model.`, drops
the decoder), the SD-VAE mid-block attention keys are the old
diffusers `query`/`key`/`value`/`proj_attn` naming (not
`to_q`/`to_out.0`), and the UNet attention `to_q`/`to_k`/`to_v` are
bias-free (`bias=false` in `musetalk.json`; only `to_out.0` is
biased). The pod was gone before the rebuilt binary could dub, and
RunPod then refused a replacement pod (402, account balance too
low), so the end-to-end dub, frame PSNR against the oracle, and the
lipsync proxy for our output are still unmeasured. The plan remains:
stage-wise gates against the oracle dump (fp16 first), then
end-to-end frame diffs and the pooled lipsync proxy. Stage
dump/inject hooks are not implemented, so the first parity evidence
will be final-frame PSNR plus the host reference tests.

| Stage | Tensor | Suggested tol (fp16 oracle) |
|---|---|---|
| mel | log-mel per segment `[1, 80, 3000]` | max_abs <= 1e-3 |
| whisper | hidden stack trimmed `[T, 5, 384]` | cos >= 0.999 |
| audio window | prompts pre/post PE `[T, 50, 384]` | exact indexing |
| crop | resized crop `[256, 256, 3]` u8 | <= 1 LSB |
| vae enc | masked/ref latents (mode) `[1, 8, 32, 32]` | max_abs <= 1e-2 |
| unet out | pred latent `[B, 4, 32, 32]` | cos >= 0.999 |
| vae dec | recon 256x256 u8 | PSNR >= 35 dB |
| bisenet | argmax mask `[512, 512]` | agree >= 99% |
| blend | final frame u8 | PSNR >= 35 dB |

Also: batch invariance (B=1 vs 8), mode-vs-sample delta quantified,
bbox perturbation sensitivity (+-2/5/10 px), fps 25 fixed vs Wan 16,
edge audio windows, the 30 s segment boundary.

### Timing (our port)

No dub timing or VRAM number for our port yet (blocker above). What
the 2026-12-14 pod did measure: `cargo build --release -p
fastvideo-gpucheck --features cuda,cudnn-ref` on the branch in
4m51s; the pod-local fetch downloaded all nine pinned files with
sha256 OK and converted unet (686 tensors, 1,699,979,016 B), vae
(248, 167,335,318 B), whisper (67 encoder tensors, 100 decoder
tensors dropped, 16,423,704 B) and bisenet (191, 26,644,904 B),
round-trip checked; `verify-weights.sh musetalk-v15` passed. The
loud-error gates passed on the GPU binary: dub without `--bbox`
refuses (no detector in v1), and `wan gen --audio mmaudio --lipsync`
is refused as mutually exclusive before any weights load. The lab
tier `musetalk` (`lab/cells/musetalk-sidecar.toml`:
`wan13-lipsync`, `ours-dub`) is the measurement vehicle once the
weights tree is on a volume; it cannot run before the owner
approves publishing the tree.

## Limitations

- 256x256 face-region resolution cap (upstream suggests GFPGAN
  super-resolution); identity detail loss (mustache, lip shape/color);
  single-frame generation jitter (no temporal model).
- Frontal-ish single face assumed; only one face is animated;
  profile views break the landmark-extent box and jaw mask; occlusion
  over the mouth is inpainted over, not preserved.
- No detector in v1 (above): boxes are caller-supplied, and a wrong
  box dubs the wrong region without erroring.
- Audio: any language (whisper-tiny features); sync degrades with
  noise/music/multi-speaker; silence gives a near-closed mouth.
  Output length is audio-driven; fps != 25 shifts the window stride.
- Resident memory: Wan DiT + MuseTalk pipelines co-resident via
  `shared()`; the benchmark peak MiB is the evidence, and smaller
  cards may need load-after-unload. Minimum VRAM is unmeasured.

## Unverified

- Device correctness end to end: CI and the pod prove compile, host
  tests, fetch/convert/verify and the loud-error gates, but no dub
  has completed — parity, dub timing, RTF and peak VRAM for the port
  are unmeasured (pod lost, RunPod balance 402 on replacement,
  2026-12-14). The Wan `--lipsync` sidecar path is likewise
  unverified end to end (hook, exclusivity and preload compile; no
  FastWan weights were on the pod and none may be uploaded).
- diffusers 0.30.2 attention-head default (8 heads at every level)
  and VAE `force_upcast` behaviour under fp16 — confirm on the pod;
  they move parity tolerances.
- Converted safetensors sha256 rows for `weights-sha256.tsv`: the
  first fetch's `MANIFEST.json` was on the lost pod; re-fetch and
  record them before any volume/R2 publish.
- Mel recipe exactness vs transformers 4.39.2 and the Rust resampler's
  parity with librosa at 16 kHz.
- Bbox tolerance numbers (inferred, not measured) and the YuNet
  calibration, if that route is taken.
- Fixture provenance/licence for the lab cell (speech wav, face clip,
  recorded wan13 box file).
- The HDTF commercialization caveat and the BiSeNet mirror licence
  inconsistency (owner/legal).
