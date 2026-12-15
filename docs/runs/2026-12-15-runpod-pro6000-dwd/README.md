# 2026-12-15 · RunPod RTX PRO 6000 Server Edition · DWD UltraFrame on real weights

First run of `fastvideo ultraframe` (`crates/fastvideo-dwd`, AGPL, `--features
dwd`) on real weights and a GPU, beside h3-rs's `h3 ultraframe` on the same pod
(h3-rs `docs/runs/2026-12-15-runpod-pro6000-dwd`).

## Hardware

- RunPod pod, 1 × RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GB),
  driver 595.112.07, 600 W power limit. No network volume: the weights were
  fetched from R2 onto the container disk.

## Weights

Taken from R2 `fv-weights/weights/` (recorded in `scripts/gpu/weights-manifest.tsv`,
`weights-revisions.tsv` and `weights-sha256.tsv`):

- `dwd-ultraframe` (`Relic-Studios/DWD-UltraFrame` @ d4f5193);
- `h3-latent-upscaler` (`Alissonerdx/Minimax-H3-ComfyUI` @ 5a2770d);
- `minimax-h3-comfy` (`Comfy-Org/MiniMax-H3` @ 4b53a35, the pruned Ref2VA
  base);
- `h3-base`, for the text encoder, tokenizer, VAE and audio VAE.

`fastvideo ultraframe convert` wrote the tree in 51 s. The adapter's 117
whole-tensor replacements went into `transformer/`, its 276 LoRA tensors
into `dwd_lora.safetensors` and its 107 head tensors into
`dwd_head.safetensors`.

## The bug this run found

The first clips carried a fine grid texture over the whole frame
(`before-fix-head-left-vae-right.jpg`: the head on the left, and on the right
`FASTVIDEO_DWD_VAE=1`'s decode of the same stage-2 latents through the base
VAE, which is clean). Two runs localised it:

- `H3_DWD_DUMP=DIR h3 ultraframe` wrote h3-rs's head input rows, its stages
  and its pixels.
- `fastvideo ultraframe check --dump DIR` ran this crate's head on those rows:
  - the normed and expanded rows agreed at ~2e-3;
  - the refined rows did not (1.24).

With the layer count forced to the same value on both sides, the two agreed
at every count (0–8). The cause was in `DwdHead::load`:

- `WeightMap::raw_keys()` lists only eagerly loaded tensors.
- A lazily opened adapter has none, so the refiner was counted at 0 layers.
- The head therefore ran without its 8 Sol layers.

`adapter_refiner_layers` now reads the lazy store's names, and 0 layers is
an error. The test `a_lazily_opened_adapter_counts_its_refiner_layers` holds
this.

## Checks after the fix

- `fastvideo ultraframe check --device cuda --grid 6,30,52`: the device head
  against the host path at the release's width (37,440 Sol rows, so the
  chunked FFN runs two chunks). Worst stage 3.2e-3, pixels 1.9e-3.
- `fastvideo ultraframe check --device cuda --dump DIR --adapter
  DWD_Ultraframe.safetensors`: against h3-rs's head on real rows (960 clip,
  8 layers). Pixels 1.6e-3, refined rows 3.8e-3.

## Clips

Prompt "A red fox trots through fresh snow in a sunlit pine forest, breath
steaming in the cold air, cinematic tracking shot.", `--mode fast`, seed
1007, 124 frames, dense attention.

| canvas | DiT | text | stage 1 | upscale | stage 2 | head | peak VRAM |
|---|---|---|---|---|---|---|---|
| 480x832 → 960x1664 | bf16 (`FASTVIDEO_H3_QUANT=off`) | 96.4 s (FP8 encoder, streamed) | 2.7 s | 4.1 s | 15.1 s | 3.9 s | not read |
| 768x1344 → 1440x2560 (default) | MXFP8 (sm_120 default) | 0.3 s (resident) | 11.5 s | 10.8 s | 71.8 s | 19.9 s | 90.2 GB |

Load: 11.7 s for the 960 run (bf16, warm page cache) and 67.8 s for the 2K
run (quantizing to MXFP8 at load).

Both clips are clean, with audio. `960-fv-left-h3-right.jpg` puts a frame of
this clip beside one of h3-rs's (bf16 DiT and bf16 text encoder there): the
same fox and forest, another sample. The two engines' encoders differ (FP8
here), so the clips are not expected to match byte for byte.

At 2K with a bf16 DiT the run is out of memory on this card. So was the
MXFP8 default, until the refiner's FFN ran in 32,768-row chunks: one pass at
2K builds a ~15 GB `[rows, 2·ffn]` intermediate over ~460k Sol rows. Not
compared with the ComfyUI node pack end to end.
