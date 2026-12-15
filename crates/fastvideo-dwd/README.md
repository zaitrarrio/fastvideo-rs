# fastvideo-dwd: DWD UltraFrame for fastvideo-rs (AGPL-3.0-or-later)

[`Relic-Studios/DWD-UltraFrame`](https://huggingface.co/Relic-Studios/DWD-UltraFrame)
on fastvideo-rs's MiniMax-H3 CUDA port. It combines three parts:

- LakonLab's pi-H3 DWD adapter (`DWD_Ultraframe.safetensors`), applied over
  ComfyUI's single-file MiniMax-H3 Ref2VA base;
- the pi-Flow two-stage sampler, with the LMS latent upscaler between the
  stages;
- the DWD pixel head: a Sol-H3 refiner that turns the DiT's last hidden rows
  straight into pixels, with no video VAE decode.

**Licence.** The node pack (`comfyui-dwd-ultraframe`, derived from
ComfyUI-piFlow) and the adapter weights are AGPL-3.0-or-later, so this crate
is too (`LICENSE`). No other crate depends on it. The `fastvideo` binary
includes it only when built with `--features dwd`, and a binary built that
way is covered by the AGPL. The hooks it uses in `fastvideo-cudarc` are
generic and licence-neutral:

- curve-form AdaLN (`adaln_t_table`, `transformer::curve_rows`);
- an explicit joint schedule (`H3PipelineOptions::schedule`);
- a ComfyUI-layout LoRA as a branch (`H3PipelineOptions::lora`);
- `H3Pipeline::parts` / `refined_text`;
- the upscaler's whole-clip pass (`spark::Upscaler::forward_whole`).

## What is here

| module | what | held to |
| --- | --- | --- |
| `convert` | ComfyUI base + adapter → a Diffusers-named `transformer/`. QKV is split into row thirds and `fc1`'s halves are swapped. The adapter's whole replacements are applied: every block's `adaln_proj` and the final layer. Blocks 46–49's INT8 ConvRot linears are dequantized to bf16. The curve table is kept. `dwd_lora.safetensors` and `dwd_head.safetensors` are written beside it. An adapter key that replaces nothing is an error | `tests/convert.rs`, unit tests |
| `convrot` | `int8_tensorwise` + ConvRot (`W = q·s·H`, where H is the normalised 256-point Hadamard) | comfy_kitchen, `tests/parity.rs` |
| `head` | `dwd_norm_out`; the feature expansion onto the Sol grid; the refiner, with shifted 5×16×16 windows and global rows (the registers plus one row per 5-latent block); the first-frame / later-frame projections; colour denormalisation. Runs on the device, with the attention through `sdpa` | the pack's `SolH3DWDHead` on a tiny config, < 2e-5 |
| `sampler` | pi-Flow modes `fast` / `cinema` / `draft`, video shift 12, audio 6, the joint schedule the DiT's AdaLN rows are precomputed for | the pack's `_compute_piflow_sigmas`, 1e-6 |
| `pipeline` | stage 1 at the low canvas, the latent ×2 upscale (whole clip), renoise (seed + 1), stage 2, then the head on the last forward's `block_{L-1}` rows; the audio decoded as usual | not yet run |

The adapter's rank-64 LoRA pairs (blocks 0–45: `attn.out_proj`, `mlp.fc1`,
`mlp.fc2`; Comfy names) load through `H3LoraFuse::open_turbo`. They run as
an unmerged branch.

The fixtures come from `reference/make_fixtures.py` (torch 2.15.0+cpu, the
node pack at f3eab37, ComfyUI and comfy_kitchen on the CPU), the same files
as h3-rs's `h3-dwd`.

## Running

```bash
cargo build --release -p fastvideo-cli --features dwd,fastvideo-cudarc/cuda
```

```bash
fastvideo ultraframe convert --base minimax_h3_ref2va_pruned_bf16.safetensors \
  --adapter DWD_Ultraframe.safetensors --out dwd-tree
```

```bash
fastvideo ultraframe run --tree dwd-tree --text-root MiniMax-H3 \
  --upscaler h3_upscaler_lms_v0.1.safetensors --prompt "..." --mode fast \
  --out out-ultraframe
```

`--low WxH --high WxH` set the two stages' canvases (default: the pack's
portrait 2K preset, 768x1344 then 1440x2560). `--device cuda` resolves the device before the load.

`run` writes `video.y4m` and `audio.wav`.

## Status

- **Checked:** `cargo test -p fastvideo-dwd` on the CPU (head, ConvRot,
  sigmas, conversion, the lazily opened adapter's layer count).
  `fastvideo ultraframe check --device cuda` holds the head on the device
  to the host path at the release's width (3.3e-3 on an RTX PRO 6000).
  `check --dump DIR` holds it to h3-rs's head on a dump that
  `H3_DWD_DUMP=DIR h3 ultraframe` writes from real rows: pixels 1.6e-3.
- **Real weights**, on an RTX PRO 6000 Server Edition
  (`docs/runs/2026-12-15-runpod-pro6000-dwd`): fast mode gives a clean clip
  with audio at 480×832 → 960×1664 (bf16 DiT, `FASTVIDEO_H3_QUANT=off`). The same
  scene comes from h3-rs's run. At the 2K default the sm_120 default recipe
  (an MXFP8 DiT) gives a clean clip at 90.2 GB peak; a bf16 DiT is out of
  memory there on that 96 GB card. The refiner's FFN runs in row chunks. Not compared
  with the ComfyUI pack end to end. There is no speed claim beyond that
  record.
- `FASTVIDEO_DWD_VAE=1` also decodes stage 2's latents through the base VAE
  into `vae.y4m`, so the head can be checked against the VAE.
- **Platforms:** fastvideo-rs's H3 port is CUDA only, and this crate runs
  wherever it does. h3-rs's `h3-dwd` covers that engine's CPU, WebGPU, Metal
  and TPU backends.
- **Not ported:**
  - the pack's sparse-attention preset (dense attention is used);
  - its Ref2VA reference inputs (text-only T2VA through the Ref2VA DiT).
