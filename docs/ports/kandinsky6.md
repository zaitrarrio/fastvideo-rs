# Kandinsky 6.0 Lite pi-Flow — port specification

FastVideo family `kandinsky6`, preset `k6_lite_distill_5s`: joint
audio-video CrossDiT, Qwen2.5-VL + CLIP pooled conditioning,
HunyuanVideo VAE, MMAudio-style audio VAE + BigVGAN vocoder, pi-Flow
distilled sampling (10 steps, guidance exactly 1.0), T2VA and I2VA.
Integration/shared-file changes and the license section live in
[kandinsky6-integration.md](kandinsky6-integration.md).

Sources (read 2026-12-14): Kandinsky Lab model card + HF API listing
for `kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers` at revision
`4c487e8b4aeeb9059e5a77905aa2ddb59ec28f81`; Diffusers v0.43.0
`Kandinsky6TI2VAPipeline` / `Kandinsky6Transformer3DModel` /
`PiflowScheduler` / `MMAudioVAE` / `MMAudioVocoder` source; arXiv
2610.05608; FastVideo cookbook `kandinsky6` page (haoailab.com).
No weights were downloaded for this lane (host-side only).

---

## Checkpoint

| piece | value |
|---|---|
| Hub id | `kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers` |
| pipeline | `Kandinsky6TI2VAPipeline` (TI2VA: text and/or image → video+audio) |
| DiT | 3,177,988,112 params (DiT-only), 6,381,599,096 B safetensors (~6.4 GB BF16 + F32 modulation) |
| defaults | 480x864, 121 frames, 24 fps, 10 steps, guidance 1.0 |
| bundle | transformer / vae / audio_vae / vocoder / text_encoder(+tokenizer) / text_encoder_2(+tokenizer_2) / scheduler; weight files total 26,644,072,108 B |

Sibling checkpoints (follow-ons, not this lane): Lite base
`Kandinsky-6.0-Lite-5s-Diffusers` (FlowMatch, 50 steps, guidance 5.0),
Pro base/distill (30.1B DiT), pretrain variants, VSR
(`Kandinsky-6.0-VSR-5s-Diffusers`, distilled 2-step). Lite shares
Pro's architecture, encoders, VAEs and schedulers with a narrower,
shallower DiT.

## CrossDiT (`Kandinsky6Transformer3DModel`, Lite distilled config)

| piece | video stream | audio stream |
|---|---|---|
| model_dim / ff_dim | 1792 / 7168 | 896 / 3584 |
| blocks | 32 fused blocks (both streams) | — |
| text blocks | 2 per stream | 2 per stream |
| head_dim (axes) | 64 = (16,24,24), 28 heads | 64 = (16,24,24), 14 heads |
| latent in → out | 16 → **160** (16×10 pi-Flow grid) | 40 → **400** (40×10) |
| time_dim | 512 | 512 |
| patch | (1,2,2), RoPE scale_factor (1,2,2) | 1D RoPE, `audio_freqs_scaling` 0.144 |
| text in | Qwen 3584 tokens + CLIP pooled 768 | same, own branch |

Flags on the released checkpoint: `visual_cond`, `text_token_padding`,
`ca_rope`, `cross_gates`, `fix_modulation` all true;
`visual_token_type_num_embeddings` 2.

Fused block order (per block, both streams): AdaLN-modulated
self-attention (RoPE) → text cross-attention (computed, residual
applied after cross-modal exchange for video; immediately for audio)
→ bidirectional cross-modal attention (`va`: video queries over audio
`aud_pre_ca`; `av`: audio queries over video `vis_pre_ca`, each with
its own modulation; with `cross_gates` the gate width is the *other*
stream's dim and gates swap) → feed-forward (GELU, bias-free).
Modulation is 9-param per stream (shift/scale/gate ×3), text blocks
6-param, out layers 2-param. Attention is dense by default; any VSA
variant is opt-in and labelled lossy (none wired in this lane).

The full expected key/shape table is generated in
`fastvideo-models::kandinsky6::keys`; its parameter total equals the
Hub safetensors metadata exactly (3,177,988,112), cross-checking
every shape without downloading weights. Diffing it against the real
safetensors header is a GKE step.

## Conditioning

- **Qwen2.5-VL-7B-Instruct** (`text_encoder/`, ~16.6 GB): fixed
  system/user template (verbatim in
  `fastvideo-models::kandinsky6::plan`, including upstream's "promt"
  typo), tokenized padded to `1024 + 129`, **last** hidden layer,
  cropped from token 129, boolean padding mask. Note this differs
  from the Kandinsky 5 / HunyuanVideo 1.5 path (mid-layer tap 26,
  different template, unpadded) — reuse needs those three changes.
- **CLIP ViT-L/14 text** (`text_encoder_2/`): pooled embedding (768),
  max length 77, added to each stream's timestep embedding.
- **I2VA**: reference image is VAE-encoded (scaling factor applied),
  appended as an extra tail latent frame with token type 1, rotary
  temporal position 0, mask channel 1; dropped after denoising. The
  conditioning-latent channels of the `2C+1` pack are always zero.
  Only this `tail_cond_first_frame` scheme is in scope (upstream
  `pretrain` / plain `i2v` schemes excluded).
- Excluded upstream options: `sample_audio=False` (video-only),
  `expand_prompts` (Qwen prompt beautifier), precomputed prompt
  embeds, MagCache.

## pi-Flow scheduler

`PiflowScheduler` config: `n_grid` 10, `shift` 5.0, `eps` 1e-6,
`final_step_size_scale` 0.5, `num_policy_substeps` 128,
`num_train_timesteps` 1000. Equal raw-time segments (final segment
half-size), sigmas via `shift*t/(1+(shift-1)*t)`. Each step: the
DiT's widened output is `n_grid` velocity predictions per channel
grouped by grid point; `x0_g = x - sigma*pred_g` is linearly
interpolated over the segment in unwarped time and integrated with
Euler substeps (`round(delta_raw * 128)` per step). Guidance must be
exactly 1.0 — no CFG, no negative prompt. Video and audio use
separate scheduler instances with identical schedules. Host
implementation: `fastvideo-models::kandinsky6::piflow` (f32, faithful
to Diffusers v0.43.0 including the f32 raw-time walk).

## Decode

- Video: HunyuanVideo VAE (`AutoencoderKLHunyuanVideo`, 16ch,
  spatial 8x, temporal 4x, scaling 0.476986) — the classic
  HunyuanVideo VAE the Kandinsky 5 port already decodes with
  (`HunyuanVideo16Vae`); the encoder half
  (`kandinsky6::vae_encode`, posterior sample + `quant_conv`) is
  implemented for I2VA.
- Audio: latents / 0.417 → `MMAudioVAE` decoder → 128-band mel →
  `MMAudioVocoder` (BigVGAN-style, upsample rates 8,4,2,2,2,2,
  initial channel 1536) → 44.1 kHz waveform. Latent hop 1024
  samples; audio length `ceil(frames/fps * 44100 / 1024)` = 218 for
  121 frames at 24 fps. Diffusers-layout wiring reuses the MMAudio
  port: `MmAudioVaeDecoder::load_diffusers` (`vae.decoder.*` keys,
  weights already magnitude-normalized at export — not re-normalized,
  `data_mean`/`data_std` from the checkpoint) and `BigVgan::load`
  unchanged (plain conv weights, same key names).

## Port status (this lane)

| layer | status |
|---|---|
| Spec (this file) + integration manifest | landed |
| `fastvideo-models::kandinsky6` config / pi-Flow / plan / keys / checkpoint validation | landed, host tests |
| Registry (`kandinsky6` family, preset, Hub id) | landed |
| cudarc pipeline (validate + plan + generate: frames PNG + audio.wav) | landed |
| CUDA CrossDiT forward (dense attention, strict key-table diff at load) | landed, tiny-config host tests |
| Qwen last-layer + K6 template/crop/padding encode; CLIP pooled reuse | landed |
| HunyuanVideo VAE decode reuse / encode for I2VA | landed (decode via kandinsky5) |
| MMAudio VAE + BigVGAN Diffusers-layout decode | landed (MMAudio port reuse) |
| Real-weight T2VA/I2VA + oracle parity + gold measurements | **pending GKE** (`scripts/gpu/kandinsky6-verify.sh`) |

Device slice is host-compiled and tiny-config tested only; nothing
here is verified on GPU yet, and tiny/synthetic forwards are not
claimed as completion. Known oracle-parity check items for the GKE
run: LayerNorm eps (1e-5, PyTorch default) and q/k RMSNorm eps
(1e-6) vs the Diffusers modules, Qwen key layout
(`model.language_model.*` probed, `model.*` fallback), text-padding
trim equivalence, and the audio VAE pre-normalized-weight reading.
