#!/usr/bin/env bash
# Verify that a weight tree is complete for a model cell before any GPU time is
# spent on it. Runs on the box (no Python needed), against whatever volume is
# mounted. EU volume since 2026-10-13: bz0ofkfx45 (fv-weights-h3-ltx-500, EU-RO-1, 500 GB) holds the H3 +
# LTX trees only (volumes.sh FV_EU_VOLUME_TREES), so only the H3 / LTX cells (and aux) pass there; every
# other tree comes from R2. Before that: jg48s6o1w0 (every cell passed on 2026-10-06). The US volume
# s2k01690bi was deleted (docs/ops/runpod-volumes.md).
#
#   verify-weights.sh <cell>...        cells: fasth3-8step fasth3-trim-8step fasth3-trim-8step-nvfp4 fasth3-v2-nvfp4
#                                      fasth3-4step-vsa-nvfp4 vdn-h3 vdn-h3-8step h3-base h3-ref2va h3-ref2va-turbo fasth3-4step-vsa
#                                      fasth3-4step-dense sol-h3 sol-h3-spark
#                                      ltx25-two-stage ltx23 fastwan21-1.3b
#                                      fastwan-qad-1.3b fastwan-qad-1.3b-sa2 fastwan-qad-fp8-1.3b
#                                      wan22-ti2v-5b fastwan22-ti2v-5b wan21-t2v-14b
#                                      sfwan21-1.3b sana-video-2b-480p
#                                      mmaudio-44k-v2 fastwan21-1.3b-mmaudio
#                                      sfwan21-1.3b-mmaudio musetalk-v15
#                                      fastwan21-1.3b-musetalk
#                                      hy15-480-t2v hy15-480-i2v hy15-720-t2v
#                                      hy15-720-i2v aux text-fp8 dit-prequant upscalers
#                                      ltx25-ic-lora-ingredients ltx25-ref2v
#                                      ltx25-dev ltx25-a2v-guided ltx2
#                                      ltx25-extras ltx25-ic-lora-upscaler ltx25-ic-lora-hdr
#                                      ltx25-lora-slowmo ltx25-int8 ltx25-int4
#                                      longlive-1.3b longlive2-5b longlive2-5b-nvfp4
#                                      longlive-plug longlive-rs history-forcing-1.3b
#                                      wan21-t2v-1.3b wan22-t2v-a14b ltx23-hq
#                                      wan22-i2v-a14b-lightx2v-4step
#                                      lingbot-moe cosmos3-super upsampler-local
#                                      sha:<dest> (dest in weights-sha256.tsv)
#                                      variant:<id> (a family manifest variant, families/*.toml)
#   verify-weights.sh --list           print the cells and what each needs
#
# For every weight root a cell needs, this checks:
#   1. each required component directory / file exists (dir, or file for LoRAs);
#   2. every `*.safetensors.index.json` lists shards that all exist on disk (a shard a
#      published tree leaves out because it is byte-identical in another tree, `shared_file`
#      below, is checked at that other tree's path instead);
#   3. every safetensors file is its full length (header + data, via
#      verify-safetensors.sh), following HF-cache symlinks.
# The `aux` cell instead checks every auxiliary/ url: row of weights-manifest.tsv (TAE and
# LPIPS files): present, the listed size, the listed SHA-256. (The Real-ESRGAN upscaler is
# fetch-tae.sh's, from its pinned URL, until it has an R2 aux tree.)
# The `upsampler-local` cell checks the prompt upsampler's local GGUF tree
# (qwen3-vl-4b-instruct-gguf: Q8_0 model + F16 mmproj, R2 only;
# docs/serve/upsampler-local.md): every file weights-sha256.tsv lists for it,
# by size and SHA-256 (5.1 GB read). The superseded text-only tree is
# sha:qwen3-4b-instruct-gguf. On a pod
# whose weights are on a volume the sidecar keeps it under
# $FV_STATE_DIR/upsampler-weights: run with FV_WEIGHTS pointing there.
# The `upscalers` cell checks the video super-resolution trees under
# auxiliary/upscalers/ (SeedVR2 3B, FlashVSR v1.1): a .complete marker and
# every pinned file with its size and SHA-256 (about 14 GB read).
# The `text-fp8` cell checks the optional pre-quantized FP8 text encoders
# (`fv-gpucheck quantize-text-encoder`, E13) in h3-base/ and ltx25/: the
# manifest's SHA-256 and the model's size and full length, plus the model's
# SHA-256 when FV_VERIFY_FP8_SHA=1 (about 40 GB read). A missing tree only
# means the loader quantizes at load; the cell reports it as INCOMPLETE.
# The `dit-prequant` cell checks the optional pre-quantized resident H3 DiT
# trees (`fv-gpucheck quantize-dit`, fast boot A) in h3-base/: the manifest's
# SHA-256 and the model's size and full length, plus the model's SHA-256 when
# FV_VERIFY_DIT_SHA=1 (about 26 GB read). A missing tree only means the
# loader quantizes at load; the cell reports it as INCOMPLETE.
# A `variant:<id>` cell checks every weight tree a family manifest variant
# reads (families/<family>.toml `trees`, the generated `variant_trees` table
# below): each tree present (a directory with complete safetensors, or the
# auxiliary/ file), as the component cells above check their roots. It is the
# manifest's view of a variant; the hand-written cells name the components.
# A `sha:<dest>` cell checks every file weights-sha256.tsv lists for <dest>
# (hashes recorded at fetch time): present, the listed size, the listed
# SHA-256 or md5 (alternatives a|b accepted). It reads the whole of each file (h3-ref2va: 69 GB).
# The longlive* cells (docs/serve/research-longlive.md) are composite: their
# directories / safetensors as above, plus the sha:<dest> lists of their trees
# (the .pt checkpoints are only checked that way; about 8.5 GB read for
# longlive-1.3b, 10 GB for longlive2-5b, 5.9 GB for -nvfp4, 13 GB for -plug).
# history-forcing-1.3b (docs/ports/wan.md "History Forcing") is the same shape:
# the derived generator_ema.safetensors (5.7 GB read for its sha: list) and
# SF-Wan's parts; the raw dmd/model.pt tree is sha:history-forcing-1.3b alone.
# Exit status is non-zero on the first cell with a gap; the report names it.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="${FV_WEIGHTS:-${FV_WORK:-/workspace}/weights}"
UPSCALER_REL="upscaler/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
# The Spark latent upscaler at the revision pinned in weights-manifest.tsv:
# size and the Hub's LFS SHA-256 (0.69 GB read), checked with its length.
UPSCALER_SIZE=690592992
UPSCALER_SHA256=4f57821f5837f32f7142b67d815606dbd7550f194e5c769f7d6c3f83b146a5e6

# cell -> space-separated "root:component" requirements. A component ending in
# .safetensors is a single file; anything else is a directory.
needs() {
  case "$1" in
    fasth3-8step)
      echo "h3-8step:transformer h3-8step:vae h3-8step:audio_vae h3-base:tokenizer h3-base:text_encoder" ;;
    h3-base)
      echo "h3-base:transformer h3-base:vae h3-base:audio_vae h3-base:tokenizer h3-base:text_encoder" ;;
    # FastH3 Trim 8-step (docs/ports/h3-trim.md): its pruned transformer and its own lightweight VAE; the text
    # encoder, tokenizer and the (byte-identical) audio VAE come from h3-base. Plus sha:fasth3-trim-8step.
    fasth3-trim-8step)
      echo "fasth3-trim-8step:transformer fasth3-trim-8step:vae h3-base:audio_vae h3-base:tokenizer h3-base:text_encoder" ;;
    # Its ComfyUI NVFP4 single file (Blackwell). Plus sha:fasth3-trim-8step-nvfp4.
    fasth3-trim-8step-nvfp4)
      echo ":fasth3-trim-8step-nvfp4/diffusion_models/fastvideo_fasth3_trim_8step_nvfp4.safetensors" ;;
    # FastH3 V2 / 4-step NVFP4 (ModelOpt layout, docs/ports/fasth3-nvfp4.md): the published transformer/ and vae/;
    # the text encoder, tokenizer, audio VAE and vae shard 3 are h3-base's, which the engine reads (families/h3.toml
    # text_weights). The vae/ index names shard 3, checked at h3-base's path (shared_file). Plus sha:<dest>. R2 only.
    fasth3-v2-nvfp4|fasth3-4step-vsa-nvfp4)
      echo "$1:transformer $1:vae h3-base:vae h3-base:audio_vae h3-base:tokenizer h3-base:text_encoder" ;;
    # VDN-H3 (docs/ports/vdn-h3.md): h3-base's transformer, VAEs and text encoder plus the stage-B linear branch and its
    # default LoRA (vdn-h3-stage-b-2000). Plus sha:vdn-h3-stage-b-2000.
    vdn-h3)
      echo "$(needs h3-base) vdn-h3-stage-b-2000:stage-b-step-2000/linear_branch/model.safetensors vdn-h3-stage-b-2000:stage-b-step-2000/adapters/default/adapter_model.safetensors" ;;
    # VDN-H3 8-step: the same plus the DMD turbo LoRA (vdn-h3-dmd-250-turbo). Plus sha:vdn-h3-dmd-250-turbo.
    vdn-h3-8step)
      echo "$(needs vdn-h3) vdn-h3-dmd-250-turbo:stage-dmd-step-250/adapters/turbo/adapter_model.safetensors" ;;
    # FastH3 Preview v1 = the base transformer + one Preview LoRA (FastVideo's
    # run_fasth3_lora_preview_*_datafree.sh); the 8-step export is refused.
    fasth3-4step-vsa)
      echo "$(needs h3-base) FastH3-4-step-Preview-v1-LoRA:vsa-datafree/adapter_model.safetensors" ;;
    fasth3-4step-dense)
      echo "$(needs h3-base) FastH3-4-step-Preview-v1-LoRA:dense-datafree/adapter_model.safetensors" ;;
    sol-h3)
      echo "h3-base:transformer h3-base:vae h3-base:audio_vae h3-base:tokenizer h3-base:text_encoder FastH3-4-step-Preview-v1-LoRA:dense-datafree/adapter_model.safetensors" ;;
    sol-h3-spark)
      echo "h3-base:transformer h3-base:vae h3-base:audio_vae h3-base:tokenizer h3-base:text_encoder FastH3-4-step-Preview-v1-LoRA:vsa-datafree/adapter_model.safetensors :$UPSCALER_REL h3-to-ltx:model.safetensors $(needs ltx25-two-stage)" ;;
    # H3 Ref2VA (docs/ports/h3-ref2v.md): transformer_ref + the lightx2v
    # turbo LoRAs in h3-ref2va (fetch-h3-ref2va.sh), the rest from h3-base.
    h3-ref2va)
      echo "h3-ref2va:transformer_ref h3-base:vae h3-base:audio_vae h3-base:tokenizer h3-base:text_encoder" ;;
    h3-ref2va-turbo)
      echo "$(needs h3-ref2va) h3-ref2va:Minimax-h3-Turbo/minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors" ;;
    ltx25-two-stage)
      echo "ltx25:transformer ltx25:connectors ltx25:vae ltx25:audio_vae ltx25:vocoder ltx25:latent_upsampler ltx25:text_encoder ltx25:tokenizer" ;;
    # FastVideo/FastWan2.1-T2V-1.3B-Diffusers (the wan family).
    fastwan21-1.3b)
      echo "fastwan21-1.3b:transformer fastwan21-1.3b:vae fastwan21-1.3b:text_encoder fastwan21-1.3b:tokenizer" ;;
    # FastVideo/FastWan-QAD-{1.3B,1.3B-SA2,FP8-1.3B}: the transformer only; the
    # text encoder, tokenizer and VAE are FastWan2.1's (byte-identical upstream).
    fastwan-qad-1.3b | fastwan-qad-1.3b-sa2 | fastwan-qad-fp8-1.3b)
      echo "$1:transformer $(needs fastwan21-1.3b)" ;;
    # Wan Diffusers trees (weights-manifest.tsv rows of the same name).
    wan22-ti2v-5b | fastwan22-ti2v-5b | wan21-t2v-14b | sfwan21-1.3b | wan21-t2v-1.3b)
      echo "$1:transformer $1:vae $1:text_encoder $1:tokenizer $1:scheduler" ;;
    # MMAudio large-44k-v2 V2A (scripts/gpu/fetch-mmaudio.py): the converted
    # safetensors the port reads, plus the upstream .pth tree and the CLIP
    # tokenizer. The .pth files are md5-checked at fetch time.
    mmaudio-44k-v2)
      local m=mmaudio-44k-v2/safetensors
      echo ":$m/mmaudio_large_44k_v2.safetensors :$m/vae_44k.safetensors :$m/synchformer.safetensors :$m/bigvgan_v2_44k.safetensors :$m/clip_dfn5b_h14_384.safetensors mmaudio-44k-v2:weights mmaudio-44k-v2:ext_weights mmaudio-44k-v2:bigvgan_v2_44khz_128band_512x mmaudio-44k-v2:DFN5B-CLIP-ViT-H-14-384" ;;
    # A Wan generation with the MMAudio V2A sidecar (`wan gen --audio mmaudio`,
    # the fv-lab tier `mmaudio`, runpod-matrix.sh mmaudio's arms until its branch
    # went; docs/adr/0019-fv-lab.md §22.15, §22.19): the Wan tree and
    # mmaudio-44k-v2, which the sidecar loads.
    fastwan21-1.3b-mmaudio | sfwan21-1.3b-mmaudio)
      echo "$(needs "${1%-mmaudio}") $(needs mmaudio-44k-v2)" ;;
    # MuseTalk v1.5 lip-sync (scripts/gpu/fetch-musetalk.py): the
    # converted safetensors the port reads, plus the upstream tree.
    # DWPose/S3FD are excluded in v1 (caller-supplied face boxes);
    # fixtures/ holds the lab cell's speech/clip/box files.
    musetalk-v15)
      local m=musetalk-v15/safetensors
      echo ":$m/unet.safetensors :$m/vae.safetensors :$m/whisper.safetensors :$m/bisenet.safetensors musetalk-v15:upstream musetalk-v15:fixtures" ;;
    # A Wan generation with the MuseTalk dub sidecar
    # (`wan gen --lipsync <wav>`, the fv-lab tier `musetalk`): the Wan
    # tree and musetalk-v15, which the sidecar loads.
    fastwan21-1.3b-musetalk)
      echo "$(needs fastwan21-1.3b) $(needs musetalk-v15)" ;;
    # SANA-Video 2B 480p Diffusers tree (weights-manifest.tsv sana-video-2b-480p;
    # docs/ports/sana-video.md). vae/ is the Wan 2.1 VAE, byte-identical.
    sana-video-2b-480p)
      echo "$1:transformer $1:vae $1:text_encoder $1:tokenizer $1:scheduler" ;;
    # HunyuanVideo 1.5 Diffusers trees (weights-manifest.tsv rows of the same name).
    hy15-480-t2v | hy15-480-i2v | hy15-720-t2v | hy15-720-i2v)
      echo "$1:transformer $1:vae $1:text_encoder $1:text_encoder_2 $1:tokenizer $1:tokenizer_2 $1:scheduler" ;;
    ltx23)
      echo "ltx23:transformer ltx23:vae ltx23:audio_vae ltx23:vocoder ltx23:text_encoder ltx23:text_encoder/gemma ltx23:tokenizer ltx23:text_embedding_projection ltx23:spatial_upscaler" ;;
    # LTX-2.5 reference mode (docs/ports/ltx-ref2v.md; fetch-ltx-iclora.sh).
    ltx25-ic-lora-ingredients)
      echo ":ltx25-ic-lora-ingredients/ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors" ;;
    # LTX-2.5 reference-to-video: the two-stage base plus the Ingredients IC-LoRA.
    ltx25-ref2v) echo "$(needs ltx25-two-stage) $(needs ltx25-ic-lora-ingredients)" ;;
    # The LTX-2.5 dev transformer (weights-manifest.tsv ltx25-dev; fetch-hub-tree.sh).
    ltx25-dev) echo "ltx25-dev:transformer_full" ;;
    # The rest of the LTX-2.5 bundle (ltx-rs round 4: duration head, diffusion decoder, temporal upsampler, prompt
    # enhancer + processor) (weights-manifest.tsv row of the same name; R2 only).
    ltx25-extras)
      echo "ltx25-extras:duration_head ltx25-extras:diffusion_decoder ltx25-extras:temporal_latent_upsampler ltx25-extras:prompt_enhancer ltx25-extras:processor" ;;
    # LTX-2.5 LoRA ltx-rs runs (weights-manifest.tsv row of the same name; R2 only).
    ltx25-ic-lora-upscaler)
      echo ":ltx25-ic-lora-upscaler/ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors" ;;
    ltx25-ic-lora-hdr)
      echo ":ltx25-ic-lora-hdr/ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors :ltx25-ic-lora-hdr/ltx-2.5-22b-ic-lora-sdr-to-hdr-scene-emb.safetensors" ;;
    ltx25-lora-slowmo)
      echo ":ltx25-lora-slowmo/ltx-2.5-22b-lora-slow-motion-control-1.0.safetensors" ;;
    # ltx-rs's stored int8 / int4 trees (`ltx quantize`, `quantize-encoder`; zaitrarrio/ltx-rs#11): everything a
    # distilled `ltx generate --model-dir <tree>` reads. Plus sha:<dest> (their own sha256.txt in R2).
    ltx25-int8|ltx25-int4)
      echo "$1:transformer $1:connectors $1:text_encoder_int8 $1:vae $1:audio_vae $1:vocoder $1:tokenizer" ;;
    # Guided audio-to-video (A2VidPipelineTwoStage): the two-stage bundle, the
    # dev transformer and the distilled LoRA beside the bundle.
    ltx25-a2v-guided)
      echo "$(needs ltx25-two-stage) $(needs ltx25-dev) :ltx25/ltx-2.5-22b-distilled-lora-450-bf16.safetensors" ;;
    # LTX-2 19B distilled (weights-manifest.tsv ltx2): the single-file DiT the
    # ltx2 matrix cells pass as --dit, and the Diffusers parts beside it.
    ltx2)
      echo "ltx2:ltx-2-19b-distilled.safetensors ltx2:text_encoder ltx2:tokenizer ltx2:vae ltx2:audio_vae ltx2:vocoder" ;;
    # LongLive-1.3B (NON-COMMERCIAL weights): the Hub .pt tree, its converted
    # safetensors (convert-longlive.py) and SF-Wan's text encoder, tokenizer,
    # VAE and scheduler (wan stream --longlive). Plus sha:longlive-1.3b(-safetensors).
    longlive-1.3b)
      echo "longlive-1.3b:models longlive-1.3b:prompts :longlive-1.3b-safetensors/longlive_base.safetensors :longlive-1.3b-safetensors/lora.safetensors sfwan21-1.3b:vae sfwan21-1.3b:text_encoder sfwan21-1.3b:tokenizer sfwan21-1.3b:scheduler" ;;
    # History Forcing 1.3B (weights with NO STATED LICENCE, evaluation only): the
    # derived generator (convert-history-forcing.py) and SF-Wan's text encoder,
    # tokenizer, VAE and scheduler (wan stream --longlive --longlive-no-lora,
    # the history-forcing-1.3b variant). Plus sha:history-forcing-1.3b-safetensors.
    history-forcing-1.3b)
      echo ":history-forcing-1.3b-safetensors/generator_ema.safetensors sfwan21-1.3b:vae sfwan21-1.3b:text_encoder sfwan21-1.3b:tokenizer sfwan21-1.3b:scheduler" ;;
    # LongLive-2.0-5B (merged BF16 .pt) on the Wan2.2-TI2V-5B tree. Plus sha:longlive2-5b.
    longlive2-5b) echo ":longlive2-5b $(needs wan22-ti2v-5b)" ;;
    # longlive-rs's own conversions (R2 longlive-rs@564d3ef-20261206, adopted 2026-12-10; also on the EU
    # volume): LongLive 1.0 (+ its LoRA), LongLive 2.0, TAEHV taew2_1 / taew2_2 and the 5B Plug adapters.
    # Length-checked here; the full hashes are the tree's own sha256.txt (r2-weights.py verify --deep).
    longlive-rs)
      echo ":longlive-rs/longlive-1.3b.safetensors :longlive-rs/longlive-1.3b-lora.safetensors :longlive-rs/longlive2-5b.safetensors :longlive-rs/taew2_1.safetensors :longlive-rs/taew2_2.safetensors :longlive-rs/plug/wan22-ti2v-5b-cfg.safetensors :longlive-rs/plug/wan22-ti2v-5b-few-step.safetensors" ;;
    # The two NVFP4 (FourOverSix) checkpoints. Plus their sha: lists.
    longlive2-5b-nvfp4) echo ":longlive2-5b-nvfp4-s4 :longlive2-5b-nvfp4-s2" ;;
    # The six LongLive-Plug LoRA trees. Plus their sha: lists.
    longlive-plug)
      echo "longlive-plug:minimax-h3-few-step longlive-plug:minimax-h3-cfg longlive-plug:wan21-t2v-14b-few-step longlive-plug:wan21-t2v-14b-cfg longlive-plug:wan22-ti2v-5b-few-step longlive-plug:wan22-ti2v-5b-cfg" ;;
    # LingBot-Video MoE 30B-A3B: base + 1080p refiner DiTs, Qwen3-VL, Wan 2.1 VAE
    # (weights-manifest.tsv lingbot-video-moe-30b-a3b; docs/ports/lingbot.md).
    lingbot-moe)
      local l=lingbot-video-moe-30b-a3b
      echo "$l:transformer $l:refiner $l:text_encoder $l:processor $l:vae $l:scheduler" ;;
    # Cosmos3-Super 64B T2V: the MoT transformer, Wan 2.2 VAE, Qwen2 tokenizer
    # (weights-manifest.tsv cosmos3-super; docs/ports/cosmos3.md).
    cosmos3-super)
      echo "cosmos3-super:transformer cosmos3-super:vae cosmos3-super:text_tokenizer cosmos3-super:scheduler" ;;
    # Wan2.2 T2V-A14B: the high-noise (transformer) and low-noise
    # (transformer_2) experts (docs/ports/wan.md "Wan 2.2 T2V-A14B").
    wan22-t2v-a14b)
      echo "$1:transformer $1:transformer_2 $1:vae $1:text_encoder $1:tokenizer $1:scheduler" ;;
    # Wan2.2 I2V-A14B, the two 4-step distilled experts as single files (weights-manifest.tsv); the text encoder,
    # tokenizer and VAE are FastWan2.1's.
    wan22-i2v-a14b-lightx2v-4step)
      echo ":$1/wan2.2_i2v_A14b_high_noise_lightx2v_4step_1030.safetensors :$1/wan2.2_i2v_A14b_low_noise_lightx2v_4step.safetensors fastwan21-1.3b:vae fastwan21-1.3b:text_encoder fastwan21-1.3b:tokenizer" ;;
    # LTX-2.3 official HQ (sol-engine models/ltx23.toml): the ltx23 tree for
    # Gemma, the VAEs and the vocoder, plus Lightricks/LTX-2.3's dev DiT, the
    # distilled LoRA 384 v1.1 and the x2 v1.1 upscaler in ltx23-dev/.
    ltx23-hq)
      echo "$(needs ltx23) :ltx23-dev/ltx-2.3-22b-dev.safetensors :ltx23-dev/ltx-2.3-22b-distilled-lora-384-1.1.safetensors :ltx23-dev/ltx-2.3-spatial-upscaler-x2-1.1.safetensors" ;;
    aux) echo "aux" ;;
    text-fp8) echo "text-fp8" ;;
    dit-prequant) echo "dit-prequant" ;;
    upscalers) echo "upscalers" ;;
    upsampler-local) echo "sha:qwen3-vl-4b-instruct-gguf" ;;
    # MiniMax-H3 Turbo LoRAs (h3-larry-turbo, h3-lightx2v-turbo) on the base tree;
    # docs/ports/h3-turbo-loras.md. Plus their sha: lists.
    h3-turbo-loras)
      echo "$(needs h3-base) h3-turbo-loras:larry/minimax_h3_turbo_4step_ema_ckpt850.safetensors h3-turbo-loras:lightx2v/minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors h3-turbo-loras:lightx2v-v0.1/minimax_h3_fl2v_turbo_4step_v0.1.safetensors" ;;
    # The optional NCII prompt guard (fv-serve [moderation] ncii). Plus its sha: list.
    ncii-guard) echo ":auxiliary/ncii-light-guard/model.safetensors" ;;
    # The avatar-rs roster (zaitrarrio/avatar-rs; weights-manifest.tsv avatar-rs/*): one weight file per tree.
    avatar-rs)
      local a=avatar-rs
      echo ":$a/wav2vec2-base-960h/model.safetensors :$a/whisper-large-v3/model.safetensors :$a/flashhead-1.3b/Model_Pro/diffusion_pytorch_model.safetensors :$a/flashhead-1.3b/Model_Lite/diffusion_pytorch_model.safetensors :$a/avatar-forcing/model.pt :$a/wan22-s2v-14b/diffusion_pytorch_model-00001-of-00004.safetensors :$a/live-avatar/liveavatar.safetensors :$a/chanjing-avatar-14b/diffusion_pytorch_model.safetensors :$a/chanjing-avatar-v2v-5b/diffusion_pytorch_model.safetensors :$a/longcat-video-avatar-1.6/base_model/diffusion_pytorch_model-00001-of-00006.safetensors :$a/kandinsky-s2v-1.0-lite-distill/model/kandinsky_s2v_lite_distill.safetensors :$a/ditto-talkinghead/ditto_pytorch/models/decoder.pth :$a/ampixa-talkinghead/full/decoder.pth :$a/avtr-1/build_artifacts/avtr1.scripted.pt" ;;
    *) return 1 ;;
  esac
}

CELLS=(fasth3-8step fasth3-trim-8step fasth3-trim-8step-nvfp4 fasth3-v2-nvfp4 fasth3-4step-vsa-nvfp4 vdn-h3 vdn-h3-8step h3-base fasth3-4step-vsa fasth3-4step-dense sol-h3 sol-h3-spark h3-ref2va h3-ref2va-turbo ltx25-two-stage ltx23 fastwan21-1.3b
  fastwan-qad-1.3b fastwan-qad-1.3b-sa2 fastwan-qad-fp8-1.3b
  wan22-ti2v-5b fastwan22-ti2v-5b wan21-t2v-14b sfwan21-1.3b mmaudio-44k-v2 fastwan21-1.3b-mmaudio sfwan21-1.3b-mmaudio musetalk-v15 fastwan21-1.3b-musetalk hy15-480-t2v hy15-480-i2v hy15-720-t2v hy15-720-i2v aux text-fp8 dit-prequant upscalers
  ltx25-ic-lora-ingredients ltx25-ref2v ltx25-dev ltx25-extras ltx25-ic-lora-upscaler ltx25-ic-lora-hdr ltx25-lora-slowmo ltx25-int8 ltx25-int4 ltx25-a2v-guided ltx2 longlive-1.3b longlive2-5b longlive2-5b-nvfp4 longlive-plug longlive-rs
  history-forcing-1.3b sana-video-2b-480p wan21-t2v-1.3b wan22-t2v-a14b wan22-i2v-a14b-lightx2v-4step ltx23-hq lingbot-moe cosmos3-super upsampler-local
  h3-turbo-loras ncii-guard avatar-rs)

# BEGIN GENERATED from families/*.toml by control/gen-configs.mjs; do not edit
# variant_trees <variant id> -> the weight trees the variant reads (families/<family>.toml `trees`, as
# weights-manifest.tsv names them; the `variant:<id>` cells), or status 1 for an unknown id.
variant_trees() {
  case "$1" in
    sol-h3) echo "FastH3-4-step-Preview-v1-LoRA h3-base" ;;
    fasth3-4step-vsa) echo "FastH3-4-step-Preview-v1-LoRA h3-base" ;;
    fasth3-4step-vsa-480p-taeh3) echo "FastH3-4-step-Preview-v1-LoRA auxiliary/tae/taeh3.safetensors h3-base" ;;
    fasth3-8step-dense) echo "h3-8step h3-base" ;;
    fasth3-trim-8step) echo "fasth3-trim-8step h3-base" ;;
    fasth3-trim-nvfp4) echo "fasth3-trim-8step fasth3-trim-8step-nvfp4 h3-base" ;;
    fasth3-trim-nvfp4-fast) echo "fasth3-trim-8step fasth3-trim-8step-nvfp4 h3-base" ;;
    fasth3-v2-nvfp4) echo "fasth3-v2-nvfp4 h3-base" ;;
    fasth3-4step-vsa-nvfp4) echo "fasth3-4step-vsa-nvfp4 h3-base" ;;
    h3-larry-turbo) echo "h3-base h3-turbo-loras/larry" ;;
    h3-lightx2v-turbo) echo "h3-base h3-turbo-loras/lightx2v" ;;
    h3-lightx2v-turbo-v01) echo "h3-base h3-turbo-loras/lightx2v-v0.1" ;;
    h3-plug-4step) echo "h3-base longlive-plug/minimax-h3-few-step" ;;
    h3-plug-cfg) echo "h3-base longlive-plug/minimax-h3-cfg" ;;
    vdn-h3) echo "h3-base vdn-h3-stage-b-2000" ;;
    vdn-h3-8step) echo "h3-base vdn-h3-dmd-250-turbo vdn-h3-stage-b-2000" ;;
    h3-ref2v-max) echo "h3-base h3-ref2va" ;;
    h3-ref2v-turbo) echo "h3-base h3-ref2va" ;;
    fasth3-omni-8step) echo "fasth3-omni-8step-v1 h3-base" ;;
    fasth3-v2-nvfp4-taeh3) echo "auxiliary/tae/taeh3.safetensors fasth3-v2-nvfp4 h3-base" ;;
    fasth3-4step-vsa-nvfp4-taeh3) echo "auxiliary/tae/taeh3.safetensors fasth3-4step-vsa-nvfp4 h3-base" ;;
    fasth3-4step-vsa-taeh3) echo "FastH3-4-step-Preview-v1-LoRA auxiliary/tae/taeh3.safetensors h3-base" ;;
    fasth3-omni-8step-taeh3) echo "auxiliary/tae/taeh3.safetensors fasth3-omni-8step-v1 h3-base" ;;
    pika-h3-flex) echo "h3-base pika-h3-flex/fl2va" ;;
    pika-h3-flex-ref2va) echo "h3-base h3-ref2va pika-h3-flex/ref2va" ;;
    h3-regen-2k) echo "h3-base open-h3-regenerate-2k" ;;
    h3-pi-orbitquant-w4a8-2step) echo "h3-base h3-pi-orbitquant-w4a8" ;;
    h3-pi-orbitquant-w4a8-ref2step) echo "h3-base h3-pi-orbitquant-w4a8" ;;
    ltx25-distill-dense) echo "ltx25" ;;
    ltx25-distill-inplace) echo "ltx25" ;;
    ltx25-distill-sol) echo "ltx25" ;;
    ltx25-distill-sol-nvfp4-taehv) echo "auxiliary/tae/taeltx2_3_wide.safetensors ltx25" ;;
    ltx25-ref2v) echo "ltx25 ltx25-ic-lora-ingredients" ;;
    ltx25-a2v-guided) echo "ltx25 ltx25-dev" ;;
    ltx25-distill-graph-nvfp4) echo "ltx25 ltx25-nvfp4" ;;
    wan22-ti2v-5b) echo "wan22-ti2v-5b" ;;
    fastwan22-ti2v-5b) echo "fastwan22-ti2v-5b" ;;
    fastwan22-ti2v-5b-taehv) echo "auxiliary/tae/taew2_2.safetensors fastwan22-ti2v-5b" ;;
    wan14b-plug-4step) echo "longlive-plug/wan21-t2v-14b-cfg longlive-plug/wan21-t2v-14b-few-step wan21-t2v-14b" ;;
    wan22-i2v-a14b-4step) echo "fastwan21-1.3b wan22-i2v-a14b-lightx2v-4step" ;;
    wan22-i2v-a14b-4step-taehv) echo "auxiliary/tae/taew2_1.safetensors fastwan21-1.3b wan22-i2v-a14b-lightx2v-4step" ;;
    fastwan21-1.3b) echo "fastwan21-1.3b" ;;
    fastwan21-1.3b-taehv) echo "auxiliary/tae/taew2_1.safetensors fastwan21-1.3b" ;;
    fastwan-qad-1.3b) echo "auxiliary/tae/taew2_1.safetensors fastwan-qad-1.3b fastwan21-1.3b" ;;
    fastwan-qad-1.3b-sa2) echo "auxiliary/tae/taew2_1.safetensors fastwan-qad-1.3b-sa2 fastwan21-1.3b" ;;
    fastwan-qad-fp8-1.3b) echo "auxiliary/tae/taew2_1.safetensors fastwan-qad-fp8-1.3b fastwan21-1.3b" ;;
    sfwan21-1.3b) echo "auxiliary/tae/taew2_1.safetensors sfwan21-1.3b" ;;
    longlive-1.3b) echo "auxiliary/tae/taew2_1.safetensors longlive-1.3b-safetensors sfwan21-1.3b" ;;
    history-forcing-1.3b) echo "auxiliary/tae/taew2_1.safetensors history-forcing-1.3b-safetensors sfwan21-1.3b" ;;
    *) return 1 ;;
  esac
}
FV_VARIANT_IDS="sol-h3 fasth3-4step-vsa fasth3-4step-vsa-480p-taeh3 fasth3-8step-dense fasth3-trim-8step fasth3-trim-nvfp4 fasth3-trim-nvfp4-fast fasth3-v2-nvfp4 fasth3-4step-vsa-nvfp4 h3-larry-turbo h3-lightx2v-turbo h3-lightx2v-turbo-v01 h3-plug-4step h3-plug-cfg vdn-h3 vdn-h3-8step h3-ref2v-max h3-ref2v-turbo fasth3-omni-8step fasth3-v2-nvfp4-taeh3 fasth3-4step-vsa-nvfp4-taeh3 fasth3-4step-vsa-taeh3 fasth3-omni-8step-taeh3 pika-h3-flex pika-h3-flex-ref2va h3-regen-2k h3-pi-orbitquant-w4a8-2step h3-pi-orbitquant-w4a8-ref2step ltx25-distill-dense ltx25-distill-inplace ltx25-distill-sol ltx25-distill-sol-nvfp4-taehv ltx25-ref2v ltx25-a2v-guided ltx25-distill-graph-nvfp4 wan22-ti2v-5b fastwan22-ti2v-5b fastwan22-ti2v-5b-taehv wan14b-plug-4step wan22-i2v-a14b-4step wan22-i2v-a14b-4step-taehv fastwan21-1.3b fastwan21-1.3b-taehv fastwan-qad-1.3b fastwan-qad-1.3b-sa2 fastwan-qad-fp8-1.3b sfwan21-1.3b longlive-1.3b history-forcing-1.3b"
# END GENERATED

# The weights-sha256.tsv dests a composite cell also checks (sha:<dest>).
sha_dests() {
  case "$1" in
    longlive-1.3b) echo "longlive-1.3b longlive-1.3b-safetensors" ;;
    history-forcing-1.3b) echo "history-forcing-1.3b-safetensors" ;;
    vdn-h3) echo "vdn-h3-stage-b-2000" ;;
    vdn-h3-8step) echo "vdn-h3-stage-b-2000 vdn-h3-dmd-250-turbo" ;;
    longlive2-5b) echo "longlive2-5b" ;;
    longlive2-5b-nvfp4) echo "longlive2-5b-nvfp4-s4 longlive2-5b-nvfp4-s2" ;;
    longlive-plug)
      echo "longlive-plug/minimax-h3-few-step longlive-plug/minimax-h3-cfg longlive-plug/wan21-t2v-14b-few-step longlive-plug/wan21-t2v-14b-cfg longlive-plug/wan22-ti2v-5b-few-step longlive-plug/wan22-ti2v-5b-cfg" ;;
    h3-turbo-loras) echo "h3-turbo-loras/larry h3-turbo-loras/lightx2v h3-turbo-loras/lightx2v-v0.1" ;;
    ncii-guard) echo "auxiliary/ncii-light-guard" ;;
    fasth3-v2-nvfp4|fasth3-4step-vsa-nvfp4) echo "$1" ;;
  esac
}
SHA_LIST="$HERE/weights-sha256.tsv"

if [[ "${1:-}" == "--list" ]]; then
  # The name column as wide as the longest cell name (fastwan21-1.3b-mmaudio,
  # ltx25-ic-lora-ingredients); readers split on whitespace (fv-lab-goldens.sh).
  w=20
  for c in "${CELLS[@]}"; do (( ${#c} > w )) && w=${#c}; done
  for c in "${CELLS[@]}"; do printf '%-*s %s\n' "$w" "$c" "$(needs "$c")"; done
  for c in $FV_VARIANT_IDS; do printf '%-*s %s\n' "$w" "variant:$c" "$(variant_trees "$c")"; done
  if [[ -f "$SHA_LIST" ]]; then
    grep -vE '^[[:space:]]*(#|$)' "$SHA_LIST" | cut -f1 | sort | uniq -c \
      | awk -v w="$w" '{printf "%-" w "s %s files by recorded hash (weights-sha256.tsv)\n", "sha:" $2, $1}'
  fi
  exit 0
fi
(( $# >= 1 )) || { echo "usage: $0 <cell>... | --list" >&2; exit 2; }

fail=0
declare -A checked=()

# shared_file <tree>/<path>: "<tree>/<path> <bytes> <sha256>" of the copy the engine reads in place of a file
# that a published tree's index names but the tree does not carry, because it is byte-identical there; status 1
# for any other file. Only the files listed here may be absent from a tree; the copy is checked in their place:
# a complete safetensors file of the listed size and SHA-256 (the Hub's LFS SHA-256; 0.4 GB read).
#   fasth3-v2-nvfp4, fasth3-4step-vsa-nvfp4: the R2 trees carry vae/ shards 1-2 (the NVFP4 decoder
#   linears), the config and the index; shard 3 equals h3-base's @ 42ed227 and was not published
#   (weights-manifest.tsv, docs/ops/r2-weights.md §15). The H3 loader reads it from h3-base's vae/
#   (crates/fastvideo-cudarc/src/h3/pipeline.rs `completed_vae_files`). Size and LFS SHA-256 are the same
#   in the three Hub repos at their pinned revisions and in h3-8step @ 3da2ddf (Hub API, 2026-10-26).
# The engine fills only these files from the copy (its `SHARED_FILES`, which a test holds to this table, and
# the copy's size at load) and refuses any other missing shard; control/gen-configs.mjs reads this table to
# check that a variant reading such a tree has the copy's tree as its text_weights and in its trees.
H3_VAE_SHARD3=diffusion_pytorch_model-00003-of-00003.safetensors
H3_VAE_SHARD3_SIZE=398539336
H3_VAE_SHARD3_SHA256=c05d6ac4b1a33de372799d708531da6320f6a3ce6d1ce6d895e770988e004a39
shared_file() {
  case "$1" in
    "fasth3-v2-nvfp4/vae/$H3_VAE_SHARD3" | "fasth3-4step-vsa-nvfp4/vae/$H3_VAE_SHARD3")
      echo "h3-base/vae/$H3_VAE_SHARD3 $H3_VAE_SHARD3_SIZE $H3_VAE_SHARD3_SHA256" ;;
    *) return 1 ;;
  esac
}

# The copy of a shared_file: complete, its size and SHA-256 (once per run).
declare -A shared_checked=()
check_shared() {
  local p="$1" size="$2" sha="$3" got rc=0
  [[ -n "${shared_checked[$p]:-}" ]] && return "${shared_checked[$p]}"
  if ! bash "$HERE/verify-safetensors.sh" "$p" >/dev/null 2>&1; then
    echo "  shared copy $p incomplete (not a complete safetensors file)" >&2; rc=1
  elif got="$(wc -c <"$p" | tr -d ' ')"; [[ "$got" != "$size" ]]; then
    echo "  shared copy $p: $got bytes, expected $size" >&2; rc=1
  else
    got="$(sha256sum "$p" | awk '{print $1}')"
    if [[ "$got" != "$sha" ]]; then echo "  shared copy $p: SHA-256 $got, expected $sha" >&2; rc=1; fi
  fi
  shared_checked[$p]=$rc
  return $rc
}

check_index() {
  # Every shard named in an index's weight_map must be present: in its own
  # directory, or for a shared_file at the path of the copy the engine reads.
  local idx="$1" dir shard alt size sha
  dir="$(dirname "$idx")"
  while IFS= read -r shard; do
    [[ -n "$shard" ]] || continue
    [[ -e "$dir/$shard" ]] && continue
    if read -r alt size sha < <(shared_file "${dir#"$W"/}/$shard"); then
      if [[ ! -e "$W/$alt" ]]; then
        echo "  MISSING shard $dir/$shard (listed in $(basename "$idx")): not published in this tree; the engine reads $W/$alt, which is missing" >&2
        return 1
      fi
      check_shared "$W/$alt" "$size" "$sha" || return 1
      echo "  shared shard $dir/$shard: $W/$alt (complete, $size bytes, SHA-256 as recorded; read from there)"
      continue
    fi
    echo "  MISSING shard $dir/$shard (listed in $(basename "$idx"))" >&2
    return 1
  done < <(grep -oE '"[^"]+\.safetensors"' "$idx" | tr -d '"' | sort -u)
}

check_path() {
  local p="$1"
  [[ -n "${checked[$p]:-}" ]] && return "${checked[$p]}"
  local rc=0
  if [[ "$p" == *.safetensors ]]; then
    bash "$HERE/verify-safetensors.sh" "$p" >/dev/null || rc=1
    if [[ "$p" == "$W/$UPSCALER_REL" && -f "$p" ]]; then
      local got
      got="$(wc -c <"$p" | tr -d ' ')"
      if [[ "$got" != "$UPSCALER_SIZE" ]]; then
        echo "  SIZE $p: $got, expected $UPSCALER_SIZE" >&2; rc=1
      elif [[ "$(sha256sum "$p" | awk '{print $1}')" != "$UPSCALER_SHA256" ]]; then
        echo "  SHA256 $p differs from $UPSCALER_SHA256" >&2; rc=1
      fi
    fi
  elif [[ ! -d "$p" ]]; then
    echo "  MISSING dir $p" >&2
    rc=1
  else
    local idx
    while IFS= read -r -d '' idx; do
      check_index "$idx" || rc=1
    done < <(find -L "$p" -name '*.safetensors.index.json' -print0)
    if find -L "$p" -name '*.safetensors' -print -quit | grep -q .; then
      bash "$HERE/verify-safetensors.sh" --dir "$p" >/dev/null || rc=1
    elif ! find -L "$p" -type f -print -quit | grep -q .; then
      echo "  EMPTY dir $p" >&2
      rc=1
    fi
  fi
  checked[$p]=$rc
  return $rc
}

# aux: every auxiliary/ row of weights-manifest.tsv, by size and SHA-256.
check_aux() {
  local rc=0 rel url meta sha size p got n=0
  while IFS=$'\t' read -r rel url meta; do
    sha="${meta#sha256:}"; sha="${sha%% *}"
    size="${meta##*size:}"
    p="$W/$rel"
    n=$((n + 1))
    if [[ ! -f "$p" ]]; then
      echo "  MISSING $p" >&2; rc=1; continue
    fi
    if [[ "$(wc -c <"$p" | tr -d ' ')" != "$size" ]]; then
      echo "  SIZE $p: $(wc -c <"$p" | tr -d ' '), expected $size" >&2; rc=1; continue
    fi
    got="$(sha256sum "$p" | awk '{print $1}')"
    if [[ "$got" != "$sha" ]]; then
      echo "  SHA256 $p: $got, expected $sha" >&2; rc=1
    fi
  done < <(grep -E $'^auxiliary/[^\t]+\turl:' "$HERE/weights-manifest.tsv")
  (( n > 0 )) || { echo "  no auxiliary/ rows in weights-manifest.tsv" >&2; rc=1; }
  return $rc
}

# text-fp8: the E13 trees as written on the US volume and copied to EU
# (docs/gaps/2026-09-27-volume-sync.md). rel<TAB>bytes<TAB>sha256.
FP8_TREES="h3-base/text_encoder_fp8/manifest.json	2965	e5504561d8fcf188c33d9ad9bb282e80bd45693dc087f9ad980034c9ee190a42
h3-base/text_encoder_fp8/model.safetensors	25950724552	c13fab5c3d7225f9582fdc57a6aa6ba83ed8830114fa78340307cfd0b9072c2d
ltx25/text_encoder_fp8/manifest.json	1408	bb5a30499c4e4e647b27a608b11384aa6aaba712534b1d737fcca164adba06db
ltx25/text_encoder_fp8/model.safetensors	12923848536	0615832bb0a0e0b4eabd31a27eb1e674cb7b7dc59534d03889b50fa49eb4ae2f"
check_text_fp8() {
  local rc=0 rel size sha p got
  while IFS=$'\t' read -r rel size sha; do
    p="$W/$rel"
    if [[ ! -f "$p" ]]; then echo "  MISSING $p" >&2; rc=1; continue; fi
    got="$(wc -c <"$p" | tr -d ' ')"
    if [[ "$got" != "$size" ]]; then echo "  SIZE $p: $got, expected $size" >&2; rc=1; continue; fi
    if [[ "$p" == *.safetensors ]]; then
      bash "$HERE/verify-safetensors.sh" "$p" >/dev/null || rc=1
      [[ "${FV_VERIFY_FP8_SHA:-0}" == 1 ]] || continue
    fi
    got="$(sha256sum "$p" | awk '{print $1}')"
    if [[ "$got" != "$sha" ]]; then echo "  SHA256 $p: $got, expected $sha" >&2; rc=1; fi
  done <<<"$FP8_TREES"
  return $rc
}

# dit-prequant: the fast-boot trees as written on EU by `fv-gpucheck
# quantize-dit` (docs/gaps/2026-10-07-fast-boot.md). rel<TAB>bytes<TAB>sha256.
DIT_PREQUANT_TREES="h3-base/transformer_prequant_4step-vsa_mxfp8/manifest.json	3809	e80ec8c23a1e18581eef48c2c0e7d95f181072e0af4eae8c611f0c710945ceee
h3-base/transformer_prequant_4step-vsa_mxfp8/model.safetensors	27288660164	d3dcc7b3ff3b05783cbab37e95cc1c3e8113b750400bc27db14a1a37ae6ddc18
h3-base/transformer_prequant_sol-h3_mxfp8/manifest.json	3809	6dc6db7d53469e8b2b230b36b957e8f7b3aef76a9a0e0cef04c571f90c2aeeef
h3-base/transformer_prequant_sol-h3_mxfp8/model.safetensors	23435142712	cf58b8d2f264509a61df819026b9f63cf1955f6476a5519b8300717cfc7849f3"
check_dit_prequant() {
  local rc=0 rel size sha p got
  while IFS=$'\t' read -r rel size sha; do
    p="$W/$rel"
    if [[ ! -f "$p" ]]; then echo "  MISSING $p" >&2; rc=1; continue; fi
    got="$(wc -c <"$p" | tr -d ' ')"
    if [[ "$got" != "$size" ]]; then echo "  SIZE $p: $got, expected $size" >&2; rc=1; continue; fi
    if [[ "$p" == *.safetensors ]]; then
      bash "$HERE/verify-safetensors.sh" "$p" >/dev/null || rc=1
      [[ "${FV_VERIFY_DIT_SHA:-0}" == 1 ]] || continue
    fi
    got="$(sha256sum "$p" | awk '{print $1}')"
    if [[ "$got" != "$sha" ]]; then echo "  SHA256 $p: $got, expected $sha" >&2; rc=1; fi
  done <<<"$DIT_PREQUANT_TREES"
  return $rc
}

# upscalers: the auxiliary/upscalers/ trees (weights-manifest.tsv Hub rows at
# the revisions pinned there). rel<TAB>bytes<TAB>sha256: the Hub's LFS SHA-256;
# the two small JSON files hashed at the pinned revision.
UPSCALER_TREES="auxiliary/upscalers/seedvr2/seedvr2_ema_3b_fp16.safetensors	6783018808	2fd0e03a3dad24e07086750360727ca437de4ecd456f769856e960ae93e2b304
auxiliary/upscalers/seedvr2/ema_vae_fp16.safetensors	501324814	20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1
auxiliary/upscalers/flashvsr-v1.1/diffusion_pytorch_model_streaming_dmd.safetensors	5676070392	bd28180edcf3446c028e32fc6b731a80bf7e4da2ab4caac3186b9499964d37be
auxiliary/upscalers/flashvsr-v1.1/LQ_proj_in.ckpt	575694948	d6d011cdaaba6a52645086caa08fa04124e746f6ca568140a24007591142bfd2
auxiliary/upscalers/flashvsr-v1.1/TCDecoder.ckpt	189018333	e224bdcf2f52745cbf4d393ff5374c2ba09e90285d5d19062d2bf63b915b6161
auxiliary/upscalers/flashvsr-v1.1/Wan2.1_VAE.pth	507609880	38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981
auxiliary/upscalers/flashvsr-v1.1/config.json	30	2c51a6dc7dfcb5aaef299c6c2e1d25b870666760713f54ca6287c022ff189bd1
auxiliary/upscalers/flashvsr-v1.1/model_index.json	73	85be89792ac836177eba736bce70ea44b034cf18bf5d527e40e8a4a5299e73b6"
check_upscalers() {
  local rc=0 rel size sha p got d
  for d in seedvr2 flashvsr-v1.1; do
    [[ -f "$W/auxiliary/upscalers/$d/.complete" ]] || { echo "  NO MARKER $W/auxiliary/upscalers/$d/.complete" >&2; rc=1; }
  done
  while IFS=$'\t' read -r rel size sha; do
    p="$W/$rel"
    if [[ ! -f "$p" ]]; then echo "  MISSING $p" >&2; rc=1; continue; fi
    got="$(wc -c <"$p" | tr -d ' ')"
    if [[ "$got" != "$size" ]]; then echo "  SIZE $p: $got, expected $size" >&2; rc=1; continue; fi
    got="$(sha256sum "$p" | awk '{print $1}')"
    if [[ "$got" != "$sha" ]]; then echo "  SHA256 $p: $got, expected $sha" >&2; rc=1; fi
  done <<<"$UPSCALER_TREES"
  return $rc
}

# sha:<dest>: every weights-sha256.tsv row of <dest>, by size and hash.
check_sha_list() {
  local want="$1" rc=0 dest rel size hash algo hex p got n=0
  [[ -f "$SHA_LIST" ]] || { echo "  no $SHA_LIST" >&2; return 1; }
  while IFS=$'\t' read -r dest rel size hash; do
    [[ "$dest" == "$want" ]] || continue
    n=$((n + 1))
    algo="${hash%%:*}"; hex="${hash#*:}"
    p="$W/$dest/$rel"
    if [[ ! -f "$p" ]]; then echo "  MISSING $p" >&2; rc=1; continue; fi
    got="$(wc -c <"$p" | tr -d ' ')"
    if [[ "$size" != "-" && "$got" != "$size" ]]; then echo "  SIZE $p: $got, expected $size" >&2; rc=1; continue; fi
    case "$algo" in
      sha256) got="$(sha256sum "$p" | awk '{print $1}')" ;;
      md5) got="$(md5sum "$p" | awk '{print $1}')" ;;
      *) echo "  unknown hash $algo for $p" >&2; rc=1; continue ;;
    esac
    # hex may list per-volume alternatives as a|b (a derived file whose bytes
    # differ by volume only in safetensors metadata order; weights-sha256.tsv says which).
    if [[ "|$hex|" != *"|$got|"* ]]; then echo "  ${algo^^} $p: $got, expected $hex" >&2; rc=1; fi
  done < <(grep -vE '^[[:space:]]*(#|$)' "$SHA_LIST")
  (( n > 0 )) || { echo "  no weights-sha256.tsv rows for $want" >&2; rc=1; }
  return $rc
}

for cell in "$@"; do
  if [[ "$cell" == variant:* ]]; then
    trees="$(variant_trees "${cell#variant:}")" || { echo "unknown variant ${cell#variant:} (see --list)" >&2; exit 2; }
    cell_rc=0
    for t in $trees; do check_path "$W/$t" || cell_rc=1; done
    if (( cell_rc == 0 )); then echo "weights ok: $cell"; else echo "weights INCOMPLETE: $cell" >&2; fail=1; fi
    continue
  fi
  if [[ "$cell" == sha:* ]]; then
    if check_sha_list "${cell#sha:}"; then echo "weights ok: $cell"; else echo "weights INCOMPLETE: $cell" >&2; fail=1; fi
    continue
  fi
  if [[ "$cell" == upsampler-local ]]; then
    if check_sha_list qwen3-vl-4b-instruct-gguf; then echo "weights ok: upsampler-local"; else echo "weights INCOMPLETE: upsampler-local" >&2; fail=1; fi
    continue
  fi
  if [[ "$cell" == upscalers ]]; then
    if check_upscalers; then echo "weights ok: upscalers"; else echo "weights INCOMPLETE: upscalers" >&2; fail=1; fi
    continue
  fi
  if [[ "$cell" == dit-prequant ]]; then
    if check_dit_prequant; then echo "weights ok: dit-prequant"; else echo "weights INCOMPLETE: dit-prequant" >&2; fail=1; fi
    continue
  fi
  if [[ "$cell" == text-fp8 ]]; then
    if check_text_fp8; then echo "weights ok: text-fp8"; else echo "weights INCOMPLETE: text-fp8" >&2; fail=1; fi
    continue
  fi
  if [[ "$cell" == aux ]]; then
    if check_aux; then echo "weights ok: aux"; else echo "weights INCOMPLETE: aux" >&2; fail=1; fi
    continue
  fi
  reqs="$(needs "$cell")" || { echo "unknown cell $cell (see --list)" >&2; exit 2; }
  cell_rc=0
  for r in $reqs; do
    root="${r%%:*}"
    comp="${r#*:}"
    p="$W/${root:+$root/}$comp"
    check_path "$p" || cell_rc=1
  done
  for d in $(sha_dests "$cell"); do
    check_sha_list "$d" || cell_rc=1
  done
  if (( cell_rc == 0 )); then
    echo "weights ok: $cell"
  else
    echo "weights INCOMPLETE: $cell" >&2
    fail=1
  fi
done
exit $fail
