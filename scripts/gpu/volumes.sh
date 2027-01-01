# shellcheck shell=bash disable=SC2034 # the variables are read by the scripts that source this
# The Runpod weights network volumes (CLAUDE.md, docs/ops/runpod-volumes.md).
# Sourced by the Runpod scripts; defines variables and functions only.
#
# EU only (owner decision, 2026-10-06): Runpod deleted the US volume
# (s2k01690bi, fv-weights-b200-us, US-CA-2) on about 2026-10-05 while the
# account balance was negative. Every default is EU, and asking for the US
# volume or region fails with FV_US_GONE instead of mounting a missing volume.
#
# To bring US back after a rebuild (docs/ops/runpod-volumes.md §5,
# scripts/gpu/rebuild-volume.sh us): set FV_US_VOLUME_ID (and
# FV_US_VOLUME_NAME) below to the new volume. That one change re-enables the
# `us` region everywhere that sources this file. (fv-control has the same
# switch: US_VOLUME_ID in control/src/cluster/regions.ts.)

# EU (owner decision 2026-10-13, "eu volume - reduce to 500 gb plan"): fv-weights-h3-ltx-500 in EU-RO-1, H3 + LTX
# trees (FV_EU_VOLUME_TREES); everything else comes from R2 (weights_source r2). Grown to 1000 GB by 2026-11-24
# and 1800 GB by 2026-12-14 (Runpod API; 1.4 TB used that day; the Runpod name kept its "500"), 1910 GB on
# 2027-01-01 (1797.5 GB were used). It replaced jg48s6o1w0 (fv-weights-h3-ltx-hy, 2000 GB, EUR-IS-1; Runpod no
# longer creates volumes there), deleted 2026-10-13 (docs/ops/runpod-volumes.md §0).
FV_EU_VOLUME_ID=bz0ofkfx45
FV_EU_VOLUME_NAME=fv-weights-h3-ltx-500
FV_EU_DC=EU-RO-1
FV_EU_GPUS="NVIDIA RTX PRO 6000 Blackwell Server Edition"
# The trees on the EU volume that r2-fill-volume.sh wrote from R2 and compared (785.5 GB in weights-r2.tsv, h3-8step included):
# 13 on 2026-10-13, and on 2026-11-24 (owner decision, "yes, let's fill the gap") the 8 trees the h3-family
# preset still lacked (163.3 GB; docs/ops/runpod-volumes.md §0b). control/src/volumes.ts EU_TREES holds the
# same list (a unit test compares them). fasth3-trim-8step-nvfp4 and h3-8step were put there by other work and
# compared with their R2 manifests on 2026-11-24 (equal). ltx25-int8 / ltx25-int4 (2026-12-11, owner request "go ahead
# with both"): written by the pod that made them (temporary name, sha256sum -c of their sha256.txt, rename), the
# same bytes as their R2 revision 7f997a5-20261211. The volume also carries trees outside this list
# (h3-8step-mxfp8, fasth3-omni-8step-v1, open-h3-regenerate-2k, pika-h3-flex, inventoried 2026-11-24), which
# have no R2 manifest to compare with. 2026-12-14 (owner request "make sure all weights are published"; h3-rs
# docs/runs/2026-12-14-runpod-pro6000-adaln-tables): fasth3-omni-8step-v1's 21 files checked against the Hub's
# SHA-256 (weights-sha256.tsv), and the four quantized FastH3 releases written from R2 (temporary name, every
# file against its sha256.txt read back from the volume, rename).
# 2027-01-01 (owner request "save the I2V weights to the shared runpod volume"): wan22-i2v-a14b-lightx2v-4step, written by
# fetch-hub-tree.py and checked against the Hub's SHA-256; outside this list too (a Wan tree); on R2
# at the same revision since the same day.
FV_EU_VOLUME_TREES="h3-base h3-base/text_encoder_fp8 h3-base/transformer_prequant_4step-vsa_mxfp8 \
h3-base/transformer_prequant_sol-h3_mxfp8 FastH3-4-step-Preview-v1-LoRA h3-ref2va ltx25 ltx25-dev \
ltx25-ic-lora-ingredients upscaler h3-to-ltx auxiliary/tae auxiliary/lpips \
fasth3-4step-vsa-nvfp4 fasth3-v2-nvfp4 fasth3-trim-8step vdn-h3-stage-b-2000 vdn-h3-dmd-250-turbo \
h3-turbo-loras/larry h3-turbo-loras/lightx2v h3-turbo-loras/lightx2v-v0.1 fasth3-trim-8step-nvfp4 h3-8step \
ltx25-int8 ltx25-int4 fasth3-omni-8step-v1 fasth3-trim-8step-fp8 fasth3-qad-v2 fasth3-omni-fp8 \
fasth3-omni-nvfp4-qad"

# avatar-rs (zaitrarrio/avatar-rs; owner decision 2026-12-08, "store to R2 and shared runpod volume"): the 13
# avatar trees published in R2 (weights-r2.tsv) that the EU volume is to carry under weights/avatar-rs/. Not yet
# written there (another account's pod held the volume and the balance was under the $8 floor on 2026-12-08):
#   FV_FILL_TREES="$FV_EU_AVATAR_TREES" FV_FILL_SCRIPTS_REF=<pushed ref> r2-fill-volume.sh up bz0ofkfx45 fill
# Once filled and compared, they move into FV_EU_VOLUME_TREES (and control/src/volumes.ts EU_TREES).
FV_EU_AVATAR_TREES="avatar-rs/wav2vec2-base-960h avatar-rs/whisper-large-v3 avatar-rs/flashhead-1.3b \
avatar-rs/avatar-forcing avatar-rs/wan22-s2v-14b avatar-rs/live-avatar avatar-rs/chanjing-avatar-14b \
avatar-rs/chanjing-avatar-v2v-5b avatar-rs/longcat-video-avatar-1.6 avatar-rs/kandinsky-s2v-1.0-lite-distill \
avatar-rs/ditto-talkinghead avatar-rs/ampixa-talkinghead avatar-rs/avtr-1"

FV_US_VOLUME_ID=""   # empty = US unavailable (was s2k01690bi, deleted)
FV_US_VOLUME_NAME="" # empty = US unavailable (was fv-weights-b200-us, deleted)
FV_US_DC=US-CA-2
FV_US_GPUS="NVIDIA H100 80GB HBM3,NVIDIA H100 NVL,NVIDIA H200"

# The deleted US volume: refused by id always, by name while US is unset.
FV_US_DELETED_VOLUME_ID=s2k01690bi
FV_US_DELETED_VOLUME_NAME=fv-weights-b200-us
FV_US_GONE="US weights volume deleted 2026-10; EU only, see docs/ops/runpod-volumes.md"

fv_us_gone() { printf '[%s] FATAL: %s\n' "$(date -u +%H:%M:%S)" "$FV_US_GONE" >&2; exit 2; }

# fv_us_available: true when a US volume is configured.
fv_us_available() { [[ -n "$FV_US_VOLUME_ID" ]]; }

# fv_check_volume <id or name>...: exit 2 with FV_US_GONE when any argument
# names the deleted US volume (or the US volume while it is unset).
fv_check_volume() {
  local v
  for v in "$@"; do
    [[ "$v" == "$FV_US_DELETED_VOLUME_ID" ]] && fv_us_gone
    if ! fv_us_available && [[ "$v" == "$FV_US_DELETED_VOLUME_NAME" ]]; then fv_us_gone; fi
  done
  return 0
}

# fv_check_regions <region>...: exit 2 on us while it is unavailable, or on an
# unknown region. Accepts words or one space-separated string.
fv_check_regions() {
  local r
  # shellcheck disable=SC2068 # split a "eu us" string into words on purpose
  for r in $@; do
    case "$r" in
      eu) ;;
      us) fv_us_available || fv_us_gone ;;
      *) printf '[%s] FATAL: unknown region %s (eu%s)\n' "$(date -u +%H:%M:%S)" "$r" "$(fv_us_available && echo ', us')" >&2; exit 2 ;;
    esac
  done
}

# fv_region_volume / fv_region_dc / fv_region_gpus <eu|us>: the region's
# volume id, data centre and GPU list (comma separated). us while it is
# unavailable exits 2 with FV_US_GONE.
fv_region_volume() { fv_check_regions "$1"; case $1 in eu) echo "$FV_EU_VOLUME_ID" ;; us) echo "$FV_US_VOLUME_ID" ;; esac; }
fv_region_dc() { fv_check_regions "$1"; case $1 in eu) echo "$FV_EU_DC" ;; us) echo "$FV_US_DC" ;; esac; }
fv_region_gpus() { fv_check_regions "$1"; case $1 in eu) echo "$FV_EU_GPUS" ;; us) echo "$FV_US_GPUS" ;; esac; }
