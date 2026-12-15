#!/usr/bin/env bash
# Open-H3-Regenerate-2K GKE verification (docs/ports/regen2k-integration.md).
#
# Front-loads ONE complete 768p draft -> 2560x1440 case with timing/memory
# capture, ffprobe + frames and metrics.json, before any matrix. Reference
# cost (h3-rs, RTX PRO 6000 Server Edition): ~450 s per regen run; this
# script is budgeted well inside 2 h on one RTX PRO 6000 Spot.
#
#   WEIGHTS=/weights OUT=/out scripts/gpu/regen2k-verify.sh
#
# WEIGHTS holds the GCS-cached trees: h3-base/ and open-h3-regenerate-2k/
# (lora/, latent_upsampler/, adaln_t_table.bin). OUT receives incremental
# outputs; metrics.json is written after the first case and updated after
# every later arm, so a TTL kill still leaves the evidence.
#
# Env: FV_GPUCHECK (default: fv-gpucheck on PATH), DRAFT (a staged
# 1344x768x121 draft video; default: generate one with h3-plug-4step),
# ORACLE_CLIP (optional h3-rs regen-2k clip for comparison), PROMPT, SEED,
# ARMS (default "branch"; may add "merged portrait twostep").
set -uo pipefail

WEIGHTS="${WEIGHTS:-/weights}"
OUT="${OUT:-/out}"
FV_GPUCHECK="${FV_GPUCHECK:-fv-gpucheck}"
PROMPT="${PROMPT:-A man in his thirties talking to the camera in a bright living room, medium close-up, natural expressions and hand gestures, soft window light. He says: <d>Hello, this was generated entirely in Rust.</d>}"
SEED="${SEED:-1024}"
ARMS="${ARMS:-branch}"
mkdir -p "$OUT/frames" "$OUT/logs"
METRICS="$OUT/metrics.json"
START_S=$(date +%s)

log() { echo "[regen2k-verify +$(( $(date +%s) - START_S ))s] $*"; }

# --- weights gate (fail before GPU time is spent) ---------------------------
fail=0
for f in \
  "$WEIGHTS/h3-base/transformer/config.json" \
  "$WEIGHTS/open-h3-regenerate-2k/lora/open_h3_regenerate_2k_lora.safetensors" \
  "$WEIGHTS/open-h3-regenerate-2k/lora/sharp_curve_branches.safetensors" \
  "$WEIGHTS/open-h3-regenerate-2k/latent_upsampler/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors" \
  "$WEIGHTS/open-h3-regenerate-2k/adaln_t_table.bin"; do
  [ -f "$f" ] || { log "MISSING $f"; fail=1; }
done
[ "$fail" = 0 ] || { log "weights incomplete; stage per docs/ports/regen2k-integration.md"; exit 2; }
export FASTVIDEO_H3_REGEN_ROOT="$WEIGHTS/open-h3-regenerate-2k"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$OUT/logs/gpu.txt" || true

# Peak-memory sampler for the whole script.
( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$OUT/logs/mem-mib.txt" 2>/dev/null; sleep 5; done ) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null || true' EXIT

metrics() { # metrics <json-fragment-file>
  python3 - "$METRICS" "$1" <<'PY'
import json, os, sys
path, frag = sys.argv[1], sys.argv[2]
doc = json.load(open(path)) if os.path.exists(path) else {"variant": "h3-regen-2k", "arms": {}}
doc.update(json.load(open(frag)))
json.dump(doc, open(path, "w"), indent=2)
PY
}

probe() { # probe <clip> <arm>
  ffprobe -v error -select_streams v:0 \
    -show_entries stream=width,height,r_frame_rate,nb_frames,codec_name \
    -show_entries format=duration -of json "$1" > "$OUT/logs/$2-ffprobe.json" || true
  for t in 0 2.5 4.9; do
    ffmpeg -v error -y -ss "$t" -i "$1" -frames:v 1 "$OUT/frames/$2-$t.png" || true
  done
  # 1:1 centre crop: the 16-pixel grid check.
  ffmpeg -v error -y -ss 2.5 -i "$1" -frames:v 1 -vf "crop=640:360" "$OUT/frames/$2-crop-640x360.png" || true
}

run_arm() { # run_arm <arm> <draft> <height> <width> [env...]
  local arm="$1" draft="$2" h="$3" w="$4"; shift 4
  local dir="$OUT/$arm"; mkdir -p "$dir"
  log "arm $arm: draft=$draft -> ${w}x${h}"
  local t0; t0=$(date +%s)
  # NOTE: --draft-video is the pending generate-entry flag
  # (docs/ports/regen2k-integration.md "Remaining implementation" 1/3);
  # until it lands this arm fails fast and the log says so.
  env "$@" "$FV_GPUCHECK" --keep-going --mode fast --techniques h3/regen_2k_dense \
    h3 gen --weights "$WEIGHTS/h3-base" --h3-recipe h3-regen-2k --dense \
    --height "$h" --width "$w" --num-frames 124 \
    --draft-video "$draft" --prompt "$PROMPT" --seed "$SEED" \
    --text-encoder auto --text-weights "$WEIGHTS/h3-base" \
    --clip-dir "$dir/frames" > "$dir/run.log" 2>&1
  local rc=$? dt=$(( $(date +%s) - t0 ))
  local clip; clip=$(ls "$dir"/*.mp4 "$dir"/frames/*.mp4 2>/dev/null | head -1)
  [ -n "$clip" ] && probe "$clip" "$arm"
  python3 - "$arm" "$rc" "$dt" "$clip" "$OUT/logs/mem-mib.txt" > "$OUT/logs/$arm.json" <<'PY'
import json, sys
arm, rc, dt, clip, mem = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
peak = 0
try: peak = max(int(x) for x in open(mem) if x.strip())
except Exception: pass
print(json.dumps({"arms": {arm: {"exit": rc, "wall_s": dt, "clip": clip or None,
                                 "peak_mib_sampled": peak}}}))
PY
  metrics "$OUT/logs/$arm.json"
  log "arm $arm done rc=$rc wall=${dt}s clip=${clip:-none}"
  [ "$rc" = 0 ] && [ -n "$clip" ]
}

# --- draft ------------------------------------------------------------------
DRAFT="${DRAFT:-}"
if [ -z "$DRAFT" ]; then
  log "generating 768p draft with h3-plug-4step (1344x768, 121 frames)"
  mkdir -p "$OUT/draft"
  "$FV_GPUCHECK" --keep-going --mode fast --techniques h3/plug_h3_4step_dense \
    h3 gen --weights "$WEIGHTS/h3-base" --h3-recipe h3-plug-4step --dense \
    --height 768 --width 1344 --num-frames 124 \
    --prompt "$PROMPT" --seed "$SEED" \
    --text-encoder auto --text-weights "$WEIGHTS/h3-base" \
    --clip-dir "$OUT/draft/frames" > "$OUT/draft/run.log" 2>&1
  DRAFT=$(ls "$OUT"/draft/*.mp4 "$OUT"/draft/frames/*.mp4 2>/dev/null | head -1)
  [ -n "$DRAFT" ] || { log "draft generation failed; see $OUT/draft/run.log"; exit 3; }
fi
log "draft: $DRAFT"
probe "$DRAFT" draft

# --- FIRST: one complete draft -> 2K case ------------------------------------
run_arm branch "$DRAFT" 1440 2560 || { log "first case failed; stopping before any matrix"; exit 4; }

# --- oracle comparison vs h3-rs (if staged) ---------------------------------
if [ -n "${ORACLE_CLIP:-}" ] && [ -f "${ORACLE_CLIP:-}" ]; then
  log "oracle comparison vs $ORACLE_CLIP"
  probe "$ORACLE_CLIP" oracle
  CLIP=$(ls "$OUT"/branch/*.mp4 "$OUT"/branch/frames/*.mp4 2>/dev/null | head -1)
  ffmpeg -v info -i "$CLIP" -i "$ORACLE_CLIP" -lavfi psnr -f null - \
    > "$OUT/logs/oracle-psnr.log" 2>&1 || true
  grep -o "average:[0-9.]*" "$OUT/logs/oracle-psnr.log" | tail -1 > "$OUT/logs/oracle-psnr.txt" || true
else
  log "no ORACLE_CLIP staged; oracle comparison recorded as absent in metrics"
  echo '{"oracle": null}' > "$OUT/logs/oracle.json"; metrics "$OUT/logs/oracle.json"
fi

# --- later arms, only after the first case passed ---------------------------
for arm in $ARMS; do
  case "$arm" in
    branch) ;;  # already done, first
    merged)   run_arm merged "$DRAFT" 1440 2560 FASTVIDEO_H3_LORA_BRANCH=0 || true ;;
    portrait) run_arm portrait "$DRAFT" 2560 1440 || true ;;
    twostep)  log "twostep arm needs the steps knob (integration); skipped" ;;
    *) log "unknown arm $arm" ;;
  esac
done

log "done in $(( $(date +%s) - START_S ))s; metrics at $METRICS"
cat "$METRICS"
