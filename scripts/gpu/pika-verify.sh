#!/usr/bin/env bash
# Pika H3 Flex GKE verification (lane 1; docs/ports/pika-integration.md).
# Runs inside the gpucheck runtime image on one RTX PRO 6000 (96 GB).
# Weights: /weights cache (gs://gia-os-509918-fastvideo-weights/weights/)
# with trees h3-base, h3-ref2va, pika-h3-flex/{fl2va,ref2va}; missing
# adapter files are fetched from HF (Pika-Labs/Pika-H3-Flex) and
# SHA-256-checked. Outputs land incrementally in /out/<case>/ plus
# /out/metrics.json rewritten after every case, so a TTL kill still
# leaves uploadable evidence. Order: smoke first, then the matrix.
# Budget: designed to finish well inside 2 h; each case is timed and a
# case failure never aborts the rest (set +e per case).
set -u
W="${WEIGHTS:-/weights}"
OUT="${OUT:-/out}"
BIN="${FV_GPUCHECK:-fv-gpucheck}"
CLI="${FASTVIDEO_CLI:-fastvideo}"
SEED="${SEED:-1024}"
mkdir -p "$OUT"
METRICS="$OUT/metrics.json"
echo '{"lane":"pika-h3-flex","cases":[]}' > "$METRICS"

log() { echo "[pika-verify $(date -u +%H:%M:%S)] $*"; }

# ---- stage adapters -------------------------------------------------------
stage_adapter() { # task sha256
  local task="$1" sha="$2" dst="$W/pika-h3-flex/$1/adapter.safetensors"
  if [ -f "$dst" ]; then log "adapter $task present"; else
    log "fetching adapter $task from HF"
    mkdir -p "$(dirname "$dst")"
    curl -fL --retry 3 -o "$dst.part" \
      "https://huggingface.co/Pika-Labs/Pika-H3-Flex/resolve/main/$task/adapter.safetensors" \
      && mv "$dst.part" "$dst"
    curl -fsL -o "$(dirname "$dst")/manifest.json" \
      "https://huggingface.co/Pika-Labs/Pika-H3-Flex/raw/main/$task/manifest.json" || true
  fi
  echo "$sha  $dst" | sha256sum -c - || { log "SHA MISMATCH $task"; return 1; }
}
stage_adapter fl2va 8ed6115d647ab11c1b38d04e63c4c6e1594128ae312f7b5635cd50563b7b9327
stage_adapter ref2va eef684ba1258f0cdbbbda6128188ad2688417f2eb17ff875375e74a32b6d61b5
for t in h3-base h3-ref2va; do
  [ -d "$W/$t" ] || log "WARNING: tree $W/$t missing (stage from GCS cache first)"
done
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$OUT/gpu.txt" 2>&1 || true

PROMPT='A man in his thirties talking to the camera in a bright living room, medium close-up, natural expressions and hand gestures, soft window light. He says: <d>Hello, this was generated entirely in Rust.</d>'

record() { # name status seconds extra-json-file
  python3 - "$METRICS" "$1" "$2" "$3" "${4:-}" <<'PY'
import json, sys
path, name, status, secs, extra = sys.argv[1:6]
d = json.load(open(path))
entry = {"case": name, "status": status, "wall_s": float(secs)}
if extra:
    try: entry["probe"] = json.load(open(extra))
    except Exception as e: entry["probe_error"] = str(e)
d["cases"] = [c for c in d["cases"] if c["case"] != name] + [entry]
json.dump(d, open(path, "w"), indent=1)
PY
}

probe() { # case dir: ffprobe + frames + audio stats into probe.json
  local dir="$1" mp4
  mp4=$(find "$dir" -name '*.mp4' | head -n1)
  [ -n "$mp4" ] || return 1
  ffprobe -v error -count_frames -select_streams v:0 \
    -show_entries stream=width,height,avg_frame_rate,nb_read_frames,codec_name \
    -show_entries format=duration -of json "$mp4" > "$dir/probe-video.json"
  ffprobe -v error -select_streams a:0 \
    -show_entries stream=codec_name,sample_rate,channels -of json "$mp4" \
    > "$dir/probe-audio.json" || true
  ffmpeg -v error -y -i "$mp4" -vf "select='eq(n\,0)+eq(n\,60)+eq(n\,120)',tile=3x1" \
    -frames:v 1 "$dir/frames-strip.png" || true
  python3 - "$dir" <<'PY'
import json, sys, os
d = sys.argv[1]
out = {}
for k in ("probe-video", "probe-audio"):
    p = os.path.join(d, k + ".json")
    if os.path.exists(p): out[k] = json.load(open(p))
json.dump(out, open(os.path.join(d, "probe.json"), "w"), indent=1)
PY
}

run_case() { # name command...
  local name="$1"; shift
  local dir="$OUT/$name"; mkdir -p "$dir"
  log "case $name: $*"
  local t0=$SECONDS
  ( "$@" ) > "$dir/run.log" 2>&1
  local rc=$? secs=$((SECONDS - t0))
  grep -E "pika-h3-flex|lora mode|contract:" "$dir/run.log" | head -n 5 || true
  if [ $rc -eq 0 ] && probe "$dir"; then
    record "$name" ok "$secs" "$dir/probe.json"; log "case $name OK ${secs}s"
  else
    record "$name" "fail rc=$rc" "$secs" ""; log "case $name FAIL rc=$rc ${secs}s (see $dir/run.log)"
  fi
}

# ---- 1. smoke: served variant through the engine (gold canvas) ------------
run_case smoke-engine-t2va-768p \
  "$BIN" --keep-going --mode fast --techniques h3/pika_h3_flex_dense \
  engine --model pika-h3-flex --weights-root "$W" --prompt "$PROMPT" \
  --seed "$SEED" --width 1344 --height 768 --num-frames 124 \
  --clip-out "$OUT/smoke-engine-t2va-768p/out"

# ---- 2. T2VA matrix via h3 gen ---------------------------------------------
gen() { # name height width seconds
  run_case "$1" "$BIN" --techniques h3/pika_h3_flex_dense h3 gen \
    --weights "$W/h3-base" --h3-recipe pika-h3-flex --prompt "$PROMPT" \
    --seed "$SEED" --height "$2" --width "$3" --seconds "$4" \
    --clip-dir "$OUT/$1/clip"
}
gen t2va-480p-16x9-5s 480 832 5
gen t2va-768p-9x16-10s 1344 768 10
gen t2va-480p-1x1-15s 480 480 15
gen t2va-768p-21x9-5s 672 1536 5

# ---- 3. endpoint tasks via the CLI -----------------------------------------
# Fixture frames: first/last stills extracted from the smoke clip if it
# succeeded; else solid-colour PNGs (conditioning still exercised).
FIX="$OUT/fixtures"; mkdir -p "$FIX"
SMOKE_MP4=$(find "$OUT/smoke-engine-t2va-768p" -name '*.mp4' | head -n1)
if [ -n "${SMOKE_MP4:-}" ]; then
  ffmpeg -v error -y -i "$SMOKE_MP4" -frames:v 1 "$FIX/first.png"
  ffmpeg -v error -y -sseof -0.1 -i "$SMOKE_MP4" -frames:v 1 "$FIX/last.png"
else
  ffmpeg -v error -y -f lavfi -i color=c=steelblue:s=1344x768 -frames:v 1 "$FIX/first.png"
  ffmpeg -v error -y -f lavfi -i color=c=darkorange:s=1344x768 -frames:v 1 "$FIX/last.png"
fi
cli() { # name extra-args...
  local name="$1"; shift
  run_case "$name" "$CLI" generate --model MiniMaxAI/MiniMax-H3 \
    --weights "$W/h3-base" --h3-recipe pika-h3-flex --prompt "$PROMPT" \
    --seed "$SEED" --height 768 --width 1344 --frames 124 --save-mp4 \
    --output "$OUT/$name/frames" "$@"
}
cli i2va-768p-5s --image "$FIX/first.png"
cli l2va-768p-5s --last-image "$FIX/last.png"
cli fl2va-768p-5s --image "$FIX/first.png" --last-image "$FIX/last.png"

# ---- 4. Ref2VA --------------------------------------------------------------
run_case ref2va-768p-5s "$BIN" --techniques h3/pika_h3_flex_ref2va_dense h3 gen \
  --weights "$W/h3-base" --ref-root "$W/h3-ref2va" \
  --h3-recipe pika-h3-flex-ref2va --prompt "$PROMPT" --seed "$SEED" \
  --height 768 --width 1344 --seconds 5 \
  --ref "$FIX/first.png" --clip-dir "$OUT/ref2va-768p-5s/clip"

# ---- 5. branch vs merge sanity + negative checks ----------------------------
run_case merge-mode-t2va-480p \
  env FASTVIDEO_H3_LORA_BRANCH=0 "$BIN" --techniques h3/pika_h3_flex_dense h3 gen \
  --weights "$W/h3-base" --h3-recipe pika-h3-flex --prompt "$PROMPT" \
  --seed "$SEED" --height 480 --width 832 --seconds 5 \
  --clip-dir "$OUT/merge-mode-t2va-480p/clip"

# Recipe/trunk mismatch must refuse (fast, before generation).
t0=$SECONDS
"$BIN" --techniques h3/pika_h3_flex_dense h3 gen --weights "$W/h3-base" \
  --ref-root "$W/h3-ref2va" --h3-recipe pika-h3-flex --prompt x \
  --ref "$FIX/first.png" --clip-dir "$OUT/neg-trunk/clip" \
  > "$OUT/neg-trunk.log" 2>&1
if grep -q "not Ref2VA" "$OUT/neg-trunk.log"; then
  record neg-trunk-mismatch ok $((SECONDS - t0)) ""
else
  record neg-trunk-mismatch "fail: mismatch not refused" $((SECONDS - t0)) ""
fi

# ---- 6. oracle (optional): h3-rs pika-flex, same prompt/seed/canvas -------
# Set H3RS_BIN + H3RS_WEIGHTS (its variant dir with fl2va/ ref2va/) in the
# job spec if the h3-rs binary is staged; otherwise recorded as skipped.
if [ -n "${H3RS_BIN:-}" ] && [ -x "${H3RS_BIN:-}" ]; then
  run_case oracle-h3rs-fl2va "$H3RS_BIN" --variant pika-flex     --variant-dir "${H3RS_WEIGHTS:-$W/pika-h3-flex}" --task t2va     --prompt "$PROMPT" --seed "$SEED" --width 1344 --height 768     --seconds 5 --out "$OUT/oracle-h3rs-fl2va/clip.mp4"
else
  record oracle-h3rs-fl2va "skipped: H3RS_BIN not staged" 0 ""
fi

log "done; metrics at $METRICS"
cat "$METRICS"
