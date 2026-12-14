#!/usr/bin/env bash
# FastH3 Omni on one GPU pod with no volume (docs/runs/2026-12-14-runpod-pro6000-fasth3-omni):
# run by the build-pod server (scripts/dev/build-pod-server.py) on a GPU pod
# started from the build base image, as `bash scripts/gpu/omni-pod.sh PHASE`.
#
# Phases (each idempotent; outputs under $CARGO_TARGET_DIR/omni-out):
#   setup   cuBLAS 13.8 + ffmpeg, nvidia-smi facts (card, driver, power limit)
#   fetch   h3-base from R2 (r2-weights.py plan with the pod's read key +
#           r2-fetch.py; the plan's URLs never printed) and FastH3 Omni's tree
#           from the Hub at the pinned revision (weights-revisions.tsv), every
#           file checked against weights-sha256.tsv before the rename
#   build   fv-gpucheck release (cuda)
#   test    the H3 unit tests on the device (VSA segment plan vs the oracle,
#           PDD heads, contract parsing)
#   run     two clips: an image reference, then the image plus the first
#           clip as a reference video (the reference-region VSA path)
#   pack    omni-out.tar (logs, benchmark.json, mp4, wav, a few frames)
set -euo pipefail
cd "$(dirname "$0")/../.."
PHASE="${1:-all}"
W="${FV_OMNI_WEIGHTS:-/root/omni-weights}"
OUT="${CARGO_TARGET_DIR:?}/omni-out"
mkdir -p "$W" "$OUT"
log() { echo "[omni $(date -u +%H:%M:%S)] $*"; }
REPO=FastVideo/FastVideo-FastH3-Omni-8-Step-V1
TREE=fasth3-omni-8step-v1

setup() {
  . scripts/gpu/cuda-13.pins
  if ! ldconfig -p | grep -q "$CUDA_CUBLAS_SONAME"; then
    log "installing $CUDA_CUBLAS_PKG"
    apt-get update -qq >/dev/null
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends --allow-downgrades "$CUDA_CUBLAS_PKG" >/dev/null
  fi
  command -v ffmpeg >/dev/null || { apt-get update -qq >/dev/null; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends ffmpeg >/dev/null || log "no ffmpeg"; }
  nvidia-smi --query-gpu=name,driver_version,power.limit,power.max_limit,memory.total,clocks.max.sm --format=csv | tee "$OUT/gpu.csv"
  nvidia-smi | tee "$OUT/nvidia-smi.txt" >/dev/null
  nproc; free -g | head -2; df -h "$W" | tail -1
}

fetch_omni() {
  [[ -f "$W/$TREE/.complete" ]] && { log "$TREE present"; return; }
  local rev part=$W/.$TREE.partial
  rev=$(awk -F'\t' -v d="$TREE" '$1 == d {print $3}' scripts/gpu/weights-revisions.tsv)
  [[ ${#rev} == 40 ]] || { echo "no pinned revision for $TREE" >&2; return 1; }
  mkdir -p "$part"
  # Files not yet at their recorded size (a rerun resumes the short ones with -C -).
  awk -F'\t' -v d="$TREE" '$1 == d {print $2 "\t" $3}' scripts/gpu/weights-sha256.tsv \
    | while IFS=$'\t' read -r f n; do [[ "$(stat -c %s "$part/$f" 2>/dev/null)" == "$n" ]] || echo "$f"; done >"$part/.todo"
  awk -F'\t' -v d="$TREE" '$1 == d {print $2}' scripts/gpu/weights-sha256.tsv >"$part/.files"
  log "hub $REPO@${rev:0:7}: $(wc -l <"$part/.files") files"
  local t0=$SECONDS
  # One curl per file, 8 at a time; -C - resumes a partial file.
  (cd "$part" && xargs -P 8 -I{} sh -c 'mkdir -p "$(dirname "{}")" && curl -sSfL --retry 8 --retry-all-errors -C - -o "{}" "https://huggingface.co/'"$REPO"'/resolve/'"$rev"'/{}"' <.todo)
  awk -F'\t' -v d="$TREE" '$1 == d {sub("sha256:", "", $4); print $4 "  " $2}' scripts/gpu/weights-sha256.tsv >"$part/sha256.txt"
  (cd "$part" && xargs -P 8 -n 1 -I{} sh -c 'grep -F "  {}" sha256.txt | sha256sum -c --quiet -' <.files)
  log "hub fetch + sha256 ok in $((SECONDS - t0)) s ($(du -sb "$part" | cut -f1) bytes)"
  rm -f "$part/.files" "$part/.todo"
  echo "$rev" >"$part/.fv-revision"
  touch "$part/.complete"
  mv "$part" "$W/$TREE"
}

fetch_base() {
  [[ -f "$W/h3-base/.complete" ]] && { log "h3-base present"; return; }
  local plan=/root/.omni-plan.json t0=$SECONDS
  umask 077
  python3 scripts/gpu/r2-weights.py plan h3-base --pin scripts/gpu/weights-r2.tsv --out "$plan" >/dev/null
  python3 scripts/gpu/r2-fetch.py --root "$W" --plan "$plan" --status "$OUT/r2-status.json" 2>&1 | grep -v -i "http" | tail -20
  rm -f "$plan"
  log "r2 h3-base in $((SECONDS - t0)) s"
}

fetch() {
  fetch_base >"$OUT/fetch-base.log" 2>&1 &
  local b=$!
  fetch_omni 2>&1 | tee "$OUT/fetch-omni.log"
  wait "$b" || { cat "$OUT/fetch-base.log"; return 1; }
  cat "$OUT/fetch-base.log"
  df -h "$W" | tail -1
}

build() {
  cargo build --release --locked -p fastvideo-gpucheck --features cuda 2>&1 | tail -5
}

test_gpu() {
  cargo test --release --locked -p fastvideo-cudarc -p fastvideo-gpucheck \
    --features fastvideo-cudarc/cuda,fastvideo-gpucheck/cuda --lib -- h3:: 2>&1 \
    | grep -E "^test .*(segment_plan|pdd|omni|region|FAILED)|test result|panicked" | tee "$OUT/gpu-tests.txt"
}

gen() { # NAME REF...
  local name=$1; shift
  local refs=()
  for r in "$@"; do refs+=(--ref "$r"); done
  local bin="$CARGO_TARGET_DIR/release/fv-gpucheck"
  log "gen $name ($*)"
  "$bin" --keep-going --mode fast --out "$OUT/$name/gc" h3 gen \
    --weights "$W/h3-base" --ref-root "$W/$TREE" --h3-recipe fasth3-omni-8step "${refs[@]}" \
    --prompt "$PROMPT" --seed 1024 --width 1344 --height 768 --num-frames 124 \
    --clip-dir "$OUT/$name/clip" --text-cache "$OUT/text-cache" 2>&1 | tee "$OUT/$name.log" | tail -60
}

PROMPT='<Picture 1> The green frog sits cross-legged on a yoga mat in the sunlit wooden studio, slowly breathing in and out with its eyes half closed while incense smoke curls up beside it. It opens its eyes, looks at the camera and says: <d>Breathe in, and let it go.</d> Soft ambient room tone, a gentle wind outside.'

run() {
  local img=artifacts/serve/e2e/gpu-check-2026-10-13/director-turbo-image/opening-image.jpg
  [[ -f "$OUT/img/clip/output.mp4" ]] || gen img "$img"
  local vid="$OUT/img/clip/output.mp4"
  [[ -f "$vid" ]] || { echo "no first clip" >&2; return 1; }
  PROMPT='<Picture 1> <Video 1> Continue the scene of <Video 1>: the green frog from <Picture 1> stands up from its yoga mat, stretches its arms over its head and says: <d>That was a good session.</d> The other frogs keep meditating. Soft ambient room tone.' \
    gen imgvid "$img" "$vid"
}

pack() {
  local list=() d f
  cd "$OUT"
  for d in img imgvid; do
    [[ -d "$d/clip" ]] || continue
    for f in "$d/clip/output.mp4" "$d/clip/audio.wav" "$d/benchmark.json" "$d"/gc/*.json; do [[ -f "$f" ]] && list+=("$f"); done
    mapfile -t fr < <(ls "$d/clip" | grep -E '^frame-.*\.png$' | sort)
    for i in 0 31 62 93 $(( ${#fr[@]} - 1 )); do (( i >= 0 && i < ${#fr[@]} )) && list+=("$d/clip/${fr[$i]}"); done
    if command -v ffprobe >/dev/null && [[ -f "$d/clip/output.mp4" ]]; then
      ffprobe -v error -show_entries stream=codec_type,codec_name,sample_rate,channels,width,height,nb_frames,duration -of compact "$d/clip/output.mp4" >"$d-ffprobe.txt" 2>&1 || true
      ffmpeg -v info -nostats -i "$d/clip/output.mp4" -af volumedetect -f null - 2>"$d-volume.txt" || true
    fi
  done
  for f in *.log *.json *.txt *.csv; do [[ -f "$f" ]] && list+=("$f"); done
  tar -cf "$OUT/../omni-out.tar" "${list[@]}"
  ls -la "$OUT/../omni-out.tar"
}

case "$PHASE" in
  setup) setup ;;
  fetch) fetch ;;
  build) build ;;
  test) test_gpu ;;
  run) run ;;
  pack) pack ;;
  kick) pkill -f "curl -sSfL --retry 8 --retry-all-errors -C - -o transformer_ref/${2:?}" && echo killed ;;
  status) for f in /root/fvb/target/fv-omni/omni-out/*.log; do echo "== $f"; tail -4 "$f" | cut -c1-300; done; ps -eo pid,etimes,pcpu,args --sort=-pcpu | grep -E "curl|sha256|r2-|python" | grep -v grep | cut -c1-160 | sed -E "s#https?://[^ ]*#<url>#g" | head -20; ls -la "$W/.$TREE.partial/transformer_ref" 2>/dev/null | head -20; du -sh "$W"/* "$W"/.[!.]* 2>/dev/null; df -h "$W" | tail -1; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv ;;
  all) setup; fetch & f=$!; build; test_gpu; wait "$f"; run; pack ;;
  *) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
