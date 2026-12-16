#!/usr/bin/env bash
# Fetch + convert the MuseTalk v1.5 weight tree on a CPU pod's LOCAL disk,
# driven through the Runpod REST API and the pod's HTTPS proxy (no SSH).
#
#   fetch-musetalk.sh   create the pod, wait for DONE, pull the log, key
#                       listings and MANIFEST.json, delete the pod
#
# Unlike fetch-mmaudio.sh this mounts NO network volume and uploads
# nothing to R2: publishing the musetalk-v15 tree (volume / R2) needs
# owner approval, pending 2026-12-13 (docs/ports/musetalk.md "Weights").
# The tree therefore dies with the pod; this run proves the pinned
# download + fp16 safetensors conversion and records the converted
# hashes/key listings. After approval, the same fetch-musetalk.py runs
# with MUSETALK_ROOT on the volume (add-only: it stops if the tree
# already has files; FETCH_ADD_ONLY=0 re-fetches in place).
# FV_POD_CAP_S (default 3600) is a hard wall-clock cap: a backstop
# process deletes the pod regardless.
#
# The pod runs scripts/gpu/fetch-musetalk.py (shipped base64 in the env)
# and serves /srv (log.txt, keys-*.txt, MANIFEST.json, DONE) on port 8000.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
API="${RUNPOD_API_BASE:-https://api.runpod.io/v2}"
CAP_S="${FV_POD_CAP_S:-3600}"
OUT="${FETCH_OUT:-$ROOT/artifacts/runpod/fetch-musetalk}"
: "${RUNPOD_API_KEY:?RUNPOD_API_KEY missing}"

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; }
rest() {
  local method="$1" path="$2" body="${3:-}"
  curl -sS --fail-with-body -X "$method" -H "Authorization: Bearer $RUNPOD_API_KEY" \
    -H 'content-type: application/json' ${body:+-d "$body"} "$API$path"
}

script_b64="$(base64 -w0 "$HERE/fetch-musetalk.py")"
start='mkdir -p /srv /workspace/weights && cd /srv && (python -m http.server 8000 --directory /srv >/dev/null 2>&1 &) && echo "$FETCH_PY" | base64 -d > /srv/fetch.py && pip install -q --no-cache-dir huggingface_hub safetensors numpy >>/srv/log.txt 2>&1 && pip install -q --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu >>/srv/log.txt 2>&1 && python /srv/fetch.py; cp /workspace/weights/musetalk-v15/MANIFEST.json /srv/MANIFEST.json 2>/dev/null || true; sleep infinity'
payload="$(jq -n --arg name "fv-fetch-musetalk-$(date -u +%m%d%H%M)" \
  --arg start "$start" --arg py "$script_b64" --arg hf "${HF_TOKEN:-}" \
  --arg addonly "${FETCH_ADD_ONLY:-1}" --arg only "${FETCH_ONLY:-}" '{
    name: $name, image: "python:3.12-slim", cloud: "SECURE",
    cpu: {id: "cpu3c", vcpuCount: 8},
    disk: 40, ports: ["8000/http"],
    cmd: ["/bin/bash", "-lc", $start],
    env: ({FETCH_PY: $py, HF_HUB_ENABLE_HF_TRANSFER: "0",
           FETCH_ADD_ONLY: $addonly, FETCH_ONLY: $only}
          + (if $hf != "" then {HF_TOKEN: $hf} else {} end))
  }')"
resp=""
for flavor in ${FV_CPU_FLAVORS:-cpu3c cpu5c cpu3g}; do
  if resp="$(rest POST /pods "$(jq -c --arg f "$flavor" '.cpu.id = $f' <<<"$payload")" 2>&1)"; then break; fi
  log "no $flavor pod: $(head -c 200 <<<"$resp")"; resp=""
done
[[ -n "$resp" ]] || { echo "pod create failed (every flavor)" >&2; exit 1; }
id="$(jq -r '.id // empty' <<<"$resp")"
[[ -n "$id" ]] || { echo "pod create failed: $resp" >&2; exit 1; }
log "pod $id \$$(jq -r '.cost' <<<"$resp")/hr (pod-local disk, no volume)"
mkdir -p "$OUT"; echo "$id" >"$OUT/pod-id"
( sleep "$CAP_S"; rest DELETE "/pods/$id" >/dev/null 2>&1 || true ) &
backstop=$!
echo "$backstop" >"$OUT/backstop-pid"
log "backstop pid $backstop (cap ${CAP_S}s)"
cleanup() { rest DELETE "/pods/$id" >/dev/null 2>&1 || true; kill "$backstop" 2>/dev/null || true; log "pod $id deleted"; }
trap cleanup EXIT
url="https://$id-8000.proxy.runpod.net"
status=""
while :; do
  sleep 30
  status="$(curl -sS --max-time 20 --fail "$url/DONE" 2>/dev/null || true)"
  curl -sS --max-time 20 --fail "$url/log.txt" -o "$OUT/log.txt" 2>/dev/null || true
  [[ -s "$OUT/log.txt" ]] && tail -n 1 "$OUT/log.txt" >&2
  [[ -n "$status" ]] && break
done
for f in keys-unet keys-vae keys-whisper keys-bisenet MANIFEST; do
  ext=txt; [[ "$f" == MANIFEST ]] && ext=json
  curl -sS --max-time 60 --fail "$url/$f.$ext" -o "$OUT/$f.$ext" 2>/dev/null || true
done
log "DONE=$status"
[[ "$status" == 0 ]]
