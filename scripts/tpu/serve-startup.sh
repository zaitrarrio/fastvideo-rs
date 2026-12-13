#!/bin/bash
# The startup script of a Cloud TPU VM that fv-deploy's `gcp-tpu` kind creates
# (crates/fastvideo-deploy/src/provider/tpu.rs ships it as the
# `startup-script` metadata item; docs/tpu/README.md "fv-serve").
#
# It reads its settings from the node's metadata:
#   fv-binary   gs:// URI of a portable fv-serve built with --features tpu
#   fv-config   the worker config (TOML)
#   fv-env      the container env as one JSON object (FV_API_KEYS, ...)
#   fv-cap-s    wall-clock cap: the VM deletes itself after this many seconds
#   fv-name / fv-zone / fv-project   the node, for that delete
#   fv-tunnel   1: also serve through a Cloudflare quick tunnel (cloudflared
#               pinned and sha256-checked), its https name in `fv/url`
# and reports progress to guest attributes (namespace fv: `stage`, `log`,
# `url`),
# which fv-deploy's `logs` reads through the TPU API.
#
# Then: the self-delete backstop, ffmpeg (apt), libtpu 0.0.53.3 (the PJRT
# plugin the compiled programs were checked on) in a uv venv, the public
# FastWan 1.3B Diffusers tree from the Hub and TAEHV's taew2_1 from GitHub
# (sha256-checked), and fv-serve on port 8000.
exec > /var/log/fv-startup.log 2>&1
set -x
md() { curl -sf -m 10 -H "Metadata-Flavor: Google" \
  "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"; }
ga() { curl -s -m 10 -X PUT --data "$2" -H "Metadata-Flavor: Google" \
  "http://metadata.google.internal/computeMetadata/v1/instance/guest-attributes/fv/$1" >/dev/null; }
NAME=$(md fv-name); ZONE=$(md fv-zone); PROJECT=$(md fv-project)
CAP_S=$(md fv-cap-s); BINARY=$(md fv-binary)
die() { gcloud compute tpus tpu-vm delete "$NAME" --zone "$ZONE" --project "$PROJECT" --quiet --async; }
( sleep "${CAP_S:-3600}"; ga stage "cap reached: deleting"; die ) &
# fvadm_ tokens are masked by the reader; nothing else secret is logged.
( while sleep 20; do ga log "$(tail -c 3000 /var/log/fv-startup.log /var/log/fv-serve.log 2>/dev/null)"; done ) &
fail() { ga stage "failed: $1"; exit 1; }
ga stage "start $(date -u +%T)"

mkdir -p /opt/fv /workspace/weights /fvstate && cd /opt/fv || fail "mkdir"
md fv-config > serve.toml || fail "no fv-config"
md fv-env > env.json || fail "no fv-env"

export DEBIAN_FRONTEND=noninteractive
( apt-get update -q && apt-get install -yq ffmpeg ) > apt.log 2>&1 || fail "apt ffmpeg"
ga stage "ffmpeg"

VENV=/opt/fv-venv
python3 -m pip install -q uv || fail "pip uv"
python3 -m uv venv -q -p 3.12 "$VENV" || fail "uv venv"
python3 -m uv pip install -q -p "$VENV/bin/python" 'libtpu==0.0.53.3' huggingface_hub hf_transfer \
  || fail "pip libtpu"
PLUGIN=$("$VENV/bin/python" -c "import libtpu, os; print(os.path.join(os.path.dirname(libtpu.__file__), 'libtpu.so'))")
[ -f "$PLUGIN" ] || fail "no libtpu.so"
ga stage "libtpu $PLUGIN"

gcloud storage cp "$BINARY" /opt/fv/fv-serve && chmod +x /opt/fv/fv-serve || fail "fetch fv-serve"
ga stage "binary"

W=/workspace/weights
HF_HUB_ENABLE_HF_TRANSFER=1 "$VENV/bin/python" -c "from huggingface_hub import snapshot_download as s; \
s('FastVideo/FastWan2.1-T2V-1.3B-Diffusers', allow_patterns=['transformer/*', 'text_encoder/*', \
'tokenizer/*', 'model_index.json'], local_dir='$W/fastwan21-1.3b')" || fail "hub weights"
mkdir -p "$W/auxiliary/tae"
TAEHV_URL=https://raw.githubusercontent.com/madebyollin/taehv/e589fddc076e77f5ba8cd6baabe4ba3260b261cd/safetensors/taew2_1.safetensors
TAEHV_SHA=04766eac0221b5390b985ae3fdcca652cbb4b1e8b82b28ea7ff89dfad1b1a93f
curl -sSfL -o "$W/auxiliary/tae/taew2_1.safetensors" "$TAEHV_URL" \
  && echo "$TAEHV_SHA  $W/auxiliary/tae/taew2_1.safetensors" | sha256sum -c || fail "taehv"
ga stage "weights $(du -sh $W | cut -f1)"

# The env: every key of fv-env, then the TPU's own (the plugin, weights root).
"$VENV/bin/python" - <<'PY' > env.sh || fail "env"
import json, shlex
for k, v in json.load(open("/opt/fv/env.json")).items():
    print(f"export {k}={shlex.quote(str(v))}")
PY
echo "export FASTVIDEO_PJRT_PLUGIN=$PLUGIN FV_WEIGHTS=$W FV_STATE_DIR=/fvstate" >> env.sh
if [ "$(md fv-tunnel)" = 1 ]; then
  # longlive-studio's pin (its Dockerfile); the name is announced once.
  CF_URL=https://github.com/cloudflare/cloudflared/releases/download/2026.12.0/cloudflared-linux-amd64
  CF_SHA=55a73f40dfac9bee4a3bde83d8e8ff9364ba35816c4921adca949dc4fb9ba3ef
  curl -sSfL -o /opt/fv/cloudflared "$CF_URL" \
    && echo "$CF_SHA  /opt/fv/cloudflared" | sha256sum -c && chmod +x /opt/fv/cloudflared || fail "cloudflared"
  /opt/fv/cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8000 > /var/log/fv-tunnel.log 2>&1 &
  ( for _ in $(seq 120); do
      u=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' /var/log/fv-tunnel.log | head -1)
      [ -n "$u" ] && { ga url "$u"; exit 0; }
      sleep 2
    done; ga stage "tunnel: no name after 240 s" ) &
fi
ga stage "serving"
( . ./env.sh && exec /opt/fv/fv-serve --config /opt/fv/serve.toml ) > /var/log/fv-serve.log 2>&1
ga stage "fv-serve exited rc=$?"
