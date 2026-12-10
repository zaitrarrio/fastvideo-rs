#!/usr/bin/env bash
# Pod-side driver for the upstream (Python) reference benchmarks.
# Runs from the Runpod start command (runpod-http.sh upstream): the repo is
# cloned at the requested sha, this script installs/reuses the venvs on the
# volume, prepares weight views, and runs the requested cells. Every cell
# writes <run>/<cell>/{result.json,cell.json,stdout.log,stderr.log,*.mp4}.
#
#   UP_STEPS  space-separated, run in order, e.g.
#             "setup:fastvideo setup:sol-h3-rtx5090 setup:sol-h3-4step setup:sol-ltx25
#              weights:h3-fl2va weights:h3-diffusers weights:fasth3-8step info:ltx25 cells"
#             r2:<tree> fetches a weights-r2.tsv tree from the R2 weights store
#             into $UW/<tree> (the container disk; never the volume), with the
#             R2 key the pod's env carries as Runpod secret references
#             (docs/adr/0019-fv-lab.md §21)
#   UP_STEPS_BG  steps run in the background alongside UP_STEPS
#   UP_CELLS  cells for the "cells" step (see cell_* below); default: all
#   UP_CELL_TIMEOUT_S  per-cell wall cap (default 5400)
set -uo pipefail
# r2_key_init, first, before any other command (a command substitution or a
# child would inherit the key): the R2 weights store's read key
# (FV_WEIGHTS_R2_ACCESS_KEY_ID / FV_WEIGHTS_R2_SECRET_ACCESS_KEY), which fv-lab
# oracle and runpod-http.sh upstream put in the pod's env as the Runpod
# secret references {{ RUNPOD_SECRET_fv_r2_access_key_id }} /
# {{ ..._secret_access_key }} when a step is r2:<tree> (docs/adr/0019-fv-lab.md
# §21); the start command took them out of its own environment on its first
# line and hands them to this script alone. Read into this shell's own
# variables and removed from its environment, so no step, cell or reference
# has them in its environment; weights_r2 hands them to r2-weights.py plan
# alone, and they are cleared once the steps are done. What this does not
# do: the values stay in the container's initial environment (PID 1's
# /proc/<pid>/environ) and in this process's own initial environ, readable
# by root on the pod, as HF_TOKEN is; the key is the store's read-only key
# (ADR-0019 §21.2). A part that is blank or a reference Runpod did not fill
# in counts as no key. R2_KEY_SRC says whether there is one, never its value
# (box.txt's r2_key= line). scripts/gpu/tests/upstream-r2.test.sh runs it.
# The oracle references' own key (FV_ORACLE_R2_ACCESS_KEY_ID /
# FV_ORACLE_R2_SECRET_ACCESS_KEY, the Runpod secrets fv_oracle_r2_*, bucket
# fv-oracle-refs; owner 2026-12-02) is read the same way, in the same
# function, into O2_KEY_ID / O2_KEY_SECRET (O2_KEY_SRC, box.txt's
# oracle_r2_key= line), and goes to oracle_r2_publish's one command alone.
r2_key_init() {
  local id="${FV_WEIGHTS_R2_ACCESS_KEY_ID:-}" sec="${FV_WEIGHTS_R2_SECRET_ACCESS_KEY:-}" had=""
  local oid="${FV_ORACLE_R2_ACCESS_KEY_ID:-}" osec="${FV_ORACLE_R2_SECRET_ACCESS_KEY:-}" ohad=""
  [[ -n "${FV_WEIGHTS_R2_ACCESS_KEY_ID+x}${FV_WEIGHTS_R2_SECRET_ACCESS_KEY+x}" ]] && had=1
  [[ -n "${FV_ORACLE_R2_ACCESS_KEY_ID+x}${FV_ORACLE_R2_SECRET_ACCESS_KEY+x}" ]] && ohad=1
  unset FV_WEIGHTS_R2_ACCESS_KEY_ID FV_WEIGHTS_R2_SECRET_ACCESS_KEY FV_ORACLE_R2_ACCESS_KEY_ID FV_ORACLE_R2_SECRET_ACCESS_KEY
  id="${id//[[:space:]]/}"
  sec="${sec//[[:space:]]/}"
  oid="${oid//[[:space:]]/}"
  osec="${osec//[[:space:]]/}"
  R2_KEY_ID="" R2_KEY_SECRET="" O2_KEY_ID="" O2_KEY_SECRET=""
  if [[ -n "$id" && -n "$sec" && "$id$sec" != *'{{'* ]]; then
    R2_KEY_ID="$id" R2_KEY_SECRET="$sec" R2_KEY_SRC=env
  elif [[ -n "$had" && "$id$sec" == *'{{'* ]]; then
    R2_KEY_SRC="none (env: unfilled secret reference)"
  elif [[ -n "$had" ]]; then
    R2_KEY_SRC="none (env: incomplete)"
  else
    R2_KEY_SRC=none
  fi
  if [[ -n "$oid" && -n "$osec" && "$oid$osec" != *'{{'* ]]; then
    O2_KEY_ID="$oid" O2_KEY_SECRET="$osec" O2_KEY_SRC=env
  elif [[ -n "$ohad" && "$oid$osec" == *'{{'* ]]; then
    O2_KEY_SRC="none (env: unfilled secret reference)"
  elif [[ -n "$ohad" ]]; then
    O2_KEY_SRC="none (env: incomplete)"
  else
    O2_KEY_SRC=none
  fi
  return 0
}
r2_key_init
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:?usage: pod.sh <run-dir>}"
mkdir -p "$OUT"
export LIVE="$OUT/live.log"
# UP_LOCAL=1 (default via runpod-http.sh): everything we write stays on the
# container disk; the shared volume is only read (weights, HF token).
if [[ "${UP_LOCAL:-0}" == 1 ]]; then
  # Baked images (docker/upstream.Dockerfile) carry the venvs in /opt/upstream.
  if [[ -x /opt/upstream/bin/uv ]]; then UP="${UP:-/opt/upstream}"; else UP="${UP:-/root/upstream}"; fi
  UW="${UW:-/root/upstream-weights}"
  # The image sets HOME=/workspace: move every tool cache off the volume.
  export HOME=/root XDG_CACHE_HOME=/root/.cache UV_CACHE_DIR=/root/.cache/uv PIP_CACHE_DIR=/root/.cache/pip \
    TRITON_CACHE_DIR=/root/.cache/triton TORCHINDUCTOR_CACHE_DIR=/root/.cache/inductor
else
  UP="${UP:-/workspace/upstream}"
fi
export UP
W="${W:-/workspace/weights}"
UW="${UW:-$UP/weights}"
# shellcheck source=scripts/gpu/upstream/setup.sh
. "$HERE/setup.sh"
PROMPT_OURS="${FV_PROMPT:-A man in his thirties talking to the camera in a bright living room, medium close-up, natural expressions and hand gestures, soft window light. He says: <d>Hello, this was generated entirely in Rust.</d>}"
SEED_OURS="${FV_SEED:-1024}"
# The Wan 2.2 TI2V image-to-video prompt (runpod-matrix.sh wan5b-i2v).
TI2V_PROMPT="Aerial drone shot of a tropical beach: turquoise sea waves roll in and break into white foam on the sand, the camera glides slowly forward along the shoreline, bright sunny day."
H3_REV=bfc8ed0353f5a9733be73e6b2c98ec0948195b86        # sol-engine H3 configs' H3_MODEL_REVISION
F8_REV=3da2ddfe1954d9cda4c05b643dc0f26007a655c5        # FastVideo/FastVideo-FastH3-8-Step-V2
export HF_HOME="$UP/hf"   # the image presets HF_HOME under /workspace
# hub_token_init <token file>: HF_TOKEN from the pod's env (fv-lab oracle's
# hub_token stacks and runpod-http.sh upstream's LTX steps pass the Runpod
# secret reference {{ RUNPOD_SECRET_fv_hf_token }}), else the file (the
# volume's /workspace/hf/token). Whitespace is dropped (a token has none). A
# reference Runpod did not fill in (no such secret on the account,
# docs/ops/runpod-secrets.md), a blank value and an empty file count as none.
# HF_TOKEN_SRC says where the token came from, never the token (box.txt's
# hf_token= line); the env's diagnostic is kept when the file wins.
# scripts/gpu/tests/hub-token.test.sh runs it.
hub_token_init() {
  local file="$1" v note=""
  v="${HF_TOKEN:-}"
  v="${v//[[:space:]]/}"
  if [[ "$v" == *'{{'* ]]; then
    note="unfilled secret reference"
    v=""
  elif [[ -z "$v" && -n "${HF_TOKEN+x}" ]]; then
    note="blank"
  fi
  if [[ -n "$v" ]]; then
    HF_TOKEN="$v"
    export HF_TOKEN
    HF_TOKEN_SRC=env
    return 0
  fi
  unset HF_TOKEN
  HF_TOKEN_SRC=none
  if [[ -f "$file" ]]; then
    v="$(tr -d '[:space:]' <"$file" 2>/dev/null)"
    if [[ -n "$v" ]]; then
      HF_TOKEN="$v"
      export HF_TOKEN
      HF_TOKEN_SRC="$file"
    else
      HF_TOKEN_SRC="none (empty $file)"
    fi
  fi
  [[ -z "$note" ]] || HF_TOKEN_SRC="$HF_TOKEN_SRC (env: $note)"
  return 0
}
hub_token_init /workspace/hf/token
export HF_HUB_DISABLE_TELEMETRY=1

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*" | tee -a "$LIVE" >&2; }
pyn() {
  if [[ -x "$UP/tools/bin/python" ]]; then "$UP/tools/bin/python" "$@"
  else uv run -q --no-project --python 3.12 --with numpy python "$@"; fi
}

step_status() { printf '%s\t%s\t%s\n' "$1" "$2" "$(date -u +%FT%TZ)" >>"$OUT/steps.tsv"; }

run_step() {
  local s="$1" t0 rc
  t0=$(date +%s)
  log "▶ step $s"
  case "$s" in
    setup:fastvideo) install_fastvideo ;;
    setup:sol-h3-rtx5090) install_sol_h3_rtx5090 ;;
    setup:sol-h3-4step) install_sol_h3_4step ;;
    setup:sol-ltx25) install_sol_ltx25 ;;
    weights:h3-fl2va) weights_h3_fl2va ;;
    weights:h3-diffusers) weights_h3_diffusers ;;
    weights:fasth3-8step) weights_fasth3_8step ;;
    weights:ltx25) weights_ltx25 ;;
    weights:ltx25-dev) weights_ltx25_dev ;;
    r2:*) weights_r2 "${s#r2:}" ;;
    info:ltx25) info_ltx25 ;;
    info:box) info_box ;;
    lpips:ref) lpips_ref ;;
    bench:attn) bench_attn ;;   # attention microbenchmarks (bench_attn.py)
    bench:vsa) bench_vsa ;;     # FastVideo VSA stage timings (bench_vsa.py)
    bench:attn_dc) bench_attn_dc "$HERE" ;;   # attn_dc.cu kernels: parity + timings (attn_dc_bench.cu)
    dev:attn_dc) dev_attn_dc ;;   # bench:attn_dc for each new commit of $UP_DEV_BRANCH
    cells) run_cells ;;
    cells:*) ( UP_CELLS="${s#cells:}"; UP_CELLS="${UP_CELLS//,/ }"; run_cells ) ;;
    oracle) run_oracle ;;   # oracle.sh: dump hooks for the GPU oracle diff
    oracle:*) ( UP_ORACLE="${s#oracle:}"; UP_ORACLE="${UP_ORACLE//,/ }"; run_oracle ) ;;
    r2up:*) oracle_r2_publish "${s#r2up:}" ;;   # the reference into the R2 weights store (fv-lab oracle --via r2)
    *) log "unknown step $s"; false ;;
  esac >>"$OUT/steps.log" 2>&1
  rc=$?
  log "$( ((rc == 0)) && echo ok || echo FAIL) step $s  $(( $(date +%s) - t0 ))s"
  step_status "$s" "$rc"
  (( rc == 0 )) || tail -25 "$OUT/steps.log" | tee -a "$LIVE" >&2
  return 0
}

info_box() {
  {
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    echo "cpus=$(nproc) mem=$(free -g | awk '/Mem:/{print $2}')G"
    # The pod's share (cgroup): what a cell can actually use before an OOM kill.
    echo "cgroup=${CG_VER:-none} ${CG_DIR:-} pod_ram_limit_mib=$(mib_or_null "$(cg_mem max)") oom_kills=$(cg_mem oom_kills)"
    df -h /workspace | tail -1
    du -sh "$UP"/* 2>/dev/null
    ls -la "$HF_HOME" 2>/dev/null | sed 's/token.*/token (present)/'
    for v in fastvideo sol-h3-rtx5090 sol-h3-4step; do
      [[ -x "$UP/$v/bin/python" ]] && echo "$v: $(cat "$UP/$v/.stamp" 2>/dev/null)"
    done
    [[ -f "$UP/sol-ltx25/.stamp" ]] && echo "sol-ltx25: $(cat "$UP/sol-ltx25/.stamp")"
    # The stack's PyAV (pinned at install, setup.sh LTX25_AV_VERSION; checked there on the retake fixture).
    [[ -x "$UP/sol-ltx25/LTX-2/.venv/bin/python" ]] \
      && echo "sol-ltx25 av=$("$UP/sol-ltx25/LTX-2/.venv/bin/python" -I -c 'import av; print(av.__version__)' 2>&1 | tail -1)"
    env | grep -E '^(HOME|UV_|XDG_|HF_HOME)=' | sort
    # Where the Hub token came from, never its value; whether the R2 key is here.
    echo "hf_token=$HF_TOKEN_SRC"
    echo "r2_key=$R2_KEY_SRC"
    echo "oracle_r2_key=$O2_KEY_SRC"
  } >"$OUT/box.txt" 2>&1
  return 0
}

# sol-engine Sol-Attn and torch SDPA backends at our real attention shapes.
bench_attn() {
  mkdir -p "$OUT/bench-attn"
  PYTHONUNBUFFERED=1 "$UP/sol-ltx25/LTX-2/.venv/bin/python" "$HERE/bench_attn.py" \
    --sol-engine "$SRC/sol-engine" --out "$OUT/bench-attn/result.json" ${UP_ATTN_SHAPES:+--shapes "$UP_ATTN_SHAPES"} \
    >"$OUT/bench-attn/stdout.log" 2>"$OUT/bench-attn/stderr.log"
}

# FastVideo's VSA op (fastvideo_kernel.video_sparse_attn) stage by stage at
# the FastH3 768p / 480p and FastWan 1.3B grids (fv-gpucheck vsa_stages).
bench_vsa() {
  mkdir -p "$OUT/bench-vsa"
  local py="$UP/fastvideo/bin/python"
  if [[ ! -x "$py" ]]; then
    # Plain PyTorch image: the PyPI fastvideo-kernel wheel FastVideo pins (0.3.5; its sm_120 sparse
    # branch is Triton) into the image's python, no FastVideo install needed.
    py=python3
    "$py" -c 'import fastvideo_kernel' 2>/dev/null \
      || "$py" -m pip install -q --no-deps "fastvideo-kernel==${UP_FVK_VERSION:-0.3.5}" einops 2>/dev/null \
      || "$py" -m pip install -q --break-system-packages --no-deps "fastvideo-kernel==${UP_FVK_VERSION:-0.3.5}" einops || return 1
    "$py" -c 'import fastvideo_kernel as f; print("fastvideo_kernel", f.__version__)' || return 1
  fi
  PYTHONUNBUFFERED=1 "$py" "$HERE/bench_vsa.py" \
    --out "$OUT/bench-vsa/result.json" ${UP_VSA_WORKLOADS:+--workloads "$UP_VSA_WORKLOADS"} \
    >"$OUT/bench-vsa/stdout.log" 2>"$OUT/bench-vsa/stderr.log"
}

# Datacenter attention kernels (crates/fastvideo-cudarc/src/rt/attn_dc.cu)
# against flash_mma_fwd2: attn_dc_bench.cu is built here with the image's
# nvcc for the GPU's arch-specific target. Parity runs the debug build (a
# stuck mbarrier wait traps instead of hanging), timings the release build.
# $1 = directory holding attn_dc_bench.cu, $2 = result subdirectory.
bench_attn_dc() {
  local dir="$1" d="$OUT/attn-dc${2:+/$2}" nvcc cc arch
  mkdir -p "$d"
  nvcc="$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)"
  cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)"
  case "$cc" in
    90 | 100 | 103) arch="sm_${cc}a" ;;
    *) echo "no attn_dc kernels for compute capability $cc" >"$d/skipped.txt"; return 0 ;;
  esac
  "$nvcc" --version >"$d/nvcc.txt" 2>&1
  local flags=(-std=c++17 -O3 "-arch=$arch" --fmad=true --prec-div=true --prec-sqrt=true --ftz=false)
  "$nvcc" "${flags[@]}" -DDC_DEBUG_HANG=20000000000LL -o "$d/dbg" "$dir/attn_dc_bench.cu" \
    >"$d/build-dbg.log" 2>&1 || { tail -30 "$d/build-dbg.log"; return 1; }
  "$nvcc" "${flags[@]}" -Xptxas -v -o "$d/rel" "$dir/attn_dc_bench.cu" \
    >"$d/build-rel.log" 2>&1 || { tail -30 "$d/build-rel.log"; return 1; }
  timeout 1800 "$d/dbg" parity >"$d/parity.jsonl" 2>"$d/parity.err"
  timeout 1800 "$d/rel" bench "${UP_ATTN_DC_SHAPES:-}" >"$d/bench.jsonl" 2>"$d/bench.err"
  rm -f "$d/dbg" "$d/rel"
  echo "parity pass $(grep -c '"pass": true' "$d/parity.jsonl") fail $(grep -c '"pass": false' "$d/parity.jsonl")"
  return 0
}

# Kernel development loop: fetch $UP_DEV_BRANCH every 15 s and run
# bench:attn_dc on each new commit (results under attn-dc/<sha>/), plus the
# steps listed in scripts/gpu/upstream/attn_dc.steps of that commit. Ends
# after $UP_DEV_S seconds or at a commit carrying scripts/gpu/upstream/attn_dc.stop.
dev_attn_dc() {
  local repo=/opt/fvrs-dev last="" sha s deadline=$(( $(date +%s) + ${UP_DEV_S:-3600} ))
  rm -rf "$repo" && git init -q "$repo" && git -C "$repo" remote add origin https://github.com/zaitrarrio/fastvideo-rs.git
  while (( $(date +%s) < deadline )); do
    if git -C "$repo" fetch -q --depth 1 origin "${UP_DEV_BRANCH:?UP_DEV_BRANCH}" 2>/dev/null; then
      sha="$(git -C "$repo" rev-parse --short=10 FETCH_HEAD)"
      if [[ "$sha" != "$last" ]]; then
        last="$sha"
        git -C "$repo" checkout -q -f FETCH_HEAD
        if [[ -f "$repo/scripts/gpu/upstream/attn_dc.stop" ]]; then log "dev: stop at $sha"; break; fi
        log "dev: $sha"
        bench_attn_dc "$repo/scripts/gpu/upstream" "$sha" 2>&1 | tail -5 | tee -a "$LIVE"
        for s in $(cat "$repo/scripts/gpu/upstream/attn_dc.steps" 2>/dev/null); do
          log "dev: step $s"
          case "$s" in
            bench:attn) bench_attn ;;
            *) log "dev: unknown step $s" ;;
          esac
        done
        echo "$sha" >>"$OUT/attn-dc/done.txt"
        log "dev: done $sha"
      fi
    fi
    sleep 15
  done
}

# ---------------------------------------------------------------- weights
weights_h3_fl2va() {
  local root="$UW/MiniMax-H3" files=()
  for i in $(seq -w 1 13); do files+=("FL2VA/transformer/model-000$i-of-00013.safetensors"); done
  pyn "$HERE/reconstruct.py" --plan h3_fl2va_dit --src "$W/h3-base/transformer" \
    --repo MiniMaxAI/MiniMax-H3 --revision "$H3_REV" --files "${files[@]}" \
    --out-root "$root" --jobs 1 --report "$OUT/reconstruct-h3-dit.json" || return 1
  pyn "$HERE/reconstruct.py" --plan h3_fl2va_video_vae --src "$W/h3-base/vae" \
    --repo MiniMaxAI/MiniMax-H3 --revision "$H3_REV" --files FL2VA/video_vae/source/model.safetensors \
    --out-root "$root" --jobs 1 --report "$OUT/reconstruct-h3-vae.json" || return 1
  # Everything else under FL2VA: text encoder/tokenizer are the same LFS objects
  # as the root layout (symlinked); audio VAE (0.6 GB) and small files download.
  pyn "$HERE/overlay.py" --repo MiniMaxAI/MiniMax-H3 --rev "$H3_REV" --out "$root" --include FL2VA/ \
    --map "FL2VA/text_encoder=$W/h3-base/text_encoder" --map "FL2VA/tokenizer=$W/h3-base/tokenizer" \
    --max-download-mb 700 >"$OUT/overlay-h3-fl2va.json"
}

weights_h3_diffusers() {
  local inc=()
  for p in model_index.json modular_model_index.json scheduler/ audio_scheduler/ processor/ tokenizer/ \
    text_encoder/ transformer/ vae/ audio_vae/; do inc+=(--include "$p"); done
  pyn "$HERE/overlay.py" --repo MiniMaxAI/MiniMax-H3 --rev "$H3_REV" --out "$UW/MiniMax-H3" \
    --local "$W/h3-base" "${inc[@]}" --max-download-mb 50 >"$OUT/overlay-h3-diffusers.json" || return 1
  # The modular index names components by Hub id; point them at this local
  # mirror so Sol-H3's ModularPipeline.load_components never goes to the Hub.
  sed -i "s#\"MiniMaxAI/MiniMax-H3\"#\"$UW/MiniMax-H3\"#g" "$UW/MiniMax-H3/modular_model_index.json"
}

weights_fasth3_8step() {
  pyn "$HERE/overlay.py" --repo FastVideo/FastVideo-FastH3-8-Step-V2 --rev "$F8_REV" \
    --out "$UW/FastVideo-FastH3-8-Step-V2" --local "$W/h3-8step" --max-download-mb 50 \
    >"$OUT/overlay-fasth3-8step.json"
}

# weights_r2 <tree>: a tree of the R2 weights store (scripts/gpu/weights-r2.tsv,
# docs/ops/r2-weights.md) onto the container disk at $UW/<tree>, as fv-lab's
# runner fetches a volume+r2 tier's trees (docs/adr/0019-fv-lab.md §16.4,
# §21): `r2-weights.py plan <tree>@<rev> --pin weights-r2.tsv` (the manifest's
# SHA-256 must be the table's), then `r2-fetch.py --root $UW` (every 64 MiB
# part checked against the manifest), capped at UP_CELL_TIMEOUT_S. The key goes
# to the plan step alone, in its environment (never an argv); the plan (bearer
# URLs) lives in a private directory (one file per tree) outside the served
# runs directory and off the volume, under a time limit (UP_R2_PLAN_TIMEOUT_S,
# 300 s), and is removed whatever happened. Never the volume: $UW and the
# tree's parent are checked to resolve off /workspace, the parent under $UW.
# Python: the image's ($UP/tools/bin/python, else python3; standard library
# only). A tree already complete at its revision is kept.
weights_r2() {
  local tree="$1" root="$HERE/../../.." rev py state plan cap rc
  [[ "$tree" =~ ^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*$ && "/$tree/" != */./* && "/$tree/" != */../* ]] \
    || { echo "r2:$tree: not a tree name"; return 1; }
  local uw_r parent served
  uw_r="$(readlink -m "$UW")/"
  case "$uw_r" in
    /workspace/*) echo "r2:$tree: $UW is on the volume; the tree goes on the container disk"; return 1 ;;
  esac
  # The tree's parent too: a symlink inside $UW (a nested dest such as
  # auxiliary/<x> under a linked auxiliary) must not lead onto the volume.
  parent="$(readlink -m "$UW/$tree/..")/"
  [[ "$parent" == "$uw_r"* && "$parent" != /workspace/* ]] \
    || { echo "r2:$tree: its parent resolves to $parent, outside $UW or on the volume"; return 1; }
  rev="$(awk -F'\t' -v d="$tree" '$1 == d { print $2; exit }' "$root/scripts/gpu/weights-r2.tsv")"
  [[ -n "$rev" ]] || { echo "r2:$tree: not in scripts/gpu/weights-r2.tsv"; return 1; }
  if [[ -f "$UW/$tree/.complete" && "$(cat "$UW/$tree/.fv-revision" 2>/dev/null)" == "$rev" ]]; then
    echo "r2:$tree: $rev already at $UW/$tree"
    return 0
  fi
  [[ -n "${R2_KEY_ID:-}" && -n "${R2_KEY_SECRET:-}" ]] \
    || { echo "r2:$tree: no R2 key in the pod's env (r2_key=$R2_KEY_SRC; the Runpod secrets fv_r2_access_key_id / fv_r2_secret_access_key)"; return 1; }
  py="$UP/tools/bin/python"
  [[ -x "$py" ]] || py=python3
  cap="${UP_CELL_TIMEOUT_S:-5400}"
  state="${UP_R2_STATE:-/root/.r2-state}"
  # The plan (bearer URLs) never where the pod serves files ($OUT/../.., the
  # start command's runs directory) and never on the volume.
  served="$(readlink -m "$OUT/../..")/"
  case "$(readlink -m "$state")/" in
    "$served"* | /workspace/*) echo "r2:$tree: the state directory $state is in the served $served or on the volume"; return 1 ;;
  esac
  mkdir -p "$state" "$UW" && chmod 700 "$state" || return 1
  plan="$state/plan-${tree//\//_}.json"
  rm -f "$plan"
  FV_WEIGHTS_R2_ACCESS_KEY_ID="$R2_KEY_ID" FV_WEIGHTS_R2_SECRET_ACCESS_KEY="$R2_KEY_SECRET" \
    timeout --signal=TERM --kill-after=15 "${UP_R2_PLAN_TIMEOUT_S:-300}" \
    "$py" "$root/scripts/gpu/r2-weights.py" plan "$tree@$rev" --pin "$root/scripts/gpu/weights-r2.tsv" \
    --ttl "$((cap + 600))" --out "$plan" || { rc=$?; rm -f "$plan"; echo "r2:$tree: r2-weights.py plan failed (exit $rc)"; return 1; }
  ( cd "$state" && env -u FV_R2_SKIP_TREES timeout --signal=TERM --kill-after=15 "$cap" \
    "$py" "$root/scripts/gpu/r2-fetch.py" --root "$UW" --plan "$plan" --skip-trees '' \
    --status "$OUT/r2-${tree//\//_}.json" )
  rc=$?
  rm -f "$plan"
  (( rc == 0 )) || { echo "r2:$tree: r2-fetch.py exit $rc"; return 1; }
  echo "r2:$tree: $rev at $UW/$tree"
}

# r2up:<target>@<up7> (fv-lab oracle --via r2, ADR-0019 §24): the reference
# oracle:<target> wrote (oracle-<target>/oracle-dump.tar) into the oracle
# references' R2 bucket (FV_ORACLE_R2_BUCKET, default fv-oracle-refs; never the
# weights bucket) as the two-file tree oracle/<target>/<up7> at revision <up7>
# (oracle-dump.tar and reference.json: target, up_sha7, the upstream image,
# the tar's sha256 and size, the time), with r2-weights.py publish-dir: every
# part sha-verified, the manifest written last with If-None-Match (add-only,
# docs/ops/r2-weights.md §2), a published manifest left as it is (idempotent:
# the same up_sha is the same reference, never overwritten). The key is the
# bucket's own read-write key (O2_KEY_*, the Runpod secrets
# fv_oracle_r2_access_key_id / fv_oracle_r2_secret_access_key, scoped to that
# bucket; docs/ops/runpod-secrets.md), handed to this one command's
# environment; the weights' read-only key is not used here (it answers 403).
# The result goes to oracle-<target>/r2up.json ({"ok", "tree", "rev",
# "sha256", "bytes", "error"}) for the driver; the tar stays served over HTTP
# as before.
oracle_r2_publish() {
  local spec="$1" target up7 c dir tar sha bytes py rc out tree err
  target="${spec%@*}"; up7="${spec##*@}"
  [[ "$target" =~ ^[a-z0-9][a-z0-9._-]*$ && "$up7" =~ ^[0-9a-f]{7}$ && "$spec" == *@* ]] \
    || { echo "r2up:$spec: not <target>@<7 hex>"; return 1; }
  c="$OUT/oracle-$target"; tar="$c/oracle-dump.tar"; dir="$c/r2"; tree="oracle/$target/$up7"
  r2up_result() { # ok error
    printf '{"ok": %s, "tree": "%s", "rev": "%s", "sha256": "%s", "bytes": %s, "error": "%s"}\n' \
      "$1" "$tree" "$up7" "${sha:-}" "${bytes:-0}" "$2" >"$c/r2up.json"
  }
  mkdir -p "$c"
  [[ -f "$tar" ]] || { r2up_result false "no oracle-dump.tar (the reference was not made)"; echo "r2up:$spec: no $tar"; return 1; }
  [[ -n "${O2_KEY_ID:-}" && -n "${O2_KEY_SECRET:-}" ]] \
    || { r2up_result false "no oracle R2 key in the pod's env (oracle_r2_key=$O2_KEY_SRC; the Runpod secrets fv_oracle_r2_access_key_id / fv_oracle_r2_secret_access_key)"; echo "r2up:$spec: no oracle R2 key in the pod's env (oracle_r2_key=$O2_KEY_SRC)"; return 1; }
  rm -rf "$dir" && mkdir -p "$dir" || return 1
  ln "$tar" "$dir/oracle-dump.tar" 2>/dev/null || cp "$tar" "$dir/oracle-dump.tar" || return 1
  sha="$(sha256sum "$dir/oracle-dump.tar" | cut -d' ' -f1)"; bytes="$(stat -c %s "$dir/oracle-dump.tar")"
  printf '{"target": "%s", "up_sha7": "%s", "image": "%s", "dump_sha256": "%s", "dump_bytes": %s, "written": "%s", "pod": "%s"}\n' \
    "$target" "$up7" "${FV_UPSTREAM_IMAGE:-unknown}" "$sha" "$bytes" "$(date -u +%FT%TZ)" "${RUNPOD_POD_ID:-}" >"$dir/reference.json"
  py="$UP/tools/bin/python"; [[ -x "$py" ]] || py=python3
  out="$c/r2up.log"
  FV_ORACLE_R2_ACCESS_KEY_ID="$O2_KEY_ID" FV_ORACLE_R2_SECRET_ACCESS_KEY="$O2_KEY_SECRET" \
    timeout --signal=TERM --kill-after=15 "${UP_CELL_TIMEOUT_S:-5400}" \
    "$py" "$HERE/../r2-weights.py" --key-prefix FV_ORACLE_R2 publish-dir "$tree" "$dir" --rev "$up7" >"$out" 2>&1
  rc=$?
  tail -5 "$out"
  if (( rc == 0 )); then
    r2up_result true ""; echo "r2up:$spec: $tree@$up7 published ($bytes bytes, sha256 $sha)"; return 0
  fi
  err="r2-weights.py publish-dir exit $rc"
  if grep -qiE '403|AccessDenied|Unauthorized|SignatureDoesNotMatch' "$out"; then
    err="R2 write refused (HTTP 403): the oracle key (Runpod secrets fv_oracle_r2_*) cannot write bucket ${FV_ORACLE_R2_BUCKET:-fv-oracle-refs}: it must be an Object Read & Write token scoped to that bucket (docs/ops/runpod-secrets.md)"
  fi
  r2up_result false "$err"
  echo "r2up:$spec: $err"
  return 1
}

# Lightricks/LTX-2.5 single-file packs the sol-engine RTX5090 driver loads,
# rebuilt byte-exactly from the Diffusers copy (needs an HF token with access to
# the gated repo, for headers and the few remote tensors only).
# Measured: upsampler, video VAE and audio VAE rebuild byte-exactly. The text
# encoder (Gemma layers 12-47) and the DiT's embeddings connectors differ from
# the Diffusers copy, so with RECON_ACCEPT_MISMATCH=1 those two packs carry the
# Diffusers numbers (the ones our Rust port loads) in the original layout.
LTX_REV=5e6e71018ee1756ed329b697a7b4aedc934dfce9
weights_ltx25() {
  local L="$W/ltx25" o="$UW/LTX-2.5" rc=0
  weights_ltx25_common || rc=1
  pyn "$HERE/reconstruct.py" --plan ltx25_transformer --src "T=$L/transformer" --src "C=$L/connectors" \
    --repo Lightricks/LTX-2.5 --revision "$LTX_REV" --files diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors \
    --out-root "$o" --report "$OUT/reconstruct-ltx-dit.json" || rc=1
  return $rc
}

# The dev transformer (weights/ltx25-dev/transformer_full, the Diffusers
# `transformer_full/`, with the ltx25 connectors) and the distilled LoRA
# (the Diffusers copy carries the single-file LoRA's tensors under the same
# names, plus the connectors' that the single file does not have) for
# `a2vid_two_stage.py`, plus the shared packs; not the distilled DiT.
weights_ltx25_dev() {
  local L="$W/ltx25" o="$UW/LTX-2.5" rc=0
  weights_ltx25_common || rc=1
  pyn "$HERE/reconstruct.py" --plan ltx25_transformer --src "T=$W/ltx25-dev/transformer_full" --src "C=$L/connectors" \
    --repo Lightricks/LTX-2.5 --revision "$LTX_REV" --files diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors \
    --out-root "$o" --report "$OUT/reconstruct-ltx-dit-dev.json" || rc=1
  pyn "$HERE/reconstruct.py" --plan ltx25_lora --src "$L/ltx-2.5-22b-distilled-lora-450-bf16.safetensors" \
    --repo Lightricks/LTX-2.5 --revision "$LTX_REV" --files loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors \
    --out-root "$o" --report "$OUT/reconstruct-ltx-lora.json" || rc=1
  return $rc
}

weights_ltx25_common() {
  local L="$W/ltx25" o="$UW/LTX-2.5" rc=0
  pyn "$HERE/reconstruct.py" --plan ltx25_upsampler --src "$L/latent_upsampler" --repo Lightricks/LTX-2.5 \
    --revision "$LTX_REV" --files latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors \
    --out-root "$o" --report "$OUT/reconstruct-ltx-up.json" || rc=1
  pyn "$HERE/reconstruct.py" --plan ltx25_video_vae --src "$L/vae" --repo Lightricks/LTX-2.5 \
    --revision "$LTX_REV" --files vae/ltx-2.5-video-vae-conv-bf16.safetensors \
    --out-root "$o" --report "$OUT/reconstruct-ltx-vae.json" || rc=1
  pyn "$HERE/reconstruct.py" --plan ltx25_audio_vae --src "A=$L/audio_vae" --src "V=$L/vocoder" \
    --repo Lightricks/LTX-2.5 --revision "$LTX_REV" --files vae/ltx-2.5-audio-vae-bf16.safetensors \
    --out-root "$o" --report "$OUT/reconstruct-ltx-avae.json" || rc=1
  pyn "$HERE/reconstruct.py" --plan ltx25_text_encoder --src "G=$L/text_encoder" --src "C=$L/connectors" \
    --repo Lightricks/LTX-2.5 --revision "$LTX_REV" --files text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors \
    --out-root "$o" --report "$OUT/reconstruct-ltx-te.json" || rc=1
  return $rc
}

# Headers only (keys, dtypes, shapes, metadata) — to plan the LTX-2.5
# single-file reconstruction; no weights are downloaded here.
info_ltx25() {
  mkdir -p "$OUT/ltx25-headers"
  pyn - "$OUT/ltx25-headers" "$W/ltx25" "$HERE" <<'EOF'
import json, sys, struct, pathlib
sys.path.insert(0, sys.argv[3])
import reconstruct as R
out = pathlib.Path(sys.argv[1]); local = pathlib.Path(sys.argv[2])
print("token:", "yes" if R.hf_token() else "no")
files = ["diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
         "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
         "vae/ltx-2.5-video-vae-conv-bf16.safetensors", "vae/ltx-2.5-audio-vae-bf16.safetensors",
         "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"]
for f in files:
    try:
        raw, h = R.remote_header("Lightricks/LTX-2.5", "main", f)
        oid, size = R.lfs_oid("Lightricks/LTX-2.5", "main", f)
        h["__lfs__"] = {"oid": oid, "size": size, "hlen": len(raw)}
        (out / (f.replace("/", "__") + ".json")).write_text(json.dumps(h))
        print("ok", f, len(h))
    except Exception as e:
        print("FAIL", f, e)
for p in sorted(local.rglob("*.safetensors")):
    with open(p, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; h = json.loads(fh.read(n))
    (out / ("local__" + str(p.relative_to(local)).replace("/", "__") + ".json")).write_text(json.dumps(h))
for p in sorted(local.rglob("*.json")):
    if p.stat().st_size < 2_000_000:
        (out / ("localcfg__" + str(p.relative_to(local)).replace("/", "__"))).write_text(p.read_text())
EOF
}

# Official LPIPS (lpips.LPIPS(net="alex"), sol-engine tools/vision/lpips_judge.py)
# on the fixture pairs the Rust port is pinned to (scripts/gpu/lpips_ref.py).
# Needs an image whose python3 has torch + torchvision (the plain PyTorch image).
lpips_ref() {
  local root="$HERE/../../.."
  python3 -c 'import torch, torchvision' || return 1
  python3 -c 'import lpips, scipy, tqdm' 2>/dev/null \
    || python3 -m pip install -q --no-deps lpips==0.1.4 2>/dev/null \
    || python3 -m pip install -q --break-system-packages --no-deps lpips==0.1.4 || return 1
  python3 -c 'import scipy, tqdm' 2>/dev/null \
    || python3 -m pip install -q scipy tqdm 2>/dev/null \
    || python3 -m pip install -q --break-system-packages scipy tqdm || return 1
  python3 "$root/scripts/gpu/lpips_ref.py" "$root/crates/fastvideo-gpucheck/fixtures/lpips" "$OUT/lpips-ref.json"
}

# ------------------------------------------------------------------ cells
smi_start() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 >"$1/smi.log" 2>/dev/null & echo $!; }
smi_peak() { sort -n "$1/smi.log" 2>/dev/null | tail -1; }

# The pod's own memory (its cgroup): `free` in box.txt shows the host's RAM,
# not the pod's share of it. A worker the kernel OOM-kills dies with SIGKILL
# and prints nothing (FastVideo's parent then says only "See stack trace for
# root cause"); the oom_kill count is the evidence.
# cg_dir: "v2 <dir>" or "v1 <dir>" for this process's memory cgroup, from
# /proc/self/cgroup (v2's "0::<path>", v1's memory controller line) under
# /sys/fs/cgroup, else the mount's root (a private cgroup namespace); empty
# when neither has the files.
cg_dir() {
  local p
  p="$(awk -F: '$1 == "0" && $2 == "" {print $3; exit}' /proc/self/cgroup 2>/dev/null)"
  if [[ -n "$p" && -f "/sys/fs/cgroup${p%/}/memory.current" ]]; then echo "v2 /sys/fs/cgroup${p%/}"; return 0; fi
  if [[ -f /sys/fs/cgroup/memory.current ]]; then echo "v2 /sys/fs/cgroup"; return 0; fi
  p="$(awk -F: '$2 ~ /(^|,)memory(,|$)/ {print $3; exit}' /proc/self/cgroup 2>/dev/null)"
  if [[ -n "$p" && -f "/sys/fs/cgroup/memory${p%/}/memory.usage_in_bytes" ]]; then
    echo "v1 /sys/fs/cgroup/memory${p%/}"; return 0; fi
  if [[ -f /sys/fs/cgroup/memory/memory.usage_in_bytes ]]; then echo "v1 /sys/fs/cgroup/memory"; fi
  return 0
}
read -r CG_VER CG_DIR <<<"$(cg_dir)"
# cg_mem <what>, in bytes (oom_kills: a count); prints nothing when unknown.
#   max        the pod's RAM limit
#   used       process memory: anon + shmem (v2) / total_rss + total_shmem (v1),
#              without the page cache, which a weight-heavy cell fills up to
#              the limit without any risk of an OOM kill
#   peak       the cgroup's exact peak since the POD started, page cache
#              included (v2 memory.peak, v1 memory.max_usage_in_bytes):
#              cumulative over earlier cells, not this cell's
#   oom_kills  processes the kernel OOM-killed in this cgroup so far
cg_mem() {
  local stat_awk='$1 == a || $1 == b {s += $2; n++} END {if (n) printf "%.0f\n", s}'
  case "${CG_VER:-}:$1" in
    v2:max) cat "$CG_DIR/memory.max" 2>/dev/null ;;
    v1:max) cat "$CG_DIR/memory.limit_in_bytes" 2>/dev/null ;;
    v2:used) awk -v a=anon -v b=shmem "$stat_awk" "$CG_DIR/memory.stat" 2>/dev/null ;;
    v1:used) awk -v a=total_rss -v b=total_shmem "$stat_awk" "$CG_DIR/memory.stat" 2>/dev/null ;;
    v2:peak) cat "$CG_DIR/memory.peak" 2>/dev/null ;;
    v1:peak) cat "$CG_DIR/memory.max_usage_in_bytes" 2>/dev/null ;;
    v2:oom_kills) awk '$1 == "oom_kill" {print $2}' "$CG_DIR/memory.events" 2>/dev/null ;;
    v1:oom_kills) awk '$1 == "oom_kill" {print $2}' "$CG_DIR/memory.oom_control" 2>/dev/null ;;
  esac
  return 0
}
# Bytes to MiB for cell.json; empty, "max" (v2) or v1's near-2^63 "no limit" -> null.
mib_or_null() { [[ "${1:-}" =~ ^[0-9]{1,18}$ ]] && (( $1 < 1 << 50 )) && echo $(( $1 >> 20 )) || echo null; }
# "<used> of <limit> MiB" for live.log, leaving out what is unknown.
ram_txt() {
  local s=""
  [[ "$1" != null ]] && s="ram ${1} MiB"
  [[ "$2" != null ]] && s="${s:-ram ?} of ${2} MiB"
  echo "${s:-ram unknown (no memory cgroup)}"
}
mem_start() { ( while :; do cg_mem used; sleep 1; done ) >"$1/mem.log" 2>/dev/null & echo $!; }
mem_peak() { sort -n "$1/mem.log" 2>/dev/null | tail -1; }

gpu_clean() {
  local used i
  for i in $(seq 1 30); do
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')"
    [[ -n "$used" && "$used" -lt 1024 ]] && return 0
    (( i == 10 )) && nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9
    sleep 2
  done
  return 1
}

# run_cell <name> <cmd...>: timeout, stdout/stderr, nvidia-smi peak, the pod's
# RAM peak / limit and OOM kills (cg_mem), cell.json.
run_cell() {
  local name="$1"; shift
  local c="$OUT/$name" t0 rc smi mem oom0 oom1
  if [[ -n "${UP_CELLS:-}" && " $UP_CELLS " != *" $name "* ]]; then return 0; fi
  mkdir -p "$c"
  gpu_clean || log "WARN GPU not clean before $name"
  log "▶ cell $name"
  t0=$(date +%s)
  smi="$(smi_start "$c")"
  mem="$(mem_start "$c")"
  oom0="$(cg_mem oom_kills)"
  (cd "$c" && timeout --signal=TERM --kill-after=30 "${UP_CELL_TIMEOUT_S:-5400}" "$@") >"$c/stdout.log" 2>"$c/stderr.log"
  rc=$?
  kill "$smi" "$mem" 2>/dev/null
  oom1="$(cg_mem oom_kills)"
  local secs=$(( $(date +%s) - t0 )) peak ram ram_max pod_peak ooms=null
  peak="$(smi_peak "$c")"
  ram="$(mib_or_null "$(mem_peak "$c")")"
  ram_max="$(mib_or_null "$(cg_mem max)")"
  pod_peak="$(mib_or_null "$(cg_mem peak)")"
  [[ "$oom0" =~ ^[0-9]+$ && "$oom1" =~ ^[0-9]+$ ]] && ooms=$(( oom1 - oom0 ))
  # peak_ram_mib: this cell's sampled process memory (no page cache);
  # pod_peak_mib_cumulative: the cgroup's exact peak since the pod started.
  printf '{"cell":"%s","exit":%s,"seconds":%s,"peak_smi_mib":%s,"peak_ram_mib":%s,"ram_limit_mib":%s,"pod_peak_mib_cumulative":%s,"oom_kills":%s,"started":%s}\n' \
    "$name" "$rc" "$secs" "${peak:-null}" "$ram" "$ram_max" "$pod_peak" "$ooms" "$t0" >"$c/cell.json"
  if (( rc == 0 )); then log "ok $name ${secs}s peak ${peak}MiB $(ram_txt "$ram" "$ram_max")"; else
    log "FAIL $name ${secs}s exit=$rc $(ram_txt "$ram" "$ram_max")$([[ "$ooms" != null ]] && echo ", oom_kills=$ooms")"
    [[ "$ooms" =~ ^[1-9] ]] && log "FAIL $name: the kernel OOM-killed $ooms process(es) in this pod during the cell (host RAM, not GPU)"
    tail -15 "$c/stderr.log" | tee -a "$LIVE" >&2; fi
}

# sol-engine MiniMax-H3 RTX5090 profile: env from config/minimax_h3/rtx5090_<arm>.toml,
# then the reference's own run_minimax_h3_gpu.sh (which writes benchmark.json).
cell_sol_h3_rtx() {
  local arm="$1" prompt="$2" name="sol-h3r5090-$1-$2" envs
  if [[ -n "${UP_CELLS:-}" && " $UP_CELLS " != *" $name "* ]]; then return 0; fi
  envs="$(python3 - "$SRC/sol-engine/config/minimax_h3/rtx5090_${arm}.toml" <<'EOF'
import sys, tomllib, shlex
env = tomllib.load(open(sys.argv[1], "rb"))["env"]
print(" ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items()))
EOF
)"
  local extra=(H3_MODEL_PATH="$UW/MiniMax-H3" H3_MODEL_SUBFOLDER=FL2VA HF_HUB_OFFLINE=1
    PYTHON_BIN="$UP/sol-h3-rtx5090/bin/python" H3_ROOT="$UP/cache/h3-rtx5090")
  if [[ "$prompt" == ours ]]; then
    extra+=(H3_PROMPT="$PROMPT_OURS" H3_SEED="$SEED_OURS")
  fi
  mkdir -p "$UP/cache/h3-rtx5090"
  # shellcheck disable=SC2086
  eval "run_cell $name env $envs \"\${extra[@]}\" OUT_DIR=\"$OUT/$name\" \
    bash \"$SRC/sol-engine/models/minimax_h3/RTX5090/run_minimax_h3_gpu.sh\""
}

cell_sol_h3_4step() {
  run_cell sol-h3-4step-ours "$UP/sol-h3-4step/bin/python" "$HERE/bench_sol_h3_4step.py" \
    --sol-h3 "$SRC/sol-engine/models/minimax_h3/Sol-H3" --model "$UW/MiniMax-H3" \
    --adapter "$W/FastH3-4-step-Preview-v1-LoRA/dense-datafree/adapter_model.safetensors" \
    --prompt "$PROMPT_OURS" --seed "$SEED_OURS" --repeats 3 --te-offload --out "$OUT/sol-h3-4step-ours"
}

cell_ltx25() {
  local wl="$1" arm="$2" prompt="$3" name="sol-ltx25-$1-$2-$3" geo seed p
  case "$wl" in
    4k5s) geo=(--width 3840 --height 2176 --num-frames 121) ;;
    1080p20s) geo=(--width 1920 --height 1088 --num-frames 481) ;;
  esac
  local L="$UW/LTX-2.5"
  if [[ "$prompt" == ours ]]; then p="$PROMPT_OURS"; seed="$SEED_OURS"; else
    p="$(cat "$SRC/sol-engine/models/ltx25/prompts/p01_multishot.txt")"; seed=42; fi
  run_cell "$name" env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
    "$UP/sol-ltx25/LTX-2/.venv/bin/python" "$HERE/bench_ltx25.py" --sol-engine "$SRC/sol-engine" \
    --arm "$arm" --result "$OUT/$name/result.json" -- \
    --pipeline bf16 --metrics "$OUT/$name/benchmark.json" -- \
    --transformer-path "$L/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors" \
    --text-encoder-path "$L/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors" \
    --video-vae-path "$L/vae/ltx-2.5-video-vae-conv-bf16.safetensors" \
    --audio-vae-path "$L/vae/ltx-2.5-audio-vae-bf16.safetensors" \
    --spatial-upsampler-path "$L/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors" \
    --offload cpu "${geo[@]}" --frame-rate 24 --seed "$seed" --prompt "$p" --output-path "$OUT/$name/out.mp4"
}

# FastVideo upstream. One GPU => --num-gpus 1; sm_120 => Triton VSA kernel.
cell_fv() {
  local name="$1" recipe="$2"; shift 2
  local fa4=(--no-fa4)
  [[ "${UP_FV_FA4:-0}" == 1 ]] && fa4=(--fa4)
  run_cell "$name" env PYTHONUNBUFFERED=1 "$UP/fastvideo/bin/python" "$HERE/bench_fastvideo.py" \
    --fastvideo-src "$SRC/FastVideo" --recipe "$recipe" --out "$OUT/$name" --repeats "${UP_FV_REPEATS:-3}" -- \
    --prompt "$PROMPT_OURS" --seed "$SEED_OURS" --num-gpus 1 --vsa-kernel triton "${fa4[@]}" "$@"
}

# FastWan2.1 1.3B DMD (FastVideo basic_dmd.py: VSA 0.8, 3 steps), 480x832x81,
# the matrix's five prompts; one warm-up, median of UP_FV_REPEATS per prompt.
cell_fv_fastwan() {
  local name="${1:-fv-fastwan13-dmd}"; shift || true
  run_cell "$name" env PYTHONUNBUFFERED=1 "$UP/fastvideo/bin/python" "$HERE/bench_fastwan.py" \
    --model "$W/fastwan21-1.3b" --out "$OUT/$name" --repeats "${UP_FV_REPEATS:-3}" \
    --prompts "$HERE/../prompts-eval.json" "$@"
}

# Wan checkpoints (were on the old EU volume fv-weights-h3-ltx-hy; since 2026-10-13 the EU volume
# holds H3 + LTX only, so mount a volume with them or fetch them from R2), one prompt (ours),
# each at FastVideo's own sampling defaults for the checkpoint, dense
# FLASH_ATTN, the same warm-up + median-of-repeats methodology.
cell_fv_wan() {
  local name="$1" dir="$2" hf="$3"; shift 3
  run_cell "$name" env PYTHONUNBUFFERED=1 "$UP/fastvideo/bin/python" "$HERE/bench_fastwan.py" \
    --model "$W/$dir" --hf-name "$hf" --out "$OUT/$name" --repeats "${UP_FV_REPEATS:-3}" \
    --prompt "$PROMPT_OURS" --seed "$SEED_OURS" --attention FLASH_ATTN "$@"
}

run_cells() {
  cell_fv_fastwan fv-fastwan13-dmd
  # Wan2.1 T2V-14B at 480p, the recipe of our wan14 cells (FastVideo WanT2V480PConfig:
  # flow_shift 3.0; the checkpoint's registry default is the 720p config, shift 5.0).
  cell_fv_wan fv-wan21-14b wan21-t2v-14b Wan2.1-T2V-14B-Diffusers --steps 50 --guidance-scale 5.0 \
    --height 480 --width 832 --num-frames 81 --flow-shift 3.0
  # Wan2.2 TI2V-5B at the checkpoint's defaults (50 steps, CFG 5, shift 5,
  # 24 fps): text-to-video over the five prompts (as our wan5b cell), and
  # image-to-video on the 832x480 fixture (FastVideo generates TI2V at the
  # 480x832 area). UP_FV_REPEATS=1 for one run per prompt.
  cell_fv_wan fv-wan22-5b wan22-ti2v-5b Wan2.2-TI2V-5B-Diffusers --height 704 --width 1280 --num-frames 121 \
    --prompts "$HERE/../prompts-eval.json"
  cell_fv_wan fv-wan22-5b-i2v wan22-ti2v-5b Wan2.2-TI2V-5B-Diffusers --height 480 --width 832 --num-frames 121 \
    --image "$HERE/../fixtures/ti2v-beach-832x480.jpg" --prompt "$TI2V_PROMPT"
  # FastWan2.2 TI2V-5B FullAttn (wan-turbo) at its model card recipe: 3 DMD
  # steps (1000/757/522, the checkpoint's SamplingParam), 704x1280x121 at
  # 24 fps, dense FLASH_ATTN, over the five prompts (as our fw22 cell).
  cell_fv_wan fv-fastwan22-5b fastwan22-ti2v-5b FastWan2.2-TI2V-5B-FullAttn-Diffusers --height 704 --width 1280 \
    --num-frames 121 --prompts "$HERE/../prompts-eval.json"
  # SF-Wan: the five prompts of prompts-eval.json, as the sfwan13 cells with FV_PROMPTS=5.
  cell_fv_wan fv-sfwan13 sfwan21-1.3b SFWan2.1-T2V-1.3B-Diffusers --prompts "$HERE/../prompts-eval.json"
  local g768=(--height 768 --width 1344 --num-frames 124) g480=(--height 480 --width 832 --num-frames 124)
  local f8="$UW/FastVideo-FastH3-8-Step-V2" lora="$W/FastH3-4-step-Preview-v1-LoRA"
  # FastVideo (short cells first)
  cell_fv fv-fasth3-8step-768p 8step --model-path "$f8" "${g768[@]}"
  cell_fv fv-fasth3-8step-480p 8step --model-path "$f8" "${g480[@]}"
  cell_fv fv-fasth3-4step-vsa-768p lora --model-path "$UW/MiniMax-H3" --lora-path "$lora/vsa-datafree/adapter_model.safetensors" "${g768[@]}"
  cell_fv fv-fasth3-4step-vsa-480p lora --model-path "$UW/MiniMax-H3" --lora-path "$lora/vsa-datafree/adapter_model.safetensors" "${g480[@]}"
  cell_fv fv-fasth3-4step-dense-768p lora --model-path "$UW/MiniMax-H3" --lora-path "$lora/dense-datafree/adapter_model.safetensors" "${g768[@]}"
  cell_fv fv-h3-base-768p base --model-path "$UW/MiniMax-H3" --steps 50 --profile strict \
    --no-inference-torch-compile "${g768[@]}"
  # sol-engine
  cell_sol_h3_4step
  local arm
  for arm in fullopt sol dense; do cell_sol_h3_rtx "$arm" ours; done
  for arm in fullopt sol dense; do cell_sol_h3_rtx "$arm" demo; done
  for wl in 4k5s 1080p20s; do for arm in sol dense; do cell_ltx25 "$wl" "$arm" ours; done; done
}

# shellcheck source=scripts/gpu/upstream/oracle.sh
. "$HERE/oracle.sh"

log "pod.sh start steps: ${UP_STEPS:-}"
info_box
ensure_base >>"$OUT/steps.log" 2>&1 || log "WARN ensure_base failed"
# UP_STEPS_BG run concurrently with UP_STEPS (e.g. weight conversion while
# venvs install); both are awaited before the final info.
bg=""
if [[ -n "${UP_STEPS_BG:-}" ]]; then
  ( for s in $UP_STEPS_BG; do run_step "$s"; done ) &
  bg=$!
fi
for s in ${UP_STEPS:-info:box}; do run_step "$s"; done
[[ -n "$bg" ]] && wait "$bg"
unset R2_KEY_ID R2_KEY_SECRET O2_KEY_ID O2_KEY_SECRET
info_box
log "pod.sh done"
