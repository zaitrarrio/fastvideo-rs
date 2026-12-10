#!/usr/bin/env bash
# SSH-free Runpod driver: one RTX PRO 6000 pod on the CI image for a pushed
# commit, driven entirely through the REST API and the pod's HTTPS proxy.
# For hosts (sandboxes, CI) that can reach https://*.runpod.io but not TCP 22.
#
#   runpod-http.sh run [sha]     run the fv-lab tier $FV_FAMILY (default rtx6000):
#                                every family retired to fv-lab (fv-lab-retired.sh
#                                FV_LAB_RETIRED: rtx6000, techniques, b6, ..., wan,
#                                oracle; the restored modes precision-nvfp4,
#                                ltxvae-gen) runs `fv-lab pod up --yes --wait`
#                                (docs/adr/0019-fv-lab.md §10, §12); FV_DRY_RUN=1
#                                prints the route and the command, creates nothing.
#                                runpod-matrix.sh, the script path, is gone: it had
#                                no family left after §22's S8 (§22.20), so any
#                                other name is refused (exit 1) before any pod.
#                                A family retired with no tier (fv-lab-retired.sh
#                                FV_SCRIPT_RETIRED, §18: h3, b4b, writer, sfwan, ...)
#                                is refused (exit 2) with what replaces it, as are
#                                `all` and `plan` for it
#   runpod-http.sh weights       weight gate only (verify-weights.sh), no cells
#   runpod-http.sh kernels [sha] fv-gpucheck kernels (every kernel vs host math;
#                                FV_KERNEL_GROUPS=a,b runs only those groups, e.g.
#                                sdpa_rule,attn3_bench for ADR-0024 step 2)
#   runpod-http.sh all [sha]     was kernels, then runpod-matrix.sh's $FV_FAMILY cells,
#                                on one pod; with the script gone (§22.20) it is
#                                refused for every family: run `kernels`, then `run`
#   runpod-http.sh upstream [sha] upstream Python references (scripts/gpu/upstream/pod.sh):
#                                UP_IMAGE_TARGET picks the baked image
#                                ghcr.io/…/fastvideo-rs-upstream-<target>:sha-<sha>;
#                                UP_STEPS / UP_CELLS select work. All writes stay on
#                                the container disk (UP_LOCAL=1). With a weights:ltx25*
#                                step (or UP_HUB_TOKEN=1) the pod gets HF_TOKEN as the
#                                Runpod secret reference {{ RUNPOD_SECRET_fv_hf_token }}
#                                (docs/ops/runpod-secrets.md); with an r2:<tree> step
#                                the R2 weights key as the references
#                                {{ RUNPOD_SECRET_fv_r2_access_key_id }} /
#                                {{ RUNPOD_SECRET_fv_r2_secret_access_key }} (ADR-0019 §21)
#   runpod-http.sh attach <pod> <tag>  re-attach to a running pod (wait, collect, delete)
#   runpod-http.sh status <pod>  print live.log from a running pod
#   runpod-http.sh down <pod>    destroy a pod
#   runpod-http.sh plan [sha] [tag]  print the pod body `run` would send (no pod, no
#                                price check): the payload golden of fv-lab pod up
#                                (scripts/gpu/tests/fv-lab-goldens.sh). The volume's
#                                datacentre comes from FV_PLAN_VOLUME="<id> <dc>" or,
#                                without it, the API lookup `run` makes. For a
#                                retired family: `fv-lab pod up` without --yes (its plan);
#                                the script body only for gold and the experiment tiers,
#                                any other name refused (exit 2; ADR-0019 §22.20)
#   runpod-http.sh plan-upstream [sha] [tag]  print the pod body `upstream` would send
#                                (no pod, no price check): the payload golden of the
#                                upstream pods of `fv-lab oracle` (fv-lab-goldens.sh;
#                                docs/adr/0019-fv-lab.md §19). UP_SHA (the full commit
#                                the pod clones) defaults to `git rev-parse <sha>`
#
# The pod's start command runs everything; results are published read-only on
# port 8000 (python http.server over /workspace/runs) and fetched through
# https://<pod>-8000.proxy.runpod.net. The pod is always deleted at the end,
# and a wall-clock cap (FV_POD_CAP_S, default 4h) deletes it regardless: the
# driver's backstop, and the pod's own cap watchdog (start_cmd: FV_POD_CAP_S
# after the container starts, the pod deletes itself with the pod-scoped key,
# so a dead driver cannot leave it running); the pod also deletes itself after
# FV_IDLE_GPU_MIN (default 10) minutes at 0 % GPU once it has used the GPU
# (idle_watchdog). Both self-deletes are GraphQL podTerminate: Runpod refuses
# the pod-scoped key a REST DELETE (HTTP 403; ADR-0023 §4).
#
# RUNPOD_VOLUME_NAME may name several weight volumes; the one whose DC has
# stock for the GPU is used. RUNPOD_NO_VOLUME=1 mounts none and takes any
# datacenter (weight-free work: kernels, upstream bench:attn / bench:attn_dc);
# RUNPOD_CLOUD_TYPE=COMMUNITY allows community hosts; RUNPOD_ALLOWED_CUDA
# (a space list, e.g. "13.0") restricts hosts to exactly those CUDA labels. The
# default is scripts/gpu/runpod-cuda.sh fv_runpod_cuda: none today, because
# REST cannot name the 13.1 / 13.2 hosts ("13.0" alone hides every RTX PRO
# 6000); instead the pod checks its driver (>= FV_MIN_DRIVER, default 580) and
# stops early if older.
# Env: FV_FAMILY (an fv-lab tier, default rtx6000; rtx5090 is the
# sol-engine RTX 5090 suite), RUNPOD_GPU_TYPE (default RTX PRO 6000), RUNPOD_API_KEY, RUNPOD_VOLUME_ID (default: volume named
# fv-weights-h3-ltx-500), FV_CELLS (subset of cells), FV_GEN_TIMEOUT_S
# (per-cell cap, default 3600), FV_PROMPTS / FV_LPIPS (forwarded to
# runpod-matrix.sh), FV_EXTRA_ENV (space-separated K=V for cells),
# FV_MIN_RAM_GB (CreatePodRequest gpu.minRamPerGpu, whole GB: the pod's host RAM floor;
# unset = Runpod's default floor of 8 GB per GPU, above which the host's share
# decides; too small a share is the suspected cause of the 2026-10-26 upstream
# H3 LoRA failure, docs/oracle.md "Upstream cells: host RAM"; an fv-lab tier's
# floor is its min_ram_gb in lab/tiers.toml, ADR-0019 §16.10),
# FV_AVOID_MACHINES (space-separated Runpod machine ids: a pod placed on one
# is deleted at once and created again),
# FV_R2_TREES (the script runner's R2 trees, ADR-0019 §21.8: r2-stage.sh made
# fv-lab's merged weight root before runpod-matrix.sh ran) went with the
# script path (§22.20): set, it is refused; a volume+r2 tier fetches its trees
# itself (fv-lab pod up).
# FV_POD_FILES / FV_POD_SCRIPT (local files shipped in the pod's env, one run
# instead of runpod-matrix.sh) went with scripts/gpu/sol-bench-pod.sh, their
# only user, after its tiers' GPU check (docs/adr/0019-fv-lab.md §23.10): set,
# either is refused.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Bash reads a script as it runs; a runs lasts hours, so run from a private
# copy and let the repo copy be edited meanwhile.
if [[ -z "${FV_HTTP_COPY:-}" ]]; then
  copy="$(mktemp "${TMPDIR:-/tmp}/runpod-http.XXXXXX")"
  cp "${BASH_SOURCE[0]}" "$copy"
  FV_HTTP_COPY="$copy" FV_HTTP_HERE="$HERE" exec bash "$copy" "$@"
fi
# The private copy is removed when this run ends: at exit (the trap; bash
# reads nothing more of the script then) or just before `exec fv-lab`. Only
# the copy this run was started as: when this file is not FV_HTTP_COPY (the
# repository's script, run with FV_HTTP_COPY already set), nothing is removed.
# No background process of this run reads the script (the pod's start
# commands are heredocs sent to the pod; the backstop is its own bash -c).
OWN_COPY=""
[[ "${BASH_SOURCE[0]}" == "${FV_HTTP_COPY:-}" ]] && OWN_COPY="$FV_HTTP_COPY"
trap '[[ -z "$OWN_COPY" ]] || rm -f -- "$OWN_COPY"' EXIT
HERE="${FV_HTTP_HERE:-$HERE}"
# shellcheck source-path=SCRIPTDIR source=runpod-price.sh
source "$HERE/runpod-price.sh"
# shellcheck source-path=SCRIPTDIR source=volumes.sh
source "$HERE/volumes.sh"
# shellcheck source-path=SCRIPTDIR source=runpod-cuda.sh
source "$HERE/runpod-cuda.sh"
# shellcheck source-path=SCRIPTDIR source=fv-lab-retired.sh
source "$HERE/fv-lab-retired.sh"
ROOT="$(cd "$HERE/../.." && pwd)"
# Runpod REST API v2 (v1 at rest.runpod.io is retired: its name no longer resolves).
API="${RUNPOD_API_BASE:-https://api.runpod.io/v2}"
GPU="${RUNPOD_GPU_TYPE:-NVIDIA RTX PRO 6000 Blackwell Server Edition}"
# EU only since 2026-10 (scripts/gpu/volumes.sh); the US name joins the list
# again once FV_US_VOLUME_NAME is set there.
VOL_NAME="${RUNPOD_VOLUME_NAME:-$FV_EU_VOLUME_NAME${FV_US_VOLUME_NAME:+ $FV_US_VOLUME_NAME}}"
# shellcheck disable=SC2086 # a space-separated list of names
fv_check_volume $VOL_NAME "${RUNPOD_VOLUME_ID:-}"
MAX_DPH="${RUNPOD_GPU_MAX_DPH:-5}"
CAP_S="${FV_POD_CAP_S:-14400}"
FAMILY="${FV_FAMILY:-rtx6000}"
[[ "${1:-}" == upstream || "${1:-}" == plan-upstream ]] && FAMILY="${FV_FAMILY:-upstream}"
OUT_ROOT="$ROOT/artifacts/runpod/$FAMILY"
# A family retired with no tier (fv-lab-retired.sh FV_SCRIPT_RETIRED,
# docs/adr/0019-fv-lab.md §18, §22) has no branch and no tier: nothing to run, plan
# or route. Refused (exit 2) before the key, any lookup or a pod.
if [[ "${1:-}" == run || "${1:-}" == all || "${1:-}" == plan ]] && fv_script_retired "$FAMILY"; then
  echo "runpod-http: $FAMILY is retired with no tier (fv-lab-retired.sh FV_SCRIPT_RETIRED, docs/adr/0019-fv-lab.md §18, §22): $(fv_script_retired_why "$FAMILY")" >&2
  exit 2
fi
# `plan`'s script body is the pod body golden of the tiers that never were
# script families (gold, FV_LAB_EXPERIMENTS); a tier retired to fv-lab gets
# fv-lab's plan. For any other name it would start the deleted
# runpod-matrix.sh (ADR-0019 §22.20): refused (exit 2) before the key, as
# `run` and `all` refuse it before any pod.
if [[ "${1:-}" == plan && "$FAMILY" != gold ]] && ! fv_lab_experiment "$FAMILY" && ! fv_lab_own "$FAMILY" && ! fv_lab_retired "$FAMILY"; then
  echo "runpod-http: $FAMILY is no fv-lab tier of fv-lab-retired.sh, gold or an experiment tier, and the script path is gone (runpod-matrix.sh had no family left and was deleted, docs/adr/0019-fv-lab.md §22.20): no body to plan; an fv-lab tier: FV_FAMILY=<tier> runpod-http.sh plan, or fv-lab pod up --sha <sha> --family <tier>" >&2
  exit 2
fi
# FV_R2_TREES (ADR-0019 §21.8) was the script runner's R2 trees: r2-stage.sh
# made fv-lab's merged weight root on the pod before runpod-matrix.sh ran. It
# went with the script path (§22.6, §22.20), r2-stage.sh with it. Refused (exit
# 2) before the key, any lookup or a pod, on every command but `down`,
# `status` and `attach`, and but `run` / `plan` of an fv-lab tier, whose route
# refuses it with its own answer (fv_lab_route: fv-lab fetches a volume+r2
# tier's trees itself).
if [[ -n "${FV_R2_TREES:-}" && -n "${FV_R2_TREES//[[:space:]]/}" ]]; then
  case "${1:-}" in
    down | status | attach) ;;
    run | plan) fv_lab_retired "$FAMILY" || { echo "runpod-http: FV_R2_TREES went with the script path (runpod-matrix.sh, r2-stage.sh; docs/adr/0019-fv-lab.md §21.8, §22.20): a volume+r2 tier fetches its trees itself: fv-lab pod up --family <tier>" >&2; exit 2; } ;;
    *) echo "runpod-http: FV_R2_TREES went with the script path (runpod-matrix.sh, r2-stage.sh; docs/adr/0019-fv-lab.md §21.8, §22.20): a volume+r2 tier fetches its trees itself: fv-lab pod up --family <tier>" >&2; exit 2 ;;
  esac
fi
# A dry run (FV_DRY_RUN=1: the route and the command, nothing created) needs no key.
[[ "${FV_DRY_RUN:-0}" == 1 ]] || : "${RUNPOD_API_KEY:?RUNPOD_API_KEY missing}"

die() { echo "runpod-http: $*" >&2; exit 1; }
# Checked before anything else runs, so a bad value never reaches jq or the API.
# FV_POD_FILES / FV_POD_SCRIPT shipped scripts/gpu/sol-bench-pod.sh, their only
# user, which went after its tiers' GPU check (docs/adr/0019-fv-lab.md §23.10):
# refused, not silently dropped, before any lookup or pod on every command that
# builds or creates one (run, weights, kernels, all, upstream, plan,
# plan-upstream, the fv-lab route). `down`, `status` and `attach` act on a pod
# that exists, so a shell that still exports them can delete one by hand.
case "${1:-}" in down | status | attach) ;; *)
for v in FV_POD_FILES FV_POD_SCRIPT; do
  [[ -z "${!v:-}" ]] || die "$v went with scripts/gpu/sol-bench-pod.sh, its only user (docs/adr/0019-fv-lab.md §23.10): the benchmark's sets are the fv-lab tiers sol-bench-<set>: fv-lab pod up --sha <sha> --family sol-bench-<set> --yes --wait (docs/perf/sol-bench.md)"
done ;;
esac
[[ -z "${UP_HUB_TOKEN:-}" || "$UP_HUB_TOKEN" == 0 || "$UP_HUB_TOKEN" == 1 ]] \
  || die "UP_HUB_TOKEN is 1 (pass the Hub token's secret reference), 0 (do not) or unset (for weights:ltx25* steps), not '$UP_HUB_TOKEN'"
[[ -z "${FV_MIN_RAM_GB:-}" || "$FV_MIN_RAM_GB" =~ ^[1-9][0-9]*$ ]] \
  || die "FV_MIN_RAM_GB is the pod's gpu.minRamPerGpu in whole GB (e.g. 192), not '$FV_MIN_RAM_GB'"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; }
rest() {
  local method="$1" path="$2" body="${3:-}"
  curl -sS --fail-with-body -X "$method" -H "Authorization: Bearer $RUNPOD_API_KEY" \
    -H 'content-type: application/json' ${body:+-d "$body"} "$API$path"
}
proxy() { curl -sS --max-time 30 --fail "https://$1-8000.proxy.runpod.net/$2"; }

# The weight volume to mount. RUNPOD_VOLUME_NAME may list several volumes
# (space-separated, e.g. "fv-weights-h3-ltx-500 <a rebuilt US volume>"); the first
# whose datacenter currently reports stock for $GPU wins, else the first.
volume() {
  if [[ -n "${RUNPOD_VOLUME_ID:-}" ]]; then
    rest GET "/network-volumes/$RUNPOD_VOLUME_ID" | jq -r '"\(.id) \(.dataCenter)"'
    return
  fi
  local vols name line first="" dc stock
  vols="$(rest GET /network-volumes)"
  for name in $VOL_NAME; do
    line="$(jq -r --arg n "$name" '.networkVolumes[] | select(.name==$n) | "\(.id) \(.dataCenter)"' <<<"$vols" | head -1)"
    [[ -n "$line" ]] || continue
    first="${first:-$line}"
    dc="${line#* }"
    stock="$(curl -sS -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'content-type: application/json' \
      https://api.runpod.io/graphql -d "{\"query\":\"{ dataCenters { id gpuAvailability { gpuTypeId stockStatus } } }\"}" \
      | jq -r --arg dc "$dc" --arg g "$GPU" '.data.dataCenters[] | select(.id==$dc) | .gpuAvailability[]? | select(.gpuTypeId==$g) | .stockStatus // empty' 2>/dev/null || true)"
    if [[ -n "$stock" ]]; then
      echo "$line"
      return
    fi
  done
  echo "$first"
}

# The pod-side idle watchdog: the pod deletes itself (pod-scoped
# RUNPOD_API_KEY / RUNPOD_POD_ID, injected by Runpod) after FV_IDLE_GPU_MIN
# minutes (default 10; 0 disables) at 0 % GPU utilization, counted once the
# GPU has been busy; before that, after FV_IDLE_GPU_GRACE_MIN (default 30:
# setup, weight reads). Independent of this shell, like the wall-clock cap.
# With `net` (upstream pods), a minute in which the pod sent at least
# FV_IDLE_NET_BYTES (default 256 KiB) also counts as busy: a reference pod
# whose GPU work is done is still in use while its runtime pod downloads the
# dumps, and scripts/gpu/oracle.sh fetches its 1 MiB keepalive.bin every
# minute while the runtime pod is up. When the heartbeats stop (the runtime
# pod is gone, or the driver died) the pod goes after FV_IDLE_GPU_MIN.
idle_watchdog() {
  local idle="${FV_IDLE_GPU_MIN:-10}" grace="${FV_IDLE_GPU_GRACE_MIN:-30}" net="${1:-}"
  [[ "$idle" == 0 ]] && return 0
  cat <<WDEOF
( used=0; n=0; tx0=0
  fv_self_delete() {
    # GraphQL podTerminate: the pod-scoped key may not DELETE through REST (HTTP 403,
    # docs/adr/0023-lab-report-and-ci-bridge.md §4). Success: HTTP 200 and no "errors".
    # The key reaches curl on stdin (-H @-), never in its argv; the answer is logged, then removed.
    _fvsd_code=\$(printf 'Authorization: Bearer %s\\n' "\$RUNPOD_API_KEY" | curl -sS --max-time 30 -o "\$1.resp" \\
      -w '%{http_code}' -X POST https://api.runpod.io/graphql -H 'Content-Type: application/json' -H @- \\
      --data "{\\"query\\":\\"mutation { podTerminate(input: {podId: \\\\\\"\$RUNPOD_POD_ID\\\\\\"}) }\\"}" 2>>"\$1")
    { cat "\$1.resp"; echo " http=\$_fvsd_code"; } >>"\$1" 2>/dev/null
    _fvsd_ok=1
    [ "\$_fvsd_code" = 200 ] && ! grep -q '"errors"' "\$1.resp" 2>/dev/null && _fvsd_ok=0
    rm -f "\$1.resp"
    return "\$_fvsd_ok"
  }
  txb() { awk 'NR > 2 { sub(/^[ \t]+/, ""); split(\$0, f, /[: ]+/); if (f[1] != "lo") s += f[10] } END { printf "%.0f", s }' /proc/net/dev 2>/dev/null || echo 0; }
  [ "$net" = net ] && tx0=\$(txb)
  while sleep 60; do
    u=\$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | sort -rn | head -1 | tr -d ' ')
    sent=0
    if [ "$net" = net ]; then tx1=\$(txb); sent=\$(( tx1 - tx0 )); tx0=\$tx1; fi
    if [ "\${u:-0}" -gt 0 ] 2>/dev/null || [ "\$sent" -ge ${FV_IDLE_NET_BYTES:-262144} ] 2>/dev/null; then used=1; n=0; else n=\$((n + 1)); fi
    lim=$grace; [ "\$used" = 1 ] && lim=$idle
    if [ "\$n" -ge "\$lim" ] && [ -n "\${RUNPOD_API_KEY:-}" ] && [ -n "\${RUNPOD_POD_ID:-}" ]; then
      echo "\$(date -u +%FT%TZ) idle \$n min at 0 % GPU: deleting pod \$RUNPOD_POD_ID" >>/tmp/idle-watchdog.log
      fv_self_delete /tmp/idle-watchdog.log
    fi
  done ) >/dev/null 2>&1 &
WDEOF
}

# $1 = image, $2 = run tag, $3 = mode (run|weights)
# The FV_POD_FILES comment inside the command below still gives
# FV_HD_POST_URL=file:///fvscratch/files/hd-upscaler.sh as its example, a knob
# refused since §22's S2 (refuse_dropped). It is kept on purpose: that comment
# is part of every pod body, so every runpod-http-*.json golden carries it, the
# frozen ones (§10, §22.19) and the restored modes' reproduced from 5987e6a4
# (§12) too, and fv-lab's pod-start.sh.in, which tests/payload_golden.rs holds
# equal to them; editing it would rewrite every pod golden for a comment
# (docs/adr/0019-fv-lab.md §22.9 item 1, §22.19). For the same reason the
# command still unpacks FV_POD_FILES_TGZ (nothing sends it since FV_POD_FILES
# went, §23.10), and keeps the preflight's pod-script comment and its
# `if [ -z "" ]` (rendered from ${FV_POD_SCRIPT:-} before FV_POD_SCRIPT went):
# the bodies are byte for byte what they were.
# Likewise its `run` / `all` block still starts
# /opt/fastvideo-rs/scripts/gpu/runpod-matrix.sh, which is gone (ADR-0019
# §22.20): no pod this driver creates reaches it (`run` and `all` route every
# tier to fv-lab and refuse anything else before a pod; kernels, weights and
# upstream do not enter the block), but `plan` still renders it, as the pod
# body golden of the tiers that never were script families (gold, h3-graphs,
# the sol-bench-<set> tiers: tests/payload_golden.rs holds fv-lab's body to it
# with that one line replaced by `fv-lab run <tier>`). Dropping the block would
# rewrite those goldens; they freeze when this driver goes (§14.6).
start_cmd() {
  local tag="$2" mode="$3"
  if [[ "$mode" == upstream ]]; then
    upstream_start_cmd "$tag"
    return
  fi
  local cells="fasth3-8step fasth3-4step-vsa fasth3-4step-dense sol-h3 sol-h3-spark ltx25-two-stage"
  # (FV_R2_TREES, ADR-0019 §21.8, rendered an R2 block before the matrix
  # here and set FV_WORK to the merged root; it went with the script path,
  # §22.20. Unset, it rendered nothing, so every body is what it was.)
  idle_watchdog
  cat <<EOF
set -u
# The pod's own wall cap (FV_POD_CAP_S, docs/adr/0023-lab-report-and-ci-bridge.md §4):
# $CAP_S s after the container starts it deletes itself with the pod-scoped key
# Runpod injects (GraphQL podTerminate), retrying each minute, whatever the driver's host did.
if [ -n "\${RUNPOD_API_KEY:-}" ] && [ -n "\${RUNPOD_POD_ID:-}" ]; then
  ( fv_self_delete() {
      # GraphQL podTerminate: the pod-scoped key may not DELETE through REST (HTTP 403,
      # docs/adr/0023-lab-report-and-ci-bridge.md §4). Success: HTTP 200 and no "errors".
      # The key reaches curl on stdin (-H @-), never in its argv; the answer is logged, then removed.
      _fvsd_code=\$(printf 'Authorization: Bearer %s\\n' "\$RUNPOD_API_KEY" | curl -sS --max-time 30 -o "\$1.resp" \\
        -w '%{http_code}' -X POST https://api.runpod.io/graphql -H 'Content-Type: application/json' -H @- \\
        --data "{\\"query\\":\\"mutation { podTerminate(input: {podId: \\\\\\"\$RUNPOD_POD_ID\\\\\\"}) }\\"}" 2>>"\$1")
      { cat "\$1.resp"; echo " http=\$_fvsd_code"; } >>"\$1" 2>/dev/null
      _fvsd_ok=1
      [ "\$_fvsd_code" = 200 ] && ! grep -q '"errors"' "\$1.resp" 2>/dev/null && _fvsd_ok=0
      rm -f "\$1.resp"
      return "\$_fvsd_ok"
    }
    sleep $CAP_S
    while :; do
      echo "\$(date -u +%FT%TZ) wall cap $CAP_S s: deleting pod \$RUNPOD_POD_ID" >>/tmp/cap-watchdog.log
      fv_self_delete /tmp/cap-watchdog.log && break
      sleep 60
    done ) >/dev/null 2>&1 &
fi
# All writes on the container disk: the weight volume is read-only for us
# (some hosts have silently dropped data writes to it).
SCRATCH=/fvscratch
OUT=\$SCRATCH/runs/$FAMILY/$tag
mkdir -p "\$OUT"
# FV_POD_FILES: local files shipped in the pod's env (a base64 tar.gz),
# unpacked into \$SCRATCH/files (e.g. FV_HD_POST_URL=file:///fvscratch/files/hd-upscaler.sh).
if [ -n "\${FV_POD_FILES_TGZ:-}" ]; then
  mkdir -p \$SCRATCH/files && echo "\$FV_POD_FILES_TGZ" | base64 -d | tar -xz -C \$SCRATCH/files
fi
FV=/opt/fastvideo-rs/target/release/fv-gpucheck
if "\$FV" serve --help >/dev/null 2>&1; then
  "\$FV" serve --dir \$SCRATCH/runs --port 8000 >"\$OUT/http.log" 2>&1 &
else
  # Images before fv-gpucheck serve: Python's server (needs apt on the box).
  ( apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq python3-minimal >/dev/null 2>&1
    cd \$SCRATCH/runs && exec python3 -m http.server 8000 ) >"\$OUT/http.log" 2>&1 &
fi
{
  echo "image_build_id=\$(cat /opt/fastvideo-rs/target/release/fv-gpucheck.build-id 2>/dev/null)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
} >"\$OUT/box.txt" 2>&1
# The CUDA 13 image needs driver >= ${FV_MIN_DRIVER:-580}. Hosts are not
# filtered by allowedCudaVersions by default (that filter can hide stock), so
# stop here on an older driver instead of failing later.
drv=\$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | cut -d. -f1)
if [ -n "\$drv" ] && [ "\$drv" -lt ${FV_MIN_DRIVER:-580} ]; then
  echo "driver_too_old=\$drv" >>"\$OUT/box.txt"
  echo "done $tag" >"\$OUT/DONE"
  exec sleep infinity
fi
# kernels mode needs no weights (and may run without a volume).
if [ "$mode" != kernels ]; then
( cd /workspace/weights && for d in *; do echo "== \$d"; find -L "\$d" -maxdepth 3 \( -name '*.safetensors' -o -name '*.json' \) -printf '%s %p\n' 2>/dev/null | head -60; done ) >"\$OUT/tree.txt" 2>&1
# A pod script (FV_POD_SCRIPT) gates each of its cells on its own trees.
if [ -z "" ]; then
FV_WEIGHTS=/workspace/weights bash /opt/fastvideo-rs/scripts/gpu/verify-weights.sh $cells >"\$OUT/weights.log" 2>&1
echo "exit=\$?" >>"\$OUT/weights.log"
fi
# Tiny-autoencoder weights (taeh3, taeltx2_3_wide) onto the container disk;
# the matrix's *-taeh3 / *-taehv cells read them from \$SCRATCH/tae.
if [ "${FV_SKIP_TAE:-0}" != 1 ] && [ -f /opt/fastvideo-rs/scripts/gpu/fetch-tae.sh ]; then
  bash /opt/fastvideo-rs/scripts/gpu/fetch-tae.sh \$SCRATCH/tae >"\$OUT/tae.log" 2>&1
  echo "exit=\$?" >>"\$OUT/tae.log"
fi
fi
if [ "$mode" = kernels ] || [ "$mode" = all ]; then
  cd "\$OUT" && env ${FV_EXTRA_ENV:-} /opt/fastvideo-rs/target/release/fv-gpucheck --keep-going --out "\$OUT/gpucheck" kernels${FV_KERNEL_GROUPS:+ --groups "$FV_KERNEL_GROUPS"} >"\$OUT/kernels.out" 2>&1
  echo "exit=\$?" >>"\$OUT/kernels.out"
  cp "\$OUT"/gpucheck/*.json "\$OUT"/ 2>/dev/null
fi
if [ "$mode" = run ] || [ "$mode" = all ]; then
  env ${FV_EXTRA_ENV:-} FV_WORK=/workspace FV_SCRATCH=\$SCRATCH FV_RUN_TAG=$tag FV_CELLS="${FV_CELLS:-}" \
    ${FV_PROMPTS:+FV_PROMPTS="$FV_PROMPTS"} ${FV_LPIPS:+FV_LPIPS=$FV_LPIPS} \
    FV_GEN_TIMEOUT_S=${FV_GEN_TIMEOUT_S:-3600} \
    bash /opt/fastvideo-rs/scripts/gpu/runpod-matrix.sh $FAMILY >"\$OUT/matrix.out" 2>&1
  echo "matrix_exit=\$?" >>"\$OUT/matrix.out"
fi
echo "done $tag" >"\$OUT/DONE"
exec sleep infinity
EOF
}

# Upstream mode: no fv-gpucheck in the image. Serve /workspace/runs with the
# image's Python, clone this repo at $UP_SHA, and hand over to pod.sh.
upstream_start_cmd() {
  local tag="$1" runs=/workspace/runs
  # UP_LOCAL=1: nothing is written to the volume (it is read for weights only);
  # venvs, derived weights and results live on the container disk.
  [[ "${UP_LOCAL:-1}" == 1 ]] && runs=/root/runs
  # An r2:<tree> step (upstream_r2_key): the R2 key leaves the start command's
  # environment on its first line, before the watchdogs, the file server and
  # the clone start, and goes back to pod.sh alone (ADR-0019 §21.2; fv-lab
  # oracle::R2_KEY_CAPTURE / R2_KEY_HANDOFF render the same lines).
  local r2_env=""
  if upstream_r2_key; then
    printf '%s\n' '_fvr2_id="${FV_WEIGHTS_R2_ACCESS_KEY_ID:-}" _fvr2_secret="${FV_WEIGHTS_R2_SECRET_ACCESS_KEY:-}"; unset FV_WEIGHTS_R2_ACCESS_KEY_ID FV_WEIGHTS_R2_SECRET_ACCESS_KEY'
    r2_env='FV_WEIGHTS_R2_ACCESS_KEY_ID="$_fvr2_id" FV_WEIGHTS_R2_SECRET_ACCESS_KEY="$_fvr2_secret" '
  fi
  # An r2up:<target>@<up7> step (upstream_oracle_key): the oracle references'
  # own key (fv_oracle_r2_*, bucket fv-oracle-refs) the same way
  # (oracle::ORACLE_KEY_CAPTURE / ORACLE_KEY_HANDOFF).
  if upstream_oracle_key; then
    printf '%s\n' '_fvor2_id="${FV_ORACLE_R2_ACCESS_KEY_ID:-}" _fvor2_secret="${FV_ORACLE_R2_SECRET_ACCESS_KEY:-}"; unset FV_ORACLE_R2_ACCESS_KEY_ID FV_ORACLE_R2_SECRET_ACCESS_KEY'
    r2_env+='FV_ORACLE_R2_ACCESS_KEY_ID="$_fvor2_id" FV_ORACLE_R2_SECRET_ACCESS_KEY="$_fvor2_secret" '
  fi
  idle_watchdog net
  cat <<EOF
set -u
OUT=$runs/$FAMILY/$tag
mkdir -p "\$OUT"
# What oracle.sh fetches as its heartbeat while the runtime pod is up.
head -c 1048576 /dev/urandom >$runs/keepalive.bin 2>/dev/null || true
if fv-gpucheck serve --help >/dev/null 2>&1; then
  ( while true; do fv-gpucheck serve --dir $runs --port 8000; sleep 2; done ) >/tmp/http.log 2>&1 &
else
  ( cd $runs && while true; do python3 -m http.server 8000; sleep 2; done ) >/tmp/http.log 2>&1 &
fi
# The runner scripts come from this repo at \$UP_SHA (so a script fix needs no
# image rebuild); baked images keep a copy in /opt/fvrs as the fallback.
RUNNER=/opt/fvrs
{
  command -v git >/dev/null || { apt-get update -qq && apt-get install -y -qq git; }
  git init -q /opt/fvrs-live && git -C /opt/fvrs-live remote add origin https://github.com/zaitrarrio/fastvideo-rs.git \
    && git -C /opt/fvrs-live fetch -q --depth 1 origin $UP_SHA && git -C /opt/fvrs-live checkout -q FETCH_HEAD \
    && echo live
} >"\$OUT/clone.log" 2>&1 && RUNNER=/opt/fvrs-live
${r2_env}env ${FV_EXTRA_ENV:-} UP_STEPS="${UP_STEPS:-info:box}" UP_STEPS_BG="${UP_STEPS_BG:-}" UP_CELLS="${UP_CELLS:-}" \
  UP_CELL_TIMEOUT_S=${UP_CELL_TIMEOUT_S:-5400} UP_LOCAL=${UP_LOCAL:-1} \
  bash \$RUNNER/scripts/gpu/upstream/pod.sh "\$OUT" >"\$OUT/pod.out" 2>&1
echo "done $tag" >"\$OUT/DONE"
exec sleep infinity
EOF
}

# $1 = image, $2 = run tag, $3 = mode, $4 = volume id, $5 = its datacentre:
# the REST v2 CreatePodRequest `create_pod` sends (and `plan` prints).
# upstream_hub_token: whether an upstream pod gets HF_TOKEN as the Runpod
# secret reference {{ RUNPOD_SECRET_fv_hf_token }} (the owner's secret, never
# its value; docs/ops/runpod-secrets.md). UP_HUB_TOKEN=1 / 0 forces it;
# unset, it is on when UP_STEPS or UP_STEPS_BG has a weights:ltx25* step
# (they read the gated Hub repository Lightricks/LTX-2.5), as fv-lab
# oracle's `hub_token = true` stack (lab/upstream.toml sol-ltx25).
upstream_hub_token() {
  case "${UP_HUB_TOKEN:-}" in
    1) return 0 ;;
    0) return 1 ;;
  esac
  local steps
  # Any whitespace (tabs, newlines) separates steps.
  steps=" $(printf '%s %s' "${UP_STEPS:-}" "${UP_STEPS_BG:-}" | tr -s '[:space:]' ' ') "
  [[ "$steps" == *" weights:ltx25"* ]]
}

# upstream_r2_key: whether an upstream pod gets the R2 weights store's key as
# the Runpod secret references fv-lab's volume+r2 pods carry
# (crates/fastvideo-lab weights::r2_env_refs; never values): when UP_STEPS or
# UP_STEPS_BG has an r2:<tree> step (scripts/gpu/upstream/pod.sh weights_r2,
# which hands it to the plan step alone), as fv-lab oracle's stack targets
# with `r2` trees (lab/upstream.toml; ADR-0019 §21).
upstream_r2_key() {
  local steps
  steps=" $(printf '%s %s' "${UP_STEPS:-}" "${UP_STEPS_BG:-}" | tr -s '[:space:]' ' ') "
  [[ "$steps" == *" r2:"* ]]
}

# upstream_oracle_key: whether an upstream pod gets the oracle references' own
# key (crates/fastvideo-lab weights::oracle_r2_env_refs; Runpod secrets
# fv_oracle_r2_access_key_id / fv_oracle_r2_secret_access_key, never values):
# when UP_STEPS or UP_STEPS_BG has an r2up:<target>@<up7> step
# (scripts/gpu/upstream/pod.sh oracle_r2_publish; fv-lab oracle --via r2,
# ADR-0019 §24). Not the weights' key: it cannot write the references' bucket.
upstream_oracle_key() {
  local steps
  steps=" $(printf '%s %s' "${UP_STEPS:-}" "${UP_STEPS_BG:-}" | tr -s '[:space:]' ' ') "
  [[ "$steps" == *" r2up:"* ]]
}

pod_payload() {
  local image="$1" tag="$2" mode="$3" vol="$4" dc="$5" hub=false r2=false or2=false
  [[ "$mode" == upstream ]] && upstream_hub_token && hub=true
  [[ "$mode" == upstream ]] && upstream_r2_key && r2=true
  [[ "$mode" == upstream ]] && upstream_oracle_key && or2=true
  jq -n --arg name "${FV_POD_PREFIX:-fv}-$FAMILY-$tag" --arg image "$image" --arg vol "$vol" \
    --arg dc "$dc" --arg gpu "$GPU" --arg disk "${FV_CONTAINER_DISK_GB:-120}" --arg cmd "$(start_cmd "$image" "$tag" "$mode")" \
    --arg cloud "${RUNPOD_CLOUD_TYPE:-SECURE}" --arg cuda "${RUNPOD_ALLOWED_CUDA-$(fv_runpod_cuda)}" \
    --arg ram "${FV_MIN_RAM_GB:-}" --argjson hub "$hub" --argjson r2 "$r2" --argjson or2 "$or2" '
    ((if $hub then {HF_TOKEN: "{{ RUNPOD_SECRET_fv_hf_token }}"} else {} end)
      + (if $r2 then {FV_WEIGHTS_R2_ACCESS_KEY_ID: "{{ RUNPOD_SECRET_fv_r2_access_key_id }}",
          FV_WEIGHTS_R2_SECRET_ACCESS_KEY: "{{ RUNPOD_SECRET_fv_r2_secret_access_key }}"} else {} end)
      + (if $or2 then {FV_ORACLE_R2_ACCESS_KEY_ID: "{{ RUNPOD_SECRET_fv_oracle_r2_access_key_id }}",
          FV_ORACLE_R2_SECRET_ACCESS_KEY: "{{ RUNPOD_SECRET_fv_oracle_r2_secret_access_key }}"} else {} end)) as $env
    | {
      name: $name, image: $image, cloud: $cloud,
      gpu: ({id: $gpu, count: 1}
        + (if $cuda == "" then {} else {allowedCudaVersions: ($cuda | split(" "))} end)
        + (if $ram == "" then {} else {minRamPerGpu: ($ram|tonumber)} end)),
      disk: ($disk|tonumber),
      ports: ["8000/http"], cmd: ["/bin/bash", "-c", $cmd]
    } + (if $env == {} then {} else {env: $env} end)
      + (if $vol == "" then {} else
      {mounts: {network: [{volumeId: $vol, path: "/workspace"}]}, dataCenterIds: [$dc]} end)'
}

create_pod() {
  local image="$1" tag="$2" mode="$3" vol="" dc="" payload resp id dph
  # RUNPOD_NO_VOLUME=1: no network volume, any datacenter with stock (for
  # work that needs no weights: `kernels`, upstream `bench:attn*`).
  # RUNPOD_CLOUD_TYPE=COMMUNITY takes community hosts (default SECURE).
  if [[ "${RUNPOD_NO_VOLUME:-0}" != 1 ]]; then
    read -r vol dc < <(volume) || true
    [[ -n "${vol:-}" ]] || die "no network volume ($VOL_NAME)"
  fi
  payload="$(pod_payload "$image" "$tag" "$mode" "$vol" "$dc")" || die "could not build the pod body (pod_payload)"
  # The price cap on Runpod's quote, BEFORE the create (scripts/gpu/runpod-price.sh).
  fv_runpod_price_ok "$GPU" "$MAX_DPH" "${RUNPOD_CLOUD_TYPE:-SECURE}" "$dc" || die "not creating a pod on \"$GPU\" over the \$$MAX_DPH/hr cap"
  log "create pod gpu=\"$GPU\" image=$image volume=${vol:-none} dc=${dc:-any} cloud=${RUNPOD_CLOUD_TYPE:-SECURE} quoted=\$$FV_QUOTED_DPH/hr"
  # Capacity in the volume's datacenter comes and goes; retry instead of failing.
  local t0 wait="${FV_CREATE_WAIT_S:-3600}"
  t0=$(date +%s)
  # FV_AVOID_MACHINES: Runpod machine ids a pod is deleted from on sight (a
  # host that never starts the image; 2026-10-06 s3p8exc9lcvi took five pods).
  while :; do
    until resp="$(rest POST /pods "$payload" 2>&1)"; do
      if [[ "$resp" != *"no instances currently available"* && "$resp" != *"does not have the resources"* ]] \
        || (( $(date +%s) - t0 >= wait )); then
        die "pod create failed: $resp"
      fi
      log "no $GPU free in $dc; retrying in 60s"
      sleep 60
    done
    id="$(jq -r '.id // empty' <<<"$resp")"
    [[ -n "$id" ]] || die "pod create returned no id: $resp"
    # REST v2 has no machine id on a pod: GraphQL still reports it.
    local machine
    machine="$(curl -sS -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'content-type: application/json' https://api.runpod.io/graphql \
      -d "{\"query\":\"{ pod(input: {podId: \\\"$id\\\"}) { machineId } }\"}" 2>/dev/null | jq -r '.data.pod.machineId // empty' 2>/dev/null || true)"
    if [[ -n "$machine" && " ${FV_AVOID_MACHINES:-} " == *" $machine "* ]]; then
      rest DELETE "/pods/$id" >/dev/null || true
      (( $(date +%s) - t0 < wait )) || die "only avoided hosts ($machine) offered within ${wait}s"
      log "pod $id landed on avoided host $machine; deleted, retrying in 45s"
      sleep 45
      continue
    fi
    break
  done
  dph="$(jq -r '.cost // 0' <<<"$resp")"
  if awk -v p="$dph" -v c="$MAX_DPH" 'BEGIN{exit !(p+0 > c+0)}'; then
    rest DELETE "/pods/$id" >/dev/null || true
    die "pod $id at \$$dph/hr exceeds cap \$$MAX_DPH"
  fi
  log "pod $id  \$$dph/hr  (hard cap ${CAP_S}s)  ram=$(jq -r '.gpu.memory // "?"' <<<"$resp")GB vcpu=$(jq -r '.gpu.vcpuCount // "?"' <<<"$resp")"
  # Wall-clock backstop independent of this shell's lifetime.
  nohup bash -c "sleep $CAP_S; curl -sS -X DELETE -H 'Authorization: Bearer $RUNPOD_API_KEY' '$API/pods/$id' >/dev/null" >/dev/null 2>&1 &
  echo "$id"
}

# Mirror a python http.server directory listing recursively; files larger than
# FV_FETCH_MAX_MB (default 400) are skipped.
fetch_tree() {
  local id="$1" rel="$2" dest="$3" e name
  mkdir -p "$dest"
  for e in $(proxy "$id" "$rel" 2>/dev/null | grep -oE 'href="[^"]+"' | sed 's/href="//;s/"$//'); do
    case "$e" in
      ../ | /* | \?*) continue ;;
    esac
    # FV_FETCH_SKIP: an extended regex of relative paths not to fetch.
    if [[ -n "${FV_FETCH_SKIP:-}" ]] && grep -qE "$FV_FETCH_SKIP" <<<"$rel$e"; then continue; fi
    case "$e" in
      */) fetch_tree "$id" "$rel$e" "$dest/${e%/}" ;;
      *)
        name="$(printf '%b' "${e//%/\\x}")"
        curl -sS --max-time 900 --fail --max-filesize $(( ${FV_FETCH_MAX_MB:-400} << 20 )) \
          "https://$id-8000.proxy.runpod.net/$rel$e" -o "$dest/$name" 2>/dev/null || rm -f "$dest/$name" ;;
    esac
  done
}

fetch_results() {
  local id="$1" tag="$2" out="$OUT_ROOT/$tag" f cell
  mkdir -p "$out"
  # FV_FETCH_TREE=1 mirrors the whole run directory (wavs, mp4s; FV_FETCH_SKIP
  # drops e.g. frame PNGs), as the upstream family always does.
  if [[ "$FAMILY" == upstream || "${FV_FETCH_TREE:-0}" == 1 ]]; then
    fetch_tree "$id" "$FAMILY/$tag/" "$out"
    log "results → $out"
    return
  fi
  for f in box.txt tree.txt weights.log matrix.out live.log kernels.out kernels.json lpips-fetch.log sysinfo.txt sampler.log; do
    proxy "$id" "$FAMILY/$tag/$f" >"$out/$f" 2>/dev/null || true
  done
  # The run directory's listing names the cells. One failed proxy read here
  # once lost every cell of a finished run (the pod is deleted right after),
  # so it is retried.
  local cells="" attempt
  for attempt in 1 2 3 4 5; do
    cells="$(proxy "$id" "$FAMILY/$tag/" 2>/dev/null | grep -oE 'href="[^"/]+/"' | sed 's/href="//;s/\/"//' || true)"
    [[ -n "$cells" ]] && break
    log "cell listing empty (attempt $attempt); retrying"
    sleep 10
  done
  for cell in $cells; do
    mkdir -p "$out/$cell"
    for f in summary.json stderr.log stdout.log; do
      proxy "$id" "$FAMILY/$tag/$cell/$f" >"$out/$cell/$f" 2>/dev/null || rm -f "$out/$cell/$f"
    done
    for f in $(proxy "$id" "$FAMILY/$tag/$cell/gpucheck-out/" 2>/dev/null | grep -oE 'href="[^"/]+\.json"' | sed 's/href="//;s/"//'); do
      mkdir -p "$out/$cell/gpucheck-out"
      proxy "$id" "$FAMILY/$tag/$cell/gpucheck-out/$f" >"$out/$cell/gpucheck-out/$f" 2>/dev/null || true
    done
    # benchmark.json, and the compare/ and gate/ reports (compare_cells,
    # gate_cells): every JSON directly in the cell directory.
    for f in $(proxy "$id" "$FAMILY/$tag/$cell/" 2>/dev/null | grep -oE 'href="[^"/]*\.json"' | sed 's/href="//;s/"//'); do
      proxy "$id" "$FAMILY/$tag/$cell/$f" >"$out/$cell/$f" 2>/dev/null || rm -f "$out/$cell/$f"
    done
  done
  log "results → $out"
}

wait_done() {
  local id="$1" tag="$2" t0 last=""
  t0=$(date +%s)
  while :; do
    # The marker carries the tag: a proxy error page for a vanished pod must
    # never read as "finished".
    if [[ "$(proxy "$id" "$FAMILY/$tag/DONE" 2>/dev/null | head -1)" == "done $tag" ]]; then return 0; fi
    # Early upstream pods touched an empty marker; a served empty file is not an error page.
    if [[ "$FAMILY" == upstream ]] && curl -sS --max-time 30 --fail -o /dev/null -w '%{size_download}' \
      "https://$id-8000.proxy.runpod.net/$FAMILY/$tag/DONE" 2>/dev/null | grep -qx 0; then return 0; fi
    local status
    status="$(rest GET "/pods/$id" 2>/dev/null | jq -r '.status // "GONE"' 2>/dev/null || echo UNKNOWN)"
    if [[ "$status" == "GONE" || "$status" == "EXITED" || "$status" == "TERMINATED" ]]; then
      log "pod $id is $status before finishing (deleted outside this driver?)"
      return 1
    fi
    local cur
    cur="$(proxy "$id" "$FAMILY/$tag/live.log" 2>/dev/null | tail -1 || true)"
    [[ -n "$cur" && "$cur" != "$last" ]] && { log "pod: $cur"; last="$cur"; }
    (( $(date +%s) - t0 < CAP_S )) || { log "cap reached"; return 1; }
    sleep 30
  done
}

# A pod that never gets a runtime (bad host, stalled image pull) is replaced.
wait_up() {
  local id="$1" t0
  t0=$(date +%s)
  while (( $(date +%s) - t0 < ${FV_BOOT_WAIT_S:-1200} )); do
    proxy "$id" "$FAMILY/" >/dev/null 2>&1 && return 0
    sleep 30
  done
  return 1
}

# The families retired to fv-lab (fv-lab-retired.sh, docs/adr/0019-fv-lab.md
# §10) have no runpod-matrix.sh branch: `run` and `plan` hand them to
# `fv-lab pod up` (its pod on fv-deploy's guards, its run, fetch and delete).
#
# The fv-lab binary: FV_LAB_BIN, else `fv-lab` on PATH, else ./fv-lab at the
# repository root (where docs/dev/fv-lab.md "Build" fetches it).
fv_lab_bin() {
  if [[ -n "${FV_LAB_BIN:-}" ]]; then
    [[ -x "$FV_LAB_BIN" ]] || { echo "runpod-http: FV_LAB_BIN=$FV_LAB_BIN is not an executable" >&2; return 1; }
    echo "$FV_LAB_BIN"
  elif command -v fv-lab >/dev/null 2>&1; then
    command -v fv-lab
  elif [[ -x "$ROOT/fv-lab" ]]; then
    echo "$ROOT/fv-lab"
  else
    return 1
  fi
}

# tier_value <tier> <key>: a top-level value of that [[tier]] in
# lab/tiers.toml (quotes and a trailing comment stripped), empty if absent.
tier_value() {
  awk -v t="$1" -v k="$2" '
    /^\[\[/ { in_t = 0; named = 0; next }
    /^name = "/ && !named { n = $0; gsub(/^name = "|"[[:space:]]*(#.*)?$/, "", n); in_t = (n == t); named = 1; next }
    in_t && $1 == k && $2 == "=" {
      v = $0; sub(/^[^=]*=[[:space:]]*/, "", v); sub(/[[:space:]]+#.*$/, "", v); gsub(/^"|"$/, "", v); print v; exit
    }' "$ROOT/lab/tiers.toml"
}

# What `run` reads from FV_EXTRA_ENV on the script path but no tier reads: the
# dropped modes' knobs (ADR-0019 §9.4, §10.4; the two modes restored as tiers,
# §12, are named by fv_lab_route; b4a's FV_B4A_CELLS since its branch went,
# §11.6, answered with FV_CELLS; det-short's and determinism's FV_DET_* since
# theirs went, §15.10, FV_DET_CELLS answered with FV_CELLS; attn3's arm
# pickers FV_ATTN3_ARMS / FV_ATTN3_VSA since its branch went, §17.6, answered
# with FV_CELLS; serve-engine's group picker FV_ENGINE_CELLS, sfstream's run
# list and prompts FV_SFSTREAM_RUNS / FV_SF_PROMPT / FV_SF_SWITCH and
# mmaudio's prompt FV_MMAUDIO_PROMPT since theirs went, §22.19, the first
# answered with FV_CELLS, the others with the tier's cell; the oracle's knobs
# FV_ORACLE_TARGETS / FV_ORACLE_F32 / FV_ORACLE_OWN_TEXT / FV_ORACLE_PREFETCH,
# FV_REF2VA_PROMPT and the five FV_LTX_*_PROMPT, and sfwan's FV_SFWAN_CELLS,
# since oracle's and wan's branches went with the script, §22.20,
# FV_ORACLE_TARGETS and FV_SFWAN_CELLS answered with FV_CELLS), hd's dropped
# post-script hook (FV_DROPPED_KNOBS below, §22),
# the prompts fv-lab ignores (§7), and what the start command sets after
# FV_EXTRA_ENV anyway.
FV_LAB_NOT_READ="FV_PRECISION_ARM FV_NVFP4_WORKLOADS FV_VAE_GEN FV_VAE_TRACE FV_VAE_UNTRACED FV_VAE_WORKLOADS
  FV_LTXFPS FV_LTXFPS_FRAMES FV_TECH_CELLS FV_B6_CELLS FV_B4A_CELLS
  FV_DET_CELLS FV_DET_REPEATS FV_DET_PROMPT FV_DET_T2V_PROMPT FV_DET_I2V_PROMPT FV_ATTN3_ARMS FV_ATTN3_VSA
  FV_ENGINE_CELLS FV_SFSTREAM_RUNS FV_SF_PROMPT FV_SF_SWITCH FV_MMAUDIO_PROMPT
  FV_ORACLE_TARGETS FV_ORACLE_F32 FV_ORACLE_OWN_TEXT FV_ORACLE_PREFETCH FV_REF2VA_PROMPT
  FV_LTX_REF_PROMPT FV_LTX_A2V_PROMPT FV_LTX_A2V_I2V_PROMPT FV_LTX_RETAKE_PROMPT FV_LTX_EXTEND_PROMPT
  FV_SFWAN_CELLS
  FV_HD_POST_URL FV_HD_POST_TIMEOUT_S
  FV_PROMPTS FV_PROMPT FV_SEED FV_WORK FV_SCRATCH FV_RUN_TAG FV_CELLS FV_GEN_TIMEOUT_S"

# hd's post-script hook (FV_HD_POST_URL, a script fetched and run on the pod,
# and its cap FV_HD_POST_TIMEOUT_S) left runpod-matrix.sh with the family's
# derived step (docs/adr/0019-fv-lab.md §22, S2). Nothing reads them any more,
# so a run that sets them is refused, not silently different: on the script
# path here (refuse_dropped, before any pod), on the fv-lab route through
# FV_LAB_NOT_READ and by fv-lab (knobs::DROPPED_KNOBS); runpod-matrix.sh
# refused them until hd's branch went (§22.19) and now refuses hd itself.
FV_DROPPED_KNOBS="FV_HD_POST_URL FV_HD_POST_TIMEOUT_S"
dropped_why() {
  echo "$1: the hd family's post-script hook was dropped with its derived step (the Lanczos compares, the keyframe prune); nothing runs a fetched script (docs/adr/0019-fv-lab.md §22, S2; the upscaler benchmark's commands: git show 4f8822a0:scripts/gpu/runpod-matrix.sh)"
}
refuse_dropped() {
  local e extra=()
  read -r -a extra <<<"${FV_EXTRA_ENV:-}"
  for e in ${extra[@]+"${extra[@]}"}; do
    [[ " $FV_DROPPED_KNOBS " != *" ${e%%=*} "* ]] || die "FV_EXTRA_ENV: $(dropped_why "${e%%=*}")"
  done
  return 0
}

# A frozen sibling's mode (fv-lab-retired.sh FV_LAB_RETIRED_SIBLINGS,
# docs/adr/0019-fv-lab.md §22.19), asked for as its family plus its setting in
# the host environment or FV_EXTRA_ENV: refused naming the tier, before any
# other refusal. FV_FAMILY=hd with FV_PROMPTS=…/prompts-hd5.json is the hd5
# tier; refusing FV_PROMPTS alone would send the caller to hd's own prompt set,
# under the same arm names. The tier with its own setting: drop it.
refuse_retired_sibling_mode() {
  local r t f m key e v extra=() vals=()
  read -r -a extra <<<"${FV_EXTRA_ENV:-}"
  for r in $FV_LAB_RETIRED_SIBLINGS; do
    IFS=: read -r t f m <<<"$r"
    [[ "$FAMILY" == "$f" || "$FAMILY" == "$t" ]] || continue
    key="${m%%=*}"
    vals=()
    [[ -n "${!key:-}" ]] && vals+=("${!key}")
    for e in ${extra[@]+"${extra[@]}"}; do
      [[ "${e%%=*}" == "$key" ]] && vals+=("${e#*=}")
    done
    for v in ${vals[@]+"${vals[@]}"}; do
      fv_lab_retired_sibling_mode "$f" "$key" "$v" >/dev/null || continue
      [[ "$FAMILY" == "$t" ]] \
        && die "FV_FAMILY=$t is the $f family's $key=${m#*=} mode already: drop $key (docs/adr/0019-fv-lab.md §22.19)"
      die "$key=$v with FV_FAMILY=$f is the fv-lab tier $t now ($f's $key mode, frozen with it: fv-lab-retired.sh FV_LAB_RETIRED_SIBLINGS, docs/adr/0019-fv-lab.md §22.19): use FV_FAMILY=$t without $key (fv-lab pod up --family $t); without $key the run would be $f's own"
    done
  done
  return 0
}

# fv_lab_route run|plan <sha> [tag]: `fv-lab pod up` for $FAMILY with this
# driver's settings mapped across (FV_CELLS -> --cells, FV_BASELINE_SHA ->
# --baseline-sha, FV_EXTRA_ENV -> --extra-env, FV_LPIPS=1 -> --lpips,
# FV_POD_CAP_S below the tier's -> --wall-cap-s, the tag -> --tag); `run` adds
# --yes --wait, `plan` prints fv-lab's plan (no request). A setting fv-lab
# would not honour is refused, not dropped, unless fv-lab does the same thing
# anyway (the tier's value, fv-lab's fixed one): the run would silently differ
# from what was asked. FV_DRY_RUN=1 prints the command only.
fv_lab_route() {
  local what="$1" sha="$2" tag="${3:-}" lab v k e
  refuse() { die "$FAMILY runs through fv-lab (fv-lab-retired.sh), which $*; unset it (docs/dev/fv-lab.md)"; }
  # same <var> <what fv-lab does>: refused when set, non-empty and different.
  same() { [[ -z "${!1:-}" || "${!1}" == "$2" ]] || refuse "uses $1=$2, not ${!1}"; }
  # A restored mode's setting first (fv-lab-retired.sh FV_LAB_RESTORED,
  # ADR-0019 §12): the mode is a tier of its own, named, not routed (the run
  # would land in another run directory than FV_FAMILY's, under another pod
  # name). Checked before any other refusal, so the hint is the first answer.
  local r r_tier r_fam r_mode extra_in=()
  # FV_EXTRA_ENV is one line of K=V entries: `read` below takes its first line
  # only, so a newline would drop every later entry unchecked and unpassed
  # (the refusals below included). Refused, not dropped.
  [[ "${FV_EXTRA_ENV:-}" != *$'\n'* ]] \
    || refuse "reads FV_EXTRA_ENV as one line of space-separated K=V entries, and it holds a newline"
  read -r -a extra_in <<<"${FV_EXTRA_ENV:-}"
  for e in ${extra_in[@]+"${extra_in[@]}"}; do
    for r in $FV_LAB_RESTORED; do
      IFS=: read -r r_tier r_fam r_mode <<<"$r"
      [[ "$e" == "$r_mode" ]] || continue
      [[ "$FAMILY" == "$r_tier" ]] \
        && die "FV_FAMILY=$r_tier is the $r_fam family's $r_mode mode already: drop $r_mode from FV_EXTRA_ENV (ADR-0019 §12)"
      die "$r_mode was a mode of runpod-matrix.sh $r_fam; it is the fv-lab tier $r_tier now: use FV_FAMILY=$r_tier (without $r_mode in FV_EXTRA_ENV; ADR-0019 §12, docs/dev/fv-lab.md)"
    done
  done
  local cap cell_s disk cloud gpu tae max_dph
  cap="$(tier_value "$FAMILY" wall_cap_s)"
  cell_s="$(tier_value "$FAMILY" cell_timeout_s)"
  disk="$(tier_value "$FAMILY" container_disk_gb)"
  cloud="$(tier_value "$FAMILY" cloud)"
  gpu="$(tier_value "$FAMILY" gpu)"
  tae="$(tier_value "$FAMILY" tae)"
  max_dph="$(tier_value "$FAMILY" max_usd_per_hr)"
  [[ -n "$cap" && -n "$cell_s" && -n "$disk" && -n "$cloud" && -n "$gpu" && -n "$tae" && -n "$max_dph" ]] \
    || die "$FAMILY: no complete [[tier]] in lab/tiers.toml"
  # No equivalent at all.
  for v in FV_POD_FILE FV_PROMPTS FV_PROMPT FV_SEED FV_AVOID_MACHINES \
    FV_CREATE_WAIT_S RUNPOD_ALLOWED_CUDA FV_R2_TREES; do
    [[ -z "${!v:-}" ]] || refuse "has no $v"
  done
  # The host-RAM floor is the tier's (min_ram_gb, ADR-0019 §16.10): the same
  # value passes, any other (or one for a tier without a floor) is refused.
  local ram
  ram="$(tier_value "$FAMILY" min_ram_gb)"
  if [[ -n "$ram" ]]; then
    same FV_MIN_RAM_GB "$ram"
  elif [[ -n "${FV_MIN_RAM_GB:-}" ]]; then
    refuse "has no FV_MIN_RAM_GB for this tier: a pod's host-RAM floor is its tier's min_ram_gb in lab/tiers.toml"
  fi
  # The tree fetch's settings act only with it (fetch_tree), as here.
  if [[ "${FV_FETCH_TREE:-0}" != 1 ]]; then
    for v in FV_FETCH_SKIP FV_FETCH_MAX_MB; do
      [[ -z "${!v:-}" ]] || refuse "reads $v only with FV_FETCH_TREE=1 (fv-lab pod up --fetch-tree)"
    done
  fi
  # $(( FV_FETCH_MAX_MB << 20 )) reads 010 as octal and 0x10 as hex; fv-lab a decimal.
  if [[ -n "${FV_FETCH_MAX_MB:-}" && ! "$FV_FETCH_MAX_MB" =~ ^(0|[1-9][0-9]*)$ ]]; then
    refuse "reads FV_FETCH_MAX_MB as a decimal number of MiB, not $FV_FETCH_MAX_MB"
  fi
  for v in FV_KEEP_POD RUNPOD_NO_VOLUME; do
    [[ "${!v:-0}" != 1 ]] || refuse "has no $v=1"
  done
  # The retired families' pair, group and arm selectors (ADR-0019 §9.4,
  # §11.5, §15.10, §17.6, §22.19, §22.20): ignored, the run would cover every
  # cell of the tier.
  for v in FV_TECH_CELLS FV_B6_CELLS FV_B4A_CELLS FV_DET_CELLS FV_ATTN3_ARMS FV_ATTN3_VSA FV_ENGINE_CELLS \
    FV_ORACLE_TARGETS FV_SFWAN_CELLS; do
    [[ -z "${!v:-}" ]] || refuse "has no $v: it selects by arm, FV_CELLS (fv-lab pod up --cells)"
  done
  # The tier's values (lab/tiers.toml).
  same FV_GEN_TIMEOUT_S "$cell_s"
  same FV_CONTAINER_DISK_GB "$disk"
  same RUNPOD_CLOUD_TYPE "$cloud"
  same RUNPOD_GPU_TYPE "$gpu"
  [[ "${FV_SKIP_TAE:-0}" == 1 && "$tae" == true ]] && refuse "fetches the TAE files for this tier (tae = true), FV_SKIP_TAE=1"
  # A higher price cap than the tier's is moot (fv-deploy holds the tier's);
  # a lower one would be exceeded.
  if [[ -n "${RUNPOD_GPU_MAX_DPH:-}" ]] && awk -v a="$RUNPOD_GPU_MAX_DPH" -v b="$max_dph" 'BEGIN { exit !(a + 0 < b + 0) }'; then
    refuse "caps the price at the tier's \$$max_dph/hr, above RUNPOD_GPU_MAX_DPH=$RUNPOD_GPU_MAX_DPH"
  fi
  # fv-lab's fixed values (StartOptions::for_tier, fv-deploy's readiness rule,
  # the EU volume, the image of the commit, its pod names).
  same FV_IDLE_GPU_MIN 10
  same FV_IDLE_GPU_GRACE_MIN 30
  same FV_IDLE_NET_BYTES 262144
  same FV_MIN_DRIVER 580
  same FV_BOOT_WAIT_S 600
  same RUNPOD_VOLUME_ID "$FV_EU_VOLUME_ID"
  same RUNPOD_VOLUME_NAME "$FV_EU_VOLUME_NAME"
  same FV_PLAN_VOLUME "$FV_EU_VOLUME_ID $FV_EU_DC"
  same RUNPOD_IMAGE "ghcr.io/zaitrarrio/fastvideo-rs-runtime:sha-$sha"
  same FV_POD_PREFIX fv-lab
  # (FV_EU_VOLUME_NAME needs no check: volumes.sh sets it on both paths.)
  local args=(pod up --sha "$sha" --family "$FAMILY" --root "$ROOT")
  [[ -n "$tag" ]] && args+=(--tag "$tag")
  # The wall cap: lowered with --wall-cap-s, never raised.
  if [[ -n "${FV_POD_CAP_S:-}" && "$FV_POD_CAP_S" != "$cap" ]]; then
    [[ "$FV_POD_CAP_S" =~ ^[1-9][0-9]*$ ]] && (( FV_POD_CAP_S < cap )) \
      || refuse "caps the pod at the tier's ${cap} s (lowered with FV_POD_CAP_S, never raised), not FV_POD_CAP_S=$FV_POD_CAP_S"
    args+=(--wall-cap-s "$FV_POD_CAP_S")
  fi
  # Space- or comma-separated lists, split without globbing.
  local cells=() extra=() cells_list
  cells_list="${FV_CELLS:-}"
  read -r -a cells <<<"${cells_list//,/ }"
  (( ${#cells[@]} )) && args+=(--cells "${cells[@]}")
  [[ -n "${FV_BASELINE_SHA:-}" ]] && args+=(--baseline-sha "$FV_BASELINE_SHA")
  read -r -a extra <<<"${FV_EXTRA_ENV:-}"
  # Every refused entry in one message (a retry must not reveal the next one).
  local keys=() why=()
  for e in ${extra[@]+"${extra[@]}"}; do
    k="${e%%=*}"
    case "$k" in
      FV_NVFP4_WORKLOADS|FV_VAE_WORKLOADS|FV_VAE_UNTRACED)
        keys+=("$k")
        why+=("$k: the restored tiers (precision-nvfp4, ltxvae-gen) have one cell per workload; narrow them by arm with FV_CELLS (ADR-0019 §12)") ;;
      FV_B4A_CELLS)
        keys+=("$k")
        if [[ "$FAMILY" == b4a ]]; then
          why+=("$k: b4a selects by arm, as every tier: FV_CELLS=\"<cell>-base <cell>-pr\" (fv-lab pod up --cells; ADR-0019 §11.5, §11.6)")
        else
          why+=("$k: fv-lab selects by arm: FV_CELLS (fv-lab pod up --cells), not FV_B4A_CELLS (ADR-0019 §11.5, §11.6)")
        fi ;;
      FV_DET_CELLS)
        keys+=("$k")
        why+=("$k: det-short and determinism select by arm, as every tier: FV_CELLS with the arms of those groups, e.g. FV_CELLS=\"h3-r1 h3-r2 h3-r3 h3-timed\" (fv-lab pod up --cells; ADR-0019 §15.5, §15.10)") ;;
      FV_ATTN3_ARMS|FV_ATTN3_VSA)
        keys+=("$k")
        why+=("$k: attn3 runs the script's default arms (FV_ATTN3_ARMS \"v2 cudnn\", FV_ATTN3_VSA \"0 1\") and selects by arm, as every tier: FV_CELLS, e.g. FV_CELLS=\"fasth3-4step-vsa-768p-b160 fasth3-4step-vsa-768p-b161\" (fv-lab pod up --cells; ADR-0019 §17.2, §17.6)") ;;
      FV_ENGINE_CELLS)
        keys+=("$k")
        why+=("$k: serve-engine selects by arm, as every tier (FV_ENGINE_CELLS picked runpod-matrix.sh serve-engine's groups h3 / ltx / wan): FV_CELLS, e.g. FV_CELLS=\"cli-h3-turbo engine-h3-turbo\" (fv-lab pod up --cells; ADR-0019 §22, S3, §22.19)") ;;
      FV_SFSTREAM_RUNS|FV_SF_PROMPT|FV_SF_SWITCH)
        keys+=("$k")
        why+=("$k: the sfstream tier's cell (lab/cells/sfstream-rollout.toml) is runpod-matrix.sh sfstream's defaults, its arms sfstream-main and sfstream-10min selected with FV_CELLS; another run list or prompt is another cell (ADR-0019 §22, S4, §22.19)") ;;
      FV_MMAUDIO_PROMPT)
        keys+=("$k")
        why+=("$k: the mmaudio tier's cell (lab/cells/mmaudio-sidecar.toml) is runpod-matrix.sh mmaudio's default prompt, its arms wan13-audio, sfwan13-audio and ours-v2a selected with FV_CELLS; another prompt is another cell (ADR-0019 §22, S5, §22.19)") ;;
      FV_ORACLE_TARGETS)
        keys+=("$k")
        why+=("$k: oracle selects by arm, as every tier: FV_CELLS with every arm of each oracle-<target> cell, e.g. FV_CELLS=\"oracle-fasth3-4step-vsa oracle-fasth3-4step-vsa-diff\" (fv-lab pod up --cells, or fv-lab oracle --cells, which also makes the references; ADR-0019 §15, §21.9, §22.20)") ;;
      FV_SFWAN_CELLS)
        keys+=("$k")
        why+=("$k: it was runpod-matrix.sh sfwan's pick of the wan family's arms; on the wan tier FV_CELLS is that pick, e.g. FV_CELLS=\"kernels-wan sfwan13-81f-flash sfwan13-81f-composed sfwan13-81f-wholeclip sfwan13-81f-fullvae\" (fv-lab pod up --cells; ADR-0019 §22.18, §22.20)") ;;
      FV_HD_POST_URL|FV_HD_POST_TIMEOUT_S)
        keys+=("$k")
        why+=("$(dropped_why "$k")") ;;
      FV_ORACLE_URL)
        # The script's determinism ran the oracle family first when given a
        # URL; the tier does not (ADR-0019 §15.5), so it is refused there,
        # not dropped. Every other tier passes it on (oracle reads it).
        if [[ "$FAMILY" == determinism ]]; then
          keys+=("$k")
          why+=("$k: determinism no longer runs the oracle first; run the oracle on its own (fv-lab oracle; ADR-0019 §15.5, §15.10)")
        fi ;;
      *)
        if [[ " $(echo $FV_LAB_NOT_READ) " == *" $k "* ]]; then
          keys+=("$k")
          why+=("$k: dropped with the branch, or set by the start command (ADR-0019 §9.4, §10)")
        fi ;;
    esac
  done
  if (( ${#keys[@]} )); then
    refuse "reads no $(printf '%s, ' "${keys[@]}" | sed 's/, $//') from FV_EXTRA_ENV ($(printf '%s; ' "${why[@]}" | sed 's/; $//'))"
  fi
  (( ${#extra[@]} )) && args+=(--extra-env "${extra[@]}")
  [[ "${FV_LPIPS:-0}" == 1 ]] && args+=(--lpips)
  # FV_FETCH_TREE=1: the whole run directory (ADR-0019 §13), when `run` fetches.
  if [[ "${FV_FETCH_TREE:-0}" == 1 && "$what" == run ]]; then
    args+=(--fetch-tree)
    [[ -n "${FV_FETCH_SKIP:-}" ]] && args+=(--fetch-skip "$FV_FETCH_SKIP")
    [[ -n "${FV_FETCH_MAX_MB:-}" ]] && args+=(--fetch-max-mb "$FV_FETCH_MAX_MB")
  fi
  [[ "$what" == run ]] && args+=(--yes --wait)
  if [[ "${FV_DRY_RUN:-0}" == 1 ]]; then
    lab="$(fv_lab_bin)" || lab=fv-lab
    echo "runpod-http: dry run: $FAMILY is fv-lab only (fv-lab-retired.sh); nothing created. The command:" >&2
    printf '%q ' "$lab" "${args[@]}" | sed 's/ $//'
    echo
    return 0
  fi
  lab="$(fv_lab_bin)" || die "$FAMILY runs through fv-lab, and no fv-lab was found (FV_LAB_BIN, PATH, $ROOT/fv-lab). Build it on the build pod: bash scripts/dev/build-pod.sh run . -- cargo build --release --locked -p fastvideo-lab --features cli --bin fv-lab, then bash scripts/dev/build-pod.sh fetch . release/fv-lab ./fv-lab (docs/dev/fv-lab.md)"
  log "$FAMILY is fv-lab only (fv-lab-retired.sh): $(printf '%q ' "$lab" "${args[@]}")"
  # exec runs no EXIT trap: remove the private copy first (this function is
  # already read; nothing more of the script is).
  [[ -z "$OWN_COPY" ]] || rm -f -- "$OWN_COPY"
  exec "$lab" "${args[@]}"
}

# upstream_image <sha>: the image an upstream pod boots. UP_IMAGE_TARGET=
# fastvideo|sol-h3|sol-h3-4step|sol-ltx25 boots the baked image
# (docker/upstream.Dockerfile, built by CI); unset = plain PyTorch image and
# pod-side installs.
upstream_image() {
  if [[ -n "${UP_IMAGE_TARGET:-}" ]]; then
    echo "${RUNPOD_IMAGE:-ghcr.io/zaitrarrio/fastvideo-rs-upstream-$UP_IMAGE_TARGET:${UP_IMAGE_TAG:-sha-$1}}"
  else
    echo "${RUNPOD_IMAGE:-runpod/pytorch:1.3.3-cu1300-torch2130-ubuntu2404}"
  fi
}

cmd_run() {
  local mode="$1" sha="${2:-}" image tag id rc=0 attempt
  sha="${sha:-$(git -C "$ROOT" rev-parse --short=7 origin/main)}"
  # The `gold` tier was never a script family: its pod is fv-lab's only.
  if [[ "$FAMILY" == gold && ( "$mode" == run || "$mode" == all ) ]]; then
    die "gold is no runpod-matrix.sh family (docs/adr/0023-lab-report-and-ci-bridge.md): fv-lab pod up --sha $sha --family gold --yes --wait"
  fi
  # No sibling tier is live (fv-lab-retired.sh FV_LAB_SIBLINGS is empty): hd5
  # (§22.19) and oracle-r2 (§22.20) were frozen with their families; both are
  # FV_LAB_RETIRED and routed below.
  # Nor were the tiers made from a port one-off (fv-lab-retired.sh FV_LAB_EXPERIMENTS).
  if fv_lab_experiment "$FAMILY" && [[ "$mode" == run || "$mode" == all ]]; then
    die "$FAMILY is no runpod-matrix.sh family: an fv-lab tier made from a port one-off (docs/adr/0019-fv-lab.md §14): fv-lab pod up --sha $sha --family $FAMILY --yes --wait"
  fi
  # Nor fv-lab's own tiers (fv-lab-retired.sh FV_LAB_OWN): gold-like, run by fv-lab alone.
  if fv_lab_own "$FAMILY" && [[ "$mode" == run || "$mode" == all ]]; then
    die "$FAMILY is no runpod-matrix.sh family: one of fv-lab's own tiers (docs/dev/fv-lab.md): fv-lab pod up --sha $sha --family $FAMILY --yes --wait"
  fi
  if [[ "$mode" == run || "$mode" == all ]] && fv_lab_retired "$FAMILY"; then
    refuse_retired_sibling_mode
    [[ "$mode" == run ]] || die "\`all\` ran runpod-matrix.sh's cells after the kernels on one pod, and that script is gone (docs/adr/0019-fv-lab.md §22.20); $FAMILY is fv-lab only (fv-lab-retired.sh): run \`kernels\`, then \`run\`"
    fv_lab_route run "$sha"
    return
  fi
  # The script path is gone (docs/adr/0019-fv-lab.md §22.6, §22.20; §14.6):
  # runpod-matrix.sh had no family left after S8 and was deleted, so `run` and
  # `all` have nothing to start for a name that is no fv-lab tier of
  # fv-lab-retired.sh. Refused before any lookup or pod.
  if [[ "$mode" == run || "$mode" == all ]]; then
    die "$FAMILY is no fv-lab tier of fv-lab-retired.sh, and the script path is gone (runpod-matrix.sh had no family left and was deleted, docs/adr/0019-fv-lab.md §22.20): nothing runs it; an fv-lab tier: FV_FAMILY=<tier> runpod-http.sh run, or fv-lab pod up --sha $sha --family <tier> --yes --wait"
  fi
  refuse_dropped
  # FV_DRY_RUN=1: say what would run and create nothing.
  if [[ "${FV_DRY_RUN:-0}" == 1 ]]; then
    echo "runpod-http: dry run: $mode $FAMILY at $sha, nothing created: the pod of \`$mode\`" >&2
    return 0
  fi
  image="${RUNPOD_IMAGE:-ghcr.io/zaitrarrio/fastvideo-rs-runtime:sha-$sha}"
  if [[ "$mode" == upstream ]]; then
    image="$(upstream_image "$sha")"
    UP_SHA="$(git -C "$ROOT" rev-parse "$sha")"
  fi
  for attempt in 1 2 3; do
    tag="$sha-$(date -u +%m%d%H%M)"
    id="$(create_pod "$image" "$tag" "$mode")"
    wait_up "$id" && break
    log "pod $id never came up; replacing (attempt $attempt)"
    rest DELETE "/pods/$id" >/dev/null || true
    id=""
  done
  [[ -n "$id" ]] || die "no pod came up after 3 attempts"
  echo "$id" >"${TMPDIR:-/tmp}/fv-$FAMILY.pod"
  # FV_POD_FILE: "<pod id> <run tag>" for a caller driving several pods (oracle.sh did,
  # until it went with the script path, ADR-0019 §22.20).
  [[ -n "${FV_POD_FILE:-}" ]] && echo "$id $tag" >"$FV_POD_FILE"
  wait_done "$id" "$tag" || rc=1
  fetch_results "$id" "$tag"
  if grep -q "driver_too_old" "$OUT_ROOT/$tag/box.txt" 2>/dev/null; then
    log "host driver too old ($(grep driver_too_old "$OUT_ROOT/$tag/box.txt")); rerun (RUNPOD_ALLOWED_CUDA=13.0 avoids old hosts but also hides the 13.1 / 13.2 ones)"
    rc=1
  fi
  # (A matrix.out with matrix_exit=<n> was checked here: only `run` / `all`
  # wrote one, from runpod-matrix.sh, and neither reaches this pod path since
  # the script went, ADR-0019 §22.20; fv-lab pod up checks its own.)
  # FV_KEEP_POD=1: the caller deletes the pod (it still serves results to
  # another pod); the FV_POD_CAP_S backstop deletes it regardless.
  if [[ "${FV_KEEP_POD:-0}" == 1 ]]; then
    log "keeping pod $id (FV_KEEP_POD=1)"
    return $rc
  fi
  log "destroy pod $id"
  rest DELETE "/pods/$id" >/dev/null || log "WARN: delete failed for $id"
  cat "$OUT_ROOT/$tag/weights.log" >&2 || true
  return $rc
}

case "${1:-}" in
  run) shift; cmd_run run "$@" ;;
  weights) shift; cmd_run weights "$@" ;;
  kernels) shift; cmd_run kernels "$@" ;;
  all) shift; cmd_run all "$@" ;;
  upstream) shift; cmd_run upstream "$@" ;;
  attach)
    # Re-attach to a running pod whose driver died: wait, collect, delete.
    id="${2:?pod}"; tag="${3:?tag (e.g. 33a2eac-09251907)}"; rc=0
    wait_done "$id" "$tag" || rc=1
    fetch_results "$id" "$tag"
    log "destroy pod $id"
    rest DELETE "/pods/$id" >/dev/null || log "WARN: delete failed for $id"
    exit $rc ;;
  plan)
    # The body `run` would send for <sha> and <tag>; nothing is created.
    sha="${2:-$(git -C "$ROOT" rev-parse --short=7 origin/main)}"
    if fv_lab_retired "$FAMILY"; then
      refuse_retired_sibling_mode
      fv_lab_route plan "$sha" "${3:-}"
      exit 0
    fi
    refuse_dropped
    tag="${3:-$sha-$(date -u +%m%d%H%M)}"
    vol="" dc=""
    if [[ "${RUNPOD_NO_VOLUME:-0}" != 1 ]]; then
      if [[ -n "${FV_PLAN_VOLUME:-}" ]]; then read -r vol dc <<<"$FV_PLAN_VOLUME"; else read -r vol dc < <(volume) || true; fi
      [[ -n "${vol:-}" ]] || die "no network volume ($VOL_NAME)"
    fi
    pod_payload "${RUNPOD_IMAGE:-ghcr.io/zaitrarrio/fastvideo-rs-runtime:sha-$sha}" "$tag" run "$vol" "$dc" ;;
  plan-upstream)
    # The body `upstream` would send for <sha> and <tag>; nothing is created.
    sha="${2:-$(git -C "$ROOT" rev-parse --short=7 origin/main)}"
    tag="${3:-$sha-$(date -u +%m%d%H%M)}"
    UP_SHA="${UP_SHA:-$(git -C "$ROOT" rev-parse "$sha")}"
    vol="" dc=""
    if [[ "${RUNPOD_NO_VOLUME:-0}" != 1 ]]; then
      if [[ -n "${FV_PLAN_VOLUME:-}" ]]; then read -r vol dc <<<"$FV_PLAN_VOLUME"; else read -r vol dc < <(volume) || true; fi
      [[ -n "${vol:-}" ]] || die "no network volume ($VOL_NAME)"
    fi
    pod_payload "$(upstream_image "$sha")" "$tag" upstream "$vol" "$dc" ;;
  status) proxy "${2:?pod}" "$FAMILY/" ;;
  down) rest DELETE "/pods/${2:?pod}" >/dev/null && echo "deleted ${2}" ;;
  *) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 2 ;;
esac
