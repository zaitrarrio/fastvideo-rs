#!/usr/bin/env bash
# Run scripts/tpu/tpu_job.py on a Cloud TPU VM (spot unless FV_TPU_SPOT=0) and delete it after.
# Default a v5e-1 (FV_TPU_TYPE=v5litepod-1, FV_TPU_RUNTIME=v2-alpha-tpuv5-lite); a
# v6e-1 is FV_TPU_TYPE=v6e-1 FV_TPU_RUNTIME=v2-alpha-tpuv6e (us-east1-d, us-east5-b,
# us-central1-b list it). FV_JOB=numerics runs the short f32 numerics job only,
# FV_JOB=fast the VSA / device-loop / TAEHV job.
#
#   scripts/tpu/gcp_run.sh PROJECT BUCKET [ZONE] [HOURS]
#
# Needs gcloud authenticated (e.g. `gcloud auth activate-service-account
# --key-file=KEY`) with TPU Admin + Storage Admin on PROJECT, and the
# portable binary built (`cargo zigbuild --release -p fastvideo-cli --target
# x86_64-unknown-linux-gnu.2.31`). Uploads the binary and scripts/tpu to
# gs://BUCKET/fv-tpu/<run>/, creates the VM with a startup script that runs
# the job, writes job.log / results to the same prefix and deletes the VM
# itself; a `sleep HOURS` backstop on the VM deletes it regardless, and this
# script deletes it again when the log says done (or on Ctrl-C).
# Spot capacity comes and goes per zone (us-west4-a had none on
# 2026-12-12, us-east1-c did): try another zone on a capacity error.
set -euo pipefail
PROJECT=${1:?project}; BUCKET=${2:?bucket}; ZONE=${3:-us-east1-c}; HOURS=${4:-3}
# The VM runs as FV_TPU_SA (default: the active gcloud account when it is a
# service account): it needs storage access to the bucket and tpu.nodes.delete
# for its own backstop. The project's default compute account has neither.
ACCT=$(gcloud config get account 2>/dev/null || true)
SA=${FV_TPU_SA:-$([[ $ACCT == *.gserviceaccount.com ]] && echo "$ACCT")}
SPOT=${FV_TPU_SPOT:-1}; TYPE=${FV_TPU_TYPE:-v5litepod-1}; RUNTIME=${FV_TPU_RUNTIME:-v2-alpha-tpuv5-lite}
RUN=$(date -u +%Y%m%d-%H%M%S); NAME=fv-tpu-$RUN; PREFIX=gs://$BUCKET/fv-tpu/$RUN
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BIN=${FV_BIN:-$ROOT/target/x86_64-unknown-linux-gnu/release/fastvideo}
[ -x "$BIN" ] || { echo "no binary at $BIN" >&2; exit 1; }

gcloud storage cp "$BIN" "$PREFIX/fastvideo"
gcloud storage cp "$ROOT"/scripts/tpu/*.py "$PREFIX/scripts/"

STARTUP=$(mktemp)
cat > "$STARTUP" <<STARTUP_EOF
#!/bin/bash
ZONE=$ZONE; NAME=$NAME; PREFIX=$PREFIX; PROJECT=$PROJECT
exec > /var/log/fv-startup.log 2>&1; set -x
# Progress goes to guest attributes too (namespace fv): readable through the
# TPU API (get-guest-attributes) when nothing reaches the bucket.
ga() { curl -s -m 10 -X PUT --data "\$2" -H "Metadata-Flavor: Google" \
  "http://metadata.google.internal/computeMetadata/v1/instance/guest-attributes/fv/\$1" >/dev/null; }
( while sleep 30; do ga log "\$(tail -c 1500 /var/log/fv-startup.log)"; done ) &
ga stage "start \$(date -u +%T) user=\$(id -un) gcloud=\$(command -v gcloud)"
die() { gcloud compute tpus tpu-vm delete \$NAME --zone \$ZONE --project \$PROJECT --quiet --async; }
( sleep $((HOURS * 3600)); die ) &
mkdir -p /opt/fv && cd /opt/fv
echo "started \$(date -u +%FT%TZ)" > started.txt; gcloud storage cp started.txt "\$PREFIX/started.txt"; ga stage "marker rc=\$?"
gcloud storage cp "\$PREFIX/fastvideo" . && chmod +x fastvideo
mkdir -p scripts && gcloud storage cp "\$PREFIX/scripts/*" scripts/; ga stage "fetched rc=\$?"
( while sleep 60; do gcloud storage cp /opt/fv/job.log "\$PREFIX/job.log" -q; done ) &
FV_JOB=${FV_JOB:-} FV_BIN=/opt/fv/fastvideo FV_SCRIPTS=/opt/fv/scripts FV_OUT=/opt/fv/out \
  timeout $((HOURS * 3600 - 600)) python3 -u scripts/tpu_job.py > job.log 2>&1; ga stage "job rc=\$?"
gcloud storage cp job.log "\$PREFIX/job.log"
# (the VM image's gcloud has no --exclude: drop the raw tensors first)
find out \( -name '*.f32' -o -name '*.bf16' -o -path '*/weights/*' \) -type f -delete
gcloud storage cp -r out "\$PREFIX/out"
echo finished > done.txt; gcloud storage cp done.txt "\$PREFIX/done.txt"
die
STARTUP_EOF

cleanup() { gcloud compute tpus tpu-vm delete "$NAME" --zone "$ZONE" --project "$PROJECT" --quiet --async || true; }
trap cleanup INT TERM
gcloud compute tpus tpu-vm create "$NAME" --zone "$ZONE" --project "$PROJECT" \
  --accelerator-type "$TYPE" --version "$RUNTIME" $([ "$SPOT" = 0 ] || echo --spot) ${SA:+--service-account "$SA"} --scopes https://www.googleapis.com/auth/cloud-platform \
  --metadata-from-file startup-script="$STARTUP"
echo "VM $NAME in $ZONE; logs at $PREFIX/job.log"
until gcloud storage ls "$PREFIX/done.txt" >/dev/null 2>&1; do
  sleep 120
  STATE=$(gcloud compute tpus tpu-vm describe "$NAME" --zone "$ZONE" --project "$PROJECT" \
    --format='value(state)' 2>/dev/null) || { echo "VM gone"; break; }
  echo "$STATE"
  # A spot VM that is preempted never comes back: stop waiting.
  case "$STATE" in PREEMPTED|TERMINATED) echo "VM $STATE"; break ;; esac
done
gcloud storage cp "$PREFIX/job.log" "${FV_LOG_DIR:-.}/tpu-job-$RUN.log" || true
cleanup
