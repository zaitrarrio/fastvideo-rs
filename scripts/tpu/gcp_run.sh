#!/usr/bin/env bash
# Run scripts/tpu/tpu_job.py on a spot Cloud TPU v5e VM and delete it after.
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
# FV_TPU_SA names the VM's service account (it needs the bucket and
# tpu.nodes.get / delete on its own node; a new project's default compute
# account may have no roles, and then the VM can neither log nor delete
# itself). Spot capacity comes and goes per zone: try another on a
# capacity error.
set -euo pipefail
PROJECT=${1:?project}; BUCKET=${2:?bucket}; ZONE=${3:-us-east1-c}; HOURS=${4:-3}
TYPE=${FV_TPU_TYPE:-v5litepod-1}; RUNTIME=${FV_TPU_RUNTIME:-v2-alpha-tpuv5-lite}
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
die() { gcloud compute tpus tpu-vm delete \$NAME --zone \$ZONE --project \$PROJECT --quiet --async; }
( sleep $((HOURS * 3600)); die ) &
mkdir -p /opt/fv && cd /opt/fv
gcloud storage cp "\$PREFIX/fastvideo" . && chmod +x fastvideo
mkdir -p scripts && gcloud storage cp "\$PREFIX/scripts/*" scripts/
( while sleep 60; do gcloud storage cp /opt/fv/job.log "\$PREFIX/job.log" -q; done ) &
FV_BIN=/opt/fv/fastvideo FV_SCRIPTS=/opt/fv/scripts FV_OUT=/opt/fv/out \
  timeout $((HOURS * 3600 - 600)) python3 -u scripts/tpu_job.py > job.log 2>&1
gcloud storage cp job.log "\$PREFIX/job.log"
gcloud storage cp -r out "\$PREFIX/out" --exclude '.*\.(f32|bf16)$|.*/weights/.*'
echo finished > done.txt; gcloud storage cp done.txt "\$PREFIX/done.txt"
die
STARTUP_EOF

cleanup() { gcloud compute tpus tpu-vm delete "$NAME" --zone "$ZONE" --project "$PROJECT" --quiet --async || true; }
trap cleanup INT TERM
gcloud compute tpus tpu-vm create "$NAME" --zone "$ZONE" --project "$PROJECT" \
  --accelerator-type "$TYPE" --version "$RUNTIME" --spot --scopes https://www.googleapis.com/auth/cloud-platform \
  ${FV_TPU_SA:+--service-account "$FV_TPU_SA"} \
  --metadata-from-file startup-script="$STARTUP"
echo "VM $NAME in $ZONE; logs at $PREFIX/job.log"
until gcloud storage ls "$PREFIX/done.txt" >/dev/null 2>&1; do
  sleep 120
  gcloud compute tpus tpu-vm describe "$NAME" --zone "$ZONE" --project "$PROJECT" \
    --format='value(state)' 2>/dev/null || { echo "VM gone"; break; }
done
gcloud storage cp "$PREFIX/job.log" "${FV_LOG_DIR:-.}/tpu-job-$RUN.log" || true
cleanup
