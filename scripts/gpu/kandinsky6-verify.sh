#!/usr/bin/env bash
# Kandinsky 6 Lite pi-Flow GKE verification job.
#
# LEAN envelope: 1x RTX PRO 6000 Spot, serial across lanes, <=2h.
# Smoke first, every case writes
# incrementally to $OUT (metrics.json updated after each case) so a
# Spot preemption still leaves evidence. Budget: well inside 2h —
# weights staging dominates; generation cases are 10 pi-Flow steps.
#
# Env:
#   WEIGHTS_ROOT  staged bundle dir (default /weights/kandinsky6-lite-distill)
#   GCS_WEIGHTS   gs:// prefix to sync from if WEIGHTS_ROOT is empty
#                 (default gs://gia-os-509918-fastvideo-weights/weights/kandinsky6-lite-distill)
#   OUT           output dir (default /out)
#   FV_BIN        fastvideo CLI binary (default: cargo-built target/release/fastvideo)
#   SKIP_ORACLE   1 to skip the Diffusers oracle generation
#   SKIP_BUILD    1 if FV_BIN is prebuilt in the image
#
# Cases: 00-env, 01-weights (sha256 of the pinned files), 02-host-tests,
# 03-oracle-t2va (Diffusers reference, same prompt/seed), 04-ours-t2va,
# 05-ours-i2va, 06-checks (ffprobe, frame extraction, audio-sync).
# A case that fails records status=fail + log tail in metrics.json and
# the script continues; exit code is nonzero iff any case failed.
set -uo pipefail

WEIGHTS_ROOT="${WEIGHTS_ROOT:-/weights/kandinsky6-lite-distill}"
GCS_WEIGHTS="${GCS_WEIGHTS:-gs://gia-os-509918-fastvideo-weights/weights/kandinsky6-lite-distill}"
OUT="${OUT:-/out}"
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
FV_BIN="${FV_BIN:-$REPO_ROOT/target/release/fastvideo}"
MODEL_ID="kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers"
REVISION="4c487e8b4aeeb9059e5a77905aa2ddb59ec28f81"
PROMPT="cinematic shot: a giant stone samurai on a stormy cliff above a neon city opens glowing golden eyes and raises a katana. Blue lightning strikes the blade, creating a massive shockwave through the clouds. The camera rapidly pulls back from a low angle. Photorealistic, epic scale, dark blue and gold lighting, rain, sparks, volumetric lightning, blockbuster quality. Audio: heavy rain, deep thunder, metallic sword hum, rising brass and choir, electrical crackle, perfectly synchronized lightning impact, sub-bass shockwave. No dialogue, text, or logos."
I2VA_PROMPT="cinematic shot: a red dragon wakes on a mound of gold coins in a sunlit cave, slowly unfolds its wings and lowers its head toward the glowing stream below. Coins slide and clink down the pile as the dragon shifts its weight. The camera slowly pushes in toward the dragon's eyes. Photorealistic, fantasy, warm golden light, drifting dust motes, lush cave flowers. Audio: deep rumbling breath, leathery wing flaps, clinking coins, trickling water, distant echoing roar. No dialogue, text, or logos."
SEED=1024
mkdir -p "$OUT"
METRICS="$OUT/metrics.json"
[ -f "$METRICS" ] || echo '{"lane":"kandinsky6-lite-piflow","cases":{}}' > "$METRICS"
FAILURES=0

record() { # case status seconds note
  python3 - "$METRICS" "$1" "$2" "$3" "$4" <<'PY'
import json, sys, time
path, case, status, seconds, note = sys.argv[1:6]
d = json.load(open(path))
d["cases"][case] = {"status": status, "seconds": float(seconds),
                    "note": note, "finished_unix": int(time.time())}
json.dump(d, open(path, "w"), indent=2)
PY
}

run_case() { # name logfile command...
  local name="$1" log="$2"; shift 2
  local start=$SECONDS
  echo "=== case $name: $*"
  if "$@" >"$log" 2>&1; then
    record "$name" pass $((SECONDS - start)) "log: $(basename "$log")"
    echo "--- $name PASS ($((SECONDS - start))s)"
  else
    local rc=$?
    record "$name" fail $((SECONDS - start)) "rc=$rc log: $(basename "$log")"
    echo "--- $name FAIL rc=$rc; tail:"; tail -n 30 "$log" || true
    FAILURES=$((FAILURES + 1))
  fi
}

# ---- 00 env + build (smoke) -------------------------------------------
case_env() {
  nvidia-smi
  python3 --version; ffmpeg -version | head -1; ffprobe -version | head -1
  if [ "${SKIP_BUILD:-0}" != "1" ]; then
    cd "$REPO_ROOT"
    CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}" cargo build --release \
      -p fastvideo-cli -p fastvideo-cudarc --features cuda-cudarc,link-dynamic
  fi
  "$FV_BIN" list-models | grep -i kandinsky6
}
run_case 00-env "$OUT/00-env.log" case_env

# ---- 01 weights ---------------------------------------------------------
case_weights() {
  if [ ! -f "$WEIGHTS_ROOT/model_index.json" ]; then
    mkdir -p "$WEIGHTS_ROOT"
    if command -v gcloud >/dev/null && gcloud storage ls "$GCS_WEIGHTS/model_index.json" >/dev/null 2>&1; then
      echo "syncing from $GCS_WEIGHTS"
      gcloud storage rsync -r "$GCS_WEIGHTS" "$WEIGHTS_ROOT"
    else
      echo "downloading $MODEL_ID@$REVISION from HF"
      python3 - "$MODEL_ID" "$REVISION" "$WEIGHTS_ROOT" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3],
                  ignore_patterns=["assets/*"])
PY
    fi
  fi
  # Pinned LFS sha256 (fastvideo-models::kandinsky6::checkpoint).
  cd "$WEIGHTS_ROOT"
  sha256sum -c - <<'EOF'
b1b52668561d9138d93bb4da13c9999e615bf569be9f8cf65732d54652447f53  transformer/diffusion_pytorch_model.safetensors
7c68a6295f9034a88225fbafb1f3258291a08d57a1fdb938233fa57b1b8f4883  vae/diffusion_pytorch_model.safetensors
dfccdf9d0d8d3de270a23b097400f21adb91f4ec683bdc26369cb65b08a5af87  audio_vae/diffusion_pytorch_model.safetensors
abf0536824bdce8dcf8ee10b815770111f4b5d05d0122e1bab4b5719324edca7  vocoder/diffusion_pytorch_model.safetensors
5f02387099a844470dcf7e621cb0af6106bb7ce428666e3bdffbd80b777b458a  text_encoder_2/model.safetensors
EOF
}
case_weights_checked() {
  case_weights
  du -sh "$WEIGHTS_ROOT"; ls "$WEIGHTS_ROOT/transformer" "$WEIGHTS_ROOT/scheduler"
}
run_case 01-weights "$OUT/01-weights.log" case_weights_checked

# ---- 02 host tests ------------------------------------------------------
case_host_tests() {
  cd "$REPO_ROOT"
  CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}" cargo test --release \
    -p fastvideo-models kandinsky6
  CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}" cargo test --release \
    -p fastvideo-cudarc kandinsky6
  CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}" cargo test --release \
    -p fastvideo-core family::tests
}
if command -v cargo >/dev/null 2>&1; then
  run_case 02-host-tests "$OUT/02-host-tests.log" case_host_tests
else
  # The GKE image ships the prebuilt CLI without a Rust toolchain;
  # host tests run on the dev VM / CI instead of failing here.
  echo "=== case 02-host-tests: SKIP (cargo not in image)"
  record 02-host-tests skip 0 "cargo not in image"
fi

# ---- 03 oracle (Diffusers reference) ------------------------------------
case_oracle() {
  mkdir -p "$OUT/oracle"
  python3 - "$WEIGHTS_ROOT" "$OUT/oracle" "$PROMPT" "$SEED" <<'PY'
import json, sys, time
import torch
from diffusers import Kandinsky6TI2VAPipeline
from diffusers.utils import encode_video
weights, out, prompt, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
t0 = time.time()
pipe = Kandinsky6TI2VAPipeline.from_pretrained(weights, torch_dtype=torch.bfloat16)
pipe.to("cuda")
load_s = time.time() - t0
gen = torch.Generator(device="cuda").manual_seed(seed)
t0 = time.time()
result = pipe(prompt=prompt, height=480, width=864, num_frames=121,
              num_inference_steps=10, guidance_scale=1.0, generator=gen)
gen_s = time.time() - t0
encode_video(result.frames[0], fps=24, output_path=f"{out}/oracle-t2va.mp4",
             audio=result.audio[0][None], audio_sample_rate=pipe.audio_sample_rate)
json.dump({"load_s": load_s, "generate_s": gen_s,
           "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
           "audio_sample_rate": pipe.audio_sample_rate},
          open(f"{out}/oracle.json", "w"), indent=2)
print(f"oracle load {load_s:.1f}s generate {gen_s:.1f}s")
PY
}
if [ "${SKIP_ORACLE:-0}" = "1" ]; then
  record 03-oracle-t2va skip 0 "SKIP_ORACLE=1"
else
  run_case 03-oracle-t2va "$OUT/03-oracle.log" case_oracle
fi

# ---- 04/05 ours: T2VA + I2VA -------------------------------------------
case_ours_t2va() {
  mkdir -p "$OUT/ours-t2va"
  "$FV_BIN" generate --model "$MODEL_ID" --weights "$WEIGHTS_ROOT" \
    --device cuda --prompt "$PROMPT" --seed "$SEED" \
    --height 480 --width 864 --frames 121 --steps 10 --guidance 1.0 \
    --output "$OUT/ours-t2va" --save-mp4
}
run_case 04-ours-t2va "$OUT/04-ours-t2va.log" case_ours_t2va

case_ours_i2va() {
  mkdir -p "$OUT/ours-i2va"
  local img="$WEIGHTS_ROOT/assets/i2va_input.jpg"
  [ -f "$img" ] || img="$OUT/i2va_input.jpg"
  if [ ! -f "$img" ]; then
    python3 - "$MODEL_ID" "$REVISION" "$img" <<'PY'
import sys
from huggingface_hub import hf_hub_download
hf_hub_download(sys.argv[1], "assets/i2va_input.jpg", revision=sys.argv[2],
                local_dir="/tmp/k6-assets")
import shutil; shutil.copy("/tmp/k6-assets/assets/i2va_input.jpg", sys.argv[3])
PY
  fi
  "$FV_BIN" generate --model "$MODEL_ID" --weights "$WEIGHTS_ROOT" \
    --device cuda --prompt "$I2VA_PROMPT" --seed "$SEED" \
    --height 480 --width 864 --frames 121 --steps 10 --guidance 1.0 \
    --image "$img" --output "$OUT/ours-i2va" --save-mp4
}
run_case 05-ours-i2va "$OUT/05-ours-i2va.log" case_ours_i2va

# ---- 06 checks: ffprobe, frames, audio-sync -----------------------------
case_checks() {
  python3 - "$OUT" <<'PY'
import json, os, subprocess, sys
out = sys.argv[1]
report = {}
def probe(path):
    r = subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json",
                        "-show_streams", "-show_format", path],
                       capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 else {"error": r.stderr[-500:]}
for name in ["oracle/oracle-t2va.mp4", "ours-t2va/output.mp4", "ours-i2va/output.mp4"]:
    path = os.path.join(out, name)
    if not os.path.exists(path):
        report[name] = {"present": False}
        continue
    info = probe(path)
    streams = {s["codec_type"]: s for s in info.get("streams", [])}
    entry = {"present": True}
    if "video" in streams:
        v = streams["video"]
        entry["video"] = {k: v.get(k) for k in
                          ("codec_name", "width", "height", "avg_frame_rate", "nb_frames", "duration")}
    if "audio" in streams:
        a = streams["audio"]
        entry["audio"] = {k: a.get(k) for k in
                          ("codec_name", "sample_rate", "channels", "duration")}
        # Audio-sync: stream durations must agree within one video frame.
        if "video" in streams:
            dv = float(streams["video"].get("duration") or 0)
            da = float(a.get("duration") or 0)
            entry["av_duration_delta_s"] = abs(dv - da)
            entry["av_sync_ok"] = abs(dv - da) <= 1.0 / 24.0 + 0.05
    report[name] = entry
    # Extract first/mid/last frames for eyeball + PSNR vs oracle.
    stem = name.replace("/", "_").replace(".mp4", "")
    for label, ts in [("first", "0"), ("mid", "2.5"), ("last", "4.9")]:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", ts, "-i", path,
                        "-frames:v", "1", os.path.join(out, f"{stem}-{label}.png")],
                       capture_output=True)
json.dump(report, open(os.path.join(out, "checks.json"), "w"), indent=2)
print(json.dumps(report, indent=2))
# Hard requirements only for outputs that exist; missing ours-* already
# failed their own cases above.
for name, entry in report.items():
    if entry.get("present") and "audio" in entry and not entry.get("av_sync_ok", True):
        sys.exit(f"audio-sync failed for {name}")
PY
}
run_case 06-checks "$OUT/06-checks.log" case_checks

echo "=== metrics: $METRICS"
cat "$METRICS"
[ "$FAILURES" -eq 0 ]
