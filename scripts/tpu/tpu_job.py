#!/usr/bin/env python3
"""The TPU checks, run on a TPU VM (docs/adr/0025-tpu-runtime.md).

Expects the `fastvideo` binary at $FV_BIN and scripts/tpu at $FV_SCRIPTS;
writes everything under $FV_OUT (default /tmp/fv-out). Stages:

1. `fastvideo tpu info` / `selftest`: libtpu through the Rust PJRT client.
2. Tiny parity on the TPU: check_wan_dit.py and check_umt5.py build their
   references with torch on the CPU (diffusers / transformers), then run the
   Rust PJRT client and jax on the TPU.
3. Real weights (FastVideo/FastWan2.1-T2V-1.3B-Diffusers from the Hub):
   a. UMT5-XXL on the TPU against transformers on the CPU (f32), one prompt;
   b. prompt -> latents on the TPU (`wan-denoise --prompt`, 832x480x81);
   c. the latents decoded by diffusers' Wan VAE on the CPU into an mp4.

Each stage runs even if an earlier one failed; the log says which passed.
"""
import os
import subprocess
import time

B = os.environ.get("FV_BIN", "./fastvideo")
SCRIPTS = os.environ.get("FV_SCRIPTS", "scripts/tpu")
W = os.environ.get("FV_OUT", "/tmp/fv-out")
M = os.environ.get("FV_MODEL", "/tmp/fastwan")
os.makedirs(W, exist_ok=True)
PROMPT = ("A red fox trotting through fresh snow in a birch forest at sunrise, "
          "soft golden light, shallow depth of field")


def sh(cmd, timeout=None):
    print("$", cmd, flush=True)
    t0 = time.time()
    try:
        r = subprocess.run(cmd, shell=True, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        r = "timeout"
    print(f"[exit {r}, {time.time() - t0:.0f} s]", flush=True)
    return r


sh("uname -a; head -2 /etc/os-release; nproc; free -g | head -2; df -h /tmp | tail -1")
# The TPU VM image's Python is 3.10, too old for the pinned libraries:
# a 3.12 venv from uv, with the versions the CPU checks used.
VENV = os.environ.get("FV_VENV", "/opt/fv-venv")
PY = f"{VENV}/bin/python"
if not os.path.exists(PY):
    sh(f"python3 -m pip install -q uv && python3 -m uv venv -q -p 3.12 {VENV}", timeout=900)
pip = f"python3 -m uv pip install -q -p {PY}"
sh(f"{pip} 'jax[tpu]==0.12.1'", timeout=1800)
sh(f"{pip} torch --index-url https://download.pytorch.org/whl/cpu", timeout=1800)
sh(f"{pip} 'diffusers==0.43.0' 'transformers==5.27.1' safetensors ml_dtypes huggingface_hub hf_transfer "
   "sentencepiece imageio imageio-ffmpeg accelerate", timeout=1800)
plugin = subprocess.run(
    [PY, "-c", "import libtpu, os; print(os.path.join(os.path.dirname(libtpu.__file__), 'libtpu.so'))"],
    capture_output=True, text=True).stdout.strip()
print("plugin:", plugin, os.path.exists(plugin), flush=True)
sh(f"python3 -m uv pip list -p {PY} 2>/dev/null | grep -iE '^(jax|jaxlib|libtpu|numpy|ml.dtypes|torch|transformers|diffusers)'")

print("\n===== 1. info + selftest (Rust PJRT client) =====", flush=True)
sh(f"{B} tpu info --plugin {plugin}", timeout=900)
sh(f"{B} tpu selftest --plugin {plugin}", timeout=900)

print("\n===== 2. tiny parity on the TPU =====", flush=True)
sh(f"{PY} {SCRIPTS}/check_wan_dit.py --bin {B} --work {W}/wan --backend tpu --plugin {plugin}", timeout=1800)
sh(f"{PY} {SCRIPTS}/check_umt5.py --bin {B} --work {W}/umt5 --backend tpu --plugin {plugin}", timeout=1800)

print("\n===== 3. real weights: FastWan 1.3B =====", flush=True)
rc = sh(f"HF_HUB_ENABLE_HF_TRANSFER=1 {PY} -c \"from huggingface_hub import snapshot_download as s; "
        "s('FastVideo/FastWan2.1-T2V-1.3B-Diffusers', allow_patterns=['transformer/*', 'text_encoder/*', "
        f"'tokenizer/*', 'vae/*', 'model_index.json', 'scheduler/*'], local_dir='{M}')\"", timeout=3600)
sh(f"du -sh {M}/*")
if rc == 0:
    with open(f"{W}/prompt.txt", "w") as f:
        f.write(PROMPT)
    print("\n--- 3a. UMT5-XXL on the TPU vs transformers on the CPU ---", flush=True)
    sh(f"{B} tpu umt5 --plugin {plugin} --text-encoder {M}/text_encoder --prompt \"$(cat {W}/prompt.txt)\" "
       f"--out {W}/umt5_tpu", timeout=3600)
    sh(f"""{PY} - <<'PY'
import numpy as np, torch, time
from transformers import AutoTokenizer, UMT5EncoderModel
tok = AutoTokenizer.from_pretrained('{M}/tokenizer')
ids = tok(open('{W}/prompt.txt').read(), return_tensors='pt').input_ids
shape = [int(x) for x in open('{W}/umt5_tpu.shape').read().split()]
tpu = np.fromfile('{W}/umt5_tpu.f32', '<f4').reshape(shape)
print('tokens: transformers', ids.shape[1], 'rust', shape[0])
t0 = time.time()
m = UMT5EncoderModel.from_pretrained('{M}/text_encoder', torch_dtype=torch.float32).eval()
with torch.no_grad():
    ref = m(input_ids=ids).last_hidden_state[0].numpy()
print(f'transformers cpu f32 encode {{time.time() - t0:.0f}} s')
n = min(len(ref), len(tpu))
a, b = tpu[:n], ref[:n]
rel = np.linalg.norm(a - b) / np.linalg.norm(b)
cos = (a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b)
print(f'UMT5-XXL TPU (bf16 weights) vs transformers f32: rel_l2={{rel:.3e}} cos={{cos:.6f}} max_abs={{np.abs(a - b).max():.3e}}')
PY""", timeout=3600)
    print("\n--- 3b. prompt -> latents on the TPU ---", flush=True)
    sh(f"{B} tpu wan-denoise --plugin {plugin} --transformer {M} --prompt \"$(cat {W}/prompt.txt)\" "
       f"--seed 1024 --out {W}/latents", timeout=3600)
    sh(f"{PY} -c \"import numpy as np; z=np.fromfile('{W}/latents.f32','<f4'); "
       "print('latents', z.size, 'finite', bool(np.isfinite(z).all()), 'mean', z.mean(), 'std', z.std())\"")
    print("\n--- 3c. decode with diffusers' Wan VAE (CPU) ---", flush=True)
    sh(f"""{PY} - <<'PY'
import numpy as np, torch, time, imageio
from diffusers import AutoencoderKLWan
from diffusers.utils import export_to_video
shape = [int(x) for x in open('{W}/latents.shape').read().split()]
z = torch.from_numpy(np.fromfile('{W}/latents.f32', '<f4').reshape(shape))[None]
vae = AutoencoderKLWan.from_pretrained('{M}/vae', torch_dtype=torch.float32).eval()
mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
std = 1.0 / torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
t0 = time.time()
with torch.no_grad():
    video = vae.decode(z / std + mean, return_dict=False)[0]
print(f'vae decode {{time.time() - t0:.0f}} s', tuple(video.shape))
v = ((video[0].permute(1, 2, 3, 0).clamp(-1, 1) + 1) / 2).numpy()
export_to_video(list(v), '{W}/fastwan_tpu.mp4', fps=16)
for i in (0, 40, 80):
    imageio.imwrite(f'{W}/frame_{{i:02d}}.png', (v[i] * 255).round().astype('uint8'))
print('wrote fastwan_tpu.mp4')
PY""", timeout=5400)
sh(f"ls -la {W}")
print("done", flush=True)
