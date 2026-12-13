#!/usr/bin/env python3
"""The TPU checks, run on a TPU VM (docs/adr/0025-tpu-runtime.md).

Expects the `fastvideo` binary at $FV_BIN and scripts/tpu at $FV_SCRIPTS;
writes everything under $FV_OUT (default /tmp/fv-out). Stages:

1. `fastvideo tpu info` / `selftest`: libtpu through the Rust PJRT client.
2. Tiny parity on the TPU: check_wan_dit.py (with the flash-attention
   kernel), check_umt5.py and check_wan_vae.py build their references with
   torch on the CPU (diffusers / transformers), then run the Rust PJRT
   client and jax on the TPU.
3. Real weights (FastVideo/FastWan2.1-T2V-1.3B-Diffusers from the Hub):
   a. UMT5-XXL on the TPU against transformers on the CPU (f32), one prompt;
   b. one DiT forward at 832x480x81, chunked attention against the flash
      kernel (time and rel-L2);
   c. prompt -> mp4 on the TPU (`wan-denoise --prompt --video`: UMT5, DiT,
      VAE), chunked attention, then the flash kernel;
   d. the first 5 latent frames decoded by diffusers' Wan VAE on the CPU
      against the TPU decode.

Each stage runs even if an earlier one failed; the log says which passed.

FV_JOB=fast runs the fast-path job instead (VSA, the device DMD loop,
TAEHV; the v6e run): tiny parity for each, then FastWan at 832x480x81 with
every attention path timed on one forward, the denoise with the host and the
device loop, and TAEHV against the Wan VAE on the same latents.
"""
import os
import sys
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

if os.environ.get("FV_JOB") == "numerics":
    # Short job: the TPU's f32 ops against float64, then the Wan VAE in f32
    # against diffusers with each of the VAE's numerics forms, tiny and real.
    FORMS = ("none", "silu-div", "exp-poly")
    print("\n===== numerics: f32 ops vs float64 =====", flush=True)
    sh(f"{PY} {SCRIPTS}/probe_f32_ops.py --backend tpu", timeout=1800)
    print("\n===== numerics: tiny VAE f32 per form =====", flush=True)
    for form in FORMS:
        print(f"--- FASTVIDEO_TPU_VAE_NUMERICS={form}", flush=True)
        sh(f"FASTVIDEO_TPU_VAE_NUMERICS={form} {PY} {SCRIPTS}/check_wan_vae.py --bin {B} "
           f"--work {W}/vae-{form} --backend tpu --plugin {plugin}", timeout=1800)
    print("\n===== numerics: FastWan VAE, f32 kernels, per form, vs diffusers f32 =====", flush=True)
    sh(f"HF_HUB_ENABLE_HF_TRANSFER=1 {PY} -c \"from huggingface_hub import snapshot_download as s; "
       f"s('FastVideo/FastWan2.1-T2V-1.3B-Diffusers', allow_patterns=['vae/*'], local_dir='{M}')\"",
       timeout=1800)
    # Random latents, 5 latent frames (17 video frames) at 480x832; diffusers
    # decodes them once on the host CPU in f32.
    sh(f"""{PY} - <<'PY'
import sys, time, numpy as np, torch
sys.path.insert(0, '{SCRIPTS}')
import run_stablehlo as r
from diffusers import AutoencoderKLWan
z = np.random.default_rng(0).standard_normal((16, 5, 60, 104)).astype(np.float32)
r.write_array('{W}/zr', z)
vae = AutoencoderKLWan.from_pretrained('{M}/vae', torch_dtype=torch.float32).eval()
mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
t0 = time.time()
with torch.no_grad():
    ref = vae.decode(torch.from_numpy(z)[None] * std + mean, return_dict=False)[0][0].numpy()
print(f'diffusers cpu decode {{time.time() - t0:.0f}} s', ref.shape, flush=True)
r.write_array('{W}/ref', ref)
PY""", timeout=1800)
    for form in FORMS:
        for dt in ("f32", "bf16") if form == "none" else ("f32",):
            out = f"{W}/fr-{form}-{dt}"
            sh(f"FASTVIDEO_TPU_VAE_NUMERICS={form} {B} tpu wan-vae --plugin {plugin} --vae {M} "
               f"--vae-dtype {dt} --latents {W}/zr --out {out}", timeout=1800)
            sh(f"{PY} {SCRIPTS}/compare_arrays.py {out} {W}/ref "
               f"--label 'FastWan VAE {form} {dt} vs diffusers f32'")
    print("done", flush=True)
    sys.exit(0)

TAEHV_URL = ("https://raw.githubusercontent.com/madebyollin/taehv/"
             "e589fddc076e77f5ba8cd6baabe4ba3260b261cd/safetensors/taew2_1.safetensors")
TAEHV_SHA = "04766eac0221b5390b985ae3fdcca652cbb4b1e8b82b28ea7ff89dfad1b1a93f"


def compare(a, b, label, psnr_range=None):
    """rel-L2 (and PSNR over `psnr_range`) between two dump files."""
    extra = ""
    if psnr_range:
        extra = (f"d=a-b; print('  psnr=%.2f dB' % (10*np.log10({psnr_range}**2/np.mean(d*d))))")
    sh(f"{PY} -c \"import numpy as np, sys; sys.path.insert(0, '{SCRIPTS}'); import run_stablehlo as r; "
       f"a=r.read_array('{a}','f32'); b=r.read_array('{b}','f32'); "
       f"print('{label}: rel_l2=%.3e max_abs=%.3e' % (np.linalg.norm(a-b)/np.linalg.norm(b), np.abs(a-b).max())); "
       f"{extra}\"")


if os.environ.get("FV_JOB") == "fast":
    FFMPEG = subprocess.run([PY, "-c", "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"],
                            capture_output=True, text=True).stdout.strip() or "ffmpeg"
    print("\n===== fast 1. tiny parity: VSA (XLA + Pallas), TAEHV, flash =====", flush=True)
    sh(f"{PY} {SCRIPTS}/make_vsa_attention.py --check", timeout=900)
    sh(f"{PY} {SCRIPTS}/make_flash_attention.py --heads 2 --seq 512 --head-dim 128 --scale-dim 12 "
       f"--out {W}/flash-tiny.mlir", timeout=600)
    sh(f"{PY} {SCRIPTS}/make_vsa_attention.py --tiles 8 --topk 2 --head-dim 128 --scale-dim 12 "
       f"--group 4 --out {W}/vsa-tiny.mlir", timeout=600)
    sh(f"{PY} {SCRIPTS}/check_wan_dit.py --bin {B} --work {W}/wan --backend tpu --plugin {plugin} "
       f"--attn-kernel {W}/flash-tiny.mlir --vsa --vsa-kernel {W}/vsa-tiny.mlir --dmd", timeout=2400)
    sh(f"{PY} {SCRIPTS}/check_taehv.py --bin {B} --work {W}/taehv --backend tpu --plugin {plugin}",
       timeout=1800)
    sh(f"curl -sSfL -o {W}/taew2_1.safetensors {TAEHV_URL} && "
       f"echo '{TAEHV_SHA}  {W}/taew2_1.safetensors' | sha256sum -c", timeout=600)
    sh(f"{PY} {SCRIPTS}/check_taehv.py --bin {B} --work {W}/taehv-real --backend tpu --plugin {plugin} "
       f"--weights {W}/taew2_1.safetensors", timeout=1800)

    print("\n===== fast 2. FastWan 1.3B at 832x480x81 =====", flush=True)
    rc = sh(f"HF_HUB_ENABLE_HF_TRANSFER=1 {PY} -c \"from huggingface_hub import snapshot_download as s; "
            "s('FastVideo/FastWan2.1-T2V-1.3B-Diffusers', allow_patterns=['transformer/*', 'text_encoder/*', "
            f"'tokenizer/*', 'vae/*', 'model_index.json', 'scheduler/*'], local_dir='{M}')\"", timeout=3600)
    if rc != 0:
        sys.exit(1)
    with open(f"{W}/prompt.txt", "w") as f:
        f.write(PROMPT)
    # 21 x 30 x 52 patch grid: 32760 tokens, 624 VSA tiles, top 125 at 0.8.
    sh(f"{PY} {SCRIPTS}/make_flash_attention.py --heads 12 --seq 32768 --head-dim 128 --scale-dim 128 "
       f"--out {W}/flash.mlir", timeout=600)
    sh(f"{PY} {SCRIPTS}/make_vsa_attention.py --tiles 624 --topk 125 --head-dim 128 --scale-dim 128 "
       f"--group 4 --out {W}/vsa.mlir", timeout=600)
    sh(f"{B} tpu umt5 --plugin {plugin} --text-encoder {M}/text_encoder --prompt \"$(cat {W}/prompt.txt)\" "
       f"--out {W}/umt5_tpu", timeout=3600)

    print("\n--- fast 2a. one DiT forward per attention path ---", flush=True)
    sh(f"{PY} -c \"import numpy as np, sys; sys.path.insert(0, '{SCRIPTS}'); import run_stablehlo as r; "
       f"r.write_array('{W}/latent0', np.random.default_rng(0).standard_normal((16, 21, 60, 104)).astype('f4'))\"")
    paths = {
        "flash": f"--attn-kernel {W}/flash.mlir",
        "vsa-pallas": f"--vsa-sparsity 0.8 --vsa-kernel {W}/vsa.mlir",
        "vsa-xla": "--vsa-sparsity 0.8 --vsa-chunk 24",
    }
    for tag, extra in paths.items():
        sh(f"{B} tpu wan-dit --plugin {plugin} --transformer {M} --latent {W}/latent0 --t 757 "
           f"--text {W}/umt5_tpu {extra} --out {W}/v_{tag}", timeout=2400)
    compare(f"{W}/v_vsa-pallas", f"{W}/v_vsa-xla", "DiT forward VSA pallas vs VSA xla")
    compare(f"{W}/v_vsa-pallas", f"{W}/v_flash", "DiT forward VSA (0.8) vs dense flash")

    print("\n--- fast 2b. denoise: host loop vs device loop ---", flush=True)
    base = f"{B} tpu wan-denoise --plugin {plugin} --transformer {M} --text {W}/umt5_tpu --seed 1024"
    runs = {
        "flash-host": paths["flash"],
        "flash-device": paths["flash"] + " --device-loop",
        "vsa-host": paths["vsa-pallas"],
        "vsa-device": paths["vsa-pallas"] + " --device-loop",
    }
    for tag, extra in runs.items():
        sh(f"{base} {extra} --out {W}/lat_{tag}", timeout=3600)
    compare(f"{W}/lat_flash-device", f"{W}/lat_flash-host", "latents flash device loop vs host loop")
    compare(f"{W}/lat_vsa-device", f"{W}/lat_vsa-host", "latents VSA device loop vs host loop")
    compare(f"{W}/lat_vsa-host", f"{W}/lat_flash-host", "latents VSA vs flash (host loops)")

    print("\n--- fast 2c. decoders on the VSA latents: TAEHV vs the Wan VAE ---", flush=True)
    sh(f"{B} tpu taehv --plugin {plugin} --taehv {W}/taew2_1.safetensors --latents {W}/lat_vsa-device "
       f"--out {W}/frames_taehv", timeout=1800)
    sh(f"{B} tpu taehv --plugin {plugin} --taehv {W}/taew2_1.safetensors --latents {W}/lat_vsa-device "
       f"--video {W}/fastwan_tpu_taehv.mp4 --ffmpeg {FFMPEG}", timeout=1800)
    sh(f"{B} tpu wan-vae --plugin {plugin} --vae {M} --latents {W}/lat_vsa-device "
       f"--out {W}/frames_vae --video {W}/fastwan_tpu_vae.mp4 --ffmpeg {FFMPEG}", timeout=1800)
    sh(f"""{PY} - <<'PY'
import sys, numpy as np, imageio
sys.path.insert(0, '{SCRIPTS}')
import run_stablehlo as r
t = r.read_array('{W}/frames_taehv', 'f32')           # [T, 3, H, W] in [0, 1]
v = (r.read_array('{W}/frames_vae', 'f32') + 1) / 2   # [3, T, H, W] in [-1, 1]
v = np.clip(v.transpose(1, 0, 2, 3), 0, 1)
n = min(len(t), len(v))
d = t[:n] - v[:n]
print(f'TAEHV vs Wan VAE on the same latents: {{n}} frames, psnr={{10 * np.log10(1 / np.mean(d * d)):.2f}} dB')
for i in (0, 40, 80):
    imageio.imwrite(f'{W}/taehv_{{i:02d}}.png', (t[i].transpose(1, 2, 0) * 255).round().astype('uint8'))
    imageio.imwrite(f'{W}/vae_{{i:02d}}.png', (v[i].transpose(1, 2, 0) * 255).round().astype('uint8'))
PY""", timeout=1800)

    print("\n--- fast 2d. end to end: prompt -> mp4 (UMT5, VSA, device loop, TAEHV) ---", flush=True)
    sh(f"{B} tpu wan-denoise --plugin {plugin} --transformer {M} "
       f"--prompt \"$(cat {W}/prompt.txt)\" --seed 1024 {runs['vsa-device']} --out {W}/lat_e2e "
       f"--video {W}/fastwan_tpu_e2e.mp4 --decoder taehv --taehv {W}/taew2_1.safetensors "
       f"--ffmpeg {FFMPEG}", timeout=3600)
    sh(f"ls -la {W}")
    print("done", flush=True)
    sys.exit(0)

FFMPEG = subprocess.run([PY, "-c", "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"],
                        capture_output=True, text=True).stdout.strip() or "ffmpeg"
print("ffmpeg:", FFMPEG, flush=True)

print("\n===== 2. tiny parity on the TPU =====", flush=True)
sh(f"{PY} {SCRIPTS}/make_flash_attention.py --heads 2 --seq 512 --head-dim 128 --scale-dim 12 "
   f"--out {W}/flash-tiny.mlir", timeout=600)
sh(f"{PY} {SCRIPTS}/check_wan_dit.py --bin {B} --work {W}/wan --backend tpu --plugin {plugin} "
   f"--attn-kernel {W}/flash-tiny.mlir", timeout=1800)
sh(f"{PY} {SCRIPTS}/check_umt5.py --bin {B} --work {W}/umt5 --backend tpu --plugin {plugin}", timeout=1800)
sh(f"{PY} {SCRIPTS}/check_wan_vae.py --bin {B} --work {W}/vae --backend tpu --plugin {plugin}", timeout=1800)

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
    print("\n--- 3b. one DiT forward: chunked attention vs the flash kernel ---", flush=True)
    sh(f"{PY} {SCRIPTS}/make_flash_attention.py --heads 12 --seq 32768 --head-dim 128 --scale-dim 128 "
       f"--out {W}/flash.mlir", timeout=600)
    sh(f"{PY} -c \"import numpy as np, sys; sys.path.insert(0, '{SCRIPTS}'); import run_stablehlo as r; "
       f"r.write_array('{W}/latent0', np.random.default_rng(0).standard_normal((16, 21, 60, 104)).astype('f4'))\"")
    for tag, extra in (("chunked", ""), ("flash", f"--attn-kernel {W}/flash.mlir")):
        sh(f"{B} tpu wan-dit --plugin {plugin} --transformer {M} --latent {W}/latent0 --t 1000 "
           f"--text {W}/umt5_tpu {extra} --out {W}/v_{tag}", timeout=1800)
    sh(f"{PY} -c \"import numpy as np, sys; sys.path.insert(0, '{SCRIPTS}'); import run_stablehlo as r; "
       f"a=r.read_array('{W}/v_flash','f32'); b=r.read_array('{W}/v_chunked','f32'); "
       f"print('DiT forward flash vs chunked: rel_l2=%.3e max_abs=%.3e' % "
       f"(np.linalg.norm(a-b)/np.linalg.norm(b), np.abs(a-b).max()))\"")

    print("\n--- 3c. prompt -> mp4 on the TPU (UMT5, DiT, VAE) ---", flush=True)
    for tag, extra in (("chunked", ""), ("flash", f"--attn-kernel {W}/flash.mlir")):
        sh(f"{B} tpu wan-denoise --plugin {plugin} --transformer {M} --prompt \"$(cat {W}/prompt.txt)\" "
           f"--seed 1024 {extra} --out {W}/latents_{tag} --video {W}/fastwan_tpu_{tag}.mp4 "
           f"--ffmpeg {FFMPEG}", timeout=3600)
    sh(f"{PY} -c \"import numpy as np, sys; sys.path.insert(0, '{SCRIPTS}'); import run_stablehlo as r; "
       f"a=r.read_array('{W}/latents_flash','f32'); b=r.read_array('{W}/latents_chunked','f32'); "
       f"print('latents flash vs chunked: rel_l2=%.3e' % (np.linalg.norm(a-b)/np.linalg.norm(b)))\"")

    print("\n--- 3d. TPU VAE vs diffusers (CPU, f32), first 5 latent frames ---", flush=True)
    sh(f"{B} tpu wan-vae --plugin {plugin} --vae {M} --latents {W}/latents_chunked "
       f"--out {W}/frames_tpu", timeout=1800)
    sh(f"""{PY} - <<'PY'
import sys, time, numpy as np, torch, imageio
sys.path.insert(0, '{SCRIPTS}')
import run_stablehlo as r
from diffusers import AutoencoderKLWan
z = torch.from_numpy(r.read_array('{W}/latents_chunked', 'f32'))[None, :, :5]
vae = AutoencoderKLWan.from_pretrained('{M}/vae', torch_dtype=torch.float32).eval()
mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
t0 = time.time()
with torch.no_grad():
    ref = vae.decode(z * std + mean, return_dict=False)[0][0].numpy()
print(f'diffusers cpu decode of 5 latent frames {{time.time() - t0:.0f}} s', ref.shape)
tpu = r.read_array('{W}/frames_tpu', 'f32')[:, :ref.shape[1]]
d = tpu - ref
psnr = 10 * np.log10(4.0 / np.mean(d * d))
print(f'VAE TPU (bf16 kernels) vs diffusers f32: rel_l2={{np.linalg.norm(d) / np.linalg.norm(ref):.3e}} '
      f'max_abs={{np.abs(d).max():.3e}} psnr={{psnr:.1f}} dB')
v = r.read_array('{W}/frames_tpu', 'f32')
for i in (0, 40, 80):
    imageio.imwrite(f'{W}/frame_{{i:02d}}.png', ((v[:, i].transpose(1, 2, 0) + 1) * 127.5).round().clip(0, 255).astype('uint8'))
PY""", timeout=3600)
sh(f"ls -la {W}")
print("done", flush=True)
