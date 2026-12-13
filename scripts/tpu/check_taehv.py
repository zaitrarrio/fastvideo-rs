#!/usr/bin/env python3
"""Hold the TPU TAEHV decoder program to a torch transcription of taehv.py.

The reference is madebyollin/taehv's decoder for `taew2_1` (Wan 2.1 latents)
in its parallel schedule (`apply_model_with_memblocks_parallel`: every block
over the whole clip, each MemBlock's memory its own input one frame later),
written here with torch.nn.functional and nothing else. The TPU program
streams chunks of latent frames through a device `while` loop with one carried
frame per MemBlock, so the two agree only if the carry is right; the cases use
chunks of 1, 2 and all frames.

Weights: random (`--seed`, scaled so activations stay O(1)) unless `--weights
taew2_1.safetensors` is given. The Rust CLI exports each case as a run
directory (`fastvideo tpu export-taehv`) and `run_stablehlo.py` executes it on
a jax backend (XLA CPU by default, `--backend tpu` on a TPU VM). With
`--plugin`, `fastvideo tpu taehv` (the Rust PJRT client) runs too.

Usage:
  check_taehv.py --bin target/release/fastvideo [--backend cpu|tpu]
                 [--plugin libtpu.so] [--weights taew2_1.safetensors]
                 [--frames 5 --height 6 --width 8] [--work DIR]

Needs torch (CPU), safetensors, jax 0.12.1, ml_dtypes.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_stablehlo  # noqa: E402

WIDTHS = [256, 128, 64, 64]
TIME_UPSCALE = [1, 2, 2]
LATENT = 16


def weight_table():
    """(name, shape) of every decoder tensor taew2_1 holds."""
    t = [("decoder.1.weight", (WIDTHS[0], LATENT, 3, 3)), ("decoder.1.bias", (WIDTHS[0],))]
    for s in range(3):
        n, base = WIDTHS[s], 3 + 6 * s
        for i in range(base, base + 3):
            for j, cin in ((0, 2 * n), (2, n), (4, n)):
                t.append((f"decoder.{i}.conv.{j}.weight", (n, cin, 3, 3)))
                t.append((f"decoder.{i}.conv.{j}.bias", (n,)))
        t.append((f"decoder.{base + 4}.conv.weight", (n * TIME_UPSCALE[s], n, 1, 1)))
        t.append((f"decoder.{base + 5}.weight", (WIDTHS[s + 1], n, 3, 3)))
    t += [("decoder.22.weight", (3, WIDTHS[3], 3, 3)), ("decoder.22.bias", (3,))]
    return t


def random_weights(seed):
    import torch

    g = torch.Generator().manual_seed(seed)
    w = {}
    for name, shape in weight_table():
        if name.endswith("bias"):
            w[name] = 0.05 * torch.randn(shape, generator=g)
        else:
            fan_in = shape[1] * shape[2] * shape[3]
            w[name] = torch.randn(shape, generator=g) * (1.2 / fan_in) ** 0.5
    return w


def decode(w, z):
    """`z [T, 16, h, w]` -> frames `[4T - 3, 3, 8h, 8w]` in [0, 1]."""
    import torch
    import torch.nn.functional as F

    def conv(x, key, bias=True, pad=1):
        return F.conv2d(x, w[key + ".weight"], w[key + ".bias"] if bias else None, padding=pad)

    def past(x):  # parallel memory: one frame later, zeros in front
        return torch.cat([torch.zeros_like(x[:1]), x[:-1]], 0)

    x = torch.tanh(z / 3) * 3
    x = F.relu(conv(x, "decoder.1"))
    for s in range(3):
        base = 3 + 6 * s
        for i in range(base, base + 3):
            k = f"decoder.{i}.conv"
            y = torch.cat([x, past(x)], 1)
            y = F.relu(conv(y, f"{k}.0"))
            y = F.relu(conv(y, f"{k}.2"))
            y = conv(y, f"{k}.4")
            x = F.relu(y + x)
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        n, tu = WIDTHS[s], TIME_UPSCALE[s]
        x = F.conv2d(x, w[f"decoder.{base + 4}.conv.weight"])
        f_, _, hh, ww = x.shape
        x = x.reshape(f_ * tu, n, hh, ww)
        x = conv(x, f"decoder.{base + 5}", bias=False)
    x = conv(F.relu(x), "decoder.22")
    return x[3:].clamp(0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bin", required=True)
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--plugin", default=None)
    ap.add_argument("--weights", default=None, help="taew2_1.safetensors (default random)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--height", type=int, default=6)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--work", default=None)
    a = ap.parse_args()

    import torch
    from safetensors.torch import load_file, save_file

    work = a.work or tempfile.mkdtemp(prefix="fv-tpu-taehv-")
    os.makedirs(work, exist_ok=True)
    if a.weights:
        w = {k: v.float() for k, v in load_file(a.weights).items() if k.startswith("decoder.")}
        wfile = a.weights
    else:
        w = random_weights(a.seed)
        wfile = os.path.join(work, "taew2_1.safetensors")
        save_file({k: v.contiguous() for k, v in w.items()}, wfile)
    g = torch.Generator().manual_seed(a.seed + 1)
    z = torch.randn(LATENT, a.frames, a.height, a.width, generator=g)
    run_stablehlo.write_array(os.path.join(work, "latents"), z.numpy())
    with torch.no_grad():
        ref = decode(w, z.permute(1, 0, 2, 3))
    ref = ref.numpy()
    print(f"reference: {list(ref.shape)} mean={ref.mean():.4f} std={ref.std():.4f} ({work})")

    chunks = sorted({1, 2, a.frames} & {d for d in range(1, a.frames + 1) if a.frames % d == 0})
    cases = [(f"f32 chunk {c}", ["--taehv-dtype", "f32", "--taehv-chunk", str(c)], 1e-5)
             for c in chunks]
    cases.append(("bf16 chunk 2" if a.frames % 2 == 0 else "bf16",
                  ["--taehv-dtype", "bf16"] + (["--taehv-chunk", "2"] if a.frames % 2 == 0
                                               else []), 2e-2))
    failed = 0

    def report(name, how, got, tol):
        err = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
        ok = err <= tol
        print(f"{'PASS' if ok else 'FAIL'} {name} [{how}]: rel_l2={err:.3e} "
              f"max_abs={np.max(np.abs(got - ref)):.3e} tol={tol:.0e}", flush=True)
        return not ok

    runs = []
    common = ["--taehv", wfile, "--latents", os.path.join(work, "latents")]
    for name, extra, tol in cases:
        tag = name.replace(" ", "-")
        run_dir = os.path.join(work, "run-" + tag)
        subprocess.run([a.bin, "tpu", "export-taehv", *common, *extra, "--out", run_dir],
                       check=True, stdout=subprocess.DEVNULL)
        runs.append((name, run_dir, tol))
        if a.plugin:
            out = os.path.join(work, "pjrt-" + tag)
            subprocess.run([a.bin, "tpu", "taehv", "--plugin", a.plugin, *common, *extra,
                            "--out", out], check=True)
            failed += report(name, "Rust PJRT client", run_stablehlo.read_array(out, "f32"), tol)
    for name, run_dir, tol in runs:
        _, (got,) = run_stablehlo.run(run_dir, a.backend)
        failed += report(name, f"{a.backend} via jax", got, tol)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
