#!/usr/bin/env python3
"""Hold the TPU Wan VAE decoder programs to diffusers' AutoencoderKLWan.

Builds a small random-weight AutoencoderKLWan (base_dim 8, z_dim 4, the Wan
2.1 block layout: two upsample3d, one upsample2d, the mid attention), saves
it as a Diffusers `vae/` tree, decodes normalized latents `[4, 3, 4, 6]` in
torch (f32, diffusers' own frame-by-frame cache) as the reference, then has
the Rust CLI export the two chunk programs (`fastvideo tpu export-wan-vae`)
and feeds them chunk by chunk with jax (XLA CPU by default; `--backend tpu`
on a TPU VM), the caches carried between calls as the Rust driver does.
Cases: f32 kernels (HIGHEST), bf16 kernels.

With `--plugin`, also runs `fastvideo tpu wan-vae` (the Rust PJRT client) on
that plugin's first device. The Rust runs go first: a TPU is held by one
process at a time, and jax keeps it until this script exits.

`--reuse` reads the reference of an earlier run in `--work` (no torch or
diffusers needed).

Usage:
  check_wan_vae.py --bin target/release/fastvideo [--backend cpu|tpu]
                   [--plugin /path/libtpu.so] [--work DIR] [--reuse] [--no-jax]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_stablehlo  # noqa: E402

Z_DIM = 4
LATENT = (Z_DIM, 3, 4, 6)


def build_reference(work):
    import torch
    from diffusers import AutoencoderKLWan

    torch.manual_seed(0)
    mean = [0.1 * i - 0.2 for i in range(Z_DIM)]
    std = [1.0 + 0.3 * i for i in range(Z_DIM)]
    vae = AutoencoderKLWan(base_dim=8, z_dim=Z_DIM, dim_mult=[1, 2, 4, 4], num_res_blocks=2,
                           temperal_downsample=[False, True, True],
                           latents_mean=mean, latents_std=std).eval()
    with torch.no_grad():
        for name, p in vae.named_parameters():
            if name.endswith("gamma"):
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.1 * torch.randn_like(p))
    vae.save_pretrained(os.path.join(work, "vae"), safe_serialization=True)
    g = torch.Generator().manual_seed(1)
    z = torch.randn(1, *LATENT, generator=g)
    m = torch.tensor(mean).view(1, -1, 1, 1, 1)
    s = torch.tensor(std).view(1, -1, 1, 1, 1)
    with torch.no_grad():
        ref = vae.decode(z * s + m, return_dict=False)[0]
    run_stablehlo.write_array(os.path.join(work, "latents"), z[0].numpy())
    run_stablehlo.write_array(os.path.join(work, "ref"), ref[0].numpy())
    return ref[0].numpy()


def jax_decode(run_dir, backend, z):
    """Feed the exported chunk programs as the Rust driver does."""
    import jax
    from jax._src.lib import xla_client as xc

    meta = json.load(open(os.path.join(run_dir, "vae.json")))
    opts_hex = open(os.path.join(run_dir, "compile_options.hex")).read().strip()
    dev = jax.devices(backend)[:1]
    client = dev[0].client
    exes = {}
    for name in ("first", "rest"):
        opts = xc.CompileOptions.ParseFromString(bytes.fromhex(opts_hex))
        text = open(os.path.join(run_dir, name + ".mlir")).read()
        exes[name] = client.compile_and_load(text, xc.DeviceList(tuple(dev)), opts)
    consts = [jax.device_put(run_stablehlo.read_array(os.path.join(run_dir, a["file"]), a["dtype"]),
                             dev[0]) for a in meta["args"]]
    stats, weights = consts[:2], consts[2:]
    caches = [jax.device_put(np.zeros(c["dims"], np.float32), dev[0]) for c in meta["caches"]]
    out = []
    for i in range(z.shape[1]):
        zi = jax.device_put(np.ascontiguousarray(z[:, i:i + 1]), dev[0])
        exe = exes["first" if i == 0 else "rest"]
        res = exe.execute_sharded([zi, *stats, *caches, *weights])
        arrays = res.disassemble_into_single_device_arrays()
        out.append(np.asarray(arrays[0][0]))
        caches = [a[0] for a in arrays[1:]]
    return np.concatenate(out, axis=1)


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bin", required=True, help="the fastvideo binary")
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--plugin", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--no-jax", action="store_true")
    a = ap.parse_args()
    if a.reuse and not a.work:
        ap.error("--reuse needs --work")
    work = a.work or tempfile.mkdtemp(prefix="fv-tpu-vae-")
    os.makedirs(work, exist_ok=True)
    if a.reuse:
        ref = run_stablehlo.read_array(os.path.join(work, "ref"), "f32")
    else:
        ref = build_reference(work)
    z = run_stablehlo.read_array(os.path.join(work, "latents"), "f32")
    print(f"reference: {list(ref.shape)} |x|={np.linalg.norm(ref):.4f} ({work})")
    vae = os.path.join(work, "vae")
    # f32 at 1e-4: the TPU's f32 exp / rsqrt are approximate (the selftest's
    # elementwise case: 1.6e-5), and SiLU and RMS norms run in every block.
    # XLA:CPU gives 1.4e-6; the TPU 3.2e-5, the same through jax and our client.
    cases = [("f32 kernels", "f32", 1e-4), ("bf16 kernels", "bf16", 2e-2)]
    failed = 0

    def report(name, how, got, tol):
        if got.shape != ref.shape:
            print(f"FAIL {name} [{how}]: shape {list(got.shape)} != {list(ref.shape)}", flush=True)
            return True
        err = rel_l2(got, ref)
        ok = err <= tol
        print(f"{'PASS' if ok else 'FAIL'} {name} [{how}]: rel_l2={err:.3e} "
              f"max_abs={np.max(np.abs(got - ref)):.3e} tol={tol:.0e}", flush=True)
        return not ok

    runs = []
    for name, dtype, tol in cases:
        tag = name.replace(" ", "-")
        run_dir = os.path.join(work, "run-" + tag)
        subprocess.run([a.bin, "tpu", "export-wan-vae", "--vae", vae, "--vae-dtype", dtype,
                        "--latent-h", str(LATENT[2]), "--latent-w", str(LATENT[3]),
                        "--out", run_dir], check=True, stdout=subprocess.DEVNULL)
        runs.append((name, run_dir, tol))
        if a.plugin:
            out = os.path.join(work, "pjrt-" + tag)
            subprocess.run([a.bin, "tpu", "wan-vae", "--plugin", a.plugin, "--vae", vae,
                            "--vae-dtype", dtype, "--latents", os.path.join(work, "latents"),
                            "--out", out], check=True)
            failed += report(name, "Rust PJRT client", run_stablehlo.read_array(out, "f32"), tol)
    if not a.no_jax:
        for name, run_dir, tol in runs:
            failed += report(name, f"{a.backend} via jax", jax_decode(run_dir, a.backend, z), tol)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
