#!/usr/bin/env python3
"""Hold the TPU Wan DiT program to diffusers' WanTransformer3DModel.

Builds a small random-weight WanTransformer3DModel (2 layers, 2 heads of 12
channels, so the 3-D RoPE split is 4 / 4 / 4), saves it as a Diffusers
`transformer/` tree, runs one forward in torch (f32) as the reference, then
has the Rust CLI export the same forward as a StableHLO run directory
(`fastvideo tpu export-wan-dit`: weights, RoPE tables and timestep
frequencies computed by the Rust host code) and executes it with
`run_stablehlo.py` on a jax backend (XLA CPU by default; `--backend tpu` on a
TPU VM). Cases: f32 weights with chunked attention (the `while` loop), f32
with one chunk, bf16 weights.

With `--plugin`, also runs `fastvideo tpu wan-dit` (the Rust PJRT client
itself) on that plugin's first device and compares it the same way. The Rust
runs go first: a TPU is held by one process at a time, and jax keeps it until
this script exits.

With `--reuse`, the reference of an earlier run in `--work` is read back
(`ref.f32`, `t.txt`, `transformer/`), so no torch or diffusers is needed: build
the work directory on any machine, copy it to the TPU VM.

With `--attn-kernel`, a fourth case runs self-attention through the spliced
Pallas flash kernel (bf16 weights); it needs a TPU (`--backend tpu`).

Usage:
  check_wan_dit.py --bin target/release/fastvideo [--backend cpu|tpu]
                   [--plugin /path/libtpu.so] [--work DIR] [--reuse] [--no-jax]
                   [--attn-kernel FILE]

Needs torch (CPU), diffusers 0.43.0, safetensors, jax 0.12.1, ml_dtypes.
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

TEXT_LEN = 8
TEXT_ROWS = 5


def write_dump(prefix, a):
    run_stablehlo.write_array(prefix, a)


def build_reference(work):
    import torch
    from diffusers import WanTransformer3DModel

    torch.manual_seed(0)
    model = WanTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=2,
        attention_head_dim=12,
        in_channels=4,
        out_channels=4,
        text_dim=16,
        freq_dim=16,
        ffn_dim=32,
        num_layers=2,
        cross_attn_norm=True,
        qk_norm="rms_norm_across_heads",
        eps=1e-6,
        rope_max_seq_len=64,
    ).eval()
    # Non-trivial norms and modulation (the defaults are ones / zeros).
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.1 * torch.randn_like(p))
    model.save_pretrained(os.path.join(work, "transformer"), safe_serialization=True)

    g = torch.Generator().manual_seed(1)
    latent = torch.randn(1, 4, 3, 8, 8, generator=g)
    text = torch.zeros(1, TEXT_LEN, 16)
    text[:, :TEXT_ROWS] = torch.randn(1, TEXT_ROWS, 16, generator=g)
    t = 757.0
    with torch.no_grad():
        ref = model(latent, torch.tensor([t]), text, return_dict=False)[0]
    write_dump(os.path.join(work, "latent"), latent[0].numpy())
    write_dump(os.path.join(work, "text"), text[0, :TEXT_ROWS].numpy())
    write_dump(os.path.join(work, "ref"), ref[0].numpy())
    with open(os.path.join(work, "t.txt"), "w") as f:
        f.write(repr(t))
    return t, ref[0].numpy()


def load_reference(work):
    with open(os.path.join(work, "t.txt")) as f:
        t = float(f.read())
    return t, run_stablehlo.read_array(os.path.join(work, "ref"), "f32")


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bin", required=True, help="the fastvideo binary")
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--plugin", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--reuse", action="store_true", help="read the reference from --work")
    ap.add_argument("--no-jax", action="store_true", help="only the Rust PJRT client")
    ap.add_argument("--attn-kernel", default=None,
                    help="also check the flash-attention path with this kernel "
                         "(make_flash_attention.py --heads 2 --seq 512 --head-dim 128 "
                         "--scale-dim 12; TPU only)")
    a = ap.parse_args()
    if a.reuse and not a.work:
        ap.error("--reuse needs --work")
    work = a.work or tempfile.mkdtemp(prefix="fv-tpu-wan-")
    t, ref = load_reference(work) if a.reuse else build_reference(work)
    print(f"reference: {list(ref.shape)} |v|={np.linalg.norm(ref):.4f} ({work})")

    cases = [
        ("f32 chunked", ["--weights-dtype", "f32", "--attn-chunk", "20"], 1e-5),
        ("f32 one chunk", ["--weights-dtype", "f32", "--attn-chunk", "4096"], 1e-5),
        ("bf16 weights", ["--weights-dtype", "bf16", "--attn-chunk", "20"], 2e-2),
    ]
    if a.attn_kernel:
        cases.append(("bf16 flash", ["--weights-dtype", "bf16", "--attn-kernel", a.attn_kernel],
                      2e-2))
    failed = 0
    common = [
        "--transformer", work, "--latent", os.path.join(work, "latent"),
        "--t", str(t), "--text", os.path.join(work, "text"),
        "--text-len", str(TEXT_LEN),
    ]
    def report(name, how, got, tol):
        err = rel_l2(got, ref)
        ok = err <= tol
        print(f"{'PASS' if ok else 'FAIL'} {name} [{how}]: rel_l2={err:.3e} "
              f"max_abs={np.max(np.abs(got - ref)):.3e} tol={tol:.0e}", flush=True)
        return not ok

    runs = []
    for name, extra, tol in cases:
        run_dir = os.path.join(work, "run-" + name.replace(" ", "-"))
        subprocess.run([a.bin, "tpu", "export-wan-dit", *common, *extra, "--out", run_dir],
                       check=True, stdout=subprocess.DEVNULL)
        runs.append((name, run_dir, tol))
        if a.plugin:
            out = os.path.join(work, "pjrt-" + name.replace(" ", "-"))
            subprocess.run([a.bin, "tpu", "wan-dit", "--plugin", a.plugin, *common, *extra,
                            "--out", out], check=True)
            failed += report(name, "Rust PJRT client", run_stablehlo.read_array(out, "f32"), tol)
    if not a.no_jax:
        for name, run_dir, tol in runs:
            _, (got,) = run_stablehlo.run(run_dir, a.backend)
            failed += report(name, f"{a.backend} via jax", got, tol)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
