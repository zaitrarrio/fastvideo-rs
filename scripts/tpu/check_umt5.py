#!/usr/bin/env python3
"""Hold the TPU UMT5 program to transformers' UMT5EncoderModel.

Builds a small random-weight UMT5EncoderModel (2 layers, 4 heads of 8,
gated-GELU, 32 buckets up to distance 128), saves it as a `text_encoder/`
tree, and runs it in torch (f32) on 150 token ids padded to 160 with the
attention mask, the rows past the prompt then zeroed, as Wan's pipeline does.
160 > 128 reaches every bucket regime, and the padding exercises the key
mask. The Rust CLI exports the same encode as a StableHLO run directory
(`fastvideo tpu export-umt5`: embedding rows gathered on the host, bucket
one-hot, mask) and `run_stablehlo.py` runs it on a jax backend. Cases: f32
weights at HIGHEST precision, bf16 weights.

With `--plugin`, also runs `fastvideo tpu umt5` (the Rust PJRT client) first:
a TPU is held by one process at a time and jax keeps it until exit. With
`--reuse`, an earlier `--work` directory's reference is read back (no torch).

Usage:
  check_umt5.py --bin target/release/fastvideo [--backend cpu|tpu]
                [--plugin /path/libtpu.so] [--work DIR] [--reuse] [--no-jax]

Needs torch (CPU), transformers (5.x), safetensors, jax, ml_dtypes.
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

SEQ = 160
LEN = 150
VOCAB = 300


def build_reference(work):
    import torch
    from transformers import UMT5Config, UMT5EncoderModel

    torch.manual_seed(0)
    cfg = UMT5Config(
        vocab_size=VOCAB,
        d_model=32,
        d_kv=8,
        d_ff=48,
        num_layers=2,
        num_heads=4,
        relative_attention_num_buckets=32,
        relative_attention_max_distance=128,
        feed_forward_proj="gated-gelu",
        layer_norm_epsilon=1e-6,
        dropout_rate=0.0,
    )
    model = UMT5EncoderModel(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "layer_norm" in name:
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            elif "relative_attention_bias" in name:
                p.copy_(torch.randn_like(p))
    te = os.path.join(work, "text_encoder")
    model.save_pretrained(te, safe_serialization=True)
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(1, VOCAB, (LEN,), generator=g)
    padded = torch.zeros(1, SEQ, dtype=torch.long)
    padded[0, :LEN] = ids
    mask = torch.zeros(1, SEQ, dtype=torch.long)
    mask[0, :LEN] = 1
    with torch.no_grad():
        ref = model(input_ids=padded, attention_mask=mask).last_hidden_state[0].numpy().copy()
        unpadded = model(input_ids=ids[None]).last_hidden_state[0].numpy()
    ref[LEN:] = 0.0
    # The CUDA path encodes the unpadded ids: the prompt rows must agree.
    gap = np.abs(ref[:LEN] - unpadded).max()
    print(f"padded+mask vs unpadded (torch): max_abs={gap:.2e}")
    with open(os.path.join(work, "ids.txt"), "w") as f:
        f.write(" ".join(str(int(i)) for i in ids))
    run_stablehlo.write_array(os.path.join(work, "ref"), ref)
    return ref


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
    a = ap.parse_args()
    if a.reuse and not a.work:
        ap.error("--reuse needs --work")
    work = a.work or tempfile.mkdtemp(prefix="fv-tpu-umt5-")
    if a.reuse:
        ref = run_stablehlo.read_array(os.path.join(work, "ref"), "f32")
    else:
        ref = build_reference(work)
    print(f"reference: {list(ref.shape)} |h|={np.linalg.norm(ref):.4f} ({work})", flush=True)
    cases = [
        ("f32", ["--weights-dtype", "f32"], 1e-5),
        ("bf16 weights", ["--weights-dtype", "bf16"], 2e-2),
    ]
    common = [
        "--text-encoder", os.path.join(work, "text_encoder"),
        "--ids", os.path.join(work, "ids.txt"), "--seq", str(SEQ),
    ]
    failed = 0

    def report(name, how, got, want, tol):
        err = rel_l2(got, want)
        ok = err <= tol
        print(f"{'PASS' if ok else 'FAIL'} {name} [{how}]: rel_l2={err:.3e} "
              f"max_abs={np.max(np.abs(got - want)):.3e} tol={tol:.0e}", flush=True)
        return not ok

    runs = []
    for name, extra, tol in cases:
        run_dir = os.path.join(work, "run-" + name.replace(" ", "-"))
        subprocess.run([a.bin, "tpu", "export-umt5", *common, *extra, "--out", run_dir],
                       check=True, stdout=subprocess.DEVNULL)
        runs.append((name, run_dir, tol))
        if a.plugin:
            out = os.path.join(work, "pjrt-" + name.replace(" ", "-"))
            subprocess.run([a.bin, "tpu", "umt5", "--plugin", a.plugin, *common, *extra,
                            "--out", out], check=True)
            got = run_stablehlo.read_array(out, "f32")
            failed += report(name, "Rust PJRT client", got, ref[:LEN], tol)
    if not a.no_jax:
        for name, run_dir, tol in runs:
            _, (got,) = run_stablehlo.run(run_dir, a.backend)
            got = got.copy()
            got[LEN:] = 0.0  # Umt5Tpu::encode's zero_tail
            failed += report(name, f"{a.backend} via jax", got, ref, tol)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
