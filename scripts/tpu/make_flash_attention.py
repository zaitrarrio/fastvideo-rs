#!/usr/bin/env python3
"""Lower jax's Pallas TPU flash-attention kernel to StableHLO text that the
Wan DiT program splices in (`fastvideo tpu … --attn-kernel FILE`).

The kernel is `jax.experimental.pallas.ops.tpu.flash_attention` (Mosaic,
serialized into a `tpu_custom_call`), lowered for the TPU platform (no TPU
needed to lower). The output holds private functions only:

  @fv_flash_attn(q, k, v: tensor<H x SEQ x HEAD_DIM x bf16>, seg: tensor<SEQ x i32>)
      -> tensor<H x SEQ x HEAD_DIM x bf16>

with `sm_scale = SCALE_DIM ** -0.5` (the real head width when HEAD_DIM is
padded) and `seg` as both the query and the key segment ids (pad tokens get a
segment of their own). SEQ must be a multiple of --block (512 by default, the
Rust side's FLASH_BLOCK).

Lower with the jax that matches the libtpu that runs it: the Mosaic body is
versioned (the TPU job lowers on the VM with its own jax[tpu]).

Usage: make_flash_attention.py --heads 12 --seq 32768 --head-dim 128 \\
           --scale-dim 128 --out flash.mlir
"""
import argparse
import re


def lower(heads, seq, head_dim, scale_dim, block):
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas.ops.tpu import flash_attention as fa

    if seq % block:
        raise SystemExit(f"--seq {seq} is not a multiple of --block {block}")

    def f(q, k, v, seg):
        ids = fa.SegmentIds(q=seg[None], kv=seg[None])
        sizes = fa.BlockSizes(block_q=block, block_k_major=block, block_k=block, block_b=1)
        return fa.flash_attention(q[None], k[None], v[None], segment_ids=ids,
                                  sm_scale=scale_dim ** -0.5, block_sizes=sizes)[0]

    t = jax.ShapeDtypeStruct((heads, seq, head_dim), jnp.bfloat16)
    s = jax.ShapeDtypeStruct((seq,), jnp.int32)
    return jax.jit(f).trace(t, t, t, s).lower(lowering_platforms=("tpu",)).as_text()


def splice(text):
    """The module's functions, renamed and private, without the wrapper."""
    lines = text.strip().splitlines()
    if not lines[0].startswith("module") or lines[-1].strip() != "}":
        raise SystemExit("unexpected lowering: no module wrapper")
    body = "\n".join(lines[1:-1]) + "\n"
    names = set(re.findall(r"func\.func (?:public|private) @([\w.$]+)\(", body))
    if "main" not in names:
        raise SystemExit("unexpected lowering: no @main")
    for n in sorted(names, key=len, reverse=True):
        new = "fv_flash_attn" if n == "main" else f"fv_flash_{n}"
        body = re.sub(rf"@{re.escape(n)}\b", "@" + new, body)
    body = body.replace("func.func public", "func.func private")
    body = re.sub(r" \{jax\.result_info = \"[^\"]*\"\}", "", body)
    return body


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--heads", type=int, required=True)
    ap.add_argument("--seq", type=int, required=True)
    ap.add_argument("--head-dim", type=int, required=True)
    ap.add_argument("--scale-dim", type=int, required=True)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    body = splice(lower(a.heads, a.seq, a.head_dim, a.scale_dim, a.block))
    with open(a.out, "w") as f:
        f.write(body)
    print(f"wrote {a.out} ({len(body)} bytes, {a.heads}x{a.seq}x{a.head_dim}, "
          f"scale 1/sqrt({a.scale_dim}))")


if __name__ == "__main__":
    main()
