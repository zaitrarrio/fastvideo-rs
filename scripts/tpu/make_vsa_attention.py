#!/usr/bin/env python3
"""Lower the VSA fine-stage Pallas TPU kernel to StableHLO text that the Wan
DiT program splices in (`fastvideo tpu … --vsa-kernel FILE`).

VSA (upstream FastVideo's Video Sparse Attention, fastvideo-cudarc
`rt/vsa.rs`) scores (4, 4, 4) tiles of 64 tokens with their means, keeps the
top-k key tiles per query tile and attends at full resolution only inside
them. The Rust program does the tiling, the coarse stage and the top-k; this
kernel is the fine stage for one head:

  @fv_vsa_fine(sel: tensor<NB*K x i32>, cnt: tensor<NB x i32>,
               q, k, v: tensor<NB*64 x D x bf16>) -> tensor<NB*64 x D x f32>

`q`, `k`, `v` are in tile order (tile `t` at rows `64 t ..`, its `cnt[t]`
real tokens first, padding after: pad rows are masked as keys and their
outputs are ignored), `sel[t * K + j]` the j-th key tile query tile `t`
attends to. `sm_scale = SCALE_DIM ** -0.5` (D may be zero-padded to 128).

The head's whole K and V are copied into VMEM once (2 x NB*64*D bf16: 20 MB
at 480p) and every query tile gathers its K selected tiles from there, so
HBM reads each K / V once per head rather than once per query tile that
selects it (~K times). Scores are computed transposed, `[K*64 keys, 64
queries]`, so the per-key pad mask is a row mask; softmax over all K*64 keys
at once (no online rescaling), P cast to bf16 for P·V, f32 accumulation.
`G` query tiles per grid step amortise the step overhead.

`sel` lives in SMEM (1 MiB per core on v5e / v6e): NB*K*4 bytes must fit,
312 KB at 480p, which is why the program calls the kernel once per head.

`--check` runs the kernel in Pallas interpret mode (any jax backend) against
a numpy transcription of the oracle's fine stage and exits non-zero on a
mismatch. Lower with the jax that matches the libtpu that runs it.

Usage: make_vsa_attention.py --tiles 624 --topk 125 --head-dim 128 \\
           --scale-dim 128 --group 4 --out vsa.mlir
       make_vsa_attention.py --check
"""
import argparse
import functools
import re

TILE = 64


def kernel_fn(nb, topk, d, scale, group, interpret=False):
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if nb % group:
        raise SystemExit(f"--tiles {nb} is not a multiple of --group {group}")
    np_ = nb * TILE
    kk = topk * TILE

    def kernel(sel_ref, cnt_ref, q_ref, k_hbm, v_hbm, o_ref, k_vm, v_vm, kg, vg, bias, sem):
        i = pl.program_id(0)

        @pl.when(i == 0)
        def _():
            ck = pltpu.make_async_copy(k_hbm, k_vm, sem.at[0])
            cv = pltpu.make_async_copy(v_hbm, v_vm, sem.at[1])
            ck.start()
            cv.start()
            ck.wait()
            cv.wait()

        rows = lax.broadcasted_iota(jnp.int32, (TILE, TILE), 0)
        for g in range(group):
            qt = i * group + g

            def gather(j, carry):
                t = sel_ref[qt * topk + j]
                src = pl.multiple_of(t * TILE, TILE)
                dst = pl.multiple_of(j * TILE, TILE)
                kg[pl.ds(dst, TILE), :] = k_vm[pl.ds(src, TILE), :]
                vg[pl.ds(dst, TILE), :] = v_vm[pl.ds(src, TILE), :]
                bias[pl.ds(dst, TILE), :] = jnp.where(rows < cnt_ref[t], 0.0, -1e30).astype(
                    jnp.float32)
                return carry

            lax.fori_loop(0, topk, gather, 0)
            q = q_ref[pl.ds(g * TILE, TILE), :]
            # [K*64 keys, 64 queries]
            s = lax.dot_general(kg[...], q, (((1,), (1,)), ((), ())),
                                preferred_element_type=jnp.float32)
            s = s * scale + bias[...]
            m = jnp.max(s, axis=0, keepdims=True)
            p = jnp.exp(s - m)
            l = jnp.sum(p, axis=0, keepdims=True)
            p = (p * (1.0 / l)).astype(jnp.bfloat16)
            o = lax.dot_general(p, vg[...], (((0,), (0,)), ((), ())),
                                preferred_element_type=jnp.float32)
            o_ref[pl.ds(g * TILE, TILE), :] = o

    spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(nb // group,),
        in_specs=[
            pl.BlockSpec((group * TILE, d), lambda i, sel, cnt: (i, 0)),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec((group * TILE, d), lambda i, sel, cnt: (i, 0)),
        scratch_shapes=[
            pltpu.VMEM((np_, d), jnp.bfloat16),
            pltpu.VMEM((np_, d), jnp.bfloat16),
            pltpu.VMEM((kk, d), jnp.bfloat16),
            pltpu.VMEM((kk, d), jnp.bfloat16),
            pltpu.VMEM((kk, TILE), jnp.float32),
            pltpu.SemaphoreType.DMA((2,)),
        ],
    )
    # K / V resident (2 x NB*64*D bf16) + gathered tiles + scores and P
    # (K*64 x 64 f32, lane-padded) + double-buffered q / out blocks.
    need = 2 * np_ * d * 2 + 2 * kk * d * 2 + 4 * kk * 128 * 4 + 4 * group * TILE * d * 4
    vmem = min(max(32 << 20, int(need * 1.25)), 100 << 20)
    call = pl.pallas_call(
        kernel,
        grid_spec=spec,
        out_shape=jax.ShapeDtypeStruct((np_, d), jnp.float32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=vmem),
        interpret=interpret,
    )
    return call


def lower(nb, topk, d, scale_dim, group):
    import jax
    import jax.numpy as jnp

    call = kernel_fn(nb, topk, d, scale_dim ** -0.5, group)
    t = jax.ShapeDtypeStruct((nb * TILE, d), jnp.bfloat16)
    return jax.jit(call).trace(
        jax.ShapeDtypeStruct((nb * topk,), jnp.int32),
        jax.ShapeDtypeStruct((nb,), jnp.int32), t, t, t,
    ).lower(lowering_platforms=("tpu",)).as_text()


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
        new = "fv_vsa_fine" if n == "main" else f"fv_vsa_{n}"
        body = re.sub(rf"@{re.escape(n)}\b", "@" + new, body)
    body = body.replace("func.func public", "func.func private")
    body = re.sub(r" \{jax\.result_info = \"[^\"]*\"\}", "", body)
    return body


def fine_reference(sel, cnt, q, k, v, topk, scale):
    """numpy transcription of `vsa_attention_host`'s fine stage (f64) on the
    tile-order layout; pad query rows are zero."""
    import numpy as np

    nb = cnt.shape[0]
    q, k, v = (np.asarray(x, np.float64) for x in (q, k, v))
    out = np.zeros_like(q)
    for qt in range(nb):
        keys = np.concatenate([np.arange(t * TILE, t * TILE + cnt[t])
                               for t in sel[qt * topk:(qt + 1) * topk]])
        for r in range(qt * TILE, qt * TILE + cnt[qt]):
            s = (k[keys] @ q[r]) * scale
            e = np.exp(s - s.max())
            out[r] = (e @ v[keys]) / e.sum()
    return out


def check():
    import jax
    import jax.numpy as jnp
    import numpy as np

    rng = np.random.default_rng(0)
    ok = True
    for nb, topk, d, real_d, group in [(8, 2, 128, 12, 2), (12, 5, 128, 128, 4), (6, 6, 128, 64, 1)]:
        cnt = rng.integers(1, TILE + 1, nb).astype(np.int32)
        cnt[0] = TILE
        sel = np.stack([rng.permutation(nb)[:topk] for _ in range(nb)]).astype(np.int32).ravel()
        x = [np.zeros((nb * TILE, d), np.float32) for _ in range(3)]
        for t in range(nb):
            for a in x:
                a[t * TILE:t * TILE + cnt[t], :real_d] = rng.standard_normal((cnt[t], real_d))
        # bf16-representable inputs: the kernel takes bf16
        x = [np.asarray(jnp.asarray(a, jnp.bfloat16).astype(jnp.float32)) for a in x]
        scale = real_d ** -0.5
        call = kernel_fn(nb, topk, d, scale, group, interpret=True)
        got = np.asarray(call(jnp.asarray(sel), jnp.asarray(cnt),
                              *[jnp.asarray(a, jnp.bfloat16) for a in x]))
        want = fine_reference(sel, cnt, *x, topk, scale)
        mask = np.zeros(nb * TILE, bool)
        for t in range(nb):
            mask[t * TILE:t * TILE + cnt[t]] = True
        err = np.linalg.norm(got[mask] - want[mask]) / np.linalg.norm(want[mask])
        good = err < 1e-2
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} vsa fine nb={nb} topk={topk} d={real_d}/{d} "
              f"group={group}: rel_l2={err:.3e}", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tiles", type=int)
    ap.add_argument("--topk", type=int)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--scale-dim", type=int)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true", help="interpret-mode check, then exit")
    a = ap.parse_args()
    if a.check:
        raise SystemExit(0 if check() else 1)
    if None in (a.tiles, a.topk, a.scale_dim, a.out):
        ap.error("--tiles, --topk, --scale-dim and --out are required")
    body = splice(lower(a.tiles, a.topk, a.head_dim, a.scale_dim, a.group))
    with open(a.out, "w") as f:
        f.write(body)
    print(f"wrote {a.out} ({len(body)} bytes, {a.tiles} tiles, top {a.topk}, "
          f"d {a.head_dim}, scale 1/sqrt({a.scale_dim}), group {a.group})")


if __name__ == "__main__":
    main()
