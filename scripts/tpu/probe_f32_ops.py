#!/usr/bin/env python3
"""Measure the TPU's f32 ops against float64, op by op, and refined forms.

    python3 scripts/tpu/probe_f32_ops.py [--backend tpu]

The Wan VAE's f32 decode lands at rel-L2 3.2e-5 from diffusers on a TPU
v5e (1.4e-6 on XLA:CPU), the same through jax and the Rust client, so the
program is right and some op is loose. This prints, per op and form, the
max and mean relative error against float64 numpy on VAE-like inputs, to
choose the forms the TPU programs emit.
"""
import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="tpu")
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    from jax import lax

    dev = jax.devices(a.backend)[0]
    print(f"device {dev.device_kind}", flush=True)
    rng = np.random.default_rng(0)

    def run(f, *xs):
        return np.asarray(jax.jit(f, device=dev)(*[jax.device_put(x, dev) for x in xs]))

    def err(name, got, ref):
        ref = ref.astype(np.float64)
        d = np.abs(got.astype(np.float64) - ref)
        rel = d / np.maximum(np.abs(ref), 1e-30)
        l2 = np.linalg.norm(d) / max(np.linalg.norm(ref), 1e-30)
        print(f"{name:<34} max_rel={rel.max():.3e} mean_rel={rel.mean():.3e} rel_l2={l2:.3e}",
              flush=True)

    # Elementwise, on the ranges the VAE sees.
    x = rng.standard_normal(1 << 20).astype(np.float32) * 4
    s = (rng.random(1 << 20).astype(np.float32) * 1e3 + 1e-3)
    x64, s64 = x.astype(np.float64), s.astype(np.float64)
    sig64 = 1 / (1 + np.exp(-x64))

    err("exp", run(jnp.exp, x), np.exp(x64))
    err("tanh", run(jnp.tanh, x), np.tanh(x64))
    err("rsqrt", run(lax.rsqrt, s), 1 / np.sqrt(s64))
    err("1/sqrt", run(lambda v: 1 / jnp.sqrt(v), s), 1 / np.sqrt(s64))
    err("rsqrt + 1 Newton step",
        run(lambda v: (lambda y: y * (1.5 - 0.5 * v * y * y))(lax.rsqrt(v)), s), 1 / np.sqrt(s64))
    err("divide 1/x", run(lambda v: 1 / v, s), 1 / s64)
    err("logistic", run(lax.logistic, x), sig64)
    err("1/(1+exp(-x))", run(lambda v: 1 / (1 + jnp.exp(-v)), x), sig64)
    err("0.5+0.5*tanh(x/2)", run(lambda v: 0.5 + 0.5 * jnp.tanh(0.5 * v), x), sig64)
    err("silu x*logistic", run(lambda v: v * lax.logistic(v), x), x64 * sig64)
    err("silu x/(1+exp(-x))", run(lambda v: v / (1 + jnp.exp(-v)), x), x64 * sig64)

    # A VAE conv: 3x3x3, 32 -> 32 channels, frame-major [N, C, D, H, W].
    xi = rng.standard_normal((1, 32, 4, 32, 48)).astype(np.float32)
    w = (rng.standard_normal((32, 32, 3, 3, 3)) / np.sqrt(32 * 27)).astype(np.float32)

    def conv(prec):
        return lambda v, k: lax.conv_general_dilated(
            v, k, (1, 1, 1), [(0, 0), (1, 1), (1, 1)],
            dimension_numbers=("NCDHW", "OIDHW", "NCDHW"), precision=prec)

    cpu = jax.devices("cpu")[0]
    with jax.enable_x64(True):
        ref = np.asarray(jax.jit(lambda v, k: lax.conv_general_dilated(
            v, k, (1, 1, 1), [(0, 0), (1, 1), (1, 1)],
            dimension_numbers=("NCDHW", "OIDHW", "NCDHW")), device=cpu)(
                xi.astype(np.float64), w.astype(np.float64)))
    for prec in ("highest", "high", "default"):
        err(f"conv3d precision={prec}", run(conv(prec), xi, w), ref)

    # The same conv as one dot_general over im2col columns.
    def conv_dot(v, k):
        vp = jnp.pad(v, ((0, 0), (0, 0), (0, 0), (1, 1), (1, 1)))
        cols = [vp[:, :, dz:dz + 2, dy:dy + 32, dx:dx + 48]
                for dz in range(3) for dy in range(3) for dx in range(3)]
        c = jnp.stack(cols, 2)  # [1, Cin, 27, 2, 32, 48]
        km = k.reshape(32, 32, 27)
        return jnp.einsum("oik,nikdhw->nodhw", km, c, precision="highest")
    err("conv3d as dot_general highest", run(conv_dot, xi, w), ref)

    a_ = rng.standard_normal((512, 1024)).astype(np.float32)
    b_ = rng.standard_normal((1024, 512)).astype(np.float32)
    err("dot highest", run(lambda p, q: jnp.dot(p, q, precision="highest"), a_, b_),
        a_.astype(np.float64) @ b_.astype(np.float64))


if __name__ == "__main__":
    main()
