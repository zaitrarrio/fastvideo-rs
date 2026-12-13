#!/usr/bin/env python3
"""Run an exported StableHLO run directory with jax's XLA client.

A run directory (written by `fastvideo tpu export-wan-dit` / `export-selftest`)
holds `program.mlir`, `compile_options.hex` (the serialized
`xla.CompileOptionsProto` the Rust PJRT client passes to libtpu) and
`args.json` listing every argument as `args/NNNN.{f32,bf16}` + `.shape` (the
repository's dump format). This compiles the program with those exact options
on the chosen jax backend (`cpu` anywhere, `tpu` on a TPU VM), runs it and
writes each output as `<out>/<name>.f32` + `.shape`.

Usage: run_stablehlo.py RUN_DIR [--backend cpu|tpu] [--out DIR]
       run_stablehlo.py --compile-only PROGRAM.mlir [--backend cpu|tpu]

Needs `pip install jax` (CPU) or `jax[tpu]` (TPU VM); tested with jax 0.12.1.
"""
import argparse
import json
import os
import sys

import numpy as np


def read_array(prefix, dtype):
    shape = [int(d) for d in open(prefix + ".shape").read().split()]
    if dtype == "f32":
        return np.fromfile(prefix + ".f32", dtype="<f4").reshape(shape)
    if dtype == "bf16":
        import ml_dtypes

        raw = np.fromfile(prefix + ".bf16", dtype="<u2").reshape(shape)
        return raw.view(ml_dtypes.bfloat16)
    if dtype == "i32":
        return np.fromfile(prefix + ".i32", dtype="<i4").reshape(shape)
    raise ValueError(f"dtype {dtype}")


def write_array(prefix, a):
    a = np.ascontiguousarray(a, dtype="<f4")
    a.tofile(prefix + ".f32")
    with open(prefix + ".shape", "w") as f:
        f.write(" ".join(str(d) for d in a.shape))


def run(run_dir, backend="cpu"):
    import jax
    from jax._src.lib import xla_client as xc

    meta = json.load(open(os.path.join(run_dir, "args.json")))
    text = open(os.path.join(run_dir, meta["program"])).read()
    opts_hex = open(os.path.join(run_dir, "compile_options.hex")).read().strip()
    devices = jax.devices(backend)[:1]
    client = devices[0].client
    opts = xc.CompileOptions.ParseFromString(bytes.fromhex(opts_hex))
    exe = client.compile_and_load(text, xc.DeviceList(tuple(devices)), opts)
    args = [
        jax.device_put(read_array(os.path.join(run_dir, a["file"]), a["dtype"]), devices[0])
        for a in meta["args"]
    ]
    out = exe.execute_sharded(args)
    arrays = [np.asarray(x[0]) for x in out.disassemble_into_single_device_arrays()]
    return meta, arrays


def compile_only(path, backend="cpu"):
    """Compile a program with the single-device options; returns seconds."""
    import time

    import jax
    from jax._src.lib import xla_client as xc

    # fastvideo_tpu::compile_options::single_device()
    opts = xc.CompileOptions.ParseFromString(bytes.fromhex("1a0f08ffffffffffffffffff0120012801"))
    devices = jax.devices(backend)[:1]
    t0 = time.time()
    devices[0].client.compile_and_load(open(path).read(), xc.DeviceList(tuple(devices)), opts)
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--compile-only", action="store_true")
    a = ap.parse_args()
    if a.compile_only:
        print(f"compiled {a.run_dir} on {a.backend} in {compile_only(a.run_dir, a.backend):.1f} s")
        return
    meta, arrays = run(a.run_dir, a.backend)
    out = a.out or os.path.join(a.run_dir, f"out-{a.backend}")
    os.makedirs(out, exist_ok=True)
    for spec, arr in zip(meta["outputs"], arrays):
        write_array(os.path.join(out, spec["name"]), arr)
        print(f"{spec['name']}: {list(arr.shape)} -> {out}")
    if "tol" in meta:  # an op check: compare with its expected output
        want = read_array(os.path.join(a.run_dir, "expected"), "f32")
        err = float(np.max(np.abs(arrays[0].reshape(-1) - want.reshape(-1))))
        ok = err <= meta["tol"]
        print(f"{'PASS' if ok else 'FAIL'} {meta['name']} max_abs={err:.3e} tol={meta['tol']:.1e}")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
