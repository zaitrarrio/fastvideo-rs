#!/usr/bin/env python3
"""Compare two f32 dumps (run_stablehlo format): rel-L2, max |d|, PSNR for [-1, 1].

    python3 scripts/tpu/compare_arrays.py GOT REF [--label TEXT]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_stablehlo as r  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("got")
ap.add_argument("ref")
ap.add_argument("--label", default="")
a = ap.parse_args()
got, ref = r.read_array(a.got, "f32"), r.read_array(a.ref, "f32")
got = got[tuple(slice(0, n) for n in ref.shape)]
d = got.astype(np.float64) - ref
print(f"{a.label}: rel_l2={np.linalg.norm(d) / np.linalg.norm(ref):.3e} max_abs={np.abs(d).max():.3e} "
      f"psnr={10 * np.log10(4 / np.mean(d * d)):.1f} dB", flush=True)
