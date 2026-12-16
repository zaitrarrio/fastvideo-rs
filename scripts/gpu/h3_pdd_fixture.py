"""PDD sampling-plan fixture: FastVideo fastvideo/layers/pdd.py (4c41c999) on CPU torch.

Usage: python -I scripts/gpu/h3_pdd_fixture.py FastVideo/fastvideo/layers/pdd.py \
    crates/fastvideo-models/tests/fixtures/h3_pdd_plan.json
(torch 2.15.0+cpu wrote the committed file on 2026-12-14.)
"""
import sys, types, json, importlib.util
import torch
# Stub the fastvideo imports pdd.py names; the sampling-plan math does not use them.
for name in ["fastvideo", "fastvideo.layers", "fastvideo.layers.linear",
             "fastvideo.layers.quantization", "fastvideo.layers.quantization.base_config", "fastvideo.logger"]:
    sys.modules[name] = types.ModuleType(name)
class RL(torch.nn.Module): pass
sys.modules["fastvideo.layers.linear"].ReplicatedLinear = RL
sys.modules["fastvideo.layers.linear"].UnquantizedLinearMethod = object
sys.modules["fastvideo.layers.quantization.base_config"].QuantizationConfig = object
import logging
sys.modules["fastvideo.logger"].init_logger = logging.getLogger
spec = importlib.util.spec_from_file_location("pdd", sys.argv[1])
pdd = importlib.util.module_from_spec(spec); sys.modules["pdd"] = pdd; spec.loader.exec_module(pdd)

idx = list(range(0, 33, 4))
plan = pdd.build_pdd_sampling_plan(idx, {"video": pdd.PDDModalitySchedule(12.0), "audio": pdd.PDDModalitySchedule(3.0)})
out = {"torch": torch.__version__, "indices": idx}
import struct
f64b = lambda t: [struct.unpack("<Q", struct.pack("<d", float(x)))[0] for x in t.tolist()]
f32b = lambda t: [struct.unpack("<I", struct.pack("<f", float(x)))[0] for x in t.to(torch.float32).tolist()]
for m in ["video", "audio"]:
    w = plan.integration_weights[m]
    out[m] = {
        "node_sigmas_f32": f32b(plan.node_sigmas[m].to(torch.float32)),
        "weights_f64": [str(x) for x in f64b(w)],
        "fused": [],
    }
    for s in range(plan.num_steps):
        a, b = plan.block(s)
        bw = w[a:b]; n = (bw / bw.sum()).to(torch.float32)
        out[m]["fused"].append(f32b(n))
# A fused head on a tiny widened weight [4 heads * 3 rows, 2 cols], values k/7 in bf16.
g = torch.arange(32 * 3 * 2, dtype=torch.float32).reshape(32 * 3, 2).sin().to(torch.bfloat16)
w = plan.integration_weights["video"]; a, b = plan.block(1)
bw = w[a:b]; n = (bw / bw.sum()).to(torch.float32)
heads = g.unflatten(0, (32, -1))[a:b].to(torch.float32)
fused = torch.einsum("n,n...->...", n, heads)
out["head"] = {"step": 1, "rows": 3, "cols": 2, "input_f32": f32b(g.float().flatten()), "fused_f32": f32b(fused.flatten())}
json.dump(out, open(sys.argv[2], "w"), indent=1)
print("ok", out["video"]["node_sigmas_f32"][:2])
