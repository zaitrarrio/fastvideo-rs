"""VSA-H3 segment-plan fixture: FastVideo's own `_h3_segment_tile_geometry` and
`_build_block_mask` (fastvideo/attention/backends/video_sparse_attn_h3.py at
4c41c999), lifted out of the module with `ast` (its imports need a GPU build)
and run on CPU torch.

Usage: python -I scripts/gpu/h3_vsa_regions_fixture.py FastVideo/fastvideo/attention/backends \
    crates/fastvideo-cudarc/tests/fixtures/h3_vsa_regions.json
(torch 2.15.0+cpu wrote the committed file on 2026-12-14.)
"""
import ast, functools, json, math, sys
from dataclasses import dataclass, field
from typing import Any
import torch

src_dir = sys.argv[1]
WANT = {
    "video_sparse_attn.py": {"get_tile_partition_indices", "construct_variable_block_sizes",
                             "get_non_pad_index", "compute_topk"},
    "video_sparse_attn_h3.py": {"_h3_segment_tile_geometry", "_build_block_mask",
                                "_validate_h3_segment_geometry", "_axis_tile_sizes", "_policy_tile_partition",
                                "token_tile_and_valid"},
}
ns: dict[str, Any] = {"torch": torch, "math": math, "functools": functools, "Any": Any,
                      "dataclass": dataclass, "field": field}
for name, wanted in WANT.items():
    tree = ast.parse(open(f"{src_dir}/{name}").read())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            exec(compile(ast.Module([node], []), name, "exec"), ns)
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in ("VSA_TILE_SIZE", "VSA_H3_TILE_SIZE", "_TILE_ELEMS", "_DEFAULT_AXIS_POLICY")
                for t in node.targets):
            exec(compile(ast.Module([node], []), name, "exec"), ns)

# The Rust test's segments: text 70, image 20, ref audio 6, ref video (2,4,10),
# target audio 10, target video (5,4,12); tile 128 = (4,4,8).
segments = (70, 20, 6, (2, 4, 10), 10, (5, 4, 12))
(part, sizes, untile, n_prefix, n_video, spans) = ns["_h3_segment_tile_geometry"](
    segments, torch.device("cpu"), (4, 4, 8))
n = n_prefix + n_video
g = torch.Generator().manual_seed(7)
scores = torch.randn(1, 2, n, n, generator=g)
mask = ns["_build_block_mask"](scores, n_prefix, 0.5, True, spans, (0.9, 0.5))
out = {
    "torch": torch.__version__,
    "tile_partition_indices": part.tolist(),
    "block_sizes": sizes.tolist(),
    "num_prefix_tiles": n_prefix,
    "spans": [list(s) for s in spans],
    "scores": scores.flatten().tolist(),
    "mask": mask.flatten().int().tolist(),
    "topk": [ns["compute_topk"](0.9, 2), ns["compute_topk"](0.5, 4), ns["compute_topk"](1.0 - 0.1, 37)],
}
json.dump(out, open(sys.argv[2], "w"))
print("ok", n_prefix, n_video, spans, sizes.tolist())
