"""Reference fixture for H3's Qwen3-VL image / video path, from transformers.

Writes `crates/fastvideo-cudarc/src/h3/fixtures/vision_golden.st`: a tiny
random-weight `Qwen3VLVisionModel` (checkpoint key names), one 16x24 image and
one 4-frame 8x16 clip through the released processors' settings
(`MiniMaxAI/MiniMax-H3` `processor/preprocessor_config.json`: mean and std
0.5), the tower's outputs for both, and the 3-axis M-RoPE positions of a
prompt that holds one image and that clip, a timestamp before every block.

Written with torch 2.16.0+cpu and transformers 5.23.0. Regenerate only when a
reference library changes:

    python scripts/ref/h3_vision_reference.py
"""

import pathlib

import torch
from safetensors.torch import save_file
from transformers import Qwen2VLImageProcessor, Qwen3VLConfig, Qwen3VLForConditionalGeneration
from transformers import Qwen3VLVideoProcessor

OUT = pathlib.Path(__file__).resolve().parents[2] / "crates/fastvideo-cudarc/src/h3/fixtures/vision_golden.st"
START, END, IMAGE, VIDEO = 60, 61, 62, 63

torch.manual_seed(0)
config = Qwen3VLConfig(
    text_config=dict(
        vocab_size=64, hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8,
        rope_scaling={"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default"},
    ),
    vision_config=dict(
        depth=3, hidden_size=32, intermediate_size=64, num_heads=4, patch_size=4, spatial_merge_size=2,
        temporal_patch_size=2, out_hidden_size=16, num_position_embeddings=16,
        deepstack_visual_indexes=[0, 1, 2], in_channels=3,
    ),
    image_token_id=IMAGE, video_token_id=VIDEO, vision_start_token_id=START, vision_end_token_id=END,
)
model = Qwen3VLForConditionalGeneration(config).eval().float()
with torch.no_grad():
    for p in model.model.visual.parameters():
        p.add_(torch.randn_like(p) * 0.1)

kw = dict(patch_size=4, merge_size=2, temporal_patch_size=2, image_mean=[0.5] * 3, image_std=[0.5] * 3,
          size={"shortest_edge": 64, "longest_edge": 65536})
image = torch.randint(0, 256, (3, 16, 24), dtype=torch.uint8)
clip = torch.randint(0, 256, (4, 3, 8, 16), dtype=torch.uint8)
im = Qwen2VLImageProcessor(**kw)(images=[image], return_tensors="pt")
vid = Qwen3VLVideoProcessor(**kw)(videos=[clip], do_sample_frames=False, return_tensors="pt")
assert im["image_grid_thw"].tolist() == [[1, 4, 6]]
assert vid["video_grid_thw"].tolist() == [[2, 2, 4]]

ids = [1, START] + [IMAGE] * 6 + [END, 2, 3, START] + [VIDEO] * 2 + [END, 4, START] + [VIDEO] * 2 + [END, 5, 6]
ids = torch.tensor([ids])
kinds = (ids == IMAGE).long() + 2 * (ids == VIDEO).long()
tensors = {}
with torch.no_grad():
    for name, px, grid in (("image", im["pixel_values"], im["image_grid_thw"]),
                           ("video", vid["pixel_values_videos"], vid["video_grid_thw"])):
        out = model.model.visual(px, grid_thw=grid)
        tensors[f"test.{name}.pixels"] = px
        tensors[f"test.{name}.merged"] = out.pooler_output
        for i, d in enumerate(out.deepstack_features):
            tensors[f"test.{name}.deepstack{i}"] = d
    positions, _ = model.model.get_rope_index(
        input_ids=ids, mm_token_type_ids=kinds,
        image_grid_thw=im["image_grid_thw"], video_grid_thw=vid["video_grid_thw"])
tensors["test.image.rgb"] = image.permute(1, 2, 0)
tensors["test.video.rgb"] = clip.permute(0, 2, 3, 1)
tensors["test.ids"] = ids[0]
tensors["test.mrope"] = positions[:, 0].T
tensors |= {k: v for k, v in model.state_dict().items() if k.startswith("model.visual.")}
OUT.parent.mkdir(exist_ok=True)
save_file({k: v.detach().float().contiguous().clone() for k, v in tensors.items()}, OUT)
print(OUT, OUT.stat().st_size, positions[:, 0].T.tolist())
