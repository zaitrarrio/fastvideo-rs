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

With `--vsa`, a second reference (`<work>/vsa/`) adds `to_gate_compress` to
every block and runs self-attention as video sparse attention (a torch
transcription of fastvideo-cudarc's `vsa_attention_host`, upstream's VSA) on
a 5x16x16 latent: an 8x8 patch grid of 5 frames, 8 tiles (half of them
partial), sparsity 0.8, top 2. Cases: f32 and bf16 with the XLA fine stage,
and with `--vsa-kernel` the Pallas one (make_vsa_attention.py --tiles 8
--topk 2 --head-dim 128 --scale-dim 12; TPU only).

With `--dmd`, the device-side DMD sampler (`export-wan-dmd`, f32 weights) is
held to diffusers' model driven through FastWan's DMD loop with the run
directory's own latents, noise and sigmas (dense, and VSA with `--vsa`).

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


TILE = 4


def tile_plan(grid):
    """Token indices of each (4, 4, 4) tile, tiles and tokens row-major."""
    f, h, w = grid
    tiles = []
    for tf in range(0, f, TILE):
        for th in range(0, h, TILE):
            for tw in range(0, w, TILE):
                tiles.append([(a * h + b) * w + c
                              for a in range(tf, min(tf + TILE, f))
                              for b in range(th, min(th + TILE, h))
                              for c in range(tw, min(tw + TILE, w))])
    return tiles


def vsa_reference(q, k, v, gate, grid, sparsity):
    """VSA on `[S, H, D]` q / k / v and `[S, H, D]` gate (f64 inside)."""
    import math

    import torch

    tiles = tile_plan(grid)
    nb = len(tiles)
    topk = min(max(math.ceil((1.0 - sparsity) * nb), 1), nb)
    q, k, v, gate = (x.double() for x in (q, k, v, gate))
    scale = q.shape[-1] ** -0.5
    out = torch.zeros_like(q)
    mean = lambda x: torch.stack([x[t].mean(0) for t in tiles])  # [nb, H, D]
    qc, kc, vc = mean(q), mean(k), mean(v)
    s = torch.einsum("thd,uhd->htu", qc, kc) * scale  # [H, nb, nb]
    coarse = torch.einsum("htu,uhd->thd", s.softmax(-1), vc)
    for hh in range(q.shape[1]):
        for qt in range(nb):
            sc = s[hh, qt].float().tolist()
            picks = sorted(range(nb), key=lambda j: (-sc[j], j))[:topk]
            keys = [i for j in picks for i in tiles[j]]
            for i in tiles[qt]:
                p = (k[keys, hh] @ q[i, hh] * scale).softmax(0)
                out[i, hh] = p @ v[keys, hh] + coarse[qt, hh] * gate[i, hh]
    return out.float()


VSA_GRID = (5, 8, 8)


def install_vsa(model, sparsity=0.8, grid=VSA_GRID):
    """Give every block `to_gate_compress` and VSA self-attention."""
    import torch

    dim = model.blocks[0].attn1.to_q.weight.shape[0]
    for blk in model.blocks:
        blk.to_gate_compress = torch.nn.Linear(dim, dim)
        attn = blk.attn1
        dense = attn.processor
        gate_lin = blk.to_gate_compress

        def proc(attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 rotary_emb=None, _gate=gate_lin):
            # Same projections / norms / RoPE as WanAttnProcessor, then VSA.
            q = attn.norm_q(attn.to_q(hidden_states)).unflatten(2, (attn.heads, -1))
            k = attn.norm_k(attn.to_k(hidden_states)).unflatten(2, (attn.heads, -1))
            v = attn.to_v(hidden_states).unflatten(2, (attn.heads, -1))
            cos, sin = rotary_emb

            def rope(x):
                x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
                c, s_ = cos[..., 0::2], sin[..., 1::2]
                o = torch.empty_like(x)
                o[..., 0::2] = x1 * c - x2 * s_
                o[..., 1::2] = x1 * s_ + x2 * c
                return o

            q, k = rope(q), rope(k)
            g = _gate(hidden_states).unflatten(2, (attn.heads, -1))
            o = vsa_reference(q[0], k[0], v[0], g[0], grid, sparsity)[None]
            return attn.to_out[0](o.flatten(2))

        class Proc:
            # WanAttention calls processor(attn, hidden, encoder, mask, rope).
            def __init__(self, dense, sparse):
                self.dense, self.sparse = dense, sparse

            def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                         attention_mask=None, rotary_emb=None, **kw):
                if encoder_hidden_states is not None:
                    return self.dense(attn, hidden_states, encoder_hidden_states,
                                      attention_mask, rotary_emb, **kw)
                return self.sparse(attn, hidden_states, rotary_emb=rotary_emb)

        attn.set_processor(Proc(dense, proc))


def build_vsa_reference(work, sparsity=0.8):
    import torch
    from diffusers import WanTransformer3DModel

    torch.manual_seed(2)
    model = WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12,
        in_channels=4, out_channels=4, text_dim=16, freq_dim=16, ffn_dim=32,
        num_layers=2, cross_attn_norm=True, qk_norm="rms_norm_across_heads",
        eps=1e-6, rope_max_seq_len=64,
    ).eval()
    dim = 24
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.1 * torch.randn_like(p))
    install_vsa(model, sparsity)
    with torch.no_grad():
        for blk in model.blocks:
            blk.to_gate_compress.weight.copy_(0.3 * torch.randn(dim, dim))
            blk.to_gate_compress.bias.copy_(0.1 * torch.randn(dim))
    vdir = os.path.join(work, "vsa")
    os.makedirs(vdir, exist_ok=True)
    from safetensors.torch import save_file
    tdir = os.path.join(vdir, "transformer")
    model.save_pretrained(tdir, safe_serialization=True)
    # save_pretrained drops modules the config does not know: write them all.
    sd = {k_: t.contiguous() for k_, t in model.state_dict().items()}
    for f in os.listdir(tdir):
        if f.endswith(".safetensors"):
            os.remove(os.path.join(tdir, f))
    save_file(sd, os.path.join(tdir, "diffusion_pytorch_model.safetensors"))

    g = torch.Generator().manual_seed(3)
    latent = torch.randn(1, 4, 5, 16, 16, generator=g)
    text = torch.zeros(1, TEXT_LEN, 16)
    text[:, :TEXT_ROWS] = torch.randn(1, TEXT_ROWS, 16, generator=g)
    t = 522.0
    with torch.no_grad():
        ref = model(latent, torch.tensor([t]), text, return_dict=False)[0]
    write_dump(os.path.join(vdir, "latent"), latent[0].numpy())
    write_dump(os.path.join(vdir, "text"), text[0, :TEXT_ROWS].numpy())
    write_dump(os.path.join(vdir, "ref"), ref[0].numpy())
    with open(os.path.join(vdir, "t.txt"), "w") as f:
        f.write(repr(t))
    return t, ref[0].numpy()


def load_model(tdir, vsa):
    """A saved tiny model back from `tdir` (with VSA when asked)."""
    import torch
    from diffusers import WanTransformer3DModel
    from safetensors.torch import load_file

    model = WanTransformer3DModel.from_pretrained(tdir).eval()
    if vsa:
        install_vsa(model)
        sd = load_file(os.path.join(tdir, "diffusion_pytorch_model.safetensors"))
        with torch.no_grad():
            for i, blk in enumerate(model.blocks):
                blk.to_gate_compress.weight.copy_(sd[f"blocks.{i}.to_gate_compress.weight"])
                blk.to_gate_compress.bias.copy_(sd[f"blocks.{i}.to_gate_compress.bias"])
    return model


def dmd_reference(run_dir, model, text):
    """FastWan's DMD loop around the torch model, from the run directory's
    own latents, noise and sigmas: x0 = x - sigma v, x = (1 - s') x0 + s' noise."""
    import json

    import torch

    meta = json.load(open(os.path.join(run_dir, "args.json")))
    arg = lambda i: torch.from_numpy(np.array(run_stablehlo.read_array(
        os.path.join(run_dir, meta["args"][i]["file"]), "f32")))
    x, noise, sig, sn = arg(0), arg(1), arg(3), arg(4)
    ts = [float(t) for t in open(os.path.join(run_dir, "timesteps.txt")).read().split()]
    tx = torch.zeros(1, TEXT_LEN, text.shape[-1])
    tx[0, :text.shape[0]] = torch.from_numpy(text)
    with torch.no_grad():
        for i, t in enumerate(ts):
            v = model(x[None], torch.tensor([t]), tx, return_dict=False)[0][0]
            x0 = x - sig[i] * v
            x = (1 - sn[i]) * x0 + sn[i] * noise[i]
    return x.numpy()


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
    ap.add_argument("--vsa", action="store_true", help="also the VSA cases")
    ap.add_argument("--dmd", action="store_true",
                    help="also the device-side DMD sampler against a torch DMD loop (f32)")
    ap.add_argument("--vsa-kernel", default=None, help="the Pallas VSA kernel (TPU only)")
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
    suites = [(work, t, ref, cases)]
    if a.vsa or a.vsa_kernel:
        vdir = os.path.join(work, "vsa")
        vt, vref = load_reference(vdir) if a.reuse else build_vsa_reference(work)
        print(f"vsa reference: {list(vref.shape)} |v|={np.linalg.norm(vref):.4f}")
        vsa = ["--vsa-sparsity", "0.8"]
        vcases = [
            ("vsa f32 xla", ["--weights-dtype", "f32", *vsa, "--vsa-chunk", "3"], 1e-5),
            ("vsa f32 xla one chunk", ["--weights-dtype", "f32", *vsa, "--vsa-chunk", "8"], 1e-5),
            ("vsa bf16 xla", ["--weights-dtype", "bf16", *vsa], 2e-2),
        ]
        if a.vsa_kernel:
            vcases.append(("vsa bf16 pallas",
                           ["--weights-dtype", "bf16", *vsa, "--vsa-kernel", a.vsa_kernel], 2e-2))
        suites.append((vdir, vt, vref, vcases))
    failed = 0

    def report(name, how, got, ref, tol):
        err = rel_l2(got, ref)
        ok = err <= tol
        print(f"{'PASS' if ok else 'FAIL'} {name} [{how}]: rel_l2={err:.3e} "
              f"max_abs={np.max(np.abs(got - ref)):.3e} tol={tol:.0e}", flush=True)
        return not ok

    runs = []
    for sdir, st, sref, scases in suites:
        common = [
            "--transformer", sdir, "--latent", os.path.join(sdir, "latent"),
            "--t", str(st), "--text", os.path.join(sdir, "text"),
            "--text-len", str(TEXT_LEN),
        ]
        for name, extra, tol in scases:
            run_dir = os.path.join(work, "run-" + name.replace(" ", "-"))
            subprocess.run([a.bin, "tpu", "export-wan-dit", *common, *extra, "--out", run_dir],
                           check=True, stdout=subprocess.DEVNULL)
            runs.append((name, run_dir, sref, tol))
            if a.plugin:
                out = os.path.join(work, "pjrt-" + name.replace(" ", "-"))
                subprocess.run([a.bin, "tpu", "wan-dit", "--plugin", a.plugin, *common, *extra,
                                "--out", out], check=True)
                failed += report(name, "Rust PJRT client",
                                 run_stablehlo.read_array(out, "f32"), sref, tol)
    if a.dmd and not a.no_jax:
        dmd_suites = [("dmd f32", work, [], False)]
        if a.vsa or a.vsa_kernel:
            dmd_suites.append(("dmd vsa f32", os.path.join(work, "vsa"),
                               ["--vsa-sparsity", "0.8", "--vsa-chunk", "3"], True))
        for name, sdir, extra, vsa in dmd_suites:
            run_dir = os.path.join(work, "run-" + name.replace(" ", "-"))
            subprocess.run([a.bin, "tpu", "export-wan-dmd", "--transformer", sdir,
                            "--latent", os.path.join(sdir, "latent"),
                            "--text", os.path.join(sdir, "text"), "--text-len", str(TEXT_LEN),
                            "--weights-dtype", "f32", *extra, "--seed", "7", "--out", run_dir],
                           check=True, stdout=subprocess.DEVNULL)
            text = run_stablehlo.read_array(os.path.join(sdir, "text"), "f32")
            want = dmd_reference(run_dir, load_model(os.path.join(sdir, "transformer"), vsa), text)
            _, (got,) = run_stablehlo.run(run_dir, a.backend)
            failed += report(name, f"{a.backend} via jax", got, want, 1e-5)
    if not a.no_jax:
        for name, run_dir, sref, tol in runs:
            if "pallas" in name and a.backend != "tpu":
                continue
            _, (got,) = run_stablehlo.run(run_dir, a.backend)
            failed += report(name, f"{a.backend} via jax", got, sref, tol)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
