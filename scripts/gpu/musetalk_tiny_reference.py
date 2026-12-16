#!/usr/bin/env python3
"""CPU reference fixtures for the MuseTalk port: upstream-shaped classes,
seeded random weights, float32, one run each.

    PYTHONPATH=<MuseTalk checkout @c7513c27> python \
        scripts/gpu/musetalk_tiny_reference.py --out <dir> \
        [--resnet18 <resnet18-5c106cde.pth>]

Writes <dir>/<component>.safetensors (weights, `__in_*` inputs and
`__out_*` outputs), mirroring mmaudio_tiny_reference.py.
`FV_MUSETALK_FIXTURES=<dir> cargo test -p fastvideo-cudarc --release
musetalk::reference_tests -- --ignored` loads them through the
production loaders (worker D's reference_tests.rs; the tiny dims below
mirror fastvideo-models::musetalk::MuseTalkConfig::tiny()).

Components: the diffusers UNet2DConditionModel at toy width (in 8,
cross-attention dim 16, t=0, context [1,50,16] scaled to the toy
window), the diffusers AutoencoderKL encoder+decoder, the transformers
Whisper encoder (all hidden states), upstream PositionalEncoding, and
upstream BiSeNet (needs a resnet18 file for its constructor; randomize
afterwards, so any valid resnet18 checkpoint works). Mel front-end and
blend-mask fixtures are host math and live in the Rust unit tests
against the oracle dump (musetalk_oracle.py --dump), not here.
"""
import argparse
import os

import torch
from safetensors.torch import save_file

SEED = 20261213


def randomize(module, gen, scale=0.2):
    with torch.no_grad():
        for _, p in module.named_parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * scale)
        for _, b in module.named_buffers():
            if b.is_floating_point() and b.numel() > 1:
                b.copy_(torch.randn(b.shape, generator=gen) * scale)


def save(out, name, sd, ins, outs):
    d = {k: v.detach().float().contiguous().clone() for k, v in sd.items()
         if torch.is_tensor(v)}
    for k, v in ins.items():
        d[f"__in_{k}"] = v.detach().float().contiguous().clone()
    for k, v in outs.items():
        d[f"__out_{k}"] = v.detach().float().contiguous().clone()
    save_file(d, os.path.join(out, f"{name}.safetensors"))
    print(name, {k: tuple(v.shape) for k, v in outs.items()})


def unet(out, gen):
    from diffusers import UNet2DConditionModel
    net = UNet2DConditionModel(
        sample_size=16, in_channels=8, out_channels=4,
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        block_out_channels=(32, 64), layers_per_block=1,
        cross_attention_dim=16, attention_head_dim=2,
        norm_num_groups=8, norm_eps=1e-5).eval()
    randomize(net, gen)
    lat = torch.randn(2, 8, 16, 16, generator=gen)
    ctx = torch.randn(2, 10, 16, generator=gen)
    with torch.no_grad():
        pred = net(lat, torch.tensor([0, 0]),
                   encoder_hidden_states=ctx).sample
    save(out, "unet", net.state_dict(), {"latent": lat, "context": ctx},
         {"pred": pred})


def vae(out, gen):
    from diffusers import AutoencoderKL
    net = AutoencoderKL(
        in_channels=3, out_channels=3,
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(16, 32), layers_per_block=1,
        latent_channels=4, norm_num_groups=8, sample_size=32).eval()
    randomize(net, gen)
    img = torch.randn(2, 3, 32, 32, generator=gen)
    with torch.no_grad():
        dist = net.encode(img).latent_dist
        mean, logvar = dist.mean, dist.logvar
        recon = net.decode(mean).sample
    save(out, "vae", net.state_dict(), {"image": img},
         {"mean": mean, "logvar": logvar, "recon": recon})


def whisper(out, gen):
    from transformers import WhisperConfig, WhisperModel
    cfg = WhisperConfig(d_model=16, encoder_layers=2,
                        encoder_attention_heads=2, encoder_ffn_dim=32,
                        decoder_layers=1, decoder_attention_heads=2,
                        decoder_ffn_dim=32, num_mel_bins=80,
                        max_source_positions=1500, vocab_size=100)
    net = WhisperModel(cfg).eval()
    randomize(net.encoder, gen)
    mel = torch.randn(1, 80, 200, generator=gen)
    with torch.no_grad():
        enc = net.encoder(mel, output_hidden_states=True)
    outs = {f"hidden{i}": h for i, h in enumerate(enc.hidden_states)}
    outs["last"] = enc.last_hidden_state
    # Encoder-only keys, exactly as fetch-musetalk.py strips them.
    sd = {k: v for k, v in net.state_dict().items()
          if k.startswith("encoder.")}
    save(out, "whisper", sd, {"mel": mel}, outs)


def pe(out, gen):
    from musetalk.models.unet import PositionalEncoding
    net = PositionalEncoding(d_model=16).eval()
    x = torch.randn(2, 10, 16, generator=gen)
    with torch.no_grad():
        y = net(x)
    save(out, "pe", {}, {"x": x}, {"y": y})


def bisenet(out, gen, resnet18):
    from musetalk.utils.face_parsing.model import BiSeNet
    net = BiSeNet(resnet_path=resnet18, n_classes=19).eval()
    randomize(net, gen, scale=0.05)
    img = torch.randn(1, 3, 64, 64, generator=gen)
    with torch.no_grad():
        logits = net(img)
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    save(out, "bisenet", net.state_dict(), {"image": img},
         {"logits": logits})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--resnet18", default="models/face-parse-bisent/resnet18-5c106cde.pth",
                    help="resnet18 file for BiSeNet's constructor (randomized after)")
    ap.add_argument("--skip-bisenet", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gen = torch.Generator().manual_seed(SEED)
    unet(a.out, gen)
    vae(a.out, gen)
    whisper(a.out, gen)
    pe(a.out, gen)
    if not a.skip_bisenet:
        bisenet(a.out, gen, a.resnet18)


if __name__ == "__main__":
    main()
