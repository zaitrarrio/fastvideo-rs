#!/usr/bin/env python3
"""Kandinsky 6 Lite pi-Flow oracle: Diffusers reference vs this port.

Plan, thresholds and the failure decision tree live in
docs/ports/kandinsky6-oracle.md. Two subcommands:

  upstream  Run Kandinsky6TI2VAPipeline (Diffusers 0.43.0) at the
            verify geometry (480x864, 121f, 10 pi-Flow steps,
            guidance exactly 1.0), injecting the initial latents /
            reference tail from an ours dump directory
            (FASTVIDEO_DUMP_DIR format: <name>.f32 + <name>.shape)
            so both sides denoise from identical inputs — same
            prompt/seed alone does NOT give identical latents
            (torch Philox vs Rust StdRng). Captures, in the same
            dump format: text conditioning, step-0 velocities,
            final latents; decodes frames + audio; and, when
            --ours-dir is given, also decodes OURS' final latents
            with the upstream VAE/audio stack (isolates decode:
            VAE decode context, audio gain) into
            frames-upstream-decode/ + audio-upstream-decode.wav.

  compare   Tensor + frame + audio metrics between an ours dump dir
            (with frame_*.png / audio.wav beside it) and an upstream
            output dir. Writes oracle-compare.json; exit 1 if any
            gated metric fails.

License: the bundled audio_vae/vocoder provenance is unresolved and
treated as CC BY-NC 4.0 — research/eval only, no commercial claim
(docs/ports/kandinsky6-integration.md).
"""

import argparse
import json
import math
import os
import sys
import time
import wave

import numpy as np

# Same prompts/seed as scripts/gpu/kandinsky6-verify.sh.
T2VA_PROMPT = (
    "cinematic shot: a giant stone samurai on a stormy cliff above a neon city opens glowing "
    "golden eyes and raises a katana. Blue lightning strikes the blade, creating a massive "
    "shockwave through the clouds. The camera rapidly pulls back from a low angle. "
    "Photorealistic, epic scale, dark blue and gold lighting, rain, sparks, volumetric "
    "lightning, blockbuster quality. Audio: heavy rain, deep thunder, metallic sword hum, "
    "rising brass and choir, electrical crackle, perfectly synchronized lightning impact, "
    "sub-bass shockwave. No dialogue, text, or logos."
)
I2VA_PROMPT = (
    "cinematic shot: a red dragon wakes on a mound of gold coins in a sunlit cave, slowly "
    "unfolds its wings and lowers its head toward the glowing stream below. Coins slide and "
    "clink down the pile as the dragon shifts its weight. The camera slowly pushes in toward "
    "the dragon's eyes. Photorealistic, fantasy, warm golden light, drifting dust motes, lush "
    "cave flowers. Audio: deep rumbling breath, leathery wing flaps, clinking coins, trickling "
    "water, distant echoing roar. No dialogue, text, or logos."
)

HEIGHT, WIDTH, FRAMES, STEPS, GUIDANCE, FPS = 480, 864, 121, 10, 1.0, 24


# ---- dump format (rt::dump / rt::inject): <name>.f32 + <name>.shape ----

def write_dump(directory, name, array):
    os.makedirs(directory, exist_ok=True)
    arr = np.asarray(array, dtype="<f4")
    arr.tofile(os.path.join(directory, name + ".f32"))
    with open(os.path.join(directory, name + ".shape"), "w") as f:
        f.write(" ".join(str(d) for d in arr.shape))


def read_dump(directory, name):
    shape_path = os.path.join(directory, name + ".shape")
    if not os.path.exists(shape_path):
        return None
    shape = [int(s) for s in open(shape_path).read().split()]
    data = np.fromfile(os.path.join(directory, name + ".f32"), dtype="<f4")
    if data.size != int(np.prod(shape)):
        raise ValueError(f"{name}: {data.size} values for shape {shape}")
    return data.reshape(shape)


def write_wav(path, samples, sample_rate=44100):
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).round().astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())


def read_wav(path):
    with wave.open(path, "rb") as w:
        rate, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
        raw = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float64) / 32767.0
    return raw.reshape(-1, ch).mean(axis=1), rate


def save_frames(frames_u8, directory):
    """frames_u8: [T,H,W,3] uint8 -> frame_%05d.png (ours' layout)."""
    from PIL import Image

    os.makedirs(directory, exist_ok=True)
    for i, frame in enumerate(frames_u8):
        Image.fromarray(frame).save(os.path.join(directory, f"frame_{i:05d}.png"))


def load_frames(directory):
    from PIL import Image

    names = sorted(n for n in os.listdir(directory) if n.startswith("frame_") and n.endswith(".png"))
    if not names:
        return None
    return np.stack([np.asarray(Image.open(os.path.join(directory, n))) for n in names])


# ---- upstream -----------------------------------------------------------

def cmd_upstream(args):
    import torch
    from diffusers import Kandinsky6TI2VAPipeline

    prompt = I2VA_PROMPT if args.image else T2VA_PROMPT
    if args.prompt:
        prompt = args.prompt
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    pipe = Kandinsky6TI2VAPipeline.from_pretrained(args.weights, torch_dtype=torch.bfloat16)
    pipe.to("cuda")
    load_s = time.time() - t0
    print(f"diffusers load {load_s:.1f}s scheduler={type(pipe.scheduler).__name__} "
          f"config={dict(pipe.scheduler.config)}", flush=True)
    assert type(pipe.scheduler).__name__ == "PiflowScheduler", "distilled checkpoint must ship PiflowScheduler"

    # Inject ours' initial latents. Pipeline `latents` is [B,C,T,H,W],
    # `audio_latents` is [B,C,L]; ours dumps channel-last [T,H,W,C] /
    # [L,C] with the I2VA tail already appended to the video sample.
    latents = audio_latents = None
    tail = None
    if args.inject_dir:
        video_in = read_dump(args.inject_dir, "k6_video_step00_in")  # [T(+1),lh,lw,16]
        audio_in = read_dump(args.inject_dir, "k6_audio_step00_in")  # [L,40]
        if video_in is None or audio_in is None:
            sys.exit(f"--inject-dir {args.inject_dir} lacks k6_*_step00_in dumps")
        main = video_in[:-1] if args.image else video_in
        latents = torch.from_numpy(np.ascontiguousarray(main.transpose(3, 0, 1, 2)[None])).to(
            "cuda", torch.bfloat16)
        audio_latents = torch.from_numpy(
            np.ascontiguousarray(audio_in.T[None])).to("cuda", torch.bfloat16)
        if args.image:
            tail_np = read_dump(args.inject_dir, "k6_reference_tail")  # [lh,lw,16]
            if tail_np is None:
                sys.exit("--image with --inject-dir needs k6_reference_tail dump")
            tail = torch.from_numpy(tail_np[None]).to("cuda", torch.bfloat16)
            # The public API cannot inject the tail; encode_image is
            # the single seam that produces it.
            pipe.encode_image = lambda *a, **k: tail
        print(f"injected latents video {tuple(latents.shape)} audio {tuple(audio_latents.shape)}"
              f" tail={tail is not None}", flush=True)

    # Capture conditioning + first-step velocity at the transformer seam.
    captured = {}
    orig_forward = pipe.transformer.forward

    def capturing_forward(*a, **k):
        out = orig_forward(*a, **k)
        if "step00" not in captured:
            captured["step00"] = True
            write_dump(args.out, "k6_text_hidden",
                       k["encoder_hidden_states"].float().cpu().numpy())
            write_dump(args.out, "k6_pooled", k["pooled_projections"].float().cpu().numpy())
            mask = k.get("encoder_attention_mask")
            if mask is not None:
                captured["text_valid"] = int(mask[0].sum().item())
            video_pred, audio_pred = out[0], out[1]
            write_dump(args.out, "k6_video_step00_velocity",
                       video_pred.float().cpu().numpy()[0])   # [T(+1),lh,lw,160]
            write_dump(args.out, "k6_audio_step00_velocity",
                       audio_pred.float().cpu().numpy()[0])   # [L,400]
            write_dump(args.out, "k6_video_step00_in",
                       k["hidden_states"].float().cpu().numpy()[0, ..., :16])
            write_dump(args.out, "k6_audio_step00_in",
                       k["audio_hidden_states"].float().cpu().numpy()[0])
            print(f"step0 captured t={k['timestep']} text_valid={captured.get('text_valid')}",
                  flush=True)
        return out

    pipe.transformer.forward = capturing_forward

    image = None
    if args.image:
        from PIL import Image

        image = Image.open(args.image).convert("RGB")
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    t0 = time.time()
    result = pipe(
        prompt=prompt, image=image, height=HEIGHT, width=WIDTH, num_frames=FRAMES,
        frame_rate=FPS, num_inference_steps=STEPS, guidance_scale=GUIDANCE,
        generator=gen, latents=latents, audio_latents=audio_latents,
        output_type="latent",
    )
    gen_s = time.time() - t0
    pipe.transformer.forward = orig_forward

    # Phase boundary: the denoise modules are dead weight during decode.
    # On a 48 GiB card the resident bf16 pipeline (~35 GiB allocated)
    # plus the tiled VAE decode OOMs (2026-12-19 A40 oracle run);
    # offload everything decode does not need. Numerics unchanged.
    for name in ("transformer", "text_encoder", "text_encoder_2"):
        module = getattr(pipe, name, None)
        if module is not None:
            module.to("cpu")
    torch.cuda.empty_cache()

    # output_type="latent": video [B,C,T,H,W], audio [B,C,L] (scaled).
    video_lat = result.frames
    audio_lat = result.audio
    write_dump(args.out, "k6_video_final",
               video_lat.float().cpu().numpy()[0].transpose(1, 2, 3, 0))  # [T,lh,lw,16]
    write_dump(args.out, "k6_audio_final",
               audio_lat.float().cpu().numpy()[0].T)                       # [L,40]

    def decode_video(lat_bcthw):
        with torch.no_grad():
            video = pipe.vae.decode(
                lat_bcthw.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor,
                return_dict=False)[0]
        frames = ((video.float() / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8)
        return frames[0].permute(1, 2, 3, 0).cpu().numpy()  # [T,H,W,3]

    def decode_audio(lat_bcl):
        with torch.no_grad():
            mel = pipe.audio_vae.decode(
                lat_bcl.to(pipe.audio_vae.dtype) / pipe.audio_vae.config.scaling_factor,
                return_dict=False)[0]
            wave_t = pipe.vocoder(mel.to(pipe.vocoder.dtype), return_dict=False)[0][:, 0]
        return wave_t.float().cpu().numpy()[0], mel.float().cpu().numpy()

    save_frames(decode_video(video_lat), os.path.join(args.out, "frames"))
    wave_np, mel = decode_audio(audio_lat)
    write_wav(os.path.join(args.out, "audio.wav"), wave_np, pipe.audio_sample_rate)
    write_dump(args.out, "k6_mel", mel[0])

    # Reference-tail arm: upstream posterior mean vs ours' sampled tail
    # quantifies the encode-sample noise in the I2VA conditioning.
    if args.image:
        with torch.no_grad():
            proc = pipe.video_processor.preprocess(image, height=HEIGHT, width=WIDTH,
                                                   resize_mode="crop")
            enc = pipe.vae.encode(proc.to("cuda", pipe.vae.dtype).unsqueeze(2))
            mean_tail = (enc.latent_dist.mean * pipe.vae.config.scaling_factor)
            write_dump(args.out, "k6_reference_tail_mean",
                       mean_tail.float().cpu().numpy()[0, :, 0].transpose(1, 2, 0))
            write_dump(args.out, "k6_reference_tail_std",
                       (enc.latent_dist.std * pipe.vae.config.scaling_factor)
                       .float().cpu().numpy()[0, :, 0].transpose(1, 2, 0))

    # Decode-isolation arm: upstream decode of OURS' final latents.
    if args.ours_dir:
        ours_video = read_dump(args.ours_dir, "k6_video_final")
        ours_audio = read_dump(args.ours_dir, "k6_audio_final")
        if ours_video is not None:
            lat = torch.from_numpy(
                np.ascontiguousarray(ours_video.transpose(3, 0, 1, 2)[None])).to(
                "cuda", torch.bfloat16)
            save_frames(decode_video(lat), os.path.join(args.out, "frames-upstream-decode"))
        if ours_audio is not None:
            lat = torch.from_numpy(np.ascontiguousarray(ours_audio.T[None])).to(
                "cuda", torch.bfloat16)
            wave_np, mel = decode_audio(lat)
            write_wav(os.path.join(args.out, "audio-upstream-decode.wav"),
                      wave_np, pipe.audio_sample_rate)
            write_dump(args.out, "k6_mel_from_ours_latent", mel[0])

    meta = {
        "load_s": load_s, "generate_s": gen_s,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "seed": args.seed, "steps": STEPS, "guidance": GUIDANCE,
        "height": HEIGHT, "width": WIDTH, "frames": FRAMES,
        "image": bool(args.image), "injected": bool(args.inject_dir),
        "text_valid": captured.get("text_valid"),
        "audio_sample_rate": pipe.audio_sample_rate,
        "scheduler": {k: v for k, v in dict(pipe.scheduler.config).items()
                      if isinstance(v, (int, float, str, bool))},
    }
    json.dump(meta, open(os.path.join(args.out, "oracle-upstream.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))


# ---- compare ------------------------------------------------------------

def tensor_metrics(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        return {"shape_mismatch": [list(a.shape), list(b.shape)]}
    diff = a - b
    denom = np.linalg.norm(b)
    cos = float(a @ b / (np.linalg.norm(a) * denom)) if denom and np.linalg.norm(a) else float("nan")
    return {
        "rel_l2": float(np.linalg.norm(diff) / denom) if denom else float("nan"),
        "cos": cos,
        "mae": float(np.abs(diff).mean()),
        "max_abs": float(np.abs(diff).max()),
        "ours_std": float(a.std()), "upstream_std": float(b.std()),
        "ours_mean": float(a.mean()), "upstream_mean": float(b.mean()),
    }


def sharpness(frames):
    """Mean Laplacian variance per frame (higher = sharper)."""
    gray = frames.astype(np.float64).mean(axis=3)
    lap = (-4 * gray[:, 1:-1, 1:-1] + gray[:, :-2, 1:-1] + gray[:, 2:, 1:-1]
           + gray[:, 1:-1, :-2] + gray[:, 1:-1, 2:])
    return lap.reshape(len(frames), -1).var(axis=1)


def frame_metrics(ours, upstream):
    n = min(len(ours), len(upstream))
    ours, upstream = ours[:n].astype(np.float64), upstream[:n].astype(np.float64)
    mse = ((ours - upstream) ** 2).reshape(n, -1).mean(axis=1)
    psnr = 10 * np.log10(255.0**2 / np.maximum(mse, 1e-12))
    sharp_o, sharp_u = sharpness(ours), sharpness(upstream)
    # Temporal seam checks: per-frame mean luma steps at decode
    # boundaries. Streaming chunk=2 arm: 8 pixel frames per chunk,
    # first chunk frame 0 alone, boundaries at 1, 9, 17, .... Tiled
    # default (and upstream): appends of 13 then 12, boundaries at
    # 13, 25, 37, ... with blend_t over the 4 frames after each.
    luma = ours.mean(axis=(1, 2, 3))
    steps = np.abs(np.diff(luma))
    boundary = [i for i in range(1, n) if (i - 1) % 8 == 0]
    interior = [i for i in range(1, n) if (i - 1) % 8 != 0]
    tile_boundary = [i for i in range(13, n) if (i - 13) % 12 == 0]
    tile_interior = [i for i in range(1, n) if i not in tile_boundary]
    return {
        "frames": n,
        "psnr_db_mean": float(psnr.mean()), "psnr_db_min": float(psnr.min()),
        "psnr_db_first": float(psnr[0]), "psnr_db_mid": float(psnr[n // 2]),
        "psnr_db_last": float(psnr[-1]),
        "mae": float(np.abs(ours - upstream).mean()),
        "sharpness_ours": float(sharp_o.mean()),
        "sharpness_upstream": float(sharp_u.mean()),
        "sharpness_ratio": float(sharp_o.mean() / sharp_u.mean()) if sharp_u.mean() else float("nan"),
        "luma_step_boundary_mean": float(steps[[i - 1 for i in boundary]].mean()) if boundary else None,
        "luma_step_interior_mean": float(steps[[i - 1 for i in interior]].mean()) if interior else None,
        "luma_step_tile_boundary_mean": float(steps[[i - 1 for i in tile_boundary]].mean()) if tile_boundary else None,
        "luma_step_tile_interior_mean": float(steps[[i - 1 for i in tile_interior]].mean()) if tile_interior else None,
    }


def audio_metrics(ours_path, upstream_path):
    ours, rate_o = read_wav(ours_path)
    upstream, rate_u = read_wav(upstream_path)
    n = min(len(ours), len(upstream))
    ours, upstream = ours[:n], upstream[:n]

    def stats(x):
        rms = float(np.sqrt((x**2).mean())) if len(x) else 0.0
        return {"rms": rms, "rms_db": 20 * math.log10(rms) if rms else -999.0,
                "peak": float(np.abs(x).max()) if len(x) else 0.0,
                "mean": float(x.mean()) if len(x) else 0.0}

    corr = float(np.corrcoef(ours, upstream)[0, 1]) if n > 1 and ours.std() and upstream.std() else float("nan")
    return {"sample_rate": [rate_o, rate_u], "samples": n, "corr": corr,
            "ours": stats(ours), "upstream": stats(upstream),
            "rms_ratio": stats(ours)["rms"] / stats(upstream)["rms"] if stats(upstream)["rms"] else float("nan")}


# Gates: bf16 upstream vs f32 ours. Velocity is the tightest (one
# forward); pi-Flow integration amplifies, so final latent is looser;
# frames add VAE decode (tile-matched context) on top.
GATES = {
    "k6_text_hidden": {"rel_l2": 0.05, "cos": 0.995},
    "k6_pooled": {"rel_l2": 0.02, "cos": 0.999},
    "k6_video_step00_velocity": {"rel_l2": 0.03, "cos": 0.998},
    "k6_audio_step00_velocity": {"rel_l2": 0.03, "cos": 0.998},
    "k6_video_final": {"rel_l2": 0.10, "cos": 0.99},
    "k6_audio_final": {"rel_l2": 0.10, "cos": 0.99},
}


def cmd_compare(args):
    report = {"ours": args.ours_dir, "upstream": args.upstream_dir, "tensors": {}, "gates": {}}
    failures = []
    for name, gate in GATES.items():
        ours = read_dump(args.ours_dir, name)
        upstream = read_dump(args.upstream_dir, name)
        if ours is None or upstream is None:
            report["tensors"][name] = {"missing": [ours is None, upstream is None]}
            failures.append(f"{name}: missing dump")
            continue
        if name == "k6_text_hidden":
            # Compare only the valid (non-padding) prefix when known.
            meta_path = os.path.join(args.upstream_dir, "oracle-upstream.json")
            valid = None
            if os.path.exists(meta_path):
                valid = json.load(open(meta_path)).get("text_valid")
            if valid:
                ours, upstream = ours[:, :valid], upstream[:, :valid]
        m = tensor_metrics(ours, upstream)
        report["tensors"][name] = m
        ok = ("rel_l2" in m and m["rel_l2"] <= gate["rel_l2"] and m["cos"] >= gate["cos"])
        report["gates"][name] = {"pass": bool(ok), **gate}
        if not ok:
            failures.append(f"{name}: rel_l2={m.get('rel_l2')} cos={m.get('cos')} gate={gate}")

    # Reference tail vs upstream posterior mean (informational: ours
    # is a posterior sample, so rel_l2 ~ std/mean scale is expected).
    tail = read_dump(args.ours_dir, "k6_reference_tail")
    tail_mean = read_dump(args.upstream_dir, "k6_reference_tail_mean")
    if tail is not None and tail_mean is not None:
        report["reference_tail_vs_upstream_mean"] = tensor_metrics(tail, tail_mean)

    ours_frames = load_frames(args.ours_frames or args.ours_dir)
    upstream_frames = load_frames(os.path.join(args.upstream_dir, "frames"))
    if ours_frames is not None and upstream_frames is not None:
        report["frames"] = frame_metrics(ours_frames, upstream_frames)
        if report["frames"]["psnr_db_mean"] < 20.0:
            failures.append(f"frames psnr {report['frames']['psnr_db_mean']:.1f} < 20 dB")
    decode_frames = load_frames(os.path.join(args.upstream_dir, "frames-upstream-decode"))
    if ours_frames is not None and decode_frames is not None:
        # Same latent, upstream decode vs ours: isolates VAE decode.
        report["frames_decode_isolation"] = frame_metrics(ours_frames, decode_frames)

    ours_wav = args.ours_wav or os.path.join(args.ours_dir, "audio.wav")
    upstream_wav = os.path.join(args.upstream_dir, "audio.wav")
    if os.path.exists(ours_wav) and os.path.exists(upstream_wav):
        report["audio"] = audio_metrics(ours_wav, upstream_wav)
    decode_wav = os.path.join(args.upstream_dir, "audio-upstream-decode.wav")
    if os.path.exists(ours_wav) and os.path.exists(decode_wav):
        report["audio_decode_isolation"] = audio_metrics(ours_wav, decode_wav)

    report["failures"] = failures
    out = args.out or os.path.join(args.upstream_dir, "oracle-compare.json")
    json.dump(report, open(out, "w"), indent=2)
    print(json.dumps(report, indent=2))
    if failures:
        print("ORACLE FAIL:", "; ".join(failures), file=sys.stderr)
        return 1
    print("ORACLE PASS")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("upstream")
    up.add_argument("--weights", required=True)
    up.add_argument("--out", required=True)
    up.add_argument("--seed", type=int, default=1024)
    up.add_argument("--image", help="reference image (I2VA); default T2VA")
    up.add_argument("--prompt")
    up.add_argument("--inject-dir", help="ours dump dir with k6_*_step00_in (+ tail)")
    up.add_argument("--ours-dir", help="ours dump dir; also upstream-decode ours' final latents")
    cmp_ = sub.add_parser("compare")
    cmp_.add_argument("--ours-dir", required=True)
    cmp_.add_argument("--upstream-dir", required=True)
    cmp_.add_argument("--ours-frames", help="dir with ours frame_*.png (default ours-dir)")
    cmp_.add_argument("--ours-wav", help="ours audio.wav (default ours-dir/audio.wav)")
    cmp_.add_argument("--out")
    args = parser.parse_args()
    if args.cmd == "upstream":
        cmd_upstream(args)
        return 0
    return cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
