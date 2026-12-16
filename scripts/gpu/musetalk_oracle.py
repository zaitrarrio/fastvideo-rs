#!/usr/bin/env python3
"""Upstream MuseTalk v1.5 oracle: timed dub + parity fixture dump.

Adapted from the 2026-12-13 oracle run (upstream
TMElyralab/MuseTalk@c7513c27, fp16, batch 8; 252 frames in 159.85 s
wall incl. load on an RTX 2000 Ada — docs/ports/musetalk.md "Results").

Run on a GPU pod from a MuseTalk checkout with models/ populated
(scripts/gpu/fetch-musetalk.py layout is upstream/; point --models at
that tree or symlink it to models/):

    PYTHONPATH=<checkout>/musetalk/utils python musetalk_oracle.py \
        --checkout <checkout> --video clip.mp4 --audio speech.wav \
        --out <dir> [--runs 1] [--fp16] [--dump <dir>] \
        [--bbox-json boxes.json]

Two things happen:
1. Timed upstream inference (`scripts.inference`, v15, extra_margin 10,
   audio padding 2/2, parsing_mode jaw, cheek widths 90) — the full
   DWPose+S3FD+BiSeNet path, so this needs the mmpose stack and the
   DWPose/S3FD weights the Rust sidecar deliberately does not ship.
   Note upstream swallows per-task exceptions and exits 0: success is
   the output mp4 existing, checked here, not the return code.
2. With --dump: stage fixtures for frame 0 / chunk 0 in the oracle
   format (mt_*.f32 + mt_*.shape, docs/oracle.md) plus an npz/meta
   summary: whisper mel, whisper chunks, PE output, bbox coords (from
   --bbox-json if given, else the inference run's saved coords), VAE
   latent of the crop, UNet pred latent at t=0, VAE recon. Our side
   dumps the same names with FASTVIDEO_DUMP_DIR.

Environment traps from the oracle run (all reproduced there):
PYTHONPATH must include <checkout>/musetalk/utils (top-level
`from face_detection import ...`); numpy 1.26.4 + opencv-python-headless
4.9 (numpy 2.x / opencv 5.x break mmpose); face_detection auto-downloads
s3fd-619a316812.pth (~85.7 MB) to the torch hub cache on first run.
"""
import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def write(dump: Path, name: str, t) -> None:
    import torch
    t = t.detach().float().cpu().contiguous() if torch.is_tensor(t) \
        else torch.from_numpy(np.asarray(t, dtype=np.float32))
    (dump / f"{name}.f32").write_bytes(t.numpy().tobytes())
    (dump / f"{name}.shape").write_text(" ".join(str(d) for d in t.shape))


def run_inference(a, out: Path) -> dict:
    cfg = out / "oracle.yaml"
    cfg.write_text(
        "task_0:\n"
        f"  video_path: {Path(a.video).resolve()}\n"
        f"  audio_path: {Path(a.audio).resolve()}\n"
        "  result_name: oracle-dub.mp4\n")
    cmd = [sys.executable, "-m", "scripts.inference",
           "--inference_config", str(cfg),
           "--result_dir", str(out / "inf"),
           "--unet_model_path", "models/musetalkV15/unet.pth",
           "--unet_config", "models/musetalkV15/musetalk.json",
           "--version", "v15", "--batch_size", str(a.batch_size),
           "--saved_coord"]
    if a.fp16:
        cmd.append("--use_float16")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(a.checkout) / "musetalk" / "utils"), a.checkout,
         env.get("PYTHONPATH", "")])
    runs = []
    for i in range(max(1, a.runs)):
        t = time.time()
        r = subprocess.run(cmd, cwd=a.checkout, env=env,
                           capture_output=True, text=True)
        wall = time.time() - t
        (out / f"inference-{i}.log").write_text(r.stdout + r.stderr)
        produced = sorted((out / "inf").rglob("*.mp4"))
        if not produced:
            raise SystemExit(
                f"upstream inference produced no mp4 (rc={r.returncode}); "
                f"see {out}/inference-{i}.log — upstream exits 0 on "
                "per-task errors, so the log is the evidence")
        runs.append({"wall_s": wall, "mp4": str(produced[-1]),
                     "bytes": produced[-1].stat().st_size})
        print(f"oracle run {i}: {wall:.2f}s -> {produced[-1]}")
    return {"runs": runs, "fp16": a.fp16, "batch_size": a.batch_size}


def dump_fixtures(a, out: Path, dump: Path) -> dict:
    """Stage fixtures, generalized from the oracle worker's fixtures.py."""
    import cv2
    import torch
    sys.path.insert(0, a.checkout)
    from transformers import WhisperModel
    from musetalk.utils.audio_processor import AudioProcessor
    from musetalk.utils.utils import get_video_fps, load_all_model

    dump.mkdir(parents=True, exist_ok=True)
    meta = {}
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if a.fp16 else torch.float32
    os.chdir(a.checkout)  # load_all_model paths are models/-relative
    vae, unet, pe = load_all_model(device=device)
    pe = pe.to(device=device, dtype=dtype)
    vae.vae = vae.vae.to(device=device, dtype=dtype)
    unet.model = unet.model.to(device=device, dtype=dtype)
    meta["unet_config"] = {k: str(v) for k, v in dict(unet.model.config).items()}
    meta["vae_config"] = {k: str(v) for k, v in dict(vae.vae.config).items()}

    ap = AudioProcessor(feature_extractor_path="models/whisper")
    feats, librosa_len = ap.get_audio_feature(str(Path(a.audio).resolve()))
    write(dump, "mt_mel", feats)
    meta["mel_shape"] = list(feats.shape)
    meta["librosa_length"] = int(librosa_len)

    whisper = WhisperModel.from_pretrained("models/whisper") \
        .to(device=device, dtype=dtype).eval()
    fps = get_video_fps(str(Path(a.video).resolve()))
    meta["video_fps"] = float(fps)
    chunks = ap.get_whisper_chunk(
        feats, device, dtype, whisper, librosa_len, fps=fps,
        audio_padding_length_left=2, audio_padding_length_right=2)
    meta["n_whisper_chunks"] = len(chunks)
    write(dump, "mt_whisper_chunk0", chunks[0])
    with torch.no_grad():
        pe_out = pe(chunks[0:1].to(device))
    write(dump, "mt_pe_chunk0", pe_out)

    coords = None
    if a.bbox_json:
        coords = json.loads(Path(a.bbox_json).read_text())
    else:
        pkls = sorted((out / "inf").rglob("*.pkl"))
        if pkls:
            with open(pkls[0], "rb") as fh:
                coords = pickle.load(fh)
    if coords:
        arr = np.asarray(coords, dtype=np.float64)
        write(dump, "mt_bbox_coords", arr)
        meta["bbox_count"] = int(len(arr))
        meta["bbox_first"] = [float(v) for v in arr[0]]

    cap = cv2.VideoCapture(str(Path(a.video).resolve()))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read first frame of {a.video}")
    if coords:
        x1, y1, x2, y2 = [int(v) for v in coords[0]]
        y2 = min(y2 + 10, frame.shape[0])  # v1.5 extra_margin
    else:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = w // 4, h // 8, 3 * w // 4, 7 * h // 8
        meta["bbox_fallback"] = "center box (no coords); not parity-grade"
    meta["crop_bbox_frame0"] = [x1, y1, x2, y2]
    crop = cv2.resize(frame[y1:y2, x1:x2], (256, 256),
                      interpolation=cv2.INTER_LANCZOS4)
    cv2.imwrite(str(dump / "mt_crop256_frame0.png"), crop)
    with torch.no_grad():
        lat = vae.get_latents_for_unet(crop)
        write(dump, "mt_vae_latent", lat)
        batch = lat.to(device=device, dtype=unet.model.dtype)
        if batch.ndim == 3:
            batch = batch[None]
        pred = unet.model(batch, torch.tensor([0], device=device),
                          encoder_hidden_states=pe_out).sample
        write(dump, "mt_unet_pred", pred)
        recon = vae.decode_latents(pred)
        cv2.imwrite(str(dump / "mt_recon256_frame0.png"),
                    np.asarray(recon[0]).astype(np.uint8))
    meta["peak_vram_mb"] = int(torch.cuda.max_memory_allocated() // (1024 * 1024)) \
        if torch.cuda.is_available() else None
    (dump / "mt_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkout", required=True, help="MuseTalk checkout (models/ populated)")
    ap.add_argument("--video", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--fp16", action="store_true",
                    help="upstream --use_float16 (default upstream is fp32; the oracle ran fp16)")
    ap.add_argument("--dump", default="", help="fixture dump dir (mt_* oracle format)")
    ap.add_argument("--bbox-json", default="",
                    help="[[x1,y1,x2,y2],...] coords for the dump (else saved inference coords)")
    ap.add_argument("--fixtures-only", action="store_true",
                    help="skip the timed inference run (dump only)")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    doc = {}
    if not a.fixtures_only:
        doc["inference"] = run_inference(a, out)
    if a.dump:
        doc["fixtures"] = dump_fixtures(a, out, Path(a.dump).resolve())
    (out / "musetalk-oracle.json").write_text(json.dumps(doc, indent=1, default=str))
    print(json.dumps(doc, indent=1, default=str)[:2000])


if __name__ == "__main__":
    main()
