#!/usr/bin/env python3
"""Fetch MuseTalk v1.5 and everything its lip-sync sidecar needs.

Runs on a CPU fetch pod (see docs/ports/musetalk.md "Weights"). The
upstream layout is kept under $MUSETALK_ROOT/upstream/ (default
/workspace/weights/musetalk-v15/, pod-local disk — no volume or R2
upload happens here; publishing the tree needs owner approval, pending
2026-12-13). Each checkpoint is also converted to
safetensors/{unet,vae,whisper,bisenet}.safetensors: upstream keys
verbatim, float tensors cast to fp16 (the precision upstream inference
ran at in the oracle; `--use_float16`), checked by a round-trip
equality check. Whisper is stripped to encoder-only keys
(`model.encoder.*` -> `encoder.*`);
the decoder is never used. Writes MANIFEST.json, then .complete last.

Excluded in v1, deliberately: DWPose (`dw-ll_ucoco_384.pth`,
406,878,486 B) and the S3FD gate weights — v1 takes caller-supplied
face crop boxes (`FASTVIDEO_MUSETALK_BBOX`), no detector is ported yet
(docs/ports/musetalk.md "Face boxes"). `resnet18-5c106cde.pth` is
fetched for oracle fidelity only (upstream's BiSeNet constructor loads
it, then overwrites it with the full state dict); it is not converted.

Revisions and sha256 are pinned from the upstream spec / oracle run
(2026-12-13); every file is size- and sha256-checked after download
and the fetch fails closed on a mismatch. The BiSeNet checkpoint comes
from the HF mirror ManyOtherFunctions/face-parse-bisent (upstream
fetches it from Google Drive id 154JgKpzCPW82qINcVieuPH3fZ2e0P812);
its sha256 equals the oracle's Drive download, which is what makes
the mirror trustworthy here — the check below enforces it.

Progress is appended to /srv/log.txt; /srv/DONE holds 0 (ok) or 1.
FETCH_ONLY=unet,vae restricts the download+convert set (names below).
"""
import hashlib
import json
import os
import time
import traceback
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("MUSETALK_ROOT", "/workspace/weights/musetalk-v15"))
SRV = Path(os.environ.get("FETCH_SRV", "/srv"))
LOG = SRV / "log.txt"

# (name, dest under ROOT/upstream, hub repo or None, pinned revision,
#  path in repo or direct URL, bytes, sha256)
FILES = [
    ("unet", "musetalkV15/unet.pth", "TMElyralab/MuseTalk",
     "b32b9e5e6dcb70f4c9206ca35d094a6e9eec5975", "musetalkV15/unet.pth",
     3400074924, "7ebf6c98c181e20838e4c0054e96e944ac60d5d692cc01db42839fe11b787007"),
    ("unet-config", "musetalkV15/musetalk.json", "TMElyralab/MuseTalk",
     "b32b9e5e6dcb70f4c9206ca35d094a6e9eec5975", "musetalkV15/musetalk.json",
     748, "5b6923aee04d71692e0e9846c471e0a4ea07a4f686d39545e472bd4ba17e1b47"),
    ("vae", "sd-vae/diffusion_pytorch_model.bin", "stabilityai/sd-vae-ft-mse",
     "31f26fdeee1355a5c34592e401dd41e45d25a493", "diffusion_pytorch_model.bin",
     334707217, "1b4889b6b1d4ce7ae320a02dedaeff1780ad77d415ea0d744b476155c6377ddc"),
    ("vae-config", "sd-vae/config.json", "stabilityai/sd-vae-ft-mse",
     "31f26fdeee1355a5c34592e401dd41e45d25a493", "config.json",
     547, "92d3dfb746fca211a2c9e019e285f8597412211728dce3c5bcf4eda0f2d62e7e"),
    ("whisper", "whisper/pytorch_model.bin", "openai/whisper-tiny",
     "169d4a4341b33bc18d8881c4b69c2e104e1cc0af", "pytorch_model.bin",
     151095027, "9607f98a2b22d9e229ae43c52ecea79dcede9e0c5cfae67e8da6eda86d8aac1d"),
    ("whisper-config", "whisper/config.json", "openai/whisper-tiny",
     "169d4a4341b33bc18d8881c4b69c2e104e1cc0af", "config.json",
     1983, "ffdccec4f3211f4c63310f2b7098f309fe70f3952cedc5e4d11e43f5b2379b98"),
    ("whisper-preprocessor", "whisper/preprocessor_config.json", "openai/whisper-tiny",
     "169d4a4341b33bc18d8881c4b69c2e104e1cc0af", "preprocessor_config.json",
     184990, "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666"),
    ("bisenet", "face-parse-bisent/79999_iter.pth",
     "ManyOtherFunctions/face-parse-bisent",
     "0073b233a5a3c4b1377d4dbf49245017938a72b5", "79999_iter.pth",
     53289463, "468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567"),
    ("resnet18", "face-parse-bisent/resnet18-5c106cde.pth", None, None,
     "https://download.pytorch.org/models/resnet18-5c106cde.pth",
     46827520, "5c106cde386e87d4033832f2996f5493238eda96ccf559d1d62760c4de0613f8"),
]

# safetensors name -> (upstream dest, key filter or None, strip prefix).
# Keys are preserved verbatim; the only transforms are fp16 for floats
# and, for whisper, dropping the unused decoder side: HF's
# pytorch_model.bin keys are model.encoder.* / model.decoder.*, and the
# port reads encoder.* (verified on the first fetch, 2026-12-13).
CONVERT = {
    "unet": ("musetalkV15/unet.pth", None, ""),
    "vae": ("sd-vae/diffusion_pytorch_model.bin", None, ""),
    "whisper": ("whisper/pytorch_model.bin", "model.encoder.", "model."),
    "bisenet": ("face-parse-bisent/79999_iter.pth", None, ""),
}


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with LOG.open("a") as f:
        f.write(s + "\n")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def state_dict_of(obj, name):
    """The tensor dict inside a checkpoint: itself, or its state_dict /
    model entry (BiSeNet saves vary). Anything else fails closed."""
    import torch
    if isinstance(obj, dict) and obj and all(torch.is_tensor(v) for v in obj.values()):
        return obj
    if isinstance(obj, dict):
        for key in ("state_dict", "model", "net"):
            inner = obj.get(key)
            if isinstance(inner, dict) and inner and \
                    all(torch.is_tensor(v) for v in inner.values()):
                log("convert", name, "state dict under key", key)
                return inner
    raise SystemExit(f"{name}: no plain tensor state dict found "
                     f"(top-level type {type(obj).__name__})")


def main():
    from huggingface_hub import hf_hub_download
    import shutil
    only = {s.strip() for s in os.environ.get("FETCH_ONLY", "").split(",") if s.strip()}
    files = [f for f in FILES if not only or f[0] in only]
    if only and len(files) != len(only):
        raise SystemExit(f"FETCH_ONLY {sorted(only)}: unknown name(s); "
                         f"want a subset of {[f[0] for f in FILES]}")
    base = ROOT.parent if ROOT.parent.exists() else Path("/workspace")
    log("disk free bytes", shutil.disk_usage(base).free, "root", ROOT)
    # Add-only (the default): the tree must not exist yet, so nothing
    # already on the disk/volume is overwritten or removed.
    # FETCH_ADD_ONLY=0 re-fetches in place.
    if os.environ.get("FETCH_ADD_ONLY", "1") != "0" and ROOT.exists() and any(ROOT.iterdir()):
        raise SystemExit(f"add-only: {ROOT} already has files; not touching it")
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / ".complete").unlink(missing_ok=True)
    upstream = ROOT / "upstream"
    for name, dest, repo, rev, src, nbytes, want_sha in files:
        t = time.time()
        target = upstream / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        if repo:
            p = hf_hub_download(repo, src, revision=rev,
                                local_dir=str(target.parent))
            got = Path(p)
            if got != target:
                got.replace(target)
        else:
            with urllib.request.urlopen(src, timeout=600) as r, \
                    open(target, "wb") as fh:
                shutil.copyfileobj(r, fh, 1 << 24)
        size = target.stat().st_size
        sha = sha256_of(target)
        ok = size == nbytes and sha == want_sha
        log("got", name, dest, size, f"{time.time() - t:.1f}s",
            "sha256 OK" if ok else f"MISMATCH want {nbytes} {want_sha} got {sha}")
        if not ok:
            raise SystemExit(f"hash/size mismatch: {name}")

    import torch
    from safetensors.torch import load_file, save_file
    st = ROOT / "safetensors"
    st.mkdir(exist_ok=True)
    summary = {}
    for name, (rel, prefix, strip) in CONVERT.items():
        if only and name not in only:
            continue
        src_path = upstream / rel
        try:
            obj = torch.load(src_path, map_location="cpu", weights_only=True)
        except Exception as e:  # older pickles; the hash above is the gate
            log("convert", name, "weights_only load failed, retrying plain:", e)
            obj = torch.load(src_path, map_location="cpu", weights_only=False)
        sd = state_dict_of(obj, name)
        out, skipped = {}, []
        for k, v in sd.items():
            key = k[len("module."):] if k.startswith("module.") else k
            if prefix and not key.startswith(prefix):
                skipped.append(key)
                continue
            if strip and key.startswith(strip):
                key = key[len(strip):]
            t = v.detach().contiguous().clone()
            if t.is_floating_point():
                t = t.half()
            out[key] = t
        if not out:
            raise SystemExit(f"convert {name}: no tensors kept (prefix {prefix!r})")
        path = st / f"{name}.safetensors"
        save_file(out, str(path))
        back = load_file(str(path))
        ok = set(back) == set(out) and all(torch.equal(back[k], out[k]) for k in out)
        nparam = sum(v.numel() for v in out.values())
        dtypes = sorted({str(v.dtype) for v in out.values()})
        log("convert", name, len(out), "tensors", nparam, "elems", dtypes,
            "dropped", len(skipped), "roundtrip", ok, os.path.getsize(path))
        if not ok:
            raise SystemExit("roundtrip mismatch " + name)
        summary[name] = {"source": f"upstream/{rel}", "tensors": len(out),
                         "elems": nparam, "dtypes": dtypes,
                         "bytes": os.path.getsize(path),
                         "sha256": sha256_of(path),
                         "dropped_keys": len(skipped)}
        with open(SRV / f"keys-{name}.txt", "w") as fk:
            for k in sorted(out):
                fk.write(f"{k}\t{list(out[k].shape)}\t{out[k].dtype}\n")
        del obj, sd, out, back
    tree = [(str(p.relative_to(ROOT)), p.stat().st_size)
            for p in sorted(ROOT.rglob("*"))
            if p.is_file() and ".cache" not in p.parts]
    (ROOT / "MANIFEST.json").write_text(json.dumps(
        {"files": tree, "converted": summary,
         "sources": [{"name": n, "dest": f"upstream/{d}", "repo": r,
                      "revision": rev, "path": s, "bytes": b, "sha256": h}
                     for n, d, r, rev, s, b, h in files],
         "excluded_v1": ["dwpose/dw-ll_ucoco_384.pth (no detector in v1)",
                         "s3fd gate weights (no detector in v1)"]},
        indent=1))
    # Lab fixtures (speech/clip/boxes) are placed by hand, provenance
    # open; the verify-weights cell gates on the directory existing.
    (ROOT / "fixtures").mkdir(exist_ok=True)
    (ROOT / "fixtures" / "README.md").write_text(
        "Lab fixtures (speech.wav, clip.mp4, clip-bbox.json, "
        "wan13-bbox.json) are placed by hand; provenance/licence open "
        "(docs/ports/musetalk.md).\n")
    (ROOT / ".complete").write_text(
        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    log("DONE total bytes", sum(s for _, s in tree))
    (SRV / "DONE").write_text("0\n")


if __name__ == "__main__":
    SRV.mkdir(parents=True, exist_ok=True)
    try:
        main()
    except BaseException:
        log("FAILED", traceback.format_exc())
        (SRV / "DONE").write_text("1\n")
        raise SystemExit(1)
