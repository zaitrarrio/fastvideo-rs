# Google TPU (`fastvideo tpu`)

ADR-0025. A PJRT runtime (dlopen `libtpu.so`) and the Wan 2.1 / FastWan T2V
DiT, UMT5-XXL and the Wan VAE decoder as StableHLO programs. Checked on a
Cloud TPU v5e-1 (`docs/runs/2026-12-12-gcp-tpu-v5e-fastwan-e2e`): FastWan
1.3B prompt → mp4 at 832×480×81 with everything on the chip, denoise 7.2 s
with the Pallas flash kernel (23.7 s chunked), VAE decode 6.6 s at 59.6 dB
from diffusers (bf16 kernels). The VAE builds `exp` exactly
(`FASTVIDEO_TPU_VAE_NUMERICS`, default `exp-poly`): in f32 it is 1.36e-6 of
diffusers on the TPU (`docs/runs/2026-12-12-gcp-tpu-v5e-vae-numerics`). On a
v6e-1 (`docs/runs/2026-12-13-gcp-tpu-v6e-fastwan-fast`): forward 1.60 s with
flash, denoise 4.86 s, Wan VAE decode 4.0 s, TAEHV decode 0.31 s; VSA and the
device DMD loop work and match their references but do not beat flash and the
host loop there. Run the checks below on any other chip first. Use a current libtpu (`pip install 'jax[tpu]'` in Python
≥ 3.11): a TPU VM image's own (0.0.17) refuses the programs.

## On a TPU VM

```bash
pip install libtpu            # or use the one jax[tpu] brings
cargo build --release -p fastvideo-cli
target/release/fastvideo tpu info          # platform, devices, PJRT version
target/release/fastvideo tpu selftest      # five op patterns vs the host
```

Off GCP (no metadata server) export `TPU_SKIP_MDS_QUERY=1`, or libtpu waits
minutes before failing. `--plugin PATH` (or `FASTVIDEO_PJRT_PLUGIN`) picks the
plugin; otherwise `TPU_LIBRARY_PATH` and the Python `libtpu` package are tried.

## Holding the DiT and UMT5 to the references

```bash
export PLUGIN="$(python3 -c 'import libtpu,os;print(os.path.dirname(libtpu.__file__))')/libtpu.so"
```

```bash
python3 scripts/tpu/check_wan_dit.py --bin target/release/fastvideo --work /tmp/wan-check --backend tpu --plugin "$PLUGIN"
```

Needs torch, diffusers 0.43.0, jax. With `--backend cpu` (the default) it runs
on XLA:CPU, no TPU needed; `--plugin` additionally runs the Rust PJRT path.

UMT5 the same way (needs transformers 5.x):

```bash
python3 scripts/tpu/check_umt5.py --bin target/release/fastvideo --work /tmp/umt5-check --backend tpu --plugin "$PLUGIN"
```

Both take `--reuse` to run from a work directory built on another machine
(then only jax is needed on the TPU VM).

## Generating latents

From a prompt, with the model root's `text_encoder/` (UMT5-XXL, bf16 on the
device, 9.3 GB) and `tokenizer/tokenizer.json`:

```bash
target/release/fastvideo tpu wan-denoise --transformer FastWan2.1-T2V-1.3B-Diffusers \
  --prompt "a red fox in the snow" --seed 1024 --frames 81 --height 480 --width 832 --out latents
```

Or from precomputed UMT5 embeddings (`[n, 4096]` f32 dump, see
`crates/fastvideo-tpu/src/io.rs`) with `--text prompt_embeds`; `fastvideo
tpu umt5 --text-encoder DIR --prompt … --out prompt_embeds` writes them.

Writes `latents.f32` + `latents.shape` (`[16, 21, 60, 104]`). Add
`--video out.mp4` to decode them on the TPU as well (the model root's `vae/`,
or `--vae DIR`; ffmpeg with libx264, `--ffmpeg PATH`): prompt to mp4 on the
device. `fastvideo tpu wan-vae --vae DIR --latents PREFIX --video out.mp4`
decodes saved latents.

## The Wan VAE decoder

Two StableHLO programs, the first latent frame and every later one, fed one
latent frame at a time; every causal convolution's cache (its last two input
frames) stays on the device between calls, as diffusers' `feat_cache`. The
kernels are bf16 by default (`--vae-dtype f32` for the reference),
activations f32, frames clamped to [-1, 1]. Wan 2.1's VAE only (Wan 2.2's
residual decoder is refused).

```bash
python3 scripts/tpu/check_wan_vae.py --bin target/release/fastvideo --work /tmp/vae-check --backend tpu --plugin "$PLUGIN"
```

## Flash attention

The DiT's chunked softmax is bound by its f32 score traffic. `--attn-kernel
FILE` (on `wan-dit`, `export-wan-dit`, `wan-denoise`) runs self-attention
through jax's Pallas TPU flash kernel instead, lowered to StableHLO and
spliced into the program:

```bash
python3 scripts/tpu/make_flash_attention.py --heads 12 --seq 32768 --head-dim 128 --scale-dim 128 --out flash.mlir
```

Tokens are padded to a multiple of 512 (pad tokens get their own segment
id), heads to 128 lanes; the error message names the shapes a program needs.
Lower it with the jax that matches the libtpu running it (the Mosaic body is
versioned). TPU only: XLA:CPU cannot run it. `check_wan_dit.py
--attn-kernel` adds it as a case.

## Video sparse attention (VSA)

`--vsa-sparsity 0.8` (on `wan-dit`, `export-wan-dit`, `wan-denoise`) runs
self-attention as upstream's VSA: (4, 4, 4) tiles of 64 slots, a coarse
attention over tile means (f32, `Highest`), the top `ceil(0.2·tiles)` key
tiles per query tile (stable sort, ties to the lower index), fine attention
inside them, plus the coarse output gated by the checkpoint's
`to_gate_compress`. The fine stage is XLA gathers by default (`--vsa-chunk`
query tiles per loop iteration) or a Pallas kernel with `--vsa-kernel`:

```bash
python3 scripts/tpu/make_vsa_attention.py --tiles 624 --topk 125 --head-dim 128 --scale-dim 128 --out vsa.mlir
```

(the 832×480×81 shape; the error names the shape a program needs; `--check`
runs the kernel in interpret mode against numpy). `check_wan_dit.py --vsa
[--vsa-kernel FILE]` holds it to a torch transcription of fastvideo-cudarc's
`vsa_attention_host`. On a v6e-1 the Pallas path is 1.88 s per forward
against flash's 1.60 s: opt-in.

## The DMD loop on the device

`wan-denoise --device-loop` compiles the whole sampler as one program
(`wan_dit::build_dmd`: a `while` over the steps calling the forward, `x0 = x
− σ·v`, re-noise with the uploaded draws) that shares the forward's resident
weights. Same draws as the host loop; `export-wan-dmd` writes it as a run
directory and `check_wan_dit.py --dmd` holds it to diffusers driven through
FastWan's DMD loop (1.1e-7 in f32). No measurable gain on a v6e-1.

## TAEHV

`fastvideo tpu taehv --taehv taew2_1.safetensors --latents PREFIX --video
out.mp4` (or `wan-denoise --decoder taehv --taehv FILE --video …`) decodes
with madebyollin's tiny decoder (`scripts/gpu/fetch_taehv.sh` fetches and
verifies the file): a device loop over chunks of latent frames
(`--taehv-chunk`, default the largest divisor ≤ 3) carrying each MemBlock's
last input frame, RGB8 written on the device. `check_taehv.py [--weights
FILE]` holds it to a torch transcription of taehv.py's parallel schedule. 0.31
s against the Wan VAE's 4.0 s on a v6e-1, 31.4 dB from it.

Other subcommands: `emit-wan-dit` / `emit-umt5` (the program text only),
`export-umt5`,
`export-wan-dit` / `export-wan-dmd` / `export-taehv` (program + every
argument as a run directory for `scripts/tpu/run_stablehlo.py`), `wan-dit`
(one forward), `export-selftest`.

## Running on Cloud TPU

`scripts/tpu/gcp_run.sh PROJECT BUCKET [ZONE] [HOURS]` runs
`scripts/tpu/tpu_job.py` on a spot v5e-1 TPU VM (default `us-east1-c`, 3 h
backstop; `FV_TPU_SPOT=0` for on-demand): `tpu info` / `selftest`, the tiny
DiT (chunked and flash), UMT5 and VAE checks on the TPU, then FastWan 1.3B
from the Hub (UMT5-XXL on the TPU against transformers f32 on the VM's CPU,
one DiT forward chunked vs flash, `wan-denoise --prompt --video` both ways,
the TPU VAE against diffusers on 5 latent frames). Log and results go to
`gs://BUCKET/fv-tpu/<run>/`; the VM deletes itself when the job ends or the
backstop fires, and the script deletes it again. gcloud needs TPU Admin +
Storage Admin on the project. The VM runs as the active gcloud service
account (`FV_TPU_SA` to choose another): the project's default compute
account cannot read the bucket or delete the VM. The startup script reports
its steps as guest attributes (`gcloud compute tpus tpu-vm
get-guest-attributes NAME --zone Z --query-path fv/`) for when nothing
reaches the bucket.

`FV_JOB=fast FV_TPU_TYPE=v6e-1 FV_TPU_RUNTIME=v2-alpha-tpuv6e
scripts/tpu/gcp_run.sh PROJECT BUCKET us-east1-d` runs the fast-path job (about
20 min): tiny VSA / flash / TAEHV parity, then FastWan with each attention
path, the host and device loops, and TAEHV against the Wan VAE. Spot v6e
capacity comes and goes (us-east5-b had none on 2026-12-13; a us-east1-d VM
was preempted once).

`FV_JOB=numerics scripts/tpu/gcp_run.sh …` runs a short job instead (about
15 min): `scripts/tpu/probe_f32_ops.py` (each f32 op on the TPU against
float64), the tiny VAE in f32 with each `FASTVIDEO_TPU_VAE_NUMERICS` form, and
the FastWan VAE on random latents against diffusers per form
(`scripts/tpu/compare_arrays.py`).

## fv-serve

`fv-serve` serves FastWan 1.3B on one TPU chip when built with
`--features tpu` and given `engine.backend = "tpu"` (`configs/tpu/serve-fastwan.toml`;
`fastvideo_engine_service::tpu::TpuBackend`). The engine holds UMT5-XXL, the
DiT and TAEHV resident (bf16 weights, about 12 GB on a 32 GB v6e) and serves
one compiled canvas, `[engine.tpu]` `width` × `height` × `frames` (default
832×480×81): its capabilities advertise only that size, text-to-video, no
audio, the seed knob, and a job asking for anything else is refused. The
program is the host DMD loop (3 steps) with dense attention through the
built-in Pallas flash kernel for 12 heads × 32760 tokens × 128
(`kernels/flash_h12_s32768_d128.mlir`, lowered by jax 0.12.1 for libtpu
0.0.53.3; VSA was slower on the v6e), decoded by TAEHV and muxed by ffmpeg.
The PJRT plugin is `[engine.tpu] plugin`, else `FASTVIDEO_PJRT_PLUGIN`, else
the usual libtpu locations; TAEHV is `[engine.tpu] taehv`, else
`$FV_TAE_DIR/taew2_1.safetensors`, else
`$FV_WEIGHTS/auxiliary/tae/taew2_1.safetensors`.

`fastvideo tpu generate --model DIR --taehv F --prompt … --video out.mp4
[--runs N]` runs the same pipeline from the command line.

fv-deploy creates one (`--kind tpu`, `provider::tpu::GcpTpu`):

```bash
cargo zigbuild --release -p fastvideo-serve --bin fv-serve --features tpu,http-client --target x86_64-unknown-linux-gnu.2.31
gcloud storage cp target/x86_64-unknown-linux-gnu/release/fv-serve gs://BUCKET/fv-tpu/serve/fv-serve
FV_GCP_BUDGET_USD=10 fv-deploy up --kind tpu --family wan --preset fastwan-tpu --image gs://BUCKET/fv-tpu/serve/fv-serve --cap-s 5400 --yes --params '{"width":832,"height":480,"short_edge":null,"aspect_ratio":null}'
```

(`LIBOPUS_STATIC=1 LIBOPUS_NO_PKG=1` for the build where the host's libopus
is not static: the TPU VM image has no libopus; audiopus-sys does not rerun
for these variables, so remove `target/<triple>/release/build/audiopus_sys`
first if it was built without them.) It creates a firewall rule
for port 8000 from `--source-cidr` (default: this machine's addresses) and a
v6e-1 node in `europe-west4-a` (`--tpu-zone`, EU zones only; `--gpu
v5litepod-1` for a v5e, whose 16 GB also hold the bf16 models), running as
`FV_TPU_SA` or the key's service account. The node's startup script
(`scripts/tpu/serve-startup.sh`) deletes the node at the cap (`fv-cap-s`;
fv-deploy's detached backstop deletes it too), installs ffmpeg and libtpu
0.0.53.3, copies the binary, fetches FastWan from the Hub and taew2_1 from
GitHub (sha256-checked) and starts fv-serve on port 8000 with the run's key.
`fv-deploy logs ID --kind tpu` reads its progress from guest attributes.
`--tpu-tunnel` also serves through a Cloudflare quick tunnel (pinned,
sha256-checked cloudflared; the `https://*.trycloudflare.com` name in the
guest attribute `fv/url`), which the readiness probe and the smoke then use
instead of `http://IP:8000`: a caller behind an egress proxy that refuses
plain HTTP to an IP (the agent sandbox) needs it
(`docs/runs/2026-12-13-gcp-tpu-v6e-serve`).
The price table (`provider::tpu::TPU_PRICES`) holds high estimates, not
catalog prices.

### Persist compiled PJRT executables

Set `FASTVIDEO_PJRT_CACHE_DIR` to a service-owned directory on persistent
storage. Give each libtpu build and slice topology its own directory. The
cache key includes the PJRT version, device kinds, compiler flags, program,
and compile options. Plugins that lack serialization or reject an entry
fall back to compilation. Put the cache directory on a persistent mount to
reuse it across VM replacement. For `fv-deploy`, pass the setting through the
TPU startup environment.
