# Google TPU (`fastvideo tpu`)

ADR-0025. A PJRT runtime (dlopen `libtpu.so`) and the Wan 2.1 / FastWan T2V
DiT as one StableHLO program. Checked on a Cloud TPU v5e-1
(`docs/runs/2026-12-12-gcp-tpu-v5e-fastwan`: every check passes, FastWan
1.3B 832×480×81 denoised in 23.7 s); run the checks below on any other
chip first.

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

Writes `latents.f32` + `latents.shape` (`[16, 21, 60, 104]`), to be decoded
by the Wan VAE (CUDA path or diffusers).

Other subcommands: `emit-wan-dit` / `emit-umt5` (the program text only),
`export-umt5`,
`export-wan-dit` (program + every argument as a run directory for
`scripts/tpu/run_stablehlo.py`), `wan-dit` (one forward), `export-selftest`.

## Running on Cloud TPU

`scripts/tpu/gcp_run.sh PROJECT BUCKET [ZONE] [HOURS]` runs
`scripts/tpu/tpu_job.py` on a spot v5e-1 TPU VM (default `us-west4-a`, 3 h
backstop): `tpu info` / `selftest`, both tiny parity checks on the TPU, then
FastWan 1.3B from the Hub (UMT5-XXL on the TPU against transformers f32 on
the VM's CPU, `wan-denoise --prompt` at 832×480×81, diffusers' Wan VAE decode
to an mp4). Log and results go to `gs://BUCKET/fv-tpu/<run>/`; the VM deletes
itself when the job ends or the backstop fires, and the script deletes it
again. gcloud needs TPU Admin + Storage Admin on the project.
