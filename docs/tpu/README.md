# Google TPU (`fastvideo tpu`)

ADR-0025. A PJRT runtime (dlopen `libtpu.so`) and the Wan 2.1 / FastWan T2V
DiT as one StableHLO program. Not yet run on a TPU: run the checks below on
the chip first.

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

## Holding the DiT to diffusers

```bash
python3 scripts/tpu/check_wan_dit.py --bin target/release/fastvideo \
  --work /tmp/wan-check --backend tpu --plugin "$(python3 -c 'import libtpu,os;print(os.path.dirname(libtpu.__file__))')/libtpu.so"
```

Needs torch, diffusers 0.43.0, jax. With `--backend cpu` (the default) it runs
on XLA:CPU, no TPU needed; `--plugin` additionally runs the Rust PJRT path.

## Generating latents

The text encoder is not ported yet: give UMT5 embeddings (`[n, 4096]` or
`[1, n, 4096]` f32 dump, see `crates/fastvideo-tpu/src/io.rs`).

```bash
target/release/fastvideo tpu wan-denoise --transformer FastWan2.1-T2V-1.3B-Diffusers \
  --text prompt_embeds --seed 1024 --frames 81 --height 480 --width 832 --out latents
```

Writes `latents.f32` + `latents.shape` (`[16, 21, 60, 104]`), to be decoded
by the Wan VAE (CUDA path or diffusers).

Other subcommands: `emit-wan-dit` (the program text only, any size / preset),
`export-wan-dit` (program + every argument as a run directory for
`scripts/tpu/run_stablehlo.py`), `wan-dit` (one forward), `export-selftest`.
