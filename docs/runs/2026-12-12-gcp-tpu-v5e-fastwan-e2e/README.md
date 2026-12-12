# 2026-12-12: FastWan 1.3B prompt → mp4 on a Cloud TPU v5e-1

Run `fv-tpu/20261212-212237`, one spot Cloud TPU v5e-1 (`v5litepod-1`, runtime
`v2-alpha-tpuv5-lite`), europe-west4-b, project `fast-video-517513`. Launched
with `scripts/tpu/gcp_run.sh` (c5adbd3) and the job `scripts/tpu/tpu_job.py`
(branch `claude/brave-mayer-4itgqs`), the portable `fastvideo` binary built with
`cargo zigbuild --target x86_64-unknown-linux-gnu.2.31`. libtpu 0.0.53.3, PJRT C
API 0.117, jax 0.12.1, diffusers 0.43.0. Log: `job.log` (URLs scrubbed). The VM
ran 21:22–21:38 UTC and deleted itself.

This is the first run where the whole pipeline is on the TPU: UMT5-XXL, the Wan
2.1 DiT (3 DMD steps), and the Wan VAE decoder, with the mp4 encoded on the host.
Run 4 (`../2026-12-12-gcp-tpu-v5e-fastwan`) decoded with diffusers on the
host CPU (494 s).

## Clips

Prompt: "A red fox trotting through fresh snow in a birch forest at sunrise,
soft golden light, shallow depth of field". Seed 1024, 81 frames, 832×480, 16 fps.
Weights: FastWan 1.3B, bf16 on the device.

The clips are in the run's bucket folder (`out/`), not in git (`*.mp4` is ignored).

- `fastwan_tpu_chunked.mp4`: chunked attention (plain StableHLO).
- `fastwan_tpu_flash.mp4`: the Pallas TPU flash attention kernel spliced in
  (`--attn-kernel`, `scripts/tpu/make_flash_attention.py`).
- `frames-chunked-vs-flash.jpg`: frames 0 / 40 / 80, chunked (top) and flash
  (bottom). Both are clean and show the same scene.

## Times (TPU v5e-1)

| stage | chunked | flash |
|---|---|---|
| UMT5-XXL encode (28 tokens) | 0.056 s | 0.059 s |
| DiT compile | 10.7 s | 10.2 s |
| one DiT forward (32 760 tokens) | 7.92 s | **2.42 s** (3.3×) |
| DMD steps | 7.95 / 7.86 / 7.85 s | 2.46 / 2.37 / 2.35 s |
| denoise (3 steps) | 23.65 s | **7.17 s** |
| VAE compile (two programs) | 31.8 s | 31.6 s |
| VAE decode, 21 latent frames → 81 frames | 6.58 s | 6.56 s |
| `wan-denoise --video`, whole command | 91 s | 74 s |

The VAE decode on the TPU (bf16 weights) is 6.6 s against 494 s for diffusers f32
on the VM's host CPU in run 4. The diffusers decode of the first 5 latent frames
alone took 104 s here.

## Accuracy

| check | result |
|---|---|
| selftest (5 cases) | pass |
| tiny DiT f32, chunked / one chunk | rel-L2 1.6e-6 (tol 1e-5) |
| tiny DiT bf16 weights, chunked / flash | 3.0e-3 / 3.0e-3 (tol 2e-2) |
| tiny UMT5 f32 / bf16 | 7.7e-6 / 3.8e-3 |
| tiny Wan VAE bf16 | 9.9e-3 (tol 2e-2) |
| **tiny Wan VAE f32** | **3.2e-5: FAIL at tol 1e-5** (XLA:CPU: 1.4e-6) |
| UMT5-XXL TPU bf16 vs transformers f32 | rel-L2 6.9e-3, cosine 0.999976 |
| one DiT forward, flash vs chunked (bf16) | rel-L2 5.3e-3 |
| final latents, flash vs chunked | rel-L2 2.8e-2 (3 steps apart) |
| VAE TPU (bf16) vs diffusers f32, 17 frames | rel-L2 3.5e-3, PSNR 59.6 dB |

Every tiny check gives the same numbers through our Rust PJRT client and through
jax on the same TPU, so the programs are executed identically. The f32 VAE miss is
the TPU's arithmetic on that program, not our client. The tolerance stays at 1e-5:
the aim is diffusers' numbers, so the next step is to find the loose op.
`scripts/tpu/probe_f32_ops.py` measures the TPU's f32 exp, tanh, rsqrt, divide,
logistic and the VAE's conv3d (HIGHEST / HIGH / DEFAULT, and as an im2col
dot_general) against float64. The suspects are `rsqrt` in the RMS norm and
`logistic` in SiLU (the selftest's elementwise exp/tanh case is at 1.6e-5).

## Infrastructure found on the way

- The project's default compute service account (`…-compute@developer`) had lost
  its roles. VMs created with it could not read the bucket, so the job exited 2
  with no log, and they could not delete themselves (`tpu.nodes.delete` denied).
  Runs 20261212-201933, -204331 and -204736 sat idle for that reason (the last one
  showed the cause through guest attributes) and were deleted by hand. The launcher now creates the VM with the active gcloud service account
  (`FV_TPU_SA`, default `fast-video-workers@`), which has both, and the VM's
  self-delete worked in this run.
- The VM image's gcloud has no `storage cp --exclude`: the raw tensors are now
  deleted before the outputs are copied.
- The startup script reports its steps through guest attributes (`fv/stage`,
  `fv/log`; `gcloud compute tpus tpu-vm get-guest-attributes`), since this
  container cannot SSH to the VM.
- `FV_TPU_SPOT=0` makes an on-demand VM. At the time on-demand v5e-1 had no
  capacity in us-west4-a or us-east1-c; spot had none in us-east5-b,
  us-south1-a, us-west1-c or us-central1-a, and two spot VMs in us-west4-a were
  preempted before they logged anything. europe-west4-b spot ran this job.
