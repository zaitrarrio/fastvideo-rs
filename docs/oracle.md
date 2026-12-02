# GPU oracle diff

Numerical parity of our Rust pipelines against the Python references, on the
same GPU type (RTX PRO 6000, sm_120), tensor by tensor.

## What it compares

Torch's Philox RNG is not reproduced, so the reference's random draws are
*injected* into our run; after that, every remaining difference is the
denoiser's own.

| side | switch | what |
|---|---|---|
| Python | `FV_ORACLE_DUMP_DIR` + `PYTHONPATH=scripts/gpu/upstream/oracle_site` | `oracle_dump.py` hooks the reference (every process, via `sitecustomize`) and writes our dump format |
| Rust | `FASTVIDEO_INJECT_DIR=<python dump>` | reads the reference's noise (and text conditioning) back (`wan/inject.rs`) |
| Rust | `FASTVIDEO_DUMP_DIR=<dir>` | our dump (`wan/dump.rs`) |
| both | `FASTVIDEO_DUMP_OPS=0,1,24,47` | blocks whose inside is dumped at the first step (H3: `adaln`, `attn_in`, `attn_out`, `resid_msa`, `ffn_in`, `ffn_out`) |
| host | `fv-gpucheck compare-dumps --baseline <python> --candidate <ours>` | per-tensor rel-L2 / cosine / max-abs |

Format: `<name>.f32` (raw little-endian f32; bf16 widened exactly) and
`<name>.shape`. Block outputs keep every 64th row (LTX audio blocks: every row).

Names:

* H3 (FastVideo FastH3 8-step V2, FastH3 4-step VSA LoRA): `text_hidden`
  (ours before injection: the text-encoder parity), `text_refined`,
  `{video,audio}_{sigmas,timesteps}`, `{video,audio}_step00_in` (injected),
  `step00_packed_in`, `rope_{cos,sin}`, `step00_block_<i>`, `step00_b<i>_<op>`,
  `{video,audio}_vel_stepNN`, `{video,audio}_stepNN`.
* LTX-2.5 distilled two-stage (sol-engine `gpu_infer.py` on `ltx_pipelines`):
  `text_{video,audio}_ctx` (ours before injection), the text stages
  `text_input_ids`, `text_attention_mask`, `text_hidden_<k>`,
  `text_{video,audio}_feats`, `text_{video,audio}_ctx_real` (the first prompt
  encoded; a text-cache hit writes none), `noise_seed<seed>_<k>`
  (every `torch.randn` on a seeded generator, replayed by our `NoiseStream`),
  per stage `s1_`/`s2_`: `sigmas`, `{video,audio}_step00_in`,
  `step00_{video,audio}_in`, `step00_{video,audio}_block_<i>`,
  `{video,audio}_{vel,x0}_stepNN`, `{video,audio}_stepNN`; `s2_upsampled` and
  `s2_entry_{video,audio}` (our stage-2 entry before the reference's is
  injected; `FASTVIDEO_INJECT_STAGE2=0` keeps ours).
* H3 Ref2VA (FastVideo `MiniMaxH3Ref2VAModularPipeline` on `transformer_ref`,
  target `h3-ref2va-<N>step`; ours `h3 gen --h3-recipe base-<N>step --ref <image>
  --ref-root $W/h3-ref2va`): the H3 names above. `video_step00_in` is the
  reference's `[condition | target]` rows; only the target part is injected
  (`FASTVIDEO_INJECT_COND=1` also takes the condition rows), so
  `step00_packed_in` compares our reference-image encode. Results:
  docs/ports/h3-ref2v.md §8.
* SF-Wan 1.3B (FastVideo `WanCausalDMDPipeline`, target `sfwan13`):
  `sf_latents_in`, `text_hidden`, `sf_noise_<k>` (injected), per causal block
  `c` and step `i` `sf_c<c>_s<i>_{flow,x0}`, `sf_c<c>_out`, `sf_latents_out`,
  and for block 0 step 0, block 1 step 0 and block 0's context pass
  (`sf_c0_ctx_`) the block outputs `..._block_<l>` plus, for
  `FASTVIDEO_DUMP_OPS` layers, the K window `..._b<l>_kwin` and the attention
  output `..._b<l>_attn_x`. Results: docs/ports/wan.md "SF-Wan".

The FastVideo side runs its strict eager route (`--profile strict
--no-inference-torch-compile`): hooks inside fullgraph-compiled blocks would
break the graph, and the `all` profile's fusions are FastVideo's own
report-only reorderings.

## Running it

`fv-lab oracle` runs it (ADR-0019 §19; the targets are cells of the `oracle`
tier, §15 and §20, and `sfwan13` of the `oracle-r2` tier, §21).
`scripts/gpu/oracle.sh`, the driver of the script path (`runpod-http.sh
upstream` pods, then a runtime pod running `runpod-matrix.sh oracle`), was
deleted with `runpod-matrix.sh` when `oracle` retired to fv-lab (ADR-0019
§20.8 item 4, §22.20); its runs are recorded below as they ran. Its settings
in `fv-lab oracle` (§20.8):

| `oracle.sh` | `fv-lab oracle` |
|---|---|
| `ORACLE_TARGETS` | `--cells` with every arm of `oracle-<target>` |
| `FV_ORACLE_FAMILY` (the runtime family) | `--family` (`oracle`, or `oracle-r2` for `sfwan13`, §21.9) |
| `FV_ORACLE_EXTRA_ENV` | `--extra-env` (a knob no tier reads is refused) |
| `FV_RUNTIME_STOCK_WAIT_S` | `--stock-wait-s` |
| `FV_POD_CAP_S` | `--wall-cap-s` (the runtime pod) and `--upstream-wall-cap-s` (the reference pods), each lowering the tier's or stack's cap |
| `FV_ORACLE_F32` | the cells' `-f32` arms (the H3 targets and `sfwan13`), selected by arm |
| `FV_ORACLE_OWN_TEXT` | none: no cell runs on our own text contexts; fv-lab refuses the knob |
| `FV_ORACLE_RUN_MODE=all` | none: gone with the script path (run `runpod-http.sh kernels` on its own) |
| `UP_AFTER` (an upstream benchmark on the same pod) | none: `runpod-http.sh upstream` with `UP_STEPS` on its own |


The tier's default targets: `fasth3-8step`, `fasth3-4step-vsa`, the controls
`fasth3-8step-vsa0` (VSA sparsity 0 on both sides: every tile, gated
compression kept, no top-k selection; `FASTVIDEO_VSA_SPARSITY` on ours) and
`fasth3-4step-dense` (the dense-datafree LoRA, FLASH_ATTN, no VSA anywhere),
`h3-ref2va-4step`, and `ltx25-512p[-dense]`, `ltx25-4k[-dense]`. For H3
targets the runtime pod also runs ours with f32 activations (the cell's
`-f32` arms) and reports `oracle-<t>-bf16-vs-f32`: how far bf16 rounding alone
moves our pipeline, the floor the Rust-vs-Python profile is judged against.
Results: `artifacts/runpod/oracle/<tag>/oracle-<target>-diff/` (the stderr
table and `gpucheck-out/*.json`); the dumps themselves stay on the pods.

**With fv-lab** (ADR-0019 §19, accepted: its GPU check passed on `664473b`;
§20, accepted: its check passed on `4902297` and `7e513f6`, §20.7): the run on
fv-deploy's guards, for the targets that are cells of
the `oracle` tier: the nine tensor-diff targets, and the ten LTX clip-metric
targets (`ltx25-{i2v,kf,ref2v,a2v,a2v-i2v,retake,retake-v,retake-a,extend,a2v-guided}`,
the tier's extra cells, run when `--cells` names their arms; their ffmpeg /
ffprobe `[[metric]]` reports land in `oracle-<target>-frames/metrics.txt`,
fetched with `--fetch-tree`). `sfwan13` is the `oracle-r2` tier's cell
(ADR-0019 §21, accepted: `weights = "volume+r2"`, its tree `sfwan21-1.3b` R2-only
since 2026-10-13; `--family oracle-r2`); its upstream reference fetches the tree
from R2 onto the `fastvideo` pod's container disk (the step `r2:sfwan21-1.3b`,
180 GB, the R2 key by Runpod secret reference), and the runtime pod fetches it
into its merged weight root (§16):

```
./fv-lab oracle --sha <7> --cells <arms>          # the plan: both pods' bodies, no key
RUNPOD_API_KEY=… ./fv-lab oracle --sha <7> --cells <arms> --yes
```

`--cells` names arms (every arm of `oracle-<target>` for a whole target,
e.g. `oracle-fasth3-4step-vsa,oracle-fasth3-4step-vsa-diff,…`). It brings up
one upstream pod per stack of `lab/upstream.toml` that makes a selected
target (the stack's image at `--upstream-image-tag`, default `latest`
pinned to its digest; its host-RAM floor, 192 GB for the FastVideo stack,
below), waits for every selected reference (keeping the pods alive with
`keepalive.bin`): a reference is served when its `ORACLE_DONE` **and**
`oracle-dump.tar` exist; `ORACLE_DONE` alone (the cell ended without a dump)
makes the target missing at once, with its `cell.json` exit, and when no
reference is served the upstream pods are released, no runtime pod is made and
the run fails. Then it runs the tier's runtime pod (`fv-lab
pod up --wait` with `FV_ORACLE_URL` set to the serving pods) and fetches and
deletes the upstream pods when the runtime pod has every reference, when no
runtime pod is ready within `--stock-wait-s` (2,100 s), 1,800 s after the runtime
pod is ready without `ORACLE_REFS_DONE`, or on any failure (an interrupt deletes
them without the fetch).
Results: `artifacts/runpod/oracle/<tag>/` as above and
`artifacts/runpod/upstream/<tag>/` (the reference run, without dumps or
clips). `--url-file` / `--hold-upstream` let another reader (the GPU check's
script side) use the same reference.
**The LTX references need a Hub token.** `weights:ltx25` / `weights:ltx25-dev`
range-read the gated `Lightricks/LTX-2.5`; the `sol-ltx25` pod gets `HF_TOKEN`
as the Runpod secret reference `{{ RUNPOD_SECRET_fv_hf_token }}` (`hub_token =
true` in `lab/upstream.toml`; `runpod-http.sh upstream` does the same for those
steps). The owner creates that secret once: a read token of an account that
accepted the LTX-2.5 licence (docs/ops/runpod-secrets.md). Without it every
LTX reference is missing (ADR-0019 §20.7, "First attempt"); the upstream
`box.txt` line `hf_token=…` says where the pod's token came from.
For a clip-metric target add `--fetch-tree --fetch-skip '/frames/'`: the
report and the clip copies (`ours.mp4`, `own*.mp4`, `reference.mp4`) are files
of the run directory, not of the default fetch's summaries; the report is in
`live.log` too, its lines prefixed `[<target>-frames]`, as the script's.

Pass: step-1 per-block rel-L2 at bf16-rounding level (~2e-3) growing smoothly
with depth, no block where it jumps. A jump is bisected with the block's op
dumps (`FASTVIDEO_DUMP_OPS=<i>`): the first op whose rel-L2 leaves the bf16
floor is the divergent one.

## Two flows: live and R2-staged (`fv-lab oracle --via live|r2`)

Owner decision 2026-12-01 ("support both oracle flows", ADR-0019 §24, decision-log
`FVID-2026-12-01-oracle-two-flows`). Both start the same upstream stack and the same
runtime tier; they differ in how the reference reaches the runtime pod.

| | `--via live` (default) | `--via r2` |
|---|---|---|
| reference | served over HTTP by the upstream pod (`FV_ORACLE_URL`), which stays up on the driver's keepalive until the runtime pod has fetched it | published by the upstream pod into the oracle references' R2 bucket `fv-oracle-refs`, the pod released at once; the runtime pod fetches it from there (`FV_ORACLE_R2=<up7>`) |
| hosts | two at once (upstream and runtime), within minutes of each other; `--capacity-wait-s` retries the runtime create meanwhile | one at a time: the upstream pod ends before the runtime pod is created |
| reuse | none: every run makes the reference again | a published reference is reused and no upstream pod is created; `--refresh-reference` refuses it instead (the same `up_sha` is the same reference and is never overwritten: a new reference needs a new `--up-sha`) |
| when | stock is plentiful, or the reference changes with every commit of the upstream scripts | stock is one host at a time (2026-12-01), or the same reference is measured against many runtime commits |
| needs | nothing beyond today | the references' own R2 key (read and write, scoped to `fv-oracle-refs`) as the Runpod secrets `fv_oracle_r2_access_key_id` / `fv_oracle_r2_secret_access_key` (`docs/ops/runpod-secrets.md`); without them the publish step fails ("no oracle R2 key", or "R2 write refused (HTTP 403)" for a key that cannot write) and the run stops before the runtime pod |

**The R2 layout.** A reference is the two-file tree `oracle/<target>/<up7>` at revision `<up7>` in the bucket
`fv-oracle-refs` (owner decision 2026-12-02: its own bucket and key, not `fv-weights`; `FV_ORACLE_R2_BUCKET` in the
driver's environment changes the name, never to `fv-weights`; layout and add-only rules as `docs/ops/r2-weights.md` §2): `oracle-dump.tar` (what the upstream pod serves over HTTP in the live flow) and
`reference.json` (`target`, `up_sha7`, `image` (the upstream image reference), `dump_sha256`, `dump_bytes`,
`written`, `pod`). It is published by `scripts/gpu/upstream/pod.sh`'s step `r2up:<target>@<up7>` with
`r2-weights.py publish-dir`, so it has the trees' guarantees: every part sha-verified on the way up, the manifest
written last with `If-None-Match: *`, nothing overwritten, a published manifest left alone. The runtime pod
(`FV_ORACLE_R2=<up7>`, a tier whose pod has the R2 tools: `weights = "r2"` or `"volume+r2"`; the pod carries the
oracle key as well, from the same secrets) fetches it with `r2-weights.py --key-prefix FV_ORACLE_R2 plan` + `r2-fetch.py` (sha-verified) into `<scratch>/oracle-r2`, unpacks the tar into `{ref}` and keeps
`reference.json` beside it. The step's result is `oracle-<target>/r2up.json` in the upstream run directory, which
the driver reads; the reuse check from the driver's host needs the oracle key in its environment
(`FV_ORACLE_R2_ACCESS_KEY_ID` / `FV_ORACLE_R2_SECRET_ACCESS_KEY`, the weights' key does not do), else the upstream pod
is created and its step finds the published manifest itself (seconds). Neither side ever uses the weights' read-only key
(`fv_r2_*`) for references, and the oracle key reaches no weight tree.

```sh
./fv-lab oracle --via r2 --family wan-oracle-r2 --sha <7> \
  --cells wan5b-oracle,wan5b-oracle-diff,wan5b-oracle-exact,wan5b-oracle-exact-diff \
  --capacity-wait-s 1800 --stock-wait-s 2700 --yes
```

## Upstream cells: host RAM

On 2026-10-26 the `fasth3-4step-vsa` reference (same image, FastVideo
e90be598, same argv as 2026-09-29) failed on an RTX PRO 6000 in EU-RO-1 at
402 s with only "WorkerMultiprocProc initialization failed ... See stack
trace for root cause." The parent raises that text, with no worker error, when the
worker's ready pipe closes and the worker sent nothing (`wait_for_ready`'s
`EOFError` branch). A worker that raises sends its traceback up that pipe.
A fatal native signal makes `faulthandler` print a stack dump. Neither
happened, so the worker was killed with SIGKILL. The worker logged
"Converting transformer to LoRA Transformer" and never "Converted N layers",
so it died in `_convert_one_transformer`. There, every wrapped linear keeps a
host copy of its base weight (`BaseLayerWithLoRA.cpu_weight =
weight.to("cpu")`, about 70 GB for the 35B DiT). That copy comes on top of the
pinned, CPU-offloaded text encoder (about 66 GB). The leading suspect is the pod's
cgroup OOM killer. The 2026-09 runs' host (EUR-IS-1) had 1511 GB, and this one had
755 GB with the same GPU and driver (595.91.07). Our pod body never set
`minRAMPerGPU`, so it got Runpod's default floor (8 GB per GPU). The RAM a pod
actually gets is then whatever share Runpod gives it on that host.

What records it now. All memory figures come from the pod's own memory
cgroup, resolved from `/proc/self/cgroup`. `box.txt` records the version and
path used (`cgroup=v2 /sys/fs/cgroup ...`), so a null field can be traced, and
`pod_ram_limit_mib`, the cgroup limit rather than `free`'s host total. Each
cell's `cell.json` has:

- `peak_ram_mib`: the cell's peak process memory, sampled each second into
  `mem.log`. It is anon + shmem on v2 and total_rss + total_shmem on v1, so
  pinned memory is included. Page cache is left out: a cell that reads 140 GB
  of weights fills the cache up to the limit with no risk of an OOM kill.
- `ram_limit_mib`.
- `pod_peak_mib_cumulative`: the cgroup's exact peak (v2 `memory.peak`, v1
  `memory.max_usage_in_bytes`). It covers the whole pod life so far, not this
  cell, and includes page cache.
- `oom_kills`: the processes the kernel OOM-killed during the cell, from
  `memory.events`.

On a start failure, `bench_fastvideo.py` writes each worker's exit code to
`result.json` `worker_exits` and to stderr (-9 = SIGKILL).
`FV_MIN_RAM_GB=<n>` (a whole number) makes `runpod-http.sh` ask for
`minRAMPerGPU: n`, and the driver log prints the RAM the pod was given
(`memoryInGb`). None of this changes the reference's arguments or numerics.

**The rerun (2026-10-26, run `55fa19a-10260558`).** It used the same image, the
same steps and `FV_MIN_RAM_GB=192`, in EU-RO-1 on `bz0ofkfx45`. Runpod gave the
pod 283 GB and 28 vCPUs on a 2267 GB host, and `box.txt` recorded
`pod_ram_limit_mib=269889`. The `oracle-fasth3-4step-vsa` cell passed:

- exit 0 in 487 s;
- `oom_kills` 0;
- `peak_smi_mib` 86171;
- `generation_time_s` 59.35 and `peak_memory_mb` 84160.95, the same as the
  2026-09-29 reference;
- a 1.3 GB dump.

This run predates the page-cache fix (head `55fa19a`). Its `peak_ram_mib`
(269885) was then `memory.current`, page cache included, which is why it
equals the limit. It is not a measure of what the processes used.

The failed run (`f93a961-10260534`) had no RAM floor and ran on a 755 GB host.
Its pod limit was not recorded. So the evidence strongly supports host-RAM
starvation (an OOM kill during the LoRA conversion), but does not prove it.

**The setting:** run upstream H3 LoRA cells (`oracle:fasth3-4step-*`,
`cells:fv-fasth3-4step-*`) with `FV_MIN_RAM_GB=192`. `runpod-http.sh upstream`
reads it from the caller's environment (as `scripts/gpu/oracle.sh` passed it on
until it went, ADR-0019 §22.20), so set it there. The command in ADR-0019 §15.7
does. `fv-lab oracle` takes it from `lab/upstream.toml`: the `fastvideo`
stack's `min_ram_gb = 192`.

## Results: H3 turbo on H100 with the datacenter VSA kernel (2026-09-29)

Target `fasth3-4step-vsa`, runtime f9be674 (WP-D). The reference was run
by `runpod-http.sh upstream` (image `fastvideo-rs-upstream-fastvideo:latest`)
on an **RTX PRO 6000**, because that image is built for sm_120 only
(`TORCH_CUDA_ARCH_LIST=12.0`); on an H100 it fails in the first forward
with `CUDA error: an illegal instruction`. Ours ran injected on one **H100
SXM** in two arms on the same pod, `FASTVIDEO_VSA_KERNEL=tma2` (mma.sync)
and the default `dc` (wgmma KV-tile-list kernel). The dump was trimmed to the
injected inputs, all step latents and velocities, 13 step-1 blocks and the
block 0 / 47 attention ops.

| rel-L2 vs reference | tma2 | dc |
|---|---:|---:|
| step-1 blocks 0 / 1 / 12 / 24 / 49 | 8.4e-4 / 3.9e-3 / 5.9e-3 / 1.48e-2 / 0.331 | 8.4e-4 / 3.9e-3 / 5.9e-3 / 1.51e-2 / 0.326 |
| latents after steps 1 / 2 / 3 / 4 | 6.5e-3 / 2.21e-2 / 7.36e-2 / 0.387 | 6.2e-3 / 2.03e-2 / 6.92e-2 / 0.375 |
| clip PSNR / SSIM / LPIPS | 19.17 dB / 0.691 / 0.238 | 19.73 dB / 0.699 / 0.236 |

The tma2 arm matches the 2026-09-26 RTX PRO 6000 profile below, and dc is
at or below it everywhere. Details and contact sheets:
`docs/perf/datacenter-profile.md` "WP-D results", `artifacts/perf/wp-d/oracle/`.

## Results: H3 (2026-09-26, RTX PRO 6000, runtime f49db62 / 5312e4b / b1226e9)

Reference: FastVideo e90be59, strict eager route, 768x1344x124, the matrix
prompt, seed 1024. rel-L2 of ours against the reference.

Inputs: noise injected exactly (0), video/audio sigmas and timesteps equal
(0). Our Qwen hidden states vs FastVideo's: 1.29e-2 (then the reference's are
injected). Refined text: 8.2e-3. Packed DiT input: 3.2e-3. RoPE tables:
1.0e-3 / 1.4e-3 (the reference rounds cos/sin to bf16; ours are f32). AdaLN
rows (dense run, after the dump fix): 3e-5 to 1e-4.

Step-1 block outputs:

| block | 8-step VSA 0.8 | 4-step VSA 0.9 | 4-step dense |
|---|---|---|---|
| 0 | 4.8e-3 | 8.2e-4 | 4.1e-3 |
| 1 | 5.9e-3 | 3.9e-3 | 3.8e-3 |
| 12 | 5.3e-3 | 5.9e-3 | 4.4e-3 |
| 17 | 4.2e-3 | 7.1e-3 | 6.1e-3 |
| 18 | 5.8e-3 | 1.35e-2 | 6.5e-3 |
| 24 | 9.0e-3 | 1.53e-2 | 8.3e-3 |
| 30 | 3.9e-2 | 4.7e-2 | 3.1e-2 |
| 36 | 9.0e-2 | 1.23e-1 | 8.9e-2 |
| 42 | 1.73e-1 | 2.24e-1 | 1.52e-1 |
| 48 | 3.28e-1 | 4.54e-1 | 1.43e-1 |
| 49 | 2.54e-1 | 3.56e-1 | 9.3e-2 |

Inside blocks 0, 1, 24, 47 (attention in/out, residual, FFN in/out) no op
leaves its input's error level: each propagates what it is given.

Video latents after each step:

| step | 8-step VSA | 4-step VSA | 4-step dense |
|---|---|---|---|
| 1 | 3.4e-3 | 7.2e-3 | 2.2e-3 |
| 2 | 1.04e-2 | 2.49e-2 | 2.33e-2 |
| 3 | 1.99e-2 | 8.46e-2 | 8.13e-2 |
| 4 | 3.55e-2 | 4.35e-1 | 4.35e-1 |
| 5 | 6.37e-2 | | |
| 6 | 1.22e-1 | | |
| 7 | 2.67e-1 | | |
| 8 | 5.26e-1 | | |

First reading: from about block 25 the difference grows ~15% per block to
0.15 (dense) to 0.45 (VSA), and the final latents differ by 0.4-0.5. The
dense control grows the same way, so VSA's tile selection is not the cause,
and no single op diverges.

### The controls (runtime b1226e9, upstream 78729d6)

The same injected inputs, three runs of the 8-step checkpoint: ours bf16
(the default), ours with f32 activations (`FASTVIDEO_BF16_ACT=0`), and the
reference (bf16 throughout). Pairwise rel-L2, VSA 0.8:

| | ours-bf16 vs ref | ours-f32 vs ref | **ours-bf16 vs ours-f32** |
|---|---|---|---|
| block 0 | 4.8e-3 | 5.2e-3 | 1.0e-3 |
| block 12 | 5.3e-3 | 5.1e-3 | 5.0e-3 |
| block 24 | 9.0e-3 | 1.75e-2 | 1.30e-2 |
| block 30 | 3.9e-2 | 4.1e-2 | 2.5e-2 |
| block 36 | 9.0e-2 | 9.3e-2 | 8.7e-2 |
| block 42 | 1.73e-1 | 1.70e-1 | 1.58e-1 |
| block 48 | 3.28e-1 | 3.02e-1 | 2.68e-1 |
| velocity, step 1 | 1.73e-1 | 1.58e-1 | 1.34e-1 |
| latents, step 4 | 3.5e-2 | 4.0e-2 | 3.4e-2 |
| latents, step 8 | 5.26e-1 | 5.78e-1 | 4.83e-1 |

At VSA sparsity 0 on both sides (every tile, gated compression kept):

| | ours-bf16 vs ref | ours-f32 vs ref | ours-bf16 vs ours-f32 |
|---|---|---|---|
| block 24 | 8.6e-3 | 1.39e-2 | 1.22e-2 |
| block 36 | 7.1e-2 | 7.2e-2 | 6.2e-2 |
| block 48 | 2.80e-1 | 2.68e-1 | 2.46e-1 |
| latents, step 8 | 3.74e-1 | 3.45e-1 | 3.60e-1 |

**Root cause: bf16 rounding amplified by depth, not a systematic
difference.** Our own pipeline, run in bf16 and in f32 from bit-identical
inputs, parts by as much as ours parts from the reference, block for block
(block 48: 0.27 vs 0.33; final latents 0.48 vs 0.53), and ours in f32 is no
closer to the reference than ours in bf16. The three runs are roughly
equidistant: three rounding paths of one chaotic function, with no
systematic offset for a bisect to find. Sparsity 0 lowers all three pairs
alike (final latents 0.35-0.37): part of the VSA level is top-k tile flips,
which rounding noise triggers, and it is shared. Late H3 blocks amplify any
perturbation ~15% per block (residual outliers reach 4e4 by block 34, and
every block renormalizes them), so the ~2e-3 target cannot be met by any
two implementations of this model that round differently. No fix on our side.

Verdict: **H3 matches the reference to the model's own bf16/f32 noise floor**
(the strict criterion of "~2e-3 flat" does not hold even for our pipeline
against itself).

## LTX-2.5 distilled two-stage, 512p (sol-engine gpu_infer.py, bf16 pipeline)

Reference: Lightricks/LTX-2 fd4ded7 driven by sol-engine's RTX5090
`gpu_infer.py`, 768x512x121, packs rebuilt from the Diffusers copy
(`RECON_ACCEPT_MISMATCH=1`: the two mismatched packs keep the Diffusers
bytes our port loads). Injected: all 18 seeded `torch.randn` draws (initial
noise, 14 ancestral draws, stage-2 renoise), both text contexts, and the
stage-2 entry state.

| | dense stage 2 | Sol stage 2 |
|---|---|---|
| s1 block 0 / 12 / 24 (video) | 3.3e-3 / 4.2e-3 / 5.4e-3 | same run |
| s1 block 36 / 42 / 44 / 47 | 1.7e-2 / 4.5e-2 / 8.7e-2 / 2.3e-2 | same |
| s1 audio block 0 / 24 / 47 | 3.6e-3 / 6.1e-3 / 3.4e-2 | same |
| s1 velocity step 1 | 4.1e-2 | same |
| s1 latents steps 1-8 | 9e-4, 1.4e-3, 1.8e-3, 2.2e-3, 7.1e-3, 7.5e-2, 0.25, 0.34 | same |
| s2 block 0 / 24 / 36 / 47 (video) | 2.9e-3 / 5.0e-3 / 1.7e-2 / 1.5e-2 | 2.9e-3 / 8.7e-3 / 2.9e-2 / 2.3e-2 |
| s2 latents steps 1-3 | 1.3e-2, 4.8e-2, 8.0e-2 | 1.8e-2, 7.4e-2, 0.125 |

Stage 1 is identical in both arms (the arms differ only in stage 2). The
stage-1 "jump" at step 6 follows the schedule, not the model: steps 1-4 move
sigma by 0.006 each (1.0 to 0.975), so the state barely changes whatever the
velocity, and step 6 (0.909 to 0.725) is the first large step. The
per-forward difference is the step-1 velocity, 4e-2, against 1.3-1.7e-1 for
H3. Block profiles grow smoothly with no jump. Sol stage 2 runs upstream
(141 Sol kernel calls; `tvm_ffi` is present in the sol-ltx25 image) and adds
the expected top-k-selection spread on top of dense.

The f32 noise floor (dense stage 2, `FV_ORACLE_F32=1`):

| | ours-bf16 vs ref | ours-f32 vs ref | **ours-bf16 vs ours-f32** |
|---|---|---|---|
| s1 block 0 / 12 / 24 | 3.3e-3 / 4.2e-3 / 5.4e-3 | 4.0e-3 / 7.3e-3 / 1.1e-2 | 4.4e-3 / 7.1e-3 / 1.0e-2 |
| s1 block 36 / 44 / 47 | 1.7e-2 / 8.7e-2 / 2.3e-2 | 4.5e-2 / 1.22e-1 / 3.4e-2 | 4.2e-2 / 1.23e-1 / 3.2e-2 |
| s1 velocity step 1 | 4.1e-2 | 5.2e-2 | 4.7e-2 |
| s1 latents step 5 / 6 / 8 | 7.1e-3 / 7.5e-2 / 0.34 | 7.6e-3 / 8.5e-2 / 0.37 | 8.8e-3 / 0.10 / 0.44 |
| s2 block 24 / 36 / 47 | 5.0e-3 / 1.7e-2 / 1.5e-2 | 1.2e-2 / 3.5e-2 / 2.5e-2 | 1.2e-2 / 3.4e-2 / 2.4e-2 |
| s2 latents step 1 / 3 | 1.3e-2 / 8.0e-2 | 1.8e-2 / 0.106 | 1.9e-2 / 0.117 |

Verdict: **LTX-2.5 passes.** Our bf16 run is closer to the reference than to
our own f32 run at every block and step (typically by 2x in the blocks):
it reproduces the reference's bf16 rounding points, and what is left is
below the model's bf16/f32 noise floor. No fix needed.

Found, outside the denoiser: **our text contexts differed from the
reference's by 0.34 (video) and 0.27 (audio) rel-L2**, with the same weights
on both sides (the rebuilt packs keep the Diffusers bytes). That run injected
them away. The text path is fixed now (next section).

### LTX-2.5 text path (runtime 6925e27, upstream 78729d6)

Cause: our Gemma-4-12B was Gemma 3's layer with Gemma 4's shapes. What the
reference runs is transformers' `Gemma4UnifiedText*`
(`models/gemma4_unified/modeling_gemma4_unified.py`, called from
`ltx_core/text_encoders/gemma/encoders/base_encoder.py:59-71`), and it differs
from Gemma 3 in six ways. The reference's own buffers confirm each one
(`oracle_meta.json` `gemma`):

| | Gemma 3 (what we ran) | Gemma 4 (reference) |
|---|---|---|
| RMSNorm | `x·(1+w)` | `x·w` (layer-0 norm weights average 19 / 0.86 / 7.8 / 1.7) |
| softmax scale | 256^-0.5 | 1 (`self.scaling = 1.0`) |
| V | raw | RMS-normed per head, no weight (`v_norm`) |
| layer output | as is | `*= layer_scalar` (0.60 / 0.05 alternating) |
| V projection | own `v_proj` | `k_proj` on full-attention layers only; sliding layers keep `v_proj` |
| full-attention RoPE | θ=1e6, positions ÷ 8, rotating the first 128 channels | `proportional`: no factor, a 512-wide table with 64 of 256 angles non-zero, so `rotate_half` pairs `(k, k+256)` |

Also: a `<bos>` is prepended when the tokenizer's post-processor adds none
(`tokenizer.py:44-46`). Our ids were already identical here.
The rest was already right: left padding to 1024, positions `0..1023` across
the padding, all 49 states, per-token RMS, the `sqrt(out/3840)` rescale, the
biased aggregate embeds (`feature_extractor.py:111-192`), the right-pad sort,
the registers, and the 8-layer gated connectors (`embeddings_processor.py`,
`embeddings_connector.py`).

After the fix, rel-L2 of ours against the reference, by stage (the
`text_*` dumps):

| stage | rel-L2 |
|---|---|
| input ids, attention mask | 0 |
| hidden 0 (embeddings) / 1 / 2 | 1.7e-3 / 5.5e-3 / 5.9e-3 |
| hidden 5 / 6 (first full layer) / 7 | 8.9e-3 / 1.0e-2 / 1.1e-2 |
| hidden 12 / 24 / 36 / 47 / 48 | 1.2e-2 / 1.1e-2 / 9.4e-3 / 4.0e-3 / 3.5e-3 |
| aggregate embeds (video / audio) | 1.5e-2 / 1.0e-2 |
| **contexts (video / audio)** | **5.9e-3 / 6.0e-3** (were 0.34 / 0.27) |

End to end, with the noise injected and our own contexts
(`FV_ORACLE_OWN_TEXT=1`, `FASTVIDEO_INJECT_TEXT=0`), dense stage 2:

| | text injected | our text | ours: own text vs injected |
|---|---|---|---|
| s1 velocity step 1 | 4.1e-2 | 5.0e-2 | 4.5e-2 |
| s1 latents step 1 / 8 | 8.9e-4 / 0.34 | 1.0e-3 / 0.36 | 9.4e-4 / 0.32 |
| s2 latents step 3 | 8.0e-2 | 7.5e-2 | 7.6e-2 |

The own-text arm lands where the text-injected one does, within the
pipeline's bf16/f32 floor (s1 step 8: 0.44; s2 step 3: 0.117). The
`a_gemma4_model_matches_the_transformers_formulas` host test (llm.rs) pins the
layer. Reverting any one of proportional RoPE, `v_norm` or `layer_scalar` on
its own fails it.

Not compared: 4K (not run, to save budget; the 512p profiles show no
resolution-specific hazard), and our upsampler in isolation (`s2_upsampled`,
0.35, inherits stage 1's 0.34).

## LTX-2.5 image conditioning (I2V and keyframes, serve E5 / E9)

Reference: the same sol-engine / Lightricks/LTX-2 `fd4ded7` driver with
`--image PATH FRAME_IDX STRENGTH` (docs/ports/ltx25.md "Image
conditioning"), 768x512x121, dense stage 2, the matrix prompt, seed 1024.
`ltx25-i2v`: the TI2V beach fixture at frame 0. `ltx25-kf`: the same at
frame 0 plus its 1.35x zoom at pixel frame 120 (an appended keyframe block).
Runs: runtime 82ce54a / 0ead025, upstream `sol-ltx25:latest` with the scripts
at the same shas, RTX PRO 6000 (EUR-IS-1), 2026-09-28. Injected as for T2V
(noise, text), plus the conditioning (three arms, below). rel-L2 of ours
against the reference.

**Denoiser under conditioning** (the reference's conditioning latents
injected; this isolates the per-token timesteps, the appended keyframe tokens
and their RoPE, and the masked samplers):

| | ltx25-i2v | ltx25-kf | T2V 512p dense (above) |
|---|---|---|---|
| s1 block 0 / 24 / 47 (step 1) | 5.1e-3 / 7.9e-3 / 2.5e-2 | 3.4e-3 / 6.9e-3 / 1.0e-2 | 3.3e-3 / 5.4e-3 / 2.3e-2 |
| s1 latents steps 1-4 | 1.0e-3 … 2.3e-3 | 6.5e-4 … 1.3e-3 | 9e-4 … 2.2e-3 |
| s1 latents steps 5 / 6 / 7 / 8 | 7.8e-3 / 3.5e-2 / 0.10 / 0.16 | 2.4e-3 / 5.7e-3 / 1.8e-2 / 3.0e-2 | 7.1e-3 / 7.5e-2 / 0.25 / 0.34 |
| s2 block 0 / 24 / 47 (step 1) | 2.3e-3 / 6.5e-3 / 8.9e-3 | 1.8e-3 / 7.0e-3 / 6.8e-3 | 2.9e-3 / 5.0e-3 / 1.5e-2 |
| s2 latents steps 1 / 2 / 3 | 6.8e-3 / 2.0e-2 / 3.6e-2 | 3.6e-3 / 7.9e-3 / 1.3e-2 | 1.3e-2 / 4.8e-2 / 8.0e-2 |
| stage-1 / stage-2 entry state | 0 / 0 | 0 / 0 (1632 = 1536 grid + 96 appended rows) | |

Both are at or below the T2V profile at every step (the pinned frames anchor
the trajectory), with no block where the error jumps. The keyframe run
matches the reference's appended-token layout exactly (row counts and the
entry states are identical).

**Encoder and preprocessing:**

| | s1 (384x256) | s2 (768x512) |
|---|---|---|
| preprocessed pixels (CRF re-encode + resize) | 1.2e-2 | 1.2e-2 |
| conditioning latent, reference pixels injected (`-ownenc`: our encoder alone, f32 vs the reference's bf16) | 1.5e-2 | 1.7e-2 |
| conditioning latent, all ours (`-ownimg`) | 8.2e-2 | 0.14 |

The encoder is at the bf16 floor. The rest of the end-to-end latent gap is
the H.264 re-encode: our `ffmpeg` CLI libx264 and PyAV's libx264 / swscale
give pixels 1.2e-2 apart (max 0.06, about 7/255), and the one-frame CRF
round trip is not bit-reproducible across builds. End to end (`-ownimg`)
the final latents are 5.5e-2 (i2v) and 5.1e-2 (kf) from the reference.

**Frame fidelity** (the pinned output frames against the conditioning
images, cover + center crop to 768x512, ffmpeg SSIM / PSNR):

| | ours (reference latents) | ours end to end | reference |
|---|---|---|---|
| i2v frame 0 | 0.9666 / 39.46 dB | 0.9668 / 39.59 dB | 0.9661 / 39.25 dB |
| kf frame 0 | 0.9658 / 39.38 dB | 0.9659 / 39.49 dB | 0.9655 / 39.16 dB |
| kf frame 120 (last) | 0.9691 / 40.14 dB | 0.9689 / 40.13 dB | 0.9685 / 39.91 dB |

Verdict: **E5 and E9 pass.** The conditioned denoiser matches the reference
to its bf16 floor, the encoder too, and the pinned frames are as faithful to
the images as the reference's. Timings (ours, RTX PRO 6000, 512p, warm
weights): image preprocessing + encode for both stages 1.7-2.3 s,
denoise 10.8-12.5 s.

## LTX-2.5 reference-to-video (Ingredients IC-LoRA)

Reference: Lightricks/LTX-2 `fd4ded7` `python -m ltx_pipelines.ic_lora`
(`ICLoraPipeline`) with `--lora ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors
1.0 --video-conditioning reference.mov 1.0 --offload cpu`, 1536x896x121 at
24 fps (stage 1 at the LoRA's 768x448 bucket), seed 1024, the reference-sheet
prompt of `scripts/gpu/upstream/oracle.sh` (`LTX_REF_PROMPT`). The reference
clip is `scripts/gpu/fixtures/ltx-ref-sheet-768x448.png` looped into 121
lossless PNG frames (QuickTime), so upstream decodes the sheet's exact pixels.
Target `ltx25-ref2v`; ours: `fv-gpucheck ltx2 gen --two-stage --dense-stage2
--reference <sheet> --ic-lora <file>`. Run 2026-09-28, runtime and scripts at
`b38a408`, upstream `sol-ltx25:latest`, both on H100 80GB HBM3 in US-CA-2 on the
US volume `s2k01690bi`. Injected as for T2V (noise, text); the main arm also
injects the reference latent, `-ownimg` preprocesses and encodes the sheet
on our own. Stage 2 starts from the reference's entry state
(`FASTVIDEO_INJECT_STAGE2`, as every LTX target), so the stage-2 rows and the
clip metrics measure stage 2 and the decode alone.

Layout: identical. The reference latent is `[1, 128, 16, 14, 24]` upstream
(5376 tokens, downscale 1 and temporal scale 1 from the LoRA metadata), the
stage-1 sequence 10752 = 5376 grid + 5376 reference rows, the noise draws
`[1, 10752, 128]` then audio then the stage-2 renoise; ours attached all 480
LoRA pairs (every block's attn1 / attn2 q/k/v/out and FF).

| | main (reference latent injected) | -ownimg (all ours) |
|---|---|---|
| reference pixels (sheet, 768x448) | 1.6e-6 | 1.6e-6 |
| reference latent (our f32 encoder vs their bf16) | 1.7e-2 (ours, dumped) | 1.7e-2 |
| s1 step-0 input | 0 | 1.3e-2 (the reference rows) |
| s1 block 0 / 12 / 24 / 36 / 47 (step 1) | 2.1e-3 / 5.5e-3 / 1.7e-2 / 4.1e-2 / 3.5e-2 | |
| s1 latents steps 1-4 | 7.4e-4 … 1.8e-3 | 1.3e-2 (the reference rows' offset) |
| s1 latents steps 5 / 6 / 7 / 8 | 9.8e-3 / 5.9e-2 / 0.17 / 0.31 | 1.7e-2 / 5.7e-2 / 0.16 / 0.30 |
| s2 block 0 / 24 / 47 (step 1) | 2.4e-3 / 6.2e-3 / 1.6e-2 | same |
| s2 latents steps 1 / 2 / 3 | 1.2e-2 / 5.6e-2 / 0.10 | same |
| decoded clip vs the reference's (121 frames) | SSIM 0.982, PSNR 38.9 dB (min 32.2) | same |

Reading: the conditioned stage 1 with the LoRA fused starts at the bf16
floor (block 0 2.1e-3, the T2V 512p dense row above has 3.3e-3) and its
latents follow the T2V profile (T2V 512p dense: 9e-4 … 2.2e-3, then 7.1e-3 /
7.5e-2 / 0.25 / 0.34): the 8-step distilled stage 1 amplifies bf16 noise in
its last three steps, here as there. One difference from T2V: at step 1 the
video blocks 25-33 rise to 6e-2 … 0.12 (max-abs outliers up to ~830 in the
strided rows) and fall back to 3.5e-2 by block 47, while stage 2 (same
weights without the LoRA and without the reference) stays smooth. The
likeliest cause is the large-magnitude activations of the clean (timestep 0)
reference rows under the fused weights, where our single-rounding fuse and
upstream's double bf16 rounding differ by an ulp; it was not isolated
further (the GPU budget of this run). The encoder is at the bf16 floor, as
for I2V (1.5e-2 there), and preprocessing is exact. Stage 2 and the decode
match as for T2V. Verdict: **pass** at the bf16 floor, with the stage-1
mid-block bump noted.

Timings (ours, H100, warm steps): stage 1 about 1.0 s per step at 10752
tokens (the reference doubles the sequence), stage 2 1.8-2.1 s per step at
21504, upsample 2.8 s, decode 1.6 s; the IC-LoRA fuse 0.20 s and unfuse
0.10 s. Device memory 64 GiB live (the DiT with the kept base of the 480
LoRA linears is 61.8 GiB), peak 70 GiB. Upstream (`--offload cpu`) ran the
cell in 116 s, peak 9.3 GiB. Spend: upstream pod 13 min, runtime pod 8 min.

## LTX-2.5 audio-to-video (avatar P0, 2026-09-29)

Reference: Lightricks/LTX-2 `fd4ded7`. Upstream's audio-to-video pipeline,
`A2VidPipelineTwoStage` (`a2vid_two_stage.py`), runs the dev transformer
with guidance at stage 1; the weights we serve are the distilled
transformer. The reference here is therefore `DistilledPipeline` with
`a2vid_two_stage.py`'s audio handling put in line for line
(`scripts/gpu/upstream/ltx25_a2v.py`, through sol-engine's `gpu_infer.py` as
every LTX target): `decode_audio_from_file(…, max_duration=num_frames/fps)`,
`AudioConditioner` + `encode_audio`, the latent cut to `from_duration`, and
`ModalitySpec(frozen=True, noise_scale=0, initial_latent=…)` for the audio
on both stages; the output carries the input waveform. The faithful guided
path (`transformer_full/` and the multimodal guider) is served on `ltx-pro`
since 2026-09-29: "LTX-2.5 guided audio-to-video" below.

Targets `ltx25-a2v` (prompt only, a talking head) and `ltx25-a2v-i2v` (the
TI2V beach fixture at frame 0 + the same audio), 768x512x121, dense stage 2,
seed 1024, the speech fixture `scripts/gpu/fixtures/speech-flite-44k.flac`
(7.0 s, 44.1 kHz stereo FLAC synthesized with ffmpeg's flite filter, voice
`slt`; the clip uses its first 5.04 s). New dump names: `a2v_audio_wave`
(`[C, N]`, the decoded waveform) and `a2v_audio_latent` (`[L, 128]`, the
encoded latent as the DiT sees it); ours injects the reference's latent
(`FASTVIDEO_INJECT_COND=0` keeps ours) and encodes the reference's waveform
(`FASTVIDEO_INJECT_PIXELS=0` decodes ours). Arm `-ownaud` injects neither.
Run: runtime and scripts `320e25b`, upstream `sol-ltx25:latest`, both on
RTX PRO 6000 (EUR-IS-1, EU volume), 2026-09-29. rel-L2 of ours against the
reference; stage 2 starts from the reference's entry state as every LTX
target.

| | ltx25-a2v | -ownaud (all ours) | ltx25-a2v-i2v | i2v -ownaud |
|---|---|---|---|---|
| decoded waveform (222 338 samples x 2) | **0** | 0 | 0 | 0 |
| audio latent (126 x 128; our f32 encoder vs their bf16) | 7.5e-2 (cos 0.9972) | 7.5e-2 | 7.5e-2 | 7.5e-2 |
| audio state, every step, both stages | **0** (pinned; reference latent injected) | 7.5e-2 (= the latent) | 0 | 7.5e-2 |
| s1 video block 0 / 24 / 47 (step 1) | 3.9e-3 / 4.7e-3 / 2.3e-2 | 3.9e-3 / 5.3e-3 / 2.7e-2 | 4.5e-3 / 7.6e-3 / 2.1e-2 | 7.5e-3 / 2.4e-2 / 4.2e-2 |
| s1 audio block 0 / 24 / 47 (step 1) | 3.3e-3 / 1.0e-2 / 5.3e-3 | | | |
| s1 video velocity, step 1 | 3.7e-2 | 4.0e-2 | 4.3e-2 | 8.0e-2 |
| s1 video latents steps 1-4 | 9.0e-4 … 2.2e-3 | 9.2e-4 … 2.3e-3 | 9.8e-4 … 2.4e-3 | 1.6e-2 … 1.7e-2 (the image latent) |
| s1 video latents steps 5 / 6 / 7 / 8 | 7.2e-3 / 7.8e-2 / 0.27 / 0.39 | 9.3e-3 / 7.9e-2 / 0.27 / 0.38 | 7.3e-3 / 3.8e-2 / 9.6e-2 / 0.14 | 2.0e-2 / 4.1e-2 / 0.10 / 0.15 |
| s2 video block 0 / 24 / 47 (step 1) | 2.7e-3 / 6.1e-3 / 1.8e-2 | same | 2.6e-3 / 1.6e-2 / 1.0e-2 | same |
| s2 video latents steps 1 / 2 / 3 | 1.2e-2 / 4.8e-2 / 7.8e-2 | 1.2e-2 / 4.7e-2 / 7.7e-2 | 8.1e-3 / 2.3e-2 / 3.9e-2 | 1.1e-2 / 3.2e-2 / 5.6e-2 |
| image pixels / latent (s1, s2) | | | 1.2e-2 / 1.5e-2, 1.7e-2 | 1.2e-2 / 8.2e-2, 0.14 |
| decoded clip vs the reference's (121 frames) | SSIM 0.986, PSNR 40.5 dB (min 39.9) | | SSIM 0.988, PSNR 45.0 dB (min 41.1) | |
| pinned frame 0 vs the image (SSIM / PSNR) | | | 0.9671 / 39.53 dB (reference 0.9666 / 39.31) | 0.9672 / 39.62 dB |
| output audio | AAC 44.1 kHz stereo, the input's | same | same | same |

Reading:

- **The audio is conditioning, not generated, exactly as upstream**: the
  decoded waveform is bit-identical (the same cut, `round(5.0417·44100)` =
  222 338 samples, Python rounding), and the audio state never moves (0 at
  every step of both stages) while its noise is still drawn: the noise
  stream stayed aligned with the reference's (every `noise_seed*` draw
  replayed, stage-1 steps 1-4 at 9e-4 … 2.2e-3).
- **The denoiser under a frozen audio stream is at the bf16 floor**: video
  and audio blocks at step 1 are where T2V is (T2V 512p dense: video block 0
  / 24 / 47 = 3.3e-3 / 5.4e-3 / 2.3e-2), and the latents follow the T2V
  profile (T2V: 9e-4 … 2.2e-3, then 7.1e-3 / 7.5e-2 / 0.25 / 0.34; the late
  steps of the distilled stage 1 amplify bf16 noise, docs above). A wrong
  audio modulation (the audio sigma, or the video's a→v gate on the audio
  sigma) would show at block 0; it does not. With the image the profile is
  the I2V one (I2V: final s1 0.16, s2 3.6e-2).
- **Our audio encoder is 7.5e-2 from the reference's** (cosine 0.997, f32 on
  our side against bf16 upstream, resampler and mel on the host). It does
  not move the video: the `-ownaud` arm (our waveform decode and encode end
  to end) lands where the injected arm does at every step (s1 step 8 0.38
  vs 0.39, s2 step 3 7.7e-2 vs 7.8e-2). The encoder's own breakdown
  (resample, mel, the conv stack) was not isolated in this run.
- The image path is as in "LTX-2.5 image conditioning" (pixels 1.2e-2, the
  encoder at 1.5e-2 with the reference's pixels, 8.2e-2 end to end through
  the H.264 re-encode) and the pinned frame is as faithful to the image as
  the reference's.

The four runtime cells report exit 1: all their checks pass (121 frames at
24 fps, AAC 44.1 kHz stereo, finite latents) except `ltx2/gen.wav`, whose
expected size assumed the vocoder's 48 kHz output. The WAV was 889 396 B,
exactly the pass-through (44 + 222 338 x 2 x 2); the check now expects the
driving audio's size (not rerun on a GPU).

Verdict: **pass**, at the bf16 floor, with the audio encoder's 7.5e-2 noted
(it does not change the output). Timings (RTX PRO 6000, `--offload cpu` on
the reference): reference e2e 49.2 s (stage 1 18.7 s, stage 2 13.4 s); the
driving audio decode + encode on ours is a fraction of a second. Lip sync of
the served clips: docs/serve/e2e/ltx.md, "Audio-to-video". Spend: upstream
pod 35 min (15 min of image pull), runtime pod 9 min: $1.55.

## LTX-2.5 guided audio-to-video (2026-09-29)

Reference: Lightricks/LTX-2 `fd4ded7`, `python -m ltx_pipelines.a2vid_two_stage`
as published (`A2VidPipelineTwoStage`, scripts/gpu/upstream/oracle.sh
`oracle_ltx_a2v`), on the Lightricks/LTX-2.5 single-file packs rebuilt from
the volumes (upstream pod step `weights:ltx25-dev`): the dev transformer from
`ltx25-dev/transformer_full` (the Diffusers `transformer_full/` at `426936f`,
with the bundle's connectors; accepted mismatch on the connectors, as for the
distilled pack) and `loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors`,
which rebuilds **byte-exactly** (SHA-256 = the Hub's LFS oid) from the
Diffusers copy's tensors of the same names (the Diffusers copy adds the
connectors' LoRA, which upstream never applies). The CLI defaults of a
`model_version = 2.5.0` checkpoint (`LTX_2_4_PARAMS`): stage 1 30 steps on
`LTX2Scheduler` (shift at 4096 tokens, stretch to 0.1), the video guider CFG
3, STG 1 on block 28 (self-attention replaced by its value projection), the
isolated-modality pass (every a↔v cross-attention skipped) at 3, rescale 0.7,
the default negative prompt; the frozen audio's guider is neutral; one pass
per forward (`--max-batch-size 1`), Euler. Stage 2: the distilled LoRA fused
at 1.0 into the same dev DiT, 3 Euler steps, dense. `--offload cpu`.

Ours: `fv-gpucheck ltx2 gen --guided --dense-stage2 --audio … --two-stage
--dit weights/ltx25-dev/transformer_full` (`denoise_guided_cond`,
`Ltx2Perturbation`, `Ltx2Schedule::ltx_core`; the unfused DiT base kept in
pinned host memory and re-uploaded at each base ↔ fused switch). Target
`ltx25-a2v-guided`: the `ltx25-a2v` talking head (768x512x121, seed 1024,
`speech-flite-44k.flac`). New dump names: each pass's velocity
(`s1_video_vel_stepNN` = cond, `_uncond`, `_ptb`, `_mod`), the guided `x0`
(`s1_video_x0_stepNN`), the negative prompt's contexts
(`text_{video,audio}_ctx_neg`, injected like the positive ones). The
upstream CLI pipeline dumps no driving-audio waveform or latent, so our audio
latent is our own encoder's (7.5e-2 from theirs, cosine 0.997, as in "LTX-2.5
audio-to-video"); the `-ownaud` arm is therefore identical to the main one.
Run: runtime and scripts `fe45a1b`, upstream `sol-ltx25:latest` (scripts at
`fe45a1b`), both on RTX PRO 6000 (EUR-IS-1, EU volume). rel-L2 of ours
against the reference.

| | rel-L2 (cosine) |
|---|---|
| stage-1 sigmas (30 + terminal) | 4.0e-8 |
| text contexts, positive / negative (then injected) | 4.6e-3 / 5.5e-3 |
| audio state, every step, both stages | 7.5e-2 (the encoder; pinned) |
| s1 video block 0 / 1 / 24 / 47, cond pass, step 1 | 4.6e-3 / 2.5e-3 / 6.0e-3 / 3.8e-3 |
| s1 velocity step 1: cond / uncond / ptb / mod | 7.2e-3 / 9.3e-3 / 7.1e-3 / 7.0e-3 |
| s1 velocity step 10: cond / uncond / ptb / mod | 3.2e-2 / 2.7e-2 / 2.5e-2 / 2.7e-2 |
| s1 guided x0, steps 1 / 5 / 10 / 30 | 3.9e-2 / 5.9e-2 / 0.16 / 0.29 |
| s1 video latents, steps 1 / 2 / 5 / 10 | 6.2e-4 / 9.2e-4 / 1.8e-3 / 4.3e-3 |
| s1 video latents, steps 15 / 20 / 25 / 30 | 1.4e-2 / 5.2e-2 / 0.16 / 0.29 (cos 0.958) |
| s2 video block 0 / 24 / 47 (LoRA fused), step 1 | 2.9e-3 / 5.9e-3 / 2.3e-2 |
| s2 video latents, steps 1 / 2 / 3 | 1.0e-2 / 3.9e-2 / 6.5e-2 |
| decoded clip vs the reference's (121 frames) | SSIM 0.987, PSNR 40.5 dB (min 40.0) |
| output audio | AAC 44.1 kHz stereo, the input's (219 AAC frames on both) |

Reading:

- **Every pass is at the bf16 floor**: the four passes' velocities at step 1
  are 7.0e-3 to 9.3e-3 (the distilled A2V's single pass at the same sigma
  1.0: 3.7e-2), and the cond pass's blocks are where T2V's are (block 0 / 24 /
  47 = 3.3e-3 / 5.4e-3 / 2.3e-2 on the distilled 512p). The STG pass (block
  28's self-attention replaced by the value projection) and the modality pass
  (no a↔v attention anywhere) land with the cond pass: a wrong perturbation
  would put those two far off.
- **The guided `x0` amplifies the passes' error by the guidance weights**
  (`6·cond − 2·uncond − 1·ptb − 2·mod`, sum of magnitudes 11): 3.9e-2 at step
  1 from 7e-3 per pass, while the state moves by `dt·v` and stays at 6.2e-4.
  Over 30 guided steps the trajectory then drifts as a chaotic sampler does
  (4.3e-3 at step 10, 0.29 at the end; the distilled stage 1 ends at 0.39
  after 8 steps). The audio latent (our encoder, 7.5e-2) is a second source
  this run could not remove; the video blocks at step 1 show it does not move
  the first forward.
- **Stage 2 (the LoRA fused on the dev DiT) matches**: from the reference's
  entry state, 1.0e-2 / 3.9e-2 / 6.5e-2 over the 3 steps (the distilled
  pipeline: 1.2e-2 / 4.8e-2 / 7.8e-2), with 1 660 LoRA pairs attached (every
  pair of the single-file LoRA; the connectors' pairs are not applied, as
  upstream). The clip is as close to the reference's as the distilled A2V's
  was (SSIM 0.986, 40.5 dB).

Verdict: **pass** at the bf16 floor per pass, with the guided stage-1
trajectory's late drift (0.29, cosine 0.958 at step 30) noted. The only
failing check of the runtime cell was `gen.latents_finite`, which expected
the distilled 8 + 3 steps (33 were run; the check now counts the guided
stage 1).

Timings (RTX PRO 6000, 768x512x121): ours stage 1 30 steps × 4 passes in
21.2 s (0.705 s a step), stage 2 4.1 s of which 2.1 s is the LoRA switch
(38.4 GB uploaded from pinned host memory and re-fused), peak device memory
56.9 GiB (the DiT and the attached LoRA factors 52.0 GiB); the DiT load 46 s
(cold, 46.9 GB read). The reference (`--offload cpu`) 117 s for stage 1
(3.9 s a step), 4 s for stage 2, 168 s for the cell. Spend: upstream pods 21 +
27 + 30 min, runtime pods 3 + 12 + 24 min (two runs lost: the first runtime
image missed the connectors fallback, the second reference was deleted by the
session's idle watchdog before the runtime pod fetched its dump), about $4.

## LTX-2.5 retake and extend (avatar P0-4, 2026-09-29)

References: Lightricks/LTX-2 `fd4ded7` `ltx_pipelines/retake.py`
(`RetakePipeline`: the source's video and audio VAE-encoded by
`video_latent_from_file` / `audio_latent_from_file` with
`TileSizeConfig.default()`, one `DiffusionStage` at the source size with
`DISTILLED_SIGMAS`, a `TemporalRegionMask` on each regenerated modality and
`frozen=True` on the other), and Lightricks' LTX-Desktop `68cd86c`
(`ltx_retake_pipeline.py`) for extend, which LTX-2 does not ship: both
latents zero-padded by the new frames, the regenerated window the new frames
plus a 0.5 s feather into the source, and for 2.5 checkpoints the ancestral
stage sampler. No new weights: the edits run on the distilled weights we
already serve. The driver is `scripts/gpu/upstream/ltx25_edit.py`, which
swaps `DistilledPipeline.__call__` for that flow on the pipeline's own
blocks, through sol-engine's `gpu_infer.py` as for every LTX target.

The reference stack's PyAV is pinned to 18.0.0 (`scripts/gpu/upstream/setup.sh` `LTX25_AV_VERSION`, since
2026-10-28; ADR-0019 §20.10). LTX-2 `fd4ded7` leaves `av` unpinned. Under PyAV 19, `decode_audio_from_file`
reads this fixture's AAC 1024 samples late (after its `seek(0)`), which gives a `v2v_audio_wave` of
[2, 221152] instead of [2, 222208]. The image build now fails unless upstream's own decode gives [2, 222208]
on the fixture.

Targets, all on the committed source clip
`scripts/gpu/fixtures/beach-push-768x512-24fps.mp4` (121 frames at 24 fps,
768x512, a slow zoom over the beach still with the speech fixture as AAC
audio), seed 1024:

- `ltx25-retake`: the window 1.5-3.5 s, both modalities.
- `ltx25-retake-v`: the same window, video only (audio frozen).
- `ltx25-retake-a`: the same window, audio only (video frozen).
- `ltx25-extend`: 48 frames after the end (169 in all; region
  [4.5417, 7.0417) s).

New dump names: `v2v_video_latent` and `v2v_audio_latent` (the encoded
source before padding), `v2v_audio_wave` and `v2v_frame0_pixels`. Ours
injects the reference's latents; the `-ownenc` arm runs our own decode and
encode end to end. Run: runtime and scripts `4d4c347`, upstream
`sol-ltx25:latest` (the scripts cloned at the same sha), both on RTX PRO 6000
(EUR-IS-1, the EU volume). rel-L2 is ours against the reference.

| | retake | -ownenc | retake-v | retake-a | extend | -ownenc |
|---|---|---|---|---|---|---|
| decoded source frame 0 / audio waveform | 3.3e-6 / 7.0e-5 | same | same | same | same | same |
| source video latent (our encoder, the reference's pixels) | 1.8e-2 | 1.8e-2 | 1.8e-2 | 1.8e-2 | 1.8e-2 | 1.8e-2 |
| source audio latent (injected arm / -ownenc) | 7.8e-2 | 9.9e-2 | 7.8e-2 | 7.8e-2 | 7.8e-2 | 9.9e-2 |
| video block 0 / 24 / 47 (step 1) | 1.8e-3 / 9.0e-3 / 9.3e-3 | 3.0e-3 / 2.3e-2 / 1.7e-2 | 1.8e-3 / 4.7e-2 / 1.8e-2 | frozen, see below | 2.6e-3 / 1.1e-2 / 1.0e-2 | 3.3e-3 / 2.7e-2 / 2.0e-2 |
| audio block 0 / 24 / 47 (step 1) | 3.2e-3 / 9.3e-3 / 5.1e-3 | 8.9e-2 / 0.13 / 4.2e-2 | frozen, see below | 5.2e-3 / 4.2e-2 / 3.3e-2 | 3.1e-3 / 9.1e-3 / 5.7e-3 | 8.5e-2 / 0.11 / 3.9e-2 |
| video velocity, step 1 | 1.3e-2 | 2.3e-2 | 2.2e-2 | | 1.6e-2 | 2.8e-2 |
| video latents, steps 1 / 4 / 8 | 3.7e-4 / 7.7e-4 / 7.5e-3 | 1.3e-2 / 1.3e-2 / 2.0e-2 | 5.4e-4 / 8.3e-4 / 7.5e-3 | **0** (frozen) | 4.0e-4 / 7.6e-4 / 9.3e-3 | 1.2e-2 / 1.2e-2 / 2.0e-2 |
| audio latents, steps 1 / 4 / 8 | 3.6e-4 / 6.8e-4 / 2.4e-2 | 8.8e-2 / 8.9e-2 / 0.10 | **0** (frozen) | 1.4e-3 / 1.6e-3 / 2.0e-2 | 3.4e-4 / 5.7e-4 / 2.3e-2 | 8.6e-2 / 8.6e-2 / 0.11 |
| clip vs the reference's (SSIM / PSNR, all frames) | 0.989 / 46.1 dB | | 0.989 / 46.1 dB | 0.989 / 46.1 dB | 0.989 / 46.1 dB | |
| kept frames vs the source: ours / -ownenc / reference (PSNR) | 42.9 / 43.0 / 42.5 dB | | 42.9 / 43.0 / 42.5 dB | 43.0 / 43.1 / 42.6 dB (all 121) | 42.9 / 43.0 / 42.5 dB (frames < 105) | |
| output | 121 @ 24, AAC 48 kHz stereo | | same | same | 169 @ 24 | |

Raw: `artifacts/runpod/oracle/4d4c347-09291047/oracle-ltx25-*-diff/stderr.log`
and `frames-metrics.txt`.

Reading:

- **Both-modality retake and extend are at the bf16 floor.** The source
  decode is exact: the same frames and waveform (3e-6, 7e-5). The pinned
  rows, the per-token timesteps and the padded extension line up token for
  token. Blocks at step 1 and the latents follow the T2V profile (T2V 512p:
  block 0 / 24 / 47 = 3.3e-3 / 5.4e-3 / 2.3e-2), ending at 7.5e-3 / 9.3e-3
  video and 2.4e-2 audio after 8 steps. The decoded clips are 46.1 dB from
  the reference's, the same distance as its own clip sits from ours at the
  latent floor.
- **Our encoders are the known gaps:** video 1.8e-2 (as in I2V), audio
  7.8e-2 (as in A2V). Running them end to end (`-ownenc`) moves the latents
  to about 1.2e-2 / 9e-2, which is the encoder difference carried along,
  and not the trajectory.
- **The kept frames are the source through a VAE round trip**, for ours and
  the reference alike (42.5-43.1 dB).
- **A frozen stream started differently from the reference's.** Upstream's
  `_build_state` noises every modality (`create_noised_state`, default
  `noise_scale=1`) and only then zeroes a frozen one's mask. So the frozen
  stream's first forward sees the drawn noise (at timestep and sigma 0),
  and the first step's `post_process_latent` makes it clean. `4d4c347`
  started it clean. Hence the step-0 state of the frozen stream is
  uncorrelated with the reference's (cosine ≈ 0; retake-a video input
  1.29, retake-v audio input 1.56), while every later state matches exactly
  (0). Through the first forward's cross-attention this raised the
  regenerated stream's mid blocks (retake-v video block 24 4.7e-2 vs 9.0e-3
  in the joint retake; retake-a audio block 24 4.2e-2 vs 9.3e-3). It washed
  out by the last step (latents 7.5e-3 / 2.0e-2, clip 46.1 dB). `d5940c5`
  starts a frozen edit stream from its noise, as upstream; audio-to-video,
  whose reference uses `noise_scale=0`, keeps the clean start. That commit
  is compiled and unit-tested (115 ltx2 tests). **Its GPU rerun of
  retake-v / retake-a is still to do** (about $2).
- `*_audio_x0_step*` (0.7 at step 1) differed on every target while the
  audio velocity and latents matched. Our dump used the scalar sigma on the
  pinned audio rows where the reference's `X0Model` uses the per-token
  timesteps; the dump is fixed in `d5940c5`. The trajectory was not
  affected: pinned rows are replaced after every step.
- The retaken window is 40.5 dB from the source in the reference's output
  (ours 40.6 in the serve E2E), barely below the kept frames, although it
  starts from pure noise: on a zoom over a still photo the model
  reproduces what its context fixes. A clip with real motion would show
  the retake better.

Run history: the first attempt used an unbuilt upstream tag (the pod
exited). The second ran without the fixture (`*.mp4` was gitignored; now
exempted for `scripts/gpu/fixtures/`). A third was lost with a container
restart, and its two pods are left to the owner. The numbers above are
from the fourth.

## Wan 2.2 TI2V-5B modules (Diffusers)

`scripts/gpu/upstream/oracle_wan22.py` (upstream step `oracle:wan22-ti2v`,
47 s on H100) dumps Diffusers' `AutoencoderKLWan` encode and decode of a
9-frame 704x1280 clip (fp32) and one bf16 `WanTransformer3DModel` forward
per timestep layout (`t2v_`: one timestep; `i2v_`: frame 0 at 0), with the
patch embedding, time projection and every block output. `fv-gpucheck wan
oracle` (matrix cells `wan5b-oracle`, `wan5b-oracle-exact`) injects the same
inputs into ours and `compare-dumps` diffs them. H100, `wan/cfce899-09271307`:
VAE decode PSNR 65.7 dB (rel-L2 1.8e-3; exact f32 mode 1.4e-4), encode
rel-L2 1.8e-3, DiT output rel-L2 2.7e-2 (t2v) / 1.5e-2 (i2v per-frame
timesteps), from 3e-3 at the patch embedding and block 0 with no jump.
Details in [ports/wan.md](ports/wan.md). The cells are the `wan` tier's and,
alone, the `wan-oracle-r2` tier's (`fv-lab oracle --family wan-oracle-r2`;
ADR-0019 §24, owner 2026-12-01): their reference pod is the `fastvideo-wan22`
stack, which, like the tier, mounts no volume (both trees come from R2) and
needs no 192 GB host-RAM floor (`min_ram_gb = 96`), so neither pod waits for
an EU-RO-1 host.
