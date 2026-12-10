# The cuDNN-free conv routes on an RTX PRO 6000 (ADR-0024 WO-3a)

Date 2026-11-25. Branch `claude/adr24-step3a-spike` at `a9ee908` (PR #257),
runtime image `sha-a9ee908`, build id `c3fded4b34c7781d`. Pod
`sp1remugtxtou5`, NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120,
97 887 MiB, driver 595.112.07), $2.69/h, 35 s of pod time; the kernels pass
itself took 12.6 s. Record: `artifacts/runpod/rtx6000/a9ee908-11250652/`
(`kernels.out`, `kernels.json`). fv-gpucheck group `conv_routes`: 52 checks,
52 pass.

Owner decision 2026-11-25: two routes (CUTLASS not vendored). The work order
is `docs/plan/2026-11-25-adr24-step3-wo.md`.

## What was measured

Three ways to run the same dense convolution, all from the NC(D)HW f32
tensors the callers have today, all on bf16 operands with f32 accumulation:

- **cuDNN bf16** (`conv.rs` `cudnn_conv_bf16`, today's `auto` under bf16
  math): cast in, cuDNN N-D forward (heuristic algorithm), bf16 output cast
  back to f32.
- **R1 unfold-lt** (`conv3d_unfold_lt`): NCDHW → NDHWC bf16, explicit im2col
  rows in 512 MB chunks, cuBLASLt bf16 GEMM with f32 output in place,
  NDHWC → NCDHW.
- **R2 igemm** (`conv3d_igemm`, `rt/kernels/conv_igemm.cu`): NCDHW → NDHWC
  bf16, one implicit-GEMM kernel (mma.sync m16n8k16, 128×128×32 tile, 8
  warps, cp.async double buffering, the im2col gather in the A-tile
  producer), f32 NDHWC out, NDHWC → NCDHW. One tile config, no tuning.

Each route's time includes its casts and permutes. Median of 20 synchronized
launches after 3 warm-ups. Shapes are the served convolutions as the slabs
the decoders run (chunked time, half width where a full stage would need
more than about 100 M inputs); `gflop` counts 2 × outputs × taps × C_in.

## Correctness

- Small shapes against the f64 host reference (`ref_conv3d`), rel_l2 limit
  5e-3: cuDNN bf16 2.8e-3 to 2.9e-3; unfold-lt and igemm 2.3e-3 to 2.4e-3
  (the routes keep f32 output, cuDNN rounds its output to bf16, which is
  the whole difference).
- Every shape against cuDNN bf16 by device-side relative L1: 1.38e-3 to
  1.42e-3 for both routes on all 18 shapes, limit 2e-3. That number is the
  mean bf16 output rounding of the cuDNN path (about 2⁻⁹), identical for
  the two routes to four digits: the sums agree, cuDNN's output cast is
  what differs.

## Speed

| shape | x shape | GFLOP | cuDNN bf16 ms | igemm ms | igemm / cuDNN | unfold-lt ms | unfold-lt / cuDNN | cuDNN TFLOP/s | igemm TFLOP/s |
|---|---|---|---|---|---|---|---|---|---|
| bench-384x3x30x52 | 1×384×3×30×52 | 12.4 | 0.137 | 0.449 | 3.27 | 0.286 | 2.08 | 90 | 28 |
| bench-192x6x120x208 | 1×192×6×120×208 | 198.7 | 1.032 | 1.328 | 1.29 | 5.936 | 5.75 | 193 | 150 |
| bench-96x6x240x416 | 1×96×6×240×416 | 198.7 | 1.569 | 1.542 | 0.98 | 11.842 | 7.55 | 127 | 129 |
| wan22-1024-s1 | 1×1024×4×88×160 | 1594.5 | 4.909 | 6.260 | 1.28 | 11.230 | 2.29 | 325 | 255 |
| wan22-512-s2 | 1×512×4×176×320 | 1594.5 | 5.171 | 6.432 | 1.24 | 18.263 | 3.53 | 308 | 248 |
| wan22-256-s3 (half width) | 1×256×4×352×320 | 797.3 | 3.473 | 3.684 | 1.06 | 17.262 | 4.97 | 230 | 216 |
| wan21-96 (half width) | 1×96×4×480×416 | 198.7 | 1.749 | 1.649 | 0.94 | 11.897 | 6.80 | 114 | 121 |
| wan-timeconv (k 3×1×1, 1024→2048) | 1×1024×4×44×80 | 88.6 | 0.514 | 0.575 | 1.12 | 0.661 | 1.29 | 172 | 154 |
| wan-resample2d (conv2d, 384→192) | 8×384×120×208 | 265.0 | 1.696 | 1.855 | 1.09 | 7.744 | 4.57 | 156 | 143 |
| ltx-1024 (pad 0) | 1×1024×16×24×24 | 383.7 | 1.451 | 2.596 | 1.79 | 3.005 | 2.07 | 264 | 148 |
| ltx-up-4096 (1024→4096, pad 0) | 1×1024×16×24×24 | 1534.7 | 5.268 | 7.129 | 1.35 | 7.590 | 1.44 | 291 | 215 |
| ltx-256 (pad 0) | 1×256×8×192×192 | 766.5 | 3.091 | 3.327 | 1.08 | 16.296 | 5.27 | 248 | 230 |
| enc-s2 (stride 1,2,2) | 1×512×4×176×320 | 398.6 | 2.102 | 2.343 | 1.11 | 5.267 | 2.51 | 190 | 170 |

The five small correctness shapes (0.02 to 0.06 ms, launch-bound) are in
the record and not in the table.

### Decode-weighted view

Weights are the convs per clip of each stage from the decoder plans
(Wan 2.2: three resnets of two 3×3×3 convs per block, four blocks at the
widths 1024 / 1024 / 512 / 256 plus the mid block and the up-sample convs;
LTX-2.5 fast decoder: resnets [2, 2, 4, 6, 4] at [1024, 512, 512, 256],
two convs each, plus the four up-sample convs). Per-call times from the
table, slabs as measured, so this is a ratio, not a wall time:

| family | cuDNN bf16 | igemm | igemm / cuDNN |
|---|---|---|---|
| Wan 2.2 TI2V-5B 704p decode (the 1024-wide stages are 6 of 24 resnet convs but 60 % of the FLOPs) | 1.00 | about 1.18 | 1.18 |
| Wan 2.1 480p decode (96 / 192 / 384 stages, `bench-*` rows) | 1.00 | about 1.15 | 1.15 |
| LTX-2.5 1080p decode (fast decoder tiles) | 1.00 | about 1.35 | 1.35 |

unfold-lt is 2.3× to 7.5× cuDNN on every stage that matters (the im2col
traffic is 27× the activation at C ≤ 256) and only competitive on the
k 3×1×1 time conv and the 4096-wide up-sample; it is not a route for the
served path.

## Reading the numbers

- **R2 igemm, untuned, is within 6 % to 35 % of cuDNN on every served shape
  but one**, faster than cuDNN on the two narrow full-resolution stages
  (wan21-96 0.94×, bench-96 0.98×), and reaches 255 TFLOP/s on the
  1024-wide Wan stage against cuDNN's 325 (both figures include the casts
  and permutes, so the kernels themselves run higher).
- **Where it loses, it is tile quantization, not the mainloop:** `ltx-1024`
  (1.79×) has 6 776 output pixels, 53 M-tiles × 8 N-tiles = 424 CTAs for 188
  SMs with a 27 648-deep K loop each; `bench-384x3x30x52` (3.27×) has 1 400
  pixels, 33 CTAs. cuDNN splits K or picks a smaller tile there. A
  64×64×32 config and a split-K variant (the WO-3b tile table) are the
  obvious fixes; the wide Wan stages (1.24× to 1.28×) want the 3-stage
  pipeline and a 128×256 tile, the standard sm_80-class GEMM tuning.
- **The casts are inside both timings.** The route does one fused
  transpose-cast in and one transpose out; cuDNN bf16 does a cast in and a
  cast out plus whatever layout change its NCDHW kernels do internally.
  WO-3b's cached bf16 weights and WP-G's channels-last residency remove
  the per-call permutes from the route and not from cuDNN.
- **Correctness is settled:** both routes match the f64 reference better
  than cuDNN bf16 does, and match cuDNN to the bf16 output rounding.

## Recommendation for the owner's route decision

R2 `igemm` (own implicit GEMM in `rt/kernels/`, AOT like every other
kernel). It already serves every Wan and LTX shape within 1.35× of cuDNN
with one tile config and no tuning, is faster at the narrow stages that
dominate full-resolution decode time, and has clear, conventional tuning
headroom. R1 stays as what it is: a zero-kernel fallback for shapes the
kernel has no tile for. CUTLASS was not measured (owner: two routes).

Open before 3b: the speed margin per family (proposed in the WO: decode
wall time ≤ 1.10× cuDNN; today's untuned kernel sits at 1.15 to 1.35 by
the weighted view above), and whether to tune on this GPU first or to
measure sm_90 / sm_100 in the same pass.

## WO-3b increment 1: the tuning runs (2026-11-25, same GPU class, PR #258)

Four more `conv_routes` runs on RTX PRO 6000 pods (each about a minute of
pod time; records beside the spike's under `artifacts/runpod/rtx6000/`).
Ratios are igemm / cuDNN bf16 on the same pod; absolute times move with
the pod (the e78a557 pod ran everything, cuDNN included, 10-40 % slower).

| run | change | wan22-1024 | wan22-512 | wan21-96 | ltx-1024 | ltx-up-4096 | bench-384 (tiny M) |
|---|---|---|---|---|---|---|---|
| a9ee908 (spike) | 128×128, 2 stages, 2 CTAs/SM | 1.28 | 1.24 | 0.94 | 1.79 | 1.35 | 3.27 |
| 9ff8be5 | 3 stages at **1 CTA/SM**, 64 tile + split-K | 2.07 | 1.86 | 1.22 | 2.15 | 2.03 | 1.42 |
| 42aaad2 | 3 stages at 2 CTAs/SM (four variants) | 1.33 | 1.28 | 0.92 | 1.72 | 1.42 | 1.31 |
| 98ab3c6 | + 128×256, 128×64 tiles, four-wave split-K | 1.34 | 1.22 | 0.97 | 1.39 | 1.35 | 1.05 |
| e78a557 | + loader decodes k once per k-tile, paired B ldmatrix | **1.21** | **1.13** | **0.93** | **1.22** | **1.25** | **1.00** |

What the runs settled:

- **Occupancy decides, not tile size.** The 3-stage pipeline at one CTA per
  SM (`__launch_bounds__(256, 1)`, 48 KB smem) lost 60-80 % against the
  spike; the same kernel at two CTAs per SM is the best variant on every
  shape. The 128×256 tile (one CTA per SM, 128 accumulators), the 128×64
  tile and the 64×64 tile all lost to 128×128 on every shape, including
  the narrow-N ones they were meant for. The 64×64 warp tile (4 warps,
  two CTAs per SM) equals the 64×32 one within noise.
- **Split-K fixes the small-M shapes.** Deterministic (one f32 plane per
  split, summed in order by the transpose-back kernel): bench-384 went
  3.27× → 1.00×, ltx-1024 1.79× → 1.22× (four splits), wan-timeconv and
  enc-s2 by two splits. Rule: enough splits for four waves of two CTAs per
  SM, each split at least eight k-tiles, at most 16.
- **The loader's integer divisions were about 10 % of the mainloop.** The
  A-tile producer decoded (tap, channel, kd, kh, kw) per 16-byte chunk;
  decoding the tile's first k once per k-tile and advancing within the
  tap took every shape down 5-12 points. B fragments now load two n-tiles
  per ldmatrix.x4 (as the attention kernels load K).
- **Correctness held at every step:** every run passed every check (the
  routes match the f64 reference at rel_l2 2.3e-3 and cuDNN bf16 at the
  bf16 output rounding), including the split-K planes.

Decode-weighted at e78a557: about 1.12× cuDNN on the Wan decoders, about
1.2× on LTX-2.5. Of the remaining gap on the wide stages, the NCDHW →
NDHWC transpose in, the transpose out and the per-call weight repack are
about 7 % of the route's time and sit outside the kernel: WO-3b increment 2
caches the bf16 weights per layer and gives `vae_fast.rs` (already
channels-last) the NDHWC-native entry, which skips the transposes
entirely. In-kernel, the epilogue's scattered f32 stores and a BK = 64 /
dynamic-smem variant are the next candidates once the real decode gates
say where the wall time goes.

## WO-3b increment 2: the first decode gate (convgate tier, 2026-11-25)

`fv-lab pod up --family convgate` at `6dea13e` (PR #258) on an RTX PRO 6000:
the LTX-2.5 fast decoder at 1080p 20 s (481 frames, synthetic latents, the
real tiles and temporal chunks), cuDNN bf16 NHWC convs (today's path)
against the implicit GEMM through its NDHWC entry (`FASTVIDEO_CONV3D=igemm`,
no transposes, bf16 from the epilogue). Record:
`artifacts/runpod/convgate/6dea13e-1125094821-944c/`.

| | cuDNN bf16 (NHWC plans) | igemm |
|---|---|---|
| decode wall time (481 frames) | 13.17 s | 18.74 s (**1.42×**) |
| peak device memory | 8 834 MiB | 7 042 MiB (no cuDNN workspace) |
| first tile vs the streaming decoder (`FASTVIDEO_LTX_VAE_CHECK`), rel_l2 | 7.2e-3 | 6.8e-3 |
| frames, igemm vs cuDNN: PSNR mean / min | | 55.8 dB / 54.9 dB |
| LPIPS mean / max (44 sampled pairs) | | 1.4e-4 / 1.9e-4 |
| sharpness ratio, temporal jitter ratio | | 1.0000, 1.0000 |
| max abs pixel difference (uint8) | | 6 |

Quality is settled: the two decoders differ by bf16 summation order only
(55.8 dB, LPIPS 1e-4, no sharpness or jitter change), and the igemm arm
sits closer to the f32 streaming decoder than cuDNN does.

Speed is not: 1.42× on the real decode against the 1.2× the micro-benchmark
suggested. The difference is the baseline, not the kernel: the fast
decoder's cuDNN runs NHWC-native plans (no layout change inside cuDNN),
while `conv_routes` compared against `cudnn_conv_bf16` on NCDHW tensors,
which pays a layout change inside cuDNN. Against cuDNN's best kernels the
implicit GEMM is 1.4× behind on LTX's shapes. The owner's margin (proposed
1.10×) is not met; what remains is mainloop work: BK = 64 with dynamic
shared memory (half the barriers per k), the classic 256×128 CTA tile with
64×64 warp tiles, and the epilogue's scattered stores.

## WO-3b option 1: the capped tuning rounds (2026-11-25, PR #258)

After the convgate gate the owner chose to keep tuning the mainloop, capped
at three more rounds, and to decide on the margin after them. Each round is
one `conv_routes` run on an RTX PRO 6000 pod (about a minute of pod time,
900 s wall cap; records under `artifacts/runpod/rtx6000/`). Ratios are
igemm / cuDNN bf16 (NCDHW plans) on the same pod.

### Round 1 (195a944): where the time goes

The kernel loads the whole k-tile's fragments before any mma (two-deep
fragment ring) and gains two timing-only probes, launched on the same grid
as the real kernel and excluded from the correctness checks:

- `probe_dense`: the A loader reads a dense (non-gathered) tile, so the
  gather's address arithmetic and its scattered 16-byte reads are gone,
  the pipeline, barriers and mma unchanged.
- `probe_noload`: no global loads at all (the smem ring is used as is),
  so only the pipeline overhead and the mma remain: the kernel's ceiling.

| shape | igemm | probe_dense | probe_noload | cuDNN ms |
|---|---|---|---|---|
| wan22-1024-s1 | 1.24 | 1.14 | **0.90** | 4.99 |
| wan22-512-s2 | 1.15 | 1.03 | 0.83 | 5.41 |
| wan21-96 | 0.93 | 0.84 | 0.72 | 1.73 |
| ltx-1024 | 1.33 | 1.21 | 0.99 | 1.45 |
| ltx-up-4096 | 1.28 | 1.20 | 0.98 | 5.44 |
| ltx-256 | 1.07 | 0.99 | 0.82 | 3.07 |
| bench-192x6x120x208 | 1.23 | 1.08 | 0.87 | 1.02 |

What the probes say: the gather costs 8-12 %, every other global load a
further 10-20 %, and the no-load kernel, which does nothing but the smem
pipeline and the mma, is at 0.9× cuDNN on the wide Wan shape and 1.0× on
the LTX shapes: about 350 TFLOP/s against the GPU's ~1 PFLOP/s dense bf16
peak. So the limiter is not the memory system but the per-k-tile
overhead (one `__syncthreads` and a full fragment reload every 32 k, at
four warps' worth of mma between them). Round 2 therefore attacks that
overhead directly: a BK = 64 variant (half the barriers per FLOP, 64 KB
dynamic shared memory) and a 256×128 tile with 16 warps (twice the mma per
barrier at the same warps per SM, 72 KB), measured side by side with the
current kernel.

### Round 2 (14300de): BK = 64 and the 256×128 tile

Two variants beside the current kernel (`w32`), record
`artifacts/runpod/rtx6000/14300de-11251423/`, every check passing:

- `bk64`: 128×128×64, two stages, 64 KB dynamic smem. ptxas gives it 184
  registers, so it runs one CTA per SM.
- `m256`: 256×128×32, 16 warps (512 threads), three stages, 72 KB: one
  CTA per SM, the same 16 warps per SM as two base CTAs, twice the mma
  per barrier.

| shape | w32 | bk64 | m256 | probe_dense | probe_noload |
|---|---|---|---|---|---|
| wan22-1024-s1 | **1.34** | 1.63 | 1.64 | 1.15 | 0.92 |
| wan22-512-s2 | **1.23** | 1.47 | 1.51 | 1.01 | 0.84 |
| wan21-96 | **0.92** | 1.11 | 1.09 | 0.84 | 0.73 |
| ltx-1024 | **1.34** | 1.64 | 1.72 | 1.25 | 0.99 |
| ltx-up-4096 | **1.28** | 1.60 | 1.60 | 1.21 | 0.98 |
| ltx-256 | **1.07** | 1.31 | 1.36 | 0.97 | 0.81 |
| bench-192x6x120x208 | **1.24** | 1.49 | 1.55 | 1.09 | 0.88 |

Both lose by 20-30 % on every shape. The barrier count per FLOP is not
the limiter: `m256` has the same warps per SM as the base kernel and half
the barriers, and is the slower of the two. What both share is one CTA
per SM: a `__syncthreads` then stalls all 16 warps of the SM's work at
once, where two independent CTAs cover each other's barrier and pipeline
waits. The round confirms round 1's finding from the other side:
occupancy (two CTAs per SM) is worth more than anything inside the
k-tile.

### Round 3 (bb7ff1f, the last): deeper rings in dynamic smem

The probes' arithmetic for the wide shapes: no loads 0.92, dense loads
1.15, the gather 1.34. The 23 points between no loads and dense loads are
the cost of plain, coalesced cp.async traffic that a ring only two stages
deep (three stages, one being computed) does not hide at 32 k per stage.
Round 3 deepened the ring in dynamic smem: `s4` (four stages, 64 KB per
CTA) and `s6` (six stages, 96 KB), both at two CTAs per SM by
`__launch_bounds__` and 113-114 registers, and `bk64` again held to two
CTAs per SM by registers (126, no spills). Record
`artifacts/runpod/rtx6000/bb7ff1f-11251452/`, every check passing.

| shape | w32 | bk64 | s4 | s6 | probe_dense | probe_noload |
|---|---|---|---|---|---|---|
| wan22-1024-s1 | **1.31** | 1.79 | 1.99 | 1.96 | 1.17 | 0.95 |
| wan22-512-s2 | **1.23** | 1.62 | 1.80 | 1.77 | 1.07 | 0.88 |
| wan21-96 | **0.89** | 1.13 | 1.18 | 1.17 | 0.81 | 0.71 |
| ltx-1024 | **1.28** | 1.70 | 1.87 | 1.85 | 1.18 | 0.98 |
| ltx-up-4096 | **1.34** | 1.77 | 1.96 | 1.94 | 1.23 | 1.03 |
| ltx-256 | **1.12** | 1.49 | 1.65 | 1.63 | 1.02 | 0.86 |
| bench-192x6x120x208 | **1.18** | 1.52 | 1.73 | 1.72 | 1.07 | 0.83 |

All three dynamic-smem variants lose 35-50 %, the deeper rings most, and
their numbers are the one-CTA-per-SM numbers of round 2 again. The
reason is the GPU, not the launch bounds: compute capability 12.0 (the
RTX PRO 6000 Blackwell, GB202) has 128 KB of shared memory per SM and
99 KB per block, not the 228 KB of the data-centre parts. Two CTAs of
64 KB (plus the 1 KB the driver reserves per CTA) do not fit, so every
variant above 63 KB runs one CTA per SM whatever its registers say; the
base kernel's 48 KB static ring is already the deepest ring that keeps
two CTAs resident. On this GPU the design space the three rounds
explored is closed: two CTAs per SM is required (rounds 1-3), two CTAs
per SM caps the ring at three stages of 32 k (round 3), and within that
ring the loads cost 35-40 points over the no-load ceiling (round 1).

### Outcome of the three rounds

| | wan22-1024 | wan22-512 | wan21-96 | ltx-1024 | ltx-up-4096 | ltx-256 |
|---|---|---|---|---|---|---|
| before the rounds (e78a557) | 1.21 | 1.13 | 0.93 | 1.22 | 1.25 | 1.07 |
| after (w32 at bb7ff1f) | 1.31 | 1.23 | 0.89 | 1.28 | 1.34 | 1.12 |

The three rounds found no faster kernel: the base kernel of e78a557
(which round 1's fragment ring did not change within the run-to-run
spread of about 10 % between pods) remains the best, at 1.2-1.3× cuDNN's
NCDHW plans on the micro-benchmark and 1.42× cuDNN's NHWC plans on the
real LTX-2.5 decode. What the rounds bought is the explanation: on
sm_120 the kernel's no-load ceiling is cuDNN's speed, cuDNN hides its
loads almost entirely inside the same 128 KB smem budget, and this
kernel does not. Closing that needs a different mainloop, not a deeper
one: a warp-specialised producer (one warp issuing cp.async or TMA-style
bulk copies while the other warps only compute, as CUTLASS's sm80
"multistage" does with its software pipelining of the fragment loads
across the k-tile boundary), the im2col gather precomputed as offsets
rather than decoded per chunk, or the epilogue's scattered f32 stores
replaced by a staged smem transpose. Each is a WO of its own, outside
the three rounds the owner capped.

## WO-3b-ii: the warp-specialised mainloop (2026-11-25, PR #258)

Owner decision FVID-2026-11-25-conv-igemm-ws-wo: one more work order
(`docs/plan/2026-11-25-adr24-step3-wo.md` "WORK ORDER 3b-ii") before the
margin decision. The kernel `conv_igemm_bf16_ws`: 128×128×32, four
consumer warps (2×2 of 64×64) that never issue a global load, one
producer warp that owns the im2col gather and the weight rows, named
barriers per stage, the 48 KB three-stage ring, two CTAs per SM. ptxas:
168 registers (five warps a CTA, ten an SM, three on one of the four
sub-partitions: 65536 / 3 / 32), 50-120 bytes of spills on every SM
(each branch alone fits without; the union does not).

### Run 1 (a9ae65d): correct, half the base kernel's speed

Record `artifacts/runpod/rtx6000/a9ae65d-11251818/`, every check passing
(the ws kernel matches the f64 reference and cuDNN bf16 exactly as the
base kernel does).

| shape | w32 | ws | ws_probe_noepi | probe_dense | probe_noload |
|---|---|---|---|---|---|
| wan22-1024-s1 | **1.24** | 2.68 | 2.56 | 1.11 | 0.90 |
| wan22-512-s2 | **1.22** | 2.40 | 2.39 | 1.06 | 0.87 |
| wan21-96 | **0.89** | 1.50 | 1.47 | 0.82 | 0.71 |
| ltx-1024 | **1.26** | 2.41 | 2.42 | 1.17 | 0.97 |
| ltx-up-4096 | **1.34** | 2.61 | 2.61 | 1.24 | 1.03 |
| ltx-256 | **1.13** | 2.21 | 2.19 | 1.02 | 0.85 |

The epilogue is not the cost (the no-store probe matches the kernel).
The producer signalled stage kt after issuing kt + 1 and waiting for all
but its newest group: one compute period of latency hiding, where the
base kernel's `wait_group(STAGES − 2)` at the top of each iteration gives
two. Commit 5111c99 signals after issuing kt + 2 (`wait_group 2`, the
tail flushed in two steps) and adds `ws2`, two producer warps (192
threads, 8 + 8 chunks per lane, the same 168-register budget), to
separate issue rate from latency in run 2.

### Run 2 (5111c99): the producer side is the limit

Record `artifacts/runpod/rtx6000/5111c99-11251921/`, every check passing
(the owner waived the balance floor for this run).

| shape | w32 | ws (run 1, lag 1) | ws (lag 2) | ws2 (two producers, lag 2) | probe_dense | probe_noload |
|---|---|---|---|---|---|---|
| wan22-1024-s1 | **1.31** | 2.68 | 3.55 | 1.89 | 1.17 | 0.95 |
| wan22-512-s2 | **1.21** | 2.40 | 3.06 | 1.69 | 1.06 | 0.87 |
| wan21-96 | **0.89** | 1.50 | 1.85 | 1.15 | 0.82 | 0.71 |
| ltx-1024 | **1.32** | 2.41 | 3.15 | 1.82 | 1.23 | 1.01 |
| ltx-up-4096 | **1.34** | 2.61 | 3.30 | 1.86 | 1.24 | 1.02 |
| ltx-256 | **1.12** | 2.21 | 2.79 | 1.57 | 1.02 | 0.85 |

Two producer warps run the kernel in half the time of one (ws2 vs ws,
same signalling), and signalling later (more latency hiding) made the
one-producer kernel slower, not faster. So the warp-specialised kernel
is not latency-bound; it is bound by how fast a warp can issue the
gathered `cp.async` traffic: a producer warp's 32 copies per k-tile (16 B
per lane, eight 64-byte row segments per instruction) serialise in that
warp's memory pipeline, and the time per k-tile scales with the number
of warps that share the issuing. The base kernel already spreads the
same copies over its eight warps; that is why it is the fastest
arrangement found.

Why there is no room to add producers: with 64×64 consumer tiles (128
accumulators) a CTA can hold two producer warps at two CTAs per SM
(twelve warps per SM, 168 registers); a third puts four warps on a
sub-partition (128 registers) and spills the accumulators; eight 64×32
consumers (the base kernel's warps) plus P producers must fit twenty
warps per SM at about 100 registers, so P ≤ 2 again. One CTA per SM
would allow more producers but halves the computing warps per SM, which
every one-CTA variant of the tuning rounds already showed losing.

### Outcome: the kill criterion applies

The WO's stop rule (above 1.15× on the carrying shapes once correct at
two CTAs per SM): ws2 is at 1.7-1.9×, the base kernel at 1.2-1.3×, and
the measurements say the remaining cost on this GPU is the memory
pipeline's handling of 64-byte row segments (half a 128-byte line per
`cp.async` row at BK = 32), which only a BK = 64 tile (128-byte
segments) would change; at two CTAs per SM that tile does not fit the
128 KB of shared memory of compute capability 12.0 (round 2 and 3). No
`convgate` run. The implicit GEMM stays at about 1.2-1.3× cuDNN's NCDHW
plans on the micro-benchmark and 1.42× cuDNN's NHWC plans on the LTX-2.5
decode, correct and quality-gated; the margin decision returns to the
owner with the three options of 2026-11-25 (accept the slowdown on the
static image only; park step 3; a datacentre-only kernel as WP-G).

One in-budget idea the rounds did not try, for the record: a
128×64×64 two-stage tile (A 16 KB + B 8 KB per stage, 48 KB) keeps two
CTAs per SM with 128-byte row segments at the cost of half the N reuse
and a two-stage ring (the spike's two-stage kernel was within 5 % of the
three-stage one).

## WO-3b-iii: the TMA-fed mainloop (2026-11-26, PR #259)

Owner go-ahead 2026-11-26 after the deep-research report
(`reports/cuDNN and Rust GPU kernel optimization.md`): compute capability
12.0 has TMA and mbarrier, CUTLASS's own SM120 kernels are TMA-fed at one
CTA per SM, and the `cp.async` producer of WO-3b-ii was issue-bound. The
kernel `conv_igemm_bf16_tma` (sm_90+): one elected producer thread issues
two `cp.async.bulk.tensor` per stage (the activation as a 5-D box with the
tap offset in the coordinates, the map's zero fill being the padding; the
`[N, K]` weights as a 2-D box), `mbarrier.expect_tx` by bytes, the 128-byte
TMA swizzle equal to the kernel's `ig_swz<64>`; eight consumer warps (2 × 4
of 64 × 32) wait on the stage's full barrier and arrive on its empty one;
BK = 64 (whole 128-byte rows), three 32 KB stages (96 KB), 288 threads, one
CTA per SM. ptxas: 135-140 registers on sm_120, no spills. Eligibility:
C % 64 == 0 and unit stride (the strided box is the next increment);
otherwise the plan runs the base kernel.

### Run 1 (e727b9a): correct on the first run; row tiles waste narrow W

Record `artifacts/runpod/rtx6000/e727b9a-11260241/`, every check passing
(the padding and the ragged tiles included).

| shape (W) | w32 | tma (128-wide row tiles) | tma_probe_noepi | probe_noload |
|---|---|---|---|---|
| wan22-1024-s1 (160) | 1.24 | 1.33 | 1.33 | 0.91 |
| wan22-512-s2 (320) | 1.23 | **1.07** | 1.06 | 0.89 |
| wan22-256-s3 (320) | 1.07 | **0.97** | 0.95 | 0.81 |
| wan-resample2d | 1.07 | **1.01** | 0.98 | 0.84 |
| ltx-256 (192) | 1.13 | **1.09** | 1.08 | 0.86 |
| bench-192x6x120x208 (208) | 1.24 | **1.10** | 1.10 | 0.85 |
| ltx-1024 (24) | 1.27 | 4.02 | 4.04 | 0.97 |
| ltx-up-4096 (24) | 1.34 | 4.53 | 4.61 | 1.02 |

On the shapes whose W fills the 128-pixel row tile the TMA kernel is
10-15 points faster than the base kernel and at 0.97-1.10× cuDNN; the
two LTX shapes with W = 24 ran at 4-4.5× because a row tile wasted 81 %
of itself (37 % on W = 160, the wan22-1024 loss). Commit d8e936e tiles M
as a BH × BW patch of the output plane (BW a power of two from 16 to 128
chosen per geometry, BH = 128 / BW, one 5-D box `[64 c, BW w, BH h, 1,
1]`), which brings the waste to 25 % on W = 24 and 17 % on W = 160.

### Run 2 (d8e936e): patch tiles; the TMA kernel passes cuDNN on three shapes

Record `artifacts/runpod/rtx6000/d8e936e-11260302/`, every check passing.

| shape (W) | w32 | tma (BH × BW patch) | probe_noload |
|---|---|---|---|
| wan22-1024-s1 (160) | 1.31 | **1.14** | 0.94 |
| wan22-512-s2 (320) | 1.22 | **0.92** | 0.87 |
| wan22-256-s3 (320) | 1.07 | **0.86** | 0.81 |
| wan-resample2d | 1.05 | **1.00** | 0.82 |
| ltx-256 (192) | 1.13 | **0.89** | 0.84 |
| bench-192x6x120x208 (208) | 1.24 | **1.11** | 0.86 |
| ltx-1024 (24) | 1.27 | 1.39 | 0.97 |
| ltx-up-4096 (24) | 1.34 | 1.46 | 1.02 |

With the waste gone from the wide shapes the TMA kernel is faster than
cuDNN's NCDHW plans on wan22-512 (674 TFLOP/s against cuDNN's 620),
wan22-256 and ltx-256, and within 14 points on wan22-1024. The 24 × 24
LTX shapes stay at 1.4×: a 24 × 24 plane is 4.5 tiles, so any 2-D patch
pads it to 6 (33 % more FLOPs) and the 768-CTA grid quantises to waves of
188. Commit after this run tiles M as a BD × BH × BW block (powers of two
with product 128, the block covering the output volume in the fewest
tiles): 2 × 8 × 8 fits 24 × 24 × 16 exactly, 1 × 4 × 32 fits 4 × 88 × 160,
1 × 1 × 128 the 1080p rows; none of the served shapes wastes a tile.

### Run 3 (8225c78): block tiles and the strided box; at or below cuDNN on every wide shape

Record `artifacts/runpod/rtx6000/8225c78-11260327/`, every check passing,
the stride-2 shapes (enc-s2, wan22-512-s2's geometry) now through the
strided box (`boxDim = block × stride`, `elementStrides = stride`:
confirmed by the checks).

| shape | w32 | tma (BD × BH × BW block) | probe_noload | tma TFLOP/s |
|---|---|---|---|---|
| wan22-1024-s1 | 1.31 | **0.99** | 0.95 | 675 |
| wan22-512-s2 | 1.22 | **0.92** | 0.88 | 671 |
| wan22-256-s3 | 1.07 | **0.86** | 0.81 | 570 |
| wan-timeconv | 1.11 | **0.82** | 0.89 | |
| wan-resample2d | 1.09 | **0.91** | 0.86 | |
| ltx-256 | 1.13 | **0.89** | 0.85 | 398 |
| ltx-1024 (24 × 24 × 16) | 1.27 | 1.12 | 0.97 | 316 |
| ltx-up-4096 (24 × 24 × 16) | 1.34 | 1.16 | 1.03 | 344 |
| bench-192x6x120x208 | 1.23 | **0.97** | 0.87 | |
| enc-s2 (stride 2) | 1.05 | **0.84** | 0.81 | |

The TMA kernel is faster than cuDNN's NCDHW plans on every wide served
shape, 1-18 % below cuDNN's time, and within 12-16 % on the two 24 × 24
LTX latent shapes, where the grid (576 and 2304 CTAs at one CTA per SM)
quantises to waves of 188 and the 4096-channel weights stream once per M
tile. On wan22-1024 and wan22-512 the kernel runs at 675 TFLOP/s dense
bf16, two thirds of the RTX PRO 6000's 1 PFLOP/s peak, against cuDNN's
620 on the same shapes.

What changed against the base kernel, in the order the runs established
it: the loads left the SM's instruction stream (one elected thread's TMA
instead of eight warps' cp.async and address arithmetic), BK = 64 (whole
128-byte rows per request, which the two-CTA smem budget forbade with
cp.async), one CTA per SM with mbarriers instead of `__syncthreads`, and
an M tile that follows the output volume so no served shape pads a tile.

The plan now picks the TMA kernel wherever the geometry allows (sm_90+,
C % 64 == 0, strides 1 or 2) and the base kernel elsewhere; `auto` is
still cuDNN until the decode gates (`convgate`) pass.

### The convgate gate (7ef3231): 1.05× cuDNN NHWC on the LTX-2.5 1080p20s decode

`fv-lab pod up --family convgate` on an RTX PRO 6000, record
`artifacts/runpod/convgate/7ef3231-1126034555-8fe8/`: the LTX-2.5 fast
decoder at 1080p 20 s (481 frames), cuDNN bf16 NHWC plans against
`FASTVIDEO_CONV3D=igemm`, which now runs the TMA kernel on every eligible
layer and the base kernel on the rest.

| | cuDNN bf16 (NHWC plans) | igemm (TMA) | igemm at 6dea13e (base kernel) |
|---|---|---|---|
| decode wall time (481 frames) | 13.33 s | **14.01 s (1.051×)** | 18.74 s (1.42×) |
| peak device memory | 8 612 MiB | 7 618 MiB | 7 042 MiB |
| first tile vs the streaming decoder, rel_l2 | 7.2e-3 | 6.8e-3 | 6.8e-3 |
| frames, igemm vs cuDNN: PSNR mean / min | | 55.87 dB / 54.96 dB | 55.8 / 54.9 |
| LPIPS mean / max (44 pairs) | | 1.37e-4 / 1.88e-4 | 1.4e-4 / 1.9e-4 |
| sharpness ratio, temporal jitter ratio | | 1.0000, 1.0000 | 1.0000, 1.0000 |
| max abs pixel difference (uint8) | | 6 | 6 |

The owner's proposed margin (≤ 1.10× cuDNN on the decode) is met: 1.05×,
from 1.42× with the base kernel, at unchanged quality (the two decoders
still differ by bf16 summation order only) and a gigabyte less device
memory than cuDNN's plans and workspace. The micro-benchmark
(`conv_routes`, run 3) has the TMA kernel below cuDNN's NCDHW plans on
every wide shape; the remaining 5 points on the decode are the stages
the TMA kernel does not run (C < 64: the 12-channel input conv and the
3-channel output conv on the base kernel or cuDNN-free fallbacks) and the
24 × 24-class latent stages at 1.12-1.16×.

WO-3b-iii's acceptance is met on LTX. Open before `auto` flips: a Wan
2.2 decode gate (the convgate tier has only the LTX cell today), the
`det-short` determinism check with the TMA kernel in the plan, and the
owner's call on flipping `auto` for sm_90+ (the base kernel stays the
cuDNN-free path for sm_80-sm_89 at 1.2-1.3×).

### Determinism (two convgate runs on 7ef3231): byte-identical across processes

A second `convgate` run on the same image and pod class
(`artifacts/runpod/convgate/7ef3231-1126035044-fedd/`, a fresh process on a
different pod): all 481 frames of the igemm arm hash identically to the
first run's (and the cuDNN arm's to its own), so the TMA kernel's output
is the same bytes run to run, as the base kernel's was (no atomics, a
fixed split; `docs/perf/determinism.md`). The decode repeated at 14.01 s
against cuDNN's 13.39 s (1.046×).

### The Wan 2.2 gate (convgate-wan22-704p, 5f102c3): the decode at 0.97× cuDNN

`fv-lab pod up --family convgate --cells convgate-wan22-704p-*` on an RTX
PRO 6000 (owner 2026-11-26, PR #260; record
`artifacts/runpod/convgate/5f102c3-1126062710-85ae/`): FastWan2.2 TI2V-5B
at 704 × 1280 × 121 (3 distilled steps) with the full Wan 2.2 VAE, cuDNN
bf16 convs against `FASTVIDEO_CONV3D=igemm` (the TMA kernel on the
eligible layers, the base kernel on the rest, through the NCDHW entry
with its transposes: the Wan VAE has no channels-last path yet).

| | cuDNN bf16 | igemm |
|---|---|---|
| VAE decode (121 frames at 704p) | 13.67 s | **13.21 s (0.97×)** |
| denoise (3 steps, the patch-embedding conv included) | 4.58 s | 4.60 s |
| peak device memory | 60 452 MiB | 57 892 MiB |
| frames, igemm vs cuDNN: PSNR mean | | 59.0 dB |
| LPIPS mean / max | | 1.1e-4 / 1.2e-4 |

The Wan 2.2 decode is faster on the in-tree kernel than on cuDNN, at
59 dB and LPIPS 1e-4 between the two decoders (bf16 summation order), and
2.5 GB less device memory. Both decode gates (LTX 1.05×, Wan 0.97×) are
within the owner's margin; the `auto` flip for sm_90+ is the owner's
call.

## WO-3b-iv A: the decode by kernel class (2026-11-30)

`FASTVIDEO_GPU_TRACE_DECODE=1` (CUPTI, every kernel of the decode, no
synchronisation) on the convgate arms. The Wan cell ran on a hand-built
pod in EUR-IS-1 with no volume and the tree from R2 (EU-RO-1 had no RTX
PRO 6000 stock for hours; the owner then decided on a third tier mode,
`weights = "r2"`, any data centre): record
`artifacts/runpod/convgate/ba19614-1130191911-5ff7/`. The LTX cell's
trace waits for EU-RO-1 capacity (its tree is on the volume).

### FastWan2.2 TI2V-5B 704 × 1280 × 121, full Wan 2.2 VAE decode

GPU busy 13.75 s (cuDNN arm) / 13.25 s (igemm arm); the device never idles
(idle fraction 0.000): the decode is kernel-bound, not launch-bound.

| kernel class | cuDNN arm | igemm arm | what it is |
|---|---|---|---|
| conv, in-tree (`conv_igemm_bf16_tma`, 644 calls) | | 4.22 s, 32 % | the 3-D convs on the TMA kernel |
| conv, cuDNN | 5.36 s, 39 % | 1.33 s, 10 % | the igemm arm's remainder is 63 **2-D** convs on cuDNN TF32 (`conv_nd` routes rank-4 convs to `cudnn_conv`, past the knob) |
| copies (`block_copy` 2300 calls, `gather_nd` 309) | 4.20 s, 31 % | 4.19 s, 32 % | `cat` / `pad_zeros` / `narrow` around every causal conv (the time padding, the feature cache, the 4 GB split pieces) |
| the igemm route's layout (NCDHW → NDHWC cast, transpose back, weight repack) | | 1.12 s, 8.5 % | `conv3d_igemm`'s wrappers |
| cuDNN's own layout (nchwToNhwc, nhwcToNchw) | 0.83 s, 6 % | 0.17 s, 1 % | |
| bias and residual (`add_bias_inplace`, `elem_add`) | 1.14 s, 8 % | 1.13 s, 9 % | one pass per conv, one per resnet |
| norm (`rms_norm_channels`, 480 calls) | 0.78 s, 6 % | 0.78 s, 6 % | per-pixel RMS + SiLU |
| casts (`cast_f32_bf16`, `cast_bf16_f32_bias_act`) | 1.13 s, 8 % | | the cuDNN bf16 route's own casts |
| upsample, other | 0.30 s, 2 % | 0.30 s, 2 % | |

The kill criterion (convs ≥ 85 %) is far from met: the conv kernels are
42 % of the igemm arm's decode, and **the tensor copies around them are
as large as the convs themselves**. Three findings for B:

1. **The copies are the biggest class after the convs (32 %).** Every
   `CausalConv3d::forward_with_cache` builds its input by `cat` of the
   cache frames and `pad_zeros` of the causal time padding, and the
   4 GB `CONV_SPLIT_ELEMS` split cuts the big stages into pieces by
   `narrow` + `cat` of the outputs: 2 600 copy kernels, 4.2 s. A
   channels-last decoder pass (B2) that keeps a padded ring of frames
   and hands the conv the view (the LTX fast decoder's way: `nt + 2`
   padded frames in place, no cat) removes nearly all of it. This is
   the same on the cuDNN arm, so it is the Wan decode's own cost, not the
   kernel route's: the decode can drop well below cuDNN's time, not
   just match it.
2. **The route's layout traffic is 8.5 %** (B1 / B2 as written), the
   bias and residual passes 9 % (C1), the norm 6 % (C2 once NDHWC).
3. **The 2-D convs are not on the knob**: 63 calls, 1.3 s (10 %), still
   cuDNN TF32 (`Tensor::conv_nd` sends rank-4 convs to `cudnn_conv`).
   The implicit GEMM handles 2-D as `kd = 1`; routing them is part of B
   and a prerequisite for 3d (removing the library).

Projected for B + C on this decode (from the table, to be measured):
convs 5.5 s + norm 0.8 s + upsample 0.3 s ≈ 6.6 s against cuDNN's
13.9 s, about 0.5×, if the copies, the layout passes and the bias passes
go. The remaining 1.3 s of cuDNN 2-D convs moves to the TMA kernel at
about its 3-D efficiency.

### LTX-2.5 1080p20s fast decode (the EU volume pod, record `artifacts/runpod/convgate/ba19614-1130192842-f4a4/`)

GPU busy 13.37 s (cuDNN arm) / 14.05 s (igemm arm), idle fraction 0.003.

| kernel class | cuDNN arm | igemm arm |
|---|---|---|
| conv kernels | 11.16 s, 83 % (`sm80_xmma_fprop_implicit_gemm_bf16 … nhwc tilesize128x128x64_stage3`, 12 228 calls, plus the indexed / 128×64 / 256×128 variants) | 11.85 s, **87 %** (`conv_igemm_bf16_tma`, 13 257 calls; plus `conv_sum_planes_bf16` 0.08 s) |
| `ltxv_norm_silu` (12 213 calls) | 1.10 s, 8.6 % | 1.08 s, 8.0 % |
| `ltxv_d2s_bias` | 0.25 s, 1.9 % | 0.25 s, 1.8 % |
| copies (`block_copy`, `mx_block_copy`) | 0.17 s, 1.3 % | 0.17 s, 1.2 % |
| everything else (bcast, unpatch, casts, rgb) | 0.17 s | 0.17 s |

The LTX fast decoder is the mirror image of Wan: it already keeps its
activations channels-last in a padded frame ring, so there is no layout
traffic and almost no copying, and the conv kernel is 87 % of the decode.
**On LTX the kill criterion of increment A holds**: the layers around the
kernel hold at most 13 points (8 of them the norm + SiLU pass, which C2
can fuse only on the 256-channel stages). The remaining gap to cuDNN is
in the kernel itself: cuDNN's 128×128×64 three-stage NHWC kernel does the
same work in 10.5 s where ours takes 11.85 s (1.13× per kernel; the
decode ratio is 1.05× because the other 13 % is common). Nothing in
B, C or D changes that; it is round-4 kernel work (pingpong consumer
groups, a persistent schedule, the 24 × 24 latent stages).

### What A decides for the work order
- **Wan (B, C):** go. Convs are 42 % of the decode and the copies around
  them 32 %; the channels-last decoder pass with the frame ring, the 2-D
  convs on the kernel, and the bias / residual epilogue can take the Wan
  decode to about half of cuDNN's time.
- **LTX (C2, D):** the WO's objective (≤ 0.90× cuDNN) is out of reach of
  the layers around the kernel (A's kill criterion, 87 %). C2's fused
  norm on the 256-channel stages is worth at most 5-8 points and D's
  narrow-latent work under 2; the kernel's own 1.13× against cuDNN's
  same-tile kernel is the lever, outside this WO. Proposed: B first, C1
  with it; C2 and D after B's measurements, kernel round 4 as its own WO.

## WO-3b-iv B1: the packed filter, the bias in the output pass, the 2-D convs on the knob (2026-11-30)

B1 (d17c188, PR #261) makes three changes to the Wan path under
`FASTVIDEO_CONV3D=igemm`: `CausalConv3d` packs its filter once and runs
`conv3d_igemm_prepacked` (no repack per call), the bias is added in the
output transpose (`conv_nhwc_to_nchw_f32`, `has_bias`) instead of a separate
pass, and `Tensor::conv_nd` sends a rank-4 conv through the kernel as the
`kd = 1` case instead of cuDNN TF32. Two switches bisect it:
`FASTVIDEO_CONV2D_IGEMM=0` (rank-4 convs stay on cuDNN) and
`FASTVIDEO_CONV_BIAS_FUSED=0` (the bias in its own pass).

### The convgate-r2 Wan gate (FastWan2.2 TI2V-5B 704 × 1280 × 121, RTX PRO 6000, no volume)

| record | 2-D on igemm | bias fused | cuDNN decode | igemm decode | ratio | LPIPS vs cuDNN | frames |
|---|---|---|---|---|---|---|---|
| `convgate-r2/42266d2-1130201813-5d32` | yes | yes | 13.89 s | 12.40 s | 0.89× | 0.069 (PSNR 23.3 dB) | **wrong** |
| `convgate-r2/a8090e7-1130205828-2d0c` | no | no | — | — | — | 1.5e-4 | right |
| `convgate-r2/a8090e7-1130210833-2ccf` | yes | no | — | — | — | 0.069 | **wrong** |
| `convgate-r2/a8090e7-1130211212-21c8` | no | yes | 13.69 s | 12.72 s | 0.93× | 1.5e-4 | right |

The cuDNN arm's frames are byte-identical to the earlier gates
(`convgate/5f102c3-…`, `convgate/ba19614-1130191911-5ff7`), so the reference
is stable; the packed filter and the fused bias are correct in the model and
give 0.93× (from 0.97×); the 2-D convs on the kernel break the frames.

### What conv_routes says (kernels group, `FASTVIDEO_CONV3D=igemm`, `rtx6000/103f052-11302131`)

Every route passes on every shape, including the Wan 2-D resample
geometries and the Tensor path itself (`CudaTensor::conv2d` under the knob,
route `tensor_conv2d`): `igemm_bias` (packed filter + fused bias) is within
8e-4 rel-L1 of cuDNN bf16 plus the bias on all 25 shapes, and `igemm_2d_as_3d`
/ `tensor_conv2d` within 1.4e-3 on the 2-D ones. The 1 × 1 × 1 shortcut
convs, which B1 also sends to the kernel, pass (`small-1x1x1`,
`wan-shortcut-1x1x1`). The first conv_routes shapes used output widths of
128 / 192 / 256; wider ones (`wan22-resample2d-*`, `small-2d-n160`, b991425)
pass too.

### The cause: the knob reached the denoiser (12231e8, `convgate-r2/12231e8-1130221143-610a`)

A one-off check ran cuDNN beside every rank-4 conv the kernel took and
logged the relative L1 per call (132 calls): every one is at the bf16 input
level (1.33e-3 … 1.69e-3). The calls are the VAE's resample convs
(1024 → 1024 at 88 × 160 and 176 × 320, 512 → 512 at 352 × 640) **and the
Wan transformer's patch embedding** (`[31, 48, 44, 80]` × `[3072, 48, 2, 2]`,
stride 2, `transformer.rs`), six calls per generation. `Tensor::conv_nd`'s
rank-4 branch served both, so the igemm arm denoised a different
trajectory: a different, plausible sample (PSNR 23 dB, LPIPS 0.07), not a
wrong decode. The fix (ec379fe): `Tensor::conv2d` stays on cuDNN whatever
the knob; the Wan VAE's resample conv calls `conv2d_vae`, the only caller of
the `kd = 1` route. `FASTVIDEO_CONV2D_IGEMM=0` keeps that one on cuDNN.

### The gate after the fix (ec379fe, `convgate-r2/ec379fe-1130223448-c78d`)

| arm | decode | ratio | peak | LPIPS vs cuDNN |
|---|---|---|---|---|
| cuDNN bf16 | 14.01 s | 1 | 60.1 GB | — |
| igemm (B1) | 12.39 s | **0.88×** | 56.3 GB | 1.5e-4 (max 1.7e-4) |

B1 meets the WO's ≤ 0.90× (from 0.97× at WO-3b-iii). The igemm arm's
decode by kernel class (`FASTVIDEO_GPU_TRACE_DECODE=1`): conv 52 % (the TMA
kernel 41 %, 754 calls; the two NCDHW ↔ NDHWC transposes 11 %), layout 35 %
(`block_copy` 18.5 %, `gather_nd` 16 %), norm / elementwise 11 %. The
repack kernel runs 63 times (once per filter) and the bias pass 95 times
(the attention block's 1 × 1 convs and the resample convs), down from
every call; cuDNN's TF32 2-D kernels are gone from the decode. What is left
is B2's: the transposes and copies around every conv are 46 % of the time.

## WO-3b-iv B2: the channels-last bf16 Wan decoder pass (2026-11-30, PR #263, merged at 927020c)

`wan/vae_fast.rs` behind `FASTVIDEO_WAN_VAE_FAST=1` with `FASTVIDEO_CONV3D=igemm`:
the activations stay `[t, h, w, c]` bf16 in frame rings (two history
frames per conv site, the feat-cache rule of `conv_cached`), every conv is
the TMA kernel's NDHWC entry (`conv3d_igemm_nhwc_bf16`), and the norm +
SiLU, upsample, dup-up and unpatchify are NHWC kernels (`wan_*` in
`wan/kernels/vae_fast.cu`). The attention block converts to f32 and back.

### The convgate-r2 Wan gate, three arms (`convgate-r2/927020c-1130230819-f2dc`)

FastWan2.2 TI2V-5B 704 × 1280 × 121, RTX PRO 6000 Blackwell, no volume
(weights from R2), the compare against the cuDNN bf16 arm:

| arm | decode | ratio | peak | PSNR mean / min | LPIPS mean / max |
|---|---|---|---|---|---|
| cuDNN bf16 (`FASTVIDEO_CONV3D=cudnn-bf16`) | 13.96 s | 1 | 60.1 GB | — | — |
| igemm, f32 NCDHW (B1) | 12.25 s | 0.88× | 56.0 GB | 57.6 / 57.2 dB | 1.5e-4 / 1.7e-4 |
| **fast, bf16 NDHWC (B2)** | **6.27 s** | **0.45×** | **38.9 GB** | 57.7 / 57.0 dB | 1.5e-4 / 1.7e-4 |

B2's gate (≤ 0.6× cuDNN, PSNR ≥ 50 dB) passes on its first GPU run; the
bf16 residency costs nothing against the cuDNN arm that the bf16 convs
alone did not already cost (the two rows agree to 0.1 dB). The whole
generation goes 10.8 s (denoise 4.55 s, decode 6.25 s).

### The fast arm's decode by kernel class (`FASTVIDEO_GPU_TRACE_DECODE=1`)

| kernel | s | calls | share |
|---|---|---|---|
| `conv_igemm_bf16_tma` | 5.17 | 619 | 85.3 % |
| `wan_rms_silu_nhwc` | 0.44 | 653 | 7.3 % |
| `wan_dup_up_nhwc` | 0.23 | 48 | 3.8 % |
| `wan_upsample_nhwc` | 0.16 | 48 | 2.7 % |
| everything else | 0.07 | | 1 % |

Conv 85 %, norm / elementwise 7 %, layout 0.4 % (from 35 % in B1's arm:
`block_copy` 2.24 s and `gather_nd` 1.95 s are gone, with the two
transposes per conv). The conv kernel's own 5.17 s is now the decode; A's
kill criterion (convs ≥ 85 %) is reached for Wan too, so the next
lever is the kernel (C's epilogue work is the norm's 0.44 s at most).

### Determinism (two runs of the same image, `convgate-r2/927020c-*`)

`convgate-r2/927020c-1130230819-f2dc` and `convgate-r2/927020c-1130231533-3d06`
(two pods, the same image): every arm's `frames.sha256.json` is identical
between the runs (cuDNN, igemm, fast), and the times repeat (fast 6.27 /
6.21 s, igemm 12.25 / 12.18 s, cuDNN 13.96 / 13.98 s). The fast arm's
frames differ from the igemm arm's (bf16 residency rounds the hidden state
at every store), each at the same distance from cuDNN.

### What B leaves open

- **The oracle decision point** (the WO's B2 gate against the Wan 2.2
  oracle, 65.7 dB / rel-L2 1.8e-3 with `--exact`): run 2026-12-01, see
  "The Wan 2.2 oracle" under WO-3c below: **63.97 dB** with the pass. The
  `wan-wan22-ti2v-oracle` cell needs the Diffusers reference dump served
  from an upstream pod (`FV_ORACLE_URL`) and the `wan` tier runs on the EU
  volume, which had no capacity all day; about an hour of two pods. The
  gate here (fast vs cuDNN bf16 57.7 dB, the same as the f32-resident
  igemm arm's 57.6 dB) says the bf16 residency adds nothing measurable
  over the bf16 convs at 704p; the owner decides whether the oracle run is
  still wanted before `FASTVIDEO_WAN_VAE_FAST` defaults on.
- C (the epilogue) has 0.44 s of norm to fuse on Wan and nothing on the
  copies; the conv kernel is 85 % of the decode in both decoders now. The
  kernel's own round (WO-3b-ii's leftovers, the 1.13× against cuDNN's
  same-tile kernel on LTX) is the lever for both.

### The Wan 2.2 oracle on B2 (wan-oracle-r2, 2026-12-01): two attempts, no runtime pod yet

The dedicated tier (`wan-oracle-r2`, its upstream stack `fastvideo-wan22`, ADR-0019 §24; PR #267) was tried twice
with `fv-lab oracle --family wan-oracle-r2 --cells wan5b-oracle wan5b-oracle-diff wan5b-oracle-exact
wan5b-oracle-exact-diff --extra-env FASTVIDEO_CONV3D=igemm FASTVIDEO_WAN_VAE_FAST=1 --wall-cap-s 5400
--upstream-wall-cap-s 5400`, both pods placed with no volume and no data centre:

| attempt | upstream pod | reference | runtime pod | outcome |
|---|---|---|---|---|
| `3a1289b` (`upstream/3a1289b-1201012737-9893`, `wan-oracle-r2/3a1289b-1201012737-5dca`) | `wzujn5uz3r25va`, 161 GB host RAM, ready in 188 s | `wan22-ti2v`: tree fetched in 60 s (572 MB/s), reference in 46 s, 599 MB dump | `ucpjs6o7w1hqrf`, 188 GB, ready in 59 s | `fv-lab run wan-oracle-r2` on the pod: `no tier or cell named wan-oracle-r2`: the runtime image `sha-3a1289b` bakes `lab/` from before the tier |
| `f34141a` (`upstream/f34141a-1201013614-8d45`; no runtime directory: no pod) | `plao5kzghf4nyn`, 188 GB, ready in 139 s | served as above | none: `no capacity` on the create | the runtime side fails on the first refused create; the upstream pod is released |

Both runs deleted their pods (about $0.50 in all; balance $19.23 after). What the second attempt shows: the strict stock
query (`secureCloud:true, minMemoryInGb:96`, no data centre) flapped between `Low` and null minute to minute during
the hour, i.e. one PRO 6000 host at a time; the upstream pod takes it, and when the reference is served three minutes
later the runtime pod finds none. Neither `fv-lab pod up` nor fv-deploy's `up` retries a `NoCapacity` create, so the
driver's `--stock-wait-s` (2100 s) never comes into play. The measurement needs either two hosts in stock at once, or a
bounded capacity retry for the runtime side (fv-deploy `UpOptions`, `pod up --capacity-wait-s`, passed by
`runtime_args` within the stock wait, with the upstream pod kept alive by the driver's keepalive): a change outside
this PR's owner decision, left for the coordinator. The residency decision stays open as "What B leaves open" says.

## WO-3b-v K0: the decode's conv time by geometry (2026-12-01, PR #265)

The decode trace tags every conv call with its geometry and plan and
matches the conv main kernels to the tags in launch order
(`gpu_trace::conv_by_geometry`); on every arm the counts matched one to
one (LTX 13 257 calls, Wan 723 / 771 / 636). Record
`artifacts/runpod/convgate-r2/8b22e12-1201000959-8aa5/` (both decoders
on the `convgate-r2` tier, the LTX tree from R2; RTX PRO 6000).

### LTX-2.5 1080p20s fast decode: cuDNN NHWC 11.07 s of conv against ours 11.85 s (1.07× per kernel; decode 13.33 vs 14.16 s)

By channel width (both decoders use the same tile, 128 × 128 × 64, three
stages):

| class | share of our conv time | cuDNN | ours | ratio | TFLOP/s (ours vs cuDNN) |
|---|---|---|---|---|---|
| 512 → 512 (14 × 56 × 96 and the 40 × 96 / 56 × 64 tiles) | 37 % | 4.20 s | 4.40 s | **1.05×** | 370-390 vs 387-412 |
| 256 → 256 | 26 % | 2.93 s | 3.13 s | **1.07×** | 323-367 vs 346-400 |
| 128 → 128 (14 × 112 × 192) | 18 % | 1.92 s | 2.17 s | **1.13×** | 339-340 vs 382-383 |
| 512 → 4096, 256 → 512, 1024 → 1024 | 5 % | | | 1.06× | |
| 128 → 48 (the output conv, N = 48) | 0.6 % | 0.058 s | 0.077 s | 1.33× | |
| 1024 → 4096 | 0.6 % | | | 0.93× | |

Every class is a wide full-resolution shape (M = 75 k to 300 k rows, one
frame chunk of 13-14 frames); the 24 × 24 latent stages that
`conv_routes` measures at 1.14-1.17× (`ltx-1024`, `ltx-up-4096`) are
under 1 % of the decode. **The gap grows as K shrinks**: 1.05× at
K = 27 × 512, 1.07× at 27 × 256, 1.13× at 27 × 128 (54 k-tiles of 64 per
CTA), 1.33× at N = 48 (one 128-wide N tile, 38 % of it used). That is the
signature of a fixed cost per CTA (the prologue: barrier init and tensor
map prefetch, the three-stage fill, the drain and the epilogue) that cuDNN's
kernel amortises and ours pays once per 128 × 128 tile: at K = 3 456 the
mainloop is 54 k-tiles and the fixed part is worth about 12 points. K1's
persistent grid (one prologue per SM, the next tile's loads under this
tile's epilogue) is the increment that targets exactly this; K2's
narrow-latent rule is moot for the LTX decode and is replaced by a
narrow-N tile for the output convs (below).

### FastWan2.2 704p decode: ours 4.99 s of conv against cuDNN's NCDHW bf16 plans 5.42 s (0.92×)

| class | share | cuDNN | ours | ratio | TFLOP/s (ours vs cuDNN) |
|---|---|---|---|---|---|
| 256 → 256 (7 × 352 × 640) | 24 % | 1.15 s | 1.18 s | 1.03× | 409 vs 421 |
| 512 → 512 (8 × 176 × 320) | 23 % | 1.12 s | 1.15 s | 1.03× | 419 vs 432 |
| 1024 → 1024 (4 × 88 × 160) | 17 % | 0.83 s | 0.85 s | 1.02× | 423 vs 433 |
| 512 → 256, 1024 → 512 | 19 % | 0.91 s | 0.93 s | 1.02× | |
| the 2-D resample convs (k1x3x3, b = 4-8) | 13 % | cuDNN TF32: 1.32 s | 0.66 s | **0.50×** | 404-420 vs 200-210 |
| 256 → 12 (the output conv, N = 12) | 2.4 % | 0.056 s | 0.119 s | **2.2×** | 38 vs 84 |

On the 3-D classes cuDNN's NCDHW plans run 2-3 % faster than our kernel
(432 against 419 TFLOP/s on the 512 class, the same tile), and the Wan
decode's 0.92× comes from the 2-D convs, which cuDNN ran in TF32 before
B1. The output conv (N = 12) runs at 38 TFLOP/s: one 128-wide N tile with
12 live columns. The fast arm (B2) has the same classes at 383-409 TFLOP/s
(8-frame chunks, b = 1) and its conv time is 5.25 s of the 6.33 s decode.

### What K0 decides
- The kill criterion does not apply: two classes above 1.05× carry 44 %
  of the LTX conv time (256 → 256 at 1.07×, 128 → 128 at 1.13×).
- K1 (persistent grid, raster) first: the fixed per-tile cost is the
  measured gap, largest where K is short. Target: the 128 and 256
  classes to ≤ 1.02×, which is the LTX decode at ≤ 1.00× per kernel.
- K2 becomes the narrow-N tile (N ≤ 64: the LTX 128 → 48 and Wan 256 → 12
  output convs, 2-3 % of each decode at 1.3-2.2×) and the narrow-latent
  split rule only where `conv_routes` still shows it (the 24 × 24 shapes
  are not in the decode).
- K3 (the mainloop) stays the decision point: the 512 class's 1.05× at
  387 against 405 TFLOP/s is what the persistent grid cannot reach.

## WO-3b-v K1: the persistent grid (2026-12-01, PR #266): no gain; the hypothesis falsified

`conv_igemm_bf16_tma_p` (variant `tma_p`, `FASTVIDEO_CONV_IGEMM_VARIANT`):
the same TMA body with a tile loop, one CTA per SM walking the tiles
`gridDim.x` apart in the n-fastest order, the mbarrier phases running on
across tiles, the accumulators zeroed per tile; the one-tile kernel is the
same body with one iteration.

### conv_routes (`rtx6000/5c5ef33-12010045`, `rtx6000/fd676a8-12010124`)

Every correctness check passes and `tma_p`'s error statistics against the
host and cuDNN references are identical to `tma`'s on every shape, split-K
shapes and the decode's own classes included: the two kernels produce the
same bits in isolation. Time: within ±2 % of `tma` on every shape
(ltx-dec-512 1.02×, ltx-dec-256 1.00×, ltx-dec-128 0.99×, wan22-1024
1.02×, ltx-up-4096 1.03×, ltx-256 0.99×).

The decode's three LTX classes, added as `ltx-dec-512 / -256 / -128`
(b = 1, D = 16 → OD = 14), run at 0.98× / 0.99× / 0.87× of cuDNN's
**NCDHW** bf16 plans here, while the decode's cuDNN arm uses its NHWC
kernel (`sm80_xmma_fprop_implicit_gemm_bf16 … nhwc tilesize128x128x64`),
which is 5-20 % faster than the same library's NCDHW plan on these
shapes: the micro-benchmark's reference flatters us on LTX. A
`cudnn_nhwc` route (the LTX fast decoder's plan machinery) belongs in
conv_routes before the next kernel round is judged by it.

### The LTX decode gate on `tma_p` (`convgate-r2/fd676a8-1201011359-081a`)

| | cuDNN NHWC | `tma` (K0, 8b22e12) | `tma_p` |
|---|---|---|---|
| conv kernels, 13 257 calls | 11.12 s | 11.85 s (1.070×) | 11.82 s (1.063×) |
| 512 → 512 | 4.21 s | 1.045× | 1.042× |
| 256 → 256 | 2.95 s | 1.062× | 1.064× |
| 128 → 128 | 1.93 s | 1.128× | 1.118× |
| frames vs cuDNN, LPIPS | | 1.37e-4 | 1.37e-4 |

Nothing moved. The reading of K0 was that a fixed cost per tile (prologue,
pipeline fill, epilogue) explains the gap growing as K shrinks; the
persistent grid removes the prologue and lets the producer prefetch the
next tile under this tile's epilogue, and that changed the time by less
than a point. So the fixed cost is not the producer's: it is the
consumers' own work per tile (the first three k-tiles' wait, the
accumulator zeroing, the epilogue's 32 KB of stores through the same
warps that issue the mma), which a single consumer group cannot overlap
whatever the grid does. Hiding it takes a second consumer group that runs
the next tile's mainloop while this one stores (CUTLASS's ping-pong
schedule, with `setmaxnreg` to fit two groups' accumulators): that is K3,
and it is now the one increment with a mechanism behind the measured gap.

One open observation: the `tma_p` decode's frames differ from the `tma`
decode's in 41 of 481 frames (163-277), at the fourth decimal of the mean
squared error, while `tma` itself has been byte-identical across four
runs and `tma_p` is bit-identical to `tma` on every conv_routes shape
(the decode's classes included). Not explained; `tma_p` is not served
(the default stays `tma`) and the question is parked with the variant.

### What K1 decides
- `tma_p` stays a conv_routes variant, not the served kernel.
- K2 (the narrow-N tile for the N = 12 / 48 output convs, 2-3 % of each
  decode at 1.3-2.2×) is cheap and certain; K3 (ping-pong consumer
  groups with `setmaxnreg`) is the lever for the 128 / 256 classes and is
  the decision point the WO named: about $3 of kernels runs and the two
  gates, one or two sessions of kernel work.

## WO-3b-v K2: the narrow-N tile (2026-12-01, PR #269)

`conv_igemm_bf16_tma_n64` (variant `tma_n64`): the TMA body with BN = 64,
the same eight consumer warps as 64 × 16 warp tiles, 16 KB + 8 KB a
stage (72 KB dynamic); the plan takes it for N ≤ 64 under the default
variant. K0 had the decoders' output convs at 2.2× (Wan 256 → 12, one
128-wide N tile with 12 live columns) and 1.3× cuDNN (LTX 128 → 48).

### conv_routes (`rtx6000/cff72f8-12010156`, 404 checks, every one passing)

| shape | cuDNN bf16 | `tma` | `tma_n64` | n64 / tma | n64 / cuDNN |
|---|---|---|---|---|---|
| wan-out-12 (256 → 12, 8 × 352 × 640) | 6.60 ms | 8.21 ms | **6.10 ms** | 0.74 | **0.92** |
| ltx-out-48 (128 → 48, 16 × 112 × 192) | 0.99 ms | 0.98 ms | **0.76 ms** | 0.77 | **0.76** |
| small-2d-n160 (N = 160, three N tiles) | 0.060 | 0.052 | 0.036 | 0.68 | 0.59 |
| the wide-N shapes (N ≥ 128) | | | | 1.14-1.29 | not taken |

On N = 12 the narrow tile still wastes 81 % of its mma (12 of 64
columns), so the Wan output conv lands at 0.92× cuDNN rather than the
0.5× a 16-wide tile would give; a BN = 32 tile needs a different B
fragment layout (the pairs rule) and is not worth its code for 2 % of the
decode. The plan's rule (`N <= 64 → tma_n64`) is what the decodes see;
the five-arm gate follows.

### The five-arm gate on K2 (`convgate-r2/cff72f8-1201020341-90c8`)

| arm | conv time (K0 → K2) | the output conv (K0 → K2) | frames vs K0 | LPIPS vs cuDNN |
|---|---|---|---|---|
| LTX igemm | 11.85 → 11.76 s | 128 → 48: 0.077 → 0.06 s | identical (481) | 1.37e-4 |
| Wan igemm (f32 NCDHW) | 4.99 → 4.93 s | 256 → 12: 0.103 → 0.069 s | identical (242) | 1.48e-4 |
| Wan fast (bf16 NDHWC) | 5.25 → 5.19 s | 256 → 12: 0.121 → 0.078 s | identical (242) | 1.47e-4 |

The plan's rule took `tma_n64` on exactly the output convs; the frames are
the same bytes as K0's on every arm (the narrow tile sums the same k-tiles
in the same order), and each decode's conv time drops by the 1 % the
class was worth. Decode wall times are within run-to-run noise (the cuDNN
arms moved as much). K2 done; `tma_n64` is served for N ≤ 64.

## WO-3b-v K3a: ping-pong at 128 × 64 (2026-12-01, PR #270): the schedule hides nothing

`conv_igemm_bf16_tma_pp` (variant `tma_pp`): K1's persistent loop over
128 × 64 tiles, the eight consumer warps as two groups of four (2 × 2 of
64 × 32) taking the CTA's tiles alternately, an ordering mbarrier per
group, four 24 KB stages, 288 threads, today's register count.

### conv_routes (`rtx6000/711b91b-12010308`, 440 checks, every one passing)

| shape | cuDNN bf16 | `tma` | `tma_n64` (one group, same tile) | `tma_pp` | pp / n64 | pp / tma |
|---|---|---|---|---|---|---|
| ltx-dec-512 | 3.25 ms | 3.12 | 3.87 | 3.93 | 1.02 | 1.26 |
| ltx-dec-256 | 0.95 | 0.94 | 1.08 | 1.08 | 1.00 | 1.15 |
| ltx-dec-128 | 1.32 | 1.15 | 1.32 | 1.29 | 0.98 | 1.12 |
| wan22-1024-s1 | 4.98 | 4.67 | 5.77 | 5.87 | 1.02 | 1.26 |
| wan22-256-s3-halfw | 3.44 | 2.83 | 3.37 | 3.46 | 1.03 | 1.22 |
| ltx-256 | 2.91 | 2.61 | 3.10 | 3.17 | 1.02 | 1.22 |
| ltx-out-48 (N = 48) | 1.02 | 0.99 | 0.75 | 0.74 | 0.98 | 0.75 |

`tma_pp` is bit-identical to `tma` on every shape but the two where the
split rule differs for the 64-wide tile (bench-384x3x30x52: 9 against 16
splits; ltx-1024: 1 against 2), which is a different k partition, not an
error (both pass the host and cuDNN bounds). Against the single-group
kernel of the same tile the ping-pong schedule is within −2 … +3 %: the
epilogue and fill it was built to hide are not what the time is. And the
128 × 64 tile itself costs 12-26 % against 128 × 128 on every wide shape
(A read per 64 outputs instead of 128), which is K2's result again.

### What K3a decides
- K1 and K3a together close the per-tile hypothesis: neither the producer's
  side (prologue, prefetch) nor the consumers' side (fill, epilogue) of the
  fixed cost per tile moves the LTX classes. The gap to cuDNN's NHWC
  kernel (1.05× / 1.07× / 1.13× at 512 / 256 / 128 channels) is in the
  mainloop's steady state: the ldmatrix + mma issue stream of the 2 × 4
  warps of 64 × 32 at one CTA per SM, where `probe_noload` already put it.
- The only structural change left that targets it is K3b: 64 × 64 warp
  tiles (half the ldmatrix traffic per mma) at a 232-register budget,
  which needs `setmaxnreg` (sm_90a / sm_100a / sm_120a cubins, a build
  change) and 384 threads, with or without ping-pong. One or two sessions
  of kernel work and about $4; the gain is bounded by `probe_noload`
  (0.85-0.90× cuDNN NCDHW on the wide shapes, i.e. at most 10-15 points).
  That is the WO's decision point; `tma_pp` and `tma_p` stay conv_routes
  variants, `tma` and `tma_n64` are served.

## WO-3b-v K3b: the warpgroup kernel (2026-12-01, PR #271): correct, bit-identical, 1-8 % slower

`conv_igemm_bf16_tma_wg` (variant `tma_wg`, its own module built for
sm_90a / sm_100a / sm_120a): 384 threads, a producer warpgroup at 56
registers (`setmaxnreg.dec`), two consumer warpgroups at 224
(`setmaxnreg.inc`) each running a 128 × 128 tile as 2 × 2 warps of
64 × 64 (half the ldmatrix traffic per mma of the 64 × 32 warp tile),
ping-pong over the persistent loop; three 32 KB stages. ptxas: 168
registers at launch, no spills on sm_90a, 24 B on sm_120a.

### conv_routes (`rtx6000/4cf641b-12010419`, 476 checks, every one passing)

| shape | cuDNN bf16 | `tma` | `tma_wg` | wg / tma | TFLOP/s tma → wg |
|---|---|---|---|---|---|
| ltx-dec-512 | 3.31 ms | 3.17 | 3.41 | 1.08 | 336 → 312 |
| ltx-dec-256 | 0.98 | 0.96 | 0.99 | 1.03 | 278 → 270 |
| ltx-dec-128 | 1.35 | 1.17 | 1.18 | 1.01 | 227 → 225 |
| wan22-1024-s1 | 5.06 | 4.70 | 5.06 | 1.08 | 339 → 315 |
| wan22-512-s2 | 5.23 | 4.79 | 5.09 | 1.06 | 333 → 313 |
| wan22-resample2d-640 | 17.5 | 15.3 | 15.7 | 1.02 | 278 → 272 |
| ltx-up-4096 | 5.32 | 6.19 | 6.57 | 1.06 | 248 → 234 |

Bit-identical to `tma` on every shape (the same k order per tile), and
slower on every wide one. Halving the ldmatrix traffic did not pay: with
the two groups serialised by the ordering barrier, four warps issue mma at
a time instead of eight, one per SM sub-partition, and a single warp's
`mma.sync` stream does not keep the tensor core busy on CC 12.0 (the
`w64` variant of the rounds, four warps of 64 × 64 at two CTAs per SM,
ran at the base kernel's speed for the same reason). The 128-channel
class, where the fill and epilogue are the largest share, is the one
shape where `tma_wg` matches `tma`: the schedule hid that cost and the
issue rate took it back.

### What the kernel round decides

Four structural changes to the served kernel, each correct and
bit-identical, none faster on the decodes' classes:

| increment | change | result on the LTX classes |
|---|---|---|
| K1 | persistent grid | ±1 % |
| K2 | narrow-N tile for N ≤ 64 | the output convs 0.67× (served) |
| K3a | ping-pong at 128 × 64 | 12-26 % slower (the tile), ±3 % (the schedule) |
| K3b | `setmaxnreg`, 64 × 64 warp tiles, ping-pong | 1-8 % slower |

The TMA kernel's 2 × 4 warps of 64 × 32 at one CTA per SM, BK = 64, three
stages, is a local optimum for `mma.sync` on CC 12.0: the no-load probe
bounds it at 0.85-0.90× cuDNN's NCDHW plans, it runs at 0.92-0.99× of them
on the decodes' wide classes and at 1.05-1.13× of cuDNN's hand-scheduled
NHWC kernel (`sm80_xmma_fprop_implicit_gemm_bf16 … nhwc tilesize128x128x64`)
on the LTX decode. What separates the two is instruction scheduling inside
the k-tile (xmma's SASS interleaves ldmatrix and mma across two k16 chunks
per warp with software pipelining nvcc does not reproduce from this source),
not the tile, the grid, the register budget or the schedule. Closing that
takes hand-ordered PTX of the inner loop or a wider warp tile with eight
warps issuing (a 256 × 128 CTA tile, 48 KB a stage, two stages), each a
round of its own with uncertain return against a 5 % decode gap.

WO-3b-v ends here with K2 served and the other variants kept for
conv_routes. The decoders stand at: LTX-2.5 1080p20s 1.05× cuDNN NHWC
(from 1.42× at step 3's start), Wan 2.2 704p 0.88× (f32 path) and 0.45×
(the channels-last pass) against cuDNN; the `auto` flip to igemm on sm_90+
is the owner's call.

## The `auto` flip (2026-12-01, PR #272): `auto` is the implicit GEMM on sm_90+

Owner decision 2026-12-01 ("flip the switch to auto and remove our
dependency on cuDNN"): `FASTVIDEO_CONV3D=auto` serves the implicit GEMM on
sm_90+ wherever the geometry allows (C_in a multiple of 8), through one
predicate (`conv::igemm_served`) asked by every site that keyed on the
knob (`conv3d`, the Tensor 2-D route, the Wan VAE's prepacked path and its
channels-last pass, the LTX fast decoder). Decision-log entry
FVID-2026-12-01-conv-auto-igemm.

### The seven-arm gate (`convgate-r2/8c9a7e6-1201053229-6c79`)

The two convgate cells with an `auto` arm each (no knob set beyond
`FASTVIDEO_CONV3D=auto`), on one RTX PRO 6000 at $2.69/h:

| arm | frames vs the `igemm` arm | PSNR vs cuDNN | LPIPS vs cuDNN | decode |
|---|---|---|---|---|
| LTX-2.5 1080p20s `auto` | 481 / 481 byte-identical | 55.87 dB | 1.37e-4 | 31 s (cuDNN 30 s) |
| Wan 2.2 704p `auto` | 121 / 121 byte-identical | 57.62 dB | 1.48e-4 | 12.39 s (cuDNN 14.06 s) |
| Wan 2.2 704p `fast` (`auto` + `FASTVIDEO_WAN_VAE_FAST=1`) | 0 / 121 (its own pass) | 57.68 dB | 1.47e-4 | 6.57 s warm |

`auto` and `igemm` produce the same bytes on both decoders, and the same
compare numbers against cuDNN to the last digit (the LTX pair 55.8696 dB,
the Wan pair 57.6214 dB), so the flip changes the default and nothing
else. `FASTVIDEO_WAN_VAE_FAST` stays its own knob: `auto` does not turn on
the channels-last pass (the `fast` arm's bytes differ from `auto`'s as they
did from `igemm`'s in B2).

## WO-3c: the small kernels and the GEMM-shaped convs (2026-12-01, PR #273)

The remaining cuDNN conv call sites moved in-tree (worker, branch
`claude/adr24-step3c`): `rt/kernels/conv_direct.cu` (a direct N-D
cross-correlation, groups incl. depthwise, dilation, stride, zero pad, f32
FMA in the host twins' sum order, one output per thread, one output
channel's filter in shared memory when it fits; its transposed form as a
gather per output sample, so no atomics), the k = s patch embeds as
space-to-depth plus the shared-left cuBLAS GEMM, and the 1-D routing
(`rt/conv_direct.rs`: pointwise → GEMM, dense C ≥ 256 → the implicit GEMM
with D = H = 1 or the direct kernel per `FASTVIDEO_CONV1D`, the rest
direct). `CudaTensor::{conv1d, conv_transpose1d, conv2d_groups,
conv3d_groups}`, the patch embeds in `conv_nd`, ESRGAN's forced-FMA convs
and LPIPS's convs name no `cudnn_*` route any more; `conv3d` under `igemm`
sends a C_in not a multiple of 8 (an encoder's 3 → C) to the direct kernel.

### The kernel rows (`rtx6000/69126fa-12010631`, exact mode, 126 / 126)

Groups `gemm`, `conv`, `esrgan`, `determinism` on one RTX PRO 6000, every
check passing against the host references at the `op` tolerance (1e-5):

| row | rel-L2 vs host |
|---|---|
| `patch_conv_wan` ([3072, 48, 2, 2] on the Wan patch embed), `patch_conv_h3` | 1.5e-7, 7.0e-7 |
| `conv_direct_2d_{s2_p1, dil2, groups4, depthwise_s2}` | 0.7-1.3e-7 |
| `conv_direct_3d_{depthwise_t, groups2_s2}` | 0.5-1.8e-7 |
| `conv1d_{resblock_d3, downsample_depthwise, grouped, pointwise_gemm}` | 0.7-3.7e-7 |
| `conv1d_dense_c256_{k7_d3, k3_s2}` (the direct route in exact mode) | 5.0-7.6e-7 |
| `conv_transpose1d_{upsample_x5, upsample_x2, upsample_depthwise, dilated}` | 0.5-2.9e-7 |
| `determinism_conv_transpose1d` | 0 mismatches over 3 repeats |
| `esrgan_tiny_x{4,3,2}_device_vs_host`, `esrgan_pack_*` | byte-exact (`esrgan_real_*` skipped: no weights on the kernels pod) |

### The audio gate (`convgate-r2/69126fa-1201063231-7eba`, the `convgate-audio` cell)

The work order routed the dense 1-D convs (the vocoders' residual stacks,
1536 and 1024 channels, k 3 / 7 / 11, dilated) to the bf16 implicit GEMM
and gated audio at SNR ≥ 60 dB "f32 FMA both sides": those two lines
disagree, and the gate decides. The cell runs LTX-2.5 (768x512x49, two-stage,
2 s of audio) and FastH3 4-step VSA (832x480, 5 s) once each under
`FASTVIDEO_CONV1D=direct` and `=igemm`, in fast mode; the frames compared
by fv-lab, the waveforms fetched from the pod and compared off it:

| path | frames direct vs igemm | waveform SNR, igemm vs direct | max abs diff | audio decode, direct / igemm |
|---|---|---|---|---|
| LTX-2.5 vocoder (SnakeBeta + BWE) | 98 / 98 byte-identical | **31.0 dB** | 5.9e-2 (signal rms 0.23) | 0.24 s / 0.14 s (the clip's decode 0.51 / 0.40 s) |
| H3 audio VAE | 248 / 248 byte-identical | **53.2 dB** | 9.4e-3 (signal rms 0.16) | 0.238 s / 0.144 s |

The bf16 operands cost 29 dB on the LTX vocoder (its 1536-channel k = 11
stacks run many convs in series, each rounding the activations to bf16)
and 7 dB on H3; both land under the gate. The direct f32 kernel buys that
back for about 0.1 s a clip (0.5 s on a 20 s LTX clip, about 1 % of its
decode), and its result is the cuDNN f32 route's precision class (the
device-vs-host rows above at 1e-7 rel-L2: sum order only). So
`FASTVIDEO_CONV1D=auto` serves `direct` and `igemm` stays opt-in, until an
audio gate that accepts bf16 operands says otherwise (owner's call; the
cell is in both convgate tiers for it). The video paths read none of this:
the frames are the same bytes under either arm.

### The Wan 2.2 oracle (B2's decision point)

The first live run of the `wan-oracle-r2` tier (two pods, PR #267's
branch, image `571a476`, 2026-12-01) ran the arms under
`FASTVIDEO_CONV3D=igemm` to reach the channels-last pass, and the oracle
stage's encoder conv (C_in = 12 after patchify) refused the forced route
(`C_in = 12 is not a multiple of 8`): under `auto` since the flip it falls
to cuDNN (and to `conv_direct` under WO-3c). The rerun on the merged
branch (`fde3516`: main's `auto` flip, `FASTVIDEO_WAN_VAE_FAST=1` alone;
`wan-oracle-r2/fde3516-1201065342-a2ee`, upstream pod
`upstream/fde3516-1201065342-6e6a`), the channels-last bf16 decoder pass
confirmed in the log, against the Diffusers reference:

| check | ours vs the reference | gate |
|---|---|---|
| `vae_decode` (the B2 pass: `auto` convs = igemm, bf16 residency) | **63.97 dB**, rel-L2 2.18e-3, cosine 0.9999976, 0.55 s | ≥ 40 dB |
| `vae_encode` (cuDNN f32 for the 12-channel conv_in under `auto`) | rel-L2 5.46e-3 | ≤ 1e-2 |
| `t2v_dit_out` / `i2v_dit_out` | rel-L2 2.65e-2 / 1.47e-2 | ≤ 5e-2 |
| `taehv_vs_vae_decode` | 35.5 dB (TAE, informational) | |

Against the cuDNN f32 `--exact` figure B carried (65.7 dB / rel-L2
1.8e-3), the fast pass costs 1.7 dB at the oracle, 24 dB above the gate,
with the decode at 0.45× cuDNN's time (B2). The tensor-diff arm
(`wan5b-oracle-diff`, `compare-dumps`) passed with no common tensors to
compare (the oracle arm's dump held none of the reference's names), so
the module numbers above are the record. The residency decision
(`FASTVIDEO_WAN_VAE_FAST` on by default) is the owner's; the numbers say
the pass is within the oracle's gate by a wide margin.
