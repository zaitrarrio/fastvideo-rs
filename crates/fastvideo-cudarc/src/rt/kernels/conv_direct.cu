// ---- Direct convolutions (ADR-0024 step 3, WO-3c) --------------------------
//
// The convolutions the implicit GEMM (conv_igemm.cu) does not take: the small
// f32 ones. Every kernel here is f32 FMA in a fixed order with one output
// element per thread, so the result is the same bits on every run and on
// every device (docs/perf/determinism.md), and the host twins
// (rt/ops.rs `host::conv1d`, `conv_transpose1d`, `conv2d`) are the reference.
// Layouts are the callers' NC(D)HW / OI(D)HW; a 1-D conv is a 3-D with
// D = H = 1 and a 2-D one has D = 1 (rt/conv_direct.rs).
//
//   conv_space_to_depth_f32   the permute of a k = s, pad 0 conv (a patch
//                             embed): [n, c, od*kd, oh*kh, ow*kw] →
//                             [n, c*kd*kh*kw, od*oh*ow], so the conv is one
//                             cuBLAS GEMM with the OI(D)HW filter as is.
//   conv_direct_f32           N-D forward: groups (incl. depthwise), dilation,
//                             stride, zero padding. One output channel's
//                             filter in shared memory when it fits 48 KB.
//   conv_transpose_direct_f32 N-D transposed (PyTorch ConvTranspose): a gather
//                             per output sample, no atomics.

// Space-to-depth: out[n, c, kd, kh, kw, od, oh, ow] = x[n, c, od*KD+kd, oh*KH+kh, ow*KW+kw].
// Input rows beyond OD*KD (etc.) are the conv's dropped tail. One thread per
// output element, consecutive threads along ow (coalesced on both sides
// when KW = 1, strided by KW otherwise: a patch embed runs once per frame).
extern "C" __global__ void conv_space_to_depth_f32(
    const float* __restrict__ x, float* __restrict__ out, long total,
    int C, int D, int H, int W, int KD, int KH, int KW, int OD, int OH, int OW
) {
    long i = IDX();
    if (i >= total) return;
    int ow = (int)(i % OW); long r = i / OW;
    int oh = (int)(r % OH); r /= OH;
    int od = (int)(r % OD); r /= OD;
    int kw = (int)(r % KW); r /= KW;
    int kh = (int)(r % KH); r /= KH;
    int kd = (int)(r % KD); r /= KD;
    int c = (int)(r % C);
    long n = r / C;
    long id = (long)od * KD + kd, ih = (long)oh * KH + kh, iw = (long)ow * KW + kw;
    out[i] = x[(((n * C + c) * D + id) * H + ih) * W + iw];
}

// Forward N-D cross-correlation, f32 FMA. x [B, C, D, H, W], w [N, C/groups,
// KD, KH, KW], y [B, N, OD, OH, OW]. Grid (ceil(OD*OH*OW / 256), N, B),
// block 256: one thread per output pixel of one (batch, output channel), a
// warp along ow so the input reads coalesce and the filter broadcasts. With
// `wsm` the output channel's filter (C/groups * taps floats) is staged in
// dynamic shared memory; without it the taps are read through L1. The sum
// runs ci-major then tap-major, the host twins' order.
extern "C" __global__ void __launch_bounds__(256) conv_direct_f32(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
    int C, int D, int H, int W, int N, int OD, int OH, int OW,
    int KD, int KH, int KW, int SD, int SH, int SW, int PD, int PH, int PW, int DD, int DH, int DW,
    int groups, int wsm
) {
    extern __shared__ float cd_wsh[];
    const int o = blockIdx.y;
    const long b = blockIdx.z;
    const int cg = C / groups, og = N / groups;
    const int g = o / og;
    const int taps = KD * KH * KW;
    const int wlen = cg * taps;
    const float* wg = w + (long)o * wlen;
    if (wsm) {
        for (int i = threadIdx.x; i < wlen; i += blockDim.x) cd_wsh[i] = wg[i];
        __syncthreads();
        wg = cd_wsh;
    }
    const long P = (long)OD * OH * OW;
    const long p = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;
    const int ow = (int)(p % OW);
    const long q = p / OW;
    const int oh = (int)(q % OH);
    const int od = (int)(q / OH);
    const int d0 = od * SD - PD, h0 = oh * SH - PH, w0 = ow * SW - PW;
    const long plane = (long)D * H * W;
    const float* xb = x + (b * C + (long)g * cg) * plane;
    float acc = 0.f;
    for (int ci = 0; ci < cg; ci++) {
        const float* xc = xb + (long)ci * plane;
        const float* wc = wg + ci * taps;
        for (int kd = 0; kd < KD; kd++) {
            const int id = d0 + kd * DD;
            if (id < 0 || id >= D) continue;
            for (int kh = 0; kh < KH; kh++) {
                const int ih = h0 + kh * DH;
                if (ih < 0 || ih >= H) continue;
                const float* xr = xc + ((long)id * H + ih) * W;
                const float* wr = wc + (kd * KH + kh) * KW;
                for (int kw = 0; kw < KW; kw++) {
                    const int iw = w0 + kw * DW;
                    if (iw < 0 || iw >= W) continue;
                    acc = fmaf(xr[iw], wr[kw], acc);
                }
            }
        }
    }
    y[(b * N + o) * P + p] = acc;
}

// Transposed N-D convolution (PyTorch ConvTranspose semantics) as a gather:
// x [B, C, D, H, W], w [C, N/groups, KD, KH, KW], y [B, N, OD, OH, OW] with
// OD = (D - 1) * SD - 2 * PD + DD * (KD - 1) + out_pad + 1 (the caller's
// shape). Output sample od receives x[id] * w[kd] where od = id * SD - PD +
// kd * DD, so for each tap the input index is (od + PD - kd * DD) / SD when
// that divides. Same grid, filter staging and sum order as conv_direct_f32;
// the staged filter is the output channel's column, [C/groups, taps], of
// the strided OI layout. Outputs no input reaches (the out_pad tail) are 0.
extern "C" __global__ void __launch_bounds__(256) conv_transpose_direct_f32(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
    int C, int D, int H, int W, int N, int OD, int OH, int OW,
    int KD, int KH, int KW, int SD, int SH, int SW, int PD, int PH, int PW, int DD, int DH, int DW,
    int groups, int wsm
) {
    extern __shared__ float cd_wsh[];
    const int o = blockIdx.y;
    const long b = blockIdx.z;
    const int cg = C / groups, og = N / groups;
    const int g = o / og, oi = o % og;
    const int taps = KD * KH * KW;
    const int wlen = cg * taps;
    // w[(ci_global * og + oi) * taps + tap]
    const float* wcol = w + ((long)g * cg * og + oi) * taps;
    const long wstride = (long)og * taps;
    if (wsm) {
        for (int i = threadIdx.x; i < wlen; i += blockDim.x) {
            const int ci = i / taps, t = i - ci * taps;
            cd_wsh[i] = wcol[ci * wstride + t];
        }
        __syncthreads();
    }
    const long P = (long)OD * OH * OW;
    const long p = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;
    const int ow = (int)(p % OW);
    const long q = p / OW;
    const int oh = (int)(q % OH);
    const int od = (int)(q / OH);
    const long plane = (long)D * H * W;
    const float* xb = x + (b * C + (long)g * cg) * plane;
    float acc = 0.f;
    for (int ci = 0; ci < cg; ci++) {
        const float* xc = xb + (long)ci * plane;
        const float* wc = wsm ? cd_wsh + ci * taps : wcol + ci * wstride;
        for (int kd = 0; kd < KD; kd++) {
            const int nd = od + PD - kd * DD;
            if (nd < 0 || nd % SD) continue;
            const int id = nd / SD;
            if (id >= D) continue;
            for (int kh = 0; kh < KH; kh++) {
                const int nh = oh + PH - kh * DH;
                if (nh < 0 || nh % SH) continue;
                const int ih = nh / SH;
                if (ih >= H) continue;
                const float* xr = xc + ((long)id * H + ih) * W;
                const float* wr = wc + (kd * KH + kh) * KW;
                for (int kw = 0; kw < KW; kw++) {
                    const int nw = ow + PW - kw * DW;
                    if (nw < 0 || nw % SW) continue;
                    const int iw = nw / SW;
                    if (iw >= W) continue;
                    acc = fmaf(xr[iw], wr[kw], acc);
                }
            }
        }
    }
    y[(b * N + o) * P + p] = acc;
}
