// WO-3b-v K3b: the implicit-GEMM conv's warpgroup kernel (ADR-0024 step 3).
// Its own module, built for the arch-specific targets only (sm_90a, sm_100a,
// sm_120a: `setmaxnreg` exists on no other), loaded by rt/conv_igemm_wg.rs
// beside the main kernels module; `rt/conv.rs` variant `tma_wg`.
//
// The TMA-fed mainloop of conv_igemm.cu (`ig_tma_body`) with the register
// budget CUTLASS's SM120 kernels use: 384 threads, a producer warpgroup at 56
// registers (one lane issues the TMA loads, the others leave) and two
// consumer warpgroups at 224, each running a whole 128 x 128 tile as 2 x 2
// warps of 64 x 64 (128 accumulators a thread; half the ldmatrix traffic per
// mma of the 64 x 32 warp tile), taking the CTA's tiles alternately over the
// persistent loop (K1) with the ordering barrier of K3a. Three 32 KB stages.
// Same bits as `tma` (each tile's k order unchanged, no atomics).
//
// Self-contained (the helpers of core.cu / conv_igemm.cu it needs, copied):
// the main module is one concatenation pinned by rt/kernel_src.rs; this file
// is compiled on its own like attn_dc.cu / attn_fp4.cu.

#if defined(__CUDA_ARCH_FEAT_SM90_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define IGWG_ENABLED 1
#else
#define IGWG_ENABLED 0
#endif

struct __align__(128) FvTensorMap {
    unsigned long long v[16];
};

#if IGWG_ENABLED
__device__ __forceinline__ unsigned short fv_bf16_rne(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        unsigned int h = u >> 16;
        if (u & 0x007FFFFFu) h |= 0x0040u;
        return (unsigned short)h;
    }
    unsigned int lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (unsigned short)(u >> 16);
}
__device__ __forceinline__ unsigned int mma_smem_u32(const void* p) {
    return (unsigned int)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void mma_ldm_x4(unsigned int addr, unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma_bf16(float* c, const unsigned int* a, const unsigned int* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma_mbar_init(unsigned int mbar, unsigned int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mbar), "r"(count) : "memory");
}
__device__ __forceinline__ void mma_mbar_expect(unsigned int mbar, unsigned int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(mbar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mma_tma_fence() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void mma_tma_2d(unsigned int smem, const FvTensorMap* tm,
                                          unsigned int mbar, int x, int y) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%3, %4}], [%2];\n"
        :: "r"(smem), "l"(tm), "r"(mbar), "r"(x), "r"(y) : "memory");
}
template <int BK>
__device__ __forceinline__ unsigned int ig_swz(int row, int chunk) {
    constexpr int ROWB = BK * 2, CHUNKS = BK / 8;
    return (unsigned int)row * ROWB + ((((unsigned int)chunk) ^ ((((unsigned int)row * ROWB) / 128u) & (CHUNKS - 1))) << 4);
}
__device__ __forceinline__ void ig_mbar_arrive(unsigned int mbar) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(mbar) : "memory");
}
__device__ __forceinline__ void ig_tma_5d(unsigned int smem, const FvTensorMap* tm, unsigned int mbar,
                                         int c0, int c1, int c2, int c3, int c4) {
    asm volatile(
        "cp.async.bulk.tensor.5d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%3, %4, %5, %6, %7}], [%2];\n"
        :: "r"(smem), "l"(tm), "r"(mbar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4) : "memory");
}
__device__ __forceinline__ void ig_tma_prefetch(const FvTensorMap* tm) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(tm) : "memory");
}
__device__ __forceinline__ bool ig_mbar_wait(unsigned int mbar, unsigned int phase) {
    for (unsigned int spins = 0; spins < (1u << 26); spins++) {
        unsigned int ok;
        asm volatile(
            "{\n"
            ".reg .pred P1;\n"
            "mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\n"
            "selp.u32 %0, 1, 0, P1;\n"
            "}\n" : "=r"(ok) : "r"(mbar), "r"(phase) : "memory");
        if (ok) return true;
    }
    return false;
}

template <int STAGES>
__device__ __forceinline__ void igwg_body(
    const FvTensorMap* tmx, const FvTensorMap* tmw, float* __restrict__ y,
    unsigned short* __restrict__ y16, int out16,
    int B, int D, int H, int W, int C, int OD, int OH, int OW, int N,
    int KD, int KH, int KW, int SD, int SH, int SW, int PD, int PH, int PW,
    int splits, int bwl2, int bhl2, unsigned char* smem_raw
) {
    constexpr int BM = 128, BN = 128, BK = 64, WM = 64, WN = 64;
    constexpr int WARPS_N = BN / WN, GW = (BM / WM) * WARPS_N, GROUPS = 2, CONSUMER_WARPS = GROUPS * GW;   // 4, 8
    constexpr int MT = WM / 16, NTL = WN / 8, KC = BK / 16;   // 4, 8, 4
    constexpr int TILE_A = BM * BK * 2, TILE_B = BN * BK * 2, STAGE_B = TILE_A + TILE_B;   // 16 KB + 16 KB
    static_assert(CONSUMER_WARPS == 8 && NTL % 2 == 0, "two warpgroups of 2 x 2 warps");

    unsigned int sbase = mma_smem_u32(smem_raw);
    sbase = (sbase + 1023u) & ~1023u;
    const unsigned int bar_full = sbase + STAGES * STAGE_B, bar_empty = bar_full + 8 * STAGES;
    const unsigned int bar_order = bar_empty + 8 * STAGES;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int BW = 1 << bwl2, BH = 1 << bhl2, BD = BM >> (bwl2 + bhl2);
    const int wtiles = (OW + BW - 1) / BW, htiles = (OH + BH - 1) / BH, dtiles = (OD + BD - 1) / BD;
    const int ntiles = (N + BN - 1) / BN;
    const int mtiles = B * dtiles * htiles * wtiles;
    const long total = (long)ntiles * mtiles * splits;
    const long M = (long)B * OD * OH * OW;
    const int taps = KD * KH * KW;
    const int cts = C / BK;
    const int nk_all = taps * cts;
    const long tile0 = blockIdx.x, tstep = gridDim.x;
    if (tile0 >= total) return;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; s++) {
            mma_mbar_init(bar_full + 8 * s, 1);
            mma_mbar_init(bar_empty + 8 * s, GW);
        }
        mma_mbar_init(bar_order, GW);
        mma_mbar_init(bar_order + 8, GW);
        mma_tma_fence();
        ig_tma_prefetch(tmx);
        ig_tma_prefetch(tmw);
    }
    __syncthreads();

    #define IGWG_TILE_DECODE(tile) \
        const int n0 = (int)((tile) % ntiles) * BN; \
        long rest_ = (tile) / ntiles; \
        int yb = (int)(rest_ % mtiles); \
        const int z = (int)(rest_ / mtiles); \
        const int wt = yb % wtiles; yb /= wtiles; \
        const int ht = yb % htiles; yb /= htiles; \
        const int dt = yb % dtiles; \
        const int b = yb / dtiles; \
        const int ow0 = wt * BW, oh0 = ht * BH, od0 = dt * BD; \
        const int kt0 = (int)((long)nk_all * z / splits), kt1 = (int)((long)nk_all * (z + 1) / splits); \
        const int nk = kt1 - kt0;

    if (warp >= CONSUMER_WARPS) {
        // ---- the producer warpgroup: 56 registers, one lane issues ----
        asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n" ::: "memory");
        if (warp != CONSUMER_WARPS || lane != 0) return;
        unsigned int g = 0;
        for (long tile = tile0; tile < total; tile += tstep) {
            IGWG_TILE_DECODE(tile)
            if (nk <= 0) continue;
            for (int kt = 0; kt < nk; kt++, g++) {
                const int s = g % STAGES, round = g / STAGES;
                if (g >= (unsigned int)STAGES && !ig_mbar_wait(bar_empty + 8 * s, (round - 1) & 1)) return;
                const int kg = kt0 + kt;
                const int tap = kg / cts, c0 = (kg - tap * cts) * BK;
                const int kd = tap / (KH * KW), rem = tap - kd * KH * KW, kh = rem / KW, kw = rem - kh * KW;
                const unsigned int sA = sbase + s * STAGE_B, sB = sA + TILE_A;
                mma_mbar_expect(bar_full + 8 * s, STAGE_B);
                ig_tma_5d(sA, tmx, bar_full + 8 * s,
                          c0, ow0 * SW - PW + kw, oh0 * SH - PH + kh, od0 * SD - PD + kd, b);
                mma_tma_2d(sB, tmw, bar_full + 8 * s, kg * BK, n0);
            }
        }
        return;
    }

    // ---- the consumer warpgroups: 224 registers ----
    asm volatile("setmaxnreg.inc.sync.aligned.u32 224;\n" ::: "memory");
    const int group = warp / GW, wl = warp % GW;
    const int wm = wl / WARPS_N, wn = wl % WARPS_N;
    float acc[MT][NTL][4];
    unsigned int af[MT][4];
    unsigned int bfr[NTL / 2][4];
    unsigned int g = 0;
    long seq = 0;
    unsigned int mine = 0;
    for (long tile = tile0; tile < total; tile += tstep) {
        IGWG_TILE_DECODE(tile)
        if (nk <= 0) continue;
        const int owner = (int)(seq & 1);
        seq++;
        if (owner != group) {
            g += nk;
            continue;
        }
        if (!(group == 0 && mine == 0)) {
            const unsigned int ph = group == 0 ? mine - 1 : mine;
            if (!ig_mbar_wait(bar_order + 8 * group, ph & 1)) return;
        }
        #pragma unroll
        for (int mt = 0; mt < MT; mt++)
            #pragma unroll
            for (int nt = 0; nt < NTL; nt++)
                #pragma unroll
                for (int e = 0; e < 4; e++) acc[mt][nt][e] = 0.0f;
        for (int kt = 0; kt < nk; kt++, g++) {
            const int s = g % STAGES, round = g / STAGES;
            if (!ig_mbar_wait(bar_full + 8 * s, round & 1)) return;
            const unsigned int sA = sbase + s * STAGE_B, sB = sA + TILE_A;
            #pragma unroll
            for (int kc = 0; kc < KC; kc++) {
                #pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    const int r = wm * WM + mt * 16 + (lane & 15);
                    const int col = kc * 16 + (lane >> 4) * 8;
                    mma_ldm_x4(sA + ig_swz<BK>(r, col >> 3), af[mt][0], af[mt][1], af[mt][2], af[mt][3]);
                }
                #pragma unroll
                for (int np = 0; np < NTL / 2; np++) {
                    const int r = wn * WN + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                    const int col = kc * 16 + ((lane >> 3) & 1) * 8;
                    mma_ldm_x4(sB + ig_swz<BK>(r, col >> 3), bfr[np][0], bfr[np][1], bfr[np][2], bfr[np][3]);
                }
                #pragma unroll
                for (int np = 0; np < NTL / 2; np++) {
                    #pragma unroll
                    for (int mt = 0; mt < MT; mt++) {
                        mma_bf16(acc[mt][2 * np], af[mt], bfr[np]);
                        mma_bf16(acc[mt][2 * np + 1], af[mt], bfr[np] + 2);
                    }
                }
            }
            __syncwarp();
            if (lane == 0) ig_mbar_arrive(bar_empty + 8 * s);
        }
        mine++;
        __syncwarp();
        if (lane == 0) ig_mbar_arrive(bar_order + 8 * (group ^ 1));

        float* yz = y + (long)z * M * N;
        const int gq = lane >> 2, t = lane & 3;
        #pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            #pragma unroll
            for (int nt = 0; nt < NTL; nt++) {
                const int n = n0 + wn * WN + nt * 8 + 2 * t;
                #pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    const int r = wm * WM + mt * 16 + gq + hh * 8;
                    const int owl = ow0 + (r & (BW - 1)), ohl = oh0 + ((r >> bwl2) & (BH - 1)), odl = od0 + (r >> (bwl2 + bhl2));
                    if (owl < OW && ohl < OH && odl < OD) {
                        const long m = (((long)b * OD + odl) * OH + ohl) * OW + owl;
                        if (out16) {
                            unsigned short* yr = y16 + m * N;
                            if (n < N) yr[n] = fv_bf16_rne(acc[mt][nt][hh * 2]);
                            if (n + 1 < N) yr[n + 1] = fv_bf16_rne(acc[mt][nt][hh * 2 + 1]);
                        } else {
                            float* yr = yz + m * N;
                            if (n < N) yr[n] = acc[mt][nt][hh * 2];
                            if (n + 1 < N) yr[n + 1] = acc[mt][nt][hh * 2 + 1];
                        }
                    }
                }
            }
        }
    }
    #undef IGWG_TILE_DECODE
}
#endif

#define IGWG_ARGS \
    const __grid_constant__ FvTensorMap tmx, const __grid_constant__ FvTensorMap tmw, \
    float* __restrict__ y, unsigned short* __restrict__ y16, int out16, \
    int B, int D, int H, int W, int C, int OD, int OH, int OW, int N, \
    int KD, int KH, int KW, int SD, int SH, int SW, int PD, int PH, int PW, int splits, int bwl2, int bhl2

// 384 threads, 96 KB dynamic (+ 1 KB alignment, 128 B of barriers), one CTA per SM.
extern "C" __global__ void __launch_bounds__(384, 1) conv_igemm_bf16_tma_wg(IGWG_ARGS) {
#if IGWG_ENABLED
    extern __shared__ __align__(1024) unsigned char igwg_smem[];
    igwg_body<3>(&tmx, &tmw, y, y16, out16, B, D, H, W, C, OD, OH, OW, N, KD, KH, KW, SD, SH, SW, PD, PH, PW, splits, bwl2, bhl2, igwg_smem);
#endif
}
