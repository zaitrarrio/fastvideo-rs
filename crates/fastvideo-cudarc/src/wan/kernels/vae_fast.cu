// ==== region: Wan VAE channels-last decoder (wan/vae_fast.rs) ====
// The Wan 2.1 / 2.2 VAE decoder's glue when its activations stay bf16
// [t, h, w, c] between the implicit-GEMM convs (WO-3b-iv B2): the per-pixel
// RMS norm with gamma and SiLU, the NCDHW f32 <-> NDHWC bf16 conversions
// around the attention block, the upsamplers' gathers, Wan 2.2's DupUp3D
// shortcut and the output's unpatchify + clamp. The math is f32 on bf16
// values, rounded to bf16 at the stores (RNE, `fv_bf16_rne`); the NCDHW f32
// decoder in wan/vae.rs is the reference these kernels' host twins are
// checked against.

#define WANV_F_Y 1
#define WANV_F_BIAS 2
#define WANV_F_READ_X 4
#define WANV_F_WRITE_X 8
#define WANV_F_WRITE_P 16
#define WANV_F_SILU 32

__device__ __forceinline__ float wanv_ld(const unsigned short* p, long i) {
    return __uint_as_float(((unsigned int)p[i]) << 16);
}

__device__ __forceinline__ float wanv_r(float v) {
    return __uint_as_float((unsigned int)fv_bf16_rne(v) << 16);
}

// One warp per pixel (8 per 256-thread block), C a multiple of 4 and at most
// 1024: lane l holds channels 128k + 4l .. +3.
//   v = y (F_Y) + bias (F_BIAS) + x (F_READ_X); stored to x rounded (F_WRITE_X,
//   in place is fine; the norm then reads the rounded value, so x and p agree);
//   p = silu(v * rsqrt(mean(v^2) + eps) * gamma) (F_WRITE_P; F_SILU picks the
//   activation, as `rms_norm_channels`'s `act`).
// y, x and p point at the same [pixels, C] frames (the caller offsets them to
// the chunk's first frame).
extern "C" __global__ void wan_rms_silu_nhwc(
    const unsigned short* __restrict__ y, const float* __restrict__ bias,
    const float* __restrict__ gamma, unsigned short* x, unsigned short* __restrict__ p,
    long pixels, int C, float eps, int flags
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    long pix = (long)blockIdx.x * (long)(blockDim.x >> 5) + warp;
    if (pix >= pixels) return;
    long off = pix * (long)C;
    float v[32];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int c = (k << 7) + (lane << 2);
        if (c < C) {
            float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (flags & WANV_F_Y) {
                uint2 u = *(const uint2*)(y + off + c);
                a[0] = __uint_as_float(u.x << 16);
                a[1] = __uint_as_float(u.x & 0xFFFF0000u);
                a[2] = __uint_as_float(u.y << 16);
                a[3] = __uint_as_float(u.y & 0xFFFF0000u);
                if (flags & WANV_F_BIAS) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) a[j] += bias[c + j];
                }
            }
            if (flags & WANV_F_READ_X) {
                uint2 u = *(const uint2*)(x + off + c);
                a[0] += __uint_as_float(u.x << 16);
                a[1] += __uint_as_float(u.x & 0xFFFF0000u);
                a[2] += __uint_as_float(u.y << 16);
                a[3] += __uint_as_float(u.y & 0xFFFF0000u);
            }
            if (flags & WANV_F_WRITE_X) {
                uint2 u;
                u.x = (unsigned int)fv_bf16_rne(a[0]) | ((unsigned int)fv_bf16_rne(a[1]) << 16);
                u.y = (unsigned int)fv_bf16_rne(a[2]) | ((unsigned int)fv_bf16_rne(a[3]) << 16);
                *(uint2*)(x + off + c) = u;
#pragma unroll
                for (int j = 0; j < 4; ++j) a[j] = wanv_r(a[j]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[4 * k + j] = a[j];
                ss += a[j] * a[j];
            }
        }
    }
    if (!(flags & WANV_F_WRITE_P)) return;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    float inv = rsqrtf(ss / (float)C + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int c = (k << 7) + (lane << 2);
        if (c < C) {
            unsigned short o[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float n = v[4 * k + j] * inv * gamma[c + j];
                // The same expression as `rms_norm_channels`'s SiLU.
                if (flags & WANV_F_SILU) n = n / (1.0f + expf(-n));
                o[j] = fv_bf16_rne(n);
            }
            uint2 u;
            u.x = (unsigned int)o[0] | ((unsigned int)o[1] << 16);
            u.y = (unsigned int)o[2] | ((unsigned int)o[3] << 16);
            *(uint2*)(p + off + c) = u;
        }
    }
}

// f32 [c, t, P] (NCDHW, batch 1) -> bf16 [t, P, c]: the latent chunk into the
// first conv's ring, the attention block's result back.
extern "C" __global__ void wan_ncdhw_to_nhwc_bf16(
    const float* __restrict__ x, unsigned short* __restrict__ out, long c, long t, long P
) {
    long i = IDX();
    if (i >= c * t * P) return;
    long ch = i % c;
    long r = i / c;
    long q = r % P;
    long tt = r / P;
    out[i] = fv_bf16_rne(x[(ch * t + tt) * P + q]);
}

// bf16 [t, P, c] -> f32 [c, t, P]: the attention block's input.
extern "C" __global__ void wan_nhwc_to_ncdhw_f32(
    const unsigned short* __restrict__ x, float* __restrict__ out, long c, long t, long P
) {
    long i = IDX();
    if (i >= c * t * P) return;
    long q = i % P;
    long r = i / P;
    long tt = r % t;
    long ch = r / t;
    out[i] = wanv_ld(x, (tt * P + q) * c + ch);
}

// The upsamplers' input: nearest 2x in space and, with ft = 2, the time
// conv's channel halves to frames (`double_time`) with its bias:
//   out[to, ho, wo, ch] = in[to / ft, ho / 2, wo / 2, (to % ft) * c + ch] (+ bias)
// over in [t_in, h, w, ft * c] -> out [t_in * ft, 2h, 2w, c].
extern "C" __global__ void wan_upsample_nhwc(
    const unsigned short* __restrict__ in, const float* __restrict__ bias,
    unsigned short* __restrict__ out, long t_in, long h, long w, long c, int ft, int has_bias
) {
    long i = IDX();
    long W = 2 * w, H = 2 * h;
    if (i >= t_in * ft * H * W * c) return;
    long ch = i % c;
    long r = i / c;
    long wo = r % W;
    r /= W;
    long ho = r % H;
    long to = r / H;
    long ti = to / ft;
    long ci = (to % ft) * c + ch;
    float v = wanv_ld(in, ((ti * h + ho / 2) * w + wo / 2) * (ft * c) + ci);
    if (has_bias) v += bias[ci];
    out[i] = fv_bf16_rne(v);
}

// Wan 2.2 `DupUp3D` (vae22.rs `dup_up`) on [t, h, w, c] -> [t * ft - drop,
// h * fs, w * fs, out_c]: out[o, t*ft + a, h*fs + p, w*fs + q] = x[(o*F + (a*fs +
// p)*fs + q) / r, t, h, w] with F = ft*fs*fs, r = out_c*F / c; the first chunk
// drops the leading ft - 1 frames.
extern "C" __global__ void wan_dup_up_nhwc(
    const unsigned short* __restrict__ x, unsigned short* __restrict__ out,
    long t, long h, long w, long c, long out_c, int ft, int fs, int drop
) {
    long i = IDX();
    long W = w * fs, H = h * fs;
    long t_out = t * ft - drop;
    if (i >= t_out * H * W * out_c) return;
    long o = i % out_c;
    long r = i / out_c;
    long wo = r % W;
    r /= W;
    long ho = r % H;
    long fo = r / H + drop;
    long ti = fo / ft;
    long a = fo % ft;
    long hi = ho / fs, pp = ho % fs;
    long wi = wo / fs, qq = wo % fs;
    long F = (long)ft * fs * fs;
    long rep = out_c * F / c;
    long ci = (o * F + (a * fs + pp) * fs + qq) / rep;
    out[i] = x[((ti * h + hi) * w + wi) * c + ci];
}

// The output: conv_out's [t, h, w, co * p * p] + bias, unpatchified (vae22.rs
// `unpatchify`: channel (ch * p + pw) * p + ph at row h * p + ph, column
// w * p + pw; p = 1 is the plain Wan 2.1 output), clamped to [-1, 1], as f32
// [t, co, h * p, w * p] frames.
extern "C" __global__ void wan_out_frames_f32(
    const unsigned short* __restrict__ y, const float* __restrict__ bias,
    float* __restrict__ out, long t, long h, long w, long co, int p
) {
    long i = IDX();
    long H = h * p, W = w * p;
    if (i >= t * co * H * W) return;
    long wo = i % W;
    long r = i / W;
    long ho = r % H;
    r /= H;
    long ch = r % co;
    long f = r / co;
    long hi = ho / p, ph = ho % p;
    long wi = wo / p, pw = wo % p;
    long cy = (ch * p + pw) * p + ph;
    float v = wanv_ld(y, ((f * h + hi) * w + wi) * (co * p * p) + cy) + bias[cy];
    out[i] = fminf(1.0f, fmaxf(-1.0f, v));
}
