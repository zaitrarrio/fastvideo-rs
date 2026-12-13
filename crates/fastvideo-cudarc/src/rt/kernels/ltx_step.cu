// ==== region: LTX latent step in place (appended) ====
// One fused pass of an LTX sampler update over the latent buffer itself
// (`ltx25-distill-inplace`): the chain `euler_update_cond` /
// `ancestral_update_cond` runs as several allocating `lincomb` launches plus
// bf16 store round trips, replayed element for element in registers and
// written back over `x`. The arithmetic is the host reference
// (`fastvideo_models::ltx2::schedule::ltx_euler_step_ref` /
// `ltx_ancestral_step_ref` / `ltx_euler_from_x0_ref`): every product, sum
// and quotient rounded on its own (__fmul_rn / __fadd_rn / __fsub_rn /
// __fdiv_rn, so no FMA contraction), and a bf16 state rounds at exactly the
// reference's stores (velocity, x0, the Euler blend, v', the result; the
// ancestral blend only at its final store).
//
// Operands are f32 or bf16 storage per flag (the latent state is an f32
// tensor of bf16 values on the 2.5 line, but a bf16-stored velocity or
// clean latent is read as stored, with no widening copy). Conditioning is
// a segment table `[start, len, mask, clean_row]` (f32, exact for row
// counts under 2^24) over token rows of `width` elements, with the clean
// latents concatenated in segment order; a token outside every segment is
// unconditioned. `clean` must not alias `x` (a segment reads rows the
// update may already have written); `v` / `noise` may, being read at the
// element being written.
//
// mode: 0 Euler from velocity, 1 Euler from x0 (the guided tail),
// 2 ancestral terminal (store the blended x0), 3 ancestral eta <= 0
// (store the stepped mix, no second blend), 4 ancestral eta > 0 (noise
// mix, blended again, stored). Coefficients are the host's
// `ancestral_coeffs_f32` values; unused scalars are ignored.
__device__ __forceinline__ float fv_ltx_read(const void* p, long i, int bf16) {
    return bf16 ? __uint_as_float(((unsigned int)((const unsigned short*)p)[i]) << 16)
                : ((const float*)p)[i];
}
__device__ __forceinline__ void fv_ltx_write(void* p, long i, int bf16, float v) {
    if (bf16) ((unsigned short*)p)[i] = fv_bf16_rne(v);
    else ((float*)p)[i] = v;
}
__device__ __forceinline__ float fv_ltx_store(float v, int bf16_state) {
    return bf16_state
        ? __uint_as_float(((unsigned int)fv_bf16_rne(v)) << 16)
        : v;
}
// `post_process_latent` for one element: the clean latent at mask 0, else
// `mask*y + (1-mask)*clean`, each operation rounded on its own.
__device__ __forceinline__ float fv_ltx_post(float y, float mask, float clean) {
    if (mask == 0.0f) return clean;
    return __fadd_rn(__fmul_rn(mask, y),
                     __fmul_rn(__fsub_rn(1.0f, mask), clean));
}

extern "C" __global__ void ltx_latent_step_inplace(
    void* x, const void* v, const void* noise, const void* clean,
    const float* segments, long n, long width, long n_segments,
    int mode, int bf16_state, int x_bf16, int v_bf16, int noise_bf16,
    int clean_bf16, float sigma, float sigma_next,
    float c_sample, float c_denoised, float c_factor, float c_noise
) {
    long i = IDX();
    if (i >= n) return;
    long row = i / width;
    long col = i - row * width;
    // The token's conditioning segment, if any (sorted, disjoint).
    float mask = 1.0f;
    float clean_v = 0.0f;
    int conditioned = 0;
    for (long s = 0; s < n_segments; s++) {
        long start = (long)segments[4 * s];
        long len = (long)segments[4 * s + 1];
        if (row >= start && row < start + len) {
            mask = segments[4 * s + 2];
            long clean_row = (long)segments[4 * s + 3] + (row - start);
            clean_v = fv_ltx_read(clean, clean_row * width + col, clean_bf16);
            conditioned = 1;
            break;
        }
        if (row < start) break;
    }

    float xs = fv_ltx_store(fv_ltx_read(x, i, x_bf16), bf16_state);
    float out;
    if (mode == 1) {
        // Euler through a given x0 (already combined and blended).
        float x0 = fv_ltx_read(v, i, v_bf16);
        float vp = fv_ltx_store(__fdiv_rn(__fsub_rn(xs, x0), sigma), bf16_state);
        out = fv_ltx_store(
            __fadd_rn(xs, __fmul_rn(vp, __fsub_rn(sigma_next, sigma))), bf16_state);
    } else if (mode == 0 && !bf16_state && !conditioned) {
        // The f32 lines skip the x0 round trip when nothing blends.
        float vv = fv_ltx_read(v, i, v_bf16);
        out = __fadd_rn(xs, __fmul_rn(vv, __fsub_rn(sigma_next, sigma)));
    } else {
        float vv = fv_ltx_store(fv_ltx_read(v, i, v_bf16), bf16_state);
        float coeff = conditioned ? __fmul_rn(mask, sigma) : sigma;
        float x0 = fv_ltx_store(__fsub_rn(xs, __fmul_rn(coeff, vv)), bf16_state);
        if (conditioned) x0 = fv_ltx_post(x0, mask, clean_v);
        if (mode == 0) {
            // Euler stores the blend before turning it back into a velocity.
            x0 = fv_ltx_store(x0, bf16_state);
            float vp = fv_ltx_store(__fdiv_rn(__fsub_rn(xs, x0), sigma), bf16_state);
            out = fv_ltx_store(
                __fadd_rn(xs, __fmul_rn(vp, __fsub_rn(sigma_next, sigma))), bf16_state);
        } else if (mode == 2) {
            out = fv_ltx_store(x0, bf16_state);
        } else {
            float stepped = __fadd_rn(__fmul_rn(c_sample, xs),
                                      __fmul_rn(c_denoised, x0));
            if (mode == 3) {
                out = fv_ltx_store(stepped, bf16_state);
            } else {
                float eps = fv_ltx_store(fv_ltx_read(noise, i, noise_bf16), bf16_state);
                float mixed = __fadd_rn(__fmul_rn(c_factor, stepped),
                                        __fmul_rn(eps, c_noise));
                if (conditioned) mixed = fv_ltx_post(mixed, mask, clean_v);
                out = fv_ltx_store(mixed, bf16_state);
            }
        }
    }
    fv_ltx_write(x, i, x_bf16, out);
}
