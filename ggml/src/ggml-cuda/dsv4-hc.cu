#include "common.cuh"
#include "dsv4-hc.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter,
        float * post_dst,
        int64_t sp0,
        int64_t sp1,
        float post_scale,
        float post_bias) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    if (post_dst != nullptr) {
        const float scale_post = scale[1 * ss0];
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const float v = mixes[(DSV4_HC + idst) * sm0 + it * sm1] * scale_post + base[(DSV4_HC + idst) * sb0];
            post_dst[idst * sp0 + it * sp1] = post_scale * (1.0f / (1.0f + expf(-v))) + post_bias;
        }
    }

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

template <bool gated>
static __global__ void dsv4_hc_pre_f32(
        const float * x,
        const float * weights,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        } else {
            wv = weights[ih*sw0 + it*sw1];
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = scale * sum;
}

template <bool gated>
static __global__ void dsv4_hc_pre_q8_1_f32(
        const float * __restrict__ x,
        const float * __restrict__ weights,
        float * __restrict__       dst,
        block_q8_1 * __restrict__  q8_dst,
        int64_t n_embd,
        int64_t n_embd_padded,
        int64_t hc,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        float   scale) {
    const int64_t it  = blockIdx.y;
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n_embd_padded) {
        return;
    }
    const int lane = threadIdx.x & (QK8_1 - 1);
    float v = 0.0f;
    if (col < n_embd) {
        float sum = 0.0f;
        for (int64_t ih = 0; ih < hc; ++ih) {
            const float xv = x[col + ih * sx1 + it * sx2];
            float wv;
            if constexpr (gated) {
                wv = 1.0f / (1.0f + expf(-weights[col * sw0 + ih * sw1 + it * sw2]));
            } else {
                wv = weights[ih * sw0 + it * sw1];
            }
            sum += xv * wv;
        }
        v = scale * sum;
        dst[col + it * n_embd] = v;
    }
    const float amax = warp_reduce_max<QK8_1>(fabsf(v));
    const float d = amax / 127.0f;
    const int q = (amax > 0.0f) ? (int) lrintf(v / d) : 0;
    const float qsum = warp_reduce_sum<QK8_1>((float) q) * d;
    block_q8_1 * bq = q8_dst + (size_t) it * (size_t) (n_embd_padded / QK8_1) + (size_t) (col / QK8_1);
    bq->qs[lane] = (int8_t) q;
    if (lane == 0) {
        bq->ds = make_half2(__float2half(d), __float2half(qsum));
    }
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = post[idst*sp0 + it*sp1];
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = x[i0*sx0 + it*sx1] * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
        }
    } else {
        sum += residual[i0*sr0 + idst*sr1 + it*sr2];
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * post_dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    float * post_ptr = post_dst ? (float *) post_dst->data : nullptr;
    const int64_t sp0 = post_dst ? (int64_t) (post_dst->nb[0] / sizeof(float)) : 0;
    const int64_t sp1 = post_dst ? (int64_t) (post_dst->nb[1] / sizeof(float)) : 0;
    const float post_scale = post_dst ? ggml_get_op_params_f32(post_dst, 0) : 0.0f;
    const float post_bias  = post_dst ? ggml_get_op_params_f32(post_dst, 1) : 0.0f;

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter,
            post_ptr, sp0, sp1, post_scale, post_bias);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    if (WARP_SIZE == QK8_1 && n_tokens <= 8 &&
        nbx0 == sizeof(float) && nbd0 == sizeof(float) && nbd1 == (size_t) n_embd * sizeof(float) &&
        ggml_is_contiguous(dst) && n_embd >= QK8_1 && (n_embd % QK8_1 == 0)) {
        const int64_t n_embd_padded = GGML_PAD(n_embd, MATRIX_ROW_PADDING);
        const size_t q8_nbytes = (size_t) n_tokens * (size_t) (n_embd_padded / QK8_1) * sizeof(block_q8_1);
        const int q8_slot = ctx.pick_q8_1_cache_slot(dst->data);
        block_q8_1 * q8_1_d = (block_q8_1 *) ctx.ensure_q8_1_cache_buf(q8_nbytes, ctx.stream(), q8_slot);
        if (q8_1_d != nullptr) {
            constexpr int bs = 256;
            const dim3 grid((unsigned int) ((n_embd_padded + bs - 1) / bs), (unsigned int) n_tokens, 1);
            const ggml_cuda_kernel_launch_params lp(grid, dim3(bs, 1, 1), 0, ctx.stream());
            auto kq = gated ? dsv4_hc_pre_q8_1_f32<true> : dsv4_hc_pre_q8_1_f32<false>;
            ggml_cuda_kernel_launch(kq, lp,
                    (const float *) x->data, (const float *) weights->data, (float *) dst->data, q8_1_d,
                    n_embd, n_embd_padded, hc,
                    nbx1 / sizeof(float), nbx2 / sizeof(float),
                    nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
                    scale);
            auto & cache = ctx.q8_1_cache[ctx.curr_stream_no][q8_slot];
            cache.src_data        = dst->data;
            cache.src_nbytes      = ggml_nbytes(dst);
            cache.src_type        = dst->type;
            cache.ne10            = dst->ne[0];
            cache.ne11            = dst->ne[1];
            cache.ne12            = dst->ne[2];
            cache.ne13            = dst->ne[3];
            cache.s11             = dst->nb[1] / sizeof(float);
            cache.s12             = dst->nb[2] / sizeof(float);
            cache.s13             = dst->nb[3] / sizeof(float);
            cache.ne10_padded     = n_embd_padded;
            cache.flat_ne         = (n_embd == n_embd_padded) ? (n_embd * n_tokens) : 0;
            cache.valid           = true;
            cache.populated_in_op = true;
            ctx.q8_1_cache_mru[ctx.curr_stream_no] = q8_slot;
            return;
        }
    }

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = gated ? dsv4_hc_pre_f32<true> : dsv4_hc_pre_f32<false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
            nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float),
            scale);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post_f32<true,  true> : dsv4_hc_post_f32<true,  false>)
                       : (gated ? dsv4_hc_post_f32<false, true> : dsv4_hc_post_f32<false, false>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            gate_in, gate_out);
}

template <bool has_comb, bool gated, bool has_mul, bool emit_q8_1>
static __global__ void dsv4_hc_post_rms_norm_per_stream_f32(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const float * __restrict__ comb,
        const float * __restrict__ mul_w,
        float * __restrict__       dst_post,
        float * __restrict__       dst_norm,
        block_q8_1 * __restrict__  q8_dst,
        int64_t n_embd,
        int64_t hc,
        int64_t sx0, int64_t sx1,
        int64_t sr0, int64_t sr1, int64_t sr2,
        int64_t sp0, int64_t sp1,
        int64_t sc0, int64_t sc1, int64_t sc2,
        int64_t sd0, int64_t sd1, int64_t sd2,
        int64_t sn1, int64_t sn2,
        int64_t mul_ne0, int64_t mul_ne1, int64_t mul_ne2,
        int64_t smw1, int64_t smw2,
        float gate_scale_in,
        float gate_scale_out,
        float eps) {
    constexpr int BLOCK = 256;
    constexpr int MAX_REG = 16;
    const int64_t idst = blockIdx.x;
    const int64_t it   = blockIdx.y;
    const int     tid  = threadIdx.x;

    float p = post[idst * sp0 + it * sp1];
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float vals[MAX_REG];
    float sq = 0.0f;
    int k = 0;
    for (int64_t i0 = tid; i0 < n_embd; i0 += BLOCK, ++k) {
        float sum = x[i0 * sx0 + it * sx1] * p;
        if constexpr (has_comb) {
            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                sum += residual[i0 * sr0 + isrc * sr1 + it * sr2] * comb[idst * sc0 + isrc * sc1 + it * sc2];
            }
        } else {
            sum += residual[i0 * sr0 + idst * sr1 + it * sr2];
        }
        dst_post[i0 * sd0 + idst * sd1 + it * sd2] = sum;
        if (k < MAX_REG) {
            vals[k] = sum;
        }
        sq += sum * sum;
    }

    sq = warp_reduce_sum<WARP_SIZE>(sq);
    __shared__ float s_sq[BLOCK / WARP_SIZE];
    if ((tid & (WARP_SIZE - 1)) == 0) {
        s_sq[tid / WARP_SIZE] = sq;
    }
    __syncthreads();
    float total_sq = 0.0f;
#pragma unroll
    for (int w = 0; w < BLOCK / WARP_SIZE; ++w) {
        total_sq += s_sq[w];
    }
    const float inv_rms = rsqrtf(total_sq / (float) n_embd + eps);

    k = 0;
    for (int64_t i0 = tid; i0 < n_embd; i0 += BLOCK, ++k) {
        const float v = (k < MAX_REG) ? vals[k] : dst_post[i0 * sd0 + idst * sd1 + it * sd2];
        float nv = v * inv_rms;
        if constexpr (has_mul) {
            nv *= mul_w[(i0 % mul_ne0) + (idst % mul_ne1) * smw1 + (it % mul_ne2) * smw2];
        }
        dst_norm[i0 + idst * sn1 + it * sn2] = nv;
        if constexpr (emit_q8_1) {
            const int lane = tid & (QK8_1 - 1);
            const float amax = warp_reduce_max<QK8_1>(fabsf(nv));
            const float d = amax / 127.0f;
            const int q = (amax > 0.0f) ? (int) lrintf(nv / d) : 0;
            const float qsum = warp_reduce_sum<QK8_1>((float) q) * d;
            block_q8_1 * bq = q8_dst + (size_t) (it * hc + idst) * (size_t) (n_embd / QK8_1) + (size_t) (i0 / QK8_1);
            bq->qs[lane] = (int8_t) q;
            if (lane == 0) {
                bq->ds = make_half2(__float2half(d), __float2half(qsum));
            }
        }
    }
}

template <bool has_comb, bool gated, bool has_mul, bool emit_q8_1>
static __global__ void dsv4_hc_post_rms_norm_flat_f32(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const float * __restrict__ comb,
        const float * __restrict__ mul_w,
        float * __restrict__       dst_post,
        float * __restrict__       dst_norm,
        block_q8_1 * __restrict__  q8_dst,
        int64_t n_embd,
        int64_t hc,
        int64_t sx0, int64_t sx1,
        int64_t sr0, int64_t sr1, int64_t sr2,
        int64_t sp0, int64_t sp1,
        int64_t sc0, int64_t sc1, int64_t sc2,
        int64_t sd0, int64_t sd1, int64_t sd2,
        int64_t mul_ne0, int64_t mul_ne1, int64_t smw1,
        float gate_scale_in,
        float gate_scale_out,
        float eps) {
    constexpr int BLOCK = 1024;
    constexpr int MAX_REG = 16;
    const int64_t it     = blockIdx.x;
    const int     tid    = threadIdx.x;
    const int64_t hc_dim = hc * n_embd;

    float vals[MAX_REG];
    float sq = 0.0f;
    int k = 0;
    for (int64_t idx = tid; idx < hc_dim; idx += BLOCK, ++k) {
        const int64_t idst = idx / n_embd;
        const int64_t i0   = idx - idst * n_embd;
        float p = post[idst * sp0 + it * sp1];
        if constexpr (gated) {
            p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
        }
        float sum = x[i0 * sx0 + it * sx1] * p;
        if constexpr (has_comb) {
            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                sum += residual[i0 * sr0 + isrc * sr1 + it * sr2] * comb[idst * sc0 + isrc * sc1 + it * sc2];
            }
        } else {
            sum += residual[i0 * sr0 + idst * sr1 + it * sr2];
        }
        dst_post[i0 * sd0 + idst * sd1 + it * sd2] = sum;
        if (k < MAX_REG) {
            vals[k] = sum;
        }
        sq += sum * sum;
    }

    sq = warp_reduce_sum<WARP_SIZE>(sq);
    __shared__ float s_sq[BLOCK / WARP_SIZE];
    if ((tid & (WARP_SIZE - 1)) == 0) {
        s_sq[tid / WARP_SIZE] = sq;
    }
    __syncthreads();
    float total_sq = 0.0f;
#pragma unroll
    for (int w = 0; w < BLOCK / WARP_SIZE; ++w) {
        total_sq += s_sq[w];
    }
    const float inv_rms = rsqrtf(total_sq / (float) hc_dim + eps);

    k = 0;
    for (int64_t idx = tid; idx < hc_dim; idx += BLOCK, ++k) {
        const int64_t idst = idx / n_embd;
        const int64_t i0   = idx - idst * n_embd;
        const float v = (k < MAX_REG) ? vals[k] : dst_post[i0 * sd0 + idst * sd1 + it * sd2];
        float nv = v * inv_rms;
        if constexpr (has_mul) {
            nv *= mul_w[(idx % mul_ne0) + (it % mul_ne1) * smw1];
        }
        dst_norm[idx + it * hc_dim] = nv;
        if constexpr (emit_q8_1) {
            const int lane = tid & (QK8_1 - 1);
            const float amax = warp_reduce_max<QK8_1>(fabsf(nv));
            const float d = amax / 127.0f;
            const int q = (amax > 0.0f) ? (int) lrintf(nv / d) : 0;
            const float qsum = warp_reduce_sum<QK8_1>((float) q) * d;
            block_q8_1 * bq = q8_dst + (size_t) it * (size_t) (hc_dim / QK8_1) + (size_t) (idx / QK8_1);
            bq->qs[lane] = (int8_t) q;
            if (lane == 0) {
                bq->ds = make_half2(__float2half(d), __float2half(qsum));
            }
        }
    }
}

static __device__ __forceinline__ void dsv4_store_q8_1_f4(block_q8_1 * __restrict__ q8_row, int64_t i04, float4 v) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = warp_reduce_max<8>(amax);
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q0 = (int) lrintf(v.x * inv_d);
    const int q1 = (int) lrintf(v.y * inv_d);
    const int q2 = (int) lrintf(v.z * inv_d);
    const int q3 = (int) lrintf(v.w * inv_d);
    const int qsum = warp_reduce_sum<8>(q0 + q1 + q2 + q3);
    block_q8_1 * bq = q8_row + (i04 >> 3);
    const int sub = (int) (i04 & 7);
    const int packed = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
    ((int *) bq->qs)[sub] = packed;
    if (sub == 0) {
        bq->ds = make_half2(__float2half(d), __float2half(d * (float) qsum));
    }
}

static __device__ __forceinline__ float dsv4_hc_barrier_sum(
        float sq, int n_splits, int tid, ggml_backend_cuda_context::dsv4_hc_sync_slot * slot) {
    sq = warp_reduce_sum<32>(sq);
    if (n_splits == 1) {
        return sq;
    }
    float total_sq = 0.0f;
    if (tid == 0) {
        atomicAdd(&slot->sq, sq);
        __threadfence();
        atomicAdd(&slot->arrive, 1u);
        while (atomicAdd(&slot->arrive, 0u) < (uint32_t) n_splits) {}
        total_sq = atomicAdd(&slot->sq, 0.0f);
    }
#ifdef GGML_USE_HIP
    total_sq = __shfl_sync(0xffffffffffffffffULL, total_sq, 0);
#else
    total_sq = __shfl_sync(0xffffffffu, total_sq, 0);
#endif
    if (tid == 0) {
        if (atomicAdd(&slot->depart, 1u) == (uint32_t) (n_splits - 1)) {
            atomicExch((uint32_t *) &slot->sq, 0u);
            __threadfence();
            atomicExch(&slot->arrive, 0u);
            atomicExch(&slot->depart, 0u);
        }
    }
    return total_sq;
}

template <bool has_comb, bool gated, bool has_mul, bool emit_q8_1>
static __global__ void dsv4_hc_post_rms_norm_flat_split_f32(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const float * __restrict__ comb,
        const float * __restrict__ mul_w,
        float * __restrict__       dst_post,
        float * __restrict__       dst_norm,
        block_q8_1 * __restrict__  q8_dst,
        ggml_backend_cuda_context::dsv4_hc_sync_slot * sync_buf,
        int64_t n_embd,
        int     n_splits,
        int64_t sx1,
        int64_t sr1, int64_t sr2,
        int64_t sp0, int64_t sp1,
        int64_t sc0, int64_t sc1, int64_t sc2,
        int64_t sd1, int64_t sd2,
        int64_t mul_ne0, int64_t mul_ne1, int64_t smw1,
        float gate_scale_in, float gate_scale_out,
        float eps) {
    constexpr int MAX_ITERS = 4; // 4 * 32 * 4 = 512 floats/block (at n_splits=32 covers n_embd=16384!)
    const int     sk     = blockIdx.x;
    const int64_t it     = blockIdx.y;
    const int     tid    = threadIdx.x; // 0..31 (1 wave32/block)
    const int64_t n_q8   = n_embd / QK8_1;
    const int64_t start4 = ((sk * n_q8) / n_splits) * 8;
    const int64_t end4   = (((sk + 1) * n_q8) / n_splits) * 8;
    const int64_t n_embd4 = n_embd >> 2;
    const int64_t hc_dim  = DSV4_HC * n_embd;

    float p_reg[DSV4_HC];
#pragma unroll
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float p = post[idst * sp0 + it * sp1];
        if constexpr (gated) {
            p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
        }
        p_reg[idst] = p;
    }
    float c_reg[DSV4_HC][DSV4_HC];
    if constexpr (has_comb) {
#pragma unroll
        for (int idst = 0; idst < DSV4_HC; ++idst) {
#pragma unroll
            for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                c_reg[idst][isrc] = comb[idst * sc0 + isrc * sc1 + it * sc2];
            }
        }
    }

    const float4 * x4  = (const float4 *) (x + it * sx1);
    const float4 * r4_0 = (const float4 *) (residual + 0 * sr1 + it * sr2);
    const float4 * r4_1 = (const float4 *) (residual + 1 * sr1 + it * sr2);
    const float4 * r4_2 = (const float4 *) (residual + 2 * sr1 + it * sr2);
    const float4 * r4_3 = (const float4 *) (residual + 3 * sr1 + it * sr2);
    float4 * dp4_0 = (float4 *) (dst_post + 0 * sd1 + it * sd2);
    float4 * dp4_1 = (float4 *) (dst_post + 1 * sd1 + it * sd2);
    float4 * dp4_2 = (float4 *) (dst_post + 2 * sd1 + it * sd2);
    float4 * dp4_3 = (float4 *) (dst_post + 3 * sd1 + it * sd2);

    float4 vals[MAX_ITERS][DSV4_HC];
    float sq = 0.0f;
    int iter = 0;
    for (int64_t i04 = start4 + tid; i04 < end4; i04 += 32, ++iter) {
        const float4 xv = x4[i04];
        const float4 r0 = r4_0[i04];
        const float4 r1 = r4_1[i04];
        const float4 r2 = r4_2[i04];
        const float4 r3 = r4_3[i04];
        float4 o[DSV4_HC];
#pragma unroll
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const float p = p_reg[idst];
            if constexpr (has_comb) {
                const float c0 = c_reg[idst][0], c1 = c_reg[idst][1], c2 = c_reg[idst][2], c3 = c_reg[idst][3];
                o[idst].x = xv.x * p + r0.x * c0 + r1.x * c1 + r2.x * c2 + r3.x * c3;
                o[idst].y = xv.y * p + r0.y * c0 + r1.y * c1 + r2.y * c2 + r3.y * c3;
                o[idst].z = xv.z * p + r0.z * c0 + r1.z * c1 + r2.z * c2 + r3.z * c3;
                o[idst].w = xv.w * p + r0.w * c0 + r1.w * c1 + r2.w * c2 + r3.w * c3;
            } else {
                const float4 rs = (idst == 0) ? r0 : (idst == 1) ? r1 : (idst == 2) ? r2 : r3;
                o[idst].x = xv.x * p + rs.x;
                o[idst].y = xv.y * p + rs.y;
                o[idst].z = xv.z * p + rs.z;
                o[idst].w = xv.w * p + rs.w;
            }
            sq += o[idst].x * o[idst].x + o[idst].y * o[idst].y + o[idst].z * o[idst].z + o[idst].w * o[idst].w;
            if (iter < MAX_ITERS) {
                vals[iter][idst] = o[idst];
            }
        }
        dp4_0[i04] = o[0];
        dp4_1[i04] = o[1];
        dp4_2[i04] = o[2];
        dp4_3[i04] = o[3];
    }

    const float total_sq = dsv4_hc_barrier_sum(sq, n_splits, tid, sync_buf + it);
    const float inv_rms  = rsqrtf(total_sq / (float) hc_dim + eps);

    float4 * dn4_base = (float4 *) (dst_norm + it * hc_dim);
    block_q8_1 * q8_base = emit_q8_1 ? (q8_dst + (size_t) it * (size_t) (DSV4_HC * n_q8)) : nullptr;

    iter = 0;
    for (int64_t i04 = start4 + tid; i04 < end4; i04 += 32, ++iter) {
#pragma unroll
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            float4 v = (iter < MAX_ITERS) ? vals[iter][idst]
                : ((idst == 0) ? dp4_0[i04] : (idst == 1) ? dp4_1[i04] : (idst == 2) ? dp4_2[i04] : dp4_3[i04]);
            v.x *= inv_rms; v.y *= inv_rms; v.z *= inv_rms; v.w *= inv_rms;
            if constexpr (has_mul) {
                const int64_t idx0 = idst * n_embd + (i04 << 2);
                const int64_t row_off = (it % mul_ne1) * smw1;
                v.x *= mul_w[((idx0 + 0) % mul_ne0) + row_off];
                v.y *= mul_w[((idx0 + 1) % mul_ne0) + row_off];
                v.z *= mul_w[((idx0 + 2) % mul_ne0) + row_off];
                v.w *= mul_w[((idx0 + 3) % mul_ne0) + row_off];
            }
            dn4_base[idst * n_embd4 + i04] = v;
            if constexpr (emit_q8_1) {
                dsv4_store_q8_1_f4(q8_base + idst * n_q8, i04, v);
            }
        }
    }
}

void ggml_cuda_op_dsv4_hc_post_rms_norm(ggml_backend_cuda_context & ctx,
        ggml_tensor * post_dst,
        ggml_tensor * rms_norm_node,
        ggml_tensor * mul_node,
        const ggml_tensor * gate_scale_in,
        const ggml_tensor * gate_scale_out,
        bool flat_norm) {
    const ggml_tensor * x        = post_dst->src[0];
    const ggml_tensor * residual = post_dst->src[1];
    const ggml_tensor * comb     = post_dst->src[3];

    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated ? gate_scale_in->src[0] : post_dst->src[2];

    const float gate_in  = (gated && gate_scale_in->op == GGML_OP_SCALE) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    float eps = 0.0f;
    memcpy(&eps, rms_norm_node->op_params, sizeof(float));

    ggml_tensor * norm_dst = mul_node ? mul_node : rms_norm_node;
    const ggml_tensor * mul_w = nullptr;
    if (mul_node) {
        mul_w = (mul_node->src[0] == rms_norm_node) ? mul_node->src[1] : mul_node->src[0];
    }

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];
    const int64_t hc_dim   = hc * n_embd;

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, post_dst, nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const bool can_q8_1 = (WARP_SIZE == QK8_1) && n_tokens <= 8 &&
        ggml_is_contiguous(norm_dst) &&
        (flat_norm ? (hc_dim % MATRIX_ROW_PADDING == 0) : (n_embd % MATRIX_ROW_PADDING == 0));

    block_q8_1 * q8_1_d = nullptr;
    int q8_slot = -1;
    if (can_q8_1) {
        const size_t q8_nbytes = (size_t) n_tokens * (size_t) (hc_dim / QK8_1) * sizeof(block_q8_1);
        q8_slot = ctx.pick_q8_1_cache_slot(norm_dst->data);
        q8_1_d  = (block_q8_1 *) ctx.ensure_q8_1_cache_buf(q8_nbytes, ctx.stream(), q8_slot);
    }
    const bool emit_q8 = (q8_1_d != nullptr);

    const int64_t mul_ne0 = mul_w ? mul_w->ne[0] : 1;
    const int64_t mul_ne1 = mul_w ? mul_w->ne[1] : 1;
    const int64_t mul_ne2 = mul_w ? mul_w->ne[2] : 1;
    const int64_t smw1    = mul_w ? (mul_w->nb[1] / sizeof(float)) : 0;
    const int64_t smw2    = mul_w ? (mul_w->nb[2] / sizeof(float)) : 0;

    const bool use_split = flat_norm && hc == DSV4_HC && n_tokens <= 8 &&
        WARP_SIZE == QK8_1 && (n_embd % QK8_1) == 0 &&
        nbx0 == sizeof(float) && nbr0 == sizeof(float) && nbd0 == sizeof(float) &&
        (nbx1 % 16) == 0 && (nbr1 % 16) == 0 && (nbr2 % 16) == 0 && (nbd1 % 16) == 0 && (nbd2 % 16) == 0;
    ggml_backend_cuda_context::dsv4_hc_sync_slot * sync_buf = use_split ? ctx.ensure_dsv4_hc_sync(ctx.stream()) : nullptr;
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int n_splits = (sync_buf != nullptr)
        ? std::min({ 64, (int) (n_embd / QK8_1), std::max(1, nsm / (int) n_tokens) })
        : 0;

    auto dispatch = [&](auto has_comb_t, auto gated_t, auto has_mul_t, auto emit_q8_t) {
        constexpr bool HC = decltype(has_comb_t)::value;
        constexpr bool GT = decltype(gated_t)::value;
        constexpr bool HM = decltype(has_mul_t)::value;
        constexpr bool EQ = decltype(emit_q8_t)::value;
        if (n_splits > 0) {
            const dim3 grid((unsigned int) n_splits, (unsigned int) n_tokens, 1);
            const dim3 block(32, 1, 1);
            const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
            ggml_cuda_kernel_launch(dsv4_hc_post_rms_norm_flat_split_f32<HC, GT, HM, EQ>, lp,
                    (const float *) x->data, (const float *) residual->data,
                    (const float *) post->data, comb ? (const float *) comb->data : nullptr,
                    mul_w ? (const float *) mul_w->data : nullptr,
                    (float *) post_dst->data, (float *) norm_dst->data, q8_1_d,
                    sync_buf, n_embd, n_splits,
                    nbx1 / sizeof(float),
                    nbr1 / sizeof(float), nbr2 / sizeof(float),
                    nbp0 / sizeof(float), nbp1 / sizeof(float),
                    nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
                    nbd1 / sizeof(float), nbd2 / sizeof(float),
                    mul_ne0, mul_ne1, smw1,
                    gate_in, gate_out, eps);
        } else if (flat_norm) {
            const dim3 grid((unsigned int) n_tokens, 1, 1);
            const dim3 block(1024, 1, 1);
            const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
            ggml_cuda_kernel_launch(dsv4_hc_post_rms_norm_flat_f32<HC, GT, HM, EQ>, lp,
                    (const float *) x->data, (const float *) residual->data,
                    (const float *) post->data, comb ? (const float *) comb->data : nullptr,
                    mul_w ? (const float *) mul_w->data : nullptr,
                    (float *) post_dst->data, (float *) norm_dst->data, q8_1_d,
                    n_embd, hc,
                    nbx0 / sizeof(float), nbx1 / sizeof(float),
                    nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
                    nbp0 / sizeof(float), nbp1 / sizeof(float),
                    nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
                    nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
                    mul_ne0, mul_ne1, smw1,
                    gate_in, gate_out, eps);
        } else {
            const dim3 grid((unsigned int) hc, (unsigned int) n_tokens, 1);
            const dim3 block(256, 1, 1);
            const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
            ggml_cuda_kernel_launch(dsv4_hc_post_rms_norm_per_stream_f32<HC, GT, HM, EQ>, lp,
                    (const float *) x->data, (const float *) residual->data,
                    (const float *) post->data, comb ? (const float *) comb->data : nullptr,
                    mul_w ? (const float *) mul_w->data : nullptr,
                    (float *) post_dst->data, (float *) norm_dst->data, q8_1_d,
                    n_embd, hc,
                    nbx0 / sizeof(float), nbx1 / sizeof(float),
                    nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
                    nbp0 / sizeof(float), nbp1 / sizeof(float),
                    nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
                    nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
                    norm_dst->nb[1] / sizeof(float), norm_dst->nb[2] / sizeof(float),
                    mul_ne0, mul_ne1, mul_ne2, smw1, smw2,
                    gate_in, gate_out, eps);
        }
    };

    const int mask = (comb != nullptr ? 8 : 0) | (gated ? 4 : 0) | (mul_w != nullptr ? 2 : 0) | (emit_q8 ? 1 : 0);
    switch (mask) {
        case  0: dispatch(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{}); break;
        case  1: dispatch(std::false_type{}, std::false_type{}, std::false_type{}, std::true_type{});  break;
        case  2: dispatch(std::false_type{}, std::false_type{}, std::true_type{},  std::false_type{}); break;
        case  3: dispatch(std::false_type{}, std::false_type{}, std::true_type{},  std::true_type{});  break;
        case  4: dispatch(std::false_type{}, std::true_type{},  std::false_type{}, std::false_type{}); break;
        case  5: dispatch(std::false_type{}, std::true_type{},  std::false_type{}, std::true_type{});  break;
        case  6: dispatch(std::false_type{}, std::true_type{},  std::true_type{},  std::false_type{}); break;
        case  7: dispatch(std::false_type{}, std::true_type{},  std::true_type{},  std::true_type{});  break;
        case  8: dispatch(std::true_type{},  std::false_type{}, std::false_type{}, std::false_type{}); break;
        case  9: dispatch(std::true_type{},  std::false_type{}, std::false_type{}, std::true_type{});  break;
        case 10: dispatch(std::true_type{},  std::false_type{}, std::true_type{},  std::false_type{}); break;
        case 11: dispatch(std::true_type{},  std::false_type{}, std::true_type{},  std::true_type{});  break;
        case 12: dispatch(std::true_type{},  std::true_type{},  std::false_type{}, std::false_type{}); break;
        case 13: dispatch(std::true_type{},  std::true_type{},  std::false_type{}, std::true_type{});  break;
        case 14: dispatch(std::true_type{},  std::true_type{},  std::true_type{},  std::false_type{}); break;
        case 15: dispatch(std::true_type{},  std::true_type{},  std::true_type{},  std::true_type{});  break;
    }

    if (emit_q8) {
        auto & cache = ctx.q8_1_cache[ctx.curr_stream_no][q8_slot];
        cache.src_data        = norm_dst->data;
        cache.src_nbytes      = ggml_nbytes(norm_dst);
        cache.src_type        = norm_dst->type;
        cache.ne10            = norm_dst->ne[0];
        cache.ne11            = norm_dst->ne[1];
        cache.ne12            = norm_dst->ne[2];
        cache.ne13            = norm_dst->ne[3];
        cache.s11             = norm_dst->nb[1] / sizeof(float);
        cache.s12             = norm_dst->nb[2] / sizeof(float);
        cache.s13             = norm_dst->nb[3] / sizeof(float);
        cache.ne10_padded     = norm_dst->ne[0];
        cache.flat_ne         = hc_dim * n_tokens;
        cache.valid           = true;
        cache.populated_in_op = true;
        ctx.q8_1_cache_mru[ctx.curr_stream_no] = q8_slot;
    }
}

template <bool has_comb, bool gated, bool has_mul, bool emit_q8_1>
static __global__ void dsv4_ffn_mega_epilogue_f32(
        const float * __restrict__ experts,
        const float * __restrict__ weights,
        const float * __restrict__ shexp,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const float * __restrict__ comb,
        const float * __restrict__ mul_w,
        float * __restrict__       dst_post,
        float * __restrict__       dst_norm,
        block_q8_1 * __restrict__  q8_dst,
        int64_t n_embd,
        int32_t n_exp_used,
        int64_t se1, int64_t se2,
        int64_t sw1, int64_t sw2,
        int64_t sr0, int64_t sr1, int64_t sr2,
        int64_t sp0, int64_t sp1,
        int64_t sc0, int64_t sc1, int64_t sc2,
        int64_t sd0, int64_t sd1, int64_t sd2,
        int64_t mul_ne0, int64_t mul_ne1, int64_t smw1,
        float gate_scale_in, float gate_scale_out,
        float eps) {
    constexpr int BLOCK = 1024;
    constexpr int MAX_ITERS = 6; // 6 * 1024 = 6144 (covers n_embd = 4096 in 4 iters -> 16 regs)
    const int64_t it     = blockIdx.x;
    const int     tid    = threadIdx.x;
    const int64_t hc_dim = DSV4_HC * n_embd;

    float w_reg[16];
    for (int e = 0; e < n_exp_used; ++e) {
        w_reg[e] = weights[e * sw1 + it * sw2];
    }
    float p_reg[DSV4_HC];
#pragma unroll
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float p = post[idst * sp0 + it * sp1];
        if constexpr (gated) {
            p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
        }
        p_reg[idst] = p;
    }
    float c_reg[DSV4_HC][DSV4_HC];
    if constexpr (has_comb) {
#pragma unroll
        for (int idst = 0; idst < DSV4_HC; ++idst) {
#pragma unroll
            for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                c_reg[idst][isrc] = comb[idst * sc0 + isrc * sc1 + it * sc2];
            }
        }
    }

    float vals[MAX_ITERS][DSV4_HC];
    float sq = 0.0f;
    int iter = 0;
    for (int64_t i0 = tid; i0 < n_embd; i0 += BLOCK, ++iter) {
        float xval = shexp[i0 + it * n_embd];
        for (int e = 0; e < n_exp_used; ++e) {
            xval += experts[i0 + e * se1 + it * se2] * w_reg[e];
        }
        float r_reg[DSV4_HC];
#pragma unroll
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            r_reg[isrc] = residual[i0 * sr0 + isrc * sr1 + it * sr2];
        }
#pragma unroll
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            float sum = xval * p_reg[idst];
            if constexpr (has_comb) {
#pragma unroll
                for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                    sum += r_reg[isrc] * c_reg[idst][isrc];
                }
            } else {
                sum += r_reg[idst];
            }
            dst_post[i0 * sd0 + idst * sd1 + it * sd2] = sum;
            if (iter < MAX_ITERS) {
                vals[iter][idst] = sum;
            }
            sq += sum * sum;
        }
    }

    sq = warp_reduce_sum<WARP_SIZE>(sq);
    __shared__ float s_sq[BLOCK / WARP_SIZE];
    if ((tid & (WARP_SIZE - 1)) == 0) {
        s_sq[tid / WARP_SIZE] = sq;
    }
    __syncthreads();
    float total_sq = 0.0f;
#pragma unroll
    for (int w = 0; w < BLOCK / WARP_SIZE; ++w) {
        total_sq += s_sq[w];
    }
    const float inv_rms = rsqrtf(total_sq / (float) hc_dim + eps);

    iter = 0;
    for (int64_t i0 = tid; i0 < n_embd; i0 += BLOCK, ++iter) {
#pragma unroll
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int64_t idx = idst * n_embd + i0;
            const float v = (iter < MAX_ITERS) ? vals[iter][idst] : dst_post[i0 * sd0 + idst * sd1 + it * sd2];
            float nv = v * inv_rms;
            if constexpr (has_mul) {
                nv *= mul_w[(idx % mul_ne0) + (it % mul_ne1) * smw1];
            }
            dst_norm[idx + it * hc_dim] = nv;
            if constexpr (emit_q8_1) {
                const int lane = tid & (QK8_1 - 1);
                const float amax = warp_reduce_max<QK8_1>(fabsf(nv));
                const float d = amax / 127.0f;
                const int q = (amax > 0.0f) ? (int) lrintf(nv / d) : 0;
                const float qsum = warp_reduce_sum<QK8_1>((float) q) * d;
                block_q8_1 * bq = q8_dst + (size_t) it * (size_t) (hc_dim / QK8_1) + (size_t) (idx / QK8_1);
                bq->qs[lane] = (int8_t) q;
                if (lane == 0) {
                    bq->ds = make_half2(__float2half(d), __float2half(qsum));
                }
            }
        }
    }
}

template <bool has_comb, bool gated, bool has_mul, bool emit_q8_1>
static __global__ void dsv4_ffn_mega_epilogue_split_f32(
        const float * __restrict__ experts,
        const float * __restrict__ weights,
        const float * __restrict__ shexp,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const float * __restrict__ comb,
        const float * __restrict__ mul_w,
        float * __restrict__       dst_post,
        float * __restrict__       dst_norm,
        block_q8_1 * __restrict__  q8_dst,
        ggml_backend_cuda_context::dsv4_hc_sync_slot * sync_buf,
        int64_t n_embd,
        int32_t n_exp_used,
        int     n_splits,
        int64_t se1, int64_t se2,
        int64_t sw1, int64_t sw2,
        int64_t sx1,
        int64_t sr1, int64_t sr2,
        int64_t sp0, int64_t sp1,
        int64_t sc0, int64_t sc1, int64_t sc2,
        int64_t sd1, int64_t sd2,
        int64_t mul_ne0, int64_t mul_ne1, int64_t smw1,
        float gate_scale_in, float gate_scale_out,
        float eps) {
    constexpr int MAX_ITERS = 4;
    const int     sk      = blockIdx.x;
    const int64_t it      = blockIdx.y;
    const int     tid     = threadIdx.x; // 0..31
    const int64_t n_q8    = n_embd / QK8_1;
    const int64_t start4  = ((sk * n_q8) / n_splits) * 8;
    const int64_t end4    = (((sk + 1) * n_q8) / n_splits) * 8;
    const int64_t n_embd4 = n_embd >> 2;
    const int64_t hc_dim  = DSV4_HC * n_embd;

    float w_reg[16];
    for (int e = 0; e < n_exp_used; ++e) {
        w_reg[e] = weights[e * sw1 + it * sw2];
    }
    float p_reg[DSV4_HC];
#pragma unroll
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float p = post[idst * sp0 + it * sp1];
        if constexpr (gated) {
            p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
        }
        p_reg[idst] = p;
    }
    float c_reg[DSV4_HC][DSV4_HC];
    if constexpr (has_comb) {
#pragma unroll
        for (int idst = 0; idst < DSV4_HC; ++idst) {
#pragma unroll
            for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                c_reg[idst][isrc] = comb[idst * sc0 + isrc * sc1 + it * sc2];
            }
        }
    }

    const float4 * sx4  = (const float4 *) (shexp + it * sx1);
    const float4 * r4_0 = (const float4 *) (residual + 0 * sr1 + it * sr2);
    const float4 * r4_1 = (const float4 *) (residual + 1 * sr1 + it * sr2);
    const float4 * r4_2 = (const float4 *) (residual + 2 * sr1 + it * sr2);
    const float4 * r4_3 = (const float4 *) (residual + 3 * sr1 + it * sr2);
    float4 * dp4_0 = (float4 *) (dst_post + 0 * sd1 + it * sd2);
    float4 * dp4_1 = (float4 *) (dst_post + 1 * sd1 + it * sd2);
    float4 * dp4_2 = (float4 *) (dst_post + 2 * sd1 + it * sd2);
    float4 * dp4_3 = (float4 *) (dst_post + 3 * sd1 + it * sd2);

    float4 vals[MAX_ITERS][DSV4_HC];
    float sq = 0.0f;
    int iter = 0;
    for (int64_t i04 = start4 + tid; i04 < end4; i04 += 32, ++iter) {
        float4 xv = sx4[i04];
        for (int e = 0; e < n_exp_used; ++e) {
            const float we = w_reg[e];
            const float4 ev = ((const float4 *) (experts + e * se1 + it * se2))[i04];
            xv.x += ev.x * we;
            xv.y += ev.y * we;
            xv.z += ev.z * we;
            xv.w += ev.w * we;
        }
        const float4 r0 = r4_0[i04];
        const float4 r1 = r4_1[i04];
        const float4 r2 = r4_2[i04];
        const float4 r3 = r4_3[i04];
        float4 o[DSV4_HC];
#pragma unroll
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const float p = p_reg[idst];
            if constexpr (has_comb) {
                const float c0 = c_reg[idst][0], c1 = c_reg[idst][1], c2 = c_reg[idst][2], c3 = c_reg[idst][3];
                o[idst].x = xv.x * p + r0.x * c0 + r1.x * c1 + r2.x * c2 + r3.x * c3;
                o[idst].y = xv.y * p + r0.y * c0 + r1.y * c1 + r2.y * c2 + r3.y * c3;
                o[idst].z = xv.z * p + r0.z * c0 + r1.z * c1 + r2.z * c2 + r3.z * c3;
                o[idst].w = xv.w * p + r0.w * c0 + r1.w * c1 + r2.w * c2 + r3.w * c3;
            } else {
                const float4 rs = (idst == 0) ? r0 : (idst == 1) ? r1 : (idst == 2) ? r2 : r3;
                o[idst].x = xv.x * p + rs.x;
                o[idst].y = xv.y * p + rs.y;
                o[idst].z = xv.z * p + rs.z;
                o[idst].w = xv.w * p + rs.w;
            }
            sq += o[idst].x * o[idst].x + o[idst].y * o[idst].y + o[idst].z * o[idst].z + o[idst].w * o[idst].w;
            if (iter < MAX_ITERS) {
                vals[iter][idst] = o[idst];
            }
        }
        dp4_0[i04] = o[0];
        dp4_1[i04] = o[1];
        dp4_2[i04] = o[2];
        dp4_3[i04] = o[3];
    }

    const float total_sq = dsv4_hc_barrier_sum(sq, n_splits, tid, sync_buf + it);
    const float inv_rms  = rsqrtf(total_sq / (float) hc_dim + eps);

    float4 * dn4_base = (float4 *) (dst_norm + it * hc_dim);
    block_q8_1 * q8_base = emit_q8_1 ? (q8_dst + (size_t) it * (size_t) (DSV4_HC * n_q8)) : nullptr;

    iter = 0;
    for (int64_t i04 = start4 + tid; i04 < end4; i04 += 32, ++iter) {
#pragma unroll
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            float4 v = (iter < MAX_ITERS) ? vals[iter][idst]
                : ((idst == 0) ? dp4_0[i04] : (idst == 1) ? dp4_1[i04] : (idst == 2) ? dp4_2[i04] : dp4_3[i04]);
            v.x *= inv_rms; v.y *= inv_rms; v.z *= inv_rms; v.w *= inv_rms;
            if constexpr (has_mul) {
                const int64_t idx0 = idst * n_embd + (i04 << 2);
                const int64_t row_off = (it % mul_ne1) * smw1;
                v.x *= mul_w[((idx0 + 0) % mul_ne0) + row_off];
                v.y *= mul_w[((idx0 + 1) % mul_ne0) + row_off];
                v.z *= mul_w[((idx0 + 2) % mul_ne0) + row_off];
                v.w *= mul_w[((idx0 + 3) % mul_ne0) + row_off];
            }
            dn4_base[idst * n_embd4 + i04] = v;
            if constexpr (emit_q8_1) {
                dsv4_store_q8_1_f4(q8_base + idst * n_q8, i04, v);
            }
        }
    }
}

void ggml_cuda_op_dsv4_ffn_mega_epilogue(ggml_backend_cuda_context & ctx,
        const ggml_tensor * experts,
        const ggml_tensor * weights,
        const ggml_tensor * shexp,
        ggml_tensor * post_dst,
        ggml_tensor * rms_norm_node,
        ggml_tensor * mul_node,
        const ggml_tensor * gate_scale_in,
        const ggml_tensor * gate_scale_out) {
    const ggml_tensor * residual = post_dst->src[1];
    const ggml_tensor * comb     = post_dst->src[3];
    const bool          gated    = gate_scale_out != nullptr;
    const ggml_tensor * post     = gated ? gate_scale_in->src[0] : post_dst->src[2];

    const float gate_in  = (gated && gate_scale_in->op == GGML_OP_SCALE) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    float eps = 0.0f;
    memcpy(&eps, rms_norm_node->op_params, sizeof(float));

    ggml_tensor * norm_dst = mul_node ? mul_node : rms_norm_node;
    const ggml_tensor * mul_w = nullptr;
    if (mul_node) {
        mul_w = (mul_node->src[0] == rms_norm_node) ? mul_node->src[1] : mul_node->src[0];
    }

    const int64_t n_embd     = experts->ne[0];
    const int32_t n_exp_used = (int32_t) experts->ne[1];
    const int64_t n_tokens   = experts->ne[2];
    const int64_t hc_dim     = DSV4_HC * n_embd;

    const bool can_q8_1 = (WARP_SIZE == QK8_1) && n_tokens <= 8 &&
        ggml_is_contiguous(norm_dst) && (n_embd % QK8_1 == 0) && (hc_dim % MATRIX_ROW_PADDING == 0);

    block_q8_1 * q8_1_d = nullptr;
    int q8_slot = -1;
    if (can_q8_1) {
        const size_t q8_nbytes = (size_t) n_tokens * (size_t) (hc_dim / QK8_1) * sizeof(block_q8_1);
        q8_slot = ctx.pick_q8_1_cache_slot(norm_dst->data);
        q8_1_d  = (block_q8_1 *) ctx.ensure_q8_1_cache_buf(q8_nbytes, ctx.stream(), q8_slot);
    }
    const bool emit_q8 = (q8_1_d != nullptr);

    const int64_t mul_ne0 = mul_w ? mul_w->ne[0] : 1;
    const int64_t mul_ne1 = mul_w ? mul_w->ne[1] : 1;
    const int64_t smw1    = mul_w ? (mul_w->nb[1] / sizeof(float)) : 0;

    const bool use_split = n_tokens <= 8 && WARP_SIZE == QK8_1 && (n_embd % QK8_1) == 0 &&
        experts->nb[0] == sizeof(float) && shexp->nb[0] == sizeof(float) &&
        residual->nb[0] == sizeof(float) && post_dst->nb[0] == sizeof(float) &&
        (experts->nb[1] % 16) == 0 && (experts->nb[2] % 16) == 0 &&
        (shexp->nb[1] % 16) == 0 &&
        (residual->nb[1] % 16) == 0 && (residual->nb[2] % 16) == 0 &&
        (post_dst->nb[1] % 16) == 0 && (post_dst->nb[2] % 16) == 0;
    ggml_backend_cuda_context::dsv4_hc_sync_slot * sync_buf = use_split ? ctx.ensure_dsv4_hc_sync(ctx.stream()) : nullptr;
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int n_splits = (sync_buf != nullptr)
        ? std::min({ 64, (int) (n_embd / QK8_1), std::max(1, nsm / (int) n_tokens) }) : 0;

    auto dispatch = [&](auto has_comb_t, auto gated_t, auto has_mul_t, auto emit_q8_t) {
        constexpr bool HC = decltype(has_comb_t)::value;
        constexpr bool GT = decltype(gated_t)::value;
        constexpr bool HM = decltype(has_mul_t)::value;
        constexpr bool EQ = decltype(emit_q8_t)::value;
        if (n_splits > 0) {
            const dim3 grid((unsigned int) n_splits, (unsigned int) n_tokens, 1);
            const dim3 block(32, 1, 1);
            const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
            ggml_cuda_kernel_launch(dsv4_ffn_mega_epilogue_split_f32<HC, GT, HM, EQ>, lp,
                    (const float *) experts->data, (const float *) weights->data, (const float *) shexp->data,
                    (const float *) residual->data, (const float *) post->data,
                    comb ? (const float *) comb->data : nullptr,
                    mul_w ? (const float *) mul_w->data : nullptr,
                    (float *) post_dst->data, (float *) norm_dst->data, q8_1_d,
                    sync_buf, n_embd, n_exp_used, n_splits,
                    experts->nb[1] / sizeof(float), experts->nb[2] / sizeof(float),
                    weights->nb[1] / sizeof(float), weights->nb[2] / sizeof(float),
                    shexp->nb[1] / sizeof(float),
                    residual->nb[1] / sizeof(float), residual->nb[2] / sizeof(float),
                    post->nb[0] / sizeof(float), post->nb[1] / sizeof(float),
                    comb ? (comb->nb[0] / sizeof(float)) : 0, comb ? (comb->nb[1] / sizeof(float)) : 0, comb ? (comb->nb[2] / sizeof(float)) : 0,
                    post_dst->nb[1] / sizeof(float), post_dst->nb[2] / sizeof(float),
                    mul_ne0, mul_ne1, smw1,
                    gate_in, gate_out, eps);
        } else {
            const dim3 grid((unsigned int) n_tokens, 1, 1);
            const dim3 block(1024, 1, 1);
            const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
            ggml_cuda_kernel_launch(dsv4_ffn_mega_epilogue_f32<HC, GT, HM, EQ>, lp,
                    (const float *) experts->data, (const float *) weights->data, (const float *) shexp->data,
                    (const float *) residual->data, (const float *) post->data,
                    comb ? (const float *) comb->data : nullptr,
                    mul_w ? (const float *) mul_w->data : nullptr,
                    (float *) post_dst->data, (float *) norm_dst->data, q8_1_d,
                    n_embd, n_exp_used,
                    experts->nb[1] / sizeof(float), experts->nb[2] / sizeof(float),
                    weights->nb[1] / sizeof(float), weights->nb[2] / sizeof(float),
                    residual->nb[0] / sizeof(float), residual->nb[1] / sizeof(float), residual->nb[2] / sizeof(float),
                    post->nb[0] / sizeof(float), post->nb[1] / sizeof(float),
                    comb ? (comb->nb[0] / sizeof(float)) : 0, comb ? (comb->nb[1] / sizeof(float)) : 0, comb ? (comb->nb[2] / sizeof(float)) : 0,
                    post_dst->nb[0] / sizeof(float), post_dst->nb[1] / sizeof(float), post_dst->nb[2] / sizeof(float),
                    mul_ne0, mul_ne1, smw1,
                    gate_in, gate_out, eps);
        }
    };

    const int mask = (comb != nullptr ? 8 : 0) | (gated ? 4 : 0) | (mul_w != nullptr ? 2 : 0) | (emit_q8 ? 1 : 0);
    switch (mask) {
        case  0: dispatch(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{}); break;
        case  1: dispatch(std::false_type{}, std::false_type{}, std::false_type{}, std::true_type{});  break;
        case  2: dispatch(std::false_type{}, std::false_type{}, std::true_type{},  std::false_type{}); break;
        case  3: dispatch(std::false_type{}, std::false_type{}, std::true_type{},  std::true_type{});  break;
        case  4: dispatch(std::false_type{}, std::true_type{},  std::false_type{}, std::false_type{}); break;
        case  5: dispatch(std::false_type{}, std::true_type{},  std::false_type{}, std::true_type{});  break;
        case  6: dispatch(std::false_type{}, std::true_type{},  std::true_type{},  std::false_type{}); break;
        case  7: dispatch(std::false_type{}, std::true_type{},  std::true_type{},  std::true_type{});  break;
        case  8: dispatch(std::true_type{},  std::false_type{}, std::false_type{}, std::false_type{}); break;
        case  9: dispatch(std::true_type{},  std::false_type{}, std::false_type{}, std::true_type{});  break;
        case 10: dispatch(std::true_type{},  std::false_type{}, std::true_type{},  std::false_type{}); break;
        case 11: dispatch(std::true_type{},  std::false_type{}, std::true_type{},  std::true_type{});  break;
        case 12: dispatch(std::true_type{},  std::true_type{},  std::false_type{}, std::false_type{}); break;
        case 13: dispatch(std::true_type{},  std::true_type{},  std::false_type{}, std::true_type{});  break;
        case 14: dispatch(std::true_type{},  std::true_type{},  std::true_type{},  std::false_type{}); break;
        case 15: dispatch(std::true_type{},  std::true_type{},  std::true_type{},  std::true_type{});  break;
    }

    if (emit_q8) {
        auto & cache = ctx.q8_1_cache[ctx.curr_stream_no][q8_slot];
        cache.src_data        = norm_dst->data;
        cache.src_nbytes      = ggml_nbytes(norm_dst);
        cache.src_type        = norm_dst->type;
        cache.ne10            = norm_dst->ne[0];
        cache.ne11            = norm_dst->ne[1];
        cache.ne12            = norm_dst->ne[2];
        cache.ne13            = norm_dst->ne[3];
        cache.s11             = norm_dst->nb[1] / sizeof(float);
        cache.s12             = norm_dst->nb[2] / sizeof(float);
        cache.s13             = norm_dst->nb[3] / sizeof(float);
        cache.ne10_padded     = norm_dst->ne[0];
        cache.flat_ne         = hc_dim * n_tokens;
        cache.valid           = true;
        cache.populated_in_op = true;
        ctx.q8_1_cache_mru[ctx.curr_stream_no] = q8_slot;
    }
}

static __global__ void affine_sigmoid_scale_f32(
        const float * __restrict__ x,
        const float * __restrict__ s,
        const float * __restrict__ b,
        float * __restrict__       dst,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t sx0, int64_t sx1, int64_t sx2, int64_t sx3,
        int64_t sne0, int64_t sne1, int64_t sne2, int64_t sne3,
        int64_t ss0, int64_t ss1, int64_t ss2, int64_t ss3,
        int64_t bne0, int64_t bne1, int64_t bne2, int64_t bne3,
        int64_t sb0, int64_t sb1, int64_t sb2, int64_t sb3,
        int64_t sd0, int64_t sd1, int64_t sd2, int64_t sd3,
        float scale_val, float bias_val) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = ne0 * ne1 * ne2 * ne3;
    if (idx >= total) {
        return;
    }
    const int64_t i0 = idx % ne0;
    const int64_t r1 = idx / ne0;
    const int64_t i1 = r1 % ne1;
    const int64_t r2 = r1 / ne1;
    const int64_t i2 = r2 % ne2;
    const int64_t i3 = r2 / ne2;

    const float xv = x[i0 * sx0 + i1 * sx1 + i2 * sx2 + i3 * sx3];
    const float sv = s[(i0 % sne0) * ss0 + (i1 % sne1) * ss1 + (i2 % sne2) * ss2 + (i3 % sne3) * ss3];
    const float bv = b[(i0 % bne0) * sb0 + (i1 % bne1) * sb1 + (i2 % bne2) * sb2 + (i3 % bne3) * sb3];
    const float sig = 1.0f / (1.0f + expf(-(xv * sv + bv)));
    dst[i0 * sd0 + i1 * sd1 + i2 * sd2 + i3 * sd3] = scale_val * sig + bias_val;
}

void ggml_cuda_op_affine_sigmoid_scale(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mul_node,
        const ggml_tensor * add_node,
        ggml_tensor * scale_node) {
    const ggml_tensor * x = mul_node->src[0];
    const ggml_tensor * s = mul_node->src[1];
    const ggml_tensor * b = (add_node->src[0] == mul_node) ? add_node->src[1] : add_node->src[0];

    const float scale_val = ggml_get_op_params_f32(scale_node, 0);
    const float bias_val  = ggml_get_op_params_f32(scale_node, 1);

    const int64_t total = ggml_nelements(scale_node);
    const int bs = 256;
    const dim3 grid((unsigned int) ((total + bs - 1) / bs), 1, 1);
    const ggml_cuda_kernel_launch_params lp(grid, dim3(bs, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(affine_sigmoid_scale_f32, lp,
            (const float *) x->data, (const float *) s->data, (const float *) b->data, (float *) scale_node->data,
            scale_node->ne[0], scale_node->ne[1], scale_node->ne[2], scale_node->ne[3],
            x->nb[0] / sizeof(float), x->nb[1] / sizeof(float), x->nb[2] / sizeof(float), x->nb[3] / sizeof(float),
            s->ne[0], s->ne[1], s->ne[2], s->ne[3],
            s->nb[0] / sizeof(float), s->nb[1] / sizeof(float), s->nb[2] / sizeof(float), s->nb[3] / sizeof(float),
            b->ne[0], b->ne[1], b->ne[2], b->ne[3],
            b->nb[0] / sizeof(float), b->nb[1] / sizeof(float), b->nb[2] / sizeof(float), b->nb[3] / sizeof(float),
            scale_node->nb[0] / sizeof(float), scale_node->nb[1] / sizeof(float), scale_node->nb[2] / sizeof(float), scale_node->nb[3] / sizeof(float),
            scale_val, bias_val);
}

template <bool gated, bool emit_q8_1>
static __global__ void dsv4_hc_pre_rms_norm_mul_f32(
        const float * __restrict__ x,
        const float * __restrict__ weights,
        const float * __restrict__ norm_w,
        float * __restrict__       dst,
        block_q8_1 * __restrict__  q8_dst,
        int64_t n_embd,
        int64_t hc,
        int64_t sx1, int64_t sx2,
        int64_t sw0, int64_t sw1, int64_t sw2,
        float scale,
        float eps) {
    constexpr int BLOCK = 512;
    constexpr int MAX_REG = 16; // 16 * 512 = 8192 (covers n_embd = 4096 in 8 regs!)
    const int64_t it  = blockIdx.x;
    const int     tid = threadIdx.x;

    float vals[MAX_REG];
    float sq = 0.0f;
    int k = 0;
    for (int64_t i0 = tid; i0 < n_embd; i0 += BLOCK, ++k) {
        float sum = 0.0f;
        for (int64_t ih = 0; ih < hc; ++ih) {
            const float xv = x[i0 + ih * sx1 + it * sx2];
            float wv;
            if constexpr (gated) {
                wv = 1.0f / (1.0f + expf(-weights[i0 * sw0 + ih * sw1 + it * sw2]));
            } else {
                wv = weights[ih * sw0 + it * sw1];
            }
            sum += xv * wv;
        }
        const float v = scale * sum;
        if (k < MAX_REG) {
            vals[k] = v;
        }
        sq += v * v;
    }

    sq = warp_reduce_sum<WARP_SIZE>(sq);
    __shared__ float s_sq[BLOCK / WARP_SIZE];
    if ((tid & (WARP_SIZE - 1)) == 0) {
        s_sq[tid / WARP_SIZE] = sq;
    }
    __syncthreads();
    float total_sq = 0.0f;
#pragma unroll
    for (int w = 0; w < BLOCK / WARP_SIZE; ++w) {
        total_sq += s_sq[w];
    }
    const float inv_rms = rsqrtf(total_sq / (float) n_embd + eps);

    k = 0;
    for (int64_t i0 = tid; i0 < n_embd; i0 += BLOCK, ++k) {
        float v;
        if (k < MAX_REG) {
            v = vals[k];
        } else {
            float sum = 0.0f;
            for (int64_t ih = 0; ih < hc; ++ih) {
                const float xv = x[i0 + ih * sx1 + it * sx2];
                float wv = gated ? (1.0f / (1.0f + expf(-weights[i0 * sw0 + ih * sw1 + it * sw2])))
                                 : weights[ih * sw0 + it * sw1];
                sum += xv * wv;
            }
            v = scale * sum;
        }
        const float nv = v * inv_rms * norm_w[i0];
        dst[i0 + it * n_embd] = nv;
        if constexpr (emit_q8_1) {
            const int lane = tid & (QK8_1 - 1);
            const float amax = warp_reduce_max<QK8_1>(fabsf(nv));
            const float d = amax / 127.0f;
            const int q = (amax > 0.0f) ? (int) lrintf(nv / d) : 0;
            const float qsum = warp_reduce_sum<QK8_1>((float) q) * d;
            block_q8_1 * bq = q8_dst + (size_t) it * (size_t) (n_embd / QK8_1) + (size_t) (i0 / QK8_1);
            bq->qs[lane] = (int8_t) q;
            if (lane == 0) {
                bq->ds = make_half2(__float2half(d), __float2half(qsum));
            }
        }
    }
}

template <bool emit_q8_1, bool inline_ass = false>
static __global__ void dsv4_hc_pre_rms_norm_mul_split_f32(
        const float * __restrict__ x,
        const float * __restrict__ weights,
        const float * __restrict__ norm_w,
        float * __restrict__       dst,
        block_q8_1 * __restrict__  q8_dst,
        ggml_backend_cuda_context::dsv4_hc_sync_slot * sync_buf,
        int64_t n_embd,
        int     n_splits,
        int64_t sx1, int64_t sx2,
        int64_t sw0, int64_t sw1,
        float scale,
        float eps,
        const float * __restrict__ ass_s = nullptr,
        const float * __restrict__ ass_b = nullptr,
        int64_t abne0 = 1, int64_t abne1 = 1,
        int64_t asb0 = 0, int64_t asb1 = 0,
        float ass_scale_val = 1.0f,
        float ass_bias_val  = 0.0f) {
    constexpr int MAX_ITERS = 4;
    const int     sk     = blockIdx.x;
    const int64_t it     = blockIdx.y;
    const int     tid    = threadIdx.x; // 0..31
    const int64_t n_q8   = n_embd / QK8_1;
    const int64_t start4 = ((sk * n_q8) / n_splits) * 8;
    const int64_t end4   = (((sk + 1) * n_q8) / n_splits) * 8;

    float w0, w1, w2, w3;
    if constexpr (inline_ass) {
        const float s0 = ass_s[0];
        auto eval_w = [&](int64_t ih) {
            const float xv = weights[ih * sw0 + it * sw1];
            const float bv = ass_b[(ih % abne0) * asb0 + (it % abne1) * asb1];
            const float sig = 1.0f / (1.0f + expf(-(xv * s0 + bv)));
            return (ass_scale_val * sig + ass_bias_val) * scale;
        };
        w0 = eval_w(0);
        w1 = eval_w(1);
        w2 = eval_w(2);
        w3 = eval_w(3);
    } else {
        w0 = weights[0 * sw0 + it * sw1] * scale;
        w1 = weights[1 * sw0 + it * sw1] * scale;
        w2 = weights[2 * sw0 + it * sw1] * scale;
        w3 = weights[3 * sw0 + it * sw1] * scale;
    }

    const float4 * x4_0 = (const float4 *) (x + 0 * sx1 + it * sx2);
    const float4 * x4_1 = (const float4 *) (x + 1 * sx1 + it * sx2);
    const float4 * x4_2 = (const float4 *) (x + 2 * sx1 + it * sx2);
    const float4 * x4_3 = (const float4 *) (x + 3 * sx1 + it * sx2);
    const float4 * nw4  = (const float4 *) norm_w;
    float4 * dst4       = (float4 *) (dst + it * n_embd);

    float4 vals[MAX_ITERS];
    float sq = 0.0f;
    int iter = 0;
    for (int64_t i04 = start4 + tid; i04 < end4; i04 += 32, ++iter) {
        const float4 a0 = x4_0[i04], a1 = x4_1[i04], a2 = x4_2[i04], a3 = x4_3[i04];
        float4 v;
        v.x = a0.x * w0 + a1.x * w1 + a2.x * w2 + a3.x * w3;
        v.y = a0.y * w0 + a1.y * w1 + a2.y * w2 + a3.y * w3;
        v.z = a0.z * w0 + a1.z * w1 + a2.z * w2 + a3.z * w3;
        v.w = a0.w * w0 + a1.w * w1 + a2.w * w2 + a3.w * w3;
        if (iter < MAX_ITERS) { vals[iter] = v; }
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    const float total_sq = dsv4_hc_barrier_sum(sq, n_splits, tid, sync_buf + it);
    const float inv_rms  = rsqrtf(total_sq / (float) n_embd + eps);
    block_q8_1 * q8_row  = emit_q8_1 ? (q8_dst + (size_t) it * (size_t) n_q8) : nullptr;

    iter = 0;
    for (int64_t i04 = start4 + tid; i04 < end4; i04 += 32, ++iter) {
        float4 v;
        if (iter < MAX_ITERS) {
            v = vals[iter];
        } else {
            const float4 a0 = x4_0[i04], a1 = x4_1[i04], a2 = x4_2[i04], a3 = x4_3[i04];
            v.x = a0.x * w0 + a1.x * w1 + a2.x * w2 + a3.x * w3;
            v.y = a0.y * w0 + a1.y * w1 + a2.y * w2 + a3.y * w3;
            v.z = a0.z * w0 + a1.z * w1 + a2.z * w2 + a3.z * w3;
            v.w = a0.w * w0 + a1.w * w1 + a2.w * w2 + a3.w * w3;
        }
        const float4 nw = nw4[i04];
        v.x *= inv_rms * nw.x;
        v.y *= inv_rms * nw.y;
        v.z *= inv_rms * nw.z;
        v.w *= inv_rms * nw.w;
        dst4[i04] = v;
        if constexpr (emit_q8_1) {
            dsv4_store_q8_1_f4(q8_row, i04, v);
        }
    }
}

void ggml_cuda_op_dsv4_hc_pre_rms_norm_mul(ggml_backend_cuda_context & ctx,
        const ggml_tensor * pre_node,
        const ggml_tensor * rms_norm_node,
        ggml_tensor * mul_node,
        const ggml_tensor * ass_mul_node,
        const ggml_tensor * ass_add_node,
        ggml_tensor * ass_scale_node) {
    const ggml_tensor * x       = pre_node->src[0];
    const ggml_tensor * weights = pre_node->src[1];
    const ggml_tensor * norm_w  = (mul_node->src[0] == rms_norm_node) ? mul_node->src[1] : mul_node->src[0];

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(pre_node, 0);
    const bool  gated = ggml_get_op_params_i32(pre_node, 1) != 0;
    float eps = 0.0f;
    memcpy(&eps, rms_norm_node->op_params, sizeof(float));

    const bool can_q8 = (WARP_SIZE == QK8_1) && n_tokens <= 8 &&
        ggml_is_contiguous(mul_node) && (n_embd % MATRIX_ROW_PADDING == 0);
    block_q8_1 * q8_1_d = nullptr;
    int q8_slot = -1;
    if (can_q8) {
        const size_t q8_nbytes = (size_t) n_tokens * (size_t) (n_embd / QK8_1) * sizeof(block_q8_1);
        q8_slot = ctx.pick_q8_1_cache_slot(mul_node->data);
        q8_1_d  = (block_q8_1 *) ctx.ensure_q8_1_cache_buf(q8_nbytes, ctx.stream(), q8_slot);
    }
    const bool emit_q8 = (q8_1_d != nullptr);

    const bool use_split = !gated && hc == DSV4_HC && n_tokens <= 8 &&
        WARP_SIZE == QK8_1 && (n_embd % QK8_1) == 0 &&
        ggml_is_contiguous(x) && ggml_is_contiguous(norm_w) && ggml_is_contiguous(mul_node);
    ggml_backend_cuda_context::dsv4_hc_sync_slot * sync_buf = use_split ? ctx.ensure_dsv4_hc_sync(ctx.stream()) : nullptr;

    const bool has_ass = (ass_mul_node != nullptr && ass_add_node != nullptr && ass_scale_node != nullptr);
    const ggml_tensor * ass_x = has_ass ? ass_mul_node->src[0] : nullptr;
    const ggml_tensor * ass_s = has_ass ? ass_mul_node->src[1] : nullptr;
    const ggml_tensor * ass_b = has_ass ? ((ass_add_node->src[0] == ass_mul_node) ? ass_add_node->src[1] : ass_add_node->src[0]) : nullptr;
    const bool can_inline_ass = has_ass && sync_buf != nullptr &&
        ass_s->ne[0] == 1 && ass_s->ne[1] == 1 && ass_s->ne[2] == 1 && ass_s->ne[3] == 1 &&
        ass_b->ne[2] == 1 && ass_b->ne[3] == 1 &&
        ass_x->ne[2] == 1 && ass_x->ne[3] == 1;

    if (has_ass && !can_inline_ass) {
        ggml_cuda_op_affine_sigmoid_scale(ctx, ass_mul_node, ass_add_node, ass_scale_node);
    }

    if (sync_buf != nullptr) {
        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        const int n_splits = std::min({ 64, (int) (n_embd / QK8_1), std::max(1, nsm / (int) n_tokens) });
        const dim3 grid((unsigned int) n_splits, (unsigned int) n_tokens, 1);
        const dim3 block(32, 1, 1);
        const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
        if (can_inline_ass) {
            const float ass_scale_val = ggml_get_op_params_f32(ass_scale_node, 0);
            const float ass_bias_val  = ggml_get_op_params_f32(ass_scale_node, 1);
            auto kernel = emit_q8 ? dsv4_hc_pre_rms_norm_mul_split_f32<true, true> : dsv4_hc_pre_rms_norm_mul_split_f32<false, true>;
            ggml_cuda_kernel_launch(kernel, lp,
                    (const float *) x->data, (const float *) ass_x->data, (const float *) norm_w->data,
                    (float *) mul_node->data, q8_1_d, sync_buf,
                    n_embd, n_splits,
                    x->nb[1] / sizeof(float), x->nb[2] / sizeof(float),
                    ass_x->nb[0] / sizeof(float), ass_x->nb[1] / sizeof(float),
                    scale, eps,
                    (const float *) ass_s->data, (const float *) ass_b->data,
                    ass_b->ne[0], ass_b->ne[1],
                    ass_b->nb[0] / sizeof(float), ass_b->nb[1] / sizeof(float),
                    ass_scale_val, ass_bias_val);
        } else {
            auto kernel = emit_q8 ? dsv4_hc_pre_rms_norm_mul_split_f32<true, false> : dsv4_hc_pre_rms_norm_mul_split_f32<false, false>;
            ggml_cuda_kernel_launch(kernel, lp,
                    (const float *) x->data, (const float *) weights->data, (const float *) norm_w->data,
                    (float *) mul_node->data, q8_1_d, sync_buf,
                    n_embd, n_splits,
                    x->nb[1] / sizeof(float), x->nb[2] / sizeof(float),
                    weights->nb[0] / sizeof(float), weights->nb[1] / sizeof(float),
                    scale, eps,
                    (const float *) nullptr, (const float *) nullptr,
                    (int64_t) 1, (int64_t) 1, (int64_t) 0, (int64_t) 0,
                    1.0f, 0.0f);
        }
    } else {
        const dim3 grid((unsigned int) n_tokens, 1, 1);
        const dim3 block(512, 1, 1);
        const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
        auto kernel = gated ? (emit_q8 ? dsv4_hc_pre_rms_norm_mul_f32<true,  true> : dsv4_hc_pre_rms_norm_mul_f32<true,  false>)
                            : (emit_q8 ? dsv4_hc_pre_rms_norm_mul_f32<false, true> : dsv4_hc_pre_rms_norm_mul_f32<false, false>);
        ggml_cuda_kernel_launch(kernel, lp,
                (const float *) x->data, (const float *) weights->data, (const float *) norm_w->data,
                (float *) mul_node->data, q8_1_d,
                n_embd, hc,
                x->nb[1] / sizeof(float), x->nb[2] / sizeof(float),
                weights->nb[0] / sizeof(float), weights->nb[1] / sizeof(float), weights->nb[2] / sizeof(float),
                scale, eps);
    }

    if (emit_q8) {
        auto & cache = ctx.q8_1_cache[ctx.curr_stream_no][q8_slot];
        cache.src_data        = mul_node->data;
        cache.src_nbytes      = ggml_nbytes(mul_node);
        cache.src_type        = mul_node->type;
        cache.ne10            = mul_node->ne[0];
        cache.ne11            = mul_node->ne[1];
        cache.ne12            = mul_node->ne[2];
        cache.ne13            = mul_node->ne[3];
        cache.s11             = mul_node->nb[1] / sizeof(float);
        cache.s12             = mul_node->nb[2] / sizeof(float);
        cache.s13             = mul_node->nb[3] / sizeof(float);
        cache.ne10_padded     = n_embd;
        cache.flat_ne         = n_embd * n_tokens;
        cache.valid           = true;
        cache.populated_in_op = true;
        ctx.q8_1_cache_mru[ctx.curr_stream_no] = q8_slot;
    }
}

static __global__ void softmax_pool_dim1_f32(
        const float * __restrict__ values,
        const float * __restrict__ scores,
        float * __restrict__       dst,
        int64_t D,
        int64_t R,
        int64_t B) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= D * B) {
        return;
    }
    const int64_t d = idx % D;
    const int64_t b = idx / D;
    const float * vp = values + b * (D * R) + d;
    const float * sp = scores + b * (D * R) + d;

    float max_s = -INFINITY;
    for (int64_t r = 0; r < R; ++r) {
        max_s = fmaxf(max_s, sp[r * D]);
    }
    float sum_w = 0.0f;
    float acc   = 0.0f;
    for (int64_t r = 0; r < R; ++r) {
        const float w = expf(sp[r * D] - max_s);
        sum_w += w;
        acc   += w * vp[r * D];
    }
    dst[b * D + d] = (sum_w > 0.0f) ? (acc / sum_w) : 0.0f;
}

void ggml_cuda_op_softmax_pool_dim1(ggml_backend_cuda_context & ctx,
        const ggml_tensor * values,
        const ggml_tensor * scores,
        ggml_tensor * dst) {
    const int64_t D = values->ne[0];
    const int64_t R = values->ne[1];
    const int64_t B = values->ne[2];
    const int bs = 256;
    const dim3 grid((unsigned int) ((D * B + bs - 1) / bs), 1, 1);
    const ggml_cuda_kernel_launch_params lp(grid, dim3(bs, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(softmax_pool_dim1_f32, lp,
            (const float *) values->data, (const float *) scores->data, (float *) dst->data,
            D, R, B);
}

static __global__ void softmax_pool_dim1_indexed_f32(
        const float * __restrict__ v_base, const float * __restrict__ v_cur,
        const float * __restrict__ s_base, const float * __restrict__ s_cur,
        const int32_t * __restrict__ idxs,
        float * __restrict__ dst,
        int64_t D, int64_t R_half, int64_t B,
        int64_t N0, int64_t N1,
        int64_t vb_s1, int64_t vc_s1, int64_t sb_s1, int64_t sc_s1,
        float pad_v, float pad_s, bool split_overlap) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= D * B) {
        return;
    }
    const int64_t d      = idx % D;
    const int64_t b      = idx / D;
    const int64_t R      = split_overlap ? (2 * R_half) : R_half;
    const int64_t n_read = R_half * B;

    auto load_elem = [&](const float * base, const float * cur, int64_t b_s1, int64_t c_s1, float pad, int64_t r) -> float {
        const int64_t half    = (split_overlap && r >= R_half) ? 1 : 0;
        const int64_t ri      = r - half * R_half;
        const int64_t row_idx = idxs[half * n_read + b * R_half + ri];
        const int64_t col     = half * D + d;
        if (row_idx >= 0 && row_idx < N0) {
            return base[row_idx * b_s1 + col];
        }
        if (row_idx >= N0 && row_idx < N0 + N1) {
            return cur[(row_idx - N0) * c_s1 + col];
        }
        return pad;
    };

    float max_s = -INFINITY;
    for (int64_t r = 0; r < R; ++r) {
        max_s = fmaxf(max_s, load_elem(s_base, s_cur, sb_s1, sc_s1, pad_s, r));
    }
    float sum_w = 0.0f;
    float acc   = 0.0f;
    for (int64_t r = 0; r < R; ++r) {
        const float w = expf(load_elem(s_base, s_cur, sb_s1, sc_s1, pad_s, r) - max_s);
        sum_w += w;
        acc   += w * load_elem(v_base, v_cur, vb_s1, vc_s1, pad_v, r);
    }
    dst[b * D + d] = (sum_w > 0.0f) ? (acc / sum_w) : 0.0f;
}

static __global__ void softmax_pool_dim1_indexed_par_f32(
        const float * __restrict__ v_base, const float * __restrict__ v_cur,
        const float * __restrict__ s_base, const float * __restrict__ s_cur,
        const int32_t * __restrict__ idxs,
        float * __restrict__ dst,
        int64_t D, int64_t R_half, int64_t B,
        int64_t N0, int64_t N1,
        int64_t vb_s1, int64_t vc_s1, int64_t sb_s1, int64_t sc_s1,
        float pad_v, float pad_s, bool split_overlap) {
    // blockDim = (16, 16): tx covers 16 consecutive d columns (coalesced), ty splits R into 16 parallel chunks
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int64_t d = (int64_t) blockIdx.x * 16 + tx;
    const int64_t b = (int64_t) blockIdx.y;
    if (d >= D || b >= B) {
        return;
    }
    const int64_t R      = split_overlap ? (2 * R_half) : R_half;
    const int64_t n_read = R_half * B;

    float m = -INFINITY;
    float s = 0.0f;
    float a = 0.0f;
    for (int64_t r = ty; r < R; r += 16) {
        const int64_t half    = (split_overlap && r >= R_half) ? 1 : 0;
        const int64_t ri      = r - half * R_half;
        const int64_t row_idx = idxs[half * n_read + b * R_half + ri];
        const int64_t col     = half * D + d;
        float sv, vv;
        if (row_idx >= 0 && row_idx < N0) {
            sv = s_base[row_idx * sb_s1 + col];
            vv = v_base[row_idx * vb_s1 + col];
        } else if (row_idx >= N0 && row_idx < N0 + N1) {
            sv = s_cur[(row_idx - N0) * sc_s1 + col];
            vv = v_cur[(row_idx - N0) * vc_s1 + col];
        } else {
            sv = pad_s;
            vv = pad_v;
        }
        const float m_new = fmaxf(m, sv);
        const float alpha = (m > -INFINITY) ? expf(m - m_new) : 0.0f;
        const float beta  = expf(sv - m_new);
        s = s * alpha + beta;
        a = a * alpha + beta * vv;
        m = m_new;
    }

    __shared__ float sm_m[16][16];
    __shared__ float sm_s[16][16];
    __shared__ float sm_a[16][16];
    sm_m[ty][tx] = m;
    sm_s[ty][tx] = s;
    sm_a[ty][tx] = a;
    __syncthreads();

    for (int step = 8; step >= 1; step >>= 1) {
        if (ty < step) {
            const float m1 = sm_m[ty + step][tx];
            const float s1 = sm_s[ty + step][tx];
            const float a1 = sm_a[ty + step][tx];
            const float m_new = fmaxf(m, m1);
            const float a0 = (m  > -INFINITY) ? expf(m  - m_new) : 0.0f;
            const float a1s = (m1 > -INFINITY) ? expf(m1 - m_new) : 0.0f;
            s = s * a0 + s1 * a1s;
            a = a * a0 + a1 * a1s;
            m = m_new;
            sm_m[ty][tx] = m;
            sm_s[ty][tx] = s;
            sm_a[ty][tx] = a;
        }
        __syncthreads();
    }
    if (ty == 0) {
        dst[b * D + d] = (s > 0.0f) ? (a / s) : 0.0f;
    }
}

void ggml_cuda_op_softmax_pool_dim1_indexed(ggml_backend_cuda_context & ctx,
        const ggml_tensor * v_base, const ggml_tensor * v_cur,
        const ggml_tensor * s_base, const ggml_tensor * s_cur,
        const ggml_tensor * idxs,
        ggml_tensor * dst,
        int64_t D, int64_t R_half, int64_t B,
        float pad_v, float pad_s, bool split_overlap) {
    const int64_t N0 = v_base->ne[1];
    const int64_t N1 = v_cur->ne[1];
    const int64_t R  = split_overlap ? (2 * R_half) : R_half;
    if (R >= 32) {
        const dim3 grid((unsigned int) ((D + 15) / 16), (unsigned int) B, 1);
        const dim3 block(16, 16, 1);
        const ggml_cuda_kernel_launch_params lp(grid, block, 0, ctx.stream());
        ggml_cuda_kernel_launch(softmax_pool_dim1_indexed_par_f32, lp,
                (const float *) v_base->data, (const float *) v_cur->data,
                (const float *) s_base->data, (const float *) s_cur->data,
                (const int32_t *) idxs->data, (float *) dst->data,
                D, R_half, B, N0, N1,
                (int64_t) (v_base->nb[1] / sizeof(float)), (int64_t) (v_cur->nb[1] / sizeof(float)),
                (int64_t) (s_base->nb[1] / sizeof(float)), (int64_t) (s_cur->nb[1] / sizeof(float)),
                pad_v, pad_s, split_overlap);
        return;
    }
    const int bs = 256;
    const dim3 grid((unsigned int) ((D * B + bs - 1) / bs), 1, 1);
    const ggml_cuda_kernel_launch_params lp(grid, dim3(bs, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(softmax_pool_dim1_indexed_f32, lp,
            (const float *) v_base->data, (const float *) v_cur->data,
            (const float *) s_base->data, (const float *) s_cur->data,
            (const int32_t *) idxs->data, (float *) dst->data,
            D, R_half, B, N0, N1,
            (int64_t) (v_base->nb[1] / sizeof(float)), (int64_t) (v_cur->nb[1] / sizeof(float)),
            (int64_t) (s_base->nb[1] / sizeof(float)), (int64_t) (s_cur->nb[1] / sizeof(float)),
            pad_v, pad_s, split_overlap);
}

static __global__ void gather_scatter_rows_f32(
        const float * __restrict__ src0, float * __restrict__ dst0,
        const int32_t * __restrict__ sidx0, const int64_t * __restrict__ didx0,
        int64_t src0_s1, int64_t dst0_s1,
        const float * __restrict__ src1, float * __restrict__ dst1,
        const int32_t * __restrict__ sidx1, const int64_t * __restrict__ didx1,
        int64_t src1_s1, int64_t dst1_s1,
        int64_t ne0, int64_t n_rows, int n_pairs) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total_per_pair = ne0 * n_rows;
    if (tid >= total_per_pair * n_pairs) {
        return;
    }
    const int p       = (int) (tid / total_per_pair);
    const int64_t rem = tid - (int64_t) p * total_per_pair;
    const int64_t r   = rem / ne0;
    const int64_t c   = rem - r * ne0;
    if (p == 0) {
        dst0[didx0[r] * dst0_s1 + c] = src0[(int64_t) sidx0[r] * src0_s1 + c];
    } else {
        dst1[didx1[r] * dst1_s1 + c] = src1[(int64_t) sidx1[r] * src1_s1 + c];
    }
}

void ggml_cuda_op_gather_scatter_rows(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, ggml_tensor * dst0,
        const ggml_tensor * sidx0, const ggml_tensor * didx0,
        const ggml_tensor * src1, ggml_tensor * dst1,
        const ggml_tensor * sidx1, const ggml_tensor * didx1) {
    const int64_t ne0    = src0->ne[0];
    const int64_t n_rows = sidx0->ne[0];
    const int n_pairs    = (src1 != nullptr) ? 2 : 1;
    const int64_t total  = ne0 * n_rows * n_pairs;
    const int bs = 256;
    const dim3 grid((unsigned int) ((total + bs - 1) / bs), 1, 1);
    const ggml_cuda_kernel_launch_params lp(grid, dim3(bs, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(gather_scatter_rows_f32, lp,
            (const float *) src0->data, (float *) dst0->data,
            (const int32_t *) sidx0->data, (const int64_t *) didx0->data,
            (int64_t) (src0->nb[1] / sizeof(float)), (int64_t) (dst0->nb[1] / sizeof(float)),
            src1 ? (const float *) src1->data : nullptr, dst1 ? (float *) dst1->data : nullptr,
            sidx1 ? (const int32_t *) sidx1->data : nullptr, didx1 ? (const int64_t *) didx1->data : nullptr,
            src1 ? (int64_t) (src1->nb[1] / sizeof(float)) : 0, dst1 ? (int64_t) (dst1->nb[1] / sizeof(float)) : 0,
            ne0, n_rows, n_pairs);
}

static __global__ void get_rows_add_f32(
        const float * __restrict__ table, const int32_t * __restrict__ idxs,
        const float * __restrict__ other, float * __restrict__ dst,
        int64_t ne0, int64_t n_rows, int64_t tbl_s1) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= ne0 * n_rows) {
        return;
    }
    const int64_t r = tid / ne0;
    const int64_t c = tid - r * ne0;
    dst[tid] = other[tid] + table[(int64_t) idxs[r] * tbl_s1 + c];
}

void ggml_cuda_op_get_rows_add(ggml_backend_cuda_context & ctx,
        const ggml_tensor * table, const ggml_tensor * idxs,
        const ggml_tensor * other, ggml_tensor * dst) {
    const int64_t ne0    = dst->ne[0];
    const int64_t n_rows = dst->ne[1];
    const int64_t total  = ne0 * n_rows;
    const int bs = 256;
    const dim3 grid((unsigned int) ((total + bs - 1) / bs), 1, 1);
    const ggml_cuda_kernel_launch_params lp(grid, dim3(bs, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(get_rows_add_f32, lp,
            (const float *) table->data, (const int32_t *) idxs->data,
            (const float *) other->data, (float *) dst->data,
            ne0, n_rows, (int64_t) (table->nb[1] / sizeof(float)));
}
