#include "common.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_f32(const float * src0_ptr, const float * src1_ptr,
                                    const float * bias_ptr,
                                    const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                    float * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                    const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                               const int src1_nb1, float * __restrict__ dst, const int dst_nb0,
                                               const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = x_block[row * stride_x + col];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                              const int src0_nb2, const int src1_nb1, float * dst, const int dst_nb0, const int dst_nb1,
                              const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    }
}

// Fused CONCAT(past, xin) + state CPY(tail->cell) + SSM_CONV(d_conv=4, n_t=1..4) [+ SILU]
// NOTE: past and state_dst may alias identically (in-place conv state); omit __restrict__ on both.
template <bool apply_silu, int n_t>
static __global__ void ssm_conv_state_d4_f32(
        const float * past, const int64_t past_s1, const int64_t past_s2,
        const float * __restrict__ xin, const int64_t xin_s0, const int64_t xin_s1, const int64_t xin_s2,
        const float * __restrict__ w,   const int64_t w_s1,
        float * state_dst,  const int64_t state_s1,
        float * __restrict__ out,       const int64_t out_s1, const int64_t out_s2,
        const int64_t C) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t s = blockIdx.y;
    if (c >= C) {
        return;
    }

    float v[3 + n_t];
    const float * p = past + s * past_s2 + c * past_s1;
    v[0] = p[0];
    v[1] = p[1];
    v[2] = p[2];

    const float * x = xin + s * xin_s2 + c * xin_s1;
#pragma unroll
    for (int t = 0; t < n_t; ++t) {
        v[3 + t] = x[t * xin_s0];
    }

    float * st = state_dst + s * state_s1 + c * 3;
    st[0] = v[n_t + 0];
    st[1] = v[n_t + 1];
    st[2] = v[n_t + 2];

    const float * wc = w + c * w_s1;
    const float w0 = wc[0];
    const float w1 = wc[1];
    const float w2 = wc[2];
    const float w3 = wc[3];

    float * y = out + s * out_s2 + c;
#pragma unroll
    for (int t = 0; t < n_t; ++t) {
        float sumf = v[t + 0] * w0 + v[t + 1] * w1 + v[t + 2] * w2 + v[t + 3] * w3;
        y[t * out_s1] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

void ggml_cuda_op_ssm_conv_state_d4(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * past, const ggml_tensor * xin, const ggml_tensor * w,
        ggml_tensor * cell, ggml_tensor * out, bool apply_silu) {
    const int64_t n_t = xin->ne[0];
    const int64_t C   = xin->ne[1];
    const int64_t S   = xin->ne[2];
    constexpr int threads = 128;
    const dim3 blocks((C + threads - 1) / threads, S, 1);

    auto launch = [&](auto silu_tag, auto nt_tag) {
        ssm_conv_state_d4_f32<decltype(silu_tag)::value, decltype(nt_tag)::value><<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) past->data, past->nb[1] / sizeof(float), past->nb[2] / sizeof(float),
            (const float *) xin->data,  xin->nb[0]  / sizeof(float), xin->nb[1]  / sizeof(float), xin->nb[2]  / sizeof(float),
            (const float *) w->data,    w->nb[1]    / sizeof(float),
            (float *) cell->data,       cell->nb[1] / sizeof(float),
            (float *) out->data,        out->nb[1]  / sizeof(float), out->nb[2]  / sizeof(float), C);
    };
    auto dispatch_nt = [&](auto silu_tag) {
        switch (n_t) {
            case 1: launch(silu_tag, std::integral_constant<int, 1>{}); break;
            case 2: launch(silu_tag, std::integral_constant<int, 2>{}); break;
            case 3: launch(silu_tag, std::integral_constant<int, 3>{}); break;
            case 4: launch(silu_tag, std::integral_constant<int, 4>{}); break;
            case 5: launch(silu_tag, std::integral_constant<int, 5>{}); break;
            case 6: launch(silu_tag, std::integral_constant<int, 6>{}); break;
            case 7: launch(silu_tag, std::integral_constant<int, 7>{}); break;
            case 8: launch(silu_tag, std::integral_constant<int, 8>{}); break;
            default: GGML_ABORT("unsupported n_t in ggml_cuda_op_ssm_conv_state_d4");
        }
    };
    if (apply_silu) { dispatch_nt(std::true_type{}); } else { dispatch_nt(std::false_type{}); }
}

// Fused replay GET_ROWS(hist, win_cols) + CONCAT(dim=1) + CPY(tail->hist_dst) + CONT(TRANSPOSE) + SSM_CONV(d_conv=4) [+ SILU]
// NOTE: hist and hist_dst may alias identically (in-place conv state); omit __restrict__ on both.
template <bool apply_silu, int kNT>
static __global__ void ssm_conv_state_replay_d4_f32(
        const float * hist,     const int64_t hist_s1, const int64_t hist_s2,
        const int32_t * __restrict__ win_cols, const int64_t win_s1,
        const float * __restrict__ xin, const int64_t xin_s1, const int64_t xin_s2,
        const float * __restrict__ w,   const int64_t w_s1,
        float * hist_dst,       const int64_t dst_s1,  const int64_t dst_s2,
        float * __restrict__ out,       const int64_t out_s1,  const int64_t out_s2,
        const int64_t C, const int n_t_rt, const int n_dst_rt, const int shift_rt) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t s = blockIdx.y;
    if (c >= C) {
        return;
    }

    const int32_t * wc_idx = win_cols + s * win_s1;
    const float * hs = hist + s * hist_s2 + c;
    const float * x  = xin  + s * xin_s2  + c;
    float * hd       = hist_dst + s * dst_s2 + c;
    const float * wc = w + c * w_s1;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float * y = out + s * out_s2 + c;

    if constexpr (kNT == 1) {
        const float v0 = hs[wc_idx[0] * hist_s1];
        const float v1 = hs[wc_idx[1] * hist_s1];
        const float v2 = hs[wc_idx[2] * hist_s1];
        const float v3 = x[0];

        hd[0 * dst_s1] = v1;
        hd[1 * dst_s1] = v2;
        hd[2 * dst_s1] = v3;

        const float sumf = v0 * w0 + v1 * w1 + v2 * w2 + v3 * w3;
        y[0] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    } else {
        float v[3 + 16];
        v[0] = hs[wc_idx[0] * hist_s1];
        v[1] = hs[wc_idx[1] * hist_s1];
        v[2] = hs[wc_idx[2] * hist_s1];
        for (int t = 0; t < n_t_rt; ++t) {
            v[3 + t] = x[t * xin_s1];
        }
        for (int j = 0; j < n_dst_rt; ++j) {
            hd[j * dst_s1] = v[shift_rt + j];
        }
        for (int t = 0; t < n_t_rt; ++t) {
            const float sumf = v[t + 0] * w0 + v[t + 1] * w1 + v[t + 2] * w2 + v[t + 3] * w3;
            y[t * out_s1] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
        }
    }
}

void ggml_cuda_op_ssm_conv_state_replay_d4(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * hist, const ggml_tensor * win_cols, const ggml_tensor * xin,
        const ggml_tensor * w, ggml_tensor * hist_dst, ggml_tensor * out, int shift, bool apply_silu) {
    const int64_t C     = xin->ne[0];
    const int     n_t   = (int) xin->ne[1];
    const int64_t S     = xin->ne[2];
    const int     n_dst = (int) hist_dst->ne[1];
    constexpr int threads = 128;
    const dim3 blocks((C + threads - 1) / threads, S, 1);

    auto launch = [&](auto silu_tag, auto nt_tag) {
        ssm_conv_state_replay_d4_f32<decltype(silu_tag)::value, decltype(nt_tag)::value><<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) hist->data,        hist->nb[1]     / sizeof(float),   hist->nb[2]     / sizeof(float),
            (const int32_t *) win_cols->data,  win_cols->nb[1] / sizeof(int32_t),
            (const float *) xin->data,         xin->nb[1]      / sizeof(float),   xin->nb[2]      / sizeof(float),
            (const float *) w->data,           w->nb[1]        / sizeof(float),
            (float *) hist_dst->data,          hist_dst->nb[1] / sizeof(float),   hist_dst->nb[2] / sizeof(float),
            (float *) out->data,               out->nb[1]      / sizeof(float),   out->nb[2]      / sizeof(float),
            C, n_t, n_dst, shift);
    };
    const bool fast1 = (n_t == 1 && n_dst == 3 && shift == 1);
    if (apply_silu) {
        if (fast1) { launch(std::true_type{}, std::integral_constant<int, 1>{}); }
        else       { launch(std::true_type{}, std::integral_constant<int, 0>{}); }
    } else {
        if (fast1) { launch(std::false_type{}, std::integral_constant<int, 1>{}); }
        else       { launch(std::false_type{}, std::integral_constant<int, 0>{}); }
    }
}
