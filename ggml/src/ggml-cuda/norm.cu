#include "norm.cuh"
#include "convert.cuh"
#include <cstdint>

template <int block_size, bool do_multiply = false, bool do_add = false>
static __global__ void norm_f32(const float * x,
                                float *       dst,
                                const int     ncols,
                                const int     nchannels,
                                const int     nsamples,
                                const int64_t stride_row,
                                const int64_t stride_channel,
                                const int64_t stride_sample,
                                const float   eps,
                                const float * mul,
                                const float * add) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float2 s_sum2[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float2 mean_var = make_float2(0.0f, 0.0f);

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                mean_var.x += xi;
                mean_var.y += xi * xi;
            }

            // sum up partial sums
            mean_var = block_reduce<block_reduce_method::SUM, block_size>(mean_var, s_sum2);

            const float mean = mean_var.x / ncols;
            const float var = mean_var.y / ncols - mean * mean;
            const float inv_std = rsqrtf(var + eps);

            for (int col = tid; col < ncols; col += block_size) {
                float v = (xc[col] - mean) * inv_std;
                if constexpr (do_multiply) {
                    v *= mul[col];
                }
                if constexpr (do_add) {
                    v += add[col];
                }
                dstc[col] = v;
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum2 across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size>
static __global__ void group_norm_f32(const float * x, float * dst, const int group_size, const int ne_elements, const float eps) {
    // blockIdx.x: num_groups idx
    // threadIdx.x: block_size idx
    const int start =     blockIdx.x*group_size + threadIdx.x;
    const int end   = min(blockIdx.x*group_size + group_size,  ne_elements);

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        const float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum + 32);

    const float variance = tmp / group_size;
    const float scale = rsqrtf(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename T>
static __device__ __forceinline__ float4 rms_norm_load4(const T * x, const int i) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

template <typename T>
static __device__ __forceinline__ void rms_norm_store4(T * dst, const int i, const float4 r) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        const __align__(8) nv_bfloat16 v[4] = {
            ggml_cuda_cast<nv_bfloat16>(r.x), ggml_cuda_cast<nv_bfloat16>(r.y), ggml_cuda_cast<nv_bfloat16>(r.z), ggml_cuda_cast<nv_bfloat16>(r.w) };
        ggml_cuda_memcpy_1<sizeof(v)>(dst + 4*i, v);
    } else {
        ((float4 *) dst)[i] = r;
    }
}

// x and dst are float or nv_bfloat16, mul is float, add is float or the type of x
template <typename T, int block_size, int vpt, bool do_vec, bool do_multiply = false, bool do_add = false, bool do_scale = false, typename T_add = float>
static __global__ void rms_norm_f32(const T *     x,
                                    T *           dst,
                                    const int     ncols,
                                    const int     nchannels,
                                    const int     nsamples,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const T_add * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float   scale_out            = 1.0f) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const T * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            T       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            [[maybe_unused]] const float * mulc = nullptr;
            if constexpr (do_multiply) {
                const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
                const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
                const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
                mulc = mul + mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
            }

            [[maybe_unused]] const T_add * addc = nullptr;
            if constexpr (do_add) {
                const int add_row     = fastmodulo(row, add_nrows_packed);
                const int add_channel = fastmodulo(channel, add_nchannels_packed);
                const int add_sample  = fastmodulo(sample, add_nsamples_packed);
                addc = add + add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
            }

            if constexpr (do_vec) {
                const int      ncols4 = ncols / 4;
                const float4 * mul4   = (const float4 *) mulc;

                float4 xs[vpt];
                float  tmp = 0.0f;

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        xs[k] = rms_norm_load4(xc, i);
                        tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
                    }
                }
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
                const float scale = rsqrtf(tmp / ncols + eps);

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
                        if constexpr (do_multiply) {
                            const float4 m = mul4[i];
                            r.x *= m.x;
                            r.y *= m.y;
                            r.z *= m.z;
                            r.w *= m.w;
                        }
                        if constexpr (do_add) {
                            const float4 a = rms_norm_load4(addc, i);
                            r.x += a.x;
                            r.y += a.y;
                            r.z += a.z;
                            r.w += a.w;
                        }
                        if constexpr (do_scale) {
                            r.x *= scale_out;
                            r.y *= scale_out;
                            r.z *= scale_out;
                            r.w *= scale_out;
                        }
                        rms_norm_store4(dstc, i, r);
                    }
                }
            } else {
                float tmp = 0.0f; // partial sum for thread in warp

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = ggml_cuda_cast<float>(xc[col]);
                    tmp += xi * xi;
                }

                // sum up partial sums
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

                const float mean = tmp / ncols;
                const float scale = rsqrtf(mean + eps);

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = ggml_cuda_cast<float>(xc[col]);
                    if constexpr (do_multiply && do_add) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        const int add_col = fastmodulo(col, add_ncols_packed);
                        dstc[col]         = ggml_cuda_cast<T>(scale * xi * mulc[mul_col] + ggml_cuda_cast<float>(addc[add_col]));
                    } else if constexpr (do_multiply) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        dstc[col]         = ggml_cuda_cast<T>(scale * xi * mulc[mul_col]);
                    } else if constexpr (do_scale) {
                        dstc[col] = ggml_cuda_cast<T>(scale_out * (scale * xi));
                    } else {
                        dstc[col] = ggml_cuda_cast<T>(scale * xi);
                    }
                }
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size>
static __global__ void rms_norm_back_f32(
        const float * grad, const float * xf, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    grad += int64_t(row)*ncols;
    xf   += int64_t(row)*ncols;
    dst  += int64_t(row)*ncols;

    float sum_xx = 0.0f; // sum for squares of x, equivalent to forward pass
    float sum_xg = 0.0f; // sum for x * gradient, needed because RMS norm mixes inputs

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xfi = xf[col];
        sum_xx += xfi * xfi;
        sum_xg += xfi * grad[col];
    }

    // sum up partial sums
    sum_xx = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xx);
    sum_xg = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xg);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum_xx[32];
        __shared__ float s_sum_xg[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum_xx[warp_id] = sum_xx;
            s_sum_xg[warp_id] = sum_xg;
        }
        __syncthreads();

        sum_xx = s_sum_xx[lane_id];
        sum_xx = warp_reduce_sum(sum_xx);

        sum_xg = s_sum_xg[lane_id];
        sum_xg = warp_reduce_sum(sum_xg);
    }

    const float mean_eps = sum_xx / ncols + eps;
    const float sum_eps  = sum_xx + ncols*eps;

    const float scale_grad = rsqrtf(mean_eps);
    const float scale_x    = -scale_grad * sum_xg/sum_eps;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale_grad*grad[col] + scale_x*xf[col];
    }
}

// template <int block_size>
// static __global__ void l2_norm_f32(const float * x, float * dst, const int ncols, const float eps) {
//     const int row = blockIdx.x*blockDim.y + threadIdx.y;
//     const int tid = threadIdx.x;

//     float tmp = 0.0f; // partial sum for thread in warp

//     for (int col = tid; col < ncols; col += block_size) {
//         const float xi = x[row*ncols + col];
//         tmp += xi * xi;
//     }

//     // sum up partial sums
//     tmp = warp_reduce_sum(tmp);
//     if (block_size > WARP_SIZE) {
//         __shared__ float s_sum[32];
//         int warp_id = threadIdx.x / WARP_SIZE;
//         int lane_id = threadIdx.x % WARP_SIZE;
//         if (lane_id == 0) {
//             s_sum[warp_id] = tmp;
//         }
//         __syncthreads();
//         tmp = s_sum[lane_id];
//         tmp = warp_reduce_sum(tmp);
//     }

//     // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
//     const float scale = rsqrtf(fmaxf(tmp, eps * eps));

//     for (int col = tid; col < ncols; col += block_size) {
//         dst[row*ncols + col] = scale * x[row*ncols + col];
//     }
// }

template <int block_size>
static __global__ void l2_norm_f32(
        const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f; // partial sum for thread in warp

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                tmp += xi * xi;
            }

            // sum up partial sums
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
            const float scale = rsqrtf(fmaxf(tmp, eps * eps));

            for (int col = tid; col < ncols; col += block_size) {
                dstc[col] = scale * xc[col];
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

// l2_norm with an optional per-column weight before it and SCALE (+ an optional MUL by a per-channel/sample factor) after it,
// with the reduction of l2_norm_f32
template <int block_size, bool has_w, bool has_f>
static __global__ void l2_clip_f32(
        const float * x, const float * w, const float * f, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample, const float eps, const float scale, const float bias) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            const float * wc   = has_w ? w + sample*w_stride_sample + channel*w_stride_channel + row*w_stride_row : nullptr;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = has_w ? xc[col]*wc[col] : xc[col];
                tmp += xi * xi;
            }

            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            const float l2 = rsqrtf(fmaxf(tmp, eps * eps));
            const float fc = has_f ? f[sample*f_stride_sample + channel*f_stride_channel] : 1.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = has_w ? xc[col]*wc[col] : xc[col];
                const float yi = scale*(l2*xi) + bias;
                dstc[col] = has_f ? yi*fc : yi;
            }

            if constexpr (block_size > WARP_SIZE) {
                __syncthreads();
            }
        }
    }
}

template <bool do_multiply = false, bool do_add = false>
static void norm_f32_cuda(const float * x,
                          float *       dst,
                          const int     ncols,
                          const int     nrows,
                          const int     nchannels,
                          const int     nsamples,
                          const int64_t stride_row,
                          const int64_t stride_channel,
                          const int64_t stride_sample,
                          const float   eps,
                          cudaStream_t  stream,
                          const float * mul = nullptr,
                          const float * add = nullptr) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (do_multiply && ncols <= 2048) {
        const dim3 block_dims(256, 1, 1);
        norm_f32<256, do_multiply, do_add><<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    } else if (!do_multiply && ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE, do_multiply, do_add><<<blocks_num, block_dims, 0, stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024, do_multiply, do_add><<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    }
}

static void group_norm_f32_cuda(
        const float * x, float * dst, const int num_groups, const float eps, const int group_size, const int ne_elements, cudaStream_t stream) {
    if (group_size < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        group_norm_f32<WARP_SIZE><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        group_norm_f32<1024><<<num_groups, block_dims, block_dims.x > WARP_SIZE ? 2 * 32 * sizeof(float): 0, stream>>>(x, dst, group_size, ne_elements, eps);
    }
}

#define RMS_NORM_LAUNCH(BLOCK_SIZE, VPT, VEC) \
    do { \
        const dim3 block_dims(BLOCK_SIZE, 1, 1); \
        const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream }; \
        ggml_cuda_kernel_launch(rms_norm_f32<T, BLOCK_SIZE, VPT, VEC, do_multiply, do_add, do_scale, T_add>, launch_params, \
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, \
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, \
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, \
            add, add_stride_row, add_stride_channel, add_stride_sample, \
            add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, scale_out); \
    } while (0)

template <bool do_multiply, bool do_add, bool do_scale, typename T_add = float, typename T>
static void rms_norm_f32_dispatch(
        const dim3     blocks_num,
        const ggml_tensor * x_t,   T * dst,       const int ncols, const int nchannels, const int nsamples,
        const int64_t  stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps,
        const ggml_tensor * mul_t, const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const uint3    mul_ncols_packed, const uint3 mul_nrows_packed, const uint3 mul_nchannels_packed, const uint3 mul_nsamples_packed,
        const ggml_tensor * add_t, const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
        const uint3    add_ncols_packed, const uint3 add_nrows_packed, const uint3 add_nchannels_packed, const uint3 add_nsamples_packed,
        cudaStream_t   stream, const float scale_out = 1.0f) {
    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");

    const T     * x   = (const T *) x_t->data;
    const float * mul = mul_t ? (const float *) mul_t->data : nullptr;
    const T_add * add = add_t ? (const T_add *) add_t->data : nullptr;

    // dst is written at row * ncols, i.e. always at a multiple of ncols, so only its base needs checking here
    bool vec = ncols % 4 == 0 && ncols > 0 && ((uintptr_t) dst % (4*sizeof(T))) == 0;
    vec = vec && ggml_cuda_is_aligned(x_t, 4*sizeof(T));
    if constexpr (do_multiply) {
        vec = vec && mul_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(mul_t, 16);
    }
    if constexpr (do_add) {
        vec = vec && add_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(add_t, 4*sizeof(T_add));
    }

    const int n4 = ncols / 4;
    if (vec) {
        if (n4 <= 32) {
            RMS_NORM_LAUNCH(32,   1, true);
        } else if (n4 <= 128) {
            RMS_NORM_LAUNCH(128,  1, true);
        } else if (n4 <= 256) {
            RMS_NORM_LAUNCH(256,  1, true);
        } else if (n4 <= 512) {
            RMS_NORM_LAUNCH(512,  1, true);
        } else if (n4 <= 1024) {
            RMS_NORM_LAUNCH(1024, 1, true);
        } else if (n4 <= 4096) {
            RMS_NORM_LAUNCH(1024, 4, true);
        } else {
            RMS_NORM_LAUNCH(1024, 1, false);
        }
    } else if (ncols < 1024) {
        RMS_NORM_LAUNCH(256,  1, false);
    } else {
        RMS_NORM_LAUNCH(1024, 1, false);
    }
}
#undef RMS_NORM_LAUNCH

template <bool do_scale = false, typename T>
static void rms_norm_f32_cuda(
        const ggml_tensor * x_t, T * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream,
        const float scale_out = 1.0f) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    rms_norm_f32_dispatch</*do_multiply*/false, /*do_add*/false, do_scale>(
        blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        stream, scale_out);
}

template <typename T>
static void rms_norm_mul_f32_cuda(const ggml_tensor * x_t,
                                  const ggml_tensor * mul_t,
                                  const ggml_tensor * add_t,
                                  T                 * dst,
                                  const int      ncols,
                                  const int      nrows,
                                  const int      nchannels,
                                  const int      nsamples,
                                  const int64_t  stride_row,
                                  const int64_t  stride_channel,
                                  const int64_t  stride_sample,
                                  const int64_t  mul_stride_row,
                                  const int64_t  mul_stride_channel,
                                  const int64_t  mul_stride_sample,
                                  const uint32_t mul_ncols,
                                  const uint32_t mul_nrows,
                                  const uint32_t mul_nchannels,
                                  const uint32_t mul_nsamples,
                                  const int64_t  add_stride_row,
                                  const int64_t  add_stride_channel,
                                  const int64_t  add_stride_sample,
                                  const uint32_t add_ncols,
                                  const uint32_t add_nrows,
                                  const uint32_t add_nchannels,
                                  const uint32_t add_nsamples,
                                  const float    eps,
                                  cudaStream_t   stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (mul_t == nullptr) {
        rms_norm_f32_cuda(x_t, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return;
    }
    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
    const uint3 zero_packed          = make_uint3(0, 0, 0);

    if (add_t == nullptr) {
        rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/false, /*do_scale*/false>(
            blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
            mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            nullptr, 0, 0, 0, zero_packed, zero_packed, zero_packed, zero_packed, stream);
    } else {
        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        // the add operand is F32 or has the type of x (e.g. a BF16 residual)
        if (add_t->type == GGML_TYPE_F32) {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, float>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
        } else {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, T>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
        }
    }
}

// calls launch with the data of dst as float * or nv_bfloat16 *, the output types of the RMS_NORM kernels
template <typename F>
static void rms_norm_launch_typed(ggml_tensor * dst, const F & launch) {
    if (dst->type == GGML_TYPE_BF16) {
        launch((nv_bfloat16 *) dst->data);
    } else {
        launch((float *) dst->data);
    }
}

static void rms_norm_back_f32_cuda(const float * grad, const float * xf, float * dst, const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        rms_norm_back_f32<WARP_SIZE><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_back_f32<1024><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    }
}

static void l2_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<WARP_SIZE>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<1024>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    }
}

template <bool has_w, bool has_f>
static void l2_clip_f32_cuda(
        const float * x, const float * w, const float * f, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample, const float eps, const float scale, const float bias, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(WARP_SIZE, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(l2_clip_f32<WARP_SIZE, has_w, has_f>, params, x, w, f, dst, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias);
    } else {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(1024, 1, 1), 32 * sizeof(float), stream);
        ggml_cuda_kernel_launch(l2_clip_f32<1024, has_w, has_f>, params, x, w, f, dst, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias);
    }
}

void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_are_same_shape(x, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, x, ne);
    GGML_TENSOR_LOCALS(size_t,  nb0, x, nb);

    // broadcast dimensions of w and f have a stride of 0
    auto bcast_stride = [](const ggml_tensor * t, int dim) -> int64_t {
        return t->ne[dim] == 1 ? 0 : (int64_t) (t->nb[dim]/sizeof(float));
    };

    const int64_t ws1 = w ? bcast_stride(w, 1) : 0;
    const int64_t ws2 = w ? bcast_stride(w, 2) : 0;
    const int64_t ws3 = w ? bcast_stride(w, 3) : 0;
    const int64_t fs2 = f ? bcast_stride(f, 2) : 0;
    const int64_t fs3 = f ? bcast_stride(f, 3) : 0;

    const float * x_d = (const float *) x->data;
    const float * w_d = w ? (const float *) w->data : nullptr;
    const float * f_d = f ? (const float *) f->data : nullptr;
    float       * d_d = (float *) dst->data;

    const float eps = ggml_get_op_params_f32(l2_norm, 0);
    const float s   = ggml_get_op_params_f32(scale, 0);
    const float b   = ggml_get_op_params_f32(scale, 1);

    const int64_t s01 = nb01/sizeof(float);
    const int64_t s02 = nb02/sizeof(float);
    const int64_t s03 = nb03/sizeof(float);

    cudaStream_t stream = ctx.stream();

    if (w && f) {
        l2_clip_f32_cuda<true,  true >(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (w) {
        l2_clip_f32_cuda<true,  false>(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (f) {
        l2_clip_f32_cuda<false, true >(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else {
        l2_clip_f32_cuda<false, false>(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul, ggml_tensor * add) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float *             dst_d  = (float *) (add ? add : mul ? mul : dst)->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    if (mul) {
        const ggml_tensor * weight   = mul->src[0] == dst ? mul->src[1] : mul->src[0];
        const float *       weight_d = (const float *) weight->data;
        if (add) {
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            norm_f32_cuda<true, true>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, weight_d,
                                      (const float *) bias->data);
        } else {
            norm_f32_cuda<true, false>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, weight_d);
        }
    } else {
        norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    }
}

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_cuda(src0_d, dst_d, num_groups * src0->ne[3], eps, group_size, ggml_nelements(src0), stream);
}

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == src0->type);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_launch_typed(dst, [&](auto * dst_d) {
        rms_norm_f32_cuda(src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    });
}

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor) {
    const ggml_tensor * src0   = dst->src[0];
    float *             dst_d  = (float *) scale_tensor->data;
    cudaStream_t        stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_tensor->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    float scale;
    memcpy(&scale, (const float *) scale_tensor->op_params + 0, sizeof(float));

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda<true>(src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, scale);
}

template <int block_size>
static __global__ void rms_norm_mul_q8_1_f32(
        const float * __restrict__ x,
        const float * __restrict__ w,
        float * __restrict__       dst,
        block_q8_1 * __restrict__  q8_1_dst,
        const int                  ncols,
        const int                  mul_nrows,
        const float                eps) {
    const int row    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int ncols4 = ncols >> 2;
    const int w_row  = (mul_nrows > 1) ? (row % mul_nrows) : 0;

    const float4 * x4 = (const float4 *) (x   + (int64_t) row   * ncols);
    const float4 * w4 = (const float4 *) (w   + (int64_t) w_row * ncols);
    float4       * d4 = (float4 *)       (dst + (int64_t) row   * ncols);

    const bool single_pass = (ncols4 <= block_size);
    float4 x_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float tmp = 0.0f;
    for (int i = tid; i < ncols4; i += block_size) {
        const float4 xv = x4[i];
        if (single_pass) {
            x_reg = xv;
        }
        tmp += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w;
    }
    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

    block_q8_1 * q8_row = q8_1_dst + (int64_t) row * (ncols / QK8_1);
    for (int i = tid; i < ncols4; i += block_size) {
        const float4 xv = single_pass ? x_reg : x4[i];
        const float4 wv = w4[i];
        const float4 nv = make_float4(scale * xv.x * wv.x, scale * xv.y * wv.y, scale * xv.z * wv.z, scale * xv.w * wv.w);
        d4[i] = nv;
        store_q8_1_float4(q8_row, i, nv);
    }
}

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float eps = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if(mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const int64_t total_rows = ne01 * ne02 * ne03;
    if (rms_norm_src->type == GGML_TYPE_F32 && mul_src->type == GGML_TYPE_F32 && mul_tensor->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(rms_norm_src) && ggml_is_contiguous(mul_src) && ggml_is_contiguous(mul_tensor) &&
        ne00 >= 256 && (ne00 % QK8_1 == 0) && (ne00 % MATRIX_ROW_PADDING == 0) && (ne00 % 4 == 0) &&
        mul_ncols == ne00 && mul_nchannels == 1 && mul_nsamples == 1 &&
        (mul_nrows == 1 || (mul_nrows == ne01 && ne02 == 1 && ne03 == 1)) &&
        total_rows >= 1 && total_rows <= 8) {
        const int64_t total_ne = ne00 * total_rows;
        const size_t q8_nbytes = (size_t) (total_ne / QK8_1) * sizeof(block_q8_1);
        const int q8_slot = ctx.pick_q8_1_cache_slot(mul_tensor->data);
        block_q8_1 * q8_1_d = (block_q8_1 *) ctx.ensure_q8_1_cache_buf(q8_nbytes, stream, q8_slot);
        if (q8_1_d != nullptr) {
            const float * x_d = (const float *) rms_norm_src->data;
            const float * w_d = (const float *) mul_src->data;
            float       * d_d = (float *)       mul_tensor->data;
            if (ne00 <= 1024) {
                constexpr int bs = 256;
                const size_t shmem = (bs / WARP_SIZE) * sizeof(float);
                rms_norm_mul_q8_1_f32<bs><<<(unsigned int) total_rows, bs, shmem, stream>>>(
                    x_d, w_d, d_d, q8_1_d, (int) ne00, mul_nrows, eps);
            } else if (ne00 <= 2048) {
                constexpr int bs = 512;
                const size_t shmem = (bs / WARP_SIZE) * sizeof(float);
                rms_norm_mul_q8_1_f32<bs><<<(unsigned int) total_rows, bs, shmem, stream>>>(
                    x_d, w_d, d_d, q8_1_d, (int) ne00, mul_nrows, eps);
            } else {
                constexpr int bs = 1024;
                const size_t shmem = (bs / WARP_SIZE) * sizeof(float);
                rms_norm_mul_q8_1_f32<bs><<<(unsigned int) total_rows, bs, shmem, stream>>>(
                    x_d, w_d, d_d, q8_1_d, (int) ne00, mul_nrows, eps);
            }
            auto & cache = ctx.q8_1_cache[ctx.curr_stream_no][q8_slot];
            cache.src_data        = mul_tensor->data;
            cache.src_nbytes      = ggml_nbytes(mul_tensor);
            cache.src_type        = mul_tensor->type;
            cache.ne10            = mul_tensor->ne[0];
            cache.ne11            = mul_tensor->ne[1];
            cache.ne12            = mul_tensor->ne[2];
            cache.ne13            = mul_tensor->ne[3];
            cache.s11             = mul_tensor->nb[1] / sizeof(float);
            cache.s12             = mul_tensor->nb[2] / sizeof(float);
            cache.s13             = mul_tensor->nb[3] / sizeof(float);
            cache.ne10_padded     = mul_tensor->ne[0];
            cache.flat_ne         = total_ne;
            cache.valid           = true;
            cache.populated_in_op = true;
            ctx.q8_1_cache_mru[ctx.curr_stream_no] = q8_slot;
            return;
        }
    }

    rms_norm_launch_typed(mul_tensor, [&](auto * dst_d) {
        rms_norm_mul_f32_cuda(rms_norm_src, mul_src, nullptr, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ 0, 0, 0,
                              0, 0, 0, 0,
                              eps, stream);
    });
}

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float               eps          = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const ggml_tensor * add_src = nullptr;

    if (add_tensor->src[0] == mul_tensor) {
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(add_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(add_src->type == GGML_TYPE_F32 || add_src->type == rms_norm_src->type);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;

    const int add_ncols     = add_src->ne[0];
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    rms_norm_launch_typed(add_tensor, [&](auto * dst_d) {
        rms_norm_mul_f32_cuda(rms_norm_src, mul_src, add_src, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ add_s01, add_s02, add_s03,
                              add_ncols, add_nrows, add_nchannels, add_nsamples,
                              eps, stream);
    });
}

template <int block_size, bool do_vec>
static __global__ void add_rms_norm_mul_f32(
        const float * __restrict__ a,
        const float * __restrict__ b,
        const float * __restrict__ w,
        float * __restrict__ res_dst,
        float * __restrict__ norm_dst,
        block_q8_1 * __restrict__ q8_1_dst,
        const int ncols,
        const float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t off = (int64_t) row * ncols;
    const float * ar = a + off;
    const float * br = b + off;
    float * rr = res_dst + off;
    float * nr = norm_dst + off;

    extern __shared__ float s_sum[];
    float tmp = 0.0f;

    if constexpr (do_vec) {
        const int ncols4 = ncols / 4;
        const float4 * a4 = (const float4 *) ar;
        const float4 * b4 = (const float4 *) br;
        float4 * r4 = (float4 *) rr;
        const bool single_pass = (ncols4 <= block_size);
        float4 s_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = tid; i < ncols4; i += block_size) {
            const float4 av = a4[i];
            const float4 bv = b4[i];
            const float4 s  = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
            r4[i] = s;
            if (single_pass) {
                s_reg = s;
            }
            tmp += s.x*s.x + s.y*s.y + s.z*s.z + s.w*s.w;
        }
        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
        const float scale = rsqrtf(tmp / ncols + eps);
        const float4 * w4 = (const float4 *) w;
        float4 * n4 = (float4 *) nr;
        block_q8_1 * q8_row = q8_1_dst ? (q8_1_dst + (int64_t) row * (ncols / QK8_1)) : nullptr;
        for (int i = tid; i < ncols4; i += block_size) {
            const float4 s  = single_pass ? s_reg : r4[i];
            const float4 wv = w4[i];
            const float4 nv = make_float4(scale * s.x * wv.x, scale * s.y * wv.y, scale * s.z * wv.z, scale * s.w * wv.w);
            n4[i] = nv;
            if (q8_row != nullptr) {
                store_q8_1_float4(q8_row, i, nv);
            }
        }
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            const float s = ar[col] + br[col];
            rr[col] = s;
            tmp += s * s;
        }
        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
        const float scale = rsqrtf(tmp / ncols + eps);
        for (int col = tid; col < ncols; col += block_size) {
            nr[col] = scale * rr[col] * w[col];
        }
    }
}

void ggml_cuda_op_add_rms_norm_mul_fused(ggml_backend_cuda_context & ctx,
                                         ggml_tensor *               add_node,
                                         ggml_tensor *               norm_node,
                                         ggml_tensor *               mul_node) {
    const ggml_tensor * a = add_node->src[0];
    const ggml_tensor * b = add_node->src[1];
    const ggml_tensor * w = (mul_node->src[0] == norm_node) ? mul_node->src[1] : mul_node->src[0];

    float eps = 0.0f;
    memcpy(&eps, norm_node->op_params, sizeof(float));

    const int ncols = (int) add_node->ne[0];
    const int nrows = (int) ggml_nrows(add_node);
    cudaStream_t stream = ctx.stream();

    const float * a_d = (const float *) a->data;
    const float * b_d = (const float *) b->data;
    const float * w_d = (const float *) w->data;
    float * res_d     = (float *) add_node->data;
    float * norm_d    = (float *) mul_node->data;

    const bool do_vec = (ncols % 4 == 0);
    block_q8_1 * q8_1_d = nullptr;
    int q8_slot = 0;
    const int64_t total_ne = (int64_t) ncols * nrows;
    if (do_vec && (ncols % QK8_1 == 0) && (ncols % MATRIX_ROW_PADDING == 0) && nrows <= 8) {
        const size_t q8_nbytes = (size_t) (total_ne / QK8_1) * sizeof(block_q8_1);
        q8_slot = ctx.pick_q8_1_cache_slot(mul_node->data);
        q8_1_d = (block_q8_1 *) ctx.ensure_q8_1_cache_buf(q8_nbytes, stream, q8_slot);
    }

    if (ncols < 1024) {
        constexpr int bs = 256;
        const size_t shmem = (bs / WARP_SIZE) * sizeof(float);
        if (do_vec) {
            add_rms_norm_mul_f32<bs, true><<<nrows, bs, shmem, stream>>>(a_d, b_d, w_d, res_d, norm_d, q8_1_d, ncols, eps);
        } else {
            add_rms_norm_mul_f32<bs, false><<<nrows, bs, shmem, stream>>>(a_d, b_d, w_d, res_d, norm_d, nullptr, ncols, eps);
        }
    } else if (do_vec && ncols <= 2048) {
        constexpr int bs = 512;
        const size_t shmem = (bs / WARP_SIZE) * sizeof(float);
        add_rms_norm_mul_f32<bs, true><<<nrows, bs, shmem, stream>>>(a_d, b_d, w_d, res_d, norm_d, q8_1_d, ncols, eps);
    } else {
        constexpr int bs = 1024;
        const size_t shmem = (bs / WARP_SIZE) * sizeof(float);
        if (do_vec) {
            add_rms_norm_mul_f32<bs, true><<<nrows, bs, shmem, stream>>>(a_d, b_d, w_d, res_d, norm_d, q8_1_d, ncols, eps);
        } else {
            add_rms_norm_mul_f32<bs, false><<<nrows, bs, shmem, stream>>>(a_d, b_d, w_d, res_d, norm_d, nullptr, ncols, eps);
        }
    }

    if (q8_1_d != nullptr) {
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
        cache.ne10_padded     = ncols;
        cache.flat_ne         = total_ne;
        cache.valid           = true;
        cache.populated_in_op = true;
        ctx.q8_1_cache_mru[ctx.curr_stream_no] = q8_slot;
    }
}

template <bool has_beta>
static __global__ void gdn_alpha_gate_f32(
        const float * __restrict__ a,
        const float * __restrict__ dt,
        const float * __restrict__ alog,
        float * __restrict__ dst,
        const float * __restrict__ b,
        float * __restrict__ beta_dst,
        const int ne0, const int ne1, const int ne2,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const int n_heads, const int n_total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_total) {
        return;
    }
    const int i0 = idx % ne0;
    const int t1 = idx / ne0;
    const int i1 = t1 % ne1;
    const int t2 = t1 / ne1;
    const int i2 = t2 % ne2;
    const int i3 = t2 / ne2;
    const int h  = idx % n_heads;
    const int64_t off = i0 + i1 * s1 + i2 * s2 + i3 * s3;

    if constexpr (has_beta) {
        beta_dst[idx] = 1.0f / (1.0f + expf(-b[off]));
    }
    const float x  = a[off] + dt[h];
    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
    dst[idx] = sp * alog[h];
}

void ggml_cuda_op_gdn_alpha_gate_fused(ggml_backend_cuda_context & ctx,
                                       const ggml_tensor *         a_src,
                                       const ggml_tensor *         dt_src,
                                       const ggml_tensor *         alog_src,
                                       ggml_tensor *               dst,
                                       const ggml_tensor *         b_src,
                                       ggml_tensor *               beta_dst) {
    const int n_total = (int) ggml_nelements(dst);
    const int n_heads = (int) dst->ne[0];
    const int ne0 = (int) a_src->ne[0];
    const int ne1 = (int) a_src->ne[1];
    const int ne2 = (int) a_src->ne[2];
    const int64_t s1 = a_src->nb[1] / sizeof(float);
    const int64_t s2 = a_src->nb[2] / sizeof(float);
    const int64_t s3 = a_src->nb[3] / sizeof(float);

    constexpr int bs = 128;
    const int nblocks = (n_total + bs - 1) / bs;
    if (b_src != nullptr && beta_dst != nullptr) {
        gdn_alpha_gate_f32<true><<<nblocks, bs, 0, ctx.stream()>>>(
            (const float *) a_src->data, (const float *) dt_src->data, (const float *) alog_src->data, (float *) dst->data,
            (const float *) b_src->data, (float *) beta_dst->data,
            ne0, ne1, ne2, s1, s2, s3, n_heads, n_total);
    } else {
        gdn_alpha_gate_f32<false><<<nblocks, bs, 0, ctx.stream()>>>(
            (const float *) a_src->data, (const float *) dt_src->data, (const float *) alog_src->data, (float *) dst->data,
            nullptr, nullptr,
            ne0, ne1, ne2, s1, s2, s3, n_heads, n_total);
    }
}

template <int block_size, bool do_vec, bool use_sigmoid = false>
static __global__ void rms_norm_gated_f32(
        const float * __restrict__ x,
        const float * __restrict__ w,
        const float * __restrict__ gate,
        float * __restrict__ dst,
        block_q8_1 * __restrict__ q8_1_dst,
        const int ncols,
        const float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t off = (int64_t) row * ncols;
    const float * xr = x + off;
    const float * gr = gate + off;
    float * dr       = dst + off;

    extern __shared__ float s_sum[];
    float tmp = 0.0f;

    if constexpr (do_vec) {
        const int ncols4 = ncols / 4;
        const float4 * x4 = (const float4 *) xr;
        const float4 * w4 = (const float4 *) w;
        const float4 * g4 = (const float4 *) gr;
        float4 * d4       = (float4 *) dr;
        const bool single_pass = (ncols4 <= block_size);
        float4 xv_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 wv_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 gv_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = tid; i < ncols4; i += block_size) {
            const float4 xv = x4[i];
            if (single_pass) {
                xv_reg = xv;
                wv_reg = w4[i];
                gv_reg = g4[i];
            }
            tmp += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w;
        }
        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
        const float scale = rsqrtf(tmp / ncols + eps);
        block_q8_1 * q8_row = q8_1_dst ? (q8_1_dst + (int64_t) row * (ncols / QK8_1)) : nullptr;
        auto fast_silu = [](float g) -> float {
            return (g > -87.0f) ? __fdividef(g, 1.0f + __expf(-g)) : (__isnanf(g) ? g : 0.0f);
        };
        for (int i = tid; i < ncols4; i += block_size) {
            const float4 xv = single_pass ? xv_reg : x4[i];
            const float4 wv = single_pass ? wv_reg : w4[i];
            const float4 gv = single_pass ? gv_reg : g4[i];
            auto gate_act = [](float v) -> float {
                if constexpr (use_sigmoid) {
                    return 1.0f / (1.0f + expf(-v));
                } else {
                    return v / (1.0f + expf(-v));
                }
            };
            const float sx = gate_act(gv.x);
            const float sy = gate_act(gv.y);
            const float sz = gate_act(gv.z);
            const float sw = gate_act(gv.w);
            const float4 ov = make_float4(scale * xv.x * wv.x * sx,
                                          scale * xv.y * wv.y * sy,
                                          scale * xv.z * wv.z * sz,
                                          scale * xv.w * wv.w * sw);
            d4[i] = ov;
            if (q8_row != nullptr) {
                store_q8_1_float4(q8_row, i, ov);
            }
        }
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            const float xv = xr[col];
            tmp += xv * xv;
        }
        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
        const float scale = rsqrtf(tmp / ncols + eps);
        for (int col = tid; col < ncols; col += block_size) {
            const float gv = gr[col];
            const float act = use_sigmoid ? (1.0f / (1.0f + expf(-gv))) : (gv / (1.0f + expf(-gv)));
            dr[col] = scale * xr[col] * w[col] * act;
        }
    }
}

void ggml_cuda_op_rms_norm_gated_fused(ggml_backend_cuda_context & ctx,
                                       ggml_tensor *               norm_node,
                                       const ggml_tensor *         w_src,
                                       const ggml_tensor *         gate_src,
                                       ggml_tensor *               dst,
                                       bool                        use_sigmoid) {
    const ggml_tensor * x = norm_node->src[0];
    float eps = 0.0f;
    memcpy(&eps, norm_node->op_params, sizeof(float));

    const int ncols = (int) x->ne[0];
    const int nrows = (int) ggml_nrows(x);
    cudaStream_t stream = ctx.stream();

    const bool do_vec = (ncols % 4 == 0);
    block_q8_1 * q8_1_d = nullptr;
    int q8_slot = 0;
    const int64_t total_ne = (int64_t) ncols * nrows;
    if (do_vec && (ncols % QK8_1 == 0) && (total_ne % MATRIX_ROW_PADDING == 0) && dst->ne[2] * dst->ne[3] <= 8) {
        const size_t q8_nbytes = (size_t) (total_ne / QK8_1) * sizeof(block_q8_1);
        q8_slot = ctx.pick_q8_1_cache_slot(dst->data);
        q8_1_d = (block_q8_1 *) ctx.ensure_q8_1_cache_buf(q8_nbytes, stream, q8_slot);
    }

    auto dispatch = [&](auto sig_tag) {
        constexpr bool k_sig = decltype(sig_tag)::value;
        if (do_vec && ncols <= 128) {
            constexpr int bs = 32;
            rms_norm_gated_f32<bs, true, k_sig><<<nrows, bs, 0, stream>>>(
                (const float *) x->data, (const float *) w_src->data, (const float *) gate_src->data, (float *) dst->data, q8_1_d, ncols, eps);
        } else if (ncols <= 256) {
            constexpr int bs = 64;
            const size_t shmem = (bs / WARP_SIZE) * sizeof(float);
            if (do_vec) {
                rms_norm_gated_f32<bs, true, k_sig><<<nrows, bs, shmem, stream>>>(
                    (const float *) x->data, (const float *) w_src->data, (const float *) gate_src->data, (float *) dst->data, q8_1_d, ncols, eps);
            } else {
                rms_norm_gated_f32<bs, false, k_sig><<<nrows, bs, shmem, stream>>>(
                    (const float *) x->data, (const float *) w_src->data, (const float *) gate_src->data, (float *) dst->data, nullptr, ncols, eps);
            }
        } else {
            constexpr int bs = 256;
            const size_t shmem = (bs / WARP_SIZE) * sizeof(float);
            if (do_vec) {
                rms_norm_gated_f32<bs, true, k_sig><<<nrows, bs, shmem, stream>>>(
                    (const float *) x->data, (const float *) w_src->data, (const float *) gate_src->data, (float *) dst->data, q8_1_d, ncols, eps);
            } else {
                rms_norm_gated_f32<bs, false, k_sig><<<nrows, bs, shmem, stream>>>(
                    (const float *) x->data, (const float *) w_src->data, (const float *) gate_src->data, (float *) dst->data, nullptr, ncols, eps);
            }
        }
    };
    if (use_sigmoid) { dispatch(std::true_type{}); } else { dispatch(std::false_type{}); }

    if (q8_1_d != nullptr) {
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
        cache.ne10_padded     = ncols;
        cache.flat_ne         = total_ne;
        cache.valid           = true;
        cache.populated_in_op = true;
        ctx.q8_1_cache_mru[ctx.curr_stream_no] = q8_slot;
    }
}

template <bool has_add>
static __global__ void scalar_sigmoid_mul_add_f32(
        const float * __restrict__ x,
        const float * __restrict__ s,
        const float * __restrict__ add,
        float * __restrict__ dst,
        const int ncols,
        const int n_total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_total) {
        return;
    }
    const int row = idx / ncols;
    const float g = 1.0f / (1.0f + expf(-s[row]));
    float v = x[idx] * g;
    if constexpr (has_add) {
        v += add[idx];
    }
    dst[idx] = v;
}

void ggml_cuda_op_scalar_sigmoid_mul_add_fused(ggml_backend_cuda_context & ctx,
                                               const ggml_tensor *         x_src,
                                               const ggml_tensor *         s_src,
                                               const ggml_tensor *         add_src,
                                               ggml_tensor *               dst) {
    const int ncols   = (int) x_src->ne[0];
    const int n_total = (int) ggml_nelements(dst);
    constexpr int bs  = 256;
    const int nblocks = (n_total + bs - 1) / bs;
    if (add_src != nullptr) {
        scalar_sigmoid_mul_add_f32<true><<<nblocks, bs, 0, ctx.stream()>>>(
            (const float *) x_src->data, (const float *) s_src->data, (const float *) add_src->data, (float *) dst->data, ncols, n_total);
    } else {
        scalar_sigmoid_mul_add_f32<false><<<nblocks, bs, 0, ctx.stream()>>>(
            (const float *) x_src->data, (const float *) s_src->data, nullptr, (float *) dst->data, ncols, n_total);
    }
}

template <typename T_w, bool has_add>
static __global__ void scalar_mm_sigmoid_mul_add_f32(
        const T_w * __restrict__   w,
        const float * __restrict__ x_in,
        const float * __restrict__ x,
        const float * __restrict__ add,
        float * __restrict__       dst,
        const int                  K,
        const int                  ncols) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float * xin_row = x_in + (size_t) row * K;

    float sum = 0.0f;
    for (int j = tid; j < K; j += blockDim.x) {
        sum += ggml_cuda_cast<float>(w[j]) * xin_row[j];
    }
    sum = warp_reduce_sum<WARP_SIZE>(sum);
    constexpr int nwarps = 256 / WARP_SIZE;
    __shared__ float smem[nwarps];
    if (tid % WARP_SIZE == 0) {
        smem[tid / WARP_SIZE] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < nwarps; ++i) {
            total += smem[i];
        }
        smem[0] = 1.0f / (1.0f + expf(-total));
    }
    __syncthreads();
    const float g = smem[0];

    const size_t base = (size_t) row * ncols;
    if ((ncols & 3) == 0) {
        const int n4 = ncols >> 2;
        const float4 * x4   = (const float4 *) (x + base);
        const float4 * add4 = has_add ? (const float4 *) (add + base) : nullptr;
        float4 *       dst4 = (float4 *) (dst + base);
        for (int j = tid; j < n4; j += blockDim.x) {
            float4 v = x4[j];
            v.x *= g; v.y *= g; v.z *= g; v.w *= g;
            if constexpr (has_add) {
                const float4 a = add4[j];
                v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
            }
            dst4[j] = v;
        }
    } else {
        for (int j = tid; j < ncols; j += blockDim.x) {
            float v = x[base + j] * g;
            if constexpr (has_add) {
                v += add[base + j];
            }
            dst[base + j] = v;
        }
    }
}

void ggml_cuda_op_scalar_mm_sigmoid_mul_add_fused(ggml_backend_cuda_context & ctx,
                                                  const ggml_tensor *         w_src,
                                                  const ggml_tensor *         x_in,
                                                  const ggml_tensor *         x_src,
                                                  const ggml_tensor *         add_src,
                                                  ggml_tensor *               dst) {
    const int K      = (int) w_src->ne[0];
    const int ncols  = (int) x_src->ne[0];
    const int nrows  = (int) x_src->ne[1];
    constexpr int bs = 256; // 8 warps
    auto dispatch = [&](auto tag) {
        using T_w = decltype(tag);
        if (add_src != nullptr) {
            scalar_mm_sigmoid_mul_add_f32<T_w, true><<<nrows, bs, 0, ctx.stream()>>>(
                (const T_w *) w_src->data, (const float *) x_in->data,
                (const float *) x_src->data, (const float *) add_src->data, (float *) dst->data, K, ncols);
        } else {
            scalar_mm_sigmoid_mul_add_f32<T_w, false><<<nrows, bs, 0, ctx.stream()>>>(
                (const T_w *) w_src->data, (const float *) x_in->data,
                (const float *) x_src->data, nullptr, (float *) dst->data, K, ncols);
        }
    };
    switch (w_src->type) {
        case GGML_TYPE_F32:  dispatch(float{});       break;
        case GGML_TYPE_F16:  dispatch(half{});        break;
        case GGML_TYPE_BF16: dispatch(nv_bfloat16{}); break;
        default: GGML_ABORT("unsupported weight type");
    }
}

template <typename T_w, int block_size, bool has_moe_reduce>
static __global__ void scalar_mm_sigmoid_add_rms_norm_mul_f32(
        const T_w * __restrict__   w_gate,
        const float * __restrict__ x_in,
        const float * __restrict__ x,
        const float * __restrict__ add,
        const float * __restrict__ res_in,
        const float * __restrict__ norm_w,
        float * __restrict__       res_dst,
        float * __restrict__       norm_dst,
        block_q8_1 * __restrict__  q8_1_dst,
        const float * __restrict__ moe_experts,
        const float * __restrict__ moe_scale,
        const float * __restrict__ moe_weights,
        const int                  n_expert_used,
        const int                  K,
        const int                  ncols,
        const float                eps,
        int32_t *                  skip_flag,
        const int                  skip_mode,
        const float                skip_tau) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (skip_flag != nullptr && skip_mode == 1 && row == 0 && tid == 0) {
        *skip_flag = 0;
    }
    __shared__ float s_sum[block_size / WARP_SIZE];
    __shared__ float s_sum2[block_size / WARP_SIZE];
    __shared__ float s_gate;
    __shared__ float s_sc[32];
    __shared__ uint64_t s_er[32];
    __shared__ int s_n_act;

    const float * xin_row = x_in + (size_t) row * K;
    float dot = 0.0f;
    if constexpr (std::is_same_v<T_w, float>) {
        if ((((uintptr_t) w_gate | (uintptr_t) xin_row) & 15) == 0) {
            const int K4 = K >> 2;
            const float4 * w4  = (const float4 *) w_gate;
            const float4 * xi4 = (const float4 *) xin_row;
            for (int j = tid; j < K4; j += block_size) {
                const float4 wv = w4[j];
                const float4 xv = xi4[j];
                dot = fmaf(wv.x, xv.x, dot);
                dot = fmaf(wv.y, xv.y, dot);
                dot = fmaf(wv.z, xv.z, dot);
                dot = fmaf(wv.w, xv.w, dot);
            }
            for (int j = (K4 << 2) + tid; j < K; j += block_size) {
                dot = fmaf(w_gate[j], xin_row[j], dot);
            }
        } else {
            for (int j = tid; j < K; j += block_size) {
                dot = fmaf(w_gate[j], xin_row[j], dot);
            }
        }
    } else if constexpr (std::is_same_v<T_w, nv_bfloat16>) {
        if ((((uintptr_t) w_gate | (uintptr_t) xin_row) & 15) == 0) {
            const int K4 = K >> 2;
            const nv_bfloat162 * w2 = (const nv_bfloat162 *) w_gate;
            const float4 * xi4 = (const float4 *) xin_row;
            for (int j = tid; j < K4; j += block_size) {
                const float2 w0 = __bfloat1622float2(w2[2 * j + 0]);
                const float2 w1 = __bfloat1622float2(w2[2 * j + 1]);
                const float4 xv = xi4[j];
                dot = fmaf(w0.x, xv.x, dot);
                dot = fmaf(w0.y, xv.y, dot);
                dot = fmaf(w1.x, xv.z, dot);
                dot = fmaf(w1.y, xv.w, dot);
            }
            for (int j = (K4 << 2) + tid; j < K; j += block_size) {
                dot = fmaf(__bfloat162float(w_gate[j]), xin_row[j], dot);
            }
        } else {
            for (int j = tid; j < K; j += block_size) {
                dot = fmaf(__bfloat162float(w_gate[j]), xin_row[j], dot);
            }
        }
    } else {
        for (int j = tid; j < K; j += block_size) {
            dot += ggml_cuda_cast<float>(w_gate[j]) * xin_row[j];
        }
    }
    dot = block_reduce<block_reduce_method::SUM, block_size>(dot, s_sum);
    if (tid == 0) {
        s_gate = 1.0f / (1.0f + expf(-dot));
        if constexpr (has_moe_reduce) {
            const uint64_t first_erow = (uint64_t) row * n_expert_used;
            int n_act = 0;
            const int lim = n_expert_used < 32 ? n_expert_used : 32;
            for (int e = 0; e < lim; ++e) {
                const uint64_t er = first_erow + e;
                const float w = moe_weights[er];
                if (w != 0.0f) {
                    s_er[n_act] = er;
                    s_sc[n_act] = moe_scale != nullptr ? (moe_scale[er] * w) : w;
                    n_act++;
                }
            }
            s_n_act = n_act;
        }
    }
    __syncthreads();
    const float g = s_gate;
    const int n_act = has_moe_reduce ? s_n_act : 0;

    const size_t off   = (size_t) row * ncols;
    const int ncols4   = ncols >> 2;
    const float4 * x4  = (const float4 *) (x + off);
    const float4 * a4  = has_moe_reduce ? nullptr : (const float4 *) (add + off);
    const float4 * ri4 = (const float4 *) (res_in + off);
    float4 * rd4       = (float4 *) (res_dst + off);
    const bool single_pass = (ncols4 <= block_size);
    float4 s_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float sq = 0.0f;
    float sq_ffn = 0.0f;
    float sq_res = 0.0f;
    for (int i = tid; i < ncols4; i += block_size) {
        const float4 xv = x4[i];
        float4 av;
        if constexpr (has_moe_reduce) {
            av = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int a = 0; a < n_act; ++a) {
                const float sc = s_sc[a];
                const float4 ev = ((const float4 *) moe_experts)[s_er[a] * ncols4 + i];
                av.x = fmaf(ev.x, sc, av.x);
                av.y = fmaf(ev.y, sc, av.y);
                av.z = fmaf(ev.z, sc, av.z);
                av.w = fmaf(ev.w, sc, av.w);
            }
            if (n_expert_used > 32) {
                const uint64_t first_erow = (uint64_t) row * n_expert_used;
                for (int e = 32; e < n_expert_used; ++e) {
                    const uint64_t er = first_erow + e;
                    const float w = moe_weights[er];
                    if (w == 0.0f) { continue; }
                    const float sc = moe_scale != nullptr ? (moe_scale[er] * w) : w;
                    const float4 ev = ((const float4 *) moe_experts)[er * ncols4 + i];
                    av.x = fmaf(ev.x, sc, av.x);
                    av.y = fmaf(ev.y, sc, av.y);
                    av.z = fmaf(ev.z, sc, av.z);
                    av.w = fmaf(ev.w, sc, av.w);
                }
            }
        } else {
            av = a4[i];
        }
        const float4 rv = ri4[i];
        const float fx = xv.x * g + av.x;
        const float fy = xv.y * g + av.y;
        const float fz = xv.z * g + av.z;
        const float fw = xv.w * g + av.w;
        if (skip_mode == 2) {
            sq_ffn += fx*fx + fy*fy + fz*fz + fw*fw;
            sq_res += rv.x*rv.x + rv.y*rv.y + rv.z*rv.z + rv.w*rv.w;
        }
        const float4 s  = make_float4(fx + rv.x, fy + rv.y, fz + rv.z, fw + rv.w);
        rd4[i] = s;
        if (single_pass) {
            s_reg = s;
        }
        sq += s.x*s.x + s.y*s.y + s.z*s.z + s.w*s.w;
    }
    if (skip_flag != nullptr && skip_mode == 2 && row == 0) {
        sq_ffn = block_reduce<block_reduce_method::SUM, block_size>(sq_ffn, s_sum);
        sq_res = block_reduce<block_reduce_method::SUM, block_size>(sq_res, s_sum2);
        if (tid == 0) {
            *skip_flag = (sq_res > 0.0f && sq_ffn < skip_tau * sq_res) ? 1 : 0;
        }
        __syncthreads();
    }
    sq = block_reduce<block_reduce_method::SUM, block_size>(sq, s_sum);
    const float scale = rsqrtf(sq / ncols + eps);
    const float4 * nw4 = (const float4 *) norm_w;
    float4 * nd4 = (float4 *) (norm_dst + off);
    block_q8_1 * q8_row = q8_1_dst ? (q8_1_dst + (int64_t) row * (ncols / QK8_1)) : nullptr;
    for (int i = tid; i < ncols4; i += block_size) {
        const float4 s  = single_pass ? s_reg : rd4[i];
        const float4 wv = nw4[i];
        const float4 nv = make_float4(scale * s.x * wv.x, scale * s.y * wv.y,
                                      scale * s.z * wv.z, scale * s.w * wv.w);
        nd4[i] = nv;
        if (q8_row != nullptr) {
            store_q8_1_float4(q8_row, i, nv);
        }
    }
}

int32_t * ggml_cuda_get_ffn_skip_flag(ggml_backend_cuda_context & ctx) {
    static int32_t * s_flags[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    const int dev = ctx.device;
    const int st  = ctx.curr_stream_no;
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES || st < 0 || st >= GGML_CUDA_MAX_STREAMS) {
        return nullptr;
    }
    if (s_flags[dev][st] != nullptr) {
        return s_flags[dev][st];
    }
    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    ggml_cuda_set_device(dev);
    CUDA_CHECK(cudaMalloc(&s_flags[dev][st], sizeof(int32_t)));
    CUDA_CHECK(cudaMemsetAsync(s_flags[dev][st], 0, sizeof(int32_t), stream));
    return s_flags[dev][st];
}

bool ggml_cuda_ffn_skip_layer_in_range(const char * name, int & out_mode, float & out_tau) {
    out_mode = 0;
    out_tau  = 0.0f;
    static const float s_tau = [] { const char * v = getenv("LLAMA_FFN_SKIP_TAU"); return v && *v ? (float) atof(v) : 0.0f; }();
    if (s_tau <= 0.0f || name == nullptr) { return false; }
    static const int s_lo = [] { const char * v = getenv("LLAMA_FFN_SKIP_LAYERS"); return v && *v ? atoi(v) : 0; }();
    static const int s_hi = [] {
        const char * v = getenv("LLAMA_FFN_SKIP_LAYERS");
        if (!v || !*v) { return INT_MAX; }
        const char * c = strchr(v, ',');
        return c ? atoi(c + 1) : INT_MAX;
    }();
    int il = -1;
    if (strncmp(name, "blk.", 4) == 0) {
        il = atoi(name + 4);
    } else if (const char * dash = strrchr(name, '-')) {
        il = atoi(dash + 1);
    }
    if (il < 0) { return false; }
    out_tau = s_tau;
    if (il == 0 || il == s_hi + 1) { out_mode = 1; return true; }
    if (il == s_lo - 1)            { out_mode = 2; return true; }
    if (il >= s_lo && il <= s_hi)  { out_mode = 3; return true; }
    return false;
}

void ggml_cuda_op_scalar_mm_sigmoid_add_rms_norm_mul_fused(ggml_backend_cuda_context & ctx,
                                                           const ggml_tensor *         w_gate,
                                                           const ggml_tensor *         x_in,
                                                           const ggml_tensor *         x_src,
                                                           const ggml_tensor *         add_src,
                                                           const ggml_tensor *         res_in,
                                                           ggml_tensor *               res_dst,
                                                           const ggml_tensor *         norm_node,
                                                           const ggml_tensor *         norm_w,
                                                           ggml_tensor *               norm_dst,
                                                           const ggml_tensor *         moe_experts,
                                                           const ggml_tensor *         moe_scale,
                                                           const ggml_tensor *         moe_weights) {
    float eps = 0.0f;
    memcpy(&eps, norm_node->op_params, sizeof(float));

    const int K     = (int) w_gate->ne[0];
    const int ncols = (int) x_src->ne[0];
    const int nrows = (int) x_src->ne[1];
    const int n_exp = moe_experts != nullptr ? (int) moe_experts->ne[1] : 0;
    cudaStream_t stream = ctx.stream();

    int skip_mode = 0;
    float skip_tau = 0.0f;
    int32_t * skip_flag = nullptr;
    if (nrows == 1 && ggml_cuda_ffn_skip_layer_in_range(w_gate->name, skip_mode, skip_tau) &&
        (skip_mode == 1 || skip_mode == 2)) {
        skip_flag = ggml_cuda_get_ffn_skip_flag(ctx);
        if (skip_flag == nullptr) { skip_mode = 0; }
    }

    block_q8_1 * q8_1_d = nullptr;
    int q8_slot = 0;
    const int64_t total_ne = (int64_t) ncols * nrows;
    if ((ncols % QK8_1 == 0) && (ncols % MATRIX_ROW_PADDING == 0) && nrows <= 8) {
        const size_t q8_nbytes = (size_t) (total_ne / QK8_1) * sizeof(block_q8_1);
        q8_slot = ctx.pick_q8_1_cache_slot(norm_dst->data);
        q8_1_d  = (block_q8_1 *) ctx.ensure_q8_1_cache_buf(q8_nbytes, stream, q8_slot);
    }

    constexpr int bs = 512;
    auto dispatch = [&](auto tag) {
        using T_w = decltype(tag);
        if (moe_experts != nullptr) {
            scalar_mm_sigmoid_add_rms_norm_mul_f32<T_w, bs, true><<<nrows, bs, 0, stream>>>(
                (const T_w *) w_gate->data, (const float *) x_in->data,
                (const float *) x_src->data, nullptr,
                (const float *) res_in->data, (const float *) norm_w->data,
                (float *) res_dst->data, (float *) norm_dst->data, q8_1_d,
                (const float *) moe_experts->data,
                moe_scale ? (const float *) moe_scale->data : nullptr,
                (const float *) moe_weights->data, n_exp, K, ncols, eps, skip_flag, skip_mode, skip_tau);
        } else {
            scalar_mm_sigmoid_add_rms_norm_mul_f32<T_w, bs, false><<<nrows, bs, 0, stream>>>(
                (const T_w *) w_gate->data, (const float *) x_in->data,
                (const float *) x_src->data, (const float *) add_src->data,
                (const float *) res_in->data, (const float *) norm_w->data,
                (float *) res_dst->data, (float *) norm_dst->data, q8_1_d,
                nullptr, nullptr, nullptr, 0, K, ncols, eps, skip_flag, skip_mode, skip_tau);
        }
    };
    switch (w_gate->type) {
        case GGML_TYPE_F32:  dispatch(float{});       break;
        case GGML_TYPE_F16:  dispatch(half{});        break;
        case GGML_TYPE_BF16: dispatch(nv_bfloat16{}); break;
        default: GGML_ABORT("unsupported weight type");
    }

    if (q8_1_d != nullptr) {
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
        cache.ne10_padded     = ncols;
        cache.flat_ne         = total_ne;
        cache.valid           = true;
        cache.populated_in_op = true;
        ctx.q8_1_cache_mru[ctx.curr_stream_no] = q8_slot;
    }
}

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0]; // gradients
    const ggml_tensor * src0f = dst->src[1]; // src0 from forward pass

    const float * grad_d  = (const float *) grad->data;
    const float * src0f_d = (const float *) src0f->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(grad));

    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    const int64_t ne00 = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    rms_norm_back_f32_cuda(grad_d, src0f_d, dst_d, ne00, nrows, eps, stream);
}

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    l2_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}
