#include "convert.cuh"
#include "dequantize.cuh"

#include <cstdint>

#define CUDA_Q8_0_NE_ALIGN 2048

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static __global__ void dequantize_block(const void * __restrict__ vx, dst_t * __restrict__ y,
        const int64_t ne00, const int64_t ne01,
        const int64_t ne0203, const uint3 ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    const int64_t i00 = 2 * (int64_t(blockDim.x)*blockIdx.x + threadIdx.x);

    if (i00 >= ne00) {
        return;
    }

    for (int64_t i01 = blockIdx.y; i01 < ne01; i01 += gridDim.y) {
        for (int64_t i0203 = blockIdx.z; i0203 < ne0203; i0203 += gridDim.z) {
            const uint2 dm = fast_div_modulo((uint32_t)i0203, ne02);
            const int64_t i02 = dm.y;
            const int64_t i03 = dm.x;

            const int64_t ibx0 = i03*s03 + i02*s02 + i01*s01;

            const int64_t ib = ibx0 + i00/qk; // block index
            const int64_t iqs = (i00%qk)/qr; // quant index
            const int64_t iybs = i00 - i00%qk; // y block start index
            const int64_t y_offset = qr == 1 ? 1 : qk/2;

            // dequantize
            float2 v;
            dequantize_kernel(vx, ib, iqs, v);

            const int64_t iy0 = (i0203*ne01 + i01)*ne00 + iybs + iqs;
            y[iy0 + 0]        = ggml_cuda_cast<dst_t>(v.x);
            y[iy0 + y_offset] = ggml_cuda_cast<dst_t>(v.y);
        }
    }
}

// has_rows: rows of k elements, block (x, y) converts part y of row rows[x] (row 0 for x == n_rows, nothing for negative entries)
template <bool need_check, bool has_rows>
static __global__ void dequantize_block_q8_0_f16(const void * __restrict__ vx, half * __restrict__ y, const int64_t k,
        const int32_t * __restrict__ rows, const int64_t n_rows) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
    constexpr int nint = CUDA_Q8_0_NE_ALIGN/sizeof(int) + WARP_SIZE;

    const int64_t i01   = has_rows && blockIdx.x < n_rows ? rows[blockIdx.x] : 0;
    const int64_t ipart = has_rows ? blockIdx.y : blockIdx.x;

    if (i01 < 0) {
        return; // padding
    }

    const int64_t   i0 = CUDA_Q8_0_NE_ALIGN*ipart;
    const int * x0 = ((int *) vx) + i01*(k/QK8_0)*sizeof(block_q8_0)/sizeof(int) + ipart * nint;
    half2 * y2 = (half2 *) (y + i01*k + i0);

    __shared__ int vals[nint];

#pragma unroll
    for (int ix0 = 0; ix0 < nint; ix0 += WARP_SIZE) {
        if (need_check && i0*sizeof(block_q8_0)/QK8_0 + sizeof(int)*(ix0 + threadIdx.x) >= k*sizeof(block_q8_0)/QK8_0) {
            break;
        }

        const int ix = ix0 + threadIdx.x;
        vals[ix] = x0[ix];
    }

    __syncthreads();

#pragma unroll
    for (int iy = 0; iy < CUDA_Q8_0_NE_ALIGN; iy += 2*WARP_SIZE) {
        if (need_check && i0 + iy + 2*threadIdx.x >= k) {
            return;
        }

        const half * b0 = ((const half  *) vals) + (sizeof(block_q8_0)/sizeof(half)) * ((iy + 2*threadIdx.x)/QK8_0);
        const half    d = *b0;
        const char2  qs = ((const char2 *) (b0 + 1))[threadIdx.x % (QK8_0/2)];

        y2[iy/2 + threadIdx.x] = __hmul2(make_half2(qs.x, qs.y), __half2half2(d));
    }
#else
    GGML_UNUSED_VARS(vx, y, k, rows, n_rows);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
}

template<typename dst_t>
static __global__ void dequantize_block_q4_0(const void * __restrict__ vx, dst_t * __restrict__ yy, int nb32) {

    const int64_t i = blockIdx.x;

    // assume 32 threads
    const int64_t tid = threadIdx.x;
    const int64_t il  = tid/8;
    const int64_t ir  = tid%8;
    const int64_t ib = 8*i + ir;
    if (ib >= nb32) {
        return;
    }

    dst_t * y = yy + 256*i + 32*ir + 4*il;

    const block_q4_0 * x = (const block_q4_0 *)vx + ib;
    const float d = __half2float(x->d);
    const float dm = -8*d;

    const uint8_t * q = x->qs + 4*il;

    for (int l = 0; l < 4; ++l) {
        y[l+ 0] = ggml_cuda_cast<dst_t>(d * (q[l] & 0xF) + dm);
        y[l+16] = ggml_cuda_cast<dst_t>(d * (q[l] >>  4) + dm);
    }
}

template<typename dst_t>
static __global__ void dequantize_block_q4_1(const void * __restrict__ vx, dst_t * __restrict__ yy, int nb32) {

    const int64_t i = blockIdx.x;

    // assume 32 threads
    const int64_t tid = threadIdx.x;
    const int64_t il  = tid/8;
    const int64_t ir  = tid%8;
    const int64_t ib = 8*i + ir;
    if (ib >= nb32) {
        return;
    }

    dst_t * y = yy + 256*i + 32*ir + 4*il;

    const block_q4_1 * x = (const block_q4_1 *)vx + ib;
    const float2 d = __half22float2(x->dm);

    const uint8_t * q = x->qs + 4*il;

    for (int l = 0; l < 4; ++l) {
        y[l+ 0] = ggml_cuda_cast<dst_t>(d.x * (q[l] & 0xF) + d.y);
        y[l+16] = ggml_cuda_cast<dst_t>(d.x * (q[l] >>  4) + d.y);
    }
}

//================================== k-quants

template<typename dst_t>
static __global__ void dequantize_block_q2_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q2_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q3_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q3_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q4_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q4_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q5_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q5_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q6_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q6_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq2_xxs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq2_xxs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq2_xs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq2_xs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq2_s(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq2_s(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq3_xxs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq3_xxs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq3_s(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq3_s(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq1_s(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq1_s(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq1_m(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq1_m(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq4_nl(const void * __restrict__ vx, dst_t * __restrict__ yy, int nb32) {
    const int64_t i = blockIdx.x;

    const int64_t ib = 8*i + threadIdx.x%8;
    if (ib >= nb32) {
        return;
    }

    dequantize_iq4_nl(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq4_xs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq4_xs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_mxfp4(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_mxfp4(vx, i, yy + i*QK_K, threadIdx.x);
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_cuda(const void * vx, dst_t * y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t s01, const int64_t s02, const int64_t s03, cudaStream_t stream) {
    const int64_t ne0203 = ne02*ne03;
    const uint3 ne02_fdv = init_fastdiv_values(ne02);
    const dim3 num_blocks((ne00 + 2*CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / (2*CUDA_DEQUANTIZE_BLOCK_SIZE), (int)std::min(ne01, (int64_t)65535), (int)std::min(ne0203, (int64_t)65535));
    dequantize_block<qk, qr, dequantize_kernel><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>
        (vx, y, ne00, ne01, ne0203, ne02_fdv, s01, s02, s03);
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_cont_cuda(const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t k, cudaStream_t stream) {
    dequantize_block_cuda<qk, qr, dequantize_kernel, dst_t>(vx, y, k, 1, 1, 1, k/qk, k/qk, k/qk, stream);
}

static void dequantize_block_q8_0_f16_cuda(const void * __restrict__ vx, half * __restrict__ y, const int64_t k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_Q8_0_NE_ALIGN - 1) / CUDA_Q8_0_NE_ALIGN;
    if (k % CUDA_Q8_0_NE_ALIGN == 0) {
        const bool need_check = false;
        dequantize_block_q8_0_f16<need_check, false><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, k, nullptr, 0);
    } else {
        const bool need_check = true;
        dequantize_block_q8_0_f16<need_check, false><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, k, nullptr, 0);
    }
}

// for ne01 contiguous rows of ne00 elements, converts only the rows in rows[0..n_rows) and row 0
static void dequantize_block_q8_0_f16_rows_cuda(const void * vx, half * y, const int64_t ne00, const int64_t ne01,
        const int32_t * rows, const int64_t n_rows, cudaStream_t stream) {
    const int64_t nparts     = (ne00 + CUDA_Q8_0_NE_ALIGN - 1) / CUDA_Q8_0_NE_ALIGN;
    const int64_t nparts_all = (ne00*ne01 + CUDA_Q8_0_NE_ALIGN - 1) / CUDA_Q8_0_NE_ALIGN;
    // convert all of the data if that needs fewer blocks (not elements), so this never launches more blocks than the full conversion
    // the kernel reads int so a row has to start at a multiple of sizeof(int)
    if ((n_rows + 1)*nparts >= nparts_all || nparts > 65535 || (ne00/QK8_0*sizeof(block_q8_0)) % sizeof(int) != 0) {
        dequantize_block_q8_0_f16_cuda(vx, y, ne00*ne01, stream);
        return;
    }
    const dim3 num_blocks(n_rows + 1, nparts, 1);
    if (ne00 % CUDA_Q8_0_NE_ALIGN == 0) {
        const bool need_check = false;
        dequantize_block_q8_0_f16<need_check, true><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, ne00, rows, n_rows);
    } else {
        const bool need_check = true;
        dequantize_block_q8_0_f16<need_check, true><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, ne00, rows, n_rows);
    }
}

template<typename dst_t>
static void dequantize_row_q2_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q2_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q3_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q3_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q4_0_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb32 = k / 32;
    const int nb = (k + 255) / 256;
    dequantize_block_q4_0<<<nb, 32, 0, stream>>>(vx, y, nb32);
}

template<typename dst_t>
static void dequantize_row_q4_1_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb32 = k / 32;
    const int nb = (k + 255) / 256;
    dequantize_block_q4_1<<<nb, 32, 0, stream>>>(vx, y, nb32);
}

template<typename dst_t>
static void dequantize_row_q4_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q4_K<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q5_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q5_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q6_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q6_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq2_xxs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq2_xxs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq2_xs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq2_xs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq2_s_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq2_s<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq3_xxs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq3_xxs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq3_s_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq3_s<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq1_s_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq1_s<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq4_nl_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb32 = k / QK4_NL;
    const int nb = (k + QK_K - 1) / QK_K;
    dequantize_block_iq4_nl<<<nb, 32, 0, stream>>>(vx, y, nb32);
}

template<typename dst_t>
static void dequantize_row_iq1_m_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq1_m<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq4_xs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = (k + QK_K - 1) / QK_K;
    dequantize_block_iq4_xs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_mxfp4_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = (k + QK_K - 1) / QK_K;
    dequantize_block_mxfp4<<<nb, 32, 0, stream>>>(vx, y);
}

template <typename dst_t>
static __global__ void dequantize_block_nvfp4(
        const void * __restrict__ vx,
        dst_t * __restrict__ yy,
        const int64_t ne) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.y + threadIdx.y;
    const int     tid = threadIdx.x;

    const int64_t base = i * QK_NVFP4;
    if (base >= ne) {
        return;
    }

    const block_nvfp4 * x = (const block_nvfp4 *) vx;
    const block_nvfp4 & xb = x[i];

    const int sub = tid / (QK_NVFP4_SUB / 2);
    const int j = tid % (QK_NVFP4_SUB / 2);

    const float d = ggml_cuda_ue4m3_to_fp32(xb.d[sub]);
    const uint8_t q = xb.qs[sub * (QK_NVFP4_SUB / 2) + j];

    const int64_t y0 = base + sub * QK_NVFP4_SUB + j;
    const int64_t y1 = y0 + QK_NVFP4_SUB / 2;

    yy[y0] = ggml_cuda_cast<dst_t>(d * kvalues_mxfp4[q & 0x0F]);
    yy[y1] = ggml_cuda_cast<dst_t>(d * kvalues_mxfp4[q >> 4]);
}

template <typename dst_t>
static void dequantize_row_nvfp4_cuda(
        const void * vx,
        dst_t * y,
        const int64_t k,
        cudaStream_t stream) {
    GGML_ASSERT(k % QK_NVFP4 == 0);
    const int nb = k / QK_NVFP4;
    dequantize_block_nvfp4<<<(nb + 7)/8, dim3(32, 8), 0, stream>>>(vx, y, k);
}
template <typename src_t, typename dst_t>
static __global__ void convert_unary(
        const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t ne00, const int64_t ne01,
        const int64_t ne0203, const uint3 ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    const int64_t i00 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i00 >= ne00) {
        return;
    }

    const src_t * x = (const src_t *) vx;

    for (int64_t i01 = blockIdx.y; i01 < ne01; i01 += gridDim.y) {
        for (int64_t i0203 = blockIdx.z; i0203 < ne0203; i0203 += gridDim.z) {
            const uint2 dm = fast_div_modulo((uint32_t)i0203, ne02);
            const int64_t i02 = dm.y;
            const int64_t i03 = dm.x;

            const int64_t ix = i03*s03 + i02*s02 + i01*s01 + i00;
            const int64_t iy = (i0203*ne01 + i01)*ne00 + i00;
            y[iy] = ggml_cuda_cast<dst_t>(x[ix]);
        }
    }
}

template <typename T> struct alignas(sizeof(T)*4) cvt_vec4 { T v[4]; };

// four elements per thread, so a warp moves 512B (RDNA) / 1k (CDNA) per load
template <typename src_t, typename dst_t>
static __global__ void convert_unary_cont_vec4(
        const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t k4) {
    const int64_t i = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k4) {
        return;
    }

    const cvt_vec4<src_t> xv = ((const cvt_vec4<src_t> *) vx)[i];

    cvt_vec4<dst_t> yv;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yv.v[j] = ggml_cuda_cast<dst_t>(xv.v[j]);
    }

    ((cvt_vec4<dst_t> *) y)[i] = yv;
}

template <typename src_t, typename dst_t>
static void convert_unary_cuda(const void * vx, dst_t * y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t s01, const int64_t s02, const int64_t s03, cudaStream_t stream) {
    const int64_t ne0203 = ne02*ne03;
    const uint3 ne02_fdv = init_fastdiv_values(ne02);
    const dim3 num_blocks((ne00 + CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / CUDA_DEQUANTIZE_BLOCK_SIZE, (int)std::min(ne01, (int64_t)65535), (int)std::min(ne0203, (int64_t)65535));
    convert_unary<src_t><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>
        (vx, y, ne00, ne01, ne0203, ne02_fdv, s01, s02, s03);
}

template <typename src_t, typename dst_t>
static void convert_unary_cont_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    if (k % 4 == 0 &&
        (uintptr_t) vx % alignof(cvt_vec4<src_t>) == 0 &&
        (uintptr_t) y  % alignof(cvt_vec4<dst_t>) == 0) {
        const int64_t k4 = k/4;
        const int64_t num_blocks = (k4 + CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / CUDA_DEQUANTIZE_BLOCK_SIZE;
        convert_unary_cont_vec4<src_t, dst_t><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>(vx, y, k4);
        return;
    }

    convert_unary_cuda<src_t>(vx, y, k, 1, 1, 1, k, k, k, stream);
}

to_bf16_cuda_t ggml_get_to_bf16_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_cont_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cont_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_row_q4_0_cuda;
        case GGML_TYPE_Q4_1:
            return dequantize_row_q4_1_cuda;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cont_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cont_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cont_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_Q2_K:
            return dequantize_row_q2_K_cuda;
        case GGML_TYPE_Q3_K:
            return dequantize_row_q3_K_cuda;
        case GGML_TYPE_Q4_K:
            return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:
            return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:
            return dequantize_row_q6_K_cuda;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_cuda;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_cuda;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_cuda;
        case GGML_TYPE_IQ3_XXS:
            return dequantize_row_iq3_xxs_cuda;
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_cuda;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_cuda;
        case GGML_TYPE_IQ4_NL:
            return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_IQ4_XS:
            return dequantize_row_iq4_xs_cuda;
        case GGML_TYPE_IQ3_S:
            return dequantize_row_iq3_s_cuda;
        case GGML_TYPE_MXFP4:
            return dequantize_row_mxfp4_cuda;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_cuda;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cont_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_F32:
            return convert_unary_cont_cuda<float>;
        case GGML_TYPE_F16:
            return convert_unary_cont_cuda<half>;
        default:
            return nullptr;
    }
}

to_fp16_cuda_t ggml_get_to_fp16_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_cont_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cont_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_row_q4_0_cuda;
        case GGML_TYPE_Q4_1:
            return dequantize_row_q4_1_cuda;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cont_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cont_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            if (fp16_available(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
                return dequantize_block_q8_0_f16_cuda;
            }
            return dequantize_block_cont_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_Q2_K:
            return dequantize_row_q2_K_cuda;
        case GGML_TYPE_Q3_K:
            return dequantize_row_q3_K_cuda;
        case GGML_TYPE_Q4_K:
            return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:
            return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:
            return dequantize_row_q6_K_cuda;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_cuda;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_cuda;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_cuda;
        case GGML_TYPE_IQ3_XXS:
            return dequantize_row_iq3_xxs_cuda;
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_cuda;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_cuda;
        case GGML_TYPE_IQ4_NL:
            return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_IQ4_XS:
            return dequantize_row_iq4_xs_cuda;
        case GGML_TYPE_IQ3_S:
            return dequantize_row_iq3_s_cuda;
        case GGML_TYPE_MXFP4:
            return dequantize_row_mxfp4_cuda;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_cuda;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cont_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_F32:
            return convert_unary_cont_cuda<float>;
        case GGML_TYPE_BF16:
            return convert_unary_cont_cuda<nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_fp32_cuda_t ggml_get_to_fp32_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_cont_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cont_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_row_q4_0_cuda;
        case GGML_TYPE_Q4_1:
            return dequantize_row_q4_1_cuda;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cont_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cont_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cont_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_Q2_K:
            return dequantize_row_q2_K_cuda;
        case GGML_TYPE_Q3_K:
            return dequantize_row_q3_K_cuda;
        case GGML_TYPE_Q4_K:
            return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:
            return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:
            return dequantize_row_q6_K_cuda;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_cuda;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_cuda;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_cuda;
        case GGML_TYPE_IQ3_XXS:
            return dequantize_row_iq3_xxs_cuda;
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_cuda;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_cuda;
        case GGML_TYPE_IQ4_NL:
            return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_IQ4_XS:
            return dequantize_row_iq4_xs_cuda;
        case GGML_TYPE_IQ3_S:
            return dequantize_row_iq3_s_cuda;
        case GGML_TYPE_MXFP4:
            return dequantize_row_mxfp4_cuda;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_cuda;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cont_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_F16:
            return convert_unary_cont_cuda<half>;
        case GGML_TYPE_BF16:
            return convert_unary_cont_cuda<nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_fp16_rows_cuda_t ggml_get_to_fp16_rows_cuda(ggml_type type) {
    if (type == GGML_TYPE_Q8_0 && fp16_available(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
        return dequantize_block_q8_0_f16_rows_cuda;
    }
    return nullptr;
}

to_fp16_nc_cuda_t ggml_get_to_fp16_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_cuda<float>;
        case GGML_TYPE_Q1_0:
            return dequantize_block_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_cuda<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_cuda<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_BF16:
            return convert_unary_cuda<nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_bf16_nc_cuda_t ggml_get_to_bf16_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_cuda<float, nv_bfloat16>;
        case GGML_TYPE_Q1_0:
            return dequantize_block_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_cuda<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_cuda<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_F16:
            return convert_unary_cuda<half, nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_fp32_nc_cuda_t ggml_get_to_fp32_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F16:
            return convert_unary_cuda<half, float>;
        case GGML_TYPE_Q1_0:
            return dequantize_block_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_cuda<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_cuda<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_BF16:
            return convert_unary_cuda<nv_bfloat16, float>;
        default:
            return nullptr;
    }
}

template <int nmax>
static __device__ __forceinline__ float make_qx_quants_dev(
        const float * __restrict__ x, const float * __restrict__ qw, int8_t * __restrict__ L) {
    float maxv = 0.0f;
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const float ax = fabsf(x[i]);
        if (ax > amax) { amax = ax; maxv = x[i]; }
    }
    if (amax < 1e-15f) {
        if (L) { for (int i = 0; i < 16; ++i) { L[i] = 0; } }
        return 0.0f;
    }
    float best_iscale = -(float) nmax / maxv;
    float sumlx = 0.0f;
    float suml2 = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const int l = max(-nmax, min(nmax - 1, __float2int_rn(best_iscale * x[i])));
        const float w = qw ? qw[i] : (x[i] * x[i]);
        sumlx += w * x[i] * (float) l;
        suml2 += w * (float) (l * l);
    }
    float scale = suml2 > 0.0f ? (sumlx / suml2) : 0.0f;
    float best  = scale * sumlx;
    for (int is = -9; is <= 9; ++is) {
        if (is == 0) { continue; }
        const float iscale = -((float) nmax + 0.1f * (float) is) / maxv;
        float slx = 0.0f;
        float sl2 = 0.0f;
        for (int i = 0; i < 16; ++i) {
            const int l = max(-nmax, min(nmax - 1, __float2int_rn(iscale * x[i])));
            const float w = qw ? qw[i] : (x[i] * x[i]);
            slx += w * x[i] * (float) l;
            sl2 += w * (float) (l * l);
        }
        if (sl2 > 0.0f) {
            const float sc = slx / sl2;
            if (sc * slx > best) {
                best_iscale = iscale;
                scale = sc;
                best  = sc * slx;
            }
        }
    }
    if (L) {
        for (int i = 0; i < 16; ++i) {
            const int l = max(-nmax, min(nmax - 1, __float2int_rn(best_iscale * x[i])));
            L[i] = (int8_t) (l + nmax);
        }
    }
    return scale;
}

template <ggml_type src_type>
static __global__ void requant_k_to_q3_k_kernel(const void * __restrict__ vx, block_q3_K * __restrict__ y, const int64_t nb) {
    const int64_t ib = blockIdx.x;
    if (ib >= nb) { return; }
    const int tid = threadIdx.x;

    __shared__ float  xs[QK_K];
    __shared__ int8_t sL[QK_K];
    __shared__ float  s_sc[16];
    __shared__ float  s_sw[16];
    __shared__ int8_t s_qsc[16];

    if constexpr (src_type == GGML_TYPE_Q6_K) {
        dequantize_q6_K<float>(vx, ib, xs, tid);
    } else if constexpr (src_type == GGML_TYPE_Q5_K) {
        dequantize_q5_K<float>(vx, ib, xs, tid);
    } else if (tid < 32) {
        if constexpr (src_type == GGML_TYPE_IQ4_XS) {
            dequantize_iq4_xs<float>(vx, ib, xs, tid);
        } else if constexpr (src_type == GGML_TYPE_MXFP4) {
            dequantize_mxfp4<float>(vx, ib, xs, tid);
        } else {
            dequantize_q4_K<float>(vx, ib, xs, tid);
        }
    }
    __syncthreads();

    if (tid < 16) {
        const float * xsub = xs + 16 * tid;
        float sw = 0.0f;
        for (int ii = 0; ii < 16; ++ii) { sw += xsub[ii] * xsub[ii]; }
        s_sw[tid] = sw;
        s_sc[tid] = make_qx_quants_dev<4>(xsub, nullptr, sL + 16 * tid);
    }
    __syncthreads();

    if (tid == 0) {
        int8_t Ls[16];
        const float d_block = make_qx_quants_dev<32>(s_sc, s_sw, Ls);
        uint8_t sc_bytes[12] = {};
        if (d_block != 0.0f) {
            for (int j = 0; j < 16; ++j) {
                const int l = (int) Ls[j];
                s_qsc[j] = (int8_t) (l - 32);
                if (j < 8) { sc_bytes[j] = (uint8_t) (l & 0xF); }
                else       { sc_bytes[j - 8] |= (uint8_t) ((l & 0xF) << 4); }
                sc_bytes[8 + (j & 3)] |= (uint8_t) ((l >> 4) << (2 * (j >> 2)));
            }
            y[ib].d = __float2half(d_block);
        } else {
            for (int j = 0; j < 16; ++j) { s_qsc[j] = 0; }
            y[ib].d = __float2half(0.0f);
        }
        for (int b = 0; b < 12; ++b) { y[ib].scales[b] = sc_bytes[b]; }
    }
    __syncthreads();

    if (tid < 16) {
        const float d = __half2float(y[ib].d) * (float) s_qsc[tid];
        if (d != 0.0f) {
            const float inv_d = 1.0f / d;
            for (int ii = 0; ii < 16; ++ii) {
                int l = __float2int_rn(xs[16 * tid + ii] * inv_d);
                l = max(-4, min(3, l));
                sL[16 * tid + ii] = (int8_t) (l + 4);
            }
        }
    }
    __syncthreads();

    if (tid < 32) {
        uint8_t hm = 0;
        for (int b = 0; b < 8; ++b) {
            int8_t v = sL[b * 32 + tid];
            if (v > 3) {
                hm |= (uint8_t) (1u << b);
                v = (int8_t) (v - 4);
            }
            sL[b * 32 + tid] = v;
        }
        y[ib].hmask[tid] = hm;
        y[ib].qs[tid]      = (uint8_t) (sL[tid]       | (sL[tid + 32]  << 2) | (sL[tid + 64]  << 4) | (sL[tid + 96]  << 6));
        y[ib].qs[32 + tid] = (uint8_t) (sL[128 + tid] | (sL[160 + tid] << 2) | (sL[192 + tid] << 4) | (sL[224 + tid] << 6));
    }
}

void ggml_cuda_requant_k_to_q3_k(const void * vx_d, void * dst_d, ggml_type src_type, int64_t nelem, cudaStream_t stream) {
    const int64_t nb = nelem / QK_K;
    if (nb <= 0) { return; }
    switch (src_type) {
        case GGML_TYPE_Q6_K:   requant_k_to_q3_k_kernel<GGML_TYPE_Q6_K>  <<<(unsigned) nb, 64, 0, stream>>>(vx_d, (block_q3_K *) dst_d, nb); break;
        case GGML_TYPE_Q5_K:   requant_k_to_q3_k_kernel<GGML_TYPE_Q5_K>  <<<(unsigned) nb, 64, 0, stream>>>(vx_d, (block_q3_K *) dst_d, nb); break;
        case GGML_TYPE_Q4_K:   requant_k_to_q3_k_kernel<GGML_TYPE_Q4_K>  <<<(unsigned) nb, 64, 0, stream>>>(vx_d, (block_q3_K *) dst_d, nb); break;
        case GGML_TYPE_IQ4_XS: requant_k_to_q3_k_kernel<GGML_TYPE_IQ4_XS><<<(unsigned) nb, 64, 0, stream>>>(vx_d, (block_q3_K *) dst_d, nb); break;
        case GGML_TYPE_MXFP4:  requant_k_to_q3_k_kernel<GGML_TYPE_MXFP4> <<<(unsigned) nb, 64, 0, stream>>>(vx_d, (block_q3_K *) dst_d, nb); break;
        default: GGML_ABORT("unsupported src_type for requant_k_to_q3_k");
    }
}

static __device__ __forceinline__ float make_qp_quants_dev(
        const float * __restrict__ x, const float * __restrict__ qw, uint8_t * __restrict__ L) {
    float maxv = 0.0f;
    for (int i = 0; i < 16; ++i) {
        if (x[i] > maxv) { maxv = x[i]; }
    }
    if (maxv < 1e-15f) {
        for (int i = 0; i < 16; ++i) { L[i] = 0; }
        return 0.0f;
    }
    float best_iscale = 15.0f / maxv;
    float sumlx = 0.0f, suml2 = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const int l = max(0, min(15, __float2int_rn(best_iscale * x[i])));
        const float w = qw[i];
        sumlx += w * x[i] * (float) l;
        suml2 += w * (float) (l * l);
    }
    float scale = suml2 > 0.0f ? (sumlx / suml2) : 0.0f;
    float best  = scale * sumlx;
    for (int is = -4; is <= 4; ++is) {
        if (is == 0) { continue; }
        const float iscale = (15.0f + 0.1f * (float) is) / maxv;
        float slx = 0.0f, sl2 = 0.0f;
        for (int i = 0; i < 16; ++i) {
            const int l = max(0, min(15, __float2int_rn(iscale * x[i])));
            const float w = qw[i];
            slx += w * x[i] * (float) l;
            sl2 += w * (float) (l * l);
        }
        if (sl2 > 0.0f) {
            const float sc = slx / sl2;
            if (sc * slx > best) {
                best_iscale = iscale;
                scale = sc;
                best  = sc * slx;
            }
        }
    }
    float sumlx_f = 0.0f, suml2_f = 0.0f;
    for (int i = 0; i < 16; ++i) {
        L[i] = (uint8_t) max(0, min(15, __float2int_rn(best_iscale * x[i])));
        sumlx_f += qw[i] * x[i] * (float) L[i];
        suml2_f += qw[i] * (float) (L[i] * L[i]);
    }
    for (int itry = 0; itry < 5; ++itry) {
        int n_changed = 0;
        for (int i = 0; i < 16; ++i) {
            const float w = qw[i];
            float slx = sumlx_f - w * x[i] * (float) L[i];
            float sl2 = suml2_f - w * (float) (L[i] * L[i]);
            if (slx > 0.0f && sl2 > 0.0f) {
                const int new_l = max(0, min(15, __float2int_rn(x[i] * sl2 / slx)));
                if (new_l != (int) L[i]) {
                    slx += w * x[i] * (float) new_l;
                    sl2 += w * (float) (new_l * new_l);
                    if (slx * slx * suml2_f > sumlx_f * sumlx_f * sl2) {
                        L[i] = (uint8_t) new_l;
                        sumlx_f = slx;
                        suml2_f = sl2;
                        ++n_changed;
                    }
                }
            }
        }
        if (!n_changed) { break; }
    }
    return suml2_f > 0.0f ? (sumlx_f / suml2_f) : 0.0f;
}

static __device__ __forceinline__ float make_qkx2_q2_dev(const float * __restrict__ x, uint8_t * __restrict__ L, float * __restrict__ the_min, float * __restrict__ out_sw) {
    float minv = x[0];
    float maxv = x[0];
    float sum_x2 = x[0] * x[0];
    for (int i = 1; i < 16; ++i) {
        if (x[i] < minv) { minv = x[i]; }
        if (x[i] > maxv) { maxv = x[i]; }
        sum_x2 += x[i] * x[i];
    }
    const float sigma2 = sum_x2 * (1.0f / 16.0f);
    float sum_w = 0.0f, sum_x = 0.0f;
    float w_arr[16];
    for (int i = 0; i < 16; ++i) {
        const float w = sqrtf(sigma2 + x[i] * x[i]);
        w_arr[i] = w;
        sum_w += w;
        sum_x += w * x[i];
    }
    *out_sw = sum_w;
    if (minv > 0.0f) { minv = 0.0f; }
    if (maxv == minv || sum_w < 1e-30f) {
        for (int i = 0; i < 16; ++i) { L[i] = 0; }
        *the_min = -minv;
        return 0.0f;
    }
    const float inv_range = 1.0f / (maxv - minv);
    float iscale = 3.0f * inv_range;
    float scale  = (maxv - minv) * (1.0f / 3.0f);
    float best_error = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const float v = iscale * (x[i] - minv);
        const int l = v > 0.0f ? __float2int_rn(fminf(v, 3.0f)) : 0;
        L[i] = (uint8_t) l;
        const float diff = scale * (float) l + minv - x[i];
        best_error += w_arr[i] * diff * diff;
    }
    uint8_t Laux[16];
    for (int is = 0; is <= 36; ++is) {
        const float cur_inv_range = (maxv > minv) ? (1.0f / (maxv - minv)) : 0.0f;
        iscale = (2.1f + 0.05f * (float) is) * cur_inv_range;
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
        for (int i = 0; i < 16; ++i) {
            const float v = iscale * (x[i] - minv);
            const int l = v > 0.0f ? __float2int_rn(fminf(v, 3.0f)) : 0;
            Laux[i] = (uint8_t) l;
            const float w = w_arr[i];
            sum_l  += w * (float) l;
            sum_l2 += w * (float) (l * l);
            sum_xl += w * (float) l * x[i];
        }
        const float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0.0f) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min   = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0.0f) {
                this_min = 0.0f;
                this_scale = sum_xl / sum_l2;
            }
            if (this_scale > 0.0f) {
                float cur_error = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    const float diff = this_scale * (float) Laux[i] + this_min - x[i];
                    cur_error += w_arr[i] * diff * diff;
                }
                if (cur_error < best_error) {
                    for (int i = 0; i < 16; ++i) { L[i] = Laux[i]; }
                    best_error = cur_error;
                    scale = this_scale;
                    minv  = this_min;
                }
            }
        }
    }
    *the_min = -minv;
    return scale;
}

template <ggml_type src_type>
static __global__ void requant_k_to_q2_k_kernel(const void * __restrict__ vx, block_q2_K * __restrict__ y, const int64_t nb) {
    const int64_t ib = blockIdx.x;
    if (ib >= nb) { return; }
    const int tid = threadIdx.x;

    __shared__ float   xs[QK_K];
    __shared__ uint8_t sL[QK_K];
    __shared__ float   s_sc[16];
    __shared__ float   s_mn[16];
    __shared__ float   s_sw[16];

    if constexpr (src_type == GGML_TYPE_Q6_K) {
        dequantize_q6_K<float>(vx, ib, xs, tid);
    } else if constexpr (src_type == GGML_TYPE_Q5_K) {
        dequantize_q5_K<float>(vx, ib, xs, tid);
    } else if constexpr (src_type == GGML_TYPE_Q3_K) {
        dequantize_q3_K<float>(vx, ib, xs, tid);
    } else if (tid < 32) {
        if constexpr (src_type == GGML_TYPE_IQ4_XS) {
            dequantize_iq4_xs<float>(vx, ib, xs, tid);
        } else if constexpr (src_type == GGML_TYPE_MXFP4) {
            dequantize_mxfp4<float>(vx, ib, xs, tid);
        } else {
            dequantize_q4_K<float>(vx, ib, xs, tid);
        }
    }
    __syncthreads();

    if (tid < 16) {
        const float * xsub = xs + 16 * tid;
        s_sc[tid] = make_qkx2_q2_dev(xsub, sL + 16 * tid, &s_mn[tid], &s_sw[tid]);
    }
    __syncthreads();

    if (tid == 0) {
        uint8_t ls[16], lm[16];
        const float d_sc = make_qp_quants_dev(s_sc, s_sw, ls);
        const float d_mn = make_qp_quants_dev(s_mn, s_sw, lm);
        for (int j = 0; j < 16; ++j) {
            y[ib].scales[j] = (uint8_t) ((ls[j] & 0xF) | ((lm[j] & 0xF) << 4));
        }
        y[ib].dm = make_half2(__float2half(d_sc), __float2half(d_mn));
    }
    __syncthreads();

    if (tid < 16) {
        const uint8_t scb = y[ib].scales[tid];
        const float2 dm2  = __half22float2(y[ib].dm);
        const float d     = dm2.x * (float) (scb & 0xF);
        if (d != 0.0f) {
            const float dm    = dm2.y * (float) (scb >> 4);
            const float inv_d = 1.0f / d;
            for (int ii = 0; ii < 16; ++ii) {
                int l = __float2int_rn((xs[16 * tid + ii] + dm) * inv_d);
                sL[16 * tid + ii] = (uint8_t) max(0, min(3, l));
            }
        }
    }
    __syncthreads();

    if (tid < 32) {
        y[ib].qs[tid]      = (uint8_t) (sL[tid]       | (sL[tid + 32]  << 2) | (sL[tid + 64]  << 4) | (sL[tid + 96]  << 6));
        y[ib].qs[32 + tid] = (uint8_t) (sL[128 + tid] | (sL[160 + tid] << 2) | (sL[192 + tid] << 4) | (sL[224 + tid] << 6));
    }
}

void ggml_cuda_requant_k_to_q2_k(const void * vx_d, void * dst_d, ggml_type src_type, int64_t nelem, cudaStream_t stream) {
    const int64_t nb = nelem / QK_K;
    if (nb <= 0) { return; }
    switch (src_type) {
        case GGML_TYPE_Q6_K:   requant_k_to_q2_k_kernel<GGML_TYPE_Q6_K>  <<<(unsigned) nb, 64, 0, stream>>>(vx_d, (block_q2_K *) dst_d, nb); break;
        case GGML_TYPE_Q5_K:   requant_k_to_q2_k_kernel<GGML_TYPE_Q5_K>  <<<(unsigned) nb, 64, 0, stream>>>(vx_d, (block_q2_K *) dst_d, nb); break;
        case GGML_TYPE_Q4_K:   requant_k_to_q2_k_kernel<GGML_TYPE_Q4_K>  <<<(unsigned) nb, 64, 0, stream>>>(vx_d, (block_q2_K *) dst_d, nb); break;
        case GGML_TYPE_Q3_K:   requant_k_to_q2_k_kernel<GGML_TYPE_Q3_K>  <<<(unsigned) nb, 64, 0, stream>>>(vx_d, (block_q2_K *) dst_d, nb); break;
        case GGML_TYPE_IQ4_XS: requant_k_to_q2_k_kernel<GGML_TYPE_IQ4_XS><<<(unsigned) nb, 64, 0, stream>>>(vx_d, (block_q2_K *) dst_d, nb); break;
        case GGML_TYPE_MXFP4:  requant_k_to_q2_k_kernel<GGML_TYPE_MXFP4> <<<(unsigned) nb, 64, 0, stream>>>(vx_d, (block_q2_K *) dst_d, nb); break;
        default: GGML_ABORT("unsupported src_type for requant_k_to_q2_k");
    }
}
