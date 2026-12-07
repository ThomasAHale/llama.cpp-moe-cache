#include "mmvq.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <cstdint>
#include <type_traits>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10 || __CUDA_ARCH__ == GGML_CUDA_CC_ADA_LOVELACE
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2) || defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_MXFP4:   return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q2_K:    return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_Q3_K:    return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_Q6_K:    return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_Q8_0:    return MMVQ_MAX_BATCH_SIZE;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID
    // (opt-in LLAMA_CUDA_MMQ_FEW_ADA=1 lowers Ada threshold to 1 for mmq-few-supported types so n_tok=2..8 uses mmq-few).
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            static const bool mmq_few_ada = [] {
                const char * v = getenv("LLAMA_CUDA_MMQ_FEW_ADA");
                return v && atoi(v) != 0;
            }();
            if (mmq_few_ada && (type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
                                type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0 ||
                                type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ3_S)) {
                return 1;
            }
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, int small_k = 0, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        if (ncols_dst == 1 && (small_k == 4 || small_k == 5)) {
            return 4;
        }
        if (ncols_dst == 1 && small_k == 2) {
            return 1;
        }
        if (ncols_dst == 1 && small_k == 3) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        if (ncols_dst == 1 && (small_k == 4 || small_k == 5)) {
            return 4;
        }
        if (ncols_dst == 1 && small_k == 2) {
            return 1;
        }
        if (ncols_dst == 1 && small_k == 3) {
            return 2;
        }
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_MXFP4:
                    return 4;
                default:
                    return 1;
            }
        }
        return ncols_dst <= 4 ? 4 : (ncols_dst <= 8 ? 2 : 1);
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return ncols_dst <= 4 ? 4 : (ncols_dst <= 8 ? 2 : 1);
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && small_k == 0 && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, int small_k = 0, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k == 4 || small_k == 5) {
                    return 2 * nwarps;
                }
                if (small_k == 2 || small_k == 3) {
                    return 2;
                }
                if (small_k == 1) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        if (ncols_dst == 1) {
            if (small_k == 4 || small_k == 5) {
                return 2 * nwarps;
            }
            if (small_k == 2 || small_k == 3) {
                return 2;
            }
            if (small_k == 1) {
                return nwarps;
            }
            if (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q2_K) {
                return 2;
            }
            return 1;
        }
        return ncols_dst <= 8 ? 2 : 1;
    }
    return 1;
}

static __device__ __forceinline__ float vec_dot_q6_K_q8_1_preloaded_m6(
        const void * __restrict__ vbq, const int & kbx, const int & iqs,
        const int (&u)[VDR_Q6_K_Q8_1_MMVQ * QR6_K], const float (&d8)[QR6_K], const int (&m6)[QR6_K]) {
    const block_q6_K * bq6_K = (const block_q6_K *) vbq + kbx;
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    int vl[VDR_Q6_K_Q8_1_MMVQ];
    int vh[VDR_Q6_K_Q8_1_MMVQ];
#pragma unroll
    for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
        vl[j] = get_int_b2(bq6_K->ql, iqs + j);
        vh[j] = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4) + j) >> vh_shift;
    }
    const int8_t * scales = bq6_K->scales + scale_offset;
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        int sumi = m6[i];
#pragma unroll
        for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
            const int vil = (vl[j] >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((vh[j] >> (4 * i)) << 4) & 0x30303030;
            sumi = ggml_cuda_dp4a(vil | vih, u[VDR_Q6_K_Q8_1_MMVQ * i + j], sumi);
        }
        sumf += d8[i] * (sumi * scales[4 * i]);
    }
    return __half2float(bq6_K->d) * sumf;
}

static __device__ __forceinline__ float vec_dot_q8_0_q8_1_preloaded(
        const void * __restrict__ vbq, const int & kbx, const int & iqs,
        const int (&u)[VDR_Q8_0_Q8_1_MMVQ], const half d8) {
    const block_q8_0 * bq8_0 = (const block_q8_0 *) vbq + kbx;
    int v[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
    for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) {
        v[i] = get_int_b2(bq8_0->qs, iqs + i);
    }
    return vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v, u, bq8_0->d, d8);
}

template <ggml_type type, int ncols_dst, bool has_fusion, int small_k = 0, bool halve_iters = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    int           row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    if constexpr (!has_fusion && ncols_dst <= MMVQ_MAX_BATCH_SIZE) {
        if (fusion.multi_n > 1) {
            int m = 0;
#pragma unroll
            for (int k = 1; k < ggml_cuda_mm_fusion_args_device::GGML_CUDA_MM_MULTI_MAX; ++k) {
                if (k < fusion.multi_n && blockIdx.x >= fusion.multi_block_off[k]) {
                    m = k;
                }
            }
            vx             = fusion.multi_vx[m];
            dst            = fusion.multi_dst[m];
            stride_col_dst = fusion.multi_nrows[m];
            row0           = rows_per_cuda_block * (blockIdx.x - fusion.multi_block_off[m]);
        }
    }

    const bool shared_expert = fusion.shared_up != nullptr && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
        if (fusion.shared_vy) {
            vy = fusion.shared_vy;
        }
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    sample_dst = blockIdx.z;
    if (ncols_dst == 1 && ids) {
        const int32_t id = shared_expert ? 0 : ids[channel_dst];
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero
            if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
                dst[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x] = 0.0f;
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
            if (use_bias) {
                x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    if constexpr (has_fusion && ncols_dst == 1) {
        if (fusion.moe_weights != nullptr) {
            for (uint32_t e = 0; e < fusion.moe_n_experts; ++e) {
                const int32_t id_signed = ids[e];
                if (id_signed < 0) {
                    continue; // pruned slot from Dynamic Top-K: warp-uniform skip, 0 loads, no NaN
                }
                const float w = (fusion.moe_expert_scale ? fusion.moe_expert_scale[e] : 1.0f) * fusion.moe_weights[e];
                const uint32_t cx = (uint32_t) id_signed;
                const uint32_t cy = fastmodulo(e, nchannels_y);
                const block_q8_1 * y = ((const block_q8_1 *) vy) + cy * stride_channel_y;
                const int kbx_offset = cx * stride_channel_x + row0 * stride_row_x;
                float tmp_e[rows_per_cuda_block] = { 0.0f };
                for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                    const int kby = kbx * (qk / QK8_1);
                    const int kqs = vdr * (tid % (qi / vdr));
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp_e[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i * stride_row_x + kbx, kqs);
                    }
                }
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[0][i] += tmp_e[i] * w;
                }
            }
            goto mmvq_epilogue;
        }
    }

    {
    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    if constexpr ((type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_MXFP4) && small_k != 4 && small_k != 5) {
        if (shared_expert && fusion.shared_q8_0) {
            constexpr int qi8 = QI8_0;
            constexpr int vdr8 = VDR_Q8_0_Q8_1_MMVQ;
            constexpr int blocks_per_iter8 = vdr8 * nwarps * warp_size / qi8;
            const int blocks_per_row8 = ncols_x / QK8_0;
            const int kbx_off8 = row0 * blocks_per_row8;
            for (int kbx = tid / (qi8 / vdr8); kbx < blocks_per_row8; kbx += blocks_per_iter8) {
                const int kqs = vdr8 * (tid % (qi8 / vdr8));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp[j][i] += vec_dot_q8_0_q8_1(vx, &y[j*stride_col_y + kbx], kbx_off8 + i*blocks_per_row8 + kbx, kqs);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_q8_0_q8_1(vgate, &y[j*stride_col_y + kbx], kbx_off8 + i*blocks_per_row8 + kbx, kqs);
                            }
                        }
                    }
                }
            }
            goto mmvq_epilogue;
        }
    }

    if constexpr ((type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K) && small_k != 4 && small_k != 5) {
        if (shared_expert && fusion.shared_q5_k) {
            constexpr int qi5 = QI5_K;
            constexpr int vdr5 = VDR_Q5_K_Q8_1_MMVQ;
            constexpr int blocks_per_iter5 = vdr5 * nwarps * warp_size / qi5;
            for (int kbx = tid / (qi5 / vdr5); kbx < blocks_per_row_x; kbx += blocks_per_iter5) {
                const int kby = kbx * (QK_K / QK8_1);
                const int kqs = vdr5 * (tid % (qi5 / vdr5));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp[j][i] += vec_dot_q5_K_q8_1(vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_q5_K_q8_1(vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                            }
                        }
                    }
                }
            }
            goto mmvq_epilogue;
        }
        if (shared_expert && fusion.shared_q6_k) {
            constexpr int qi6 = QI6_K;
            constexpr int vdr6 = VDR_Q6_K_Q8_1_MMVQ;
            constexpr int blocks_per_iter6 = vdr6 * nwarps * warp_size / qi6;
            for (int kbx = tid / (qi6 / vdr6); kbx < blocks_per_row_x; kbx += blocks_per_iter6) {
                const int kby = kbx * (QK_K / QK8_1);
                const int kqs = vdr6 * (tid % (qi6 / vdr6));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp[j][i] += vec_dot_q6_K_q8_1(vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_q6_K_q8_1(vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                            }
                        }
                    }
                }
            }
            goto mmvq_epilogue;
        }
    }

    if constexpr ((type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K) && small_k != 4 && small_k != 5) {
        if (shared_expert && fusion.shared_q4_k) {
            constexpr int qi4 = QI4_K;
            constexpr int vdr4 = VDR_Q4_K_Q8_1_MMVQ;
            constexpr int blocks_per_iter4 = vdr4 * nwarps * warp_size / qi4;
            for (int kbx = tid / (qi4 / vdr4); kbx < blocks_per_row_x; kbx += blocks_per_iter4) {
                const int kby = kbx * (QK_K / QK8_1);
                const int kqs = vdr4 * (tid % (qi4 / vdr4));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp[j][i] += vec_dot_q4_K_q8_1(vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_q4_K_q8_1(vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                            }
                        }
                    }
                }
            }
            goto mmvq_epilogue;
        }
    }

    // 4-warp half-warp parallelization for tiny K (e.g. K=512 down_exps/down_shexp for Q2_K..Q6_K):
    // 4 independent warps x 2 rows/warp = 8 rows/CTA, zero shared memory / syncthreads, 100% SM89 occupancy.
    if constexpr (small_k == 4 && !has_fusion && (qi/vdr) <= (warp_size/2)) {
        constexpr int half_w = warp_size / 2;
        const int row_w  = 2 * threadIdx.y + (threadIdx.x / half_w);
        const int lane_h = threadIdx.x % half_w;
        const int kbx    = lane_h / (qi/vdr);
        const int kqs    = vdr * (lane_h % (qi/vdr));
        const int kby    = kbx * (qk/QK8_1);
        const uint32_t max_row = ids ? stride_channel_dst : stride_col_dst;
        const bool active = (kbx < blocks_per_row_x) && (uint32_t(row0 + row_w) < max_row);
        dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + row_w;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            float val = active ? vec_dot_q_cuda(vx, &y[j*stride_col_y + kby], kbx_offset + row_w*stride_row_x + kbx, kqs) : 0.0f;
            val = warp_reduce_sum<half_w>(val);
            if (lane_h == 0 && uint32_t(row0 + row_w) < max_row) {
                dst[j*stride_col_dst] = val * fusion.out_scale;
            }
        }
        return;
    }

    // 4-warp single-iteration full-warp tiny-K (e.g. K=512 down_exps/down_shexp for Q3_K/Q4_K where blocks_per_row_x == 2):
    // 4 independent warps x 2 rows/warp = 8 rows/CTA, preloaded Q8_1 across 2 rows, zero shared memory / syncthreads, 100% SM89 occupancy.
    if constexpr (small_k == 5 && !has_fusion && ncols_dst == 1 && (qi/vdr) <= warp_size) {
        const int row_w0 = 2 * threadIdx.y;
        const int row_w1 = row_w0 + 1;
        const int kbx    = threadIdx.x / (qi/vdr);
        const int kqs    = vdr * (threadIdx.x % (qi/vdr));
        const int kby    = kbx * (qk/QK8_1);
        const uint32_t max_row = ids ? stride_channel_dst : stride_col_dst;
        const bool k_ok    = kbx < blocks_per_row_x;
        const bool active0 = k_ok && uint32_t(row0 + row_w0) < max_row;
        const bool active1 = k_ok && uint32_t(row0 + row_w1) < max_row;
        float val0 = 0.0f;
        float val1 = 0.0f;
        if constexpr (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_MXFP4) {
            if (shared_expert && fusion.shared_q8_0) {
                constexpr int lpb8 = QI8_0 / VDR_Q8_0_Q8_1_MMVQ;
                constexpr int bpi8 = warp_size / lpb8;
                const int blocks_per_row8 = ncols_x / QK8_0;
                const int kbx_off8 = (row0 + row_w0) * blocks_per_row8;
                for (int kbx8 = threadIdx.x / lpb8; kbx8 < blocks_per_row8; kbx8 += bpi8) {
                    const int kqs8 = VDR_Q8_0_Q8_1_MMVQ * (threadIdx.x % lpb8);
                    if (uint32_t(row0 + row_w0) < max_row) { val0 += vec_dot_q8_0_q8_1(vx, &y[kbx8], kbx_off8 + kbx8, kqs8); }
                    if (uint32_t(row0 + row_w1) < max_row) { val1 += vec_dot_q8_0_q8_1(vx, &y[kbx8], kbx_off8 + blocks_per_row8 + kbx8, kqs8); }
                }
                goto small_k5_reduce;
            }
        }
        if constexpr (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K) {
            if (shared_expert && fusion.shared_q5_k) {
                constexpr int lpb5 = QI5_K / VDR_Q5_K_Q8_1_MMVQ;
                constexpr int bpi5 = warp_size / lpb5;
                const int kqs5 = VDR_Q5_K_Q8_1_MMVQ * (threadIdx.x % lpb5);
                for (int kbx5 = threadIdx.x / lpb5; kbx5 < blocks_per_row_x; kbx5 += bpi5) {
                    const int kby5 = kbx5 * (QK_K / QK8_1);
                    if (uint32_t(row0 + row_w0) < max_row) { val0 += vec_dot_q5_K_q8_1(vx, &y[kby5], kbx_offset + row_w0*stride_row_x + kbx5, kqs5); }
                    if (uint32_t(row0 + row_w1) < max_row) { val1 += vec_dot_q5_K_q8_1(vx, &y[kby5], kbx_offset + row_w1*stride_row_x + kbx5, kqs5); }
                }
                goto small_k5_reduce;
            }
            if (shared_expert && fusion.shared_q6_k) {
                constexpr int lpb6 = QI6_K / VDR_Q6_K_Q8_1_MMVQ;
                constexpr int bpi6 = warp_size / lpb6;
                const int kqs6 = VDR_Q6_K_Q8_1_MMVQ * (threadIdx.x % lpb6);
                for (int kbx6 = threadIdx.x / lpb6; kbx6 < blocks_per_row_x; kbx6 += bpi6) {
                    const int kby6 = kbx6 * (QK_K / QK8_1);
                    const block_q8_1 * bq8_1 = &y[kby6];
                    const int bq8_offset = 2 * QR6_K * (kqs6 / (QI6_K / 2)) + (kqs6 % (QI6_K / 2)) / (QI6_K / 4);
                    const int iqs8 = kqs6 % QI8_1;
                    int u[VDR_Q6_K_Q8_1_MMVQ * QR6_K];
                    float d8[QR6_K];
                    int m6[QR6_K];
#pragma unroll
                    for (int ii = 0; ii < QR6_K; ++ii) {
                        int mi = 0;
#pragma unroll
                        for (int jj = 0; jj < VDR_Q6_K_Q8_1_MMVQ; ++jj) {
                            const int uv = get_int_b4(bq8_1[bq8_offset + 2 * ii].qs, iqs8 + jj);
                            u[VDR_Q6_K_Q8_1_MMVQ * ii + jj] = uv;
                            mi = ggml_cuda_dp4a(0xE0E0E0E0, uv, mi);
                        }
                        d8[ii] = __low2float(bq8_1[bq8_offset + 2 * ii].ds);
                        m6[ii] = mi;
                    }
                    if (uint32_t(row0 + row_w0) < max_row) { val0 += vec_dot_q6_K_q8_1_preloaded_m6(vx, kbx_offset + row_w0*stride_row_x + kbx6, kqs6, u, d8, m6); }
                    if (uint32_t(row0 + row_w1) < max_row) { val1 += vec_dot_q6_K_q8_1_preloaded_m6(vx, kbx_offset + row_w1*stride_row_x + kbx6, kqs6, u, d8, m6); }
                }
                goto small_k5_reduce;
            }
        }
        if constexpr (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K) {
            if (shared_expert && fusion.shared_q4_k) {
                constexpr int lpb4 = QI4_K / VDR_Q4_K_Q8_1_MMVQ;
                constexpr int bpi4 = warp_size / lpb4;
                const int kqs4 = VDR_Q4_K_Q8_1_MMVQ * (threadIdx.x % lpb4);
                for (int kbx4 = threadIdx.x / lpb4; kbx4 < blocks_per_row_x; kbx4 += bpi4) {
                    const int kby4 = kbx4 * (QK_K / QK8_1);
                    const block_q8_1 * bq8_1 = &y[kby4];
                    const int bq8_offset = QR4_K * ((kqs4/2) / (QI8_1/2));
                    const int q8_off = (kqs4/2) % 4;
                    int u[2*QR4_K];
                    float d8[QR4_K];
                    float m8[QR4_K];
#pragma unroll
                    for (int ii = 0; ii < QR4_K; ++ii) {
                        const block_q8_1 * bq8i = bq8_1 + bq8_offset + ii;
                        d8[ii] = __low2float(bq8i->ds);
                        const int * q8 = (const int *)bq8i->qs + q8_off;
                        const int u0 = q8[0];
                        const int u1 = q8[4];
                        u[2*ii+0] = u0;
                        u[2*ii+1] = u1;
                        const int dot2 = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, 0));
                        m8[ii] = d8[ii] * (float) dot2;
                    }
                    if (uint32_t(row0 + row_w0) < max_row) { val0 += vec_dot_q4_K_q8_1_preloaded(vx, kbx_offset + row_w0*stride_row_x + kbx4, kqs4, u, d8, m8); }
                    if (uint32_t(row0 + row_w1) < max_row) { val1 += vec_dot_q4_K_q8_1_preloaded(vx, kbx_offset + row_w1*stride_row_x + kbx4, kqs4, u, d8, m8); }
                }
                goto small_k5_reduce;
            }
        }
        if constexpr (type == GGML_TYPE_Q3_K) {
            if (!shared_expert && blocks_per_row_x <= (warp_size / 2) / (QI3_K / VDR_Q3_K_Q8_1_MMVQ)) {
                constexpr int half_w = warp_size / 2;
                const int row_w  = row_w0 + (threadIdx.x / half_w);
                const int lane_h = threadIdx.x % half_w;
                const int kbxh   = lane_h / (QI3_K / VDR_Q3_K_Q8_1_MMVQ);
                const int kqsh   = VDR_Q3_K_Q8_1_MMVQ * (lane_h % (QI3_K / VDR_Q3_K_Q8_1_MMVQ));
                const int kbyh   = kbxh * (QK_K / QK8_1);
                float val = (kbxh < blocks_per_row_x && uint32_t(row0 + row_w) < max_row)
                    ? vec_dot_q3_K_q8_1(vx, &y[kbyh], kbx_offset + row_w*stride_row_x + kbxh, kqsh) : 0.0f;
                val = warp_reduce_sum<half_w>(val);
                if (lane_h == 0 && uint32_t(row0 + row_w) < max_row) {
                    dst[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + row_w] = val * fusion.out_scale;
                }
                return;
            }
        }
        {
            constexpr int bpi_1w = warp_size / (qi / vdr);
            const bool act0 = uint32_t(row0 + row_w0) < max_row;
            const bool act1 = uint32_t(row0 + row_w1) < max_row;
            for (int kbx_i = kbx; kbx_i < blocks_per_row_x; kbx_i += bpi_1w) {
                const int kby_i = kbx_i * (qk / QK8_1);
                if constexpr (type == GGML_TYPE_Q3_K) {
                    const block_q8_1 * bq8_1 = &y[kby_i];
                    const int bq8_offset = QR3_K * (kqs / (QI3_K/2));
                    const int iqs8 = kqs % QI8_1;
                    int u[VDR_Q3_K_Q8_1_MMVQ*QR3_K];
                    float d8[QR3_K];
#pragma unroll
                    for (int ii = 0; ii < QR3_K; ++ii) {
#pragma unroll
                        for (int jj = 0; jj < VDR_Q3_K_Q8_1_MMVQ; ++jj) {
                            u[VDR_Q3_K_Q8_1_MMVQ*ii + jj] = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                        }
                        d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                    }
                    if (act0) { val0 += vec_dot_q3_K_q8_1_preloaded(vx, kbx_offset + row_w0*stride_row_x + kbx_i, kqs, u, d8); }
                    if (act1) { val1 += vec_dot_q3_K_q8_1_preloaded(vx, kbx_offset + row_w1*stride_row_x + kbx_i, kqs, u, d8); }
                } else if constexpr (type == GGML_TYPE_Q2_K) {
                    const block_q8_1 * bq8_1 = &y[kby_i];
                    const int bq8_offset = QR2_K * (kqs / QI8_1);
                    const int iqs8 = kqs % QI8_1;
                    int u[VDR_Q2_K_Q8_1_MMVQ * QR2_K];
                    float d8[QR2_K], m8[QR2_K];
#pragma unroll
                    for (int ii = 0; ii < QR2_K; ++ii) {
                        int sumi_m = 0;
#pragma unroll
                        for (int jj = 0; jj < VDR_Q2_K_Q8_1_MMVQ; ++jj) {
                            const int uval = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                            u[VDR_Q2_K_Q8_1_MMVQ * ii + jj] = uval;
                            sumi_m = ggml_cuda_dp4a(0x01010101, uval, sumi_m);
                        }
                        d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                        m8[ii] = d8[ii] * (float) sumi_m;
                    }
                    if (act0) { val0 += vec_dot_q2_K_q8_1_preloaded(vx, kbx_offset + row_w0*stride_row_x + kbx_i, kqs, u, d8, m8); }
                    if (act1) { val1 += vec_dot_q2_K_q8_1_preloaded(vx, kbx_offset + row_w1*stride_row_x + kbx_i, kqs, u, d8, m8); }
                } else if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
                    const block_q8_1 * bq8_1 = &y[kby_i];
                    constexpr int qr = (type == GGML_TYPE_Q4_K) ? QR4_K : QR5_K;
                    const int bq8_offset = qr * ((kqs/2) / (QI8_1/2));
                    const int q8_off = (kqs/2) % 4;
                    int u[2*qr];
                    float d8[qr];
                    float m8[qr];
#pragma unroll
                    for (int ii = 0; ii < qr; ++ii) {
                        const block_q8_1 * bq8i = bq8_1 + bq8_offset + ii;
                        d8[ii] = __low2float(bq8i->ds);
                        const int * q8 = (const int *)bq8i->qs + q8_off;
                        const int u0 = q8[0];
                        const int u1 = q8[4];
                        u[2*ii+0] = u0;
                        u[2*ii+1] = u1;
                        const int dot2 = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, 0));
                        m8[ii] = d8[ii] * (float) dot2;
                    }
                    if constexpr (type == GGML_TYPE_Q4_K) {
                        if (act0) { val0 += vec_dot_q4_K_q8_1_preloaded(vx, kbx_offset + row_w0*stride_row_x + kbx_i, kqs, u, d8, m8); }
                        if (act1) { val1 += vec_dot_q4_K_q8_1_preloaded(vx, kbx_offset + row_w1*stride_row_x + kbx_i, kqs, u, d8, m8); }
                    } else {
                        if (act0) { val0 += vec_dot_q5_K_q8_1_preloaded(vx, kbx_offset + row_w0*stride_row_x + kbx_i, kqs, u, d8, m8); }
                        if (act1) { val1 += vec_dot_q5_K_q8_1_preloaded(vx, kbx_offset + row_w1*stride_row_x + kbx_i, kqs, u, d8, m8); }
                    }
                } else if constexpr (type == GGML_TYPE_Q6_K) {
                    const block_q8_1 * bq8_1 = &y[kby_i];
                    const int bq8_offset = 2 * QR6_K * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 4);
                    const int iqs8 = kqs % QI8_1;
                    int u[VDR_Q6_K_Q8_1_MMVQ * QR6_K];
                    float d8[QR6_K];
#pragma unroll
                    for (int ii = 0; ii < QR6_K; ++ii) {
#pragma unroll
                        for (int jj = 0; jj < VDR_Q6_K_Q8_1_MMVQ; ++jj) {
                            u[VDR_Q6_K_Q8_1_MMVQ * ii + jj] = get_int_b4(bq8_1[bq8_offset + 2 * ii].qs, iqs8 + jj);
                        }
                        d8[ii] = __low2float(bq8_1[bq8_offset + 2 * ii].ds);
                    }
                    if (act0) { val0 += vec_dot_q6_K_q8_1_preloaded(vx, kbx_offset + row_w0*stride_row_x + kbx_i, kqs, u, d8); }
                    if (act1) { val1 += vec_dot_q6_K_q8_1_preloaded(vx, kbx_offset + row_w1*stride_row_x + kbx_i, kqs, u, d8); }
                } else if constexpr (type == GGML_TYPE_Q8_0) {
                    const block_q8_1 * bq8_1 = &y[kby_i];
                    int u[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
                    for (int ii = 0; ii < VDR_Q8_0_Q8_1_MMVQ; ++ii) {
                        u[ii] = get_int_b4(bq8_1->qs, kqs + ii);
                    }
                    const half d8 = __low2half(bq8_1->ds);
                    if (act0) { val0 += vec_dot_q8_0_q8_1_preloaded(vx, kbx_offset + row_w0*stride_row_x + kbx_i, kqs, u, d8); }
                    if (act1) { val1 += vec_dot_q8_0_q8_1_preloaded(vx, kbx_offset + row_w1*stride_row_x + kbx_i, kqs, u, d8); }
                } else {
                    if (act0) { val0 += vec_dot_q_cuda(vx, &y[kby_i], kbx_offset + row_w0*stride_row_x + kbx_i, kqs); }
                    if (act1) { val1 += vec_dot_q_cuda(vx, &y[kby_i], kbx_offset + row_w1*stride_row_x + kbx_i, kqs); }
                }
            }
        }
small_k5_reduce:
        val0 = warp_reduce_sum<warp_size>(val0);
        val1 = warp_reduce_sum<warp_size>(val1);
        dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;
        if (threadIdx.x == 0) {
            if (uint32_t(row0 + row_w0) < max_row) { dst[row_w0] = val0 * fusion.out_scale; }
            if (uint32_t(row0 + row_w1) < max_row) { dst[row_w1] = val1 * fusion.out_scale; }
        }
        return;
    }

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10 || __CUDA_ARCH__ == GGML_CUDA_CC_ADA_LOVELACE
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            if constexpr (type == GGML_TYPE_Q2_K && (rows_per_cuda_block > 1 || has_fusion)) {
                const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby];
                const int bq8_offset = QR2_K * (kqs / QI8_1);
                const int iqs8 = kqs % QI8_1;
                int u[VDR_Q2_K_Q8_1_MMVQ*QR2_K];
                float d8[QR2_K];
                float m8[QR2_K];
#pragma unroll
                for (int ii = 0; ii < QR2_K; ++ii) {
                    int sumi_m = 0;
#pragma unroll
                    for (int jj = 0; jj < VDR_Q2_K_Q8_1_MMVQ; ++jj) {
                        const int uval = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                        u[VDR_Q2_K_Q8_1_MMVQ*ii + jj] = uval;
                        sumi_m = ggml_cuda_dp4a(0x01010101, uval, sumi_m);
                    }
                    d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                    m8[ii] = d8[ii] * (float) sumi_m;
                }
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[j][i] += vec_dot_q2_K_q8_1_preloaded(vx, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m8);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot_q2_K_q8_1_preloaded(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m8);
                        }
                    }
                }
            } else if constexpr (type == GGML_TYPE_Q3_K && (rows_per_cuda_block > 1 || has_fusion)) {
                const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby];
                const int bq8_offset = QR3_K * (kqs / (QI3_K/2));
                const int iqs8 = kqs % QI8_1;
                int u[VDR_Q3_K_Q8_1_MMVQ*QR3_K];
                float d8[QR3_K];
#pragma unroll
                for (int ii = 0; ii < QR3_K; ++ii) {
#pragma unroll
                    for (int jj = 0; jj < VDR_Q3_K_Q8_1_MMVQ; ++jj) {
                        u[VDR_Q3_K_Q8_1_MMVQ*ii + jj] = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                    }
                    d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                }
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[j][i] += vec_dot_q3_K_q8_1_preloaded(vx, kbx_offset + i*stride_row_x + kbx, kqs, u, d8);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot_q3_K_q8_1_preloaded(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u, d8);
                        }
                    }
                }
            } else if constexpr ((type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) && (rows_per_cuda_block > 1 || has_fusion)) {
                const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby];
                constexpr int qr = (type == GGML_TYPE_Q4_K) ? QR4_K : QR5_K;
                const int bq8_offset = qr * ((kqs/2) / (QI8_1/2));
                const int q8_off = (kqs/2) % 4;
                int u[2*qr];
                float d8[qr];
                float m8[qr];
#pragma unroll
                for (int ii = 0; ii < qr; ++ii) {
                    const block_q8_1 * bq8i = bq8_1 + bq8_offset + ii;
                    d8[ii] = __low2float(bq8i->ds);
                    const int * q8 = (const int *)bq8i->qs + q8_off;
                    const int u0 = q8[0];
                    const int u1 = q8[4];
                    u[2*ii+0] = u0;
                    u[2*ii+1] = u1;
                    const int dot2 = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, 0));
                    m8[ii] = d8[ii] * (float) dot2;
                }
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    if constexpr (type == GGML_TYPE_Q4_K) {
                        tmp[j][i] += vec_dot_q4_K_q8_1_preloaded(vx, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m8);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_q4_K_q8_1_preloaded(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m8);
                            }
                        }
                    } else {
                        tmp[j][i] += vec_dot_q5_K_q8_1_preloaded(vx, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m8);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_q5_K_q8_1_preloaded(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m8);
                            }
                        }
                    }
                }
            } else if constexpr (type == GGML_TYPE_Q6_K) {
                const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby];
                const int bq8_offset = 2 * QR6_K * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 4);
                const int iqs8 = kqs % QI8_1;
                int u[VDR_Q6_K_Q8_1_MMVQ * QR6_K];
                float d8[QR6_K];
#pragma unroll
                for (int ii = 0; ii < QR6_K; ++ii) {
#pragma unroll
                    for (int jj = 0; jj < VDR_Q6_K_Q8_1_MMVQ; ++jj) {
                        u[VDR_Q6_K_Q8_1_MMVQ * ii + jj] = get_int_b4(bq8_1[bq8_offset + 2 * ii].qs, iqs8 + jj);
                    }
                    d8[ii] = __low2float(bq8_1[bq8_offset + 2 * ii].ds);
                }
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[j][i] += vec_dot_q6_K_q8_1_preloaded(vx, kbx_offset + i*stride_row_x + kbx, kqs, u, d8);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot_q6_K_q8_1_preloaded(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u, d8);
                        }
                    }
                }
            } else if constexpr (type == GGML_TYPE_Q8_0) {
                const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby];
                int u[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
                for (int ii = 0; ii < VDR_Q8_0_Q8_1_MMVQ; ++ii) {
                    u[ii] = get_int_b4(bq8_1->qs, kqs + ii);
                }
                const half d8 = __low2half(bq8_1->ds);
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[j][i] += vec_dot_q8_0_q8_1_preloaded(vx, kbx_offset + i*stride_row_x + kbx, kqs, u, d8);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot_q8_0_q8_1_preloaded(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u, d8);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[j][i] += vec_dot_q_cuda(
                        vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot_q_cuda(
                                vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
        }
    }
    }

mmvq_epilogue:
    constexpr bool needs_shmem = (nwarps > 1) && (small_k != 4) && (small_k != 5);
    __shared__ float tmp_shared[needs_shmem ? nwarps-1 : 1][ncols_dst][needs_shmem ? rows_per_cuda_block : 1][needs_shmem ? warp_size : 1];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && needs_shmem) ? nwarps-1 : 1][ncols_dst][(has_fusion && needs_shmem) ? rows_per_cuda_block : 1][(has_fusion && needs_shmem) ? warp_size : 1];

    if constexpr (needs_shmem) {
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            if constexpr (needs_shmem) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                        }
                    }
                }
            }

            tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                }
            }

            if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < stride_col_dst)) {
                float result = tmp[j][i];
                if constexpr (has_fusion) {
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        result *= x_scales;
                    }
                    result += x_biases[j];
                    if (use_gate) {
                        float gate_value = tmp_gate[j][i];
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            gate_value *= gate_scales;
                        }
                        gate_value += gate_biases[j];
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI:
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                break;
                            case GGML_GLU_OP_SWIGLU_CLAMP:
                                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
                result *= fusion.out_scale;
                dst[j*stride_col_dst + i] = result;
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// 32-row/CTA specialization for FUSED_MUL_MAT_ID_6 (routed + shared up/gate/GLU, ncols_dst = 1..8):
// computes 32 consecutive rows per CTA (8 warps x 4 rows/warp) and quantizes directly into block_q8_1 cache
// so the following down_exps + down_shexp skip both quantize_row_q8_1_cuda launches (-96 launches/tok).
template <ggml_type type, bool multi_tok>
__launch_bounds__(8 * WARP_SIZE, 2)
static __global__ void mul_mat_vec_q_id6_q8_1(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr,
        const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t stride_col_y, const uint32_t stride_col_dst, const uint32_t ids_stride) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const uint32_t tok      = multi_tok ? blockIdx.x : 0u;
    const uint32_t row_blk  = multi_tok ? blockIdx.y : blockIdx.x;
    const uint32_t exp_idx  = multi_tok ? blockIdx.z : blockIdx.y;
    const uint32_t n_exp_g  = multi_tok ? (gridDim.z - 1) : (gridDim.y - 1);
    const int row0 = (int) row_blk * QK8_1;
    // Schedule shared expert on exp_idx == 0 so it launches first instead of tail-straggling behind routed experts.
    const bool shared_expert = (exp_idx == 0);
    const uint32_t r_idx     = shared_expert ? 0u : (exp_idx - 1u);

    const void * GGML_CUDA_RESTRICT vx    = shared_expert ? fusion.shared_up   : vx_ptr;
    const void * GGML_CUDA_RESTRICT vgate = shared_expert ? fusion.shared_gate : fusion.gate;
    float      * GGML_CUDA_RESTRICT dst   = shared_expert
        ? (multi_tok ? (fusion.shared_dst + tok * fusion.shared_stride_col_dst) : fusion.shared_dst)
        : (multi_tok ? (dst_ptr + tok * stride_col_dst + r_idx * stride_channel_dst) : (dst_ptr + r_idx * stride_channel_dst));
    block_q8_1 * GGML_CUDA_RESTRICT qdst  = shared_expert
        ? (multi_tok ? (fusion.shared_q8_1_dst + (size_t) tok * (nrows_x / QK8_1)) : fusion.shared_q8_1_dst)
        : (multi_tok ? (fusion.q8_1_dst + ((size_t) tok * n_exp_g + r_idx) * (nrows_x / QK8_1)) : (fusion.q8_1_dst + r_idx * (nrows_x / QK8_1)));

    int channel_x = 0;
    int channel_y = 0;
    if (!shared_expert) {
        const int32_t id_signed = multi_tok ? ids_ptr[tok * ids_stride + r_idx] : ids_ptr[r_idx];
        if (id_signed < 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (lane == 0) {
                    dst[row0 + 4 * warp + i] = 0.0f;
                }
            }
            if (warp == 0) {
                block_q8_1 * bq = qdst + row_blk;
                bq->qs[lane] = 0;
                if (lane == 0) {
                    bq->ds = make_half2(__float2half(0.0f), __float2half(0.0f));
                }
            }
            return;
        }
        channel_x = id_signed;
        channel_y = fastmodulo(r_idx, nchannels_y);
    }

    const block_q8_1 * y = ((const block_q8_1 *) vy_ptr) + (multi_tok ? (tok * stride_col_y) : 0u) + channel_y * stride_channel_y;
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;
    const int blocks_per_row_x = ncols_x / qk;
    const int kbx_offset = channel_x * stride_channel_x + (row0 + 4 * warp) * stride_row_x;

    float tmp_up[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
    float tmp_gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if constexpr (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_MXFP4) {
        if (shared_expert && fusion.shared_q8_0) {
            constexpr int qi8  = QI8_0;
            constexpr int vdr8 = VDR_Q8_0_Q8_1_MMVQ;
            constexpr int blocks_per_iter8 = vdr8 * WARP_SIZE / qi8;
            const int blocks_per_row8 = ncols_x / QK8_0;
            const int kbx_off8 = (row0 + 4 * warp) * blocks_per_row8;
            for (int kbx = lane / (qi8 / vdr8); kbx < blocks_per_row8; kbx += blocks_per_iter8) {
                const int kqs = vdr8 * (lane % (qi8 / vdr8));
                const block_q8_1 * bq8_1 = &y[kbx];
                int u8[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
                for (int jj = 0; jj < VDR_Q8_0_Q8_1_MMVQ; ++jj) {
                    u8[jj] = get_int_b4(bq8_1->qs, kqs + jj);
                }
                const half d8 = __low2half(bq8_1->ds);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int kbxi = kbx_off8 + i * blocks_per_row8 + kbx;
                    tmp_up[i]   += vec_dot_q8_0_q8_1_preloaded(vx,    kbxi, kqs, u8, d8);
                    tmp_gate[i] += vec_dot_q8_0_q8_1_preloaded(vgate, kbxi, kqs, u8, d8);
                }
            }
            goto id6_q8_1_epilogue;
        }
    }

    if constexpr (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K) {
        if (shared_expert && fusion.shared_q5_k) {
            constexpr int qi5  = QI5_K;
            constexpr int vdr5 = VDR_Q5_K_Q8_1_MMVQ;
            constexpr int blocks_per_iter5 = vdr5 * WARP_SIZE / qi5;
            const int blocks_per_row5 = ncols_x / QK_K;
            const int kbx_off5 = (row0 + 4 * warp) * blocks_per_row5;
            for (int kbx = lane / (qi5 / vdr5); kbx < blocks_per_row5; kbx += blocks_per_iter5) {
                const int kby = kbx * (QK_K / QK8_1);
                const int kqs = vdr5 * (lane % (qi5 / vdr5));
                const block_q8_1 * bq8_1 = &y[kby];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int kbxi = kbx_off5 + i * blocks_per_row5 + kbx;
                    tmp_up[i]   += vec_dot_q5_K_q8_1(vx,    bq8_1, kbxi, kqs);
                    tmp_gate[i] += vec_dot_q5_K_q8_1(vgate, bq8_1, kbxi, kqs);
                }
            }
            goto id6_q8_1_epilogue;
        }
        if (shared_expert && fusion.shared_q6_k) {
            constexpr int qi6  = QI6_K;
            constexpr int vdr6 = VDR_Q6_K_Q8_1_MMVQ;
            constexpr int blocks_per_iter6 = vdr6 * WARP_SIZE / qi6;
            const int blocks_per_row6 = ncols_x / QK_K;
            const int kbx_off6 = (row0 + 4 * warp) * blocks_per_row6;
            for (int kbx = lane / (qi6 / vdr6); kbx < blocks_per_row6; kbx += blocks_per_iter6) {
                const int kby = kbx * (QK_K / QK8_1);
                const int kqs = vdr6 * (lane % (qi6 / vdr6));
                const block_q8_1 * bq8_1 = &y[kby];
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10 || __CUDA_ARCH__ == GGML_CUDA_CC_ADA_LOVELACE
                const int kbx_pf = kbx + 2 * blocks_per_iter6;
                if (kbx_pf < blocks_per_row6) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const size_t off = (size_t) (kbx_off6 + i * blocks_per_row6 + kbx_pf) * sizeof(block_q6_K);
                        ggml_cuda_prefetch_l2((const char *) vx    + off);
                        ggml_cuda_prefetch_l2((const char *) vgate + off);
                    }
                }
#endif
                const int bq8_offset = 2 * QR6_K * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 4);
                const int iqs8 = kqs % QI8_1;
                int u[VDR_Q6_K_Q8_1_MMVQ * QR6_K];
                float d8[QR6_K];
                int m6[QR6_K];
#pragma unroll
                for (int ii = 0; ii < QR6_K; ++ii) {
                    int mi = 0;
#pragma unroll
                    for (int jj = 0; jj < VDR_Q6_K_Q8_1_MMVQ; ++jj) {
                        const int uv = get_int_b4(bq8_1[bq8_offset + 2 * ii].qs, iqs8 + jj);
                        u[VDR_Q6_K_Q8_1_MMVQ * ii + jj] = uv;
                        mi = ggml_cuda_dp4a(0xE0E0E0E0, uv, mi);
                    }
                    d8[ii] = __low2float(bq8_1[bq8_offset + 2 * ii].ds);
                    m6[ii] = mi;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int kbxi = kbx_off6 + i * blocks_per_row6 + kbx;
                    tmp_up[i]   += vec_dot_q6_K_q8_1_preloaded_m6(vx,    kbxi, kqs, u, d8, m6);
                    tmp_gate[i] += vec_dot_q6_K_q8_1_preloaded_m6(vgate, kbxi, kqs, u, d8, m6);
                }
            }
            goto id6_q8_1_epilogue;
        }
    }

    if constexpr (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K) {
        if (shared_expert && fusion.shared_q4_k) {
            constexpr int qi4  = QI4_K;
            constexpr int vdr4 = VDR_Q4_K_Q8_1_MMVQ;
            constexpr int blocks_per_iter4 = vdr4 * WARP_SIZE / qi4;
            const int blocks_per_row4 = ncols_x / QK_K;
            const int kbx_off4 = (row0 + 4 * warp) * blocks_per_row4;
            for (int kbx = lane / (qi4 / vdr4); kbx < blocks_per_row4; kbx += blocks_per_iter4) {
                const int kby = kbx * (QK_K / QK8_1);
                const int kqs = vdr4 * (lane % (qi4 / vdr4));
                const block_q8_1 * bq8_1 = &y[kby];
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10 || __CUDA_ARCH__ == GGML_CUDA_CC_ADA_LOVELACE
                const int kbx_pf = kbx + 2 * blocks_per_iter4;
                if (kbx_pf < blocks_per_row4) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const size_t off = (size_t) (kbx_off4 + i * blocks_per_row4 + kbx_pf) * sizeof(block_q4_K);
                        ggml_cuda_prefetch_l2((const char *) vx    + off);
                        ggml_cuda_prefetch_l2((const char *) vgate + off);
                    }
                }
#endif
                const int bq8_offset = QR4_K * ((kqs / 2) / (QI8_1 / 2));
                const int q8_off = (kqs / 2) % 4;
                int u[2 * QR4_K];
                float d8[QR4_K];
                float m8[QR4_K];
#pragma unroll
                for (int ii = 0; ii < QR4_K; ++ii) {
                    const block_q8_1 * bq8i = bq8_1 + bq8_offset + ii;
                    d8[ii] = __low2float(bq8i->ds);
                    const int * q8 = (const int *) bq8i->qs + q8_off;
                    const int u0 = q8[0];
                    const int u1 = q8[4];
                    u[2 * ii + 0] = u0;
                    u[2 * ii + 1] = u1;
                    const int dot2 = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, 0));
                    m8[ii] = d8[ii] * (float) dot2;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int kbxi = kbx_off4 + i * blocks_per_row4 + kbx;
                    tmp_up[i]   += vec_dot_q4_K_q8_1_preloaded(vx,    kbxi, kqs, u, d8, m8);
                    tmp_gate[i] += vec_dot_q4_K_q8_1_preloaded(vgate, kbxi, kqs, u, d8, m8);
                }
            }
            goto id6_q8_1_epilogue;
        }
    }

    for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (lane % (qi / vdr));
        const block_q8_1 * bq8_1 = &y[kby];

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10 || __CUDA_ARCH__ == GGML_CUDA_CC_ADA_LOVELACE
        if constexpr (mmvq_should_prefetch(type)) {
            constexpr int pf_dist = (type == GGML_TYPE_Q3_K) ? 1 : 2;
            const int kbx_pf = kbx + pf_dist * blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const size_t off = (size_t) (kbx_offset + i * stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx    + off);
                    ggml_cuda_prefetch_l2((const char *) vgate + off);
                }
            }
        }
#endif

        if constexpr (type == GGML_TYPE_Q2_K) {
            const int bq8_offset = QR2_K * (kqs / QI8_1);
            const int iqs8 = kqs % QI8_1;
            int u[VDR_Q2_K_Q8_1_MMVQ * QR2_K];
            float d8[QR2_K], m8[QR2_K];
#pragma unroll
            for (int ii = 0; ii < QR2_K; ++ii) {
                int sumi_m = 0;
#pragma unroll
                for (int jj = 0; jj < VDR_Q2_K_Q8_1_MMVQ; ++jj) {
                    const int uval = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                    u[VDR_Q2_K_Q8_1_MMVQ * ii + jj] = uval;
                    sumi_m = ggml_cuda_dp4a(0x01010101, uval, sumi_m);
                }
                d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                m8[ii] = d8[ii] * (float) sumi_m;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                tmp_up[i]   += vec_dot_q2_K_q8_1_preloaded(vx,    kbxi, kqs, u, d8, m8);
                tmp_gate[i] += vec_dot_q2_K_q8_1_preloaded(vgate, kbxi, kqs, u, d8, m8);
            }
        } else if constexpr (type == GGML_TYPE_Q3_K) {
            const int bq8_offset = QR3_K * (kqs / (QI3_K / 2));
            const int iqs8 = kqs % QI8_1;
            int u[VDR_Q3_K_Q8_1_MMVQ * QR3_K];
            float d8[QR3_K];
#pragma unroll
            for (int ii = 0; ii < QR3_K; ++ii) {
#pragma unroll
                for (int jj = 0; jj < VDR_Q3_K_Q8_1_MMVQ; ++jj) {
                    u[VDR_Q3_K_Q8_1_MMVQ * ii + jj] = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                }
                d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                tmp_up[i]   += vec_dot_q3_K_q8_1_preloaded(vx,    kbxi, kqs, u, d8);
                tmp_gate[i] += vec_dot_q3_K_q8_1_preloaded(vgate, kbxi, kqs, u, d8);
            }
        } else if constexpr (type == GGML_TYPE_Q4_K) {
            const int bq8_offset = QR4_K * ((kqs / 2) / (QI8_1 / 2));
            const int q8_off = (kqs / 2) % 4;
            int u[2 * QR4_K];
            float d8[QR4_K];
            float m8[QR4_K];
#pragma unroll
            for (int ii = 0; ii < QR4_K; ++ii) {
                const block_q8_1 * bq8i = bq8_1 + bq8_offset + ii;
                d8[ii] = __low2float(bq8i->ds);
                const int * q8 = (const int *) bq8i->qs + q8_off;
                const int u0 = q8[0];
                const int u1 = q8[4];
                u[2 * ii + 0] = u0;
                u[2 * ii + 1] = u1;
                const int dot2 = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, 0));
                m8[ii] = d8[ii] * (float) dot2;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                tmp_up[i]   += vec_dot_q4_K_q8_1_preloaded(vx,    kbxi, kqs, u, d8, m8);
                tmp_gate[i] += vec_dot_q4_K_q8_1_preloaded(vgate, kbxi, kqs, u, d8, m8);
            }
        } else if constexpr (type == GGML_TYPE_Q6_K) {
            const int bq8_offset = 2 * QR6_K * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 4);
            const int iqs8 = kqs % QI8_1;
            int u[VDR_Q6_K_Q8_1_MMVQ * QR6_K];
            float d8[QR6_K];
            int m6[QR6_K];
#pragma unroll
            for (int ii = 0; ii < QR6_K; ++ii) {
                int mi = 0;
#pragma unroll
                for (int jj = 0; jj < VDR_Q6_K_Q8_1_MMVQ; ++jj) {
                    const int uv = get_int_b4(bq8_1[bq8_offset + 2 * ii].qs, iqs8 + jj);
                    u[VDR_Q6_K_Q8_1_MMVQ * ii + jj] = uv;
                    mi = ggml_cuda_dp4a(0xE0E0E0E0, uv, mi);
                }
                d8[ii] = __low2float(bq8_1[bq8_offset + 2 * ii].ds);
                m6[ii] = mi;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                tmp_up[i]   += vec_dot_q6_K_q8_1_preloaded_m6(vx,    kbxi, kqs, u, d8, m6);
                tmp_gate[i] += vec_dot_q6_K_q8_1_preloaded_m6(vgate, kbxi, kqs, u, d8, m6);
            }
        } else {
            constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                tmp_up[i]   += vec_dot_q_cuda(vx,    bq8_1, kbxi, kqs);
                tmp_gate[i] += vec_dot_q_cuda(vgate, bq8_1, kbxi, kqs);
            }
        }
    }

id6_q8_1_epilogue:
    __shared__ float s_out[QK8_1];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float u_val = warp_reduce_sum<WARP_SIZE>(tmp_up[i]);
        const float g_val = warp_reduce_sum<WARP_SIZE>(tmp_gate[i]);
        if (lane == 0) {
            float res = u_val;
            switch (fusion.glu_op) {
                case GGML_GLU_OP_SWIGLU:       res *= ggml_cuda_op_silu_single(g_val); break;
                case GGML_GLU_OP_GEGLU:        res *= ggml_cuda_op_gelu_single(g_val); break;
                case GGML_GLU_OP_SWIGLU_OAI:   res  = ggml_cuda_op_swiglu_oai_single(g_val, res); break;
                case GGML_GLU_OP_SWIGLU_CLAMP: res  = ggml_cuda_op_swiglu_clamp_single(g_val, res, fusion.glu_limit); break;
                default:                       res *= g_val; break;
            }
            dst[row0 + 4 * warp + i] = res;
            s_out[4 * warp + i] = res;
        }
    }

    __syncthreads();

    if (warp == 0) {
        const float v = s_out[lane];
        const float amax = warp_reduce_max<QK8_1>(fabsf(v));
        const float d = amax / 127.0f;
        const int8_t q = (d == 0.0f) ? 0 : (int8_t) roundf(v / d);
        const int sumi = warp_reduce_sum<QK8_1>((int) q);
        block_q8_1 * bq = qdst + row_blk;
        bq->qs[lane] = q;
        if (lane == 0) {
            bq->ds = make_half2(__float2half(d), __float2half(d * (float) sumi));
        }
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
template <ggml_type type, int c_rows_per_block, bool has_fusion = false>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const bool shared_expert = fusion.shared_up != nullptr && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
        if (fusion.shared_vy) {
            vy = fusion.shared_vy;
            stride_col_y = ncols_x / QK8_1;
        }
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const int32_t id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        ggml_cuda_pdl_lc();
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = 0.0f;
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    bool mixed_shared_done = false;
    if constexpr (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_MXFP4) {
        if (shared_expert && fusion.shared_q8_0) {
            constexpr int qi8 = QI8_0;
            constexpr int vdr8 = VDR_Q8_0_Q8_1_MMVQ;
            constexpr int blocks_per_iter8 = vdr8 * warp_size / qi8;
            const int blocks_per_row8 = ncols_x / QK8_0;
            const int kbx_off8 = row0 * blocks_per_row8;
            for (int kbx = threadIdx.x / (qi8 / vdr8); kbx < blocks_per_row8; kbx += blocks_per_iter8) {
                const int kqs = vdr8 * (threadIdx.x % (qi8 / vdr8));
                const block_q8_1 * bq8_1 = &y[kbx];
                int u8[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
                for (int jj = 0; jj < VDR_Q8_0_Q8_1_MMVQ; ++jj) {
                    u8[jj] = get_int_b4(bq8_1->qs, kqs + jj);
                }
                const half d8 = __low2half(bq8_1->ds);
#pragma unroll
                for (int i = 0; i < c_rows_per_block; ++i) {
                    tmp[i] += vec_dot_q8_0_q8_1_preloaded(vx, kbx_off8 + i*blocks_per_row8 + kbx, kqs, u8, d8);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[i] += vec_dot_q8_0_q8_1_preloaded(vgate, kbx_off8 + i*blocks_per_row8 + kbx, kqs, u8, d8);
                        }
                    }
                }
            }
            mixed_shared_done = true;
        }
    }
    if constexpr (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K) {
        if (!mixed_shared_done && shared_expert && fusion.shared_q5_k) {
            constexpr int qi5 = QI5_K;
            constexpr int vdr5 = VDR_Q5_K_Q8_1_MMVQ;
            constexpr int blocks_per_iter5 = vdr5 * warp_size / qi5;
            for (int kbx = threadIdx.x / (qi5 / vdr5); kbx < blocks_per_row_x; kbx += blocks_per_iter5) {
                const int kby = kbx * (QK_K / QK8_1);
                const int kqs = vdr5 * (threadIdx.x % (qi5 / vdr5));
#pragma unroll
                for (int i = 0; i < c_rows_per_block; ++i) {
                    tmp[i] += vec_dot_q5_K_q8_1(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[i] += vec_dot_q5_K_q8_1(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
            mixed_shared_done = true;
        }
        if (!mixed_shared_done && shared_expert && fusion.shared_q6_k) {
            constexpr int qi6 = QI6_K;
            constexpr int vdr6 = VDR_Q6_K_Q8_1_MMVQ;
            constexpr int blocks_per_iter6 = vdr6 * warp_size / qi6;
            for (int kbx = threadIdx.x / (qi6 / vdr6); kbx < blocks_per_row_x; kbx += blocks_per_iter6) {
                const int kby = kbx * (QK_K / QK8_1);
                const int kqs = vdr6 * (threadIdx.x % (qi6 / vdr6));
#pragma unroll
                for (int i = 0; i < c_rows_per_block; ++i) {
                    tmp[i] += vec_dot_q6_K_q8_1(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[i] += vec_dot_q6_K_q8_1(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
            mixed_shared_done = true;
        }
    }
    if constexpr (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K) {
        if (!mixed_shared_done && shared_expert && fusion.shared_q4_k) {
            constexpr int qi4 = QI4_K;
            constexpr int vdr4 = VDR_Q4_K_Q8_1_MMVQ;
            constexpr int blocks_per_iter4 = vdr4 * warp_size / qi4;
            for (int kbx = threadIdx.x / (qi4 / vdr4); kbx < blocks_per_row_x; kbx += blocks_per_iter4) {
                const int kby = kbx * (QK_K / QK8_1);
                const int kqs = vdr4 * (threadIdx.x % (qi4 / vdr4));
#pragma unroll
                for (int i = 0; i < c_rows_per_block; ++i) {
                    tmp[i] += vec_dot_q4_K_q8_1(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[i] += vec_dot_q4_K_q8_1(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
            mixed_shared_done = true;
        }
    }

    for (int kbx = threadIdx.x / (qi/vdr); !mixed_shared_done && kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

        if constexpr (type == GGML_TYPE_Q6_K) {
            const block_q8_1 * bq8_1 = &y[kby];
            const int bq8_offset = 2 * QR6_K * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 4);
            const int iqs8 = kqs % QI8_1;
            int u[VDR_Q6_K_Q8_1_MMVQ * QR6_K];
            float d8[QR6_K];
            int m6[QR6_K];
#pragma unroll
            for (int ii = 0; ii < QR6_K; ++ii) {
                int mi = 0;
#pragma unroll
                for (int jj = 0; jj < VDR_Q6_K_Q8_1_MMVQ; ++jj) {
                    const int uv = get_int_b4(bq8_1[bq8_offset + 2 * ii].qs, iqs8 + jj);
                    u[VDR_Q6_K_Q8_1_MMVQ * ii + jj] = uv;
                    mi = ggml_cuda_dp4a(0xE0E0E0E0, uv, mi);
                }
                d8[ii] = __low2float(bq8_1[bq8_offset + 2 * ii].ds);
                m6[ii] = mi;
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp[i] += vec_dot_q6_K_q8_1_preloaded_m6(vx, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m6);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i] += vec_dot_q6_K_q8_1_preloaded_m6(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m6);
                    }
                }
            }
        } else if constexpr (type == GGML_TYPE_Q4_K) {
            const block_q8_1 * bq8_1 = &y[kby];
            const int bq8_offset = QR4_K * ((kqs / 2) / (QI8_1 / 2));
            const int q8_off = (kqs / 2) % 4;
            int u[2 * QR4_K];
            float d8[QR4_K];
            float m8[QR4_K];
#pragma unroll
            for (int ii = 0; ii < QR4_K; ++ii) {
                const block_q8_1 * bq8i = bq8_1 + bq8_offset + ii;
                d8[ii] = __low2float(bq8i->ds);
                const int * q8 = (const int *) bq8i->qs + q8_off;
                const int u0 = q8[0];
                const int u1 = q8[4];
                u[2 * ii + 0] = u0;
                u[2 * ii + 1] = u1;
                const int dot2 = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, 0));
                m8[ii] = d8[ii] * (float) dot2;
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp[i] += vec_dot_q4_K_q8_1_preloaded(vx, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m8);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i] += vec_dot_q4_K_q8_1_preloaded(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m8);
                    }
                }
            }
        } else if constexpr (type == GGML_TYPE_Q2_K) {
            const block_q8_1 * bq8_1 = &y[kby];
            const int bq8_offset = QR2_K * (kqs / QI8_1);
            const int iqs8 = kqs % QI8_1;
            int u[VDR_Q2_K_Q8_1_MMVQ * QR2_K];
            float d8[QR2_K], m8[QR2_K];
#pragma unroll
            for (int ii = 0; ii < QR2_K; ++ii) {
                int sumi_m = 0;
#pragma unroll
                for (int jj = 0; jj < VDR_Q2_K_Q8_1_MMVQ; ++jj) {
                    const int uval = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                    u[VDR_Q2_K_Q8_1_MMVQ * ii + jj] = uval;
                    sumi_m = ggml_cuda_dp4a(0x01010101, uval, sumi_m);
                }
                d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                m8[ii] = d8[ii] * (float) sumi_m;
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp[i] += vec_dot_q2_K_q8_1_preloaded(vx, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m8);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i] += vec_dot_q2_K_q8_1_preloaded(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m8);
                    }
                }
            }
        } else if constexpr (type == GGML_TYPE_Q3_K) {
            const block_q8_1 * bq8_1 = &y[kby];
            const int bq8_offset = QR3_K * (kqs / (QI3_K / 2));
            const int iqs8 = kqs % QI8_1;
            int u[VDR_Q3_K_Q8_1_MMVQ * QR3_K];
            float d8[QR3_K];
#pragma unroll
            for (int ii = 0; ii < QR3_K; ++ii) {
#pragma unroll
                for (int jj = 0; jj < VDR_Q3_K_Q8_1_MMVQ; ++jj) {
                    u[VDR_Q3_K_Q8_1_MMVQ * ii + jj] = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                }
                d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp[i] += vec_dot_q3_K_q8_1_preloaded(vx, kbx_offset + i*stride_row_x + kbx, kqs, u, d8);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i] += vec_dot_q3_K_q8_1_preloaded(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u, d8);
                    }
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result * fusion.out_scale;
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const int small_k = 0, const bool halve_iters = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, int small_k = 0, bool halve_iters = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr ||
                            fusion.moe_weights != nullptr;
    if constexpr (c_ncols_dst <= 4) {
        if (has_fusion) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters>, launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst<=4");

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, const mmvq_parameter_table_id table_id, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr ||
                            fusion.moe_weights != nullptr;

    const auto launch_rpb = [&](auto rpb_tag) {
        constexpr int rows_per_block = decltype(rpb_tag)::value;
        const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
        const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
        const dim3 block_dims(warp_size, ncols_dst);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        if (has_fusion) {
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, true>, launch_params,
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, ids_stride);
        } else {
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, false>, launch_params,
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, ids_stride);
        }
    };

    launch_rpb(std::integral_constant<int, 2>{});
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x <= nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                (GGML_CUDA_CC_IS_RDNA(cc) && !GGML_CUDA_CC_IS_RDNA4(cc))) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, table_id, stream);
        return;
    }

    const auto prepare_multi = [&](int ncols_c, int small_k_c, bool halve_iters_c,
                                   ggml_cuda_mm_fusion_args_device & fusion_launch, dim3 & block_nums) {
        if (fusion_launch.multi_n > 1) {
            const int nwarps = calc_nwarps(type, ncols_c, table_id, small_k_c, halve_iters_c);
            const int rpb    = calc_rows_per_block(type, ncols_c, table_id, small_k_c, nwarps);
            uint32_t total_blocks = 0;
            for (int k = 0; k < fusion_launch.multi_n; ++k) {
                fusion_launch.multi_block_off[k] = total_blocks;
                total_blocks += (fusion_launch.multi_nrows[k] + rpb - 1) / rpb;
            }
            fusion_launch.multi_block_off[fusion_launch.multi_n] = total_blocks;
            block_nums.x = total_blocks;
        }
    };

    switch (ncols_dst) {
        case 1: {
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag) {
                constexpr int  c_small_k = decltype(small_k_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, 0, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, 0, false);

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;

                ggml_cuda_mm_fusion_args_device fusion_launch = fusion;
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                      nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                prepare_multi(c_ncols_dst, c_small_k, c_halve_iters, fusion_launch, dims.first);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters>(
                    vx, vy, ids, fusion_launch, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            };

            const bool has_fusion_any = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                                        fusion.x_scale != nullptr || fusion.gate_scale != nullptr ||
                                        fusion.moe_weights != nullptr;
            const bool allow_small_k_fast = (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_RDNA4);
            const bool use_halfwarp_4w = allow_small_k_fast &&
                                         !has_fusion_any && !fusion.shared_q4_k && !fusion.shared_q5_k && !fusion.shared_q6_k && !fusion.shared_q8_0 &&
                                         (qi/vdr) <= (warp_size/2) &&
                                         blocks_per_row_x <= (warp_size/2) / (qi/vdr) &&
                                         should_use_small_k(c_ncols_dst);
            const bool use_fullwarp_4w = allow_small_k_fast &&
                                         !has_fusion_any &&
                                         (qi/vdr) <= warp_size &&
                                         blocks_per_row_x <= 2 * blocks_per_iter_1warp &&
                                         (!fusion.shared_q4_k || blocks_per_row_x <= 4 * (int)(warp_size / (QI4_K / VDR_Q4_K_Q8_1_MMVQ))) &&
                                         (!fusion.shared_q5_k || blocks_per_row_x <= 4 * (int)(warp_size / (QI5_K / VDR_Q5_K_Q8_1_MMVQ))) &&
                                         (!fusion.shared_q6_k || blocks_per_row_x <= 4 * (int)(warp_size / (QI6_K / VDR_Q6_K_Q8_1_MMVQ))) &&
                                         should_use_small_k(c_ncols_dst);
            const bool use_tiny_k = allow_small_k_fast &&
                                    blocks_per_row_x <= blocks_per_iter_1warp &&
                                    should_use_small_k(c_ncols_dst);
            const bool use_2warp_k = allow_small_k_fast &&
                                     blocks_per_row_x <= 2 * blocks_per_iter_1warp &&
                                     should_use_small_k(c_ncols_dst);
            if (use_halfwarp_4w) {
                launch(std::integral_constant<int, 4>{}, std::false_type{});
            } else if (use_fullwarp_4w) {
                launch(std::integral_constant<int, 5>{}, std::false_type{});
            } else if (use_tiny_k) {
                launch(std::integral_constant<int, 2>{}, std::false_type{});
            } else if (use_2warp_k) {
                launch(std::integral_constant<int, 3>{}, std::false_type{});
            } else if (should_use_small_k(c_ncols_dst)) {
                launch(std::integral_constant<int, 1>{}, std::false_type{});
            } else if (should_halve_iters()) {
                launch(std::integral_constant<int, 0>{}, std::true_type{});
            } else {
                launch(std::integral_constant<int, 0>{}, std::false_type{});
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            ggml_cuda_mm_fusion_args_device fusion_launch = fusion;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            prepare_multi(c_ncols_dst, 0, false, fusion_launch, dims.first);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion_launch, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            ggml_cuda_mm_fusion_args_device fusion_launch = fusion;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            prepare_multi(c_ncols_dst, 0, false, fusion_launch, dims.first);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion_launch, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            ggml_cuda_mm_fusion_args_device fusion_launch = fusion;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            prepare_multi(c_ncols_dst, 0, false, fusion_launch, dims.first);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion_launch, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            ggml_cuda_mm_fusion_args_device fusion_launch = fusion;
            prepare_multi(c_ncols_dst, 0, false, fusion_launch, dims.first);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion_launch, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            ggml_cuda_mm_fusion_args_device fusion_launch = fusion;
            prepare_multi(c_ncols_dst, 0, false, fusion_launch, dims.first);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion_launch, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            ggml_cuda_mm_fusion_args_device fusion_launch = fusion;
            prepare_multi(c_ncols_dst, 0, false, fusion_launch, dims.first);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion_launch, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            ggml_cuda_mm_fusion_args_device fusion_launch = fusion;
            prepare_multi(c_ncols_dst, 0, false, fusion_launch, dims.first);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion_launch, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}
// Single-launch deterministic Split-K Q8_0 GEMV for small-nrows, large-ncols matrices (e.g. [16384, 24], nt=1..8).
// Loads each block_q8_0 weight ONCE across all c_ncols_dst tokens while saturating all SMs/CUs.
template <int c_ncols_dst>
static __global__ void mul_mat_vec_q8_0_splitk(
        const block_q8_0 * __restrict__ x,
        const block_q8_1 * __restrict__ y,
        float * __restrict__            dst,
        float * __restrict__            partials,
        uint32_t * __restrict__         counters,
        const int64_t                   n_blocks,
        const int64_t                   stride_row_x,
        const int64_t                   stride_col_y,
        const int64_t                   stride_col_dst,
        const int                       split_k) {
    constexpr int BLOCK = 128;
    const int row = blockIdx.x;
    const int sk  = blockIdx.y;
    const int tid = threadIdx.x;

    const int64_t c0 = ((int64_t) sk * n_blocks) / split_k;
    const int64_t c1 = ((int64_t) (sk + 1) * n_blocks) / split_k;
    const block_q8_0 * x_row = x + (size_t) row * stride_row_x;

    const int sub = tid & 3;
    const int j0  = sub * 2;
    const int j1  = j0 + 1;

    float acc[c_ncols_dst];
#pragma unroll
    for (int t = 0; t < c_ncols_dst; ++t) {
        acc[t] = 0.0f;
    }

    for (int64_t b = c0 + (tid >> 2); b < c1; b += (BLOCK >> 2)) {
        const block_q8_0 * bx = x_row + b;
        const float dx = __half2float(bx->d);
        const int v0 = get_int_b2(bx->qs, j0);
        const int v1 = get_int_b2(bx->qs, j1);
#pragma unroll
        for (int t = 0; t < c_ncols_dst; ++t) {
            const block_q8_1 * by = y + (size_t) t * stride_col_y + b;
            const int u0 = get_int_b4(by->qs, j0);
            const int u1 = get_int_b4(by->qs, j1);
            const int sumi = ggml_cuda_dp4a(v0, u0, ggml_cuda_dp4a(v1, u1, 0));
            acc[t] += (float) sumi * (dx * __low2float(by->ds));
        }
    }

    __shared__ float s_sum[BLOCK / WARP_SIZE][c_ncols_dst];
    __shared__ int   s_is_last;
    const int warp = tid / WARP_SIZE;
    const int lane = tid & (WARP_SIZE - 1);
#pragma unroll
    for (int t = 0; t < c_ncols_dst; ++t) {
        const float ws = warp_reduce_sum<WARP_SIZE>(acc[t]);
        if (lane == 0) {
            s_sum[warp][t] = ws;
        }
    }
    __syncthreads();

    if (tid < c_ncols_dst) {
        float bsum = 0.0f;
#pragma unroll
        for (int w = 0; w < BLOCK / WARP_SIZE; ++w) {
            bsum += s_sum[w][tid];
        }
        atomicExch((uint32_t *) &partials[(row * split_k + sk) * c_ncols_dst + tid], __float_as_uint(bsum));
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const uint32_t done = atomicAdd(&counters[row], 1u) + 1u;
        s_is_last = (done == (uint32_t) split_k) ? 1 : 0;
        if (s_is_last) {
            atomicExch(&counters[row], 0u);
            __threadfence();
        }
    }
    __syncthreads();

    if (s_is_last && tid < c_ncols_dst) {
        float total = 0.0f;
        for (int s = 0; s < split_k; ++s) {
            total += __uint_as_float(atomicAdd((uint32_t *) &partials[(row * split_k + s) * c_ncols_dst + tid], 0u));
        }
        dst[(size_t) tid * stride_col_dst + row] = total;
    }
}

static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || (dst->ne[1] >= 1 && dst->ne[1] <= MMVQ_MAX_BATCH_SIZE));
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            const bool mixed_q3_q4 = ((src0->type == GGML_TYPE_Q2_K || src0->type == GGML_TYPE_Q3_K) && fusion->shared_up->type == GGML_TYPE_Q4_K);
            const bool mixed_q5_k  = ((src0->type == GGML_TYPE_Q2_K || src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q4_K) &&
                                      fusion->shared_up->type == GGML_TYPE_Q5_K);
            const bool mixed_q6_k  = ((src0->type == GGML_TYPE_Q2_K || src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q4_K) &&
                                      fusion->shared_up->type == GGML_TYPE_Q6_K);
            const bool mixed_q8_0  = ((src0->type == GGML_TYPE_Q2_K || src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_MXFP4) &&
                                      fusion->shared_up->type == GGML_TYPE_Q8_0);
            GGML_ASSERT(ids && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne03 == 1 && ne13 == 1);
            GGML_ASSERT((fusion->shared_up->type == src0->type || mixed_q3_q4 || mixed_q5_k || mixed_q6_k || mixed_q8_0) && ggml_is_contiguous(fusion->shared_up));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT((mixed_q3_q4 || mixed_q5_k || mixed_q6_k || mixed_q8_0 || fusion->shared_up->nb[1] == nb01) && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            if (fusion->gate) {
                GGML_ASSERT(fusion->shared_gate && ne11 == 1);
                GGML_ASSERT(fusion->shared_gate->type == fusion->shared_up->type && ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
                GGML_ASSERT(ggml_is_contiguous(fusion->shared_gate));
                fusion_local.shared_gate = fusion->shared_gate->data;
            } else {
                GGML_ASSERT(fusion->shared_src1 && ne2 >= 1 && ne2 <= MMVQ_MAX_BATCH_SIZE && fusion->shared_src1->type == src1->type);
                GGML_ASSERT(fusion->shared_src1->ne[0] == ne10 && fusion->shared_src1->ne[1] == ne2 && fusion->shared_src1->ne[2] == 1 && fusion->shared_src1->ne[3] == 1);
            }
            fusion_local.shared_up  = fusion->shared_up->data;
            fusion_local.shared_dst = (float *) fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
            fusion_local.shared_q4_k = mixed_q3_q4;
            fusion_local.shared_q5_k = mixed_q5_k;
            fusion_local.shared_q6_k = mixed_q6_k;
            fusion_local.shared_q8_0 = mixed_q8_0;
        }

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            GGML_ASSERT( ids || (dst->ne[1] == 1 || ggml_are_same_stride(fusion->x_bias, dst)));
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            GGML_ASSERT( ids || (dst->ne[1] == 1 || ggml_are_same_stride(fusion->gate_bias, dst)));
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
        fusion_local.out_scale = fusion->out_scale;
        if (fusion->multi_n > 1) {
            GGML_ASSERT(!ids && dst->ne[1] >= 1 && dst->ne[1] <= MMVQ_MAX_BATCH_SIZE && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1);
            GGML_ASSERT(!fusion->gate && !fusion->x_bias && !fusion->gate_bias &&
                        !fusion->x_scale && !fusion->gate_scale && !fusion->shared_up);
            GGML_ASSERT(fusion->multi_n <= ggml_cuda_mm_fusion_args_device::GGML_CUDA_MM_MULTI_MAX);
            fusion_local.multi_n = fusion->multi_n;
            for (int k = 0; k < fusion->multi_n; ++k) {
                const ggml_tensor * mk_src0 = fusion->multi_src0[k];
                ggml_tensor *       mk_dst  = fusion->multi_dst[k];
                GGML_ASSERT(mk_src0 && mk_dst);
                GGML_ASSERT(mk_src0->type == src0->type && mk_src0->ne[0] == ne00 && mk_src0->nb[1] == nb01);
                GGML_ASSERT(mk_src0->ne[2] == 1 && mk_src0->ne[3] == 1 && mk_dst->type == GGML_TYPE_F32);
                GGML_ASSERT(mk_dst->ne[0] == mk_src0->ne[1] && mk_dst->ne[1] == dst->ne[1] && mk_dst->ne[2] == 1 && mk_dst->ne[3] == 1 && ggml_is_contiguous(mk_dst));
                fusion_local.multi_vx[k]    = mk_src0->data;
                fusion_local.multi_dst[k]   = (float *) mk_dst->data;
                fusion_local.multi_nrows[k] = (uint32_t) mk_src0->ne[1];
            }
        }
        if (fusion->moe_weights) {
            GGML_ASSERT(ids && !fusion->gate && !fusion->x_bias && !fusion->gate_bias &&
                        !fusion->x_scale && !fusion->gate_scale && !fusion->shared_up);
            GGML_ASSERT(ne1 == 1 && ne2 == 1 && ne3 == 1 && ne03 == 1 && ne13 == 1 && ne12 == 1);
            GGML_ASSERT(fusion->moe_weights->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->moe_weights));
            GGML_ASSERT(fusion->moe_weights->ne[0] == 1 && fusion->moe_weights->ne[1] == ids->ne[0] && fusion->moe_weights->ne[2] == 1);
            fusion_local.moe_weights   = (const float *) fusion->moe_weights->data;
            fusion_local.moe_n_experts = (uint32_t) fusion->moe_weights->ne[1];
            if (fusion->moe_expert_scale) {
                GGML_ASSERT(fusion->moe_expert_scale->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->moe_expert_scale));
                GGML_ASSERT(ggml_are_same_shape(fusion->moe_expert_scale, fusion->moe_weights));
                fusion_local.moe_expert_scale = (const float *) fusion->moe_expert_scale->data;
            }
        }
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  q8_1_nbytes = (size_t) ne13 * ne12 * ne11 * ne10_padded * sizeof(block_q8_1) / QK8_1;
    const int64_t s11_src     = src1->nb[1] / ts_src1;
    const int64_t s12_src     = src1->nb[2] / ts_src1;
    const int64_t s13_src     = src1->nb[3] / ts_src1;

    ggml_cuda_pool_alloc<char> src1_q8_1_pool;
    char * src1_q8_1_ptr = nullptr;
    int src1_cache_slot = -1;
    {
        int hit_slot = -1;
        for (int k = 0; k < ggml_backend_cuda_context::Q8_1_CACHE_SLOTS; ++k) {
            const auto & cache = ctx.q8_1_cache[ctx.curr_stream_no][k];
            const bool exact_hit = cache.valid &&
                                   cache.buf != nullptr &&
                                   cache.buf_size >= q8_1_nbytes &&
                                   cache.src_data == src1->data &&
                                   cache.src_type == src1->type &&
                                   cache.ne10 == ne10 && cache.ne11 == ne11 &&
                                   cache.ne12 == ne12 && cache.ne13 == ne13 &&
                                   cache.s11 == s11_src && cache.s12 == s12_src && cache.s13 == s13_src &&
                                   cache.ne10_padded == ne10_padded;
            const bool flat_hit  = !exact_hit && cache.valid &&
                                   cache.buf != nullptr &&
                                   cache.buf_size >= q8_1_nbytes &&
                                   cache.src_data == src1->data &&
                                   cache.src_type == src1->type &&
                                   cache.flat_ne > 0 &&
                                   cache.flat_ne == ne10 * ne11 * ne12 * ne13 &&
                                   ne10 == ne10_padded && ggml_is_contiguous(src1);
            if (exact_hit || flat_hit) {
                hit_slot = k;
                break;
            }
        }
        if (hit_slot >= 0) {
            ctx.q8_1_cache_mru[ctx.curr_stream_no] = hit_slot;
            src1_cache_slot = hit_slot;
            src1_q8_1_ptr = (char *) ctx.q8_1_cache[ctx.curr_stream_no][hit_slot].buf;
        } else {
            const int slot = ctx.pick_q8_1_cache_slot(src1->data);
            void * cbuf = ggml_is_contiguous(src1) ? ctx.ensure_q8_1_cache_buf(q8_1_nbytes, stream, slot) : nullptr;
            if (cbuf != nullptr) {
                auto & cache = ctx.q8_1_cache[ctx.curr_stream_no][slot];
                src1_q8_1_ptr = (char *) cbuf;
                quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1_ptr, ne10, s11_src, s12_src, s13_src, ne10_padded, ne11, ne12, ne13, stream);
                cache.src_data        = src1->data;
                cache.src_nbytes      = ggml_nbytes(src1);
                cache.src_type        = src1->type;
                cache.ne10            = ne10;
                cache.ne11            = ne11;
                cache.ne12            = ne12;
                cache.ne13            = ne13;
                cache.s11             = s11_src;
                cache.s12             = s12_src;
                cache.s13             = s13_src;
                cache.ne10_padded     = ne10_padded;
                cache.flat_ne         = (ne10 == ne10_padded) ? (ne10 * ne11 * ne12 * ne13) : 0;
                cache.valid           = true;
                cache.populated_in_op = false;
                ctx.q8_1_cache_mru[ctx.curr_stream_no] = slot;
                src1_cache_slot = slot;
            } else {
                src1_q8_1_pool.alloc(ctx.pool(), q8_1_nbytes);
                src1_q8_1_ptr = src1_q8_1_pool.get();
                quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1_ptr, ne10, s11_src, s12_src, s13_src, ne10_padded, ne11, ne12, ne13, stream);
            }
        }
    }

    ggml_cuda_pool_alloc<char> shared_q8_1_pool;
    if (fusion && fusion->shared_src1) {
        const ggml_tensor * s1 = fusion->shared_src1;
        const int64_t sh_ne11 = s1->ne[1];
        const size_t sh_q8_nbytes = (size_t) sh_ne11 * (size_t) ne10_padded * sizeof(block_q8_1) / QK8_1;
        const int64_t sh_s11 = s1->nb[1] / ts_src1;
        const int64_t sh_s12 = s1->nb[2] / ts_src1;
        const int64_t sh_s13 = s1->nb[3] / ts_src1;
        int sh_hit = -1;
        for (int k = 0; k < ggml_backend_cuda_context::Q8_1_CACHE_SLOTS; ++k) {
            const auto & cache = ctx.q8_1_cache[ctx.curr_stream_no][k];
            if (cache.valid && cache.buf != nullptr && cache.buf_size >= sh_q8_nbytes &&
                cache.src_data == s1->data && cache.src_type == s1->type &&
                cache.ne10 == ne10 && cache.ne11 == sh_ne11 && cache.ne12 == 1 && cache.ne13 == 1 &&
                cache.s11 == sh_s11 && cache.s12 == sh_s12 && cache.s13 == sh_s13 &&
                cache.ne10_padded == ne10_padded) {
                sh_hit = k;
                break;
            }
        }
        if (sh_hit >= 0) {
            fusion_local.shared_vy = ctx.q8_1_cache[ctx.curr_stream_no][sh_hit].buf;
        } else {
            const int sh_slot = ctx.pick_q8_1_cache_slot(s1->data, src1_cache_slot);
            void * sh_buf = ggml_is_contiguous(s1) ? ctx.ensure_q8_1_cache_buf(sh_q8_nbytes, stream, sh_slot) : nullptr;
            if (sh_buf != nullptr) {
                quantize_row_q8_1_cuda(s1->data, s1->type, sh_buf, ne10, sh_s11, sh_s12, sh_s13, ne10_padded, sh_ne11, 1, 1, stream);
                auto & cache = ctx.q8_1_cache[ctx.curr_stream_no][sh_slot];
                cache.src_data = s1->data; cache.src_nbytes = ggml_nbytes(s1); cache.src_type = s1->type;
                cache.ne10 = ne10; cache.ne11 = sh_ne11; cache.ne12 = 1; cache.ne13 = 1;
                cache.s11 = sh_s11; cache.s12 = sh_s12; cache.s13 = sh_s13;
                cache.ne10_padded = ne10_padded; cache.flat_ne = (ne10 == ne10_padded) ? (ne10 * sh_ne11) : 0;
                cache.valid = true; cache.populated_in_op = false;
                ctx.q8_1_cache_mru[ctx.curr_stream_no] = sh_slot;
                fusion_local.shared_vy = sh_buf;
            } else {
                shared_q8_1_pool.alloc(ctx.pool(), sh_q8_nbytes);
                quantize_row_q8_1_cuda(s1->data, s1->type, shared_q8_1_pool.get(), ne10, sh_s11, sh_s12, sh_s13, ne10_padded, sh_ne11, 1, 1, stream);
                fusion_local.shared_vy = shared_q8_1_pool.get();
            }
        }
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    // Fast path: FUSED_MUL_MAT_ID_6 (routed + shared up/gate/GLU, ncols_dst = 1..8) with inline Q8_1 cache output
    if (WARP_SIZE == QK8_1 && ids != nullptr && ncols_dst >= 1 && ncols_dst <= 8 && nchannels_dst >= 6 && ne3 == 1 && ne13 == 1 && ne12 == ncols_dst &&
        fusion != nullptr && fusion->gate != nullptr && fusion->shared_up != nullptr &&
        fusion->shared_gate != nullptr && fusion->shared_dst != nullptr &&
        (fusion->shared_src1 == nullptr || fusion->shared_src1 == src1) &&
        (fusion->shared_up->type == src0->type || fusion_local.shared_q4_k || fusion_local.shared_q5_k || fusion_local.shared_q6_k || fusion_local.shared_q8_0) &&
        !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale &&
        !fusion->moe_weights && fusion->multi_n <= 1 &&
        (src0->type == GGML_TYPE_Q2_K || src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_MXFP4) &&
        ne01 % QK8_1 == 0 && ne01 == GGML_PAD(ne01, MATRIX_ROW_PADDING) &&
        ggml_is_contiguous(dst) && ggml_is_contiguous(fusion->shared_dst)) {
        const size_t r_nbytes = (size_t) ncols_dst * (size_t) nchannels_dst * (size_t) ne01 * sizeof(block_q8_1) / QK8_1;
        const size_t s_nbytes = (size_t) ncols_dst * (size_t) ne01 * sizeof(block_q8_1) / QK8_1;
        const int r_slot = ctx.pick_q8_1_cache_slot(dst->data, src1_cache_slot);
        const int s_slot = ctx.pick_q8_1_cache_slot(fusion->shared_dst->data, src1_cache_slot, r_slot);
        void * r_buf = ctx.ensure_q8_1_cache_buf(r_nbytes, stream, r_slot);
        void * s_buf = ctx.ensure_q8_1_cache_buf(s_nbytes, stream, s_slot);
        if (r_buf != nullptr && s_buf != nullptr) {
            fusion_local.q8_1_dst        = (block_q8_1 *) r_buf;
            fusion_local.shared_q8_1_dst = (block_q8_1 *) s_buf;
            const dim3 grid = (ncols_dst == 1)
                ? dim3(ne01 / QK8_1, nchannels_dst + 1, 1)
                : dim3((unsigned int) ncols_dst, ne01 / QK8_1, nchannels_dst + 1);
            const dim3 block(WARP_SIZE, 8, 1);
            const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
            const uint3 nchannels_y_fd = init_fastdiv_values(nchannels_y);
            const auto launch_id6 = [&](auto type_tag) {
                constexpr ggml_type T = decltype(type_tag)::value;
                if (ncols_dst == 1) {
                    ggml_cuda_kernel_launch(mul_mat_vec_q_id6_q8_1<T, false>, lp,
                        src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                        (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                        (uint32_t) s01, (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                        0u, 0u, 0u);
                } else {
                    ggml_cuda_kernel_launch(mul_mat_vec_q_id6_q8_1<T, true>, lp,
                        src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                        (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                        (uint32_t) s01, (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                        (uint32_t) stride_col_y, (uint32_t) stride_col_dst, (uint32_t) ids_stride);
                }
            };
            if (src0->type == GGML_TYPE_Q2_K) {
                launch_id6(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});
            } else if (src0->type == GGML_TYPE_Q3_K) {
                launch_id6(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});
            } else if (src0->type == GGML_TYPE_Q4_K) {
                launch_id6(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
            } else if (src0->type == GGML_TYPE_MXFP4) {
                launch_id6(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{});
            } else {
                launch_id6(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});
            }
            auto & rc = ctx.q8_1_cache[ctx.curr_stream_no][r_slot];
            rc.src_data = dst->data; rc.src_nbytes = ggml_nbytes(dst); rc.src_type = dst->type;
            rc.ne10 = ne01; rc.ne11 = nchannels_dst; rc.ne12 = ncols_dst; rc.ne13 = 1;
            rc.s11 = ne01; rc.s12 = ne01 * nchannels_dst; rc.s13 = ne01 * nchannels_dst * ncols_dst;
            rc.ne10_padded = ne01; rc.flat_ne = ne01 * nchannels_dst * ncols_dst;
            rc.valid = true; rc.populated_in_op = true;

            auto & sc = ctx.q8_1_cache[ctx.curr_stream_no][s_slot];
            sc.src_data = fusion->shared_dst->data; sc.src_nbytes = ggml_nbytes(fusion->shared_dst); sc.src_type = fusion->shared_dst->type;
            sc.ne10 = ne01; sc.ne11 = ncols_dst; sc.ne12 = 1; sc.ne13 = 1;
            sc.s11 = ne01; sc.s12 = ne01 * ncols_dst; sc.s13 = ne01 * ncols_dst;
            sc.ne10_padded = ne01; sc.flat_ne = ne01 * ncols_dst;
            sc.valid = true; sc.populated_in_op = true;
            ctx.q8_1_cache_mru[ctx.curr_stream_no] = s_slot;
            return;
        }
    }

    // Fast path: Split-K Q8_0 GEMV for small-nrows, large-ncols projections (e.g. [16384, 24], nt=1..8)
    {
        const bool has_any_fusion = fusion_local.gate != nullptr || fusion_local.x_bias != nullptr ||
                                    fusion_local.gate_bias != nullptr || fusion_local.x_scale != nullptr ||
                                    fusion_local.gate_scale != nullptr || fusion_local.moe_weights != nullptr ||
                                    fusion_local.shared_up != nullptr || fusion_local.multi_n > 1 ||
                                    fusion_local.out_scale != 1.0f;
        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        if (src0->type == GGML_TYPE_Q8_0 && !ids && !has_any_fusion &&
            ncols_dst >= 1 && ncols_dst <= 8 && nchannels_dst == 1 && ne3 == 1 &&
            ne01 > 0 && ne01 <= 64 && ne01 < nsm && ne00 >= 4096 && (ne00 % QK8_0) == 0) {
            float * sk_buf = nullptr;
            uint32_t * sk_cnt = nullptr;
            if (ctx.ensure_mmvf_splitk(stream, sk_buf, sk_cnt)) {
                const int split_k = std::min(16, std::max(2, (2 * nsm + (int) ne01 - 1) / (int) ne01));
                const dim3 grid((unsigned int) ne01, (unsigned int) split_k, 1);
                const dim3 block(128, 1, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                const int64_t n_blocks = ne00 / QK8_0;
                const auto launch_sk = [&](auto nt_tag) {
                    constexpr int NT = decltype(nt_tag)::value;
                    ggml_cuda_kernel_launch(mul_mat_vec_q8_0_splitk<NT>, lp,
                        (const block_q8_0 *) src0->data, (const block_q8_1 *) src1_q8_1_ptr, dst_d,
                        sk_buf, sk_cnt, n_blocks, s01, stride_col_y, stride_col_dst, split_k);
                };
                switch (ncols_dst) {
                    case 1: launch_sk(std::integral_constant<int, 1>{}); break;
                    case 2: launch_sk(std::integral_constant<int, 2>{}); break;
                    case 3: launch_sk(std::integral_constant<int, 3>{}); break;
                    case 4: launch_sk(std::integral_constant<int, 4>{}); break;
                    case 5: launch_sk(std::integral_constant<int, 5>{}); break;
                    case 6: launch_sk(std::integral_constant<int, 6>{}); break;
                    case 7: launch_sk(std::integral_constant<int, 7>{}); break;
                    case 8: launch_sk(std::integral_constant<int, 8>{}); break;
                }
                return;
            }
        }
    }

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_ptr, ids_d, fusion_local, dst_d, ne00,
        ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
