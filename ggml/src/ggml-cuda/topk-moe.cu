#include "ggml-cuda/common.cuh"
#include "ggml.h"
#include "norm.cuh"
#include "quantize.cuh"
#include "topk-moe.cuh"
#include "vecdotq.cuh"

#include <cmath>
#include <initializer_list>

// Kernel config struct - passed by value to CUDA kernel
struct topk_moe_config {
    bool  use_sigmoid;
    bool  use_sqrt_softplus;
    bool  with_norm;
    bool  delayed_softmax;
    int   n_groups;
    int   n_group_used;
    float norm_bias;
    int   k_min;
    float tau_rel;
    float tau_mass;
    float easy_w0;
    int   easy_k_min;
    float missed_mass_alpha;
    float tau_sub;
    float tau_mass_rel;
    float tau_skip;
    float tau_conf;
};

// Warp-local softmax used for both the pre-top-k logits and the post-top-k delayed path.
template <int experts_per_thread, bool use_limit>
__device__ void softmax_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    float max_val = -INFINITY;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            max_val = max(max_val, vals[i]);
        }
    }

    max_val = warp_reduce_max<warp_size>(max_val);

    float sum = 0.f;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            const float val = expf(vals[i] - max_val);
            vals[i]         = val;
            sum += val;
        } else {
            vals[i] = 0.f;
        }
    }

    sum = warp_reduce_sum<warp_size>(sum);

    const float inv_sum = 1.0f / sum;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            vals[i] *= inv_sum;
        }
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sigmoid_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? 1.f / (1.f + expf(-vals[i])) : -INFINITY;
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sqrt_softplus_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? sqrtf(vals[i] > 20.0f ? vals[i] : log1pf(expf(vals[i]))) : -INFINITY;
    }
}

// Set -inf for experts outside the top n_group_used groups. Group score is the sum of its top-2 experts (DeepSeek V3).
template <int n_experts, int experts_per_thread>
__device__ void group_mask_warp_inplace(float (&vals)[experts_per_thread], const int n_groups, const int n_group_used, const int lane) {
    const int n_per_group = n_experts / n_groups;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    float score = -INFINITY; // lane g holds the score of group g
    for (int g = 0; g < n_groups; g++) {
        float top1 = -INFINITY;
        float top2 = -INFINITY;
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            if ((i * warp_size + lane) / n_per_group == g) {
                top2 = fmaxf(top2, fminf(top1, vals[i]));
                top1 = fmaxf(top1, vals[i]);
            }
        }
#pragma unroll
        for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
            const float o1 = ggml_cuda_shfl_xor(top1, offset, warp_size);
            const float o2 = ggml_cuda_shfl_xor(top2, offset, warp_size);
            top2 = fmaxf(fminf(top1, o1), fmaxf(top2, o2));
            top1 = fmaxf(top1, o1);
        }
        if (lane == g) {
            score = top1 + top2;
        }
    }

    // rank of each group, lower index wins ties
    int rank = 0;
    for (int g = 0; g < n_groups; g++) {
        const float other = ggml_cuda_shfl(score, g, warp_size);
        rank += other > score || (other == score && g < lane);
    }
    const auto keep = ggml_cuda_ballot(lane < n_groups && rank < n_group_used);

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int g = (i * warp_size + lane) / n_per_group;
        if (g >= n_groups || !((keep >> g) & 1)) {
            vals[i] = -INFINITY;
        }
    }
}

static __device__ constexpr int calc_experts_per_thread(int n_experts, int warp_size)
{
    if(n_experts <= warp_size) {
        return 1;
    }
    if(n_experts % warp_size == 0) {
        return n_experts / warp_size;
    }
    return n_experts / warp_size + 1;
}

/*
    This kernel does the following:
    1. optionally softmax over the logits per token [n_experts, n_tokens]
    2. argmax reduce over the top-k (n_experts_used) logits
    3. write weights + ids to global memory
    4. optionally normalize the weights or apply softmax over the selected logits

    It is intended as fusion of softmax->top-k->get_rows pipeline for MoE models
*/
template <int n_experts, bool has_bias>
__launch_bounds__(TOPK_MOE_ROWS_PER_BLOCK * ggml_cuda_get_physical_warp_size(), 1)
__global__ void topk_moe_cuda(const float *         logits,
                              float *               weights,
                              int32_t *             ids,
                              float *               bias,
                              const int             n_rows,
                              const int             n_expert_used,
                              const float           clamp_val,
                              const float           scale_val,
                              const topk_moe_config config,
                              const int32_t *       slot_map,
                              int32_t *             slots_out) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#if defined(GGML_USE_MUSA)
    // MUSA: every warp of a partially filled block must reach the barrier below.
    const int row = MIN(blockIdx.x * blockDim.y + threadIdx.y, n_rows - 1);
#else
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
#endif // defined(GGML_USE_MUSA)
    constexpr int experts_per_thread = calc_experts_per_thread(n_experts, warp_size);

    float wt[experts_per_thread];

    // Initialize all slots to -INFINITY
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = -INFINITY;
    }

    ggml_cuda_pdl_sync();
    if (row < n_rows) {
        const float * row_logits = logits + n_experts * row;
#pragma unroll
        for (int i = 0; i < n_experts; i += warp_size) {
            const int expert  = i + threadIdx.x;
            wt[i / warp_size] = (n_experts % warp_size == 0 || expert < n_experts) ? row_logits[expert] : -INFINITY;
        }
    }

    // Weights and IDs can alias logits, so wait until every row in the block reads its logits.
    __syncthreads();

    if (row >= n_rows) {
        return;
    }

    logits += n_experts * row;
    weights += n_expert_used * row;
    ids += n_experts * row;
    if (slots_out != nullptr) {
        slots_out += n_expert_used * row;
    }

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
           sigmoid_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else if (config.use_sqrt_softplus) {
           sqrt_softplus_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else {
           softmax_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        }
    }

    // Sanitize NaN to -FLT_MAX so the iterative argmax produces unique expert IDs.
    // NaN comparisons always return false, which would cause the same expert to be
    // selected repeatedly. -FLT_MAX compares normally and is still excluded by the
    // -INFINITY sentinel used after each selection round.
    // More relevant for the cuBLAS path. See https://github.com/ggml-org/llama.cpp/issues/19659
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    // selection_wt is only needed when bias is present (selection uses wt + bias)
    // when no bias, we use wt directly for both selection and weight values
    [[maybe_unused]] float selection_wt[has_bias ? experts_per_thread : 1];

    if constexpr (has_bias) {
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            selection_wt[i] = -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < n_experts; i += warp_size) {
            const int expert = i + threadIdx.x;
            selection_wt[i / warp_size] =
                (n_experts % warp_size == 0 || expert < n_experts) ? wt[i / warp_size] + bias[expert] : -INFINITY;
            if (__isnanf(selection_wt[i / warp_size])) {
                selection_wt[i / warp_size] = -FLT_MAX;
            }
        }
    }

    // without bias, masking wt is safe: the matcher ensures the kept groups hold all used experts
    if (config.n_groups > 0) {
        if constexpr (has_bias) {
            group_mask_warp_inplace<n_experts>(selection_wt, config.n_groups, config.n_group_used, threadIdx.x);
        } else {
            group_mask_warp_inplace<n_experts>(wt, config.n_groups, config.n_group_used, threadIdx.x);
        }
    }

    //at this point, each thread holds either a portion of the softmax distribution
    //or the raw logits. We do the argmax reduce over n_expert_used, each time marking
    //the expert weight as -inf to exclude from the next iteration

    float wt_sum = 0.f;

    float output_weights[experts_per_thread];

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        output_weights[i] = 0.f;
    }

    ggml_cuda_pdl_lc();
    float w0_val = 0.0f;
    float cum_wt = 0.0f;
    bool  pruned = false;
    for (int k = 0; k < n_expert_used; k++) {
        if (pruned) {
            if ((k & (warp_size - 1)) == threadIdx.x) {
                output_weights[k / warp_size] = config.delayed_softmax ? -INFINITY : 0.0f;
            }
            if (threadIdx.x == 0) {
                ids[k] = -1;
                if (slots_out != nullptr) {
                    slots_out[k] = -1;
                }
            }
            continue;
        }
        float max_val    = wt[0];
        int   max_expert = threadIdx.x;

        if constexpr (has_bias) {
            float max_val_s = selection_wt[0];

#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && selection_wt[i] > max_val_s) {
                    max_val    = wt[i];
                    max_val_s  = selection_wt[i];
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const float val_s  = ggml_cuda_shfl_xor(max_val_s, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val_s > max_val_s || (val_s == max_val_s && expert < max_expert)) {
                    max_val    = val;
                    max_val_s  = val_s;
                    max_expert = expert;
                }
            }

            if ((max_expert & (warp_size - 1)) == threadIdx.x) {
                const int target_i = max_expert / warp_size;
#pragma unroll
                for (int i = 0; i < experts_per_thread; i++) {
                    if (i == target_i) {
                        selection_wt[i] = -INFINITY;
                    }
                }
            }
        } else {
#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && wt[i] > max_val) {
                    max_val    = wt[i];
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val > max_val || (val == max_val && expert < max_expert)) {
                    max_val    = val;
                    max_expert = expert;
                }
            }

            if ((max_expert & (warp_size - 1)) == threadIdx.x) {
                const int target_i = max_expert / warp_size;
#pragma unroll
                for (int i = 0; i < experts_per_thread; i++) {
                    if (i == target_i) {
                        wt[i] = -INFINITY;
                    }
                }
            }
        }

        if (k == 0) {
            w0_val = max_val;
        }
        const bool  is_easy     = (config.easy_w0 > 0.0f && w0_val >= config.easy_w0);
        const int   eff_k_min   = is_easy ? config.easy_k_min : config.k_min;
        const float eff_tau_rel = (config.easy_w0 > 0.0f && !is_easy) ? (config.tau_rel * 0.6f) : config.tau_rel;
        if (config.k_min > 0 && k >= eff_k_min &&
            ((eff_tau_rel > 0.0f && max_val < eff_tau_rel * w0_val) ||
             (config.tau_mass > 0.0f && cum_wt >= config.tau_mass))) {
            pruned = true;
            if ((k & (warp_size - 1)) == threadIdx.x) {
                const int target_k = k / warp_size;
                const float zval = config.delayed_softmax ? -INFINITY : 0.0f;
#pragma unroll
                for (int i = 0; i < experts_per_thread; i++) {
                    if (i == target_k) {
                        output_weights[i] = zval;
                    }
                }
            }
            if (threadIdx.x == 0) {
                ids[k] = -1;
                if (slots_out != nullptr) {
                    slots_out[k] = -1;
                }
            }
            continue;
        }
        cum_wt += max_val;

        if ((k & (warp_size - 1)) == threadIdx.x) {
            const int target_k = k / warp_size;
#pragma unroll
            for (int i = 0; i < experts_per_thread; i++) {
                if (i == target_k) {
                    output_weights[i] = max_val;
                }
            }
        }

        if ((max_expert & (warp_size - 1)) == threadIdx.x) {
            ids[k] = max_expert;
            if (slots_out != nullptr) {
                slots_out[k] = slot_map[max_expert];
            }
            if (config.with_norm) {
                wt_sum += max_val;
            }
        }
    }

    if (config.with_norm) {
        wt_sum              = warp_reduce_sum<warp_size>(wt_sum);
        wt_sum              = max(wt_sum, clamp_val) + config.norm_bias;
        const float inv_sum = 1.0f / wt_sum;

        for (int i = 0; i < experts_per_thread; i++) {
            output_weights[i] *= inv_sum;
        }
    }

    if (config.delayed_softmax) {
        softmax_warp_inplace<experts_per_thread, true>(output_weights, n_expert_used, threadIdx.x);
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int idx = i * warp_size + threadIdx.x;
        if (idx < n_expert_used) {
            weights[idx] = output_weights[i] * scale_val;
        }
    }
}

template <typename T>
static __device__ __forceinline__ T ggml_ldcg(const T * p) {
#ifdef GGML_USE_HIP
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return __ldcg(p);
#endif
}

template <bool has_bias>
static __device__ __forceinline__ void topk_moe_512_r1_body(const float *                logits,
                                                            float *                      weights,
                                                            int32_t *                    ids,
                                                            const float * __restrict__   bias,
                                                            const int                    n_expert_used,
                                                            const float                  clamp_val,
                                                            const float                  scale_val,
                                                            const topk_moe_config        config,
                                                            const int32_t * __restrict__ slot_map,
                                                            int32_t * __restrict__       slots_out,
                                                            float * __restrict__         cpy_dst = nullptr) {
    const int tid  = threadIdx.x; // 0..127 (4 warps x 32 lanes)
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float   s_val[2][4];
    __shared__ int     s_idx[2][4];
    __shared__ float   s_wt_sel;
    __shared__ float   s_inv_norm;
    __shared__ int32_t s_out_id[32];
    __shared__ float   s_out_wt[32];
    __shared__ float   s_unc_wt[32];

    const int e0 = tid;
    const int e1 = tid + 128;
    const int e2 = tid + 256;
    const int e3 = tid + 384;

    float v0 = ggml_ldcg(&logits[e0]); if (__isnanf(v0)) { v0 = -INFINITY; }
    float v1 = ggml_ldcg(&logits[e1]); if (__isnanf(v1)) { v1 = -INFINITY; }
    float v2 = ggml_ldcg(&logits[e2]); if (__isnanf(v2)) { v2 = -INFINITY; }
    float v3 = ggml_ldcg(&logits[e3]); if (__isnanf(v3)) { v3 = -INFINITY; }

    float tmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    tmax = warp_reduce_max<32>(tmax);
    if (lane == 0) { s_val[0][warp] = tmax; }
    __syncthreads();
    const float bmax = fmaxf(fmaxf(s_val[0][0], s_val[0][1]), fmaxf(s_val[0][2], s_val[0][3]));

    v0 = expf(v0 - bmax);
    v1 = expf(v1 - bmax);
    v2 = expf(v2 - bmax);
    v3 = expf(v3 - bmax);

    float tsum = warp_reduce_sum<32>(v0 + v1 + v2 + v3);
    if (lane == 0) { s_val[1][warp] = tsum; }
    __syncthreads();
    const float sum_all = s_val[1][0] + s_val[1][1] + s_val[1][2] + s_val[1][3];
    const float inv_sum = (sum_all > 0.0f) ? (1.0f / sum_all) : 0.0f;
    v0 *= inv_sum; v1 *= inv_sum; v2 *= inv_sum; v3 *= inv_sum;
    if (__isnanf(v0)) { v0 = 0.0f; }
    if (__isnanf(v1)) { v1 = 0.0f; }
    if (__isnanf(v2)) { v2 = 0.0f; }
    if (__isnanf(v3)) { v3 = 0.0f; }

    if (cpy_dst != nullptr) {
        const float o0 = cpy_dst[e0]; cpy_dst[e0] = (isfinite(o0) ? 0.90f * o0 : 0.0f) + v0;
        const float o1 = cpy_dst[e1]; cpy_dst[e1] = (isfinite(o1) ? 0.90f * o1 : 0.0f) + v1;
        const float o2 = cpy_dst[e2]; cpy_dst[e2] = (isfinite(o2) ? 0.90f * o2 : 0.0f) + v2;
        const float o3 = cpy_dst[e3]; cpy_dst[e3] = (isfinite(o3) ? 0.90f * o3 : 0.0f) + v3;
    }

    const float b0 = has_bias ? bias[e0] : 0.0f;
    const float b1 = has_bias ? bias[e1] : 0.0f;
    const float b2 = has_bias ? bias[e2] : 0.0f;
    const float b3 = has_bias ? bias[e3] : 0.0f;
    float s0 = has_bias ? (v0 + b0) : v0;
    float s1 = has_bias ? (v1 + b1) : v1;
    float s2 = has_bias ? (v2 + b2) : v2;
    float s3 = has_bias ? (v3 + b3) : v3;
    if (__isnanf(s0)) { s0 = -FLT_MAX; }
    if (__isnanf(s1)) { s1 = -FLT_MAX; }
    if (__isnanf(s2)) { s2 = -FLT_MAX; }
    if (__isnanf(s3)) { s3 = -FLT_MAX; }

    float w0_val = 0.0f;
    float last_sel_w = 0.0f;
    float cum_wt = 0.0f;
    float wt_sum = 0.0f;
    bool  pruned = false;

    for (int k = 0; k < n_expert_used; ++k) {
        if (pruned) {
            if (tid == 0) { s_out_id[k] = -1; s_out_wt[k] = 0.0f; }
            continue;
        }
        const int buf = k & 1;
        float mv = s0; int me = e0;
        if (s1 > mv) { mv = s1; me = e1; }
        if (s2 > mv) { mv = s2; me = e2; }
        if (s3 > mv) { mv = s3; me = e3; }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float ov = ggml_cuda_shfl_xor(mv, mask, 32);
            const int   oe = ggml_cuda_shfl_xor(me, mask, 32);
            if (ov > mv || (ov == mv && oe < me)) { mv = ov; me = oe; }
        }
        if (lane == 0) { s_val[buf][warp] = mv; s_idx[buf][warp] = me; }
        __syncthreads();

        float gv = s_val[buf][0]; int ge = s_idx[buf][0];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            const float ov = s_val[buf][w];
            const int   oe = s_idx[buf][w];
            if (ov > gv || (ov == gv && oe < ge)) { gv = ov; ge = oe; }
        }
        if (e0 == ge) { s0 = -INFINITY; if constexpr (has_bias) { s_wt_sel = v0; } }
        else if (e1 == ge) { s1 = -INFINITY; if constexpr (has_bias) { s_wt_sel = v1; } }
        else if (e2 == ge) { s2 = -INFINITY; if constexpr (has_bias) { s_wt_sel = v2; } }
        else if (e3 == ge) { s3 = -INFINITY; if constexpr (has_bias) { s_wt_sel = v3; } }

        float sel_w = gv;
        if constexpr (has_bias) {
            __syncthreads();
            sel_w = s_wt_sel;
        }

        if (k == 0) { w0_val = sel_w; }
        if (config.tau_mass_rel <= 0.0f && config.tau_skip <= 0.0f) {
            const bool  is_easy     = (config.easy_w0 > 0.0f && w0_val >= config.easy_w0);
            const int   eff_k_min   = is_easy ? config.easy_k_min : config.k_min;
            const float eff_tau_rel = (config.easy_w0 > 0.0f && !is_easy) ? (config.tau_rel * 0.6f) : config.tau_rel;
            if (config.k_min > 0 && k >= eff_k_min &&
                ((eff_tau_rel > 0.0f && sel_w < eff_tau_rel * w0_val) ||
                 (config.tau_mass > 0.0f && cum_wt >= config.tau_mass))) {
                pruned = true;
                if (tid == 0) { s_out_id[k] = -1; s_out_wt[k] = 0.0f; }
                continue;
            }
        }
        cum_wt += sel_w;
        last_sel_w = sel_w;
        if (tid == 0) {
            s_out_id[k] = ge;
            s_out_wt[k] = sel_w;
            if (config.with_norm) { wt_sum += sel_w; }
        }
    }
    // Exact true top-k mass over uncached experts for missed-mass renorm & garbage-substitute pruning
    if constexpr (has_bias) {
        if (config.missed_mass_alpha > 0.0f || config.tau_sub > 0.0f) {
            float u0 = (b0 < -1e4f) ? v0 : -INFINITY;
            float u1 = (b1 < -1e4f) ? v1 : -INFINITY;
            float u2 = (b2 < -1e4f) ? v2 : -INFINITY;
            float u3 = (b3 < -1e4f) ? v3 : -INFINITY;
            for (int k = 0; k < n_expert_used; ++k) {
                const int buf = k & 1;
                float mv = u0; int me = e0;
                if (u1 > mv) { mv = u1; me = e1; }
                if (u2 > mv) { mv = u2; me = e2; }
                if (u3 > mv) { mv = u3; me = e3; }
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    const float ov = ggml_cuda_shfl_xor(mv, mask, 32);
                    const int   oe = ggml_cuda_shfl_xor(me, mask, 32);
                    if (ov > mv || (ov == mv && oe < me)) { mv = ov; me = oe; }
                }
                if (lane == 0) { s_val[buf][warp] = mv; s_idx[buf][warp] = me; }
                __syncthreads();
                float gv = s_val[buf][0]; int ge = s_idx[buf][0];
#pragma unroll
                for (int w = 1; w < 4; ++w) {
                    const float ov = s_val[buf][w];
                    const int   oe = s_idx[buf][w];
                    if (ov > gv || (ov == gv && oe < ge)) { gv = ov; ge = oe; }
                }
                if (e0 == ge) { u0 = -INFINITY; }
                else if (e1 == ge) { u1 = -INFINITY; }
                else if (e2 == ge) { u2 = -INFINITY; }
                else if (e3 == ge) { u3 = -INFINITY; }
                if (tid == 0) {
                    s_unc_wt[k] = (gv > 0.0f) ? gv : 0.0f;
                }
            }
        }
    }
    if (tid == 0) {
        float m_true = 0.0f;
        if constexpr (has_bias) {
            if (config.missed_mass_alpha > 0.0f || config.tau_sub > 0.0f) {
                int ci = 0, ui = 0;
                float v_true_k = 0.0f;
                for (int m = 0; m < n_expert_used; ++m) {
                    const float cw = (ci < n_expert_used && s_out_id[ci] >= 0) ? s_out_wt[ci] : -1.0f;
                    const float uw = (ui < n_expert_used) ? s_unc_wt[ui] : -1.0f;
                    if (cw >= uw) {
                        if (cw > 0.0f) { m_true += cw; v_true_k = cw; ++ci; }
                    } else {
                        if (uw > 0.0f) { m_true += uw; v_true_k = uw; ++ui; }
                    }
                }
                if (config.tau_sub > 0.0f) {
                    const int n_true_hits = ci;
                    const int sub_k_min = (config.k_min > 2) ? config.k_min : 2;
                    float kept = 0.0f;
                    for (int k = 0; k < n_expert_used; ++k) {
                        if (s_out_id[k] < 0) { continue; }
                        if (k >= n_true_hits && k >= sub_k_min && s_out_wt[k] < config.tau_sub * v_true_k) {
                            s_out_id[k] = -1;
                            s_out_wt[k] = 0.0f;
                        } else {
                            kept += s_out_wt[k];
                        }
                    }
                    if (config.with_norm) { wt_sum = kept; }
                }
            }
        }
        const float pre_prune_wt = wt_sum;
        // Scale-invariant post-top-k pruning (tau_skip for flat router -> k=0; tau_mass_rel for adaptive k)
        if (config.tau_skip > 0.0f || config.tau_mass_rel > 0.0f || config.tau_conf > 0.0f) {
            const float topk_total = (config.with_norm ? wt_sum : cum_wt);
            if (config.tau_skip > 0.0f && topk_total < config.tau_skip) {
                for (int k = 0; k < n_expert_used; ++k) { s_out_id[k] = -1; s_out_wt[k] = 0.0f; }
                wt_sum = 0.0f;
            } else if (config.tau_conf > 0.0f && topk_total > 0.0f && s_out_wt[0] >= config.tau_conf * topk_total) {
                const int kmin = config.k_min > 0 ? config.k_min : 2;
                float kept = 0.0f;
                int n_kept = 0;
                for (int k = 0; k < n_expert_used; ++k) {
                    if (s_out_id[k] < 0) { continue; }
                    if (n_kept < kmin) {
                        kept += s_out_wt[k];
                        ++n_kept;
                    } else {
                        s_out_id[k] = -1;
                        s_out_wt[k] = 0.0f;
                    }
                }
                if (config.with_norm) { wt_sum = kept; }
            } else if (config.tau_mass_rel > 0.0f &&
                       !(config.easy_w0 > 0.0f && topk_total > 0.0f && s_out_wt[0] < config.easy_w0 * topk_total)) {
                const float target = config.tau_mass_rel * topk_total;
                const int   kmin   = config.k_min > 0 ? config.k_min : 1;
                float kept = 0.0f;
                bool  cut  = false;
                for (int k = 0; k < n_expert_used; ++k) {
                    if (s_out_id[k] < 0) { continue; }
                    if (!cut) {
                        kept += s_out_wt[k];
                        if (k + 1 >= kmin && kept >= target) { cut = true; }
                    } else {
                        s_out_id[k] = -1;
                        s_out_wt[k] = 0.0f;
                    }
                }
                if (config.with_norm) { wt_sum = kept; }
            }
        }
        float denom;
        if constexpr (has_bias) {
            if (config.missed_mass_alpha > 0.0f && m_true > 0.0f) {
                const float eff_m = (pre_prune_wt > 0.0f) ? (m_true * (wt_sum / pre_prune_wt)) : m_true;
                denom = fmaxf((1.0f - config.missed_mass_alpha) * wt_sum + config.missed_mass_alpha * eff_m, 6.103515625e-5f) + config.norm_bias;
            } else {
                denom = fmaxf(wt_sum, clamp_val) + config.norm_bias;
            }
        } else {
            denom = fmaxf(wt_sum, clamp_val) + config.norm_bias;
        }
        s_inv_norm = config.with_norm ? (wt_sum > 0.0f && denom > 0.0f ? (1.0f / denom) : 0.0f) : 1.0f;
    }
    __syncthreads();
    if (tid < n_expert_used) {
        const int32_t eid = s_out_id[tid];
        ids[tid] = eid;
        if (slots_out != nullptr) {
            slots_out[tid] = (eid >= 0) ? slot_map[eid] : -1;
        }
        weights[tid] = s_out_wt[tid] * s_inv_norm * scale_val;
    }
}

template <bool has_bias>
static __global__ void topk_moe_cuda_512_r1(const float *                logits,
                                            float *                      weights,
                                            int32_t *                    ids,
                                            const float * __restrict__   bias,
                                            const int                    n_expert_used,
                                            const float                  clamp_val,
                                            const float                  scale_val,
                                            const topk_moe_config        config,
                                            const int32_t * __restrict__ slot_map,
                                            int32_t * __restrict__       slots_out) {
    topk_moe_512_r1_body<has_bias>(logits, weights, ids, bias, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out);
}

// 4-warp Wave32 single-row softmax + top-k for n_experts == 256 (Qwen 4, DeepSeek-V3/R1, etc.): 2 experts/thread
template <bool has_bias>
static __device__ __forceinline__ void topk_moe_256_r1_body(const float * __restrict__   logits,
                                                            float * __restrict__         weights,
                                                            int32_t * __restrict__       ids,
                                                            const float * __restrict__   bias,
                                                            const int                    n_expert_used,
                                                            const float                  clamp_val,
                                                            const float                  scale_val,
                                                            const topk_moe_config        config,
                                                            const int32_t * __restrict__ slot_map,
                                                            int32_t * __restrict__       slots_out,
                                                            float * __restrict__         cpy_dst) {
    const int tid  = threadIdx.x; // 0..127 (4 warps x 32 lanes)
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float   s_val[2][4];
    __shared__ int     s_idx[2][4];
    __shared__ float   s_wt_sel;
    __shared__ int32_t s_out_id[32];
    __shared__ float   s_out_wt[32];
    __shared__ float   s_out_sel[32];
    __shared__ float   s_unc_wt[32];
    __shared__ float   s_unc_sel[32];

    const int e0 = tid;
    const int e1 = tid + 128;

    float v0 = ggml_ldcg(&logits[e0]); if (__isnanf(v0)) { v0 = -INFINITY; }
    float v1 = ggml_ldcg(&logits[e1]); if (__isnanf(v1)) { v1 = -INFINITY; }

    if (config.use_sqrt_softplus) {
        v0 = sqrtf(v0 > 20.0f ? v0 : log1pf(expf(v0)));
        v1 = sqrtf(v1 > 20.0f ? v1 : log1pf(expf(v1)));
    } else if (config.use_sigmoid) {
        v0 = 1.0f / (1.0f + expf(-v0));
        v1 = 1.0f / (1.0f + expf(-v1));
    } else {
        float tmax = warp_reduce_max<32>(fmaxf(v0, v1));
        if (lane == 0) { s_val[0][warp] = tmax; }
        __syncthreads();
        const float bmax = fmaxf(fmaxf(s_val[0][0], s_val[0][1]), fmaxf(s_val[0][2], s_val[0][3]));

        v0 = expf(v0 - bmax);
        v1 = expf(v1 - bmax);

        float tsum = warp_reduce_sum<32>(v0 + v1);
        if (lane == 0) { s_val[1][warp] = tsum; }
        __syncthreads();
        const float sum_all = s_val[1][0] + s_val[1][1] + s_val[1][2] + s_val[1][3];
        const float inv_sum = (sum_all > 0.0f) ? (1.0f / sum_all) : 0.0f;
        v0 *= inv_sum; v1 *= inv_sum;
    }
    if (__isnanf(v0)) { v0 = 0.0f; }
    if (__isnanf(v1)) { v1 = 0.0f; }

    if (cpy_dst != nullptr) {
        const float o0 = cpy_dst[e0]; cpy_dst[e0] = (o0 > 0.0f && isfinite(o0)) ? (0.90f * o0 + 0.10f * v0) : v0;
        const float o1 = cpy_dst[e1]; cpy_dst[e1] = (o1 > 0.0f && isfinite(o1)) ? (0.90f * o1 + 0.10f * v1) : v1;
    }

    const float b0 = has_bias ? bias[e0] : 0.0f;
    const float b1 = has_bias ? bias[e1] : 0.0f;
    float s0 = has_bias ? (v0 + b0) : v0;
    float s1 = has_bias ? (v1 + b1) : v1;
    if (__isnanf(s0)) { s0 = -FLT_MAX; }
    if (__isnanf(s1)) { s1 = -FLT_MAX; }

    float wt_sum = 0.0f;
    for (int k = 0; k < n_expert_used; ++k) {
        const int buf = k & 1;
        float mv = s0; int me = e0;
        if (s1 > mv) { mv = s1; me = e1; }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float ov = ggml_cuda_shfl_xor(mv, mask, 32);
            const int   oe = ggml_cuda_shfl_xor(me, mask, 32);
            if (ov > mv || (ov == mv && oe < me)) { mv = ov; me = oe; }
        }
        if (lane == 0) { s_val[buf][warp] = mv; s_idx[buf][warp] = me; }
        __syncthreads();

        float gv = s_val[buf][0]; int ge = s_idx[buf][0];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            const float ov = s_val[buf][w];
            const int   oe = s_idx[buf][w];
            if (ov > gv || (ov == gv && oe < ge)) { gv = ov; ge = oe; }
        }
        if (e0 == ge)      { s0 = -INFINITY; if constexpr (has_bias) { s_wt_sel = v0; } }
        else if (e1 == ge) { s1 = -INFINITY; if constexpr (has_bias) { s_wt_sel = v1; } }

        float sel_w = gv;
        if constexpr (has_bias) {
            __syncthreads();
            sel_w = s_wt_sel;
        }
        if (tid == 0) {
            s_out_id[k]  = ge;
            s_out_wt[k]  = sel_w;
            s_out_sel[k] = gv;
            if (config.with_norm) { wt_sum += sel_w; }
        }
    }
    // Exact true top-k mass over uncached experts for missed-mass renorm & garbage-substitute pruning
    // Uncached bias is encoded as (-1024.0f + exp_probs_b) in sync_route_bias so true selection score is v + (b + 1024.0f).
    if constexpr (has_bias) {
        if (config.missed_mass_alpha > 0.0f || config.tau_sub > 0.0f) {
            const float u0_sel = (b0 < -512.0f) ? (v0 + (b0 + 1024.0f)) : -INFINITY;
            const float u1_sel = (b1 < -512.0f) ? (v1 + (b1 + 1024.0f)) : -INFINITY;
            float u0 = u0_sel;
            float u1 = u1_sel;
            for (int k = 0; k < n_expert_used; ++k) {
                const int buf = k & 1;
                float mv = u0; int me = e0;
                if (u1 > mv) { mv = u1; me = e1; }
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    const float ov = ggml_cuda_shfl_xor(mv, mask, 32);
                    const int   oe = ggml_cuda_shfl_xor(me, mask, 32);
                    if (ov > mv || (ov == mv && oe < me)) { mv = ov; me = oe; }
                }
                if (lane == 0) { s_val[buf][warp] = mv; s_idx[buf][warp] = me; }
                __syncthreads();
                float gv = s_val[buf][0]; int ge = s_idx[buf][0];
#pragma unroll
                for (int w = 1; w < 4; ++w) {
                    const float ov = s_val[buf][w];
                    const int   oe = s_idx[buf][w];
                    if (ov > gv || (ov == gv && oe < ge)) { gv = ov; ge = oe; }
                }
                if (e0 == ge)      { u0 = -INFINITY; s_wt_sel = v0; }
                else if (e1 == ge) { u1 = -INFINITY; s_wt_sel = v1; }
                __syncthreads();
                const float uw = (gv > -1e30f) ? s_wt_sel : 0.0f;
                if (tid == 0) {
                    s_unc_sel[k] = gv;
                    s_unc_wt[k]  = (uw > 0.0f) ? uw : 0.0f;
                }
            }
        }
    }
    __shared__ float s_inv_norm;
    if (tid == 0) {
        float m_true = 0.0f;
        if constexpr (has_bias) {
            if (config.missed_mass_alpha > 0.0f || config.tau_sub > 0.0f) {
                int ci = 0, ui = 0;
                float v_true_k = 0.0f;
                for (int m = 0; m < n_expert_used; ++m) {
                    const float cs = (ci < n_expert_used && s_out_id[ci] >= 0) ? s_out_sel[ci] : -1e30f;
                    const float us = (ui < n_expert_used) ? s_unc_sel[ui] : -1e30f;
                    if (cs >= us) {
                        if (ci < n_expert_used && s_out_id[ci] >= 0) {
                            const float cw = s_out_wt[ci];
                            if (cw > 0.0f) { m_true += cw; v_true_k = cw; }
                            ++ci;
                        }
                    } else {
                        if (ui < n_expert_used && s_unc_sel[ui] > -1e30f) {
                            const float uw = s_unc_wt[ui];
                            if (uw > 0.0f) { m_true += uw; v_true_k = uw; }
                            ++ui;
                        }
                    }
                }
                if (config.tau_sub > 0.0f) {
                    const int n_true_hits = ci;
                    const int sub_k_min = (config.k_min > 2) ? config.k_min : 2;
                    float kept = 0.0f;
                    for (int k = 0; k < n_expert_used; ++k) {
                        if (s_out_id[k] < 0) { continue; }
                        if (k >= n_true_hits && k >= sub_k_min && s_out_wt[k] < config.tau_sub * v_true_k) {
                            s_out_id[k] = -1;
                            s_out_wt[k] = 0.0f;
                        } else {
                            kept += s_out_wt[k];
                        }
                    }
                    if (config.with_norm) { wt_sum = kept; }
                }
            }
        }
        const float pre_prune_wt = wt_sum;
        if (config.tau_mass_rel > 0.0f || config.tau_conf > 0.0f) {
            const float topk_total = wt_sum;
            const int k_floor = config.k_min > 0 ? config.k_min : 1;
            const bool confident = (config.tau_conf <= 0.0f) || (topk_total > 0.0f && s_out_wt[0] >= config.tau_conf * topk_total);
            if (confident && topk_total > 0.0f && config.tau_mass_rel > 0.0f) {
                float kept = 0.0f;
                int n_keep = 0;
                for (int k = 0; k < n_expert_used; ++k) {
                    if (s_out_id[k] < 0) { continue; }
                    kept += s_out_wt[k];
                    ++n_keep;
                    if (n_keep >= k_floor && kept >= config.tau_mass_rel * topk_total) {
                        for (int j = k + 1; j < n_expert_used; ++j) {
                            s_out_id[j] = -1;
                            s_out_wt[j] = 0.0f;
                        }
                        break;
                    }
                }
                if (config.with_norm) { wt_sum = kept; }
            }
        }
        float inv_norm = scale_val;
        if (config.with_norm) {
            float denom;
            if constexpr (has_bias) {
                if (config.missed_mass_alpha > 0.0f && m_true > 0.0f) {
                    const float eff_m = fmaxf(wt_sum, (pre_prune_wt > 0.0f) ? (m_true * (wt_sum / pre_prune_wt)) : m_true);
                    denom = fmaxf((1.0f - config.missed_mass_alpha) * wt_sum + config.missed_mass_alpha * eff_m, 6.103515625e-5f) + config.norm_bias;
                } else {
                    denom = (config.norm_bias != 0.0f) ? (wt_sum + config.norm_bias) : fmaxf(wt_sum, clamp_val);
                }
            } else {
                denom = (config.norm_bias != 0.0f) ? (wt_sum + config.norm_bias) : fmaxf(wt_sum, clamp_val);
            }
            inv_norm = (wt_sum > 0.0f && denom > 0.0f) ? (scale_val / denom) : 0.0f;
        }
        s_inv_norm = inv_norm;
    }
    __syncthreads();
    if (tid < n_expert_used) {
        const int32_t id = s_out_id[tid];
        ids[tid] = id;
        weights[tid] = s_out_wt[tid] * s_inv_norm;
        if (slots_out != nullptr && slot_map != nullptr) {
            slots_out[tid] = (id >= 0) ? slot_map[id] : -1;
        }
    }
}

// Fused F32/BF16 router GEMV ([K, n_experts] x [K, n_rows]) + optional CPY + 4-warp topk_moe (dim3(64, n_rows) x 128 threads)
template <bool has_bias, int n_experts, bool is_bf16 = false>
static __global__ void fused_router_f32_topk_r1(const void * __restrict__    W_ptr,
                                                const float * __restrict__   X,
                                                float *                      logits_out,
                                                float * __restrict__         cpy_dst,
                                                uint32_t *                   done_cnt,
                                                const int                    K,
                                                float *                      weights,
                                                int32_t *                    ids,
                                                const int                    ids_stride,
                                                const float * __restrict__   bias,
                                                const int                    n_expert_used,
                                                const float                  clamp_val,
                                                const float                  scale_val,
                                                const topk_moe_config        config,
                                                const int32_t * __restrict__ slot_map,
                                                int32_t * __restrict__       slots_out,
                                                const int32_t *              skip_flag) {
    const int tid = threadIdx.x;
    const int tok = blockIdx.y;
    X          += (size_t) tok * K;
    logits_out += (size_t) tok * n_experts;
    weights    += (size_t) tok * n_expert_used;
    ids        += (size_t) tok * ids_stride;
    if (slots_out != nullptr) { slots_out += (size_t) tok * n_expert_used; }
    done_cnt   += tok;
    if (cpy_dst != nullptr && tok > 0) { cpy_dst = nullptr; }

    if (skip_flag != nullptr && ggml_ldcg(skip_flag) != 0) {
        if (blockIdx.x == 0 && tid < n_expert_used) {
            ids[tid] = -1;
            if (slots_out != nullptr) { slots_out[tid] = -1; }
            weights[tid] = 0.0f;
        }
        return;
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int k4   = K >> 2;
    const float4 * x4 = (const float4 *) X;

    auto dot4 = [](const void * row_ptr, int j, const float4 & xv) -> float {
        if constexpr (is_bf16) {
            const uint2 wv = ((const uint2 *) row_ptr)[j];
            return __uint_as_float((wv.x & 0xFFFFu) << 16) * xv.x +
                   __uint_as_float(wv.x & 0xFFFF0000u)     * xv.y +
                   __uint_as_float((wv.y & 0xFFFFu) << 16) * xv.z +
                   __uint_as_float(wv.y & 0xFFFF0000u)     * xv.w;
        } else {
            const float4 wv = ((const float4 *) row_ptr)[j];
            return wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    };
    const size_t row_bytes = (size_t) K * (is_bf16 ? 2u : 4u);

    if constexpr (n_experts == 256) {
        // 64 blocks x 4 warps = 256 warps (1 row/warp, fills all 64 CUs on R9700 / 46 SMs on 4070)
        const int r0 = blockIdx.x * 4 + warp;
        const char * w0 = (const char *) W_ptr + (size_t) r0 * row_bytes;
        float s0 = 0.0f;
        for (int j = lane; j < k4; j += 32) {
            s0 += dot4(w0, j, x4[j]);
        }
        s0 = warp_reduce_sum<32>(s0);
        if (lane == 0) {
            logits_out[r0] = s0;
        }
    } else {
        // 64 blocks x 4 warps x 2 rows/warp = 512 rows
        const int r0 = blockIdx.x * 8 + warp * 2;
        const char * w0 = (const char *) W_ptr + (size_t) (r0 + 0) * row_bytes;
        const char * w1 = (const char *) W_ptr + (size_t) (r0 + 1) * row_bytes;
        float s0 = 0.0f, s1 = 0.0f;
        for (int j = lane; j < k4; j += 32) {
            const float4 xv = x4[j];
            s0 += dot4(w0, j, xv);
            s1 += dot4(w1, j, xv);
        }
        s0 = warp_reduce_sum<32>(s0);
        s1 = warp_reduce_sum<32>(s1);
        if (lane == 0) {
            logits_out[r0 + 0] = s0;
            logits_out[r0 + 1] = s1;
        }
    }
    __syncthreads();
    __threadfence();
    __shared__ bool s_is_last;
    if (tid == 0) {
        const uint32_t prev = atomicAdd(done_cnt, 1u);
        s_is_last = (prev == 63u);
        if (s_is_last) { atomicExch(done_cnt, 0u); }
    }
    __syncthreads();
    if (!s_is_last) { return; }
    __threadfence();

    if constexpr (n_experts == 256) {
        topk_moe_256_r1_body<has_bias>(logits_out, weights, ids, bias, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out, cpy_dst);
    } else {
        topk_moe_512_r1_body<has_bias>(logits_out, weights, ids, bias, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out, cpy_dst);
    }
}

// Fused Q8_0 router GEMV ([ne00, n_experts] x [ne00, n_rows]) + optional CPY + 4-warp topk_moe (dim3(64, n_rows) x 128 threads)
template <bool has_bias, int n_experts>
static __global__ void fused_router_q8_0_topk_r1(const block_q8_0 * __restrict__ W,
                                                 const block_q8_1 * __restrict__ X,
                                                 const int                       x_stride,
                                                 float *                         logits_out,
                                                 float * __restrict__            cpy_dst,
                                                 uint32_t *                      done_cnt,
                                                 const int                       n_blocks,
                                                 float *                         weights,
                                                 int32_t *                       ids,
                                                 const int                       ids_stride,
                                                 const float * __restrict__      bias,
                                                 const int                       n_expert_used,
                                                 const float                     clamp_val,
                                                 const float                     scale_val,
                                                 const topk_moe_config           config,
                                                 const int32_t * __restrict__    slot_map,
                                                 int32_t * __restrict__          slots_out,
                                                 const int32_t *                 skip_flag) {
    const int tid = threadIdx.x;
    const int tok = blockIdx.y;
    X          += (size_t) tok * x_stride;
    logits_out += (size_t) tok * n_experts;
    weights    += (size_t) tok * n_expert_used;
    ids        += (size_t) tok * ids_stride;
    if (slots_out != nullptr) { slots_out += (size_t) tok * n_expert_used; }
    done_cnt   += tok;
    if (cpy_dst != nullptr && tok > 0) { cpy_dst = nullptr; }

    if (skip_flag != nullptr && ggml_ldcg(skip_flag) != 0) {
        if (blockIdx.x == 0 && tid < n_expert_used) {
            ids[tid] = -1;
            if (slots_out != nullptr) { slots_out[tid] = -1; }
            weights[tid] = 0.0f;
        }
        return;
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if constexpr (n_experts == 256) {
        const int r0 = blockIdx.x * 4 + warp;
        const block_q8_0 * w0 = W + (size_t) r0 * n_blocks;
        float s0 = 0.0f;
        for (int b = lane; b < n_blocks; b += 32) {
            const block_q8_1 & xb = X[b];
            const float xd = __low2float(xb.ds);
            const int * xq = (const int *) xb.qs;
            const block_q8_0 & wb = w0[b];
            int acc = 0;
            acc = ggml_cuda_dp4a(get_int_b2(wb.qs, 0), xq[0], acc);
            acc = ggml_cuda_dp4a(get_int_b2(wb.qs, 1), xq[1], acc);
            acc = ggml_cuda_dp4a(get_int_b2(wb.qs, 2), xq[2], acc);
            acc = ggml_cuda_dp4a(get_int_b2(wb.qs, 3), xq[3], acc);
            acc = ggml_cuda_dp4a(get_int_b2(wb.qs, 4), xq[4], acc);
            acc = ggml_cuda_dp4a(get_int_b2(wb.qs, 5), xq[5], acc);
            acc = ggml_cuda_dp4a(get_int_b2(wb.qs, 6), xq[6], acc);
            acc = ggml_cuda_dp4a(get_int_b2(wb.qs, 7), xq[7], acc);
            s0 += __half2float(wb.d) * xd * (float) acc;
        }
        s0 = warp_reduce_sum<32>(s0);
        if (lane == 0) {
            logits_out[r0] = s0;
        }
    } else {
        const int r0 = blockIdx.x * 8 + warp * 2;
        const block_q8_0 * w0 = W + (size_t) (r0 + 0) * n_blocks;
        const block_q8_0 * w1 = W + (size_t) (r0 + 1) * n_blocks;
        float s0 = 0.0f, s1 = 0.0f;
        for (int b = lane; b < n_blocks; b += 32) {
            const block_q8_1 & xb = X[b];
            const float xd = __low2float(xb.ds);
            const int * xq = (const int *) xb.qs;
            int x0 = xq[0], x1 = xq[1], x2 = xq[2], x3 = xq[3];
            int x4 = xq[4], x5 = xq[5], x6 = xq[6], x7 = xq[7];

            auto dot_row = [&](const block_q8_0 & wb) -> float {
                int acc = 0;
                acc = ggml_cuda_dp4a(get_int_b2(wb.qs, 0), x0, acc);
                acc = ggml_cuda_dp4a(get_int_b2(wb.qs, 1), x1, acc);
                acc = ggml_cuda_dp4a(get_int_b2(wb.qs, 2), x2, acc);
                acc = ggml_cuda_dp4a(get_int_b2(wb.qs, 3), x3, acc);
                acc = ggml_cuda_dp4a(get_int_b2(wb.qs, 4), x4, acc);
                acc = ggml_cuda_dp4a(get_int_b2(wb.qs, 5), x5, acc);
                acc = ggml_cuda_dp4a(get_int_b2(wb.qs, 6), x6, acc);
                acc = ggml_cuda_dp4a(get_int_b2(wb.qs, 7), x7, acc);
                return __half2float(wb.d) * xd * (float) acc;
            };
            s0 += dot_row(w0[b]);
            s1 += dot_row(w1[b]);
        }
        s0 = warp_reduce_sum<32>(s0);
        s1 = warp_reduce_sum<32>(s1);
        if (lane == 0) {
            logits_out[r0 + 0] = s0;
            logits_out[r0 + 1] = s1;
        }
    }
    __syncthreads();
    __threadfence();
    __shared__ bool s_is_last;
    if (tid == 0) {
        const uint32_t prev = atomicAdd(done_cnt, 1u);
        s_is_last = (prev == 63u);
        if (s_is_last) { atomicExch(done_cnt, 0u); }
    }
    __syncthreads();
    if (!s_is_last) { return; }
    __threadfence();

    if constexpr (n_experts == 256) {
        topk_moe_256_r1_body<has_bias>(logits_out, weights, ids, bias, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out, cpy_dst);
    } else {
        topk_moe_512_r1_body<has_bias>(logits_out, weights, ids, bias, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out, cpy_dst);
    }
}

// Fused Q4_K router GEMV ([ne00, n_experts] x [ne00, n_rows]) + optional EMA CPY + 4-warp topk_moe (dim3(64, n_rows) x 128 threads)
template <bool has_bias, int n_experts>
static __global__ void fused_router_q4_k_topk_r1(const block_q4_K * __restrict__ W,
                                                 const block_q8_1 * __restrict__ X,
                                                 const int                       x_stride,
                                                 float *                         logits_out,
                                                 float * __restrict__            cpy_dst,
                                                 uint32_t *                      done_cnt,
                                                 const int                       n_blocks,
                                                 float *                         weights,
                                                 int32_t *                       ids,
                                                 const int                       ids_stride,
                                                 const float * __restrict__      bias,
                                                 const int                       n_expert_used,
                                                 const float                     clamp_val,
                                                 const float                     scale_val,
                                                 const topk_moe_config           config,
                                                 const int32_t * __restrict__    slot_map,
                                                 int32_t * __restrict__          slots_out,
                                                 const int32_t *                 skip_flag) {
    const int tid = threadIdx.x;
    const int tok = blockIdx.y;
    X          += (size_t) tok * x_stride;
    logits_out += (size_t) tok * n_experts;
    weights    += (size_t) tok * n_expert_used;
    ids        += (size_t) tok * ids_stride;
    if (slots_out != nullptr) { slots_out += (size_t) tok * n_expert_used; }
    done_cnt   += tok;
    if (cpy_dst != nullptr && tok > 0) { cpy_dst = nullptr; }

    if (skip_flag != nullptr && ggml_ldcg(skip_flag) != 0) {
        if (blockIdx.x == 0 && tid < n_expert_used) {
            ids[tid] = -1;
            if (slots_out != nullptr) { slots_out[tid] = -1; }
            weights[tid] = 0.0f;
        }
        return;
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_iters = n_blocks * (QI4_K / VDR_Q4_K_Q8_1_MMVQ);

    if constexpr (n_experts == 256) {
        const int r0 = blockIdx.x * 4 + warp;
        const block_q4_K * w0 = W + (size_t) r0 * n_blocks;
        float s0 = 0.0f;
        for (int it = lane; it < n_iters; it += 32) {
            const int kbx = it >> 4;
            const int iqs = (it & 15) * 2;
            const block_q8_1 * bq8_1 = X + kbx * (QK_K / QK8_1);
            const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
            const int q8_off = (iqs / 2) % 4;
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
            s0 += vec_dot_q4_K_q8_1_preloaded(w0, kbx, iqs, u, d8, m8);
        }
        s0 = warp_reduce_sum<32>(s0);
        if (lane == 0) {
            logits_out[r0] = s0;
        }
    } else {
        const int r0 = blockIdx.x * 8 + warp * 2;
        const block_q4_K * w0 = W + (size_t) (r0 + 0) * n_blocks;
        const block_q4_K * w1 = W + (size_t) (r0 + 1) * n_blocks;
        float s0 = 0.0f, s1 = 0.0f;
        for (int it = lane; it < n_iters; it += 32) {
            const int kbx = it >> 4;
            const int iqs = (it & 15) * 2;
            const block_q8_1 * bq8_1 = X + kbx * (QK_K / QK8_1);
            const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
            const int q8_off = (iqs / 2) % 4;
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
            s0 += vec_dot_q4_K_q8_1_preloaded(w0, kbx, iqs, u, d8, m8);
            s1 += vec_dot_q4_K_q8_1_preloaded(w1, kbx, iqs, u, d8, m8);
        }
        s0 = warp_reduce_sum<32>(s0);
        s1 = warp_reduce_sum<32>(s1);
        if (lane == 0) {
            logits_out[r0 + 0] = s0;
            logits_out[r0 + 1] = s1;
        }
    }
    __syncthreads();
    __threadfence();
    __shared__ bool s_is_last;
    if (tid == 0) {
        const uint32_t prev = atomicAdd(done_cnt, 1u);
        s_is_last = (prev == 63u);
        if (s_is_last) { atomicExch(done_cnt, 0u); }
    }
    __syncthreads();
    if (!s_is_last) { return; }
    __threadfence();

    if constexpr (n_experts == 256) {
        topk_moe_256_r1_body<has_bias>(logits_out, weights, ids, bias, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out, cpy_dst);
    } else {
        topk_moe_512_r1_body<has_bias>(logits_out, weights, ids, bias, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out, cpy_dst);
    }
}

template<bool has_bias>
static void launch_topk_moe_cuda(ggml_backend_cuda_context & ctx,
                                 const float *               logits,
                                 float *                     weights,
                                 int32_t *                   ids,
                                 float *                     bias,
                                 const int                   n_rows,
                                 const int                   n_expert,
                                 const int                   n_expert_used,
                                 const float                 clamp_val,
                                 const float                 scale_val,
                                 const topk_moe_config       config,
                                 const int32_t *             slot_map,
                                 int32_t *                   slots_out) {
    GGML_ASSERT(!(config.with_norm && config.delayed_softmax) &&
                "delayed softmax is not supported with weight normalization");
    const int    rows_per_block = TOPK_MOE_ROWS_PER_BLOCK;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    dim3         grid_dims((n_rows + rows_per_block - 1) / rows_per_block, 1, 1);
    dim3         block_dims(warp_size, rows_per_block, 1);
    cudaStream_t stream = ctx.stream();
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    switch (n_expert) {
        case 1:
            ggml_cuda_kernel_launch(topk_moe_cuda<1, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out);
            break;
        case 2:
            ggml_cuda_kernel_launch(topk_moe_cuda<2, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out);
            break;
        case 4:
            ggml_cuda_kernel_launch(topk_moe_cuda<4, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out);
            break;
        case 8:
            ggml_cuda_kernel_launch(topk_moe_cuda<8, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out);
            break;
        case 16:
            ggml_cuda_kernel_launch(topk_moe_cuda<16, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out);
            break;
        case 32:
            ggml_cuda_kernel_launch(topk_moe_cuda<32, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out);
            break;
        case 64:
            ggml_cuda_kernel_launch(topk_moe_cuda<64, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out);
            break;
        case 128:
            ggml_cuda_kernel_launch(topk_moe_cuda<128, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out);
            break;
        case 256:
            ggml_cuda_kernel_launch(topk_moe_cuda<256, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out);
            break;
        case 288: // StepFun 3.7
            ggml_cuda_kernel_launch(topk_moe_cuda<288, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out);
            break;
        case 384: // DeepSeek V4.1
            ggml_cuda_kernel_launch(topk_moe_cuda<384, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out);
            break;
        case 512:
            if (n_rows == 1 && warp_size == 32 && n_expert_used <= 32 &&
                config.n_groups <= 0 && !config.use_sigmoid && !config.use_sqrt_softplus && !config.delayed_softmax) {
                topk_moe_cuda_512_r1<has_bias><<<1, 128, 0, stream>>>(
                    logits, weights, ids, bias, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out);
            } else {
                ggml_cuda_kernel_launch(topk_moe_cuda<512, has_bias>, launch_params,
                    logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out);
            }
            break;
        case 576:
            ggml_cuda_kernel_launch(topk_moe_cuda<576, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, slot_map, slots_out);
            break;
        default:
            GGML_ASSERT(false && "fatal error");
    }
}

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             denom,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args,
                           const ggml_tensor *             slot_map,
                           ggml_tensor *                   slots_out) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    const int n_experts = logits->ne[0];
    const int n_rows    = logits->ne[1];

    const float *   logits_d    = (const float *) logits->data;
    float *         weights_d   = (float *) weights->data;
    int32_t *       ids_d       = (int32_t *) ids->data;
    float *         bias_d      = bias ? (float *) bias->data : nullptr;
    const int32_t * slot_map_d  = slot_map ? (const int32_t *) slot_map->data : nullptr;
    int32_t *       slots_out_d = slots_out ? (int32_t *) slots_out->data : nullptr;

    float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    const int n_expert_used = weights->ne[1];

    const bool with_norm = denom != nullptr;

    // the sum is clamped from below (CLAMP) or gets an additive bias (SCALE with scale 1)
    float clamp_val = -INFINITY;
    float norm_bias = 0.0f;
    if (denom && denom->op == GGML_OP_SCALE) {
        norm_bias = ggml_get_op_params_f32(denom, 1);
    } else if (denom) {
        clamp_val = ggml_get_op_params_f32(denom, 0);
    }

    static const int   dyn_k_min    = [] { const char * v = getenv("LLAMA_MOE_TOPK_MIN");      return v && *v ? atoi(v) : 0; }();
    static const float dyn_tau_rel  = [] { const char * v = getenv("LLAMA_MOE_TOPK_TAU_REL");  return v && *v ? (float) atof(v) : 0.0f; }();
    static const float dyn_tau_mass = [] { const char * v = getenv("LLAMA_MOE_TOPK_TAU_MASS"); return v && *v ? (float) atof(v) : 0.0f; }();
    static const float dyn_easy_w0   = [] { const char * v = getenv("LLAMA_MOE_TOPK_EASY_W0");      return v && *v ? (float) atof(v) : 0.0f; }();
    static const int   dyn_easy_min  = [] { const char * v = getenv("LLAMA_MOE_TOPK_EASY_MIN");     return v && *v ? std::max(1, atoi(v)) : 1; }();
    static const float missed_alpha  = [] { const char * v = getenv("LLAMA_MOE_TOPK_MISSED_ALPHA"); return v && *v ? (float) atof(v) : 0.0f; }();
    static const float dyn_tau_sub   = [] { const char * v = getenv("LLAMA_MOE_TOPK_TAU_SUB");      return v && *v ? (float) atof(v) : 0.0f; }();
    static const float dyn_tau_mass_rel = [] { const char * v = getenv("LLAMA_MOE_TOPK_TAU_MASS_REL"); return v && *v ? (float) atof(v) : 0.0f; }();
    static const float dyn_tau_skip     = [] { const char * v = getenv("LLAMA_MOE_TOPK_TAU_SKIP");     return v && *v ? (float) atof(v) : 0.0f; }();
    static const float dyn_tau_conf     = [] { const char * v = getenv("LLAMA_MOE_TOPK_TAU_CONF");     return v && *v ? (float) atof(v) : 0.0f; }();
    static const int   dyn_layer_lo = [] { const char * v = getenv("LLAMA_MOE_TOPK_LAYERS");   return v && *v ? atoi(v) : -1; }();
    static const int   dyn_layer_hi = [] {
        const char * v = getenv("LLAMA_MOE_TOPK_LAYERS");
        if (!v || !*v) { return -1; }
        const char * c = strchr(v, ',');
        return c ? atoi(c + 1) : atoi(v);
    }();
    bool layer_ok = true;
    if (dyn_layer_lo >= 0) {
        const char * dash = strrchr(logits->name, '-');
        const int il = dash ? atoi(dash + 1) : -1;
        layer_ok = (il >= dyn_layer_lo && il <= dyn_layer_hi);
    }
    const bool enable_dyn = layer_ok && (slots_out != nullptr) && (n_rows == 1) &&
                            ((dyn_k_min > 0 && (dyn_tau_rel > 0.0f || dyn_tau_mass > 0.0f)) ||
                             dyn_tau_mass_rel > 0.0f || dyn_tau_skip > 0.0f || dyn_tau_conf > 0.0f);

    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = with_norm;
    config.delayed_softmax   = args.delayed_softmax;
    config.n_groups          = args.n_groups;
    config.n_group_used      = args.n_group_used;
    config.norm_bias         = norm_bias;
    config.k_min             = enable_dyn ? dyn_k_min : 0;
    config.tau_rel           = enable_dyn ? dyn_tau_rel : 0.0f;
    config.tau_mass          = enable_dyn ? dyn_tau_mass : 0.0f;
    config.easy_w0           = enable_dyn ? dyn_easy_w0 : 0.0f;
    config.easy_k_min        = enable_dyn ? dyn_easy_min : 0;
    config.missed_mass_alpha = (layer_ok && slots_out != nullptr) ? missed_alpha : 0.0f;
    config.tau_sub           = (layer_ok && slots_out != nullptr) ? dyn_tau_sub : 0.0f;
    config.tau_mass_rel      = enable_dyn ? dyn_tau_mass_rel : 0.0f;
    config.tau_skip          = enable_dyn ? dyn_tau_skip : 0.0f;
    config.tau_conf          = enable_dyn ? dyn_tau_conf : 0.0f;

    if (bias) {
        launch_topk_moe_cuda<true>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config, slot_map_d, slots_out_d);
    } else {
        launch_topk_moe_cuda<false>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config, slot_map_d, slots_out_d);
    }
}

void ggml_cuda_op_router_q8_0_topk_moe(ggml_backend_cuda_context &     ctx,
                                       const ggml_tensor *             w_router,
                                       const ggml_tensor *             x_in,
                                       ggml_tensor *                   logits_out,
                                       ggml_tensor *                   cpy_dst,
                                       ggml_tensor *                   weights,
                                       ggml_tensor *                   ids,
                                       const ggml_tensor *             denom,
                                       const ggml_tensor *             scale,
                                       const ggml_tensor *             bias,
                                       const ggml_cuda_topk_moe_args & args,
                                       const ggml_tensor *             slot_map,
                                       ggml_tensor *                   slots_out) {
    cudaStream_t stream = ctx.stream();
    uint32_t * done_cnt = ctx.ensure_router_done_cnt(stream);
    GGML_ASSERT(done_cnt != nullptr);
    const int n_experts = (int) w_router->ne[1];
    GGML_ASSERT((n_experts == 256 || n_experts == 512) && logits_out->ne[0] == n_experts &&
                (w_router->type == GGML_TYPE_F32 || w_router->type == GGML_TYPE_BF16 || w_router->type == GGML_TYPE_Q8_0 || w_router->type == GGML_TYPE_Q4_K));

    const int n_rows = (int) x_in->ne[1];
    GGML_ASSERT(n_rows >= 1 && n_rows <= 8);
    const int ids_stride = (int) (ids->nb[1] / sizeof(int32_t));
    int x_q8_1_stride = 0;

    const block_q8_1 * x_q8_1 = nullptr;
    ggml_cuda_pool_alloc<char> x_q8_1_pool(ctx.pool());
    if (w_router->type != GGML_TYPE_F32 && w_router->type != GGML_TYPE_BF16) {
        const int64_t ne10_pad = GGML_PAD(x_in->ne[0], MATRIX_ROW_PADDING);
        x_q8_1_stride = (int) (ne10_pad / QK8_1);
        const size_t q8_bytes = (size_t) n_rows * (size_t) (ne10_pad / QK8_1) * sizeof(block_q8_1);
        for (int slot = 0; slot < ggml_backend_cuda_context::Q8_1_CACHE_SLOTS; ++slot) {
            const auto & c = ctx.q8_1_cache[ctx.curr_stream_no][slot];
            if (c.valid && c.buf != nullptr && c.buf_size >= q8_bytes &&
                c.src_data == x_in->data && c.src_type == x_in->type &&
                c.ne10 == x_in->ne[0] && c.ne11 == n_rows && c.ne12 == 1 && c.ne13 == 1 &&
                c.ne10_padded == ne10_pad) {
                x_q8_1 = (const block_q8_1 *) c.buf;
                ctx.q8_1_cache_mru[ctx.curr_stream_no] = slot;
                break;
            }
        }
        if (x_q8_1 == nullptr) {
            const int slot = ctx.pick_q8_1_cache_slot(x_in->data);
            void * dst_q8 = ctx.ensure_q8_1_cache_buf(q8_bytes, stream, slot);
            const int64_t ts = (int64_t) ggml_type_size(x_in->type);
            if (dst_q8 != nullptr) {
                quantize_row_q8_1_cuda(x_in->data, x_in->type, dst_q8,
                    x_in->ne[0], x_in->nb[1] / ts, x_in->nb[2] / ts, x_in->nb[3] / ts,
                    ne10_pad, n_rows, 1, 1, stream);
                auto & c = ctx.q8_1_cache[ctx.curr_stream_no][slot];
                c.src_data = x_in->data; c.src_nbytes = ggml_nbytes(x_in); c.src_type = x_in->type;
                c.ne10 = x_in->ne[0]; c.ne11 = n_rows; c.ne12 = 1; c.ne13 = 1;
                c.s11 = x_in->nb[1] / ts; c.s12 = x_in->nb[2] / ts; c.s13 = x_in->nb[3] / ts;
                c.ne10_padded = ne10_pad; c.flat_ne = (x_in->ne[0] == ne10_pad) ? (x_in->ne[0] * n_rows) : 0;
                c.valid = true; c.populated_in_op = false;
                ctx.q8_1_cache_mru[ctx.curr_stream_no] = slot;
                x_q8_1 = (const block_q8_1 *) dst_q8;
            } else {
                x_q8_1_pool.alloc(q8_bytes);
                quantize_row_q8_1_cuda(x_in->data, x_in->type, x_q8_1_pool.get(),
                    x_in->ne[0], x_in->nb[1] / ts, x_in->nb[2] / ts, x_in->nb[3] / ts,
                    ne10_pad, n_rows, 1, 1, stream);
                x_q8_1 = (const block_q8_1 *) x_q8_1_pool.get();
            }
        }
    }

    const int n_blocks      = (int) (w_router->ne[0] / ggml_blck_size(w_router->type));
    const int n_expert_used = (int) weights->ne[1];
    float clamp_val = -INFINITY;
    float norm_bias = 0.0f;
    float scale_val = 1.0f;
    const bool with_norm = args.norm;
    if (with_norm) {
        if (denom->op == GGML_OP_CLAMP) {
            clamp_val = ggml_get_op_params_f32(denom, 0);
        } else if (denom->op == GGML_OP_SCALE) {
            norm_bias = ggml_get_op_params_f32(denom, 1);
        }
    }
    if (args.scale) {
        scale_val = ggml_get_op_params_f32(scale, 0);
    }

    static const int   dyn_k_min        = [] { const char * v = getenv("LLAMA_MOE_TOPK_MIN");          return v && *v ? atoi(v) : 0; }();
    static const float dyn_tau_rel      = [] { const char * v = getenv("LLAMA_MOE_TOPK_TAU_REL");      return v && *v ? (float) atof(v) : 0.0f; }();
    static const float dyn_tau_mass     = [] { const char * v = getenv("LLAMA_MOE_TOPK_TAU_MASS");     return v && *v ? (float) atof(v) : 0.0f; }();
    static const float dyn_easy_w0      = [] { const char * v = getenv("LLAMA_MOE_TOPK_EASY_W0");      return v && *v ? (float) atof(v) : 0.0f; }();
    static const int   dyn_easy_min     = [] { const char * v = getenv("LLAMA_MOE_TOPK_EASY_MIN");     return v && *v ? std::max(1, atoi(v)) : 1; }();
    static const float missed_alpha     = [] { const char * v = getenv("LLAMA_MOE_TOPK_MISSED_ALPHA"); return v && *v ? (float) atof(v) : 0.0f; }();
    static const float dyn_tau_sub      = [] { const char * v = getenv("LLAMA_MOE_TOPK_TAU_SUB");      return v && *v ? (float) atof(v) : 0.0f; }();
    static const float dyn_tau_mass_rel = [] { const char * v = getenv("LLAMA_MOE_TOPK_TAU_MASS_REL"); return v && *v ? (float) atof(v) : 0.0f; }();
    static const float dyn_tau_skip     = [] { const char * v = getenv("LLAMA_MOE_TOPK_TAU_SKIP");     return v && *v ? (float) atof(v) : 0.0f; }();
    static const float dyn_tau_conf     = [] { const char * v = getenv("LLAMA_MOE_TOPK_TAU_CONF");     return v && *v ? (float) atof(v) : 0.0f; }();
    static const int   dyn_layer_lo     = [] { const char * v = getenv("LLAMA_MOE_TOPK_LAYERS");       return v && *v ? atoi(v) : -1; }();
    static const int   dyn_layer_hi     = [] {
        const char * v = getenv("LLAMA_MOE_TOPK_LAYERS");
        if (!v || !*v) { return -1; }
        const char * c = strchr(v, ',');
        return c ? atoi(c + 1) : atoi(v);
    }();
    bool layer_ok = true;
    if (dyn_layer_lo >= 0) {
        const char * dash = strrchr(logits_out->name, '-');
        const int il = dash ? atoi(dash + 1) : -1;
        layer_ok = (il >= dyn_layer_lo && il <= dyn_layer_hi);
    }
    const bool enable_dyn = layer_ok && (slots_out != nullptr) &&
                            ((dyn_k_min > 0 && (dyn_tau_rel > 0.0f || dyn_tau_mass > 0.0f)) ||
                             dyn_tau_mass_rel > 0.0f || dyn_tau_skip > 0.0f || dyn_tau_conf > 0.0f);

    topk_moe_config config = {};
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = with_norm;
    config.norm_bias    = norm_bias;
    config.k_min        = enable_dyn ? dyn_k_min : 0;
    config.tau_rel      = enable_dyn ? dyn_tau_rel : 0.0f;
    config.tau_mass     = enable_dyn ? dyn_tau_mass : 0.0f;
    config.easy_w0      = enable_dyn ? dyn_easy_w0 : 0.0f;
    config.easy_k_min        = enable_dyn ? dyn_easy_min : 0;
    config.missed_mass_alpha = (layer_ok && slots_out != nullptr) ? missed_alpha : 0.0f;
    config.tau_sub           = (layer_ok && slots_out != nullptr) ? dyn_tau_sub : 0.0f;
    config.tau_mass_rel      = enable_dyn ? dyn_tau_mass_rel : 0.0f;
    config.tau_skip     = enable_dyn ? dyn_tau_skip : 0.0f;
    config.tau_conf     = enable_dyn ? dyn_tau_conf : 0.0f;

    const float *   bias_d      = bias ? (const float *) bias->data : nullptr;
    const int32_t * slot_map_d  = slot_map ? (const int32_t *) slot_map->data : nullptr;
    int32_t *       slots_out_d = slots_out ? (int32_t *) slots_out->data : nullptr;
    float *         cpy_d       = cpy_dst ? (float *) cpy_dst->data : nullptr;

    int skip_mode = 0;
    float skip_tau = 0.0f;
    const int32_t * skip_flag = nullptr;
    if (n_rows == 1 && slots_out != nullptr && ggml_cuda_ffn_skip_layer_in_range(w_router->name, skip_mode, skip_tau) && skip_mode == 3) {
        skip_flag = ggml_cuda_get_ffn_skip_flag(ctx);
    }

    const dim3 grid(64, n_rows, 1);
    if (w_router->type == GGML_TYPE_F32 || w_router->type == GGML_TYPE_BF16) {
        const int K = (int) w_router->ne[0];
        auto launch_dense = [&](auto has_bias_t, auto n_exp_t, auto is_bf16_t) {
            fused_router_f32_topk_r1<decltype(has_bias_t)::value, decltype(n_exp_t)::value, decltype(is_bf16_t)::value><<<grid, 128, 0, stream>>>(
                w_router->data, (const float *) x_in->data, (float *) logits_out->data, cpy_d, done_cnt, K,
                (float *) weights->data, (int32_t *) ids->data, ids_stride, bias_d, n_expert_used, clamp_val, scale_val, config, slot_map_d, slots_out_d, skip_flag);
        };
        const int dmask = (bias ? 4 : 0) | (n_experts == 512 ? 2 : 0) | (w_router->type == GGML_TYPE_BF16 ? 1 : 0);
        switch (dmask) {
            case 0: launch_dense(std::false_type{}, std::integral_constant<int, 256>{}, std::false_type{}); break;
            case 1: launch_dense(std::false_type{}, std::integral_constant<int, 256>{}, std::true_type{});  break;
            case 2: launch_dense(std::false_type{}, std::integral_constant<int, 512>{}, std::false_type{}); break;
            case 3: launch_dense(std::false_type{}, std::integral_constant<int, 512>{}, std::true_type{});  break;
            case 4: launch_dense(std::true_type{},  std::integral_constant<int, 256>{}, std::false_type{}); break;
            case 5: launch_dense(std::true_type{},  std::integral_constant<int, 256>{}, std::true_type{});  break;
            case 6: launch_dense(std::true_type{},  std::integral_constant<int, 512>{}, std::false_type{}); break;
            case 7: launch_dense(std::true_type{},  std::integral_constant<int, 512>{}, std::true_type{});  break;
        }
    } else if (w_router->type == GGML_TYPE_Q4_K) {
        if (n_experts == 256) {
            if (bias) {
                fused_router_q4_k_topk_r1<true, 256><<<grid, 128, 0, stream>>>(
                    (const block_q4_K *) w_router->data, x_q8_1, x_q8_1_stride, (float *) logits_out->data, cpy_d, done_cnt, n_blocks,
                    (float *) weights->data, (int32_t *) ids->data, ids_stride, bias_d, n_expert_used, clamp_val, scale_val, config, slot_map_d, slots_out_d, skip_flag);
            } else {
                fused_router_q4_k_topk_r1<false, 256><<<grid, 128, 0, stream>>>(
                    (const block_q4_K *) w_router->data, x_q8_1, x_q8_1_stride, (float *) logits_out->data, cpy_d, done_cnt, n_blocks,
                    (float *) weights->data, (int32_t *) ids->data, ids_stride, bias_d, n_expert_used, clamp_val, scale_val, config, slot_map_d, slots_out_d, skip_flag);
            }
        } else {
            if (bias) {
                fused_router_q4_k_topk_r1<true, 512><<<grid, 128, 0, stream>>>(
                    (const block_q4_K *) w_router->data, x_q8_1, x_q8_1_stride, (float *) logits_out->data, cpy_d, done_cnt, n_blocks,
                    (float *) weights->data, (int32_t *) ids->data, ids_stride, bias_d, n_expert_used, clamp_val, scale_val, config, slot_map_d, slots_out_d, skip_flag);
            } else {
                fused_router_q4_k_topk_r1<false, 512><<<grid, 128, 0, stream>>>(
                    (const block_q4_K *) w_router->data, x_q8_1, x_q8_1_stride, (float *) logits_out->data, cpy_d, done_cnt, n_blocks,
                    (float *) weights->data, (int32_t *) ids->data, ids_stride, bias_d, n_expert_used, clamp_val, scale_val, config, slot_map_d, slots_out_d, skip_flag);
            }
        }
    } else if (n_experts == 256) {
        if (bias) {
            fused_router_q8_0_topk_r1<true, 256><<<grid, 128, 0, stream>>>(
                (const block_q8_0 *) w_router->data, x_q8_1, x_q8_1_stride, (float *) logits_out->data, cpy_d, done_cnt, n_blocks,
                (float *) weights->data, (int32_t *) ids->data, ids_stride, bias_d, n_expert_used, clamp_val, scale_val, config, slot_map_d, slots_out_d, skip_flag);
        } else {
            fused_router_q8_0_topk_r1<false, 256><<<grid, 128, 0, stream>>>(
                (const block_q8_0 *) w_router->data, x_q8_1, x_q8_1_stride, (float *) logits_out->data, cpy_d, done_cnt, n_blocks,
                (float *) weights->data, (int32_t *) ids->data, ids_stride, bias_d, n_expert_used, clamp_val, scale_val, config, slot_map_d, slots_out_d, skip_flag);
        }
    } else if (bias) {
        fused_router_q8_0_topk_r1<true, 512><<<grid, 128, 0, stream>>>(
            (const block_q8_0 *) w_router->data, x_q8_1, x_q8_1_stride, (float *) logits_out->data, cpy_d, done_cnt, n_blocks,
            (float *) weights->data, (int32_t *) ids->data, ids_stride, bias_d, n_expert_used, clamp_val, scale_val, config, slot_map_d, slots_out_d, skip_flag);
    } else {
        fused_router_q8_0_topk_r1<false, 512><<<grid, 128, 0, stream>>>(
            (const block_q8_0 *) w_router->data, x_q8_1, x_q8_1_stride, (float *) logits_out->data, cpy_d, done_cnt, n_blocks,
            (float *) weights->data, (int32_t *) ids->data, ids_stride, bias_d, n_expert_used, clamp_val, scale_val, config, slot_map_d, slots_out_d, skip_flag);
    }
}

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids) {
    // must match an instantiation of launch_topk_moe_cuda: a power of 2 up to 512,
    // or one of the non-power-of-2 expert counts of supported models
    const int n_expert = ids->nb[1] / ids->nb[0];
    if (((n_expert & (n_expert - 1)) != 0 || n_expert > 512) && n_expert != 288 && n_expert != 384 && n_expert != 576) {
        return false;
    }

    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(logits)) {
        return false;
    }

    // the fused kernel reads and writes F32 only
    if (weights->type != GGML_TYPE_F32 || logits->type != GGML_TYPE_F32) {
        return false;
    }

    if (gating_op->op == GGML_OP_SOFT_MAX) {
        const ggml_tensor * softmax  = gating_op;
        float               scale    = 1.0f;
        float               max_bias = 0.0f;

        memcpy(&scale, (const float *) softmax->op_params + 0, sizeof(float));
        memcpy(&max_bias, (const float *) softmax->op_params + 1, sizeof(float));

        if (!ggml_is_contiguous(softmax->src[0])) {
            return false;
        }

        if (scale != 1.0f || max_bias != 0.0f) {
            return false;
        }

        // don't fuse when masks or sinks are present
        if (softmax->src[1] || softmax->src[2]) {
            return false;
        }
    } else if (gating_op->op == GGML_OP_UNARY) {
        ggml_unary_op op = ggml_get_unary_op(gating_op);

        if (op != GGML_UNARY_OP_SIGMOID && op != GGML_UNARY_OP_SOFTPLUS) {
            return false;
        }
    }

    return true;
}
