#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * post_dst = nullptr);
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused SCALE -> SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);

// Dual-output fusion: [SCALE ->] [SIGMOID -> SCALE ->] DSV4_HC_POST -> [RESHAPE] -> RMS_NORM [-> MUL] (+ inline Q8_1)
void ggml_cuda_op_dsv4_hc_post_rms_norm(ggml_backend_cuda_context & ctx,
        ggml_tensor * post_dst,
        ggml_tensor * rms_norm_node,
        ggml_tensor * mul_node,
        const ggml_tensor * gate_scale_in,
        const ggml_tensor * gate_scale_out,
        bool flat_norm);

// 4-op fusion: MUL(x, s) -> ADD(_, b) -> UNARY(SIGMOID) -> SCALE(_, scale, bias)
void ggml_cuda_op_affine_sigmoid_scale(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mul_node,
        const ggml_tensor * add_node,
        ggml_tensor * scale_node);

// Fused DSV4_HC_PRE -> RMS_NORM -> MUL (+ inline Q8_1 cache on normalized output)
void ggml_cuda_op_dsv4_hc_pre_rms_norm_mul(ggml_backend_cuda_context & ctx,
        const ggml_tensor * pre_node,
        const ggml_tensor * rms_norm_node,
        ggml_tensor * mul_node);

// Fused dim-1 weighted softmax-pool: out[d,0,b] = sum_r softmax_r(scores[d,r,b]) * values[d,r,b]
void ggml_cuda_op_softmax_pool_dim1(ggml_backend_cuda_context & ctx,
        const ggml_tensor * values,
        const ggml_tensor * scores,
        ggml_tensor * dst);

// DeepSeek-V4 FFN Mega-Epilogue: moe_weighted_reduction + ADD(moe_out, shexp) + [gate] DSV4_HC_POST -> RESHAPE -> RMS_NORM [-> MUL] (+ inline Q8_1)
void ggml_cuda_op_dsv4_ffn_mega_epilogue(ggml_backend_cuda_context & ctx,
        const ggml_tensor * experts,
        const ggml_tensor * weights,
        const ggml_tensor * shexp,
        ggml_tensor * post_dst,
        ggml_tensor * rms_norm_node,
        ggml_tensor * mul_node,
        const ggml_tensor * gate_scale_in,
        const ggml_tensor * gate_scale_out);
