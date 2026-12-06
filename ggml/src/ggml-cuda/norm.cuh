#include "common.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

// Pre-add residual fusion: res = add_node->src[0] + add_node->src[1]; out = rms_norm(res, eps) * weight.
// Writes BOTH add_node->data (residual) and mul_node->data (normalized output).
void ggml_cuda_op_add_rms_norm_mul_fused(ggml_backend_cuda_context & ctx,
                                         ggml_tensor *               add_node,
                                         ggml_tensor *               norm_node,
                                         ggml_tensor *               mul_node);

// GDN alpha/beta gate fusion: gate = softplus(a + dt) * a_log; optional beta = sigmoid(b).
void ggml_cuda_op_gdn_alpha_gate_fused(ggml_backend_cuda_context & ctx,
                                       const ggml_tensor *         a_src,
                                       const ggml_tensor *         dt_src,
                                       const ggml_tensor *         alog_src,
                                       ggml_tensor *               dst,
                                       const ggml_tensor *         b_src = nullptr,
                                       ggml_tensor *               beta_dst = nullptr);

// Gated RMSNorm fusion: out = (rms_norm(x, eps) * w) * (silu|sigmoid)(gate).
void ggml_cuda_op_rms_norm_gated_fused(ggml_backend_cuda_context & ctx,
                                       ggml_tensor *               norm_node,
                                       const ggml_tensor *         w_src,
                                       const ggml_tensor *         gate_src,
                                       ggml_tensor *               dst,
                                       bool                        use_sigmoid = false);

// Broadcast scalar sigmoid-gate + optional add: dst = x * sigmoid(s[row]) [+ add_src].
void ggml_cuda_op_scalar_sigmoid_mul_add_fused(ggml_backend_cuda_context & ctx,
                                               const ggml_tensor *         x_src,
                                               const ggml_tensor *         s_src,
                                               const ggml_tensor *         add_src,
                                               ggml_tensor *               dst);

// Fused scalar dot-product + sigmoid-gate + mul [+ add]:
// dst[row, j] = x_src[row, j] * sigmoid(dot(w_src, x_in[row])) [+ add_src[row, j]].
void ggml_cuda_op_scalar_mm_sigmoid_mul_add_fused(ggml_backend_cuda_context & ctx,
                                                  const ggml_tensor *         w_src,
                                                  const ggml_tensor *         x_in,
                                                  const ggml_tensor *         x_src,
                                                  const ggml_tensor *         add_src,
                                                  ggml_tensor *               dst);

// Fused [moe_weighted_reduction +] scalar_mm_sigmoid_mul_add + residual ADD + RMS_NORM + MUL + Q8_1 cache write:
// res = (x_src * sigmoid(dot(w_gate, x_in)) + moe_or_add) + res_in; out = rms_norm(res, eps) * norm_w.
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
                                                           const ggml_tensor *         moe_experts = nullptr,
                                                           const ggml_tensor *         moe_scale   = nullptr,
                                                           const ggml_tensor *         moe_weights = nullptr);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);

// GPU-only token-level adaptive middle-layer FFN skip flag (zero CPU sync, 100% inside CUDA graph)
int32_t * ggml_cuda_get_ffn_skip_flag(ggml_backend_cuda_context & ctx);
bool      ggml_cuda_ffn_skip_layer_in_range(const char * name, int & out_mode, float & out_tau);
