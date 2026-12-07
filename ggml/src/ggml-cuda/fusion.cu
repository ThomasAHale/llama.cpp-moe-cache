#include "fusion.cuh"
#include "graph.cuh"
#include "binbcast.cuh"
#include "dsv4-hc.cuh"
#include "fp8.cuh"
#include "gated_delta_net.cuh"
#include "inkling2.cuh"
#include "mmq.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "moe-weighted-reduction.cuh"
#include "norm.cuh"
#include "quantize.cuh"
#include "rope.cuh"
#include "snake.cuh"
#include "softcap.cuh"
#include "ssm-conv.cuh"
#include "ssm-scan.cuh"
#include "topk-moe.cuh"
#include "unary.cuh"

#include <cstring>
#include <initializer_list>

// the weight scale forms that the fused gate/up/GLU kernels apply: per-tensor or per-expert, NVFP4 (mmvq/mmq) or F8 (mmvf)
static bool ggml_cuda_mm_weight_scale_fusable(const ggml_tensor * mm) {
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    return s && s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) &&
        ggml_nelements(s) == (mm->op == GGML_OP_MUL_MAT_ID ? mm->src[0]->ne[2] : 1) &&
        (mm->src[0]->type == GGML_TYPE_NVFP4 || mm->src[0]->type == GGML_TYPE_F8_E4M3);
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    if (ggml_get_src_scale(ffn_up, 0) || ggml_get_src_scale(ffn_gate, 0)) {
        if (!ggml_cuda_mm_weight_scale_fusable(ffn_up) || !ggml_cuda_mm_weight_scale_fusable(ffn_gate)) {
            return false;
        }
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_out   = has_bias ? ffn_up_bias   : ffn_up;
    const ggml_tensor * ffn_gate_out = has_bias ? ffn_gate_bias : ffn_gate;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
    // a MUL_MAT_ID with an F32 src1 keeps the MUL_MAT rule here, with a BF16 src1 it takes MMVF where
    // ggml_cuda_mul_mat_id does, since MMF can not read a BF16 src1
    const bool mul_mat_id_rule = is_mul_mat_id && src1->type == GGML_TYPE_BF16;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne11, mul_mat_id_rule);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], src1->type, cc, warp_size, ne11, mul_mat_id_rule)) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    // fusion is not universally faster on Pascal
    if (cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    // we support fusion for ncols_dst = 1..4
    if (tensor->op == GGML_OP_MUL_MAT && (dst->ne[1] < 1 || dst->ne[1] > 4)) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], tensor, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            ggml_get_src_scale(up, 0) || ggml_get_src_scale(shared_up, 0) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    const bool same_or_mixed = (weight->type == shared_weight->type && weight->nb[1] == shared_weight->nb[1]) ||
                               ((weight->type == GGML_TYPE_Q2_K || weight->type == GGML_TYPE_Q3_K) && shared_weight->type == GGML_TYPE_Q4_K) ||
                               ((weight->type == GGML_TYPE_Q2_K || weight->type == GGML_TYPE_Q3_K || weight->type == GGML_TYPE_Q4_K) &&
                                (shared_weight->type == GGML_TYPE_Q5_K || shared_weight->type == GGML_TYPE_Q6_K)) ||
                               ((weight->type == GGML_TYPE_Q2_K || weight->type == GGML_TYPE_Q3_K || weight->type == GGML_TYPE_Q4_K || weight->type == GGML_TYPE_Q6_K || weight->type == GGML_TYPE_MXFP4) &&
                                shared_weight->type == GGML_TYPE_Q8_0);
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            !same_or_mixed || shared_gate->src[0]->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) ||
            (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16)) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, up, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows,
                                                bool allow_q8_0 = false) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    const bool q8_0_ok = allow_q8_0 && WARP_SIZE == QK8_0 && set_rows->type == GGML_TYPE_Q8_0 &&
                         rope->type == GGML_TYPE_F32 && (rope->ne[0] % QK8_0 == 0) && rope->ne[0] <= 1024 &&
                         (set_rows->nb[1] % sizeof(block_q8_0) == 0);
    const bool q4_0_ok = allow_q8_0 && WARP_SIZE == QK4_0 && set_rows->type == GGML_TYPE_Q4_0 &&
                         rope->type == GGML_TYPE_F32 && (rope->ne[0] % QK4_0 == 0) && rope->ne[0] <= 1024 &&
                         (set_rows->nb[1] % sizeof(block_q4_0) == 0);
    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16 && !q8_0_ok && !q4_0_ok) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope,
                                                    const ggml_tensor * reshape = nullptr) {
    if (rms_norm->op != GGML_OP_RMS_NORM || (mul != nullptr && mul->op != GGML_OP_MUL) || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    const ggml_tensor * pre_rope = rms_norm;
    if (mul != nullptr) {
        if (mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
            return false;
        }
        // if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }
        if (!ggml_are_same_shape(rms_norm, mul)) {
            return false;
        }
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }
        pre_rope = mul;
    }

    if (reshape != nullptr) {
        if (reshape->op != GGML_OP_RESHAPE || reshape->src[0] != pre_rope ||
            reshape->ne[0] != pre_rope->ne[0] || !ggml_is_contiguous(rms_norm->src[0])) {
            return false;
        }
        // When reshaped, mul weight (if any) must only depend on ne[0] (1D norm weight)
        if (mul != nullptr) {
            const ggml_tensor * w = (mul->src[0] == rms_norm) ? mul->src[1] : mul->src[0];
            if (w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1) {
                return false;
            }
        }
        pre_rope = reshape;
    }

    if (rope->src[0] != pre_rope) {
        return false;
    }

    // rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0])) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs < 0 || n_offs % 2 != 0 || n_offs + n_dims > rope->src[0]->ne[0]) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    const bool dst_type_ok = (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16 || dst->type == GGML_TYPE_F16);
    if (dst->op != GGML_OP_VIEW || !dst_type_ok || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(dst->type) || dst->nb[1] != (size_t) ggml_row_size(dst->type, D)) {
        return 0;
    }

    fused_state_cpy.data        = dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / ggml_type_size(dst->type)) : 0;
    fused_state_cpy.state_type  = dst->type;

    // rs_replay: the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        int    j = node_idx + skip + 1;
        int    skip_in = skip;
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int i = 0;
        for (; i < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + i];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const ggml_tensor * s0 = n->src[0];
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) || d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float)) {
                break;
            }
            in_dst[i] = (float *) d->data;
            in_nb2[i] = d->nb[2] / sizeof(float);
            in_nb3[i] = d->nb[3] / sizeof(float);
            skip_in   = j - node_idx;
            ++i;
        }
        if (i == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_bias       = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the sum is clamped from below, or a SCALE with scale 1 adds a bias (DeepSeek-V4.1, Inkling 2)
        const ggml_tensor * denom = node_idx < n_nodes ? nodes[node_idx] : nullptr;
        const bool is_clamp = denom && denom->op == GGML_OP_CLAMP;
        const bool is_bias  = denom && denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
        if ((!is_clamp && !is_bias) || denom->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // one block reads all logits before it writes, so logits may alias the out nodes
    const ggml_tensor * logits_may_alias = nullptr;
    if (is_topk_moe && ggml_nrows(cgraph->nodes[node_idx]) <= TOPK_MOE_ROWS_PER_BLOCK) {
        logits_may_alias = cgraph->nodes[node_idx]->src[0];
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == logits_may_alias) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            (((const int32_t *) rope->op_params)[15] == 0 || (set_rows->type != GGML_TYPE_Q8_0 && set_rows->type != GGML_TYPE_Q4_0)) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows, /*allow_q8_0=*/ true)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rms_norm_rope_ops = { GGML_OP_RMS_NORM, GGML_OP_ROPE };
    if (is_equal(rms_norm_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        if (ggml_cuda_should_fuse_rms_norm_mul_rope(cgraph->nodes[node_idx], nullptr, cgraph->nodes[node_idx + 1])) {
            int out_nodes[] = { node_idx + 1 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_reshape_rope_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_ROPE };
    if (is_equal(rms_norm_mul_reshape_rope_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        if (ggml_cuda_should_fuse_rms_norm_mul_rope(cgraph->nodes[node_idx], cgraph->nodes[node_idx + 1], cgraph->nodes[node_idx + 3], cgraph->nodes[node_idx + 2])) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // scale_out*sigmoid(scale_in*post) or scale_out*sigmoid(post) as the hc_post weights (hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops  = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };
    std::initializer_list<enum ggml_op> hc_post_gate3_ops = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // scale_out*sigmoid(post) as the hc_post weights (qwen4exp hc_combine when inject was already scaled in hc_mix)
    if (is_equal(hc_post_gate3_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            sigmoid->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(sigmoid->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// fused op chains of the Inkling 2 graph (inkling2.cuh, ggml_cuda_op_l2_clip)

static bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

// a dimension of src broadcasts to dst if it is 1 or equal
static bool ggml_cuda_can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

// [MUL by a per-column weight] -> L2_NORM -> SCALE [-> MUL by a per-channel/sample factor]
static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !ggml_cuda_can_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) {
            ops[n++] = GGML_OP_MUL;
        }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) {
            ops[n++] = GGML_OP_MUL;
        }

        if (!ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }

        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            !ggml_is_contiguous(dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !ggml_cuda_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }

        // a block reads its row before it writes it, so dst may be x itself but must not overlap it otherwise
        const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
        if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || (w && ggml_cuda_tensors_overlap(w, dst)) ||
            (f && ggml_cuda_tensors_overlap(f, dst))) {
            continue;
        }

        ggml_cuda_op_l2_clip(*cuda_ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

// situ on the halves of a merged gate_up: SCALE -> TANH -> SCALE, SIGMOID, MUL, (up view) SCALE -> TANH -> SCALE, MUL
static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * gate = nd[0]->src[0];
    const ggml_tensor * up   = nd[5];

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[7]) != GGML_UNARY_OP_TANH ||
        nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[3]->src[0] != gate || !is_mul_of(nd[4], nd[2], nd[3]) ||
        nd[6]->src[0] != up || nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[7] || !is_mul_of(nd[9], nd[4], nd[8])) {
        return 0;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[9]) || !ggml_is_contiguous(nd[9])) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (nd[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }

    // the up view is a view of a node outside the group, it is not part of the subgraph check
    const int     idxs[]   = { i, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[3], ops[4], ops[6], ops[7], ops[8], ops[9] };
    const int     out       = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops_ext, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float s[4] = {
        ggml_get_op_params_f32(nd[0], 0), ggml_get_op_params_f32(nd[2], 0), ggml_get_op_params_f32(nd[6], 0), ggml_get_op_params_f32(nd[8], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(nd[0], 1), ggml_get_op_params_f32(nd[2], 1), ggml_get_op_params_f32(nd[6], 1), ggml_get_op_params_f32(nd[8], 1),
    };

    ggml_cuda_op_situ(*cuda_ctx, gate, up, s, b, nd[9]);
    return n - 1;
}

// depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX, TRANSPOSE -> CONT -> MUL_MAT
static int ggml_cuda_try_fuse_depth_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = node->op == GGML_OP_RMS_NORM;

    const int j = i + (has_norm ? 1 : 0);
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * cc = cgraph->nodes[j];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return 0;
    }

    const bool has_rep = cgraph->nodes[j + 1]->op == GGML_OP_REPEAT;

    ggml_op ops[8];
    int     n = 0;
    if (has_norm) {
        ops[n++] = GGML_OP_RMS_NORM;
    }
    ops[n++] = GGML_OP_CONCAT;
    if (has_rep) {
        ops[n++] = GGML_OP_REPEAT;
    }
    ops[n++] = GGML_OP_MUL_MAT;
    ops[n++] = GGML_OP_SOFT_MAX;
    ops[n++] = GGML_OP_TRANSPOSE;
    ops[n++] = GGML_OP_CONT;
    ops[n++] = GGML_OP_MUL_MAT;

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    const ggml_tensor * rep = has_rep ? cgraph->nodes[j + 1] : nullptr;
    const ggml_tensor * mm1 = cgraph->nodes[i + n - 5];
    const ggml_tensor * sm  = cgraph->nodes[i + n - 4];
    const ggml_tensor * tr  = cgraph->nodes[i + n - 3];
    const ggml_tensor * ct  = cgraph->nodes[i + n - 2];
    ggml_tensor *       mm2 = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];

    if (mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != mm1 || sm->src[1] || sm->src[2] ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || tr->src[0] != cc || ct->src[0] != tr || mm2->src[0] != sm || mm2->src[1] != ct) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ stack, cur, query, cc, mm1, sm, mm2 }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (cur->nb[0] != sizeof(float) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > GGML_CUDA_DEPTH_MIX_MAX_ROWS ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 || (!has_rep && T != 1) ||
        mm2->ne[0] != Q || mm2->ne[1] != ne || mm2->ne[2] != T || !ggml_is_contiguous(mm2)) {
        return 0;
    }

    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float eps = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query, ggml_get_op_params_f32(sm, 0), mm2);
    return n - 1;
}

// loop controller: CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur),
// MUL_MAT(gain) -> TANH -> MUL(msg) -> ADD
static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_RESHAPE || cc->src[1]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    const ggml_tensor * down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
        nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
        nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return 0;
    }

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    if (T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS || !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_are_same_shape(cur, msg) ||
        cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(down) || down->ne[0] != rank || down->ne[1] != T) {
        return 0;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, wd, wf, wg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return 0;
        }
    }
    if (wd->ne[0] != 2*ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return 0;
    }

    // the down product is written by the first kernel and read by the second, so the output must not overlap it
    const int outs[] = { i + 3, i + n - 1 };
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, outs, 2) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, outs, 2) ||
        ggml_cuda_tensors_overlap(dst, down)) {
        return 0;
    }

    ggml_cuda_op_loop_ctrl(*cuda_ctx, cur, msg, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, nd[3], dst);
    return n - 1;
}

// short conv: CONCAT(past, cur^T) -> the state store -> SSM_CONV -> RESHAPE -> [taps] -> ADD(cur) -> SCALE [-> ADD]
// each tap: VIEW(x) -> TRANSPOSE -> CONT -> RESHAPE, [RESHAPE(dyn)], VIEW(dyn) -> MUL -> RESHAPE -> ADD
static int ggml_cuda_try_fuse_short_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    // the subgraph nodes: 5 for the concat, state store and conv, 7 per tap, 3 for the adds and the scale
    constexpr int MAX_NODES = 8 + 7*GGML_CUDA_SHORT_CONV_MAX_K;

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 8 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > GGML_CUDA_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C*Ts*S) {
        return 0;
    }

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub = 0;
    auto    add_node = [&](int k) {
        idxs[n_sub] = k;
        ops[n_sub]  = cgraph->nodes[k]->op;
        n_sub++;
    };

    int k = i;
    add_node(k++);

    // the state store: the last K - 1 columns of x copied to the cell of each sequence (VIEW, VIEW, CPY), or with rollback
    // slots the windows that end at the last kw tokens set into slots kw - 1 .. 0 (VIEW, ARANGE, SCALE, CPY, VIEW, VIEW, SET_ROWS)
    const ggml_tensor * cell    = nullptr;
    int                 st_idx  = -1;
    int64_t             kw      = 1;
    int64_t             slot_s  = 0;
    int64_t             ch_s    = K1;
    int64_t             seq_s   = 0;
    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];

        const int64_t n_slots = ar->ne[0];
        kw = ord->ne[0];

        // the slot order {n_slots - 1, ..., 0}, its last kw entries
        if (win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY || ord->op != GGML_OP_VIEW ||
            sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS ||
            ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 2) != 1.0f || sb->src[0] != ar ||
            ggml_get_op_params_f32(sb, 0) != -1.0f || ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) ||
            cs->src[0] != sb || cs->type != GGML_TYPE_I32 || ord->view_src != cs ||
            ord->view_offs != (size_t) (n_slots - kw)*sizeof(int32_t) || kw < 1 || kw > n_slots || kw > Ts) {
            return 0;
        }
        // window w is x[Ts - (kw - 1) + w, +K - 1) of each channel
        if (win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != S ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] || win->nb[3] != cc->nb[2] ||
            win->view_offs != (size_t) (Ts - (kw - 1))*sizeof(float)) {
            return 0;
        }
        // SET_ROWS: src[0] the rows, src[1] the indices, src[2] the destination
        if (sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl || sl->type != GGML_TYPE_F32 || sl->nb[0] != sizeof(float) ||
            sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != S) {
            return 0;
        }
        // the slot order is a constant the kernel does not need; the cast is its own src[1], so its uses are checked here
        if (ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
            ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) || ggml_node_get_use_count(cgraph, k + 4) != 1) {
            return 0;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1]/sizeof(float);
        ch_s   = sl->nb[2]/sizeof(float);
        seq_s  = sl->nb[3]/sizeof(float);
        add_node(k);     // windows
        add_node(k + 6); // set_rows, the slots are a view of the state outside the group
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
            tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
            tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
            cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
            ggml_get_op_params_i32(cpy, 0) != 0) {
            return 0;
        }
        st_idx = k + 2;
        seq_s  = cell->nb[1]/sizeof(float);
        add_node(k);     // tail
        add_node(k + 2); // cpy, the cell is a view of the state outside the group
        k += 3;
    }
    const int cpy_idx = st_idx;

    if (k + 4 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts*S) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the input-dependent taps, one per lag
    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > cgraph->n_nodes) {
                return 0;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            const ggml_tensor * wr  = cgraph->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT || wr->op != GGML_OP_RESHAPE ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag)*sizeof(float) || win->ne[0] != Ts || win->ne[1] != C ||
                win->ne[2] != S || win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return 0;
            }
            for (int m = 0; m < 4; ++m) {
                add_node(k + m);
            }
            k += 4;

            if (lag == 0) {
                const ggml_tensor * d3 = cgraph->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts*S) {
                    return 0;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K*n_heads || n_heads < 1 || C % n_heads != 0) {
                    return 0;
                }
                k += 1; // a view of the taps input outside the group
            }

            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                tap->view_src != dyn || tap->view_offs != dyn->view_offs + (size_t) lag*sizeof(float) || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0]*K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C/n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return 0;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the residual add that follows the attention and FFN output convs
    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ADD &&
        (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            int     outs[] = { cpy_idx, k };
            add_node(k);
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    const int n      = k - i;
    const int outs[] = { cpy_idx, k - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return 0;
    }

    // the kernel reads past, cur, w, the taps and the residual and writes the state and dst. a thread reads the residual
    // and cur at a token right before it writes dst there, so dst may be either of them in place when one thread has
    // the whole sequence; any other overlap is rejected
    const bool cur_in_place = cur->data == dst->data;
    // one thread runs the whole sequence of a channel, so it reads all its inputs before it writes any output
    const bool one_run      = cur_in_place || Ts <= 8;
    // with the recurrent states read in place from the cache, past is the cell itself: a thread reads the K - 1 past
    // values of its channel into registers before it stores the new ones at the same addresses, so the exact alias is
    // safe when one thread has the whole sequence
    const bool past_is_cell = one_run && kw == 1 && past->data == cell->data &&
        past->nb[1] == (size_t) ch_s*sizeof(float) && past->nb[2] == (size_t) seq_s*sizeof(float);
    if ((cur_in_place && Ts > 64) || (!cur_in_place && ggml_cuda_tensors_overlap(cur, dst)) ||
        (resid && resid->data != dst->data && ggml_cuda_tensors_overlap(resid, dst)) ||
        ggml_cuda_tensors_overlap(cell, dst) || (resid && ggml_cuda_tensors_overlap(resid, cell))) {
        return 0;
    }
    for (const ggml_tensor * t : { cell, (const ggml_tensor *) dst }) {
        for (const ggml_tensor * src : { past, w, dyn }) {
            if (t == cell && src == past && past_is_cell) {
                continue;
            }
            if (src && ggml_cuda_tensors_overlap(t, src)) {
                return 0;
            }
        }
    }
    if (ggml_cuda_tensors_overlap(cell, cur)) {
        return 0;
    }

    ggml_cuda_short_conv_args args = {};
    args.past         = (const float *) past->data;
    args.past_s1      = past->nb[1]/sizeof(float);
    args.past_s2      = past->nb[2]/sizeof(float);
    args.cur          = (const float *) cur->data;
    args.w            = (const float *) w->data;
    args.dyn          = dyn ? (const float *) dyn->data : nullptr;
    args.dyn_s1       = dyn ? dyn->nb[1]/sizeof(float) : 0;
    args.n_heads      = n_heads;
    args.res          = resid ? (const float *) resid->data : nullptr;
    args.dst          = (float *) dst->data;
    args.state        = (float *) cell->data;
    args.state_slot_s = slot_s;
    args.state_ch_s   = ch_s;
    args.state_seq_s  = seq_s;
    args.kw           = kw;
    args.run          = one_run ? Ts : 1;
    args.C            = C;
    args.K            = K;
    args.Ts           = Ts;
    args.S            = S;
    args.scale        = ggml_get_op_params_f32(sc, 0);
    args.bias         = ggml_get_op_params_f32(sc, 1);

    ggml_cuda_op_short_conv(*cuda_ctx, args);
    return n - 1;
}

static int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_CONCAT:
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i)) {
                return n;
            }
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_MUL:
        case GGML_OP_L2_NORM:
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        case GGML_OP_SCALE:
            return ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
        default:
            return 0;
    }
}

// Horizontal multi-output sibling MUL_MAT matcher (ncols_dst = 1..4, same src1 & quant type)
static int ggml_cuda_match_multi_mmvq(const ggml_cgraph * cgraph, int i, bool check_runtime) {
    const ggml_tensor * n0 = cgraph->nodes[i];
    if (n0->op != GGML_OP_MUL_MAT || !n0->src[0] || !n0->src[1]) {
        return 0;
    }
    const ggml_tensor * s0 = n0->src[0];
    const ggml_tensor * s1 = n0->src[1];
    if (!ggml_is_quantized(s0->type) || s1->type != GGML_TYPE_F32 || n0->type != GGML_TYPE_F32 ||
        s0->ne[2] != 1 || s0->ne[3] != 1 || s1->ne[2] != 1 || s1->ne[3] != 1 ||
        n0->ne[2] != 1 || n0->ne[3] != 1 || (s0->ne[1] % 8) != 0 ||
        !ggml_is_contiguous(s0) || !ggml_is_contiguous(s1) || !ggml_is_contiguous(n0) ||
        ggml_get_src_scale(n0, 0) != nullptr || ggml_get_op_params_i32(n0, 1) != GGML_HINT_NONE) {
        return 0;
    }
    if (check_runtime) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (n0->ne[1] < 1 || n0->ne[1] > MMVQ_MAX_BATCH_SIZE || cc < GGML_CUDA_CC_VOLTA ||
            !ggml_cuda_should_use_mmvq(s0->type, cc, n0->ne[1]) ||
            ggml_backend_buffer_get_usage(s0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            return 0;
        }
    }

    int count = 1;
    for (; count < ggml_cuda_mm_fusion_args_device::GGML_CUDA_MM_MULTI_MAX && i + count < cgraph->n_nodes; ++count) {
        const ggml_tensor * mk = cgraph->nodes[i + count];
        if (mk->op != GGML_OP_MUL_MAT || !mk->src[0] || mk->src[1] != s1 ||
            (check_runtime && (mk->flags & GGML_TENSOR_FLAG_COMPUTE) == 0)) {
            break;
        }
        const ggml_tensor * w = mk->src[0];
        if (w->type != s0->type || w->ne[0] != s0->ne[0] || w->nb[1] != s0->nb[1] ||
            w->ne[2] != 1 || w->ne[3] != 1 || mk->ne[2] != 1 || mk->ne[3] != 1 ||
            mk->type != GGML_TYPE_F32 || (w->ne[1] % 8) != 0 ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(mk) ||
            ggml_get_src_scale(mk, 0) != nullptr || ggml_get_op_params_i32(mk, 1) != GGML_HINT_NONE) {
            break;
        }
        if (check_runtime) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (mk->ne[1] != n0->ne[1] || !ggml_cuda_should_use_mmvq(w->type, cc, mk->ne[1]) ||
                ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
                break;
            }
        }
        if (i + count + 1 < cgraph->n_nodes && cgraph->nodes[i + count + 1]->op == GGML_OP_GLU) {
            const ggml_tensor * glu = cgraph->nodes[i + count + 1];
            if (glu->src[0] == mk || glu->src[1] == mk) {
                break;
            }
        }
    }
    return count >= 2 ? count : 0;
}

// Fused CONCAT + state CPY + SSM_CONV(d_conv=4, n_t=1..4) [+ SILU]
static int ggml_cuda_try_fuse_ssm_conv_state(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (i + 4 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * cc   = cgraph->nodes[i + 0];
    const ggml_tensor * tail = cgraph->nodes[i + 1];
    ggml_tensor *       cell = cgraph->nodes[i + 2];
    const ggml_tensor * cpy  = cgraph->nodes[i + 3];
    ggml_tensor *       conv = cgraph->nodes[i + 4];
    if (cc->op != GGML_OP_CONCAT || tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW ||
        cpy->op != GGML_OP_CPY || conv->op != GGML_OP_SSM_CONV) {
        return 0;
    }
    const int64_t n_t = cc->ne[0] - 3;
    if (cc->type != GGML_TYPE_F32 || n_t < 1 || n_t > 8 || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || ggml_get_op_params_i32(cc, 0) != 0) {
        return 0;
    }
    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];
    const ggml_tensor * w    = conv->src[1];
    if (!past || !xin || !w || past->type != GGML_TYPE_F32 || xin->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
        past->ne[0] != 3 || past->ne[1] != cc->ne[1] || past->ne[2] != cc->ne[2] || past->ne[3] != 1 || past->nb[0] != sizeof(float) ||
        xin->ne[0] != n_t || xin->ne[1] != cc->ne[1] || xin->ne[2] != cc->ne[2] || xin->ne[3] != 1 ||
        (xin->nb[0] % sizeof(float)) != 0 || (xin->nb[1] % sizeof(float)) != 0 || (xin->nb[2] % sizeof(float)) != 0 ||
        w->ne[0] != 4 || w->ne[1] != cc->ne[1] || w->ne[2] != 1 || w->ne[3] != 1 || w->nb[0] != sizeof(float)) {
        return 0;
    }
    if (tail->view_src != cc || tail->view_offs != (size_t) n_t * sizeof(float) ||
        tail->ne[0] != 3 || tail->ne[1] != cc->ne[1] || tail->ne[2] != cc->ne[2] ||
        tail->nb[0] != sizeof(float) || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2]) {
        return 0;
    }
    if (cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) ||
        cell->ne[0] != 3 * cc->ne[1] || cell->ne[1] != cc->ne[2] || cell->ne[2] != 1 || cell->ne[3] != 1 ||
        ggml_node_get_use_count(cgraph, i + 2) != 1 || (cell->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    if (cpy->src[0] != tail || cpy->src[1] != cell || ggml_get_op_params_i32(cpy, 0) != 0) {
        return 0;
    }
    if (conv->src[0] != cc || conv->type != GGML_TYPE_F32 || !ggml_is_contiguous(conv) ||
        conv->ne[0] != cc->ne[1] || conv->ne[1] != n_t || conv->ne[2] != cc->ne[2] || conv->ne[3] != 1) {
        return 0;
    }

    bool has_silu = (i + 5 < cgraph->n_nodes &&
                     cgraph->nodes[i + 5]->op == GGML_OP_UNARY &&
                     ggml_get_unary_op(cgraph->nodes[i + 5]) == GGML_UNARY_OP_SILU &&
                     cgraph->nodes[i + 5]->src[0] == conv &&
                     cgraph->nodes[i + 5]->type == GGML_TYPE_F32 &&
                     ggml_is_contiguous(cgraph->nodes[i + 5]));

    auto check_sub = [&](bool with_silu) -> bool {
        const int idxs[5] = { i, i + 1, i + 3, i + 4, i + 5 };
        const ggml_op ops[5] = { GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY };
        const int outs[2] = { i + 3, with_silu ? i + 5 : i + 4 };
        return ggml_can_fuse_subgraph_ext(cgraph, idxs, with_silu ? 5 : 4, ops, outs, 2);
    };
    if (has_silu && !check_sub(true)) {
        has_silu = false;
    }
    if (!has_silu && !check_sub(false)) {
        return 0;
    }

    ggml_tensor * out = has_silu ? cgraph->nodes[i + 5] : conv;
    if (ggml_cuda_tensors_overlap(out, past) || ggml_cuda_tensors_overlap(out, xin) ||
        ggml_cuda_tensors_overlap(out, w)    || ggml_cuda_tensors_overlap(out, cell) ||
        ggml_cuda_tensors_overlap(cell, xin) || ggml_cuda_tensors_overlap(cell, w)) {
        return 0;
    }
    const bool cell_past_ok = !ggml_cuda_tensors_overlap(cell, past) ||
        (cell->data == past->data && past->nb[1] == 3 * sizeof(float) && past->nb[2] == cell->nb[1]);
    if (!cell_past_ok) {
        return 0;
    }

    ggml_cuda_op_ssm_conv_state_d4(*cuda_ctx, past, xin, w, cell, out, has_silu);
    return has_silu ? 5 : 4;
}

// Fused replay GET_ROWS(hist, win_cols) + CONCAT(dim=1) + VIEW(tail) + RESHAPE(hist_all) + VIEW(hist_dst) + CPY + TRANSPOSE + CONT + SSM_CONV(d_conv=4) [+ SILU]
static int ggml_cuda_try_fuse_ssm_conv_state_replay(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (i + 8 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * gr       = cgraph->nodes[i + 0];
    const ggml_tensor * cols     = cgraph->nodes[i + 1];
    const ggml_tensor * tail     = cgraph->nodes[i + 2];
    const ggml_tensor * hist_all = cgraph->nodes[i + 3];
    ggml_tensor *       hist_dst = cgraph->nodes[i + 4];
    const ggml_tensor * cpy      = cgraph->nodes[i + 5];
    const ggml_tensor * tr       = cgraph->nodes[i + 6];
    const ggml_tensor * cont     = cgraph->nodes[i + 7];
    ggml_tensor *       conv     = cgraph->nodes[i + 8];
    if (gr->op != GGML_OP_GET_ROWS || cols->op != GGML_OP_CONCAT || tail->op != GGML_OP_VIEW ||
        hist_all->op != GGML_OP_RESHAPE || hist_dst->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
        tr->op != GGML_OP_TRANSPOSE || cont->op != GGML_OP_CONT || conv->op != GGML_OP_SSM_CONV) {
        return 0;
    }
    if (ggml_get_op_params_i32(cols, 0) != 1 || cols->type != GGML_TYPE_F32 || cols->ne[3] != 1 || !ggml_is_contiguous(cols)) {
        return 0;
    }
    const ggml_tensor * hist     = gr->src[0];
    const ggml_tensor * win_cols = gr->src[1];
    const ggml_tensor * xin      = cols->src[1];
    const ggml_tensor * w        = conv->src[1];
    if (!hist || !win_cols || !xin || !w || cols->src[0] != gr) {
        return 0;
    }
    const int64_t C     = cols->ne[0];
    const int64_t n_t   = xin->ne[1];
    const int64_t S     = cols->ne[2];
    const int64_t n_dst = hist_dst->ne[1];
    if (hist->type != GGML_TYPE_F32 || win_cols->type != GGML_TYPE_I32 || xin->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
        gr->ne[0] != C || gr->ne[1] != 3 || gr->ne[2] != S || gr->ne[3] != 1 ||
        win_cols->ne[0] != 3 || win_cols->ne[1] != S || win_cols->ne[2] != 1 || win_cols->ne[3] != 1 || win_cols->nb[0] != sizeof(int32_t) ||
        hist->ne[0] != C || hist->ne[2] != S || hist->ne[3] != 1 || hist->nb[0] != sizeof(float) ||
        xin->ne[0] != C || n_t < 1 || n_t > 16 || xin->ne[2] != S || xin->ne[3] != 1 || xin->nb[0] != sizeof(float) ||
        w->ne[0] != 4 || w->ne[1] != C || w->ne[2] != 1 || w->ne[3] != 1 || w->nb[0] != sizeof(float)) {
        return 0;
    }
    if (n_dst != 3 && n_dst != 3 + n_t) {
        return 0;
    }
    const int shift = (int) (3 + n_t - n_dst);
    if (tail->view_src != cols || tail->view_offs != (size_t) shift * cols->nb[1] ||
        tail->ne[0] != C || tail->ne[1] != n_dst || tail->ne[2] != S || tail->ne[3] != 1 ||
        hist_dst->type != GGML_TYPE_F32 || hist_dst->nb[0] != sizeof(float) ||
        hist_dst->ne[0] != C || hist_dst->ne[2] != S || hist_dst->ne[3] != 1 ||
        cpy->src[0] != tail || cpy->src[1] != hist_dst || ggml_get_op_params_i32(cpy, 0) != 0 ||
        tr->src[0] != cols || cont->src[0] != tr || conv->src[0] != cont ||
        conv->type != GGML_TYPE_F32 || !ggml_is_contiguous(conv) ||
        conv->ne[0] != C || conv->ne[1] != n_t || conv->ne[2] != S || conv->ne[3] != 1) {
        return 0;
    }
    if (ggml_node_get_use_count(cgraph, i + 3) != 1 || (hist_all->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_node_get_use_count(cgraph, i + 4) != 1 || (hist_dst->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    bool has_silu = (i + 9 < cgraph->n_nodes &&
                     cgraph->nodes[i + 9]->op == GGML_OP_UNARY &&
                     ggml_get_unary_op(cgraph->nodes[i + 9]) == GGML_UNARY_OP_SILU &&
                     cgraph->nodes[i + 9]->src[0] == conv &&
                     cgraph->nodes[i + 9]->type == GGML_TYPE_F32 &&
                     ggml_is_contiguous(cgraph->nodes[i + 9]));

    auto check_sub = [&](bool with_silu) -> bool {
        const int idxs[8] = { i, i + 1, i + 2, i + 5, i + 6, i + 7, i + 8, i + 9 };
        const ggml_op ops[8] = { GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_CPY,
                                 GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY };
        const int outs[2] = { i + 5, with_silu ? i + 9 : i + 8 };
        return ggml_can_fuse_subgraph_ext(cgraph, idxs, with_silu ? 8 : 7, ops, outs, 2);
    };
    if (has_silu && !check_sub(true)) {
        has_silu = false;
    }
    if (!has_silu && !check_sub(false)) {
        return 0;
    }

    ggml_tensor * out = has_silu ? cgraph->nodes[i + 9] : conv;
    if (ggml_cuda_tensors_overlap(out, hist) || ggml_cuda_tensors_overlap(out, win_cols) ||
        ggml_cuda_tensors_overlap(out, xin)  || ggml_cuda_tensors_overlap(out, w) ||
        ggml_cuda_tensors_overlap(out, hist_dst) || ggml_cuda_tensors_overlap(hist_dst, win_cols) ||
        ggml_cuda_tensors_overlap(hist_dst, xin) || ggml_cuda_tensors_overlap(hist_dst, w)) {
        return 0;
    }
    const bool hist_alias_ok = !ggml_cuda_tensors_overlap(hist_dst, hist) ||
        (hist_dst->data == hist->data && hist_dst->nb[1] == hist->nb[1] && hist_dst->nb[2] == hist->nb[2]);
    if (!hist_alias_ok) {
        return 0;
    }

    ggml_cuda_op_ssm_conv_state_replay_d4(*cuda_ctx, hist, win_cols, xin, w, hist_dst, out, shift, has_silu);
    return has_silu ? 9 : 8;
}

struct ggml_cuda_dsv4_hc_post_norm_match {
    int post_idx  = -1;
    int norm_idx  = -1;
    int mul_idx   = -1;
    int last_idx  = -1;
    int gate_in   = -1;
    int gate_out  = -1;
    bool flat_norm = false;
};

static bool ggml_cuda_match_dsv4_hc_post_rms_norm(
        const ggml_cgraph * cgraph, int i, bool check_runtime,
        ggml_cuda_dsv4_hc_post_norm_match & m) {
    m = {};
    if (i < 0 || i + 1 >= cgraph->n_nodes) {
        return false;
    }

    int post_idx = -1;
    int gate_in  = -1;
    int gate_out = -1;
    if (cgraph->nodes[i]->op == GGML_OP_DSV4_HC_POST) {
        post_idx = i;
    } else if (i + 3 < cgraph->n_nodes &&
               cgraph->nodes[i]->op == GGML_OP_SCALE &&
               cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
               cgraph->nodes[i + 2]->op == GGML_OP_SCALE &&
               cgraph->nodes[i + 3]->op == GGML_OP_DSV4_HC_POST) {
        const ggml_tensor * s_in  = cgraph->nodes[i];
        const ggml_tensor * sig   = cgraph->nodes[i + 1];
        const ggml_tensor * s_out = cgraph->nodes[i + 2];
        const ggml_tensor * post  = cgraph->nodes[i + 3];
        if (sig->src[0] == s_in && s_out->src[0] == sig && post->src[2] == s_out &&
            ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(s_in, 1) == 0.0f && ggml_get_op_params_f32(s_out, 1) == 0.0f &&
            s_in->src[0]->type == GGML_TYPE_F32 && s_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(s_in->src[0], s_out)) {
            post_idx = i + 3;
            gate_in  = i;
            gate_out = i + 2;
        }
    } else if (i + 2 < cgraph->n_nodes &&
               cgraph->nodes[i]->op == GGML_OP_UNARY &&
               cgraph->nodes[i + 1]->op == GGML_OP_SCALE &&
               cgraph->nodes[i + 2]->op == GGML_OP_DSV4_HC_POST) {
        const ggml_tensor * sig   = cgraph->nodes[i];
        const ggml_tensor * s_out = cgraph->nodes[i + 1];
        const ggml_tensor * post  = cgraph->nodes[i + 2];
        if (s_out->src[0] == sig && post->src[2] == s_out &&
            ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(s_out, 1) == 0.0f &&
            sig->src[0]->type == GGML_TYPE_F32 && s_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(sig->src[0], s_out)) {
            post_idx = i + 2;
            gate_in  = i;
            gate_out = i + 1;
        }
    }
    if (post_idx < 0 || post_idx + 1 >= cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * post_dst = cgraph->nodes[post_idx];
    if (post_dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(post_dst) ||
        post_dst->src[0]->type != GGML_TYPE_F32 || post_dst->src[1]->type != GGML_TYPE_F32 ||
        (post_dst->src[3] != nullptr && post_dst->src[3]->type != GGML_TYPE_F32)) {
        return false;
    }

    int norm_idx = -1;
    bool flat_norm = false;
    if (cgraph->nodes[post_idx + 1]->op == GGML_OP_RMS_NORM &&
        cgraph->nodes[post_idx + 1]->src[0] == post_dst) {
        norm_idx = post_idx + 1;
        flat_norm = false;
    } else if (post_idx + 2 < cgraph->n_nodes &&
               cgraph->nodes[post_idx + 1]->op == GGML_OP_RESHAPE &&
               cgraph->nodes[post_idx + 2]->op == GGML_OP_RMS_NORM &&
               cgraph->nodes[post_idx + 1]->src[0] == post_dst &&
               cgraph->nodes[post_idx + 2]->src[0] == cgraph->nodes[post_idx + 1]) {
        const ggml_tensor * rsh = cgraph->nodes[post_idx + 1];
        const int64_t hc_dim = post_dst->ne[0] * post_dst->ne[1];
        if (rsh->ne[0] == hc_dim && rsh->ne[1] == post_dst->ne[2] && rsh->ne[2] == 1 && rsh->ne[3] == 1) {
            norm_idx = post_idx + 2;
            flat_norm = true;
        }
    }
    if (norm_idx < 0) {
        return false;
    }

    const ggml_tensor * norm_node = cgraph->nodes[norm_idx];
    if (norm_node->type != GGML_TYPE_F32 || !ggml_is_contiguous(norm_node)) {
        return false;
    }

    int mul_idx = -1;
    int last_idx = norm_idx;
    if (norm_idx + 1 < cgraph->n_nodes && cgraph->nodes[norm_idx + 1]->op == GGML_OP_MUL) {
        const ggml_tensor * mul = cgraph->nodes[norm_idx + 1];
        const ggml_tensor * w   = (mul->src[0] == norm_node) ? mul->src[1] :
                                  (mul->src[1] == norm_node) ? mul->src[0] : nullptr;
        if (w != nullptr && mul->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(mul) && w->nb[0] == sizeof(float) &&
            ggml_are_same_shape(mul, norm_node)) {
            mul_idx  = norm_idx + 1;
            last_idx = mul_idx;
        }
    }

    const int n_ops = last_idx - i + 1;
    ggml_op ops[8];
    for (int k = 0; k < n_ops; ++k) {
        ops[k] = cgraph->nodes[i + k]->op;
    }
    const int outputs[2] = { post_idx, last_idx };
    if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, outputs, 2)) {
        return false;
    }
    if (check_runtime && !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, outputs, 2)) {
        return false;
    }

    m.post_idx  = post_idx;
    m.norm_idx  = norm_idx;
    m.mul_idx   = mul_idx;
    m.last_idx  = last_idx;
    m.gate_in   = gate_in;
    m.gate_out  = gate_out;
    m.flat_norm = flat_norm;
    return true;
}

static int ggml_cuda_match_affine_sigmoid_scale(const ggml_cgraph * cgraph, int i, bool check_runtime) {
    if (i < 0 || i + 3 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_MUL) {
        return 0;
    }
    const bool has_view = (i + 4 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_VIEW);
    const int n_ops   = has_view ? 5 : 4;
    const int add_idx = has_view ? i + 2 : i + 1;
    const int sig_idx = add_idx + 1;
    const int sc_idx  = add_idx + 2;
    const ggml_op ops4[4] = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE };
    const ggml_op ops5[5] = { GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE };
    if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, has_view ? ops5 : ops4, &sc_idx, 1)) {
        return 0;
    }
    const ggml_tensor * mul_node   = cgraph->nodes[i];
    const ggml_tensor * add_node   = cgraph->nodes[add_idx];
    const ggml_tensor * sig_node   = cgraph->nodes[sig_idx];
    const ggml_tensor * scale_node = cgraph->nodes[sc_idx];
    if (ggml_get_unary_op(sig_node) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    if ((add_node->src[0] != mul_node && add_node->src[1] != mul_node) ||
        sig_node->src[0] != add_node || scale_node->src[0] != sig_node) {
        return 0;
    }
    const ggml_tensor * x = mul_node->src[0];
    const ggml_tensor * s = mul_node->src[1];
    const ggml_tensor * b = (add_node->src[0] == mul_node) ? add_node->src[1] : add_node->src[0];
    if (!x || !s || !b ||
        x->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        mul_node->type != GGML_TYPE_F32 || add_node->type != GGML_TYPE_F32 ||
        sig_node->type != GGML_TYPE_F32 || scale_node->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(x, mul_node) || !ggml_are_same_shape(mul_node, scale_node)) {
        return 0;
    }
    if (check_runtime && !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, &sc_idx, 1)) {
        return 0;
    }
    return n_ops;
}

static bool ggml_cuda_match_softmax_pool_dim1(
        const ggml_cgraph * cgraph, int i, bool check_runtime,
        const ggml_tensor *& out_values, const ggml_tensor *& out_scores) {
    out_values = nullptr;
    out_scores = nullptr;
    if (i < 0 || i + 8 >= cgraph->n_nodes) {
        return false;
    }
    if (cgraph->nodes[i + 0]->op != GGML_OP_PERMUTE || cgraph->nodes[i + 2]->op != GGML_OP_PERMUTE) {
        return false;
    }
    if (ggml_node_get_use_count(cgraph, i + 0) != 1 || ggml_node_get_use_count(cgraph, i + 2) != 1 ||
        (cgraph->nodes[i + 0]->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        (cgraph->nodes[i + 2]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const int ext_idxs[7] = { i + 1, i + 3, i + 4, i + 5, i + 6, i + 7, i + 8 };
    static constexpr ggml_op ext_ops[7] = {
        GGML_OP_CONT, GGML_OP_CONT, GGML_OP_SOFT_MAX, GGML_OP_MUL, GGML_OP_SUM_ROWS, GGML_OP_PERMUTE, GGML_OP_CONT
    };
    const int out_idx = i + 8;
    if (!ggml_can_fuse_subgraph_ext(cgraph, ext_idxs, 7, ext_ops, &out_idx, 1)) {
        return false;
    }
    const ggml_tensor * p0  = cgraph->nodes[i + 0];
    const ggml_tensor * c0  = cgraph->nodes[i + 1];
    const ggml_tensor * p1  = cgraph->nodes[i + 2];
    const ggml_tensor * c1  = cgraph->nodes[i + 3];
    const ggml_tensor * sm  = cgraph->nodes[i + 4];
    const ggml_tensor * mul = cgraph->nodes[i + 5];
    const ggml_tensor * sr  = cgraph->nodes[i + 6];
    const ggml_tensor * p2  = cgraph->nodes[i + 7];
    const ggml_tensor * dst = cgraph->nodes[i + 8];
    if (c0->src[0] != p0 || c1->src[0] != p1 || sr->src[0] != mul || p2->src[0] != sr || dst->src[0] != p2) {
        return false;
    }
    const ggml_tensor * val_c = nullptr;
    const ggml_tensor * scr_c = nullptr;
    if (sm->src[0] == c1 && ((mul->src[0] == c0 && mul->src[1] == sm) || (mul->src[0] == sm && mul->src[1] == c0))) {
        val_c = p0->src[0];
        scr_c = p1->src[0];
    } else if (sm->src[0] == c0 && ((mul->src[0] == c1 && mul->src[1] == sm) || (mul->src[0] == sm && mul->src[1] == c1))) {
        val_c = p1->src[0];
        scr_c = p0->src[0];
    } else {
        return false;
    }
    if (!val_c || !scr_c || sm->src[1] != nullptr || sm->src[2] != nullptr) {
        return false;
    }
    float sm_scale = 0.0f, sm_max_bias = 0.0f;
    memcpy(&sm_scale,    (const float *) sm->op_params + 0, sizeof(float));
    memcpy(&sm_max_bias, (const float *) sm->op_params + 1, sizeof(float));
    if (sm_scale != 1.0f || sm_max_bias != 0.0f) {
        return false;
    }
    if (val_c->type != GGML_TYPE_F32 || scr_c->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(val_c) || !ggml_is_contiguous(scr_c) || !ggml_is_contiguous(dst) ||
        !ggml_are_same_shape(val_c, scr_c) || val_c->ne[3] != 1) {
        return false;
    }
    // Verify permute swaps dim 0 and dim 1 (D, R, B -> R, D, B -> 1, D, B -> D, 1, B)
    if (p0->ne[0] != val_c->ne[1] || p0->ne[1] != val_c->ne[0] || p0->ne[2] != val_c->ne[2] ||
        p1->ne[0] != val_c->ne[1] || p1->ne[1] != val_c->ne[0] || p1->ne[2] != val_c->ne[2] ||
        p0->nb[0] != val_c->nb[1] || p0->nb[1] != val_c->nb[0] ||
        p1->nb[0] != scr_c->nb[1] || p1->nb[1] != scr_c->nb[0] ||
        dst->ne[0] != val_c->ne[0] || dst->ne[1] != 1 || dst->ne[2] != val_c->ne[2] || dst->ne[3] != 1) {
        return false;
    }
    if (check_runtime && !ggml_cuda_check_fusion_memory_ranges(cgraph, i, 9, &out_idx, 1)) {
        return false;
    }
    out_values = val_c;
    out_scores = scr_c;
    return true;
}

struct ggml_cuda_softmax_pool_indexed_match {
    const ggml_tensor * v_base = nullptr;
    const ggml_tensor * v_cur  = nullptr;
    const ggml_tensor * s_base = nullptr;
    const ggml_tensor * s_cur  = nullptr;
    const ggml_tensor * idxs   = nullptr;
    ggml_tensor *       dst    = nullptr;
    int64_t D = 0, R_half = 0, B = 0;
    float   pad_v = 0.0f, pad_s = 0.0f;
    bool    split_overlap = false;
    int     node_count    = 0;
};

static bool ggml_cuda_check_closed_subgraph_single_out(const ggml_cgraph * cgraph, int start, int len, bool check_runtime) {
    for (int k = start; k < start + len - 1; ++k) {
        const ggml_tensor * nk = cgraph->nodes[k];
        if (nk->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        if (check_runtime && !(nk->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return false;
        }
        int int_uses = 0;
        for (int m = k + 1; m < start + len; ++m) {
            const ggml_tensor * nm = cgraph->nodes[m];
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (nm->src[s] == nk) {
                    ++int_uses;
                }
            }
        }
        if (ggml_node_get_use_count(cgraph, k) != int_uses) {
            return false;
        }
    }
    if (check_runtime && !(cgraph->nodes[start + len - 1]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return false;
    }
    return true;
}

static bool ggml_cuda_match_softmax_pool_dim1_indexed(
        const ggml_cgraph * cgraph, int i, bool check_runtime,
        ggml_cuda_softmax_pool_indexed_match & m) {
    m = {};
    if (i < 0 || i + 14 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_CONCAT) {
        return false;
    }
    // Check Form B (35 nodes: padded overlap split-gather) first, then Form A (15 nodes: direct gather)
    const bool try_b = (i + 34 < cgraph->n_nodes &&
        cgraph->nodes[i + 1]->op == GGML_OP_VIEW && cgraph->nodes[i + 2]->op == GGML_OP_FILL);
    const int blen = try_b ? 15 : 5;
    const int len  = 2 * blen + 5;
    if (i + len > cgraph->n_nodes) {
        return false;
    }

    auto parse_branch = [&](int b, const ggml_tensor *& base, const ggml_tensor *& cur,
            const ggml_tensor *& idxs, const ggml_tensor *& out_cont,
            int64_t & D, int64_t & R_half, int64_t & B, float & pad) -> bool {
        const ggml_tensor * cat0 = cgraph->nodes[b + 0];
        if (cat0->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cat0, 0) != 1) {
            return false;
        }
        base = cat0->src[0];
        cur  = cat0->src[1];
        if (!base || !cur || base->type != GGML_TYPE_F32 || cur->type != GGML_TYPE_F32 ||
            base->ne[0] != cur->ne[0] || base->ne[2] != 1 || base->ne[3] != 1 ||
            cur->ne[2] != 1 || cur->ne[3] != 1 ||
            base->nb[0] != sizeof(float) || cur->nb[0] != sizeof(float)) {
            return false;
        }
        if (!try_b) {
            const ggml_tensor * gr   = cgraph->nodes[b + 1];
            const ggml_tensor * resh = cgraph->nodes[b + 2];
            const ggml_tensor * perm = cgraph->nodes[b + 3];
            const ggml_tensor * cont = cgraph->nodes[b + 4];
            if (gr->op != GGML_OP_GET_ROWS || resh->op != GGML_OP_RESHAPE ||
                perm->op != GGML_OP_PERMUTE || cont->op != GGML_OP_CONT) {
                return false;
            }
            if (gr->src[0] != cat0 || resh->src[0] != gr || perm->src[0] != resh || cont->src[0] != perm) {
                return false;
            }
            idxs = gr->src[1];
            if (!idxs || idxs->type != GGML_TYPE_I32 || !ggml_is_contiguous(idxs)) {
                return false;
            }
            D = resh->ne[0]; R_half = resh->ne[1]; B = resh->ne[2];
            if (D != base->ne[0] || resh->ne[3] != 1 || idxs->ne[0] != R_half * B ||
                perm->ne[0] != R_half || perm->ne[1] != D || perm->ne[2] != B ||
                perm->nb[0] != resh->nb[1] || perm->nb[1] != resh->nb[0]) {
                return false;
            }
            pad = 0.0f;
            out_cont = cont;
            return true;
        } else {
            const ggml_tensor * rv   = cgraph->nodes[b + 1];
            const ggml_tensor * rf   = cgraph->nodes[b + 2];
            const ggml_tensor * rr   = cgraph->nodes[b + 3];
            const ggml_tensor * cat1 = cgraph->nodes[b + 4];
            const ggml_tensor * gr   = cgraph->nodes[b + 5];
            const ggml_tensor * v0   = cgraph->nodes[b + 6];
            const ggml_tensor * c0   = cgraph->nodes[b + 7];
            const ggml_tensor * r0   = cgraph->nodes[b + 8];
            const ggml_tensor * v1   = cgraph->nodes[b + 9];
            const ggml_tensor * c1   = cgraph->nodes[b + 10];
            const ggml_tensor * r1   = cgraph->nodes[b + 11];
            const ggml_tensor * cat2 = cgraph->nodes[b + 12];
            const ggml_tensor * perm = cgraph->nodes[b + 13];
            const ggml_tensor * cont = cgraph->nodes[b + 14];
            if (rv->op != GGML_OP_VIEW || rf->op != GGML_OP_FILL || rr->op != GGML_OP_RESHAPE ||
                cat1->op != GGML_OP_CONCAT || gr->op != GGML_OP_GET_ROWS ||
                v0->op != GGML_OP_VIEW || c0->op != GGML_OP_CONT || r0->op != GGML_OP_RESHAPE ||
                v1->op != GGML_OP_VIEW || c1->op != GGML_OP_CONT || r1->op != GGML_OP_RESHAPE ||
                cat2->op != GGML_OP_CONCAT || perm->op != GGML_OP_PERMUTE || cont->op != GGML_OP_CONT) {
                return false;
            }
            if (rv->src[0] != cat0 || rf->src[0] != rv || rr->src[0] != rf ||
                cat1->src[0] != cat0 || cat1->src[1] != rr || ggml_get_op_params_i32(cat1, 0) != 1 ||
                gr->src[0] != cat1 ||
                v0->src[0] != gr || c0->src[0] != v0 || r0->src[0] != c0 ||
                v1->src[0] != gr || c1->src[0] != v1 || r1->src[0] != c1 ||
                cat2->src[0] != r0 || cat2->src[1] != r1 || ggml_get_op_params_i32(cat2, 0) != 1 ||
                perm->src[0] != cat2 || cont->src[0] != perm) {
                return false;
            }
            idxs = gr->src[1];
            if (!idxs || idxs->type != GGML_TYPE_I32 || !ggml_is_contiguous(idxs)) {
                return false;
            }
            D = r0->ne[0]; R_half = r0->ne[1]; B = r0->ne[2];
            const int64_t n_read = R_half * B;
            if (base->ne[0] != 2 * D || rr->ne[0] != 2 * D || rr->ne[1] != 1 ||
                r0->ne[3] != 1 || !ggml_are_same_shape(r0, r1) ||
                idxs->ne[0] != 2 * n_read ||
                v0->view_offs != 0 || v0->ne[0] != D || v0->ne[1] != n_read || v0->nb[1] != gr->nb[1] ||
                v1->ne[0] != D || v1->ne[1] != n_read || v1->nb[1] != gr->nb[1] ||
                v1->view_offs != (size_t) n_read * gr->nb[1] + (size_t) D * sizeof(float) ||
                perm->ne[0] != 2 * R_half || perm->ne[1] != D || perm->ne[2] != B ||
                perm->nb[0] != cat2->nb[1] || perm->nb[1] != cat2->nb[0]) {
                return false;
            }
            pad = ggml_get_op_params_f32(rf, 0);
            out_cont = cont;
            return true;
        }
    };

    const ggml_tensor * b0_base, * b0_cur, * b0_idxs, * b0_cont;
    const ggml_tensor * b1_base, * b1_cur, * b1_idxs, * b1_cont;
    int64_t D0, R0, B0, D1, R1, B1;
    float pad0, pad1;
    if (!parse_branch(i,        b0_base, b0_cur, b0_idxs, b0_cont, D0, R0, B0, pad0)) { return false; }
    if (!parse_branch(i + blen, b1_base, b1_cur, b1_idxs, b1_cont, D1, R1, B1, pad1)) { return false; }
    if (b0_idxs != b1_idxs || D0 != D1 || R0 != R1 || B0 != B1 ||
        b0_base->ne[1] != b1_base->ne[1] || b0_cur->ne[1] != b1_cur->ne[1]) {
        return false;
    }

    const int t = i + 2 * blen;
    const ggml_tensor * sm  = cgraph->nodes[t + 0];
    const ggml_tensor * mul = cgraph->nodes[t + 1];
    const ggml_tensor * sr  = cgraph->nodes[t + 2];
    const ggml_tensor * p2  = cgraph->nodes[t + 3];
    ggml_tensor *       dst = cgraph->nodes[t + 4];
    if (sm->op != GGML_OP_SOFT_MAX || mul->op != GGML_OP_MUL || sr->op != GGML_OP_SUM_ROWS ||
        p2->op != GGML_OP_PERMUTE || dst->op != GGML_OP_CONT ||
        sm->src[1] != nullptr || sm->src[2] != nullptr ||
        sr->src[0] != mul || p2->src[0] != sr || dst->src[0] != p2 ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        dst->ne[0] != D0 || dst->ne[1] != 1 || dst->ne[2] != B0 || dst->ne[3] != 1) {
        return false;
    }
    float sm_scale = 0.0f, sm_max_bias = 0.0f;
    memcpy(&sm_scale,    (const float *) sm->op_params + 0, sizeof(float));
    memcpy(&sm_max_bias, (const float *) sm->op_params + 1, sizeof(float));
    if (sm_scale != 1.0f || sm_max_bias != 0.0f) {
        return false;
    }

    if (sm->src[0] == b1_cont && ((mul->src[0] == b0_cont && mul->src[1] == sm) || (mul->src[0] == sm && mul->src[1] == b0_cont))) {
        m.v_base = b0_base; m.v_cur = b0_cur; m.pad_v = pad0;
        m.s_base = b1_base; m.s_cur = b1_cur; m.pad_s = pad1;
    } else if (sm->src[0] == b0_cont && ((mul->src[0] == b1_cont && mul->src[1] == sm) || (mul->src[0] == sm && mul->src[1] == b1_cont))) {
        m.v_base = b1_base; m.v_cur = b1_cur; m.pad_v = pad1;
        m.s_base = b0_base; m.s_cur = b0_cur; m.pad_s = pad0;
    } else {
        return false;
    }
    if (!ggml_cuda_check_closed_subgraph_single_out(cgraph, i, len, check_runtime)) {
        return false;
    }
    const int out_idx = i + len - 1;
    if (check_runtime && !ggml_cuda_check_fusion_memory_ranges(cgraph, i, len, &out_idx, 1)) {
        return false;
    }
    m.idxs          = b0_idxs;
    m.dst           = dst;
    m.D             = D0;
    m.R_half        = R0;
    m.B             = B0;
    m.split_overlap = try_b;
    m.node_count    = len;
    return true;
}

struct ggml_cuda_gather_scatter_match {
    const ggml_tensor * src0  = nullptr;
    ggml_tensor *       dst0  = nullptr;
    const ggml_tensor * sidx0 = nullptr;
    const ggml_tensor * didx0 = nullptr;
    const ggml_tensor * src1  = nullptr;
    ggml_tensor *       dst1  = nullptr;
    const ggml_tensor * sidx1 = nullptr;
    const ggml_tensor * didx1 = nullptr;
    int                 node_count = 0;
};

static bool ggml_cuda_match_gather_scatter_rows(
        const ggml_cgraph * cgraph, int i, bool check_runtime,
        ggml_cuda_gather_scatter_match & m) {
    m = {};
    auto match_one = [&](int p, const ggml_tensor *& src, ggml_tensor *& dst,
            const ggml_tensor *& sidx, const ggml_tensor *& didx, int & step) -> bool {
        if (p + 1 >= cgraph->n_nodes || cgraph->nodes[p]->op != GGML_OP_GET_ROWS) {
            return false;
        }
        const ggml_tensor * gr = cgraph->nodes[p];
        if (ggml_node_get_use_count(cgraph, p) != 1 || (gr->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return false;
        }
        int sr_idx = p + 1;
        if (cgraph->nodes[sr_idx]->op == GGML_OP_VIEW) {
            if (sr_idx + 1 >= cgraph->n_nodes) { return false; }
            ++sr_idx;
        }
        ggml_tensor * sr = cgraph->nodes[sr_idx];
        if (sr->op != GGML_OP_SET_ROWS || sr->src[0] != gr) {
            return false;
        }
        if (sr_idx == p + 2 && sr->view_src != cgraph->nodes[p + 1]) {
            return false;
        }
        if (check_runtime && (!(gr->flags & GGML_TENSOR_FLAG_COMPUTE) || !(sr->flags & GGML_TENSOR_FLAG_COMPUTE))) {
            return false;
        }
        src  = gr->src[0];
        sidx = gr->src[1];
        didx = sr->src[1];
        dst  = sr;
        if (!src || !sidx || !didx ||
            src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            sidx->type != GGML_TYPE_I32 || didx->type != GGML_TYPE_I64 ||
            src->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
            !ggml_is_contiguous(sidx) || !ggml_is_contiguous(didx) ||
            src->ne[2] != 1 || src->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            sidx->ne[1] != 1 || sidx->ne[2] != 1 || sidx->ne[3] != 1 ||
            didx->ne[1] != 1 || didx->ne[2] != 1 || didx->ne[3] != 1 ||
            sidx->ne[0] != didx->ne[0] || dst->ne[0] != src->ne[0]) {
            return false;
        }
        if (check_runtime && ggml_cuda_tensors_overlap(dst, src)) {
            return false;
        }
        step = sr_idx - p + 1;
        return true;
    };

    int step0 = 0;
    if (!match_one(i, m.src0, m.dst0, m.sidx0, m.didx0, step0)) {
        return false;
    }
    m.node_count = step0;

    int step1 = 0;
    const ggml_tensor * src1, * sidx1, * didx1;
    ggml_tensor * dst1;
    if (match_one(i + step0, src1, dst1, sidx1, didx1, step1) &&
        src1->ne[0] == m.src0->ne[0] && sidx1->ne[0] == m.sidx0->ne[0] &&
        (!check_runtime || (!ggml_cuda_tensors_overlap(m.dst0, src1) && !ggml_cuda_tensors_overlap(m.dst0, dst1)))) {
        m.src1 = src1; m.dst1 = dst1; m.sidx1 = sidx1; m.didx1 = didx1;
        m.node_count = step0 + step1;
    }
    return true;
}

// try and fuse nodes and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (int n = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
        return n;
    }

    ggml_tensor * node = cgraph->nodes[i];

    if (node->op == GGML_OP_CONCAT) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_state(cuda_ctx, cgraph, i)) {
            return n;
        }
    }
    if (node->op == GGML_OP_GET_ROWS) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_state_replay(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // a scaled matmul only takes part in the gate/up/GLU fusion, which passes its weight scale on
    const bool scaled_mm = (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(node, 0);

    if (node->op == GGML_OP_MUL_MAT_ID && !cuda_ctx->in_concurrent_event &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            (cgraph->nodes[i + 2]->src[1]->src[0]->type == cgraph->nodes[i + 5]->src[1]->src[0]->type ||
             cgraph->nodes[i + 2]->ne[2] == 1 ||
             (cgraph->nodes[i + 2]->ne[2] <= 8 && cgraph->nodes[i + 2]->ne[1] >= 6 &&
              cgraph->nodes[i + 2]->ne[0] % MATRIX_ROW_PADDING == 0)) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    // Fused MUL_MAT_ID(down_exps) + MUL_MAT(down_shexp) (ncols_dst = 1..8, matching or mixed quant type, keeps has_fusion=false)
    if (node->op == GGML_OP_MUL_MAT_ID && !scaled_mm && !cuda_ctx->in_concurrent_event &&
            i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT &&
            node->ne[2] >= 1 && node->ne[2] <= MMVQ_MAX_BATCH_SIZE && node->ne[3] == 1 &&
            ggml_cuda_should_fuse_mul_mat_vec_q(node) && !ggml_get_src_scale(node, 0) &&
            ggml_cuda_should_use_mmvq(cgraph->nodes[i + 1]->src[0]->type, ggml_cuda_info().devices[ggml_cuda_get_device()].cc, node->ne[2])) {
        ggml_tensor * shared = cgraph->nodes[i + 1];
        const ggml_tensor * rw = node->src[0];
        const ggml_tensor * sw = shared->src[0];
        const ggml_tensor * rx = node->src[1];
        const ggml_tensor * sx = shared->src[1];
        if (rw && sw && rx && sx && sw->op == GGML_OP_NONE && !ggml_get_src_scale(shared, 0) &&
            !node->view_src && !shared->view_src && (shared->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) && ggml_is_contiguous_2(rw) &&
            sx != node && sx->view_src != node &&
            ((sw->type == rw->type && sw->nb[1] == rw->nb[1]) ||
             ((rw->type == GGML_TYPE_Q2_K || rw->type == GGML_TYPE_Q3_K) && sw->type == GGML_TYPE_Q4_K) ||
             ((rw->type == GGML_TYPE_Q2_K || rw->type == GGML_TYPE_Q3_K || rw->type == GGML_TYPE_Q4_K) && (sw->type == GGML_TYPE_Q5_K || sw->type == GGML_TYPE_Q6_K)) ||
             ((rw->type == GGML_TYPE_Q2_K || rw->type == GGML_TYPE_Q3_K || rw->type == GGML_TYPE_Q4_K || rw->type == GGML_TYPE_Q6_K || rw->type == GGML_TYPE_MXFP4) && sw->type == GGML_TYPE_Q8_0)) &&
            sw->ne[0] == rw->ne[0] && sw->ne[1] == rw->ne[1] &&
            ggml_is_matrix(sw) && ggml_is_contiguous(sw) &&
            sx->type == rx->type && sx->ne[0] == rx->ne[0] && sx->ne[1] == node->ne[2] && sx->ne[2] == 1 && sx->ne[3] == 1 &&
            shared->type == GGML_TYPE_F32 && ggml_is_contiguous(shared) &&
            shared->ne[0] == node->ne[0] && shared->ne[1] == node->ne[2] && shared->ne[2] == 1 && shared->ne[3] == 1) {
            const int outputs[] = { i, i + 1 };
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, outputs, 2)) {
                ggml_cuda_mm_fusion_args_host fusion{};
                fusion.shared_up   = sw;
                fusion.shared_src1 = sx;
                fusion.shared_dst  = shared;
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, rw, rx, node->src[2], node, &fusion);
                return 1;
            }
        }
    }

    // NOTE: Serializing MUL_MAT_ID(down_exps) across e=0..k-1 inside gridDim.y=1 regressed -5.4 tok/s
    // (halved SM occupancy via has_fusion tmp_shared_gate + lost parallel expert waves across 46 SMs).
    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            // FFN Mega-Epilogue: fuse moe_weighted_reduction + scalar_mm_sigmoid_mul_add + residual ADD + RMS_NORM + MUL + Q8_1
            const int j = i + match.node_count;
            if (j + 6 < cgraph->n_nodes && (match.dst->ne[0] % 4 == 0) &&
                ggml_node_get_use_count(cgraph, j - 1) == 1 && !(match.dst->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                const ggml_op ops7[7] = {
                    GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
                    GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL
                };
                const int outs7[2] = { j + 4, j + 6 };
                if (cgraph->nodes[j]->ne[0] == 1 && cgraph->nodes[j]->ne[2] == 1 && cgraph->nodes[j]->ne[3] == 1 &&
                    !ggml_get_src_scale(cgraph->nodes[j], 0) &&
                    ggml_can_fuse_subgraph(cgraph, j, 7, ops7, outs7, 2)) {
                    const ggml_tensor * mm_node  = cgraph->nodes[j];
                    const ggml_tensor * sig_node = cgraph->nodes[j + 1];
                    const ggml_tensor * mul_node = cgraph->nodes[j + 2];
                    const ggml_tensor * add_node = cgraph->nodes[j + 3];
                    ggml_tensor *       res_add  = cgraph->nodes[j + 4];
                    const ggml_tensor * rn       = cgraph->nodes[j + 5];
                    ggml_tensor *       norm_mul = cgraph->nodes[j + 6];
                    const ggml_tensor * w_src    = mm_node->src[0];
                    const ggml_tensor * x_in     = mm_node->src[1];
                    const ggml_tensor * x_src    = (mul_node->src[0] == sig_node) ? mul_node->src[1] :
                                                   (mul_node->src[1] == sig_node) ? mul_node->src[0] : nullptr;
                    const ggml_tensor * add_src  = (add_node->src[0] == mul_node) ? add_node->src[1] :
                                                   (add_node->src[1] == mul_node) ? add_node->src[0] : nullptr;
                    const ggml_tensor * res_in   = (res_add->src[0] == add_node) ? res_add->src[1] :
                                                   (res_add->src[1] == add_node) ? res_add->src[0] : nullptr;
                    const ggml_tensor * norm_w   = (norm_mul->src[0] == rn) ? norm_mul->src[1] :
                                                   (norm_mul->src[1] == rn) ? norm_mul->src[0] : nullptr;
                    const bool w_ok = w_src && (w_src->type == GGML_TYPE_F32 || w_src->type == GGML_TYPE_F16 || w_src->type == GGML_TYPE_BF16);
                    if (w_ok && x_in && x_src && add_src == match.dst && res_in && rn->src[0] == res_add && norm_w &&
                        ggml_get_unary_op(sig_node) == GGML_UNARY_OP_SIGMOID && sig_node->src[0] == mm_node &&
                        x_in->type == GGML_TYPE_F32 && x_src->type == GGML_TYPE_F32 &&
                        res_in->type == GGML_TYPE_F32 && res_add->type == GGML_TYPE_F32 &&
                        rn->type == GGML_TYPE_F32 && norm_mul->type == GGML_TYPE_F32 && norm_w->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(w_src) && ggml_is_contiguous(x_in) && ggml_is_contiguous(x_src) &&
                        ggml_is_contiguous(res_in) && ggml_is_contiguous(res_add) &&
                        ggml_is_contiguous(norm_mul) && ggml_is_contiguous(norm_w) &&
                        w_src->ne[1] == 1 && w_src->ne[2] == 1 && w_src->ne[3] == 1 &&
                        x_in->ne[0] == w_src->ne[0] && x_in->ne[1] == x_src->ne[1] && x_in->ne[2] == 1 && x_in->ne[3] == 1 &&
                        ggml_are_same_shape(x_src, match.dst) && ggml_are_same_shape(x_src, res_in) &&
                        ggml_are_same_shape(x_src, res_add) && ggml_are_same_shape(x_src, norm_mul) &&
                        norm_w->ne[0] == x_src->ne[0] && norm_w->ne[1] == 1 && norm_w->ne[2] == 1 && norm_w->ne[3] == 1 &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count + 7, outs7, 2)) {
                        ggml_cuda_op_scalar_mm_sigmoid_add_rms_norm_mul_fused(
                            *cuda_ctx, w_src, x_in, x_src, nullptr, res_in, res_add, rn, norm_w, norm_mul,
                            match.experts, match.expert_scale, match.weights);
                        return match.node_count + 6;
                    }
                }
            }
            // DeepSeek-V4 FFN Mega-Epilogue: moe_weighted_reduction + ADD(moe_out, ffn_shexp) + [gate] DSV4_HC_POST -> RESHAPE -> RMS_NORM [-> MUL] (+ Q8_1)
            if (j + 2 < cgraph->n_nodes &&
                match.expert_scale == nullptr &&
                match.experts && match.experts->type == GGML_TYPE_F32 && ggml_is_contiguous(match.experts) &&
                match.experts->ne[1] <= 16 && (match.experts->ne[0] % QK8_1 == 0) &&
                match.weights && match.weights->type == GGML_TYPE_F32 && ggml_is_contiguous(match.weights) &&
                ggml_node_get_use_count(cgraph, j - 1) == 1 && !(match.dst->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                cgraph->nodes[j]->op == GGML_OP_ADD &&
                ggml_node_get_use_count(cgraph, j) == 1 && !(cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                const ggml_tensor * add_node = cgraph->nodes[j];
                const ggml_tensor * shexp = (add_node->src[0] == match.dst) ? add_node->src[1] :
                                            (add_node->src[1] == match.dst) ? add_node->src[0] : nullptr;
                ggml_cuda_dsv4_hc_post_norm_match m;
                if (shexp && shexp->type == GGML_TYPE_F32 && ggml_is_contiguous(shexp) &&
                    ggml_are_same_shape(shexp, match.dst) &&
                    ggml_cuda_match_dsv4_hc_post_rms_norm(cgraph, j + 1, /*check_runtime=*/ true, m) &&
                    m.flat_norm &&
                    cgraph->nodes[m.post_idx]->src[0] == add_node &&
                    cgraph->nodes[m.post_idx]->src[1]->ne[1] == 4) {
                    const int outs_dsv4[2] = { m.post_idx, m.last_idx };
                    const int total_nodes = (m.last_idx - i) + 1;
                    if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, total_nodes, outs_dsv4, 2)) {
                        ggml_cuda_op_dsv4_ffn_mega_epilogue(
                            *cuda_ctx, match.experts, match.weights, shexp,
                            cgraph->nodes[m.post_idx], cgraph->nodes[m.norm_idx],
                            m.mul_idx >= 0 ? cgraph->nodes[m.mul_idx] : nullptr,
                            m.gate_in  >= 0 ? cgraph->nodes[m.gate_in]  : nullptr,
                            m.gate_out >= 0 ? cgraph->nodes[m.gate_out] : nullptr);
                        return total_nodes - 1;
                    }
                }
            }
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // Fused F32/BF16/Q8_0/Q4_K router MUL_MAT ([ne00, 256|512] x [ne00, 1..8]) + optional CPY + topk_moe + optional slot_map GET_ROWS
    if (node->op == GGML_OP_MUL_MAT && !scaled_mm && !cuda_ctx->in_concurrent_event &&
            ggml_cuda_info().devices[cuda_ctx->device].warp_size == 32 &&
            node->src[0] && node->src[1] &&
            (((node->src[0]->type == GGML_TYPE_F32 || node->src[0]->type == GGML_TYPE_BF16) && (node->src[0]->ne[0] % 4) == 0 && (node->src[0]->ne[1] == 256 || node->src[0]->ne[1] == 512)) ||
             (node->src[0]->type == GGML_TYPE_Q8_0 && (node->src[0]->ne[0] % QK8_0) == 0 && (node->src[0]->ne[1] == 256 || node->src[0]->ne[1] == 512)) ||
             (node->src[0]->type == GGML_TYPE_Q4_K && (node->src[0]->ne[0] % QK_K) == 0 && (node->src[0]->ne[1] == 256 || node->src[0]->ne[1] == 512))) &&
            ggml_is_contiguous(node->src[0]) &&
            node->src[1]->type == GGML_TYPE_F32 && node->src[1]->ne[1] >= 1 && node->src[1]->ne[1] <= 8 &&
            node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 && ggml_is_contiguous(node->src[1]) &&
            node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) && !node->view_src &&
            !ggml_get_src_scale(node, 0) &&
            i + 2 < cgraph->n_nodes &&
            cuda_ctx->ensure_router_done_cnt(cuda_ctx->stream()) != nullptr) {
        const bool has_cpy_view = node->src[1]->ne[1] == 1 && i + 2 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_VIEW &&
            cgraph->nodes[i + 2]->op == GGML_OP_CPY &&
            cgraph->nodes[i + 2]->src[0] == node &&
            cgraph->nodes[i + 2]->src[1] == cgraph->nodes[i + 1] &&
            cgraph->nodes[i + 2]->type == GGML_TYPE_F32 && ggml_is_contiguous(cgraph->nodes[i + 2]);
        const bool has_cpy_direct = node->src[1]->ne[1] == 1 && !has_cpy_view && cgraph->nodes[i + 1]->op == GGML_OP_CPY &&
            cgraph->nodes[i + 1]->src[0] == node &&
            cgraph->nodes[i + 1]->type == GGML_TYPE_F32 && ggml_is_contiguous(cgraph->nodes[i + 1]);
        const bool has_cpy = has_cpy_view || has_cpy_direct;
        const int  cpy_idx = has_cpy_view ? i + 2 : (has_cpy_direct ? i + 1 : -1);
        const int  sm_idx  = has_cpy_view ? i + 3 : (has_cpy_direct ? i + 2 : i + 1);
        if (sm_idx < cgraph->n_nodes &&
                (cgraph->nodes[sm_idx]->op == GGML_OP_SOFT_MAX || cgraph->nodes[sm_idx]->op == GGML_OP_UNARY) &&
                cgraph->nodes[sm_idx]->src[0] == node) {
            ggml_cuda_topk_moe_args args;
            if (ggml_cuda_topk_moe_fusion(cgraph, sm_idx, args) &&
                    !args.delayed_softmax && args.n_groups <= 0 &&
                    ((!args.sigmoid && !args.sqrt_softplus) || node->src[0]->ne[1] == 256)) {
                std::vector<ggml_op> ops_all;
                ops_all.reserve(22);
                ops_all.push_back(GGML_OP_MUL_MAT);
                if (has_cpy_view) { ops_all.push_back(GGML_OP_VIEW); }
                if (has_cpy)      { ops_all.push_back(GGML_OP_CPY); }
                if (args.sigmoid) {
                    ops_all.push_back(GGML_OP_UNARY);
                } else if (args.sqrt_softplus) {
                    ops_all.insert(ops_all.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops_all.push_back(GGML_OP_SOFT_MAX);
                }
                ops_all.push_back(GGML_OP_RESHAPE);
                const ggml_tensor * bias  = nullptr;
                const ggml_tensor * denom = nullptr;
                const ggml_tensor * scale = nullptr;
                if (args.prob_bias) {
                    ops_all.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + (int) ops_all.size() - 1]->src[1];
                }
                ops_all.insert(ops_all.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                const int ids_idx = i + (int) ops_all.size() - 2;
                ggml_tensor * ids = cgraph->nodes[ids_idx];
                if (args.norm) {
                    ops_all.insert(ops_all.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                        args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                    denom = cgraph->nodes[i + (int) ops_all.size() - 3];
                }
                if (args.scale) {
                    ops_all.push_back(GGML_OP_SCALE);
                    scale = cgraph->nodes[i + (int) ops_all.size() - 1];
                }
                const int w_idx = i + (int) ops_all.size() - 1;
                ggml_tensor * weights = cgraph->nodes[w_idx];
                if (weights->ne[1] <= 32 && ggml_cuda_should_use_topk_moe(cgraph->nodes[sm_idx], node, weights, ids)) {
                    const int tail = i + (int) ops_all.size();
                    const bool has_cont = tail + 2 < cgraph->n_nodes &&
                        cgraph->nodes[tail]->op == GGML_OP_CONT && cgraph->nodes[tail]->src[0] == ids &&
                        cgraph->nodes[tail + 1]->op == GGML_OP_RESHAPE && cgraph->nodes[tail + 1]->src[0] == cgraph->nodes[tail] &&
                        cgraph->nodes[tail + 2]->op == GGML_OP_GET_ROWS && cgraph->nodes[tail + 2]->src[1] == cgraph->nodes[tail + 1];
                    const bool no_cont = !has_cont && tail + 1 < cgraph->n_nodes &&
                        cgraph->nodes[tail]->op == GGML_OP_RESHAPE && cgraph->nodes[tail]->src[0] == ids &&
                        cgraph->nodes[tail + 1]->op == GGML_OP_GET_ROWS && cgraph->nodes[tail + 1]->src[1] == cgraph->nodes[tail];
                    ggml_tensor *       slots_t = nullptr;
                    const ggml_tensor * smap_t  = nullptr;
                    int gr_idx = -1;
                    if (has_cont || no_cont) {
                        const int cand_gr = has_cont ? tail + 2 : tail + 1;
                        ggml_tensor * cand_slots = cgraph->nodes[cand_gr];
                        const ggml_tensor * cand_smap = cand_slots->src[0];
                        if (cand_smap && cand_smap->type == GGML_TYPE_I32 && cand_slots->type == GGML_TYPE_I32 &&
                            cand_smap->ne[0] == 1 && cand_smap->ne[1] == node->src[0]->ne[1] && cand_smap->ne[2] == 1 && cand_smap->ne[3] == 1 &&
                            ggml_is_contiguous(cand_smap) && ggml_is_contiguous(cand_slots) &&
                            ggml_nelements(cand_slots) == weights->ne[1] * node->src[1]->ne[1]) {
                            if (has_cont) { ops_all.push_back(GGML_OP_CONT); }
                            ops_all.push_back(GGML_OP_RESHAPE);
                            ops_all.push_back(GGML_OP_GET_ROWS);
                            slots_t = cand_slots;
                            smap_t  = cand_smap;
                            gr_idx  = cand_gr;
                        }
                    }
                    int out_nodes[4];
                    int n_out = 0;
                    out_nodes[n_out++] = ids_idx;
                    out_nodes[n_out++] = w_idx;
                    if (gr_idx >= 0) { out_nodes[n_out++] = gr_idx; }
                    if (has_cpy)     { out_nodes[n_out++] = cpy_idx; }
                    // Include logits (i) in memory-range check so logits_out cannot alias x_in/weights/ids/slots/cpy_dst
                    int mem_nodes[5];
                    int n_mem = 0;
                    mem_nodes[n_mem++] = i;
                    for (int k = 0; k < n_out; ++k) { mem_nodes[n_mem++] = out_nodes[k]; }
                    if (ggml_can_fuse_subgraph(cgraph, i, (int) ops_all.size(), ops_all.data(), out_nodes, n_out) &&
                            ggml_cuda_check_fusion_memory_ranges(cgraph, i, (int) ops_all.size(), mem_nodes, n_mem, false)) {
                        ggml_cuda_op_router_q8_0_topk_moe(*cuda_ctx, node->src[0], node->src[1], node,
                            has_cpy ? cgraph->nodes[cpy_idx] : nullptr,
                            weights, ids, denom, scale, bias, args, smap_t, slots_t);
                        return (int) ops_all.size() - 1;
                    }
                }
            }
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * denom   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                    denom = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                // Optional trailing [CONT ->] RESHAPE(ids) -> GET_ROWS(slot_map_dev) fusion (-40..48 launches/tok)
                const int tail = i + (int) ops.size();
                const bool has_cont = tail + 2 < cgraph->n_nodes &&
                    cgraph->nodes[tail]->op == GGML_OP_CONT && cgraph->nodes[tail]->src[0] == ids &&
                    cgraph->nodes[tail + 1]->op == GGML_OP_RESHAPE && cgraph->nodes[tail + 1]->src[0] == cgraph->nodes[tail] &&
                    cgraph->nodes[tail + 2]->op == GGML_OP_GET_ROWS && cgraph->nodes[tail + 2]->src[1] == cgraph->nodes[tail + 1];
                const bool no_cont = !has_cont && tail + 1 < cgraph->n_nodes &&
                    cgraph->nodes[tail]->op == GGML_OP_RESHAPE && cgraph->nodes[tail]->src[0] == ids &&
                    cgraph->nodes[tail + 1]->op == GGML_OP_GET_ROWS && cgraph->nodes[tail + 1]->src[1] == cgraph->nodes[tail];
                if (has_cont || no_cont) {
                    const int gr_idx = has_cont ? tail + 2 : tail + 1;
                    ggml_tensor * slots_t = cgraph->nodes[gr_idx];
                    const ggml_tensor * smap_t = slots_t->src[0];
                    if (smap_t && smap_t->type == GGML_TYPE_I32 && slots_t->type == GGML_TYPE_I32 &&
                        smap_t->ne[0] == 1 && smap_t->ne[1] == logits->ne[0] && smap_t->ne[2] == 1 && smap_t->ne[3] == 1 &&
                        ggml_is_contiguous(smap_t) && ggml_is_contiguous(slots_t) &&
                        ggml_nelements(slots_t) == weights->ne[1] * logits->ne[1]) {
                        std::vector<ggml_op> ops_ext = ops;
                        if (has_cont) { ops_ext.push_back(GGML_OP_CONT); }
                        ops_ext.push_back(GGML_OP_RESHAPE);
                        ops_ext.push_back(GGML_OP_GET_ROWS);
                        int out3[3] = { out_nodes[0], out_nodes[1], gr_idx };
                        if (ggml_can_fuse_subgraph(cgraph, i, ops_ext.size(), ops_ext.data(), out3, 3) &&
                            ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                            ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops_ext.size(), out3, 3, /*is_topk_moe=*/true)) {
                            ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args, smap_t, slots_t);
                            return (int) ops_ext.size() - 1;
                        }
                    }
                }

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // Fused scalar MUL_MAT(w[K,1], x_in[K,T]) -> UNARY(SIGMOID) -> MUL(x, sig) [-> ADD(add, gated)] (-48 launches/tok)
    if (node->op == GGML_OP_MUL_MAT && !scaled_mm &&
        node->ne[0] == 1 && node->ne[2] == 1 && node->ne[3] == 1 && i + 2 < cgraph->n_nodes) {
        const ggml_op ops4[4] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
        const ggml_op ops3[3] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL };
        const int out4 = i + 3;
        const int out3 = i + 2;
        const bool can4 = (i + 3 < cgraph->n_nodes) && ggml_can_fuse_subgraph(cgraph, i, 4, ops4, &out4, 1);
        const bool can3 = !can4 && ggml_can_fuse_subgraph(cgraph, i, 3, ops3, &out3, 1);
        if (can4 || can3) {
            const ggml_tensor * mm_node  = cgraph->nodes[i];
            const ggml_tensor * sig_node = cgraph->nodes[i + 1];
            ggml_tensor *       mul_node = cgraph->nodes[i + 2];
            const ggml_tensor * w_src    = mm_node->src[0];
            const ggml_tensor * x_in     = mm_node->src[1];
            const ggml_tensor * x_src    = (mul_node->src[0] == sig_node) ? mul_node->src[1] :
                                           (mul_node->src[1] == sig_node) ? mul_node->src[0] : nullptr;
            const bool w_ok = w_src->type == GGML_TYPE_F32 || w_src->type == GGML_TYPE_F16 || w_src->type == GGML_TYPE_BF16;
            if (ggml_get_unary_op(sig_node) == GGML_UNARY_OP_SIGMOID && sig_node->src[0] == mm_node &&
                x_src != nullptr && w_ok && x_in->type == GGML_TYPE_F32 && x_src->type == GGML_TYPE_F32 &&
                mul_node->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(w_src) && ggml_is_contiguous(x_in) && ggml_is_contiguous(x_src) && ggml_is_contiguous(mul_node) &&
                w_src->ne[1] == 1 && w_src->ne[2] == 1 && w_src->ne[3] == 1 &&
                x_in->ne[0] == w_src->ne[0] && x_in->ne[1] == x_src->ne[1] && x_in->ne[2] == 1 && x_in->ne[3] == 1 &&
                x_src->ne[2] == 1 && x_src->ne[3] == 1) {
                if (can4) {
                    ggml_tensor * add_node = cgraph->nodes[i + 3];
                    const ggml_tensor * add_src = (add_node->src[0] == mul_node) ? add_node->src[1] :
                                                  (add_node->src[1] == mul_node) ? add_node->src[0] : nullptr;
                    if (add_src != nullptr && add_src->type == GGML_TYPE_F32 && add_node->type == GGML_TYPE_F32 &&
                        ggml_are_same_shape(x_src, add_src) && ggml_are_same_shape(x_src, add_node) &&
                        ggml_is_contiguous(add_src) && ggml_is_contiguous(add_node)) {
                        // Also fuse following residual ADD + RMS_NORM + MUL + Q8_1 (-48 launches/tok + -48x 8KB round-trips)
                        if (i + 6 < cgraph->n_nodes && (x_src->ne[0] % 4 == 0)) {
                            const ggml_op ops7[7] = {
                                GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
                                GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL
                            };
                            const int outs7[2] = { i + 4, i + 6 };
                            if (ggml_can_fuse_subgraph(cgraph, i, 7, ops7, outs7, 2)) {
                                ggml_tensor * res_add  = cgraph->nodes[i + 4];
                                const ggml_tensor * rn = cgraph->nodes[i + 5];
                                ggml_tensor * norm_mul = cgraph->nodes[i + 6];
                                const ggml_tensor * res_in = (res_add->src[0] == add_node) ? res_add->src[1] :
                                                             (res_add->src[1] == add_node) ? res_add->src[0] : nullptr;
                                const ggml_tensor * norm_w = (norm_mul->src[0] == rn) ? norm_mul->src[1] :
                                                             (norm_mul->src[1] == rn) ? norm_mul->src[0] : nullptr;
                                if (res_in != nullptr && rn->src[0] == res_add && norm_w != nullptr &&
                                    res_in->type == GGML_TYPE_F32 && res_add->type == GGML_TYPE_F32 &&
                                    rn->type == GGML_TYPE_F32 && norm_mul->type == GGML_TYPE_F32 && norm_w->type == GGML_TYPE_F32 &&
                                    ggml_are_same_shape(x_src, res_in) && ggml_are_same_shape(x_src, res_add) &&
                                    ggml_are_same_shape(x_src, norm_mul) &&
                                    ggml_is_contiguous(res_in) && ggml_is_contiguous(res_add) &&
                                    ggml_is_contiguous(norm_mul) && ggml_is_contiguous(norm_w) &&
                                    norm_w->ne[0] == x_src->ne[0] && norm_w->ne[1] == 1 && norm_w->ne[2] == 1 && norm_w->ne[3] == 1 &&
                                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, 7, outs7, 2)) {
                                    ggml_cuda_op_scalar_mm_sigmoid_add_rms_norm_mul_fused(
                                        *cuda_ctx, w_src, x_in, x_src, add_src, res_in, res_add, rn, norm_w, norm_mul);
                                    return 6;
                                }
                            }
                        }
                        const int out_idx = i + 3;
                        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 4, &out_idx, 1)) {
                            ggml_cuda_op_scalar_mm_sigmoid_mul_add_fused(*cuda_ctx, w_src, x_in, x_src, add_src, add_node);
                            return 3;
                        }
                    }
                }
                const int out_idx = i + 2;
                if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, &out_idx, 1)) {
                    ggml_cuda_op_scalar_mm_sigmoid_mul_add_fused(*cuda_ctx, w_src, x_in, x_src, nullptr, mul_node);
                    return 2;
                }
            }
        }
    }

    // Broadcast scalar sigmoid-gate + optional add: UNARY(SIGMOID, [1, T]) -> MUL(x, sig) [-> ADD(moe_out, gated)]
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID &&
        node->ne[0] == 1 && node->ne[2] == 1 && node->ne[3] == 1 && i + 1 < cgraph->n_nodes) {
        const ggml_op ops3[3] = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
        const ggml_op ops2[2] = { GGML_OP_UNARY, GGML_OP_MUL };
        const int out3 = i + 2;
        const int out2 = i + 1;
        const bool can3 = (i + 2 < cgraph->n_nodes) && ggml_can_fuse_subgraph(cgraph, i, 3, ops3, &out3, 1);
        const bool can2 = !can3 && ggml_can_fuse_subgraph(cgraph, i, 2, ops2, &out2, 1);
        if (can3 || can2) {
            const ggml_tensor * sig_node = cgraph->nodes[i];
            ggml_tensor *       mul_node = cgraph->nodes[i + 1];
            const ggml_tensor * s_src    = sig_node->src[0];
            const ggml_tensor * x_src    = (mul_node->src[0] == sig_node) ? mul_node->src[1] :
                                           (mul_node->src[1] == sig_node) ? mul_node->src[0] : nullptr;
            if (x_src != nullptr && s_src->type == GGML_TYPE_F32 && x_src->type == GGML_TYPE_F32 &&
                mul_node->type == GGML_TYPE_F32 && ggml_is_contiguous(s_src) && ggml_is_contiguous(x_src) &&
                ggml_is_contiguous(mul_node) && s_src->ne[0] == 1 && s_src->ne[1] == x_src->ne[1] &&
                x_src->ne[2] == 1 && x_src->ne[3] == 1) {
                if (can3) {
                    ggml_tensor * add_node = cgraph->nodes[i + 2];
                    const ggml_tensor * add_src = (add_node->src[0] == mul_node) ? add_node->src[1] :
                                                  (add_node->src[1] == mul_node) ? add_node->src[0] : nullptr;
                    if (add_src != nullptr && add_src->type == GGML_TYPE_F32 && add_node->type == GGML_TYPE_F32 &&
                        ggml_are_same_shape(x_src, add_src) && ggml_are_same_shape(x_src, add_node) &&
                        ggml_is_contiguous(add_src) && ggml_is_contiguous(add_node)) {
                        ggml_cuda_op_scalar_sigmoid_mul_add_fused(*cuda_ctx, x_src, s_src, add_src, add_node);
                        return 2;
                    }
                }
                ggml_cuda_op_scalar_sigmoid_mul_add_fused(*cuda_ctx, x_src, s_src, nullptr, mul_node);
                return 1;
            }
        }
    }

    // GDN beta + alpha gate dual-output fusion: UNARY(SIGMOID, b) + CONT(a) -> ADD(dt) -> UNARY(SOFTPLUS) -> MUL(a_log)
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID && i + 4 < cgraph->n_nodes) {
        const ggml_op ops[5] = { GGML_OP_UNARY, GGML_OP_CONT, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL };
        const int outputs[2] = { i, i + 4 };
        if (ggml_can_fuse_subgraph(cgraph, i, 5, ops, outputs, 2)) {
            ggml_tensor *       beta_node = cgraph->nodes[i];
            const ggml_tensor * cont_node = cgraph->nodes[i + 1];
            const ggml_tensor * add_node  = cgraph->nodes[i + 2];
            const ggml_tensor * sp_node   = cgraph->nodes[i + 3];
            ggml_tensor *       mul_node  = cgraph->nodes[i + 4];
            if (ggml_get_unary_op(sp_node) == GGML_UNARY_OP_SOFTPLUS && sp_node->src[0] == add_node) {
                const ggml_tensor * b_src    = beta_node->src[0];
                const ggml_tensor * a_src    = cont_node->src[0];
                const ggml_tensor * dt_src   = (add_node->src[0] == cont_node) ? add_node->src[1] :
                                               (add_node->src[1] == cont_node) ? add_node->src[0] : nullptr;
                const ggml_tensor * alog_src = (mul_node->src[0] == sp_node)   ? mul_node->src[1] :
                                               (mul_node->src[1] == sp_node)   ? mul_node->src[0] : nullptr;
                if (dt_src != nullptr && alog_src != nullptr &&
                    b_src->type == GGML_TYPE_F32 && beta_node->type == GGML_TYPE_F32 &&
                    a_src->type == GGML_TYPE_F32 && dt_src->type == GGML_TYPE_F32 &&
                    alog_src->type == GGML_TYPE_F32 && mul_node->type == GGML_TYPE_F32 &&
                    ggml_are_same_shape(a_src, b_src) && ggml_are_same_stride(a_src, b_src) &&
                    a_src->nb[0] == sizeof(float) && ggml_is_contiguous(beta_node) &&
                    ggml_is_contiguous(dt_src) && ggml_is_contiguous(alog_src) && ggml_is_contiguous(mul_node) &&
                    dt_src->ne[0] == mul_node->ne[0] && dt_src->ne[1] == 1 && dt_src->ne[2] == 1 && dt_src->ne[3] == 1 &&
                    alog_src->ne[0] == mul_node->ne[0] && alog_src->ne[1] == 1 && alog_src->ne[2] == 1 && alog_src->ne[3] == 1) {
                    // Try fusing beta+alpha directly into the following pre-delta L2_NORM + REPEAT + GATED_DELTA_NET + cache CPY
                    int gdn_idx = -1;
                    int rn_start = i + 5;
                    while (rn_start < cgraph->n_nodes && rn_start <= i + 9 &&
                           (cgraph->nodes[rn_start]->op == GGML_OP_RESHAPE || cgraph->nodes[rn_start]->op == GGML_OP_VIEW)) {
                        ++rn_start;
                    }
                    if (rn_start < cgraph->n_nodes && cgraph->nodes[rn_start]->op == GGML_OP_RMS_NORM) {
                        for (int j = rn_start + 1; j < cgraph->n_nodes && j <= rn_start + 24; ++j) {
                            const ggml_op op = cgraph->nodes[j]->op;
                            if (op == GGML_OP_GATED_DELTA_NET) { gdn_idx = j; break; }
                            if (op != GGML_OP_RMS_NORM && op != GGML_OP_SCALE && op != GGML_OP_REPEAT &&
                                op != GGML_OP_RESHAPE && op != GGML_OP_VIEW) { break; }
                        }
                    }
                    if (gdn_idx > rn_start) {
                        ggml_tensor * gdn = cgraph->nodes[gdn_idx];
                        const ggml_tensor * src_v = gdn->src[2];
                        const ggml_tensor * g_in  = gdn->src[3];
                        const ggml_tensor * b_in  = gdn->src[4];
                        const bool gb_match = (src_v->ne[2] < 64 && g_in->ne[0] == 1 &&
                            mul_node->ne[0] == src_v->ne[1] && ggml_are_same_shape(cont_node, mul_node) &&
                            (a_src->nb[1] % sizeof(float) == 0) && (a_src->nb[2] % sizeof(float) == 0) && (a_src->nb[3] % sizeof(float) == 0) &&
                            a_src->ne[0] * a_src->ne[1] == src_v->ne[1] &&
                            a_src->ne[2] == src_v->ne[2] && a_src->ne[3] == src_v->ne[3] &&
                            ((g_in == mul_node) || (g_in->op == GGML_OP_RESHAPE && g_in->src[0] == mul_node)) &&
                            ((b_in == beta_node) || (b_in->op == GGML_OP_RESHAPE && b_in->src[0] == beta_node)));
                        if (gb_match &&
                            !(beta_node->flags & GGML_TENSOR_FLAG_OUTPUT) && !(mul_node->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            !(g_in->flags & GGML_TENSOR_FLAG_OUTPUT) && !(b_in->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                            const int max_gb_uc = (gdn->src[6] != nullptr) ? 2 : 1;
                            int gp = -1, bp = -1;
                            for (int k = i + 5; k < gdn_idx; ++k) {
                                if (cgraph->nodes[k] == g_in) { gp = k; }
                                if (cgraph->nodes[k] == b_in) { bp = k; }
                            }
                            const int g_uc = (g_in == mul_node) ? ggml_node_get_use_count(cgraph, i + 4)
                                           : (gp >= 0 && ggml_node_get_use_count(cgraph, i + 4) == 1 ? ggml_node_get_use_count(cgraph, gp) : 0);
                            const int b_uc = (b_in == beta_node) ? ggml_node_get_use_count(cgraph, i)
                                           : (bp >= 0 && ggml_node_get_use_count(cgraph, i) == 1 ? ggml_node_get_use_count(cgraph, bp) : 0);
                            if (g_uc >= 1 && g_uc <= max_gb_uc && b_uc >= 1 && b_uc <= max_gb_uc) {
                                auto unwrap_l2_rep_ab = [&](const ggml_tensor * t, const ggml_tensor *& base_out, float & eps_out,
                                                            bool allow_extra_final_use, int & final_uses_out) -> bool {
                                    if (!t || t->op != GGML_OP_RESHAPE) { return false; }
                                    const ggml_tensor * rep = t->src[0];
                                    if (!rep || rep->op != GGML_OP_REPEAT) { return false; }
                                    const ggml_tensor * r0 = rep->src[0];
                                    if (!r0 || r0->op != GGML_OP_RESHAPE) { return false; }
                                    const ggml_tensor * sc = r0->src[0];
                                    if (!sc || sc->op != GGML_OP_SCALE) { return false; }
                                    const ggml_tensor * rn = sc->src[0];
                                    if (!rn || rn->op != GGML_OP_RMS_NORM) { return false; }
                                    const ggml_tensor * base = rn->src[0];
                                    if (!base || base->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(base)) { return false; }
                                    const int64_t S_v = base->ne[0];
                                    const float sc_val = ggml_get_op_params_f32(sc, 0);
                                    if (fabsf(sc_val - 1.0f / sqrtf((float) S_v)) > 1e-5f) { return false; }
                                    if (r0->ne[0] != S_v || r0->ne[1] != 1 || r0->ne[2] != base->ne[1] ||
                                        rep->ne[0] != S_v || rep->ne[2] != base->ne[1] ||
                                        rep->ne[1] * base->ne[1] != src_v->ne[1]) { return false; }
                                    const ggml_tensor * chain[5] = { rn, sc, r0, rep, t };
                                    for (int c = 0; c < 5; ++c) {
                                        int pos = -1;
                                        for (int k = rn_start; k < gdn_idx; ++k) { if (cgraph->nodes[k] == chain[c]) { pos = k; break; } }
                                        if (pos < 0 || (chain[c]->flags & GGML_TENSOR_FLAG_OUTPUT)) { return false; }
                                        const int uc = ggml_node_get_use_count(cgraph, pos);
                                        const int max_uc = (c == 4 && allow_extra_final_use) ? 2 : 1;
                                        if (uc < 1 || uc > max_uc) { return false; }
                                        if (c == 4) { final_uses_out = uc; }
                                    }
                                    float rms_eps = 0.0f;
                                    memcpy(&rms_eps, rn->op_params, sizeof(float));
                                    base_out = base;
                                    eps_out  = rms_eps * (float) S_v;
                                    return true;
                                };
                                const ggml_tensor * q_base = nullptr;
                                const ggml_tensor * k_base = nullptr;
                                float q_eps = 0.0f, k_eps = 0.0f;
                                int q_uses = 0, k_uses = 0;
                                if (unwrap_l2_rep_ab(gdn->src[0], q_base, q_eps, false, q_uses) &&
                                    unwrap_l2_rep_ab(gdn->src[1], k_base, k_eps, gdn->src[6] != nullptr, k_uses) &&
                                    q_eps > 0.0f && fabsf(q_eps - k_eps) <= 1e-9f &&
                                    ggml_are_same_shape(q_base, k_base) && ggml_are_same_stride(q_base, k_base)) {
                                    bool all_safe = true;
                                    for (int k = rn_start; k < gdn_idx; ++k) {
                                        const ggml_op op = cgraph->nodes[k]->op;
                                        if (op == GGML_OP_VIEW || op == GGML_OP_RESHAPE) { continue; }
                                        const ggml_tensor * t  = cgraph->nodes[k];
                                        const ggml_tensor * qt = gdn->src[0];
                                        const ggml_tensor * kt = gdn->src[1];
                                        const bool in_q = (t == qt || t == qt->src[0] || t == qt->src[0]->src[0] || t == qt->src[0]->src[0]->src[0] || t == qt->src[0]->src[0]->src[0]->src[0]);
                                        const bool in_k = (t == kt || t == kt->src[0] || t == kt->src[0]->src[0] || t == kt->src[0]->src[0]->src[0] || t == kt->src[0]->src[0]->src[0]->src[0]);
                                        if (!in_q && !in_k) { all_safe = false; break; }
                                    }
                                    if (all_safe) {
                                        ggml_cuda_gated_delta_net_fused_cache cache;
                                        const int cache_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, gdn_idx, cache);
                                        if (cache_skip > 0 &&
                                            (k_uses == 1 || cache.in_dst[0] != nullptr) &&
                                            (g_uc   == 1 || cache.in_dst[2] != nullptr) &&
                                            (b_uc   == 1 || cache.in_dst[3] != nullptr)) {
                                            cache.q_override        = q_base;
                                            cache.k_override        = k_base;
                                            cache.l2_eps            = q_eps;
                                            cache.repeat_interleave = true;
                                            cache.raw_a_override    = a_src;
                                            cache.raw_b_override    = b_src;
                                            cache.ssm_dt_src        = dt_src;
                                            cache.ssm_a_src         = alog_src;
                                            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, gdn, cache);
                                            return (gdn_idx - i) + cache_skip;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    ggml_cuda_op_gdn_alpha_gate_fused(*cuda_ctx, a_src, dt_src, alog_src, mul_node, b_src, beta_node);
                    return 4;
                }
            }
        }
    }

    // GDN alpha gate fusion: CONT(a) -> ADD(dt) -> UNARY(SOFTPLUS) -> MUL(a_log)
    if (node->op == GGML_OP_CONT && i + 3 < cgraph->n_nodes) {
        const ggml_op ops[4] = { GGML_OP_CONT, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL };
        if (ggml_can_fuse(cgraph, i, ops, 4)) {
            const ggml_tensor * cont_node = cgraph->nodes[i];
            const ggml_tensor * add_node  = cgraph->nodes[i + 1];
            const ggml_tensor * sp_node   = cgraph->nodes[i + 2];
            ggml_tensor *       mul_node  = cgraph->nodes[i + 3];
            if (ggml_get_unary_op(sp_node) == GGML_UNARY_OP_SOFTPLUS &&
                sp_node->src[0] == add_node) {
                const ggml_tensor * a_src    = cont_node->src[0];
                const ggml_tensor * dt_src   = (add_node->src[0] == cont_node) ? add_node->src[1] :
                                               (add_node->src[1] == cont_node) ? add_node->src[0] : nullptr;
                const ggml_tensor * alog_src = (mul_node->src[0] == sp_node)   ? mul_node->src[1] :
                                               (mul_node->src[1] == sp_node)   ? mul_node->src[0] : nullptr;
                if (dt_src != nullptr && alog_src != nullptr &&
                    a_src->type == GGML_TYPE_F32 && dt_src->type == GGML_TYPE_F32 &&
                    alog_src->type == GGML_TYPE_F32 && mul_node->type == GGML_TYPE_F32 &&
                    a_src->nb[0] == sizeof(float) && ggml_is_contiguous(dt_src) &&
                    ggml_is_contiguous(alog_src) && ggml_is_contiguous(mul_node) &&
                    dt_src->ne[0] == mul_node->ne[0] && dt_src->ne[1] == 1 && dt_src->ne[2] == 1 && dt_src->ne[3] == 1 &&
                    alog_src->ne[0] == mul_node->ne[0] && alog_src->ne[1] == 1 && alog_src->ne[2] == 1 && alog_src->ne[3] == 1) {
                    ggml_cuda_op_gdn_alpha_gate_fused(*cuda_ctx, a_src, dt_src, alog_src, mul_node);
                    return 3;
                }
            }
        }
    }

    // Fuse pre-delta L2_NORM(q,k) + REPEAT_INTERLEAVE(q,k) + GATED_DELTA_NET + state CPY into 1 kernel (-144 launches/tok)
    if (node->op == GGML_OP_RMS_NORM && i + 10 < cgraph->n_nodes) {
        // Walk forward up to 24 nodes (replay adds 6 VIEW/RESHAPE nodes for pk/pv/pgb) to find GATED_DELTA_NET.
        int gdn_idx = -1;
        for (int j = i + 1; j < cgraph->n_nodes && j <= i + 24; ++j) {
            const ggml_op op = cgraph->nodes[j]->op;
            if (op == GGML_OP_GATED_DELTA_NET) {
                gdn_idx = j;
                break;
            }
            if (op != GGML_OP_RMS_NORM && op != GGML_OP_SCALE && op != GGML_OP_REPEAT &&
                op != GGML_OP_RESHAPE && op != GGML_OP_VIEW) {
                break;
            }
        }
        if (gdn_idx > i) {
            ggml_tensor * gdn = cgraph->nodes[gdn_idx];
            const ggml_tensor * src_v = gdn->src[2];
            if (src_v->ne[2] < 64) {
                auto unwrap_l2_rep = [&](const ggml_tensor * t, const ggml_tensor *& base_out, float & eps_out,
                                         bool allow_extra_final_use, int & final_uses_out) -> bool {
                    if (!t || t->op != GGML_OP_RESHAPE) { return false; }
                    const ggml_tensor * rep = t->src[0];
                    if (!rep || rep->op != GGML_OP_REPEAT) { return false; }
                    const ggml_tensor * r0 = rep->src[0];
                    if (!r0 || r0->op != GGML_OP_RESHAPE) { return false; }
                    const ggml_tensor * sc = r0->src[0];
                    if (!sc || sc->op != GGML_OP_SCALE) { return false; }
                    const ggml_tensor * rn = sc->src[0];
                    if (!rn || rn->op != GGML_OP_RMS_NORM) { return false; }
                    const ggml_tensor * base = rn->src[0];
                    if (!base || base->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(base)) { return false; }
                    const int64_t S_v = base->ne[0];
                    const float sc_val = ggml_get_op_params_f32(sc, 0);
                    const float expected_sc = 1.0f / sqrtf((float) S_v);
                    if (fabsf(sc_val - expected_sc) > 1e-5f) { return false; }
                    // Verify rep is pure repeat-interleave: [S_v, 1, H_k, T*B] -> [S_v, rep_factor, H_k, T*B]
                    if (r0->ne[0] != S_v || r0->ne[1] != 1 || r0->ne[2] != base->ne[1] ||
                        rep->ne[0] != S_v || rep->ne[2] != base->ne[1] ||
                        rep->ne[1] * base->ne[1] != src_v->ne[1]) {
                        return false;
                    }
                    // Verify all intermediate nodes lie in [i, gdn_idx) and have allowed use_count
                    const ggml_tensor * chain[5] = { rn, sc, r0, rep, t };
                    for (int c = 0; c < 5; ++c) {
                        int pos = -1;
                        for (int k = i; k < gdn_idx; ++k) {
                            if (cgraph->nodes[k] == chain[c]) { pos = k; break; }
                        }
                        if (pos < 0 || (chain[c]->flags & GGML_TENSOR_FLAG_OUTPUT)) { return false; }
                        const int uc = ggml_node_get_use_count(cgraph, pos);
                        const int max_uc = (c == 4 && allow_extra_final_use) ? 2 : 1;
                        if (uc < 1 || uc > max_uc) { return false; }
                        if (c == 4) { final_uses_out = uc; }
                    }
                    float rms_eps = 0.0f;
                    memcpy(&rms_eps, rn->op_params, sizeof(float));
                    base_out = base;
                    eps_out  = rms_eps * (float) S_v;
                    return true;
                };
                const ggml_tensor * q_base = nullptr;
                const ggml_tensor * k_base = nullptr;
                float q_eps = 0.0f, k_eps = 0.0f;
                int q_uses = 0, k_uses = 0;
                if (unwrap_l2_rep(gdn->src[0], q_base, q_eps, false, q_uses) &&
                    unwrap_l2_rep(gdn->src[1], k_base, k_eps, gdn->src[6] != nullptr, k_uses) &&
                    q_eps > 0.0f && fabsf(q_eps - k_eps) <= 1e-9f &&
                    ggml_are_same_shape(q_base, k_base) && ggml_are_same_stride(q_base, k_base)) {
                    // Verify every node in [i, gdn_idx) is either in the q/k chain or a pure VIEW/RESHAPE noop
                    bool all_safe = true;
                    for (int k = i; k < gdn_idx; ++k) {
                        const ggml_op op = cgraph->nodes[k]->op;
                        if (op == GGML_OP_VIEW || op == GGML_OP_RESHAPE) { continue; }
                        const ggml_tensor * t = cgraph->nodes[k];
                        const ggml_tensor * qt = gdn->src[0];
                        const ggml_tensor * kt = gdn->src[1];
                        const bool in_q = (t == qt || t == qt->src[0] || t == qt->src[0]->src[0] || t == qt->src[0]->src[0]->src[0] || t == qt->src[0]->src[0]->src[0]->src[0]);
                        const bool in_k = (t == kt || t == kt->src[0] || t == kt->src[0]->src[0] || t == kt->src[0]->src[0]->src[0] || t == kt->src[0]->src[0]->src[0]->src[0]);
                        if (!in_q && !in_k) { all_safe = false; break; }
                    }
                    if (all_safe) {
                        ggml_cuda_gated_delta_net_fused_cache cache;
                        const int cache_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, gdn_idx, cache);
                        if (cache_skip > 0 && (k_uses == 1 || cache.in_dst[0] != nullptr)) {
                            cache.q_override        = q_base;
                            cache.k_override        = k_base;
                            cache.l2_eps            = q_eps;
                            cache.repeat_interleave = true;
                            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, gdn, cache);
                            return (gdn_idx - i) + cache_skip;
                        }
                    }
                }
            }
        }
    }

    // Gated RMSNorm fusion: RMS_NORM -> MUL(w) -> [RESHAPE(z)] -> UNARY(SILU) -> MUL
    if (node->op == GGML_OP_RMS_NORM && i + 3 < cgraph->n_nodes) {
        const bool has_reshape = (i + 4 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_RESHAPE);
        const int  silu_idx    = has_reshape ? i + 3 : i + 2;
        const int  mul2_idx    = has_reshape ? i + 4 : i + 3;
        const int  n_nodes     = has_reshape ? 5 : 4;
        const ggml_op ops5[5]  = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_MUL };
        const ggml_op ops4[4]  = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
        if (ggml_can_fuse_subgraph(cgraph, i, n_nodes, has_reshape ? ops5 : ops4, &mul2_idx, 1)) {
            ggml_tensor *       norm_node = cgraph->nodes[i];
            const ggml_tensor * mul1_node = cgraph->nodes[i + 1];
            const ggml_tensor * silu_node = cgraph->nodes[silu_idx];
            ggml_tensor *       mul2_node = cgraph->nodes[mul2_idx];
            const ggml_unary_op uop = ggml_get_unary_op(silu_node);
            if (uop == GGML_UNARY_OP_SILU || uop == GGML_UNARY_OP_SIGMOID) {
                const ggml_tensor * x = norm_node->src[0];
                const ggml_tensor * w = (mul1_node->src[0] == norm_node) ? mul1_node->src[1] :
                                        (mul1_node->src[1] == norm_node) ? mul1_node->src[0] : nullptr;
                const ggml_tensor * g = silu_node->src[0];
                const bool wired = (mul2_node->src[0] == mul1_node && mul2_node->src[1] == silu_node) ||
                                   (mul2_node->src[1] == mul1_node && mul2_node->src[0] == silu_node);
                if (w != nullptr && wired &&
                    x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
                    g->type == GGML_TYPE_F32 && mul2_node->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(x) && ggml_is_contiguous(w) &&
                    ggml_is_contiguous(g) && ggml_is_contiguous(mul2_node) &&
                    ggml_are_same_shape(x, g) && ggml_are_same_shape(x, mul2_node) &&
                    w->ne[0] == x->ne[0] && w->ne[1] == 1 && w->ne[2] == 1 && w->ne[3] == 1 &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_nodes, &mul2_idx, 1)) {
                    ggml_cuda_op_rms_norm_gated_fused(*cuda_ctx, norm_node, w, g, mul2_node, uop == GGML_UNARY_OP_SIGMOID);
                    return n_nodes - 1;
                }
            }
        }
    }

    // Pre-add residual + RMS_NORM + MUL dual-output fusion:
    // res = a + b (kept alive for downstream residual); out = rms_norm(res, eps) * w.
    if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes) {
        const ggml_op ops[3] = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
        const int outputs[2] = { i, i + 2 };
        if (ggml_can_fuse_subgraph(cgraph, i, 3, ops, outputs, 2)) {
            ggml_tensor * add_node  = cgraph->nodes[i];
            ggml_tensor * norm_node = cgraph->nodes[i + 1];
            ggml_tensor * mul_node  = cgraph->nodes[i + 2];
            const ggml_tensor * a   = add_node->src[0];
            const ggml_tensor * b   = add_node->src[1];
            const ggml_tensor * w   = (mul_node->src[0] == norm_node) ? mul_node->src[1] :
                                      (mul_node->src[1] == norm_node) ? mul_node->src[0] : nullptr;
            if (norm_node->src[0] == add_node && w != nullptr &&
                a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                add_node->type == GGML_TYPE_F32 && norm_node->type == GGML_TYPE_F32 &&
                mul_node->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(a, b) && ggml_are_same_shape(a, add_node) &&
                ggml_is_contiguous(a) && ggml_is_contiguous(b) &&
                ggml_is_contiguous(add_node) && ggml_is_contiguous(mul_node) && ggml_is_contiguous(w) &&
                w->ne[0] == add_node->ne[0] && w->ne[1] == 1 && w->ne[2] == 1 && w->ne[3] == 1) {
                ggml_cuda_op_add_rms_norm_mul_fused(*cuda_ctx, add_node, norm_node, mul_node);
                return 2;
            }
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds (and multi-col MMVQ indexes bias with dst's stride_col_dst)
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]) ||
                                           (up_n->ne[1] > 1 && (!ggml_are_same_stride(gate_bias_n, gate_bias_tensor) ||
                                                                !ggml_are_same_stride(up_bias_n, up_bias_tensor))))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up_n->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1  = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (scaled_mm) {
        return 0;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(bias_node->src[0], bias_node->src[1]) ||
                                       (mm_node->ne[1] > 1 && !ggml_are_same_stride(bias_node, bias_tensor)))) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat + scale (when MMVQ handles the matvec, ncols_dst <= 4, and scale bias == 0)
    if (ggml_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_SCALE })) {
        ggml_tensor * mm_node    = cgraph->nodes[i];
        ggml_tensor * scale_node = cgraph->nodes[i + 1];
        if (scale_node->src[0] == mm_node &&
            ggml_get_op_params_f32(scale_node, 1) == 0.0f &&
            mm_node->ne[1] <= 4 &&
            ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.out_scale = ggml_get_op_params_f32(scale_node, 0);
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, mm_node->src[0], mm_node->src[1], mm_node->src[2], scale_node, &fusion_data);
            return 1;
        }
    }

    // Horizontal multi-output sibling MUL_MAT fusion (wqkv+wqkv_gate, wq+wk+wv)
    if (!cuda_ctx->in_concurrent_event) {
        const int multi_n = ggml_cuda_match_multi_mmvq(cgraph, i, /*check_runtime=*/ true);
        if (multi_n >= 2) {
            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.multi_n = multi_n;
            for (int k = 0; k < multi_n; ++k) {
                fusion_data.multi_src0[k] = cgraph->nodes[i + k]->src[0];
                fusion_data.multi_dst[k]  = cgraph->nodes[i + k];
            }
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, node->src[0], node->src[1], nullptr, node, &fusion_data);
            return multi_n - 1;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 3], nullptr);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, nullptr, cgraph->nodes[i + 1], nullptr);
        return 1;
    }

    // Fused DSV4_HC_PRE -> RMS_NORM -> MUL (+ inline Q8_1 on normalized output)
    if (node->op == GGML_OP_DSV4_HC_PRE && i + 2 < cgraph->n_nodes &&
        cgraph->nodes[i + 1]->op == GGML_OP_RMS_NORM &&
        cgraph->nodes[i + 2]->op == GGML_OP_MUL) {
        const ggml_op ops[3] = { GGML_OP_DSV4_HC_PRE, GGML_OP_RMS_NORM, GGML_OP_MUL };
        const int out_idx = i + 2;
        const ggml_tensor * rn  = cgraph->nodes[i + 1];
        ggml_tensor * mul = cgraph->nodes[i + 2];
        const ggml_tensor * nw  = (mul->src[0] == rn) ? mul->src[1] : (mul->src[1] == rn ? mul->src[0] : nullptr);
        if (rn->src[0] == node && nw != nullptr &&
            node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 &&
            node->type == GGML_TYPE_F32 && rn->type == GGML_TYPE_F32 &&
            mul->type == GGML_TYPE_F32 && nw->type == GGML_TYPE_F32 &&
            node->src[0]->nb[0] == sizeof(float) && ggml_is_contiguous(mul) &&
            nw->ne[0] == node->ne[0] && nw->ne[1] == 1 && nw->ne[2] == 1 && nw->ne[3] == 1 &&
            ggml_is_contiguous(nw) &&
            ggml_can_fuse_subgraph(cgraph, i, 3, ops, &out_idx, 1) &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, &out_idx, 1)) {
            ggml_cuda_op_dsv4_hc_pre_rms_norm_mul(*cuda_ctx, node, rn, mul);
            return 2;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    {
        ggml_cuda_dsv4_hc_post_norm_match m;
        if (ggml_cuda_match_dsv4_hc_post_rms_norm(cgraph, i, /*check_runtime=*/ true, m)) {
            ggml_cuda_op_dsv4_hc_post_rms_norm(*cuda_ctx,
                    cgraph->nodes[m.post_idx],
                    cgraph->nodes[m.norm_idx],
                    m.mul_idx >= 0 ? cgraph->nodes[m.mul_idx] : nullptr,
                    m.gate_in >= 0 ? cgraph->nodes[m.gate_in] : nullptr,
                    m.gate_out >= 0 ? cgraph->nodes[m.gate_out] : nullptr,
                    m.flat_norm);
            return m.last_idx - i;
        }
    }

    if (const int n_ass = ggml_cuda_match_affine_sigmoid_scale(cgraph, i, /*check_runtime=*/ true)) {
        ggml_tensor * post_scale = cgraph->nodes[i + n_ass - 1];
        if (i + n_ass < cgraph->n_nodes && cgraph->nodes[i + n_ass]->op == GGML_OP_DSV4_HC_COMB) {
            ggml_tensor * comb = cgraph->nodes[i + n_ass];
            const ggml_tensor * mul_n = cgraph->nodes[i];
            const ggml_tensor * add_n = cgraph->nodes[i + n_ass - 3];
            const ggml_tensor * x_v   = mul_n->src[0];
            const ggml_tensor * s_v   = mul_n->src[1];
            const ggml_tensor * b_v   = (add_n->src[0] == mul_n) ? add_n->src[1] : add_n->src[0];
            if (x_v && s_v && b_v &&
                x_v->view_src == comb->src[0] && x_v->view_offs == 4 * sizeof(float) && x_v->ne[0] == 4 &&
                s_v->view_src == comb->src[1] && s_v->view_offs == 1 * sizeof(float) && s_v->ne[0] == 1 &&
                b_v->view_src == comb->src[2] && b_v->view_offs == 4 * sizeof(float) && b_v->ne[0] == 4 &&
                post_scale->ne[0] == 4 && post_scale->ne[1] == comb->ne[2] && post_scale->ne[2] == 1 && post_scale->ne[3] == 1) {
                const int outs_cp[2] = { i + n_ass - 1, i + n_ass };
                if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ass + 1, outs_cp, 2)) {
                    ggml_cuda_op_dsv4_hc_comb(*cuda_ctx, comb, post_scale);
                    return n_ass;
                }
            }
        }
        if (i + n_ass + 2 < cgraph->n_nodes &&
            cgraph->nodes[i + n_ass]->op == GGML_OP_DSV4_HC_PRE &&
            cgraph->nodes[i + n_ass + 1]->op == GGML_OP_RMS_NORM &&
            cgraph->nodes[i + n_ass + 2]->op == GGML_OP_MUL) {
            const ggml_tensor * pre = cgraph->nodes[i + n_ass];
            const ggml_tensor * rn  = cgraph->nodes[i + n_ass + 1];
            ggml_tensor * mul       = cgraph->nodes[i + n_ass + 2];
            const ggml_tensor * nw  = (mul->src[0] == rn) ? mul->src[1] : (mul->src[1] == rn ? mul->src[0] : nullptr);
            if (pre->src[1] == post_scale && rn->src[0] == pre && nw != nullptr &&
                ggml_get_op_params_i32(pre, 1) == 0 &&
                pre->src[0]->type == GGML_TYPE_F32 && pre->type == GGML_TYPE_F32 &&
                rn->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 && nw->type == GGML_TYPE_F32 &&
                pre->src[0]->nb[0] == sizeof(float) && ggml_is_contiguous(mul) &&
                nw->ne[0] == pre->ne[0] && nw->ne[1] == 1 && nw->ne[2] == 1 && nw->ne[3] == 1 &&
                ggml_is_contiguous(nw)) {
                const ggml_op ops7[7] = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_PRE, GGML_OP_RMS_NORM, GGML_OP_MUL };
                const ggml_op ops8[8] = { GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_PRE, GGML_OP_RMS_NORM, GGML_OP_MUL };
                const int out_idx = i + n_ass + 2;
                if (ggml_can_fuse_subgraph(cgraph, i, n_ass + 3, n_ass == 5 ? ops8 : ops7, &out_idx, 1) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ass + 3, &out_idx, 1)) {
                    ggml_cuda_op_dsv4_hc_pre_rms_norm_mul(*cuda_ctx, pre, rn, mul,
                            cgraph->nodes[i], cgraph->nodes[i + n_ass - 3], post_scale);
                    return n_ass + 2;
                }
            }
        }
        ggml_cuda_op_affine_sigmoid_scale(*cuda_ctx, cgraph->nodes[i], cgraph->nodes[i + n_ass - 3], post_scale);
        return n_ass - 1;
    }

    if (node->op == GGML_OP_CONCAT) {
        ggml_cuda_softmax_pool_indexed_match sp_idx;
        if (ggml_cuda_match_softmax_pool_dim1_indexed(cgraph, i, /*check_runtime=*/ true, sp_idx)) {
            ggml_cuda_op_softmax_pool_dim1_indexed(*cuda_ctx,
                    sp_idx.v_base, sp_idx.v_cur, sp_idx.s_base, sp_idx.s_cur,
                    sp_idx.idxs, sp_idx.dst,
                    sp_idx.D, sp_idx.R_half, sp_idx.B,
                    sp_idx.pad_v, sp_idx.pad_s, sp_idx.split_overlap);
            return sp_idx.node_count - 1;
        }
    }

    if (node->op == GGML_OP_GET_ROWS) {
        ggml_cuda_gather_scatter_match gs;
        if (ggml_cuda_match_gather_scatter_rows(cgraph, i, /*check_runtime=*/ true, gs)) {
            ggml_cuda_op_gather_scatter_rows(*cuda_ctx,
                    gs.src0, gs.dst0, gs.sidx0, gs.didx0,
                    gs.src1, gs.dst1, gs.sidx1, gs.didx1);
            return gs.node_count - 1;
        }
        if (i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_ADD) {
            static constexpr ggml_op ops2[2] = { GGML_OP_GET_ROWS, GGML_OP_ADD };
            const int out_idx = i + 1;
            if (ggml_can_fuse_subgraph(cgraph, i, 2, ops2, &out_idx, 1)) {
                const ggml_tensor * table = node->src[0];
                const ggml_tensor * idxs  = node->src[1];
                ggml_tensor *       add   = cgraph->nodes[i + 1];
                const ggml_tensor * other = (add->src[0] == node) ? add->src[1] : (add->src[1] == node ? add->src[0] : nullptr);
                if (table && idxs && other &&
                    table->type == GGML_TYPE_F32 && other->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 &&
                    idxs->type == GGML_TYPE_I32 && table->nb[0] == sizeof(float) &&
                    ggml_is_contiguous(idxs) && ggml_is_contiguous(other) && ggml_is_contiguous(add) &&
                    ggml_are_same_shape(node, other) && ggml_are_same_shape(node, add) &&
                    add->ne[2] == 1 && add->ne[3] == 1 && table->ne[2] == 1 && table->ne[3] == 1 &&
                    idxs->ne[1] == 1 && idxs->ne[2] == 1 && idxs->ne[3] == 1 &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, &out_idx, 1)) {
                    ggml_cuda_op_get_rows_add(*cuda_ctx, table, idxs, other, add);
                    return 1;
                }
            }
        }
    }

    if (node->op == GGML_OP_CONT && i + 1 < cgraph->n_nodes &&
        cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT &&
        ggml_can_fuse(cgraph, i, { GGML_OP_CONT, GGML_OP_MUL_MAT })) {
        const ggml_tensor * src = node->src[0];
        ggml_tensor *       mm  = cgraph->nodes[i + 1];
        const int out_idx = i + 1;
        if (src && mm->src[1] == node && node->type == src->type &&
            ggml_is_contiguous(src) && ggml_nbytes(node) == ggml_nbytes(src) &&
            ggml_get_src_scale(mm, 0) == nullptr &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, &out_idx, 1)) {
            ggml_tensor fake_src1 = *node;
            fake_src1.data = src->data;
            ggml_cuda_mul_mat(*cuda_ctx, mm->src[0], &fake_src1, mm);
            return 1;
        }
        const size_t ts_src = src ? ggml_type_size(src->type) : 0;
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const bool bad_pad = ggml_backend_buffer_get_usage(mm->src[0]->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(mm->src[0]) != ggml_backend_buffer_get_alloc_size(mm->src[0]->buffer, mm->src[0]) && mm->src[0]->view_src;
        if (src && mm->src[1] == node && node->type == src->type &&
            (src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_BF16) && mm->type == GGML_TYPE_F32 &&
            src->nb[0] == ts_src && src->ne[3] == 1 && node->ne[2] == 1 && node->ne[3] == 1 &&
            node->ne[0] == src->ne[0] * src->ne[1] && node->ne[1] == src->ne[2] &&
            ggml_is_contiguous(node) && (src->ne[0] % QK8_1) == 0 &&
            node->ne[0] == GGML_PAD(node->ne[0], MATRIX_ROW_PADDING) &&
            ggml_get_src_scale(mm, 0) == nullptr && !bad_pad &&
            !ggml_cuda_should_use_mmq_few(mm->src[0], node, nullptr, mm, cc) &&
            ggml_cuda_should_use_mmvq(mm->src[0]->type, cc, node->ne[1]) &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, &out_idx, 1)) {
            const size_t q8_nbytes = (size_t) node->ne[1] * (size_t) node->ne[0] * sizeof(block_q8_1) / QK8_1;
            const int slot = cuda_ctx->pick_q8_1_cache_slot(node->data);
            if (void * cbuf = cuda_ctx->ensure_q8_1_cache_buf(q8_nbytes, cuda_ctx->stream(), slot)) {
                quantize_row_q8_1_cuda(src->data, src->type, cbuf,
                        src->ne[0], src->nb[1] / ts_src, src->nb[2] / ts_src, src->nb[3] / ts_src,
                        src->ne[0], src->ne[1], src->ne[2], 1, cuda_ctx->stream());
                auto & c = cuda_ctx->q8_1_cache[cuda_ctx->curr_stream_no][slot];
                c.src_data = node->data; c.src_nbytes = ggml_nbytes(node); c.src_type = node->type;
                c.ne10 = node->ne[0]; c.ne11 = node->ne[1]; c.ne12 = 1; c.ne13 = 1;
                c.s11 = node->nb[1] / ts_src; c.s12 = node->nb[2] / ts_src; c.s13 = node->nb[3] / ts_src;
                c.ne10_padded = node->ne[0]; c.flat_ne = node->ne[0] * node->ne[1];
                c.valid = true; c.populated_in_op = false;
                cuda_ctx->q8_1_cache_mru[cuda_ctx->curr_stream_no] = slot;
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, mm->src[0], node, nullptr, mm);
                return 1;
            }
        }
    }

    {
        const ggml_tensor * sp_val = nullptr;
        const ggml_tensor * sp_scr = nullptr;
        if (ggml_cuda_match_softmax_pool_dim1(cgraph, i, /*check_runtime=*/ true, sp_val, sp_scr)) {
            ggml_cuda_op_softmax_pool_dim1(*cuda_ctx, sp_val, sp_scr, cgraph->nodes[i + 8]);
            return 8;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 1]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    return 0;
}

void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    ggml_cuda_set_device(cuda_ctx->device);
    // Hoist intervening weight VIEW out from between gate_exps (MUL_MAT_ID) and up_exps (MUL_MAT_ID) + GLU
    for (int i = 0; i + 3 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT_ID &&
            cgraph->nodes[i + 1]->op == GGML_OP_VIEW &&
            cgraph->nodes[i + 2]->op == GGML_OP_MUL_MAT_ID &&
            cgraph->nodes[i + 3]->op == GGML_OP_GLU &&
            cgraph->nodes[i + 1]->view_src != cgraph->nodes[i]) {
            std::swap(cgraph->nodes[i], cgraph->nodes[i + 1]);
            i += 2;
        }
    }
    for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                continue;
            }
            // Group both outputs before allocation so the shared result cannot alias intervening nodes.
            std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
            ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
            params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
            params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
            i += 5;
            break;
        }
    }
    // Also pull mixed-quant shared-expert gate+up+GLU right after routed gate+up+GLU so down_shexp can pair with down_exps
    // and moe_weighted_reduction becomes contiguous with the FFN Mega-Epilogue.
    for (int i = 0; i + 6 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID ||
            cgraph->nodes[i + 1]->op != GGML_OP_MUL_MAT_ID ||
            cgraph->nodes[i + 2]->op != GGML_OP_GLU) {
            continue;
        }
        int d = i + 3;
        while (d < cgraph->n_nodes && d <= i + 5 && cgraph->nodes[d]->op == GGML_OP_VIEW) {
            ++d;
        }
        if (d >= cgraph->n_nodes || cgraph->nodes[d]->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        const int j_lim = std::min(cgraph->n_nodes - 2, d + 48);
        for (int j = d + 1; j < j_lim; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT &&
                cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT &&
                cgraph->nodes[j + 2]->op == GGML_OP_GLU &&
                !cgraph->nodes[j + 2]->view_src &&
                ((cgraph->nodes[j + 2]->src[0] == cgraph->nodes[j] && cgraph->nodes[j + 2]->src[1] == cgraph->nodes[j + 1]) ||
                 (cgraph->nodes[j + 2]->src[0] == cgraph->nodes[j + 1] && cgraph->nodes[j + 2]->src[1] == cgraph->nodes[j])) &&
                cgraph->nodes[j]->src[1] == cgraph->nodes[j + 1]->src[1]) {
                bool dep = false;
                for (int t = 0; t < 2 && !dep; ++t) {
                    const ggml_tensor * st = cgraph->nodes[j + t];
                    for (int k = i + 3; k < j && !dep; ++k) {
                        const ggml_tensor * nk = cgraph->nodes[k];
                        if (nk == st->view_src) { dep = true; break; }
                        for (int si = 0; si < GGML_MAX_SRC; ++si) {
                            if (st->src[si] == nk) { dep = true; break; }
                        }
                    }
                }
                if (!dep) {
                    std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
                    i += 5;
                }
                break;
            }
        }
    }
    // Batch-size-independent reorder: pull ffn_down_shexp (MUL_MAT) right after ffn_down_exps (MUL_MAT_ID)
    for (int i = 0; i + 2 < cgraph->n_nodes; ++i) {
        const ggml_tensor * r = cgraph->nodes[i];
        if (r->op != GGML_OP_MUL_MAT_ID || !r->src[0] || !r->src[1] || r->ne[3] != 1) {
            continue;
        }
        // Skip gate+up MUL_MAT_ID pairs (followed by MUL_MAT_ID / GLU / ADD_ID, or preceded by MUL_MAT_ID)
        if (cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT_ID ||
            cgraph->nodes[i + 1]->op == GGML_OP_GLU ||
            cgraph->nodes[i + 1]->op == GGML_OP_ADD_ID ||
            (i > 0 && cgraph->nodes[i - 1]->op == GGML_OP_MUL_MAT_ID)) {
            continue;
        }
        const int j_lim = std::min(cgraph->n_nodes, i + 48);
        for (int j = i + 1; j < j_lim; ++j) {
            const ggml_tensor * s = cgraph->nodes[j];
            if (s->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (s->op != GGML_OP_MUL_MAT || !s->src[0] || !s->src[1]) {
                continue;
            }
            if (j + 1 < cgraph->n_nodes &&
                (cgraph->nodes[j + 1]->op == GGML_OP_GLU ||
                 (cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT && j + 2 < cgraph->n_nodes && cgraph->nodes[j + 2]->op == GGML_OP_GLU))) {
                continue;
            }
            const ggml_tensor * rw = r->src[0];
            const ggml_tensor * sw = s->src[0];
            if (sw->ne[1] != rw->ne[1] || !ggml_is_matrix(sw)) {
                continue;
            }
            bool dep_in_between = false;
            for (int k = i + 1; k < j && !dep_in_between; ++k) {
                const ggml_tensor * nk = cgraph->nodes[k];
                if (nk == s->view_src) {
                    dep_in_between = true;
                    break;
                }
                for (int si = 0; si < GGML_MAX_SRC; ++si) {
                    if (s->src[si] && nk == s->src[si]) {
                        dep_in_between = true;
                        break;
                    }
                }
            }
            if (!dep_in_between) {
                if (j > i + 1) {
                    std::rotate(cgraph->nodes + i + 1, cgraph->nodes + j, cgraph->nodes + j + 1);
                }
                if (sw->ne[0] == rw->ne[0] && s->src[1]->ne[0] == r->src[1]->ne[0] &&
                    ((sw->type == rw->type && sw->nb[1] == rw->nb[1]) ||
                     ((rw->type == GGML_TYPE_Q2_K || rw->type == GGML_TYPE_Q3_K) && sw->type == GGML_TYPE_Q4_K) ||
                     ((rw->type == GGML_TYPE_Q2_K || rw->type == GGML_TYPE_Q3_K || rw->type == GGML_TYPE_Q4_K) && (sw->type == GGML_TYPE_Q5_K || sw->type == GGML_TYPE_Q6_K)) ||
                     ((rw->type == GGML_TYPE_Q2_K || rw->type == GGML_TYPE_Q3_K || rw->type == GGML_TYPE_Q4_K || rw->type == GGML_TYPE_Q6_K || rw->type == GGML_TYPE_MXFP4) && sw->type == GGML_TYPE_Q8_0))) {
                    add_alloc_deps(i, i + 1);
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[i + 1]);
                }
                i += 1;
            }
            break;
        }
    }
    // Sink values branch immediately before scores branch of dim-1 weighted softmax-pool
    // (unlocks Form A 15-node, Form B 35-node, and plain 9-node softmax_pool_dim1 + exposes sibling wkv/wgate)
    for (int j = 4; j + 6 < cgraph->n_nodes; ++j) {
        if (cgraph->nodes[j]->op != GGML_OP_PERMUTE || cgraph->nodes[j + 1]->op != GGML_OP_CONT ||
            cgraph->nodes[j + 2]->op != GGML_OP_SOFT_MAX || cgraph->nodes[j + 3]->op != GGML_OP_MUL ||
            cgraph->nodes[j + 4]->op != GGML_OP_SUM_ROWS || cgraph->nodes[j + 5]->op != GGML_OP_PERMUTE ||
            cgraph->nodes[j + 6]->op != GGML_OP_CONT) {
            continue;
        }
        const ggml_tensor * c1  = cgraph->nodes[j + 1];
        const ggml_tensor * sm  = cgraph->nodes[j + 2];
        const ggml_tensor * mul = cgraph->nodes[j + 3];
        if (c1->src[0] != cgraph->nodes[j] || sm->src[0] != c1) {
            continue;
        }
        const ggml_tensor * c0 = (mul->src[0] == sm) ? mul->src[1] : (mul->src[1] == sm ? mul->src[0] : nullptr);
        if (!c0 || c0->op != GGML_OP_CONT || !c0->src[0] || c0->src[0]->op != GGML_OP_PERMUTE) {
            continue;
        }
        int blen = 2;
        if (j >= 13 && cgraph->nodes[j - 13]->op == GGML_OP_CONCAT && cgraph->nodes[j - 11]->op == GGML_OP_FILL &&
            cgraph->nodes[j - 8]->op == GGML_OP_GET_ROWS && cgraph->nodes[j - 1]->op == GGML_OP_CONCAT &&
            cgraph->nodes[j]->src[0] == cgraph->nodes[j - 1]) {
            blen = 15;
        } else if (j >= 3 && cgraph->nodes[j - 3]->op == GGML_OP_CONCAT && cgraph->nodes[j - 2]->op == GGML_OP_GET_ROWS &&
                   cgraph->nodes[j - 1]->op == GGML_OP_RESHAPE && cgraph->nodes[j]->src[0] == cgraph->nodes[j - 1]) {
            blen = 5;
        }
        const int scr_start = j - (blen - 2);
        int c0_idx = -1;
        for (int k = scr_start - 1; k >= std::max(0, scr_start - 64); --k) {
            if (cgraph->nodes[k] == c0) {
                c0_idx = k;
                break;
            }
        }
        const int val_start = c0_idx - (blen - 1);
        const int val_end   = c0_idx + 1;
        if (c0_idx < 0 || val_start < 0 || val_end >= scr_start) {
            continue;
        }
        if ((blen == 15 || blen == 5) && cgraph->nodes[val_start]->op != GGML_OP_CONCAT) {
            continue;
        }
        bool dep = false;
        for (int k = val_end; k < scr_start && !dep; ++k) {
            const ggml_tensor * nk = cgraph->nodes[k];
            for (int v = val_start; v < val_end && !dep; ++v) {
                if (nk->view_src == cgraph->nodes[v]) { dep = true; break; }
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (nk->src[s] == cgraph->nodes[v]) { dep = true; break; }
                }
            }
        }
        if (!dep) {
            std::rotate(cgraph->nodes + val_start, cgraph->nodes + val_end, cgraph->nodes + scr_start);
        }
    }

    // Batch-size-independent sibling-MUL_MAT hoist: pull independent quantized MUL_MATs sharing src[1] and src[0]->type
    // adjacent so ggml_cuda_match_multi_mmvq fuses starved small projections (e.g. wq_a+wkv+attn_comp+indexer_proj).
    {
        auto is_multi_cand = [](const ggml_tensor * n) -> bool {
            if (!n || n->op != GGML_OP_MUL_MAT || !n->src[0] || !n->src[1] || n->view_src) {
                return false;
            }
            const ggml_tensor * s0 = n->src[0];
            const ggml_tensor * s1 = n->src[1];
            return ggml_is_quantized(s0->type) && s1->type == GGML_TYPE_F32 && n->type == GGML_TYPE_F32 &&
                   s0->op == GGML_OP_NONE &&
                   s0->ne[2] == 1 && s0->ne[3] == 1 && s1->ne[2] == 1 && s1->ne[3] == 1 &&
                   n->ne[2] == 1 && n->ne[3] == 1 && (s0->ne[1] % 8) == 0 &&
                   ggml_is_contiguous(s0) && ggml_is_contiguous(s1) && ggml_is_contiguous(n) &&
                   ggml_get_src_scale(n, 0) == nullptr && ggml_get_op_params_i32(n, 1) == GGML_HINT_NONE;
        };
        auto has_trailing_fusion = [&](int idx) -> bool {
            if (idx + 1 >= cgraph->n_nodes) { return false; }
            const ggml_tensor * cur = cgraph->nodes[idx];
            const ggml_tensor * nxt = cgraph->nodes[idx + 1];
            if ((nxt->op == GGML_OP_SCALE || nxt->op == GGML_OP_ADD || nxt->op == GGML_OP_GLU) &&
                (nxt->src[0] == cur || nxt->src[1] == cur)) {
                return true;
            }
            if (idx + 2 < cgraph->n_nodes && nxt->op == GGML_OP_MUL_MAT && cgraph->nodes[idx + 2]->op == GGML_OP_GLU) {
                const ggml_tensor * g = cgraph->nodes[idx + 2];
                if ((g->src[0] == cur && g->src[1] == nxt) || (g->src[0] == nxt && g->src[1] == cur)) {
                    return true;
                }
            }
            return false;
        };
        for (int i = 0; i + 2 < cgraph->n_nodes; ++i) {
            if (!is_multi_cand(cgraph->nodes[i]) || has_trailing_fusion(i)) {
                continue;
            }
            const ggml_tensor * n0 = cgraph->nodes[i];
            int grp_end = i + 1;
            while (grp_end < cgraph->n_nodes &&
                   grp_end - i < ggml_cuda_mm_fusion_args_device::GGML_CUDA_MM_MULTI_MAX &&
                   is_multi_cand(cgraph->nodes[grp_end]) && !has_trailing_fusion(grp_end) &&
                   cgraph->nodes[grp_end]->src[1] == n0->src[1] &&
                   cgraph->nodes[grp_end]->src[0]->type == n0->src[0]->type) {
                ++grp_end;
            }
            const int j_lim = std::min(cgraph->n_nodes, i + 48);
            for (int j = grp_end; j < j_lim && grp_end - i < ggml_cuda_mm_fusion_args_device::GGML_CUDA_MM_MULTI_MAX; ++j) {
                const ggml_tensor * nj = cgraph->nodes[j];
                if (!is_multi_cand(nj) || nj->src[1] != n0->src[1] || nj->src[0]->type != n0->src[0]->type ||
                    has_trailing_fusion(j)) {
                    continue;
                }
                bool dep = false;
                for (int k = grp_end; k < j && !dep; ++k) {
                    const ggml_tensor * nk = cgraph->nodes[k];
                    if (nk == nj->view_src) { dep = true; break; }
                    for (int si = 0; si < GGML_MAX_SRC; ++si) {
                        if (nj->src[si] && nk == nj->src[si]) { dep = true; break; }
                    }
                }
                if (!dep) {
                    std::rotate(cgraph->nodes + grp_end, cgraph->nodes + j, cgraph->nodes + j + 1);
                    ++grp_end;
                }
            }
            i = grp_end - 1;
        }
    }
    // Keep FFN Mega-Epilogue inputs (moe_experts, ffn_shexp, res_in) live until both outputs (res_add, norm_mul)
    for (int i = 0; i + 8 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL) {
            continue;
        }
        ggml_cuda_moe_weighted_reduction_match match;
        if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            continue;
        }
        int j = i + match.node_count;
        int v_end = j;
        while (v_end < cgraph->n_nodes && v_end < j + 16 && cgraph->nodes[v_end]->op == GGML_OP_VIEW) {
            ++v_end;
        }
        if (v_end > j && v_end + 2 < cgraph->n_nodes && cgraph->nodes[v_end]->op == GGML_OP_ADD &&
            (cgraph->nodes[v_end]->src[0] == match.dst || cgraph->nodes[v_end]->src[1] == match.dst)) {
            bool dep = false;
            for (int v = j; v < v_end && !dep; ++v) {
                const ggml_tensor * nv = cgraph->nodes[v];
                for (int k = i; k < j && !dep; ++k) {
                    const ggml_tensor * nk = cgraph->nodes[k];
                    if (nv->view_src == nk) { dep = true; break; }
                    for (int si = 0; si < GGML_MAX_SRC; ++si) {
                        if (nv->src[si] == nk) { dep = true; break; }
                    }
                }
            }
            if (!dep) {
                std::rotate(cgraph->nodes + i, cgraph->nodes + j, cgraph->nodes + v_end);
                i += (v_end - j);
                j = v_end;
            }
        }
        if (j + 6 < cgraph->n_nodes &&
            cgraph->nodes[j]->op == GGML_OP_MUL_MAT && cgraph->nodes[j]->ne[0] == 1 &&
            cgraph->nodes[j + 1]->op == GGML_OP_UNARY &&
            cgraph->nodes[j + 2]->op == GGML_OP_MUL &&
            cgraph->nodes[j + 3]->op == GGML_OP_ADD &&
            cgraph->nodes[j + 4]->op == GGML_OP_ADD &&
            cgraph->nodes[j + 5]->op == GGML_OP_RMS_NORM &&
            cgraph->nodes[j + 6]->op == GGML_OP_MUL) {
            add_alloc_deps(i, j + 4);
            add_alloc_deps(i, j + 6);
            i = j + 6;
        } else if (j + 2 < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_ADD) {
            ggml_cuda_dsv4_hc_post_norm_match m;
            if (ggml_cuda_match_dsv4_hc_post_rms_norm(cgraph, j + 1, /*check_runtime=*/ false, m) && m.flat_norm) {
                add_alloc_deps(i, m.post_idx);
                add_alloc_deps(i, m.last_idx);
                i = m.last_idx;
            }
        }
    }
    // Batch-size-independent reorder: pull SSM_CONV [+ SILU] right after CONCAT+VIEW+VIEW+CPY
    for (int i = 0; i + 4 < cgraph->n_nodes; ++i) {
        const ggml_tensor * cc = cgraph->nodes[i];
        if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0) {
            continue;
        }
        if (cgraph->nodes[i + 1]->op != GGML_OP_VIEW || cgraph->nodes[i + 1]->view_src != cc ||
            cgraph->nodes[i + 2]->op != GGML_OP_VIEW || cgraph->nodes[i + 3]->op != GGML_OP_CPY ||
            cgraph->nodes[i + 3]->src[0] != cgraph->nodes[i + 1] || cgraph->nodes[i + 3]->src[1] != cgraph->nodes[i + 2]) {
            continue;
        }
        const int j_lim = std::min(cgraph->n_nodes, i + 24);
        for (int j = i + 4; j < j_lim; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_SSM_CONV && cgraph->nodes[j]->src[0] == cc) {
                if (j > i + 4) {
                    const ggml_tensor * w = cgraph->nodes[j]->src[1];
                    bool w_in_between = false;
                    for (int k = i + 4; k < j; ++k) {
                        if (cgraph->nodes[k] == w) { w_in_between = true; break; }
                    }
                    if (!w_in_between) {
                        const int tail_len = (j + 1 < cgraph->n_nodes &&
                            cgraph->nodes[j + 1]->op == GGML_OP_UNARY &&
                            ggml_get_unary_op(cgraph->nodes[j + 1]) == GGML_UNARY_OP_SILU &&
                            cgraph->nodes[j + 1]->src[0] == cgraph->nodes[j]) ? 2 : 1;
                        std::rotate(cgraph->nodes + i + 4, cgraph->nodes + j, cgraph->nodes + j + tail_len);
                    }
                }
                break;
            }
        }
    }
    // Batch-size-independent reorder: pull TRANSPOSE+CONT+SSM_CONV[+SILU] right after replay GET_ROWS+CONCAT+VIEW+RESHAPE+VIEW+CPY
    for (int i = 0; i + 8 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_GET_ROWS || cgraph->nodes[i + 1]->op != GGML_OP_CONCAT ||
            ggml_get_op_params_i32(cgraph->nodes[i + 1], 0) != 1 || cgraph->nodes[i + 1]->src[0] != cgraph->nodes[i] ||
            cgraph->nodes[i + 2]->op != GGML_OP_VIEW || cgraph->nodes[i + 2]->view_src != cgraph->nodes[i + 1] ||
            cgraph->nodes[i + 3]->op != GGML_OP_RESHAPE || cgraph->nodes[i + 4]->op != GGML_OP_VIEW ||
            cgraph->nodes[i + 5]->op != GGML_OP_CPY ||
            cgraph->nodes[i + 5]->src[0] != cgraph->nodes[i + 2] || cgraph->nodes[i + 5]->src[1] != cgraph->nodes[i + 4]) {
            continue;
        }
        const ggml_tensor * cols = cgraph->nodes[i + 1];
        const int j_lim = std::min(cgraph->n_nodes - 2, i + 32);
        for (int j = i + 6; j < j_lim; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_TRANSPOSE && cgraph->nodes[j]->src[0] == cols &&
                cgraph->nodes[j + 1]->op == GGML_OP_CONT && cgraph->nodes[j + 1]->src[0] == cgraph->nodes[j] &&
                cgraph->nodes[j + 2]->op == GGML_OP_SSM_CONV && cgraph->nodes[j + 2]->src[0] == cgraph->nodes[j + 1]) {
                if (j > i + 6) {
                    const ggml_tensor * w = cgraph->nodes[j + 2]->src[1];
                    bool w_in_between = false;
                    for (int k = i + 6; k < j; ++k) {
                        if (cgraph->nodes[k] == w) { w_in_between = true; break; }
                    }
                    if (!w_in_between) {
                        const int tail_len = (j + 3 < cgraph->n_nodes &&
                            cgraph->nodes[j + 3]->op == GGML_OP_UNARY &&
                            ggml_get_unary_op(cgraph->nodes[j + 3]) == GGML_UNARY_OP_SILU &&
                            cgraph->nodes[j + 3]->src[0] == cgraph->nodes[j + 2]) ? 4 : 3;
                        std::rotate(cgraph->nodes + i + 6, cgraph->nodes + j, cgraph->nodes + j + tail_len);
                    }
                }
                break;
            }
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        // Keep inputs alive for replay GET_ROWS + CONCAT + CPY + CONT(TRANSPOSE) + SSM_CONV [+ SILU] fusion.
        if (cgraph->nodes[i]->op == GGML_OP_GET_ROWS && i + 8 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_CONCAT && cgraph->nodes[i + 2]->op == GGML_OP_VIEW &&
            cgraph->nodes[i + 3]->op == GGML_OP_RESHAPE && cgraph->nodes[i + 4]->op == GGML_OP_VIEW &&
            cgraph->nodes[i + 5]->op == GGML_OP_CPY && cgraph->nodes[i + 6]->op == GGML_OP_TRANSPOSE &&
            cgraph->nodes[i + 7]->op == GGML_OP_CONT && cgraph->nodes[i + 8]->op == GGML_OP_SSM_CONV &&
            cgraph->nodes[i + 8]->src[0] == cgraph->nodes[i + 7]) {
            const bool has_silu = (i + 9 < cgraph->n_nodes &&
                cgraph->nodes[i + 9]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(cgraph->nodes[i + 9]) == GGML_UNARY_OP_SILU &&
                cgraph->nodes[i + 9]->src[0] == cgraph->nodes[i + 8]);
            const int last = i + (has_silu ? 9 : 8);
            add_alloc_deps(i, last);
            i = last;
            continue;
        }
        // Keep inputs alive for CONCAT + state CPY + SSM_CONV [+ SILU] fusion.
        if (cgraph->nodes[i]->op == GGML_OP_CONCAT && i + 4 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_VIEW && cgraph->nodes[i + 2]->op == GGML_OP_VIEW &&
            cgraph->nodes[i + 3]->op == GGML_OP_CPY  && cgraph->nodes[i + 4]->op == GGML_OP_SSM_CONV &&
            cgraph->nodes[i + 4]->src[0] == cgraph->nodes[i]) {
            const bool has_silu = (i + 5 < cgraph->n_nodes &&
                cgraph->nodes[i + 5]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(cgraph->nodes[i + 5]) == GGML_UNARY_OP_SILU &&
                cgraph->nodes[i + 5]->src[0] == cgraph->nodes[i + 4]);
            const int last = i + (has_silu ? 5 : 4);
            add_alloc_deps(i, last);
            i = last;
            continue;
        }
        // Keep inputs alive for fused scalar MUL_MAT + SIGMOID + MUL [+ ADD].
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT &&
            cgraph->nodes[i]->ne[0] == 1 && cgraph->nodes[i]->ne[2] == 1 && cgraph->nodes[i]->ne[3] == 1 && i + 2 < cgraph->n_nodes) {
            const ggml_op ops7[7] = {
                GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
                GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL
            };
            const int outs7[2] = { i + 4, i + 6 };
            if (i + 6 < cgraph->n_nodes && ggml_can_fuse_subgraph(cgraph, i, 7, ops7, outs7, 2)) {
                params->add_alloc_dep(params->user_data, cgraph->nodes[i + 4], cgraph->nodes[i + 6]);
                add_alloc_deps(i, i + 6);
                i += 6;
                continue;
            }
            const ggml_op ops4[4] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
            const ggml_op ops3[3] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL };
            const int out4 = i + 3;
            const int out3 = i + 2;
            if (i + 3 < cgraph->n_nodes && ggml_can_fuse_subgraph(cgraph, i, 4, ops4, &out4, 1)) {
                add_alloc_deps(i, i + 3);
                i += 3;
                continue;
            }
            if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, &out3, 1)) {
                add_alloc_deps(i, i + 2);
                i += 2;
                continue;
            }
        }
        // Keep inputs alive for broadcast scalar sigmoid-gate + optional add fusion.
        if (cgraph->nodes[i]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i]) == GGML_UNARY_OP_SIGMOID &&
            cgraph->nodes[i]->ne[0] == 1 && cgraph->nodes[i]->ne[2] == 1 && cgraph->nodes[i]->ne[3] == 1 && i + 1 < cgraph->n_nodes) {
            const ggml_op ops3[3] = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
            const ggml_op ops2[2] = { GGML_OP_UNARY, GGML_OP_MUL };
            const int out3 = i + 2;
            const int out2 = i + 1;
            if (i + 2 < cgraph->n_nodes && ggml_can_fuse_subgraph(cgraph, i, 3, ops3, &out3, 1)) {
                add_alloc_deps(i, i + 2);
                i += 2;
                continue;
            }
            if (ggml_can_fuse_subgraph(cgraph, i, 2, ops2, &out2, 1)) {
                add_alloc_deps(i, i + 1);
                i += 1;
                continue;
            }
        }

        // Keep inputs and dual output alive for GDN beta+alpha gate (and fused beta/alpha + pre-delta L2_NORM + GDN) fusion.
        if (cgraph->nodes[i]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i]) == GGML_UNARY_OP_SIGMOID && i + 4 < cgraph->n_nodes) {
            const ggml_op ops[5] = { GGML_OP_UNARY, GGML_OP_CONT, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL };
            const int outputs[2] = { i, i + 4 };
            if (ggml_can_fuse_subgraph(cgraph, i, 5, ops, outputs, 2) &&
                ggml_get_unary_op(cgraph->nodes[i + 3]) == GGML_UNARY_OP_SOFTPLUS) {
                params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[i + 4]);
                int rn_start = i + 5;
                while (rn_start < cgraph->n_nodes && rn_start <= i + 9 &&
                       (cgraph->nodes[rn_start]->op == GGML_OP_RESHAPE || cgraph->nodes[rn_start]->op == GGML_OP_VIEW)) {
                    ++rn_start;
                }
                int gdn_idx = -1;
                if (rn_start < cgraph->n_nodes && cgraph->nodes[rn_start]->op == GGML_OP_RMS_NORM) {
                    for (int j = rn_start + 1; j < cgraph->n_nodes && j <= rn_start + 24; ++j) {
                        const ggml_op op = cgraph->nodes[j]->op;
                        if (op == GGML_OP_GATED_DELTA_NET) { gdn_idx = j; break; }
                        if (op != GGML_OP_RMS_NORM && op != GGML_OP_SCALE && op != GGML_OP_REPEAT &&
                            op != GGML_OP_RESHAPE && op != GGML_OP_VIEW) { break; }
                    }
                }
                if (gdn_idx > rn_start) {
                    add_alloc_deps(i, gdn_idx);
                    i = gdn_idx;
                    continue;
                }
                add_alloc_deps(i, i + 4);
                i += 4;
                continue;
            }
        }

        // Keep inputs alive for ssm_conv_state and ssm_conv_state_replay fusions so gallocr never aliases out over xin.
        if (cgraph->nodes[i]->op == GGML_OP_CONCAT && i + 4 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_VIEW && cgraph->nodes[i + 2]->op == GGML_OP_VIEW &&
            cgraph->nodes[i + 3]->op == GGML_OP_CPY && cgraph->nodes[i + 4]->op == GGML_OP_SSM_CONV) {
            const int end = (i + 5 < cgraph->n_nodes && cgraph->nodes[i + 5]->op == GGML_OP_UNARY &&
                             ggml_get_unary_op(cgraph->nodes[i + 5]) == GGML_UNARY_OP_SILU) ? (i + 5) : (i + 4);
            add_alloc_deps(i, end);
            i = end;
            continue;
        }
        if (cgraph->nodes[i]->op == GGML_OP_GET_ROWS && i + 8 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_CONCAT && cgraph->nodes[i + 2]->op == GGML_OP_VIEW &&
            cgraph->nodes[i + 3]->op == GGML_OP_RESHAPE && cgraph->nodes[i + 4]->op == GGML_OP_VIEW &&
            cgraph->nodes[i + 5]->op == GGML_OP_CPY && cgraph->nodes[i + 6]->op == GGML_OP_TRANSPOSE &&
            cgraph->nodes[i + 7]->op == GGML_OP_CONT && cgraph->nodes[i + 8]->op == GGML_OP_SSM_CONV) {
            const int end = (i + 9 < cgraph->n_nodes && cgraph->nodes[i + 9]->op == GGML_OP_UNARY &&
                             ggml_get_unary_op(cgraph->nodes[i + 9]) == GGML_UNARY_OP_SILU) ? (i + 9) : (i + 8);
            add_alloc_deps(i, end);
            i = end;
            continue;
        }

        // Keep inputs alive for Fused F32/BF16/Q8_0/Q4_K router MUL_MAT + [CPY] + topk_moe + [slot_map GET_ROWS].
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT &&
                cgraph->nodes[i]->src[0] &&
                (((cgraph->nodes[i]->src[0]->type == GGML_TYPE_F32 || cgraph->nodes[i]->src[0]->type == GGML_TYPE_BF16) && (cgraph->nodes[i]->src[0]->ne[1] == 256 || cgraph->nodes[i]->src[0]->ne[1] == 512)) ||
                 ((cgraph->nodes[i]->src[0]->type == GGML_TYPE_Q8_0 || cgraph->nodes[i]->src[0]->type == GGML_TYPE_Q4_K) &&
                  (cgraph->nodes[i]->src[0]->ne[1] == 256 || cgraph->nodes[i]->src[0]->ne[1] == 512))) &&
                cgraph->nodes[i]->src[1] && cgraph->nodes[i]->src[1]->ne[1] >= 1 && cgraph->nodes[i]->src[1]->ne[1] <= 8 &&
                i + 2 < cgraph->n_nodes) {
            const bool has_cpy_view = i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_VIEW && cgraph->nodes[i + 2]->op == GGML_OP_CPY &&
                cgraph->nodes[i + 2]->src[0] == cgraph->nodes[i];
            const bool has_cpy = !has_cpy_view && cgraph->nodes[i + 1]->op == GGML_OP_CPY && cgraph->nodes[i + 1]->src[0] == cgraph->nodes[i];
            const int  sm_idx  = has_cpy_view ? i + 3 : (has_cpy ? i + 2 : i + 1);
            if (sm_idx < cgraph->n_nodes &&
                    (cgraph->nodes[sm_idx]->op == GGML_OP_SOFT_MAX || cgraph->nodes[sm_idx]->op == GGML_OP_UNARY) &&
                    cgraph->nodes[sm_idx]->src[0] == cgraph->nodes[i]) {
                ggml_cuda_topk_moe_args args;
                if (ggml_cuda_topk_moe_fusion(cgraph, sm_idx, args) &&
                        !args.delayed_softmax && args.n_groups <= 0) {
                    int end = sm_idx + 1 + (args.sqrt_softplus ? 1 : 0) + (args.prob_bias ? 1 : 0) + 3 + (args.norm ? 5 : 0) + (args.scale ? 1 : 0);
                    if (end + 2 < cgraph->n_nodes && cgraph->nodes[end + 1]->op == GGML_OP_CONT &&
                            cgraph->nodes[end + 2]->op == GGML_OP_RESHAPE && end + 3 < cgraph->n_nodes &&
                            cgraph->nodes[end + 3]->op == GGML_OP_GET_ROWS) {
                        end += 3;
                    } else if (end + 2 < cgraph->n_nodes && cgraph->nodes[end + 1]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[end + 2]->op == GGML_OP_GET_ROWS) {
                        end += 2;
                    }
                    if (end < cgraph->n_nodes) {
                        add_alloc_deps(i, end);
                        i = end;
                        continue;
                    }
                }
            }
        }

        // Keep inputs alive for UNARY(SILU/SIGMOID/SOFTPLUS) + MUL fusion (including strided attn gate).
        if (cgraph->nodes[i]->op == GGML_OP_UNARY && i + 1 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
            (ggml_get_unary_op(cgraph->nodes[i]) == GGML_UNARY_OP_SILU ||
             ggml_get_unary_op(cgraph->nodes[i]) == GGML_UNARY_OP_SIGMOID ||
             ggml_get_unary_op(cgraph->nodes[i]) == GGML_UNARY_OP_SOFTPLUS) &&
            ggml_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL })) {
            add_alloc_deps(i, i + 1);
            i += 1;
            continue;
        }

        // Keep inputs alive for pre-delta L2_NORM + REPEAT + GATED_DELTA_NET fusion.
        if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM) {
            int gdn_idx = -1;
            for (int j = i + 1; j < cgraph->n_nodes && j <= i + 24; ++j) {
                const ggml_op op = cgraph->nodes[j]->op;
                if (op == GGML_OP_GATED_DELTA_NET) { gdn_idx = j; break; }
                if (op != GGML_OP_RMS_NORM && op != GGML_OP_SCALE && op != GGML_OP_REPEAT &&
                    op != GGML_OP_RESHAPE && op != GGML_OP_VIEW) { break; }
            }
            if (gdn_idx > i) {
                add_alloc_deps(i, gdn_idx);
                i = gdn_idx;
                continue;
            }
        }

        // Keep inputs alive for GDN alpha gate and gated RMSNorm fusions.
        if (cgraph->nodes[i]->op == GGML_OP_CONT && i + 3 < cgraph->n_nodes) {
            const ggml_op ops[4] = { GGML_OP_CONT, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL };
            if (ggml_can_fuse(cgraph, i, ops, 4) && ggml_get_unary_op(cgraph->nodes[i + 2]) == GGML_UNARY_OP_SOFTPLUS) {
                add_alloc_deps(i, i + 3);
                i += 3;
                continue;
            }
        }
        if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM && i + 3 < cgraph->n_nodes) {
            const bool has_reshape = (i + 4 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_RESHAPE);
            const int  silu_idx    = has_reshape ? i + 3 : i + 2;
            const int  mul2_idx    = has_reshape ? i + 4 : i + 3;
            const int  n_nodes     = has_reshape ? 5 : 4;
            const ggml_op ops5[5]  = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_MUL };
            const ggml_op ops4[4]  = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
            if (ggml_can_fuse_subgraph(cgraph, i, n_nodes, has_reshape ? ops5 : ops4, &mul2_idx, 1) &&
                (ggml_get_unary_op(cgraph->nodes[silu_idx]) == GGML_UNARY_OP_SILU ||
                 ggml_get_unary_op(cgraph->nodes[silu_idx]) == GGML_UNARY_OP_SIGMOID)) {
                add_alloc_deps(i, i + n_nodes - 1);
                i += n_nodes - 1;
                continue;
            }
        }

        // Keep inputs and dual residual output of ADD + RMS_NORM + MUL alive until MUL.
        if (cgraph->nodes[i]->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes) {
            const ggml_op ops[3] = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
            const int outputs[2] = { i, i + 2 };
            if (ggml_can_fuse_subgraph(cgraph, i, 3, ops, outputs, 2)) {
                ggml_tensor * add_node  = cgraph->nodes[i];
                ggml_tensor * norm_node = cgraph->nodes[i + 1];
                ggml_tensor * mul_node  = cgraph->nodes[i + 2];
                const ggml_tensor * a   = add_node->src[0];
                const ggml_tensor * b   = add_node->src[1];
                const ggml_tensor * w   = (mul_node->src[0] == norm_node) ? mul_node->src[1] :
                                          (mul_node->src[1] == norm_node) ? mul_node->src[0] : nullptr;
                if (norm_node->src[0] == add_node && w != nullptr &&
                    a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                    add_node->type == GGML_TYPE_F32 && norm_node->type == GGML_TYPE_F32 &&
                    mul_node->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
                    ggml_are_same_shape(a, b) && ggml_are_same_shape(a, add_node) &&
                    ggml_is_contiguous(a) && ggml_is_contiguous(b) &&
                    ggml_is_contiguous(add_node) && ggml_is_contiguous(mul_node) && ggml_is_contiguous(w) &&
                    w->ne[0] == add_node->ne[0] && w->ne[1] == 1 && w->ne[2] == 1 && w->ne[3] == 1) {
                    params->add_alloc_dep(params->user_data, add_node, mul_node);
                    add_alloc_deps(i, i + 2);
                    i += 2;
                    continue;
                }
            }
        }

        // Keep inputs and dual outputs of [SCALE -> SIGMOID -> SCALE ->] DSV4_HC_POST -> [RESHAPE] -> RMS_NORM [-> MUL] alive.
        {
            ggml_cuda_dsv4_hc_post_norm_match m;
            if (ggml_cuda_match_dsv4_hc_post_rms_norm(cgraph, i, /*check_runtime=*/ false, m)) {
                params->add_alloc_dep(params->user_data, cgraph->nodes[m.post_idx], cgraph->nodes[m.last_idx]);
                add_alloc_deps(i, m.last_idx);
                i = m.last_idx;
                continue;
            }
        }

        // Keep inputs of MUL -> [VIEW ->] ADD -> SIGMOID -> SCALE [-> DSV4_HC_COMB | -> DSV4_HC_PRE -> RMS_NORM -> MUL] alive.
        if (const int n_ass = ggml_cuda_match_affine_sigmoid_scale(cgraph, i, /*check_runtime=*/ false)) {
            if (i + n_ass < cgraph->n_nodes && cgraph->nodes[i + n_ass]->op == GGML_OP_DSV4_HC_COMB) {
                params->add_alloc_dep(params->user_data, cgraph->nodes[i + n_ass - 1], cgraph->nodes[i + n_ass]);
                add_alloc_deps(i, i + n_ass);
                i += n_ass;
            } else if (i + n_ass + 2 < cgraph->n_nodes &&
                cgraph->nodes[i + n_ass]->op == GGML_OP_DSV4_HC_PRE &&
                cgraph->nodes[i + n_ass + 1]->op == GGML_OP_RMS_NORM &&
                cgraph->nodes[i + n_ass + 2]->op == GGML_OP_MUL &&
                cgraph->nodes[i + n_ass]->src[1] == cgraph->nodes[i + n_ass - 1] &&
                cgraph->nodes[i + n_ass + 1]->src[0] == cgraph->nodes[i + n_ass]) {
                const ggml_op ops7[7] = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_PRE, GGML_OP_RMS_NORM, GGML_OP_MUL };
                const ggml_op ops8[8] = { GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_PRE, GGML_OP_RMS_NORM, GGML_OP_MUL };
                const int out_idx = i + n_ass + 2;
                if (ggml_can_fuse_subgraph(cgraph, i, n_ass + 3, n_ass == 5 ? ops8 : ops7, &out_idx, 1)) {
                    add_alloc_deps(i, i + n_ass + 2);
                    i += n_ass + 2;
                } else {
                    add_alloc_deps(i, i + n_ass - 1);
                    i += n_ass - 1;
                }
            } else {
                add_alloc_deps(i, i + n_ass - 1);
                i += n_ass - 1;
            }
            continue;
        }

        // Keep inputs of indexed dim-1 weighted softmax-pool alive until final CONT.
        if (cgraph->nodes[i]->op == GGML_OP_CONCAT) {
            ggml_cuda_softmax_pool_indexed_match sp_idx;
            if (ggml_cuda_match_softmax_pool_dim1_indexed(cgraph, i, /*check_runtime=*/ false, sp_idx)) {
                add_alloc_deps(i, i + sp_idx.node_count - 1);
                i += sp_idx.node_count - 1;
                continue;
            }
        }

        // Keep inputs of gather-scatter rows (GET_ROWS -> [VIEW] -> SET_ROWS) and GET_ROWS + ADD alive.
        if (cgraph->nodes[i]->op == GGML_OP_GET_ROWS) {
            ggml_cuda_gather_scatter_match gs;
            if (ggml_cuda_match_gather_scatter_rows(cgraph, i, /*check_runtime=*/ false, gs)) {
                add_alloc_deps(i, i + gs.node_count - 1);
                i += gs.node_count - 1;
                continue;
            }
            if (i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_ADD) {
                static constexpr ggml_op ops2[2] = { GGML_OP_GET_ROWS, GGML_OP_ADD };
                const int out_idx = i + 1;
                if (ggml_can_fuse_subgraph(cgraph, i, 2, ops2, &out_idx, 1)) {
                    add_alloc_deps(i, i + 1);
                    i += 1;
                    continue;
                }
            }
        }

        // Keep input of contiguous CONT + MUL_MAT alive until MUL_MAT (batch-size-independent).
        if (cgraph->nodes[i]->op == GGML_OP_CONT && i + 1 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT &&
            cgraph->nodes[i + 1]->src[1] == cgraph->nodes[i] &&
            cgraph->nodes[i]->src[0] && cgraph->nodes[i]->type == cgraph->nodes[i]->src[0]->type &&
            ggml_can_fuse(cgraph, i, { GGML_OP_CONT, GGML_OP_MUL_MAT })) {
            add_alloc_deps(i, i + 1);
            i += 1;
            continue;
        }

        // Keep inputs of dim-1 weighted softmax-pool alive until final CONT.
        {
            const ggml_tensor * sp_val = nullptr;
            const ggml_tensor * sp_scr = nullptr;
            if (ggml_cuda_match_softmax_pool_dim1(cgraph, i, /*check_runtime=*/ false, sp_val, sp_scr)) {
                add_alloc_deps(i, i + 8);
                i += 8;
                continue;
            }
        }

        // Keep inputs of DSV4_HC_PRE -> RMS_NORM -> MUL alive until MUL.
        if (cgraph->nodes[i]->op == GGML_OP_DSV4_HC_PRE && i + 2 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_RMS_NORM && cgraph->nodes[i + 2]->op == GGML_OP_MUL &&
            cgraph->nodes[i + 1]->src[0] == cgraph->nodes[i]) {
            const ggml_op ops[3] = { GGML_OP_DSV4_HC_PRE, GGML_OP_RMS_NORM, GGML_OP_MUL };
            const int out_idx = i + 2;
            if (ggml_can_fuse_subgraph(cgraph, i, 3, ops, &out_idx, 1)) {
                add_alloc_deps(i, i + 2);
                i += 2;
                continue;
            }
        }

        // Keep inputs of RMS_NORM -> [MUL -> RESHAPE ->] ROPE alive until ROPE.
        if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM) {
            if (i + 3 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                cgraph->nodes[i + 2]->op == GGML_OP_RESHAPE && cgraph->nodes[i + 3]->op == GGML_OP_ROPE &&
                ggml_cuda_should_fuse_rms_norm_mul_rope(cgraph->nodes[i], cgraph->nodes[i + 1], cgraph->nodes[i + 3], cgraph->nodes[i + 2])) {
                add_alloc_deps(i, i + 3);
                i += 3;
                continue;
            }
            if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                cgraph->nodes[i + 2]->op == GGML_OP_ROPE &&
                ggml_cuda_should_fuse_rms_norm_mul_rope(cgraph->nodes[i], cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
                add_alloc_deps(i, i + 2);
                i += 2;
                continue;
            }
            if (i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_ROPE &&
                ggml_cuda_should_fuse_rms_norm_mul_rope(cgraph->nodes[i], nullptr, cgraph->nodes[i + 1])) {
                add_alloc_deps(i, i + 1);
                i += 1;
                continue;
            }
        }

        // Keep the inputs of the fused gate/up/GLU (MMVQ or MMQ) kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
        if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];
            const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
            const bool mmvq_match = ok && ggml_is_quantized(up->src[0]->type) &&
                (up->src[1]->type == GGML_TYPE_F32 || up->src[1]->type == GGML_TYPE_BF16) &&
                up->type == GGML_TYPE_F32 && ggml_cuda_should_fuse_mul_mat(up, gate, glu);
            if (ok && (ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device) || mmvq_match)) {
                add_alloc_deps(i, i + 2);
                i += 2;
                continue;
            }
        }

        if (i + 1 < cgraph->n_nodes && ggml_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_SCALE })) {
            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = cgraph->nodes[i + 1];
            if (scale_node->src[0] == mm_node &&
                ggml_get_op_params_f32(scale_node, 1) == 0.0f &&
                mm_node->ne[1] <= 4 &&
                ggml_is_quantized(mm_node->src[0]->type) &&
                (mm_node->src[1]->type == GGML_TYPE_F32 || mm_node->src[1]->type == GGML_TYPE_BF16) &&
                mm_node->type == GGML_TYPE_F32) {
                add_alloc_deps(i, i + 1);
                i += 1;
                continue;
            }
        }

        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT) {
            const int multi_n = ggml_cuda_match_multi_mmvq(cgraph, i, /*check_runtime=*/ false);
            if (multi_n >= 2) {
                add_alloc_deps(i, i + multi_n - 1);
                i += multi_n - 1;
                continue;
            }
        }

        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int j = i + match.node_count;
            const ggml_op ops7[7] = {
                GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
                GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL
            };
            const int outs7[2] = { j + 4, j + 6 };
            if (j + 6 < cgraph->n_nodes && ggml_can_fuse_subgraph(cgraph, j, 7, ops7, outs7, 2)) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), cgraph->nodes[j + 6]);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), cgraph->nodes[j + 6]);
                if (match.expert_scale != nullptr) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.expert_scale), cgraph->nodes[j + 6]);
                }
                params->add_alloc_dep(params->user_data, cgraph->nodes[j + 4], cgraph->nodes[j + 6]);
                add_alloc_deps(j, j + 6);
                i = j + 6;
                continue;
            }
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
            }
            i += match.node_count - 1;
        }

        if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
            ggml_cuda_topk_moe_args args;
            const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
            std::vector<ggml_op>    ops;
            ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

            const ggml_tensor * node = cgraph->nodes[i];

            if (can_fuse) {
                const ggml_tensor * logits  = node->src[0];
                ggml_tensor *       weights = nullptr;
                ggml_tensor *       ids     = nullptr;

                if (!args.delayed_softmax) {
                    int out_nodes[2];  // nodes which can't be elided

                    if (args.sigmoid) {
                        ops.insert(ops.end(), { GGML_OP_UNARY });
                    } else if (args.sqrt_softplus) {
                        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                    } else {
                        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                    }
                    const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                    if (args.prob_bias) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 4;
                    } else {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 3;
                    }
                    ids = cgraph->nodes[out_nodes[0]];

                    if (args.norm) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                                args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV,
                                                GGML_OP_RESHAPE });
                    }
                    if (args.scale) {
                        ops.insert(ops.end(), { GGML_OP_SCALE });
                    }

                    weights      = cgraph->nodes[i + ops.size() - 1];
                    out_nodes[1] = i + ops.size() - 1;

                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {
                        const int tail = i + (int) ops.size();
                        const bool has_cont = tail + 2 < cgraph->n_nodes &&
                            cgraph->nodes[tail]->op == GGML_OP_CONT && cgraph->nodes[tail]->src[0] == ids &&
                            cgraph->nodes[tail + 1]->op == GGML_OP_RESHAPE && cgraph->nodes[tail + 1]->src[0] == cgraph->nodes[tail] &&
                            cgraph->nodes[tail + 2]->op == GGML_OP_GET_ROWS && cgraph->nodes[tail + 2]->src[1] == cgraph->nodes[tail + 1];
                        const bool no_cont = !has_cont && tail + 1 < cgraph->n_nodes &&
                            cgraph->nodes[tail]->op == GGML_OP_RESHAPE && cgraph->nodes[tail]->src[0] == ids &&
                            cgraph->nodes[tail + 1]->op == GGML_OP_GET_ROWS && cgraph->nodes[tail + 1]->src[1] == cgraph->nodes[tail];
                        if (has_cont || no_cont) {
                            const int gr_idx = has_cont ? tail + 2 : tail + 1;
                            ggml_tensor * slots_t = cgraph->nodes[gr_idx];
                            add_alloc_deps(i, gr_idx);
                            params->add_alloc_dep(params->user_data, ids, slots_t);
                            params->add_alloc_dep(params->user_data, weights, slots_t);
                            i = gr_idx;
                        } else {
                            add_alloc_deps(i, i + (int) ops.size() - 1);
                            i += ops.size() - 1;
                        }
                    }
                }
            }
        }
    }
}
