#pragma once

#include "ggml-backend.h"

#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
    ggml_tensor * weights = nullptr; // [1, n_expert_used, n_tokens] router weights for weight-aware dynamic skip
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr
    ggml_tensor * renorm  = nullptr; // [1, 1, n_tokens] F32 surviving-weight renorm factor when dynamic skip is active
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    // when the mmap'd experts do not fit in the RAM, the uploaded experts are read from the model files with direct I/O instead of through mmap
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share);
    ~llama_moe_cache();

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts, ggml_tensor * pred_next_experts = nullptr) const;

    // i31: > 0 if cross-layer quasi-hidden-state lookahead prefetch is enabled (LLAMA_MOE_CACHE_LOOKAHEAD=K)
    int32_t lookahead_k() const;
    int32_t lookahead_dist() const;

    // Deterministic Cache-Aware Routing: [n_expert] F32 GPU tensor (1 + alpha for VRAM hits, 1 for misses; nullptr when off)
    ggml_tensor * route_bias(int32_t il) const;
    // True if route_bias(il) already folds exp_probs_b for resident experts (avoids double ADD in topk_moe fusion)
    bool route_bias_includes_exp_b(int32_t il, const ggml_tensor * exp_probs_b) const;
    // Zero-Sync Pure-VRAM Super-Graph: true if layer il runs zero-sync on GPU for n_tokens <= supergraph_max_tok()
    bool is_supergraph(int32_t il) const;
    bool is_full_resident(int32_t il) const;
    int64_t supergraph_max_tok() const;
    bool sg_active_for(int64_t n_tokens) const;
    // Self-speculative pure-GPU draft mode (all MoE layers run GPU-only Super-Graph during draft)
    void set_draft_mode(bool value);
    bool is_draft_mode() const;
    // Periodic decode working-set refresh: returns true if Super-Graph topology flipped (caller must rebuild graph)
    bool begin_decode_step(int64_t n_tokens, int64_t n_outputs, const int32_t * tokens = nullptr);
    // Zero-graph-flip shadow-logit async refresh: GPU destination for unbiased router logits + post-step async D2H
    ggml_tensor * sg_logits_dst(int32_t il) const;
    bool sg_decode_refresh_enabled() const;
    void end_decode_step(int64_t n_tokens);

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;

    // i22: true if the graph being built should compute the shared expert next to the cached experts (LLAMA_MOE_CACHE_SHEXP_EARLY,
    // A/B bit 256 on one-token ubatches; the arm is predicted at graph build, so run the A/B with LLAMA_GRAPH_REUSE_DISABLE=1)
    bool shexp_early(int64_t n_tokens) const;
    // i22: a tensor build_experts adds to the graph right after the cached experts (consumed once; nullptr clears it)
    void set_early(ggml_tensor * t) const;

    // called by llama_context before each ubatch is computed (layers can repeat within a ubatch in looped models)
    void begin_ubatch();

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // for large batches: queue an upload of size bytes at offset of the host experts w to the copy dst of w with direct I/O
    // returns false if direct I/O is not enabled
    bool upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size);

    // issue the queued uploads, so that the reads of all of them are pipelined with their uploads
    void flush_uploads(ggml_backend_t backend);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
