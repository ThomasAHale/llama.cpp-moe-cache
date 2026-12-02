#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "convert.cuh"
#include "ggml-cuda/common.cuh"

#include <cstdint>

constexpr int gdn_cols_per_warp = 2;

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats
};

struct gdn_raw_ab_args {
    const float * raw_a  = nullptr;
    const float * raw_b  = nullptr;
    const float * ssm_dt = nullptr;
    const float * ssm_a  = nullptr;
    int64_t       ab_ne0 = 1;
    int64_t       ab_s1  = 0;
    int64_t       ab_s2  = 0;
    int64_t       ab_s3  = 0;
};

template <int S_v, bool KDA, bool keep_rs_t, bool replay = false, typename state_in_t = float, typename state_out_t = float, int cols_per_warp = gdn_cols_per_warp>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const state_in_t * curr_state,
                                     float *       dst,
                                     state_out_t * state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const gdn_replay_args rep,
                                     float         l2_eps,
                                     const uint3   rep_magic,
                                     const gdn_raw_ab_args raw_ab) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = (rep_magic.z > 0) ? fastdiv(h_idx, rep_magic) : fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous
    constexpr bool vec8 = (rows_per_lane % 8 == 0);
    auto row_idx = [lane_in_col](int r) -> int {
        if constexpr (vec8) {
            return (r >> 3) * (lanes_per_col * 8) + lane_in_col * 8 + (r & 7);
        } else {
            return r * lanes_per_col + lane_in_col;
        }
    };

    ggml_cuda_pdl_sync();
    if constexpr (vec8 && std::is_same_v<state_in_t, nv_bfloat16>) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r += 8) {
            const uint4 raw = *reinterpret_cast<const uint4 *>(curr_state + row_idx(r));
            const nv_bfloat162 * p2 = reinterpret_cast<const nv_bfloat162 *>(&raw);
            float2 f0 = __bfloat1622float2(p2[0]); float2 f1 = __bfloat1622float2(p2[1]);
            float2 f2 = __bfloat1622float2(p2[2]); float2 f3 = __bfloat1622float2(p2[3]);
            s_shard[r + 0] = f0.x; s_shard[r + 1] = f0.y; s_shard[r + 2] = f1.x; s_shard[r + 3] = f1.y;
            s_shard[r + 4] = f2.x; s_shard[r + 5] = f2.y; s_shard[r + 6] = f3.x; s_shard[r + 7] = f3.y;
        }
    } else if constexpr (vec8 && std::is_same_v<state_in_t, half>) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r += 8) {
            const uint4 raw = *reinterpret_cast<const uint4 *>(curr_state + row_idx(r));
            const half2 * p2 = reinterpret_cast<const half2 *>(&raw);
            float2 f0 = __half22float2(p2[0]); float2 f1 = __half22float2(p2[1]);
            float2 f2 = __half22float2(p2[2]); float2 f3 = __half22float2(p2[3]);
            s_shard[r + 0] = f0.x; s_shard[r + 1] = f0.y; s_shard[r + 2] = f1.x; s_shard[r + 3] = f1.y;
            s_shard[r + 4] = f2.x; s_shard[r + 5] = f2.y; s_shard[r + 6] = f3.x; s_shard[r + 7] = f3.y;
        }
    } else if constexpr (vec8 && std::is_same_v<state_in_t, float>) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r += 4) {
            const float4 v4 = *reinterpret_cast<const float4 *>(curr_state + row_idx(r));
            s_shard[r + 0] = v4.x;
            s_shard[r + 1] = v4.y;
            s_shard[r + 2] = v4.z;
            s_shard[r + 3] = v4.w;
        }
    } else {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[r] = ggml_cuda_cast<float>(curr_state[row_idx(r)]);
        }
    }

    auto store_state_col = [&](state_out_t * dst_col) {
        if constexpr (vec8 && std::is_same_v<state_out_t, nv_bfloat16>) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r += 8) {
                uint4 raw;
                nv_bfloat162 * p2 = reinterpret_cast<nv_bfloat162 *>(&raw);
                p2[0] = __float22bfloat162_rn(make_float2(s_shard[r + 0], s_shard[r + 1]));
                p2[1] = __float22bfloat162_rn(make_float2(s_shard[r + 2], s_shard[r + 3]));
                p2[2] = __float22bfloat162_rn(make_float2(s_shard[r + 4], s_shard[r + 5]));
                p2[3] = __float22bfloat162_rn(make_float2(s_shard[r + 6], s_shard[r + 7]));
                *reinterpret_cast<uint4 *>(dst_col + row_idx(r)) = raw;
            }
        } else if constexpr (vec8 && std::is_same_v<state_out_t, half>) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r += 8) {
                uint4 raw;
                half2 * p2 = reinterpret_cast<half2 *>(&raw);
                p2[0] = __float22half2_rn(make_float2(s_shard[r + 0], s_shard[r + 1]));
                p2[1] = __float22half2_rn(make_float2(s_shard[r + 2], s_shard[r + 3]));
                p2[2] = __float22half2_rn(make_float2(s_shard[r + 4], s_shard[r + 5]));
                p2[3] = __float22half2_rn(make_float2(s_shard[r + 6], s_shard[r + 7]));
                *reinterpret_cast<uint4 *>(dst_col + row_idx(r)) = raw;
            }
        } else if constexpr (vec8 && std::is_same_v<state_out_t, float>) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r += 4) {
                *reinterpret_cast<float4 *>(dst_col + row_idx(r)) =
                    make_float4(s_shard[r + 0], s_shard[r + 1], s_shard[r + 2], s_shard[r + 3]);
            }
        } else {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                dst_col[row_idx(r)] = ggml_cuda_cast<state_out_t>(s_shard[r]);
            }
        }
    };

    if constexpr (replay) {
        const int n_r = rep.n_rep[sequence];
        if (n_r > 0) {
            const uint32_t pk_h = (rep_magic.z > 0) ? h_idx : iq1;
            const float * pk  = rep.pk  + sequence * rep.sk3 + pk_h  * rep.sk1;
            const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
            const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

            for (int t = 0; t < n_r; t++) {
                const float * k_t      = pk + t * rep.sk2;
                const float   v_col    = pv[t * rep.sv2 + col];
                const float * g_t      = pgb + t * rep.sg2;
                const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

                float k_reg[rows_per_lane];
                if constexpr (vec8) {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r += 4) {
                        const float4 k4 = *reinterpret_cast<const float4 *>(k_t + row_idx(r));
                        k_reg[r + 0] = k4.x; k_reg[r + 1] = k4.y; k_reg[r + 2] = k4.z; k_reg[r + 3] = k4.w;
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        k_reg[r] = k_t[row_idx(r)];
                    }
                }

                if constexpr (!KDA) {
                    const float g_val = expf(g_t[0]);
                    float kv_shard = 0.0f;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        kv_shard += s_shard[r] * k_reg[r];
                    }
                    const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
                    const float delta_col = (v_col - g_val * kv_col) * beta_val;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
                    }
                } else {
                    float g_reg[rows_per_lane];
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        g_reg[r] = expf(g_t[row_idx(r)]);
                    }
                    float kv_shard = 0.0f;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
                    }
                    const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
                    const float delta_col = (v_col - kv_col) * beta_val;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                    }
                }
            }
        }

        if (rep.keep) {
            store_state_col(state + col * S_v);
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        float beta_val;
        float g_scalar = 0.0f;
        if (raw_ab.raw_a != nullptr) {
            const int64_t i0 = h_idx % raw_ab.ab_ne0;
            const int64_t i1 = h_idx / raw_ab.ab_ne0;
            const int64_t ab_off = i0 + i1 * raw_ab.ab_s1 + t * raw_ab.ab_s2 + sequence * raw_ab.ab_s3;
            beta_val = 1.0f / (1.0f + expf(-raw_ab.raw_b[ab_off]));
            const float av = raw_ab.raw_a[ab_off] + raw_ab.ssm_dt[h_idx];
            const float sp = (av > 20.0f) ? av : log1pf(expf(av));
            g_scalar = sp * raw_ab.ssm_a[h_idx];
        } else {
            beta_val = *beta_t;
            if constexpr (!KDA) {
                g_scalar = *g_t;
            }
        }

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
        if constexpr (vec8) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r += 4) {
                const int i = row_idx(r);
                const float4 k4 = *reinterpret_cast<const float4 *>(k_t + i);
                const float4 q4 = *reinterpret_cast<const float4 *>(q_t + i);
                k_reg[r + 0] = k4.x; k_reg[r + 1] = k4.y; k_reg[r + 2] = k4.z; k_reg[r + 3] = k4.w;
                q_reg[r + 0] = q4.x; q_reg[r + 1] = q4.y; q_reg[r + 2] = q4.z; q_reg[r + 3] = q4.w;
            }
        } else {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = row_idx(r);
                k_reg[r] = k_t[i];
                q_reg[r] = q_t[i];
            }
        }
        if (l2_eps > 0.0f) {
            float q_sq = 0.0f;
            float k_sq = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                q_sq += q_reg[r] * q_reg[r];
                k_sq += k_reg[r] * k_reg[r];
            }
            const float q_inv = rsqrtf(warp_reduce_sum<lanes_per_col>(q_sq) + l2_eps);
            const float k_inv = rsqrtf(warp_reduce_sum<lanes_per_col>(k_sq) + l2_eps);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                q_reg[r] *= q_inv;
                k_reg[r] *= k_inv;
            }
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < (rep_magic.z > 0 ? (uint32_t) H : neqk1_magic.z)) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
                    if constexpr (vec8) {
#pragma unroll
                        for (int r = 0; r < rows_per_lane; r += 4) {
                            *reinterpret_cast<float4 *>(dk + row_idx(r)) =
                                make_float4(k_reg[r + 0], k_reg[r + 1], k_reg[r + 2], k_reg[r + 3]);
                        }
                    } else {
#pragma unroll
                        for (int r = 0; r < rows_per_lane; r++) {
                            dk[row_idx(r)] = k_reg[r];
                        }
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = v_t[col];
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_scalar;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(g_scalar);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[row_idx(r)]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                store_state_col(state + target_slot * state_slot_stride + col * S_v);
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
        store_state_col(state + col * S_v);
    }
}

template <bool KDA, bool keep_rs_t, bool replay = false, typename state_in_t = float, typename state_out_t = float>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const state_in_t * s_d,
        float * dst_d, state_out_t * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep,
        float l2_eps, int64_t rep_factor, const gdn_raw_ab_args & raw_ab, cudaStream_t stream) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);
    const uint3 rep_magic   = (rep_factor > 0) ? init_fastdiv_values(rep_factor) : make_uint3(0, 0, 0);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t, replay, state_in_t, state_out_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, l2_eps, rep_magic, raw_ab);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t, replay, state_in_t, state_out_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, l2_eps, rep_magic, raw_ab);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t, replay, state_in_t, state_out_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, l2_eps, rep_magic, raw_ab);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, replay, state_in_t, state_out_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, l2_eps, rep_magic, raw_ab);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

static ggml_cuda_gdn_mma_args ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const float *) q->data,
        (const float *) k->data,
        (const float *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(float)),
        (int64_t) (q->nb[2] / sizeof(float)),
        (int64_t) (q->nb[3] / sizeof(float)),
        (int64_t) (v->nb[1] / sizeof(float)),
        (int64_t) (v->nb[2] / sizeof(float)),
        (int64_t) (v->nb[3] / sizeof(float)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache) {
    const ggml_tensor * src_q = (cache && cache->q_override) ? cache->q_override : dst->src[0];
    const ggml_tensor * src_k = (cache && cache->k_override) ? cache->k_override : dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const void * s_d   = src_state->data;
    float *      dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    void *    state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t   state_slot_stride = S_v * S_v * H * n_seqs;
    ggml_type state_out_type    = GGML_TYPE_F32;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
        state_out_type    = cache->state_type;
    }
    const ggml_type state_in_type = src_state->type;

    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

    const float   l2_eps     = cache ? cache->l2_eps : 0.0f;
    const int64_t rep_factor = (cache && cache->repeat_interleave && neqk1 > 0 && (H % neqk1 == 0)) ? (H / neqk1) : 0;
    gdn_raw_ab_args raw_ab = {};
    if (cache && cache->raw_a_override != nullptr) {
        raw_ab.raw_a  = (const float *) cache->raw_a_override->data;
        raw_ab.raw_b  = (const float *) cache->raw_b_override->data;
        raw_ab.ssm_dt = (const float *) cache->ssm_dt_src->data;
        raw_ab.ssm_a  = (const float *) cache->ssm_a_src->data;
        raw_ab.ab_ne0 = cache->raw_a_override->ne[0];
        raw_ab.ab_s1  = cache->raw_a_override->nb[1] / sizeof(float);
        raw_ab.ab_s2  = cache->raw_a_override->nb[2] / sizeof(float);
        raw_ab.ab_s3  = cache->raw_a_override->nb[3] / sizeof(float);
    }

#define GDN_LAUNCH_TYPED(KDA, KEEP, REPLAY, N_TOKENS, REP, TIN, TOUT) \
    launch_gated_delta_net<KDA, KEEP, REPLAY, TIN, TOUT>(q_d, k_d, v_d, g_d, b_d, (const TIN *) s_d, dst_d, (TOUT *) state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, REP, l2_eps, rep_factor, raw_ab, stream)

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) do { \
    if (state_in_type == GGML_TYPE_F32 && state_out_type == GGML_TYPE_F32) { \
        GDN_LAUNCH_TYPED(KDA, KEEP, REPLAY, N_TOKENS, REP, float, float); \
    } else if (state_in_type == GGML_TYPE_BF16 && state_out_type == GGML_TYPE_BF16) { \
        GDN_LAUNCH_TYPED(KDA, KEEP, REPLAY, N_TOKENS, REP, nv_bfloat16, nv_bfloat16); \
    } else if (state_in_type == GGML_TYPE_BF16 && state_out_type == GGML_TYPE_F32) { \
        GDN_LAUNCH_TYPED(KDA, KEEP, REPLAY, N_TOKENS, REP, nv_bfloat16, float); \
    } else if (state_in_type == GGML_TYPE_F32 && state_out_type == GGML_TYPE_BF16) { \
        GDN_LAUNCH_TYPED(KDA, KEEP, REPLAY, N_TOKENS, REP, float, nv_bfloat16); \
    } else if (state_in_type == GGML_TYPE_F16 && state_out_type == GGML_TYPE_F16) { \
        GDN_LAUNCH_TYPED(KDA, KEEP, REPLAY, N_TOKENS, REP, half, half); \
    } else if (state_in_type == GGML_TYPE_F16 && state_out_type == GGML_TYPE_F32) { \
        GDN_LAUNCH_TYPED(KDA, KEEP, REPLAY, N_TOKENS, REP, half, float); \
    } else if (state_in_type == GGML_TYPE_F32 && state_out_type == GGML_TYPE_F16) { \
        GDN_LAUNCH_TYPED(KDA, KEEP, REPLAY, N_TOKENS, REP, float, half); \
    } else { \
        GGML_ABORT("unsupported GDN state type combination"); \
    } \
} while (0)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    const bool state_both_f32 = (state_in_type == GGML_TYPE_F32 && state_out_type == GGML_TYPE_F32);
    if (state_both_f32 && l2_eps == 0.0f && rep_factor == 0 && raw_ab.raw_a == nullptr && !src_pend) {
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state_out = (float *) state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (state_both_f32 && l2_eps == 0.0f && rep_factor == 0 && raw_ab.raw_a == nullptr && !rep.keep && rep.st[0] == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state     = (const float *) state_d;
        args.state_out = (float *) state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}
