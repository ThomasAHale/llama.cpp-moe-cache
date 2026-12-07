# MoE Cache, Super-Graph, Cross-Vocab Speculative Decoding, and Kernel Fusions (`lossy-b12855`)

This document is the complete technical and operational reference for the `lossy-b12855` branch of `llama.cpp-moe-cache`, synced with `upstream/master` (`6606b17dd`, including `#33612` host expert pinning, `#33707` 3-op `DSV4_HC_POST` fusion, `#32867` HIP DPP warp prefix sum, and `#33618` negative-ID expert skipping).

All optimizations in this branch are model-agnostic and operate purely from GGUF metadata, tensor shapes, and runtime routing statistics.

---

## 1. Building on the Server

### Linux (AMD ROCm / HIP — e.g., RDNA4 `gfx1201`)

```bash
cmake -B build-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx1201 \
  -DGGML_HIP_NO_VMM=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=ON
cmake --build build-hip --target ggml-hip llama llama-server llama-completion -j $(nproc)
```

### Linux (NVIDIA CUDA — e.g., Ada `89` / Blackwell `120`)

```bash
cmake -B build-cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DGGML_CUDA_FA_ALL_QUANTS=ON
cmake --build build-cuda --target ggml-cuda llama llama-server llama-completion -j $(nproc)
```

### Windows (PowerShell + MSVC + ROCm 7.2 / CUDA)

```powershell
# HIP (ROCm 7.2, gfx1201)
cmd /c 'call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && set "HIP_PATH=C:\Program Files\AMD\ROCm\7.2" && set "PATH=C:\Program Files\AMD\ROCm\7.2\bin;%PATH%" && cmake --build build-hip --config Release --target ggml-hip llama llama-server llama-completion -j 16'

# CUDA (sm_89)
cmd /c 'call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && cmake --build build-cuda --config Release --target ggml-cuda llama llama-server llama-completion -j 16'
```

---

## 2. Quick-Start Server Launch Recipes

### Step A: Generate a Warm `.mcp` Routing Profile (One-Time per Model)

Always generate `.mcp` profiles with `llama-completion` (clean exit runs `~llama_moe_cache()` and flushes `LLAMA_MOE_CACHE_PROFILE_OUT`; force-killing `llama-server` skips destructors). Use a multi-domain prompt covering math, code, and prose:

```bash
export LLAMA_MOE_CACHE_PROFILE_OUT=/path/to/dsv4_warm_v2.mcp
export LLAMA_MOE_CACHE_SG_PROMPT=0
export LLAMA_DENSE_QUANT_MID=q4_k
export LLAMA_DENSE_QUANT_LAYERS=3,39
export LLAMA_SHEXP_QUANT=q5_k
export LLAMA_LM_HEAD_QUANT=q4_k
export LLAMA_MOE_ROUTER_Q8=1
export LLAMA_HC_QUANT_Q8=1

./build-hip/bin/llama-completion \
  -m /path/to/DeepSeek-V4-Flash-0731-UD-Q4_K_XL-00001-of-00005.gguf \
  -ngl 99 -ncmoe 43 --no-op-offload --moe-cache-mib 26800 \
  -ctk q8_0 -ctv q8_0 -c 2048 -b 512 -ub 128 -t 8 -n 512 \
  --temp 0 --single-turn --no-display-prompt \
  -p "Provide three concise sections: (1) Modular arithmetic and prime factorization worked examples; (2) Clean Python and C++ implementations of Dijkstra's algorithm and merge sort; (3) A concise encyclopedia summary of semiconductor lithography and global climate systems."
```

### Step B: Launch `llama-server` (Recommended High-Speed + High-Accuracy Config)

Example for a 32 GiB GPU running a 144.44 GiB MoE model (`DeepSeek-V4-Flash-UD-Q4_K_XL`) with a small dense draft model (`Qwen3-0.6B-Q4_K_M`) via model-agnostic cross-vocab speculative decoding. Adjust `--moe-cache-mib` to leave ~1–2 GiB headroom on Linux (or ~2–3 GiB on Windows WDDM).

```bash
# MoE Cache & Super-Graph
export LLAMA_MOE_CACHE_PROFILE_IN=/path/to/dsv4_warm_v2.mcp
export LLAMA_MOE_CACHE_SG_PROMPT=2          # 2 = fast prefill (exact edge tiers, masked inner); 0 = exact full prefill
export LLAMA_MOE_CACHE_SG_EDGE_WEIGHT=2.0   # 2x VRAM slot allocation weight for edge MoE layers
export LLAMA_MOE_CACHE_SG_REFRESH=128       # global priority-ranked background refresh every 128 tokens
export LLAMA_MOE_CACHE_SG_REFRESH_EDGE_N=64 # faster refresh cadence on edge tiers (set 0 for zero decode stall)

# Routing & Missed-Mass Compensation
export LLAMA_MOE_TOPK_TAU_SUB=0.60
export LLAMA_MOE_TOPK_MISSED_ALPHA=0.7

# Load-Time Weight Requantization (VRAM + Bandwidth Savings)
export LLAMA_DENSE_QUANT_MID=q4_k
export LLAMA_DENSE_QUANT_LAYERS=3,39
export LLAMA_SHEXP_QUANT=q5_k               # -387 MiB VRAM, keeps FUSED_MUL_MAT_ID_6 fused (i236)
export LLAMA_LM_HEAD_QUANT=q4_k
export LLAMA_MOE_ROUTER_Q8=1
export LLAMA_HC_QUANT_Q8=1

# Draft Model & Speculative Decoding
export LLAMA_DRAFT_SKIP_SOFTMAX=1           # skip full-vocab softmax + duplicate argmax on ctx_dft
export LLAMA_DRAFT_LM_HEAD_QUANT=q4_k       # requant draft tied lm_head to Q4_K
export LLAMA_DRAFT_ATTN_V_Q4K=1             # unlock 3-way QKV multi_mmvq on draft layers
export LLAMA_SPEC_CUM_P_MIN=0               # disable cumulative prob early cutoff

# CUDA / HIP Graph & Launch Tuning
export GGML_CUDA_GRAPH_CHUNK_SIZE=0         # monolithic HIP/CUDA graph capture
export GGML_CUDA_SPIN=1                     # low-latency host wait (on by default for RDNA4)

./build-hip/bin/llama-server \
  -m /path/to/DeepSeek-V4-Flash-0731-UD-Q4_K_XL-00001-of-00005.gguf \
  -md /path/to/Qwen3-0.6B-Q4_K_M.gguf \
  --spec-type draft \
  --spec-draft-n-max 7 --spec-draft-p-min 0.0 \
  -ngl 99 -ngld 99 -ncmoe 43 --no-op-offload \
  --moe-cache-mib 26800 \
  -ctk q8_0 -ctv q8_0 -ctkd q4_0 -ctvd q4_0 \
  -c 4096 -b 512 -ub 128 -np 1 -t 8 \
  --host 0.0.0.0 --port 18082
```

For multi-GPU or higher-VRAM servers (e.g., 48–96+ GiB VRAM), increase `--moe-cache-mib` proportionally; if all experts fit in VRAM, set `LLAMA_MOE_CACHE_SG_PROMPT=0` and `LLAMA_MOE_CACHE_SG_REFRESH=0` for 100% exact lossless execution.

---

## 3. Architecture & Summary of Changes (`i217–i236`)

### 3.1 MoE Cache & Super-Graph (`src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`, `src/llama-graph.cpp`, `ggml/src/ggml-cuda/topk-moe.cu`)

- **Unified `sg_active_for(n_tokens)` (`i234`):** Centralizes Super-Graph activation across all 6 graph-build sites in `llama-graph.cpp`, fixing GPU faults under `SG_PROMPT=1` and `SG_PROMPT=2` where uncached expert IDs (`id == ne02`) previously leaked into `mmq.cu`.
- **`SG_PROMPT` Modes (`i226`, `i234`):**
  - `0`: Exact full prefill (all experts loaded for prompt batches). Highest accuracy and highest draft acceptance on long prompts, slower prefill when overflowing to SSD.
  - `1`: Masked Super-Graph prefill across all MoE layers.
  - `2`: Hybrid prefill — exact on edge tiers (`SG_EDGE_TIERS`), masked Super-Graph on inner layers. Measured 10x–15x faster prefill (`LONG-1` prefill `58s -> 4.8s`) with `9/10` accuracy on `m01..m10`.
- **Global Priority-Ranked `SG_REFRESH` (`i234`):** Ranks cache misses across all MoE layers globally (admitting rank-0/1 misses first with a `1.25x` boost for edge tiers) instead of round-robin per-layer refresh that starved later layers.
- **Accuracy & Eviction Fixes (`i232`):**
  - `layer_floor()` reduced from `3/4` to `1/2` of active experts per layer so hot layers can grow beyond rigid quotas.
  - `victim()` relaxes `floor=0` before `skip_batch=false`, preventing active-batch experts from being evicted mid-step.
  - `sg_hits` are promoted in LRU before `sg_pend` miss commits.
  - `wait_stage()` completes before prefill `commit_sg_h2d()`.
  - `topk-moe.cu` clamps `eff_m >= wt_sum` and gates uncached top-k tracking on `missed_mass_alpha > 0 || tau_sub > 0`.
- **Missed-Mass Renormalization & Substitution (`i226`, `i227`):** `topk_moe_256` supports `LLAMA_MOE_TOPK_TAU_SUB` and `LLAMA_MOE_TOPK_MISSED_ALPHA` to attenuate or substitute routed weights when top-ranked experts are absent from the VRAM bank, plus exact `-1024 + exp_probs_b` merge and EMA cold-start fixes.
- **Hash-Routed Layer Support (`i218`, `i224`):** `LLAMA_MOE_CACHE_TID_PRERESOLVE`, `TID_RAM`, `TID_SLOTS`, and `TID_QUANT` (GPU-requant preload) for architectures with token-ID hash-routed layers.

### 3.2 Model-Agnostic Load-Time Requantization (`src/llama-model-loader.cpp`)

- **`LLAMA_DENSE_QUANT_MID` + `LLAMA_DENSE_QUANT_LAYERS` (`i219`):** Requantizes dense attention (including MLA/CSA/HCA and indexer compressor tensors) and dense FFN weights in the specified middle layer range (e.g., `3,39`) to `q4_k`/`q5_k`/`q6_k` at load time, keeping sensitive edge layers at native precision.
- **`LLAMA_DENSE_QUANT_EDGE` (`i233`):** Optional `q5_k`/`q6_k` requantization for edge layers outside `LLAMA_DENSE_QUANT_LAYERS`.
- **`LLAMA_SHEXP_QUANT` (`i233`):** Supports `q4_k`, `q5_k`, and `q6_k` for MoE shared experts (`q5_k` saves `387 MiB` VRAM and `35%` shared-expert bandwidth on DeepSeek-V4-Flash while keeping edge MLA/indexer at native `Q8_0`).
- **`LLAMA_LM_HEAD_QUANT`, `LLAMA_MOE_ROUTER_Q8`, `LLAMA_HC_QUANT_Q8` (`i219`, `i226`):** Requantizes `output.weight`, BF16/F16 MoE routers, and hyper-connection (`hc_*`) matrices to `Q4_K` / `Q8_0`.
- **`LLAMA_DRAFT_LM_HEAD_QUANT` + `LLAMA_DRAFT_ATTN_V_Q4K` (`i235`):** Requantizes tied `token_embd`/`output` weights on small dense draft models (`ne[0] <= 2048`) to `q4_k`/`q3_k`, and converts `Q6_K` `attn_v` tensors to `Q4_K` so all draft layers hit fused 3-way `wq+wk+wv` `multi_mmvq`.

### 3.3 Model-Agnostic Cross-Vocab Speculative Decoding (`common/speculative.cpp`, `src/llama-context.cpp`, `src/llama-graph.cpp`)

- **Cross-Vocab UTF-8 Bridge (`i228–i232`):** Allows any small draft model (e.g., `Qwen3-0.6B`) to draft for any target model with a different tokenizer:
  - O(1) incremental cross-vocab detokenize (`i231`).
  - 4-token BPE context-window stitching to eliminate cross-boundary whitespace/subword splits (`i232`).
  - Auto-probed `chat_delim_map` (`LLAMA_SPEC_CHAT_MAP`, `i230`, `i232`): automatically discovers target/draft role delimiters and open/close thinking tags (`trim_open_tag` preserves intact role tags and keeps the draft model in thinking mode when the target is thinking).
  - Target-vocab suffix fast-path (`L >= 5`) and `LLAMA_SPEC_CUM_P_MIN` cumulative confidence threshold (`i232`).
  - Preserves `ctx_dft` KV cache and persistent `sched_small[2..8]` HIP/CUDA graphs across `sync_delta` steps (`i229`, `i234`).
- **Draft-Model Latency Reduction (`i234–i236`):**
  - `llama_set_draft_mode(ctx_dft, true)` activates `LLAMA_DRAFT_SKIP_SOFTMAX=1` (`i235`), skipping full-vocab `ggml_soft_max`, duplicate `ggml_argmax`, and 3 D2H copies per draft token.
  - Removed redundant 11-slot `sched_small` loop in `llama_context::synchronize()` (`i235`), eliminating ~70 redundant stream synchronizations per speculative step.
  - GPU greedy draft sampler (`i230`).

### 3.4 CUDA / HIP Kernel Fusions & RDNA4 Tuning (`ggml/src/ggml-cuda/`)

- **Mixed-Quant MoE Fusion (`i217`, `i222`, `i236`):** `FUSED_MUL_MAT_ID_6`, `mul_mat_vec_q_id6_q8_1`, `mul_mat_vec_q_moe`, and fused `down_exps + down_shexp` support mixed routed/shared quant pairs: `(Q2_K/Q3_K, Q4_K)`, `(Q2_K/Q3_K/Q4_K, Q5_K/Q6_K)`, and `(Q2_K/Q3_K/Q4_K/Q6_K/MXFP4, Q8_0)` with inline `q8_1_cache` output.
- **Shared-Expert First Scheduling (`i236`):** `mul_mat_vec_q_id6_q8_1` schedules `shared_expert` on `exp_idx == 0` so it launches first and overlaps with routed experts instead of tail-straggling.
- **64-CU Split-K `Q8_0` GEMV (`i231`):** `mul_mat_vec_q8_0_splitk<1..8>` with 32 KB `mmvf_splitk_buf` accelerates wide-K, narrow-N `Q8_0` projections (e.g., `16384x24` `hc_*_fn`) across all 64 CUs for `n_tokens = 1..8`.
- **Fused `RMS_NORM + MUL + ROPE + VIEW + SET_ROWS` for `Q4_0` (`i236`):** Extends `rms_norm_mul_rope_quant_f32` in `rope.cu` and `fusion.cu` to support `GGML_TYPE_Q4_0` KV caches alongside `Q8_0`/`F16`/`BF16`/`F32` (-28 launches/tok on `Qwen3-0.6B` with `-ctkd q4_0`).
- **Strided-3D `CONT -> q8_1_cache` Bypass (`i234`):** Eliminates 43 `CONT` kernel launches per step on `wo_a -> PERMUTE -> CONT -> wo_b` by quantizing directly from strided 3D tensors into `q8_1_cache`.
- **Launch-Storm Fusions & RDNA4 Tuning (`i220–i230`):** 42/42 FFN Mega-Epilogue, multi-CU split-sum HC pre/post, `FUSED_MUL_5` folded into `DSV4_HC_PRE_RMS_NORM_MUL`, vectorized `uint4/uint64_t` `concat_cont`, `hca_kq_mask` hoist, RDNA4 Wave32 `mmvq` tuning (`small_k=5` 2-iter loop, `max_batch=8`, `multi_mmvq` `nt=1..8`), and default RDNA4 HIP spin-wait (`ggml-cuda.cu`).

---

## 4. Complete Environment Variable Reference

### MoE Cache & Super-Graph (`src/llama-moe-cache.cpp`, `src/llama-graph.cpp`)

| Variable | Values / Format | Purpose |
|---|---|---|
| `LLAMA_MOE_CACHE_PROFILE_IN` | `<path.mcp>` | Pre-seed VRAM expert slots from a recorded `.mcp` profile at load time. |
| `LLAMA_MOE_CACHE_PROFILE_OUT` | `<path.mcp>` | Accumulate expert hit counts and write `.mcp` profile on clean exit. |
| `LLAMA_MOE_CACHE_SG_PROMPT` | `0`, `1`, `2` | `0`: exact full prefill. `1`: masked Super-Graph on all MoE layers. `2`: exact edge tiers, masked inner layers. |
| `LLAMA_MOE_CACHE_SG_PROMPT_MIN` | int | Minimum prompt token count to activate `SG_PROMPT`. |
| `LLAMA_MOE_CACHE_SG_MAX_TOK` | int (default `16`) | Maximum ubatch token count eligible for Super-Graph execution. |
| `LLAMA_MOE_CACHE_SG_EDGE_TIERS` | `front,back` | Number of front/back MoE layers treated as edge tiers. |
| `LLAMA_MOE_CACHE_SG_EDGE_WEIGHT` | float (e.g. `2.0`) | Multiplier on VRAM slot budget allocated to edge-tier MoE layers. |
| `LLAMA_MOE_CACHE_SG_SHARE` | float (`0..1`) | Fraction of cache budget reserved for Super-Graph banks. |
| `LLAMA_MOE_CACHE_SG_QUANT` | `q4_k`, `q3_k`, `q2_k` | Online GPU requantization format for inner Super-Graph expert banks. |
| `LLAMA_MOE_CACHE_SG_EDGE_QUANT` | `q4_k`, `q3_k` | Online GPU requantization format for edge-tier Super-Graph banks. |
| `LLAMA_MOE_CACHE_SG_REFRESH` | int (e.g. `0`, `128`) | Token interval between global priority-ranked background cache refreshes (`0` = off). |
| `LLAMA_MOE_CACHE_SG_REFRESH_EDGE_N` | int (e.g. `64`) | Faster refresh token interval for edge-tier layers. |
| `LLAMA_MOE_CACHE_SG_REFRESH_MAX` | int | Maximum experts admitted per refresh pass. |
| `LLAMA_MOE_CACHE_SG_DAMP` | float | Damping factor for Super-Graph renormalization. |
| `LLAMA_MOE_CACHE_DIRECT_IO` | `0`, `1` | Force off/on direct I/O (`O_DIRECT` / unbuffered overlapped reads) for SSD overflow. |
| `LLAMA_MOE_CACHE_IO_THREADS` | int | Number of I/O worker threads for cache misses and prefetch. |
| `LLAMA_MOE_CACHE_DEFER` | `0`, `1` | Defer host-to-device uploads through pinned staging buffers. |
| `LLAMA_MOE_CACHE_TID_PRERESOLVE` | `0`, `1` | Pre-resolve token-ID hash-routed layers. |
| `LLAMA_MOE_CACHE_TID_RAM` | `0`, `1` | Pin hash-routed tables in host RAM. |
| `LLAMA_MOE_CACHE_TID_SLOTS` | int | Cap VRAM slots dedicated to hash-routed layers. |
| `LLAMA_MOE_CACHE_TID_QUANT` | quant string | GPU-requant preload format for hash-routed layers. |
| `LLAMA_MOE_CACHE_TIMERS` | `0`, `1` | Log per-ubatch MoE cache timing breakdown at exit. |

### Top-K Routing & Missed-Mass Scaling (`ggml/src/ggml-cuda/topk-moe.cu`)

| Variable | Values | Purpose |
|---|---|---|
| `LLAMA_MOE_TOPK_TAU_SUB` | float (e.g. `0.60`) | Weight threshold for substituting uncached experts with cached alternatives. |
| `LLAMA_MOE_TOPK_MISSED_ALPHA` | float (e.g. `0.7`) | Scaling exponent/factor compensating for dropped uncached routing mass. |
| `LLAMA_MOE_TOPK_MIN` | int | Minimum active experts kept per token. |
| `LLAMA_MOE_TOPK_TAU_MASS` / `TAU_REL` | float | Dynamic top-k mass / relative weight pruning thresholds. |

### Load-Time Requantization (`src/llama-model-loader.cpp`)

| Variable | Values | Purpose |
|---|---|---|
| `LLAMA_DENSE_QUANT_MID` | `q4_k`, `q5_k`, `q6_k` | Requantize dense attention/FFN/indexer tensors in middle layers. |
| `LLAMA_DENSE_QUANT_EDGE` | `q5_k`, `q6_k` | Requantize dense tensors outside `LLAMA_DENSE_QUANT_LAYERS`. |
| `LLAMA_DENSE_QUANT_LAYERS` | `start,end` (e.g. `3,39`) | Inclusive layer range for `LLAMA_DENSE_QUANT_MID`. |
| `LLAMA_SHEXP_QUANT` | `q4_k`, `q5_k`, `q6_k` | Requantize MoE shared experts (`q5_k` recommended on 32 GiB GPUs). |
| `LLAMA_LM_HEAD_QUANT` | `q4_k`, `q5_k`, `q6_k` | Requantize target `output.weight`. |
| `LLAMA_MOE_ROUTER_Q8` | `0`, `1` | Quantize MoE router weights (including BF16) to `Q8_0`. |
| `LLAMA_HC_QUANT_Q8` | `0`, `1` | Quantize hyper-connection (`hc_*`) weights to `Q8_0`. |
| `LLAMA_DRAFT_LM_HEAD_QUANT` | `q4_k`, `q3_k` | Requantize small dense draft model `output.weight` (tied or untied). |
| `LLAMA_DRAFT_ATTN_V_Q4K` | `0`, `1` | Convert `Q6_K` `attn_v` on draft models to `Q4_K` for 3-way QKV `multi_mmvq`. |

### Speculative Decoding & Draft Mode (`common/speculative.cpp`, `src/llama-graph.cpp`)

| Variable | Values | Purpose |
|---|---|---|
| `LLAMA_DRAFT_SKIP_SOFTMAX` | `0`, `1` | Skip full-vocab softmax, duplicate argmax, and 3 D2H copies on `ctx_dft`. |
| `LLAMA_SPEC_CHAT_MAP` | `0`, `1` (default `1`) | Enable auto-probed cross-vocab role delimiter & thinking tag mapping. |
| `LLAMA_SPEC_CUM_P_MIN` | float (e.g. `0`) | Cumulative draft probability floor (`0` disables early cutoff). |
| `LLAMA_SPEC_NGRAM_CACHE_NDRAFT` | int (default `7`) | Cap `ngram-cache` draft length so verify batch stays `<= 8`. |
| `LLAMA_DRAFT_N_CTX` | int | Override draft context size. |

### CUDA / HIP Backend (`ggml/src/ggml-cuda/`)

| Variable | Values | Purpose |
|---|---|---|
| `GGML_CUDA_GRAPH_CHUNK_SIZE` | `0` or int | `0` enables monolithic HIP/CUDA graph capture. |
| `GGML_CUDA_SPIN` | `0`, `1` | Spin-wait on host for lower graph sync latency (default `1` on RDNA4). |
| `GGML_CUDA_DISABLE_GRAPHS` | `0`, `1` | Disable HIP/CUDA graphs for debugging. |
| `GGML_CUDA_PROFILE_OPS` | `0`, `1` | Print per-op GPU timing breakdown. |

---

## 5. VRAM Budget & Headroom Guide (32 GiB GPU Example)

Every MiB reclaimed from non-expert buffers goes directly into `--moe-cache-mib` (more cached experts = higher accuracy and lower miss rate):

| Lever | VRAM Reclaimed | Notes |
|---|---|---|
| `--no-op-offload` | `~1,088 MiB` | Prevents host-op bounce buffers on GPU. |
| `LLAMA_SHEXP_QUANT=q5_k` | `~387 MiB` | Preserves edge MLA/indexer at `Q8_0`; fully fused in `FUSED_MUL_MAT_ID_6` (`i236`). |
| `-ctkd q4_0 -ctvd q4_0` | `~322 MiB` | Draft KV defaults to `448 MiB` F16; fused `RMS_NORM+RoPE+SET_ROWS` now supports `Q4_0` (`i236`). |
| `-ub 128` (vs `512`) | `~248 MiB` | Cuts prompt scratch buffers with negligible prefill impact. |

- **Windows WDDM 32 GiB R9700 safe ceiling:** `--moe-cache-mib 26600` to `26800` (zero WDDM spill).
- **Linux ROCm / CUDA:** Typically `1.5–2.5 GiB` higher usable VRAM than Windows WDDM on the same card; test `--moe-cache-mib` upward until `cudaMalloc` / `hipMalloc` leaves ~1 GiB free.

---

## 6. Measured Results & Current Baseline

Hardware: AMD Radeon AI PRO R9700 (32 GiB GDDR6, `gfx1201`, Wave32, 64 CUs, 640 GB/s, ROCm 7.2) + 31.8 GiB RAM + NVMe SSD.
Model: `DeepSeek-V4-Flash-0731-UD-Q4_K_XL` (`144.44 GiB`, 5 shards) + `Qwen3-0.6B-Q4_K_M` draft model.

| Milestone / Config | Accuracy (`m01..m10`) | Decode Speed | Prefill (`LONG-1`) | Notes |
|---|---|---|---|---|
| `i232` (`SG_PROMPT=0`, `chat_map` fix) | — | `82.67 tok/s` (`LONG-2`), `85.14 tok/s` (`m01`, `81.1%` acc, mean len `5.01`) | `~58s` | `LONG-2` jumped 2.18x from `37.90 tok/s`. |
| `i234` (`SG_PROMPT=2`, `SHEXP=q5_k`, `TAU_SUB=0.60`, `MISSED_ALPHA=0.7`, `SG_EDGE_WEIGHT=2.0`) | **`9/10 (90.0%)`** | `107.82 tok/s` peak (`m02`), `59.39 tok/s` weighted (`43.4 ms/step`) | **`4.8s`** (`12x` faster) | Zero WDDM spill at `26600 MiB` with `SG_REFRESH=128/64`. |
| `i235` + `i236` (`3df0d69d1` + `upstream/master` merge) | Pending live server eval | Standalone `Qwen3-0.6B` dropped `3.18 -> 2.92 ms/tok` (`342 tok/s`) before `SKIP_SOFTMAX` | — | Restores `FUSED_MUL_MAT_ID_6` for `SHEXP=q5_k` (-160–200 launches/step), `Q4_0` RoPE+SET_ROWS fusion (-28 launches/draft tok), and `dsv4_warm_v2.mcp` (512-tok multi-domain profile). |

### Step-Time Breakdown (at `43.4 ms/step` in `i234`)
- Target verify-8 (`DeepSeek-V4-Flash`): `~22–24 ms/step`.
- Draft 6–7 tokens (`Qwen3-0.6B`): `~19–22 ms/step` (launch-latency bound at ~300 launches/tok).
- **Next optimization targets on the server (after measuring `i235 + i236 + dsv4_warm_v2.mcp`):**
  1. Dense `ffn_up + ffn_gate + SwiGLU` inline `q8_1_cache` in `mmvq.cu` (-28 launches/draft tok).
  2. Fuse `dsv4_hc_comb + post_scale` into `mul_mat_vec_q8_0_splitk` (-86 launches/step on target).
  3. Bounded `K_CAP=2` routed expert deduplication in `mul_mat_vec_q_id6_q8_1`.

---

## 7. Known Pitfalls & Reverted Experiments

1. **Do NOT set `LLAMA_DRAFT_LM_HEAD_SHORTLIST=32768` on `Qwen3-0.6B`:** Qwen3's 151K vocabulary is not English-frequency-sorted; shortlisting drops draft acceptance from `74%` to `25%`.
2. **Do NOT use aggressive `SG_REFRESH=32, SG_REFRESH_EDGE_N=16` during speed runs:** Triggers background NVMe+H2D requant every 16 tokens (~4 steps), adding `+38 ms/step` (`43.4 -> 84.2 ms/step`). Use `128/64` or `0` with a rich `.mcp` profile.
3. **Do NOT set `rows_per_block = 4` in `mul_mat_vec_q_moe`:** Causes `MUL_MAT_ID` unspecified launch failure on RDNA4.
4. **Do NOT serialize all 8 tokens of `shared_expert` onto 1 CTA:** Creates a tail-wave straggler (`+10 ms/step` regression).
5. **Do NOT enable RDNA4 WMMA in `fattn.cu` for `DKQ=512` with `Q8_0` KV cache:** Hangs during warmup.
6. **Do NOT kill `llama-server` with `SIGKILL`/`Stop-Process` to save `LLAMA_MOE_CACHE_PROFILE_OUT`:** `save_profile()` runs in `~llama_moe_cache()`; use `llama-completion` (clean exit) or graceful `SIGINT`.
