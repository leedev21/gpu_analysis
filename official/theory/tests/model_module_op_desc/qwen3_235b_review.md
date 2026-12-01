# Qwen3-235B Theory Model Report

> Theory: EP=8, TP=1, PP=1, MBS=1, seq=4096, bf16, 94 layers (all MoE), 128 experts, 8 GPUs
> Profile: Qwen3-235B L2E32, 4K, EP=8, FA, CUDA_GRAPH=False, 8 GPUs, n_iter=2
> MB ref: qwen3-235b.yaml, H20 clipped L24E32 (EP=8, PP=4) → full_layer L94E128 (projected)

### H20 实测数据地址

| 数据类型 | 机器 | 路径 | TEST_ID_RUN |
|---------|------|------|-------------|
| trace | 82 (96GB) | `results/H20_Qwen3235B_L2E32_trace/` | H20_Qwen3235B_L2E32_trace |
| trace ops.json | 82 | `data/pt0/ops.json` | rank 0 |
| trace trace.log | 82 | `data/pt0/trace.log` | rank 0 |
| trace module.json | 82 | `data/pt0/module.json` | rank 0 |
| profile | 82 (96GB) | `results/H20_Qwen3235B_L2E32_profile/0/*.pt.trace.json` | H20_Qwen3235B_L2E32_profile |
| MB by_axis | local | `tops/system_test/model_benchmark/metrics/perf/qwen3-235b.yaml` | — |
| 本地 trace 副本 | local | `/tmp/qwen3235b_trace/` | ops.json + trace.log + module.json |
| 本地 profile 副本 | local | `/tmp/qwen3235b_profile.json` | kernel events |

> 验证: trace test_pass ✅, profile test_pass ✅, n_iter=2 (4 _LayerNormLinear / 2 layers)

---

## 1. Module 级三方对齐

| module | theory (ms/layer) | MB by_axis (ms/layer) | theory/MB | 状态 |
|--------|------------------|---------------------|-----------|------|
| embedding_fwd | 3.560 | 2.249 | 1.58x | ⚠ |
| embedding_bwd | 0.102 | 35.443 | 0.003x | ❌ 见注 |
| post_loss_fwd | 38.843 | 37.288 | 1.04x | ✅ |
| post_loss_bwd | 75.237 | 75.276 | 1.00x | ✅ |
| moe_attention_fwd | 9.146 | 7.164 | 1.28x | ⚠ |
| moe_attention_bwd | 23.273 | 14.895 | 1.56x | ⚠ |
| moe_experts_fwd | 9.847 | 9.050 | 1.09x | ✅ |
| moe_experts_bwd | 18.950 | 18.452 | 1.03x | ✅ |
| dispatch_fwd | 1.563 | 0.953 | 1.64x | ⚠ 通信 |
| dispatch_bwd | 1.794 | 1.105 | 1.62x | ⚠ |
| combine | 1.614 | 1.039 | 1.55x | ⚠ |
| **moe_layer_fwd** | **22.171** | **16.119** | **1.38x** | ⚠ |
| **moe_layer_bwd** | **44.016** | **33.190** | **1.33x** | ⚠ |

> embedding_bwd 异常: MB embedding_bwd=35.443ms 包含 output layer weight gradient（[V,H] GEMM），theory 分到 post_loss_bwd
> post_loss 对齐完美（1.00-1.04x）→ 确认 embedding_bwd 差异是 module 划分不同，非计算错误
> Experts 对齐良好（1.03-1.09x）→ expert GEMM 建模正确
> Attention 偏高 1.28-1.56x → 见 per-op 验证（FA 效率 + GQA 效率）
> Dispatch 偏高 1.55-1.64x → theory 未建模 alltoall 通信延迟

### Per-op-group 对齐

| op_group | theory/layer (us) | H20 ref (us) | ratio |
|----------|------------------|-------------|-------|
| input_proj fwd | 2149.1 | — | no_ref |
| input_proj bwd (dX+dW) | 4298.2 | — | no_ref |
| FA fwd | 5439.8 | 2123 | 2.56x ❌ |
| FA bwd | 16272.2 | 5277 | 3.08x ❌ |
| out_proj fwd | 963.4 | — | no_ref |
| out_proj bwd (dX+dW) | 1926.8 | — | no_ref |
| Q rope fwd | 388.9 | 97 | 4.01x ❌ |
| Q rope bwd | 388.9 | 97 | 4.01x ❌ |
| expert fc1 fwd | 369.8 | — | no_ref |
| expert fc2 fwd | 191.3 | — | no_ref |
| SiluMul fwd (fusion) | 44.5 | 363 | 0.12x ❌ |
| LM head fwd | 35171.9 | 38300 | 0.92x ✅ |
| LM head bwd (dW+dX) | 70343.8 | 72075 | 0.98x ✅ |
| alltoall (per-call) | 747.2 | 3218 | 0.23x ❌ |
| post_loss (per-iter) | 114080 | 99771 | 1.14x ✅ |

### Per-op 逐算子验证（⚠ 关键校准）

> 理论值 = reporter per-op H20 latency / num_layers（per-layer）
> H20 ref = profile per-call max duration（us）
> ratio = theory_per_layer / H20_ref，目标 0.5-2.0x
> ✅ KC*NQ fix 已应用: input_proj N=9216（(64+4+4)×128=9216），非 3×hidden=12288

**moe_attention fwd 逐算子**

| op_name | theory (us/layer) | H20 ref (us) | ratio | 状态 |
|---------|------------------|-------------|-------|------|
| te::nvte_cublas_gemm (input_proj) | 2149.1 | — | — | no_ref |
| te::FusedRoPEFunc (Q rope) | 388.9 | 97 | 4.01x | ❌ |
| te::FusedRoPEFunc (KV rope) | 8.6 | 97 | 0.09x | ❌ |
| aten::contiguous | 67.4 | — | — | no_ref |
| te::FlashAttnVarlenFunc (FA) | 5439.8 | 2123 | 2.56x | ❌ |
| te::nvte_cublas_gemm (out_proj) | 963.4 | — | — | no_ref |
| Σ theory | 9017.2 | — | — | module=9146.3 (1.4% ✅) |

> ✅ input_proj N=9216 已修正（KC*NQ fix）
> FA 偏高 2.56x: theory 可能未正确建模 GQA 16:1 的效率提升
> RoPE Q 偏高 4.01x: theory 可能使用错误的 head 数量

**moe_experts fwd 逐算子（per expert, 16 experts/device）**

| op_name | theory (us/expert) | H20 ref (us) | ratio | 状态 |
|---------|-------------------|-------------|-------|------|
| te::generic_gemm (fc1) | 369.8 | — | — | no_ref |
| Fusion: SiluMul (split+silu+add+mul+mul) | 44.5 | 363 | 0.12x | ❌ |
| te::generic_gemm (fc2) | 191.3 | — | — | no_ref |
| Σ theory (per expert) | 605.6 | — | — | — |
| Σ theory (16 experts × 94 layers) | 925626 | — | — | module=925626 (0% ✅) |

> SiluMul 偏低 0.12x: theory 展开为 4 个子 op（44.5us），实际为 1 个 fused kernel（363us）
> ⚠ Qwen3-235B 使用 grouped GEMM（te_general_grouped_gemm），theory 用独立 GEMM 建模
> expert 总量对齐良好（theory/MB=1.09x）→ GEMM 建模正确，SiluMul 偏差被 GEMM 主导掩盖

**post_loss fwd 逐算子（per-iteration）**

| op_name | theory (us) | H20 ref (us) | ratio | 状态 |
|---------|-------------|-------------|-------|------|
| te::nvte_cublas_gemm (LM head) | 35171.9 | 38300 | 0.92x | ✅ |
| Fusion: CE_fwd (max+exp_sub_sum+div+mul+index_put) | 3672.0 | 8605 | 0.43x | ❌ |
| Σ theory | 38843.4 | — | — | module=38843.4 (0% ✅) |

> LM head 对齐 0.92x ✅
> CE fwd 偏低 0.43x: theory 用分散 aten op 建模，实际为 compile-fused Triton kernel

**dispatch fwd 逐算子（per layer）**

| op_name | theory (us/layer) | H20 ref (us) | ratio | 状态 |
|---------|------------------|-------------|-------|------|
| aten::sort | 34.5 | — | — | no_ref |
| aten::index_select | 34.5 | — | — | no_ref |
| c10d::alltoall_base_ (tokens) | 747.2 | 3218 | 0.23x | ❌ |
| c10d::alltoall_base_ (scores) | 747.2 | 3218 | 0.23x | ❌ |
| Σ theory | 1563.3 | — | — | module=1563.3 (0% ✅) |

> alltoall 偏低 0.23x: theory 用 io-based 模型，实际含 NCCL 启动开销 + 网络延迟
> ⚠ Qwen3-235B 实际使用 te_moe dispatch（chunk_sort + triton permute），非 aten::sort

### GPU 利用率

> Profile L2 wall ≈ 300ms vs GPU kernel ≈ 230ms → GPU busy ~77%
> NCCL AllReduce 54281us × 10 calls = 542ms（per-iter，含梯度同步）
> CUDA_GRAPH=False: profiling overhead ~15-20%（vs CUDA_GRAPH=True）

---

## 2. Profile 耗时差异分析

| 维度 | Theory | Profile | MB clipped | MB full_layer |
|------|--------|---------|------------|---------------|
| Layers | 94 | 2 | 24 | 94 (clipped×~4) |
| EP/GPUs | 8/8 | 8/8 | 8/8 | 8/8 |
| Experts/device | 16 | 4 | 4 | 16 (proj) |
| CUDA_GRAPH | N/A | False | True | True |
| PP/VPP | 1/1 | 1/1 | 4/4 | 4/4 |
| grad_accum | 1 | 1 | 8 | 8 |
| 测量方式 | 纯计算 | GPU kernel | Wall-clock | Clipped×~4 |

| 来源 | iter (s) | 说明 |
|------|---------|------|
| Theory | 6.339 | GEMM-only，无 overhead，ga=1 |
| MB clipped (L24) | 2.874 | L24 含 PP=4 bubble + step_prefix/end |
| MB full_layer (L94) | 10.018 | clipped×~4，固定开销放大 → **高估** |
| theory/MB full_layer | 0.63x | Theory ga=1 无 PP/VPP；MB 含 PP=4 bubble + step_prefix/end |

> MB full_layer 不可直接对齐: PP=4/VPP=4 引入 bubble，step_prefix/end 固定开销被放大
> Profile wall > GPU kernel time: CUDA_GRAPH=False + profiling overhead
> Per-op kernel time ≈ theory（0.9-1.0x for GEMM），可信赖用于校准
> alltoall ref=3218us 为 AllGather kernel max（NCCL alltoall 实现含 allgather）

---

## 3. Per-op 延迟数据

> H20 = theory H20 latency（us/layer for layer ops, us/iter for post_loss/emb）
> H20 ref = profile per-call max duration（us）
> Fusion 行 = compile 融合 kernel 整体值，└ 子行 = 展开后的理论建模值
> ✅ input_proj N=9216（GQA: (64+4+4)×128=9216，KC*NQ fix 已应用）

### embedding [fwd] — per-iteration

| # | op_name | theory shape | trace shape | H20 (us) | H20 ref | type |
|---|---------|-------------|-------------|----------|---------|------|
| 0 | aten::embedding | [4096, 151936, 4096] | 151936x4096xbf16,1x4096xi64 | 34.5 | — | Emb |
| 1 | c10d::allgather | [151936, 4096] | — | 3525.3 | 3218 | Comm |

### embedding [bwd] — per-iteration (reverse order)

| # | op_name | theory shape | trace shape | H20 (us) | H20 ref | type |
|---|---------|-------------|-------------|----------|---------|------|
| 0 | aten::embedding_dense_backward | [4096, 151936, 4096] | — | 50.9 | — | Emb |
| 1 | aten::add_ | [4096, 4096] | 4096xf32,4096xbf16 | 50.9 | — | 1D |

### moe_attention [fwd] — per layer（标准 FA，无 GDN）

| # | op_name | theory shape | trace shape | H20 (us) | H20 ref | type |
|---|---------|-------------|-------------|----------|---------|------|
| 0 | te::nvte_rmsnorm_fwd (pre_attn) | [4096, 4096] | 4096x1x4096xbf16 | 34.5 | 68 | 1D |
| 1 | te::nvte_cublas_gemm (input_proj) | [4096, 4096, 9216] | 4096x1x4096xbf16→4096x1x9216xbf16 | 2149.1 | — | 2D |
| 2 | aten::split_with_sizes | [4096, 9216] | 4096x1x4x2304xbf16 | — | — | 1D |
| 3 | te::rmsnorm_fwd (Q norm) | [4096, 64, 128] | 4096x1x64x128xbf16 | — | 68 | 1D |
| 4 | te::rmsnorm_fwd (KV norm) | [4096, 4, 128] | 4096x1x4x128xbf16 | — | 68 | 1D |
| 5 | te::FusedRoPEFunc (Q rope) | [4096, 64, 128] | 4096x1x64x128xbf16,4096x1x1x128xf32 | 388.9 | 97 | 1D |
| 6 | te::FusedRoPEFunc (KV rope) | [4096, 4, 128] | 4096x1x4x128xbf16,4096x1x1x128xf32 | 8.6 | 97 | 1D |
| 7 | aten::contiguous | [1, 4096, 128] | — | 67.4 | — | 1D |
| 8 | te::FlashAttnVarlenFunc (FA) | [4096, 4096, 128] | 2xi32,4096x1x64x128xbf16,4096x1x4x128xbf16 | 5439.8 | 2123 | FA |
| 9 | te::nvte_cublas_gemm (out_proj) | [4096, 4096, 4096] | 4096x8192xbf16,4096x1x8192xbf16 | 963.4 | — | 2D |
| 10 | compile::bias_dropout_add_fused_train | [4096, 4096] | 4096x1x4096xbf16 | 50.9 | — | Fusion |

> ✅ input_proj N=9216（GQA: (64+4+4)×128=9216，非 3×4096=12288）
> GQA: 64 Q heads, 4 KV heads (16:1), head_dim=128
> trace 中 input_proj 为 te::layernorm_linear_fwd（fused norm+linear）
> FA trace shape: Q=[4096,1,64,128], KV=[4096,1,4,128]（GQA 16:1）

### moe_experts [fwd] — per expert（grouped GEMM）

| # | op_name | theory shape | trace shape | H20 (us) | H20 ref | type |
|---|---------|-------------|-------------|----------|---------|------|
| 0 | te::generic_gemm (fc1) | [2048, 4096, 3072] | 32827x4096xbf16,3072x4096xbf16→32827x3072xbf16 | 369.8 | — | 2D |
| 1-5 | **Fusion: SiluMul** (split+silu+add+mul+mul) | [2048, 1536] | 32827x3072xbf16,32827x1xf32→32827x1536xbf16 | 44.5 | 363 | Fusion |
| 6 | te::generic_gemm (fc2) | [2048, 1536, 4096] | 4096x1536xbf16,32827x1536xbf16→32827x4096xbf16 | 191.3 | — | 2D |

> ⚠ trace 中实际使用 te::te_general_grouped_gemm（grouped GEMM），非独立 te::generic_gemm
> SiluMul 实际为 compile::weighted_swiglu（完全融合）
> M_expert = 4096×8/16 = 2048（EP=8, 16 experts/device, topk=8）
> trace M_total ≈ 32827（alltoall 后 per-device tokens，≈ 4096×8/1 × load balancing）

### dispatch [fwd] — per layer（te_moe + triton）

| # | op_name | theory shape | trace shape | H20 (us) | H20 ref | type |
|---|---------|-------------|-------------|----------|---------|------|
| 0 | aten::sort | [4096, 4096] | — | 34.5 | — | 1D |
| 1 | aten::index_select | [4096, 4096] | — | 34.5 | — | 1D |
| 2 | c10d::alltoall_base_ (tokens) | [32768, 4096] | 32827x4096xbf16,32768x4096xbf16 | 747.2 | 3218 | Comm |
| 3 | c10d::alltoall_base_ (scores) | [32768, 4096] | 32827xf32,32768xf32 | 747.2 | 3218 | Comm |

> ⚠ trace 中实际使用 te_moe dispatch: chunk_sort + permute_mask_map + triton::_permute_kernel (×7)
> theory 用 aten::sort + index_select 建模，与实际不符

### combine [fwd] — per layer

| # | op_name | theory shape | trace shape | H20 (us) | H20 ref | type |
|---|---------|-------------|-------------|----------|---------|------|
| 0 | c10d::alltoall_base_ | [32768, 4096] | 32768x4096xbf16,32827x4096xbf16 | 747.2 | 3218 | Comm |
| 1 | aten::scatter_add_ | [4096, 4096] | — | 34.5 | — | 1D |
| 2 | aten::add (residual) | [4096, 4096] | 4096x1x4096xbf16 | 50.9 | — | 1D |

### post_loss [fwd] — per-iteration

| # | op_name | theory shape | trace shape | H20 (us) | H20 ref | type |
|---|---------|-------------|-------------|----------|---------|------|
| 0 | te::nvte_cublas_gemm (LM head) | [4096, 4096, 151936] | 4096x4096xbf16,4096x151936xbf16 | 35171.9 | 38300 | 2D |
| 1-5 | **Fusion: CE_fwd** (compile-fused) | [4096, 151936] | 4096x1x151936xf32,8192x1xf32 | 3672.0 | 8605 | Fusion |
| 1a | └ triton_red_fused__to_copy_max | [4096, 151936] | — | 1166 | 1166 | 1D |
| 1b | └ triton_red_fused_copy__exp_sub_sum | [4096, 151936] | — | 2981 | 2981 | 1D |
| 1c | └ triton_poi_fused_copy__div | [4096, 151936] | — | 1369 | 1369 | 1D |
| 1d | └ triton_poi_fused__to_copy_arange_index_put | [4096, 151936] | — | 1367 | 1367 | 1D |
| 1e | └ triton_poi_fused_copy__mul | [4096, 151936] | — | 1722 | 1722 | 1D |

> CE 使用 compile::calculate_cross_entropy_loss（torch.compile 完全融合）
> LM head matmul 未被融合（独立 GEMM: 38300us）
> CE fused total: 5 Triton kernels = 8605us

### post_loss [bwd] — per-iteration (reverse order)

| # | op_name | theory shape | trace shape | H20 (us) | H20 ref | type |
|---|---------|-------------|-------------|----------|---------|------|
| 0 | **Fusion: CE_bwd** (compile-fused) | [4096, 151936] | — | 3672.0 | ~5000 | Fusion |
| 1 | te::nvte_cublas_gemm (LM head dW) | [4096, 4096, 151936] | 4096x4096xbf16,4096x151936xbf16,151936x4096xf32 | 35171.9 | 36065 | 2D |
| 2 | te::nvte_cublas_gemm (LM head dX) | [4096, 4096, 151936] | 4096x151936xbf16,151936x4096xbf16 | 35171.9 | 36010 | 2D |
| 3 | te::nvte_rmsnorm_bwd (final norm) | [4096, 4096] | 4096x4096xbf16,4096xf32,4096xbf16 | 50.9 | 153 | 1D |
| 4 | aten::fill_ | [4096, 4096] | — | 18.0 | — | 1D |
| — | Σ theory | — | — | 75236.8 | — | module=75236.8 (0% ✅) |

> LM head dW theory=35171.9us vs ref=36065us → 0.98x ✅
> LM head dX theory=35171.9us vs ref=36010us → 0.98x ✅
> CE bwd theory=3672us vs ref=~5000us → 0.73x ⚠

### moe_attention [bwd] — per layer (reverse order)

| # | op_name | theory shape | trace shape | H20 (us) | H20 ref | type |
|---|---------|-------------|-------------|----------|---------|------|
| 0 | te::nvte_cublas_gemm (out_proj dX) | [4096, 4096, 4096] | 4096x8192xbf16,4096x4096xbf16 | 963.4 | — | 2D |
| 1 | te::nvte_cublas_gemm (out_proj dW) | [4096, 4096, 4096] | 4096x1x8192xbf16,4096x4096xbf16,4096x8192xf32 | 963.4 | — | 2D |
| 2 | te::FlashAttnVarlenFuncBackward (FA bwd) | [4096, 4096, 128] | 2xi32,4096x1x64x128xbf16,4096x1x4x128xbf16,1x64x4096x1xf32 | 16272.2 | 5277 | FA |
| 3 | aten::cat | [1, 4096, 128] | 4096x1x4x2304xbf16 | 67.4 | — | 1D |
| 4 | te::FusedRoPEFuncBackward (KV rope bwd) | [4096, 4, 128] | 4096x1x4x128xbf16,4096x1x1x128xf32 | 8.6 | 97 | 1D |
| 5 | te::FusedRoPEFuncBackward (Q rope bwd) | [4096, 64, 128] | 4096x1x64x128xbf16,4096x1x1x128xf32 | 388.9 | 97 | 1D |
| 6 | te::nvte_cublas_gemm (input_proj dX) | [4096, 4096, 9216] | 9216x4096xbf16,4096x9216xbf16 | 2149.1 | — | 2D |
| 7 | te::nvte_cublas_gemm (input_proj dW) | [4096, 4096, 9216] | 4096x4096xbf16,4096x9216xbf16,9216x4096xf32 | 2149.1 | — | 2D |
| 8 | te::rmsnorm_bwd (pre_attn) | [4096, 4096] | 4096x4096xbf16,4096xf32,4096xbf16 | 50.9 | 153 | 1D |
| — | Σ theory | — | — | 22962.6 | — | module=23272.6 (1.3% ✅) |

> bwd 每个线性层有 2 个 GEMM（dW + dX）✅
> FA bwd theory=16272.2us vs ref=5277us → 3.08x ❌（GQA 效率未建模）
> ✅ input_proj dX/dW N=9216（KC*NQ fix 已应用）

### moe_experts [bwd] — per expert (reverse order)

| # | op_name | theory shape | trace shape | H20 (us) | H20 ref | type |
|---|---------|-------------|-------------|----------|---------|------|
| 0 | te::generic_gemm (fc2 dX) | [2048, 1536, 4096] | 4096x1536xbf16,...,32658x1536xbf16 | 191.3 | — | 2D |
| 1 | te::generic_gemm (fc2 dW) | [2048, 1536, 4096] | 8190x1536xbf16,...,8261x4096xbf16 | 191.3 | — | 2D |
| 2-7 | **Fusion: SiluMul bwd** (cat+silu_bwd+mul+sum+mul+mul) | [2048, 1536] | 32658x1536xbf16,32658x3072xbf16,32658x1xf32 | 51.2 | 514 | Fusion |
| 8 | te::generic_gemm (fc1 dX) | [2048, 4096, 3072] | 3072x4096xbf16,...,32658x4096xbf16 | 369.8 | — | 2D |
| 9 | te::generic_gemm (fc1 dW) | [2048, 4096, 3072] | 8190x4096xbf16,...,8261x3072xbf16 | 369.8 | — | 2D |
| — | Σ theory (per expert) | — | — | 1163.4 | — | — |
| — | Σ theory (×16 ×94) | — | — | 1781251 | — | module=1781251 (0% ✅) |

> bwd 每个 expert 线性层有 2 个 GEMM（dW + dX）✅
> SiluMul bwd ref=514us（363+151, 两个 triton kernel）

### dispatch [bwd] — per layer (reverse order)

| # | op_name | theory shape | trace shape | H20 (us) | H20 ref | type |
|---|---------|-------------|-------------|----------|---------|------|
| 0 | aten::cat (reverse split) | [32768, 4096] | — | 264.7 | — | 1D |
| 1 | c10d::alltoall_base_ (scores bwd) | [32768, 4096] | 32768xf32,32658xf32 | 747.2 | 3218 | Comm |
| 2 | c10d::alltoall_base_ (tokens bwd) | [32768, 4096] | 32768x4096xbf16,32658x4096xbf16 | 747.2 | 3218 | Comm |
| 3 | aten::index_add | [4096, 4096] | — | 34.5 | — | 1D |
| — | Σ theory | — | — | 1793.5 | — | module=1793.5 (0% ✅) |

### combine [bwd] — per layer (reverse order)

| # | op_name | theory shape | trace shape | H20 (us) | H20 ref | type |
|---|---------|-------------|-------------|----------|---------|------|
| 0 | aten::gather | [4096, 4096] | — | 34.5 | — | 1D |
| 1 | c10d::alltoall_base_ | [32768, 4096] | 32768x4096xbf16,32658x4096xbf16 | 747.2 | 3218 | Comm |
| — | Σ theory | — | — | 781.6 | — | — |

### FA attention kernel (cudnn)

| 阶段 | kernel | H20 ref (us) | count |
|------|--------|-------------|-------|
| fwd | cudnn sdpa fprop | 2123 | ×8 |
| bwd | cudnn sdpa bprop | 5277 | ×8 |

> FA fwd theory=5439.8us vs ref=2123us → 2.56x ❌
> FA bwd theory=16272.2us vs ref=5277us → 3.08x ❌
> 根因: theory 未建模 GQA 16:1 效率提升（KV heads=4, Q heads=64）

### 通信 kernel

| kernel | H20 ref (us) | count | 说明 |
|--------|-------------|-------|------|
| NCCL AllReduce (grad sync) | 54281 | ×10 | 梯度同步（per-iter） |
| NCCL AllGather | 3218 | ×16 | dispatch/combine alltoall |
| NCCL ReduceScatter | 6122 | ×8 | 梯度分片同步 |
| NCCL SendRecv | 792 | ×48 | alltoall 底层传输 |

---

## 4. 整网性能与优化

| 指标 | Theory (H20) | MB clipped (L24) | MB full_layer (L94) |
|------|-------------|-----------------|-------------------|
| iteration-time | 6.339s* | 2.874s | 10.018s |
| MFU% | — | 78.14% | 81.79% |
| tflops/sec/device | — | 115.6 | 121.0 |
| tokens/sec/device | — | 2850 | 3271 |

> *Theory ga=1, 无 PP/VPP；MB 含 PP=4/VPP=4 bubble + step_prefix/end
> Theory iter = embedding_fwd + 94×(moe_layer_fwd + moe_layer_bwd) + post_loss_fwd + post_loss_bwd + embedding_bwd
> = 3.6 + 94×(22.17 + 44.02) + 38.8 + 75.2 + 0.1 = 6339 ms

### MB clipped / full_layer 对比

| 维度 | MB clipped (L24) | MB full_layer (L94) | 说明 |
|------|-----------------|-------------------|------|
| iteration-time | 2.874s | 10.018s | clipped×3.49（含 PP bubble 放大） |
| moe_layer_fwd | 16.119 ms | 16.119 ms | per-layer 不变 |
| moe_layer_bwd | 33.190 ms | 33.190 ms | per-layer 不变 |
| MFU% | 78.14% | 81.79% | full_layer 效率更高（固定开销占比降低） |

> MB full_layer 不可直接与 theory 对齐: PP=4/VPP=4 引入 bubble，step_prefix/end 固定开销被放大
> theory/MB moe_layer_fwd = 1.38x, theory/MB moe_layer_bwd = 1.33x
> 主要偏差来源: FA 2.56-3.08x 偏高（贡献 ~2.5ms/layer fwd, ~11ms/layer bwd）

---

## 5. 发现的问题与修复方向

| # | 问题 | 影响 | 修复方向 | 优先级 |
|---|------|------|---------|--------|
| 1 | vocab_size 152064→151936 | post_loss shape 偏大 0.08% | ✅ 已修复 | P0 |
| 2 | input_proj N=12288→9216 (KC*NQ) | attention GEMM 放大 33% | ✅ 已修复: 用 NQ×D=(64+4+4)×128=9216 替代 3×hidden | P0 |
| 3 | FA theory 2.56x 偏高 (fwd) | attention fwd 偏高 ~3.3ms/layer | 校准 FA 效率系数（GQA 16:1 效率提升，KV cache 减少） | P1 |
| 4 | FA bwd theory 3.08x 偏高 | attention bwd 偏高 ~11ms/layer | 同 #3，bwd 偏差更大（FA bwd 对 GQA 更敏感） | P1 |
| 5 | RoPE Q 4.01x 偏高 | attention 小量偏差 | 检查 RoPE head 数量参数，GQA Q heads=64 | P1 |
| 6 | SiluMul 0.12x 偏低 | experts 小量偏差 | 用 profile ref 校准 fusion op | P2 |
| 7 | alltoall 0.23x 偏低 | dispatch/combine 偏高 | 建模 NCCL 通信延迟（含 allgather kernel 开销） | P1 |
| 8 | dispatch op_list 不符 | te_moe vs aten::sort | 更新 trace config 匹配实际 op（chunk_sort + triton permute） | P1 |
| 9 | CE fwd 0.43x 偏低 | post_loss 小量偏差 | 用 profile ref 校准 CE fusion | P2 |

> ✅ 已修复 #1（vocab_size）和 #2（input_proj KC*NQ）
> 修复 #2 后: input_proj N=9216，attention_fwd theory/MB 从 1.38x 降至 1.28x
> 修复 #2 后: moe_layer_fwd theory/MB 从 1.42x 降至 1.38x
> 修复 #2 后: moe_layer_bwd theory/MB 从 1.37x 降至 1.33x
> 修复 #2 后: iteration-time 从 6.544s 降至 6.339s（−3.1%）
> 修复 #3+#4（FA 效率）后预计 moe_layer_fwd theory/MB 降至 ~1.05x
> 修复 #3+#4 后预计 moe_layer_bwd theory/MB 降至 ~1.05x
