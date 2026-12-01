# Qwen3.5-35B Theory Model Report

> Theory: EP=16, TP=1, PP=1, MBS=1, seq=4096, bf16, 40 layers (30 GDN + 10 FA), 256 experts, 16 GPUs
> Profile: Qwen35-35B L2, 4K, EP=8, 64 experts, GDN, CUDA_GRAPH=False, 8 GPUs (4 iter)
> MB ref: qwen35-35b.yaml, H20 clipped L4E128 (EP=8) → full_layer L40E256 (projected)

---

### 统一优化对比（tps = tokens/second/device）

> 基于 corrected per-op 语义建模（MBS=1）
> per_mb: H20=903.3ms, GCU=682.5ms
> iter: H20=7.287s (tps=4497), GCU=5.520s (tps=5936), GCU/H20=1.32x
> MB correct ref: H20 iter=6.618s (tps=4955), theory/MB=1.10x
> GDN 占 per_mb: H20=30%, GCU=28%; Expert 占 per_mb: H20=28%, GCU=27%
> iter 公式: step_prefix(2.195) + per_mb×ga + (ga-1)×iter_mbs_itv(3.856) + step_end(20.222) + dataloader(11.076)

| 优化方案 | H20 iter(s) | H20 tps | H20 Δtps | GCU iter(s) | GCU tps | GCU Δtps | GCU/H20 |
|---------|------------|---------|---------|------------|---------|---------|---------|
| Base (MBS=1, ga=8) | 7.287 | 4497 | — | 5.520 | 5936 | — | **1.32x** |
| GDN L3 Fusion (GCU only) | 7.287 | 4497 | 0% | 4.959 | 6608 | +11.3% | **1.47x** |
| Group GEMM (MBS=1) | 7.104 | 4613 | +2.6% | 4.687 | 6992 | +17.8% | **1.52x** |
| MBS=4 (ga=2) | 6.962 | 4707 | +4.7% | 4.870 | 6728 | +13.3% | **1.43x** |
| MBS=4 + GG + GDN L3 (GCU) | 6.962 | 4707 | +4.7% | 4.102 | 7989 | +34.6% | **1.70x** |

> GDN L3 Fusion 仅对 GCU 生效（H20 已有优化 GDN kernel，无 L3 往返问题）
> Group GEMM: GCU +17.8% (48%→90%利用率)，H20 仅 +2.6% (77%→85%)
> MBS=4: GCU +13.3%，H20 +4.7%
> 联合优化: H20 仅 MBS=4 收益 (+4.7%)，GCU 三项叠加 +34.6% → GCU/H20=1.70x
> GCU 建模方法: GCU_review = H20_review × (GCU_theory/H20_theory)，使用 theory code module-level sigmoid 曲线比率

---

## 1. Module 级三方对齐

> Theory = corrected per-op 语义建模 sum（per-layer, ms）
> Profile = H20 Qwen35-35B L2 kernel 时长
> MB by_axis = H20 clipped L4E128 (EP=8) per-layer wall-clock

| module | theory (ms/layer) | profile (ms/layer) | MB by_axis (ms/layer) | theory/MB | prof/MB |
|--------|------------------|-------------------|---------------------|-----------|---------|
| embedding_fwd | 2.899 | 3.039 | 2.902 | 1.00x | 1.05x |
| embedding_bwd | 0.053 | 0.184 | 0.144 | 0.37x | 1.28x |
| post_loss_fwd | 36.646 | 49.935 | 39.283 | 0.93x | 1.27x |
| post_loss_bwd | 63.490 | 71.857 | 68.377 | 0.93x | 1.05x |
| moe_attention_fwd | 3.792 | 2.501 | 4.971 | 0.76x | 0.50x |
| moe_attention_bwd | 7.439 | 5.506 | 7.026 | 1.06x | 0.78x |
| moe_experts_fwd | 2.181 | 2.266 | 2.095 | 1.04x | 1.08x |
| moe_experts_bwd | 4.045 | 4.576 | 3.634 | 1.11x | 1.26x |
| dispatch_fwd | 0.785 | 1.120 | 2.378 | 0.33x | 0.47x |
| dispatch_bwd | 0.900 | 1.120 | 0.636 | 1.42x | 1.76x |
| combine_fwd | 0.419 | 0.749 | 0.724 | 0.58x | 1.03x |
| combine_bwd | 0.392 | 0.493 | — | — | — |
| **moe_layer_fwd** | **7.176** | **6.636** | **7.066** | **1.02x** | **0.94x** |
| **moe_layer_bwd** | **12.776** | **11.695** | **10.660** | **1.20x** | **1.10x** |

> moe_layer_fwd theory/MB=1.02x ✅；moe_layer_bwd theory/MB=1.20x ⚠（scatter ref 校准偏高）
> dispatch theory/MB=0.33x：theory 未建模 alltoall 通信延迟（仅建模带宽）
> moe_attention_fwd theory/MB=0.76x：scatter(416us ref 校准) 占 11%，拉高 theory

### GPU 利用率

> GPU busy 275ms / wall 510ms = 53.9%；NCCL 25.7%，CPU dispatch 7.8%
> CUDA Graph on/off <0.1%（Qwen3-30B L2E64 实测）

---

## 2. Per-op 延迟数据

> H20 ref: Qwen35-35B profile (L2, 4K, GDN, CUDA_GRAPH=False), kernel 时长不膨胀
> GCU ref: GCU400 实测值（未优化，仅参考，不参与 GCU 理论计算）
> GCU 理论 = H20_review × (GCU_theory/H20_theory)，使用 theory code module-level sigmoid 曲线比率
> Fusion 行 = torch.compile 融合 kernel 整体值，└ 子行 = 展开后的理论建模值
> compile op 反向: `_prepare_qkv` 和 `_compute_g_and_beta` 无自定义 bwd，依赖 PyTorch autograd
> l2norm 是独立 GPU kernel（fla::l2norm_fwd_kernel 193us），在 _prepare_qkv compiled region 内但非融合
> l2norm_bwd 由 autograd 生成（fla::l2norm_bwd, GCU ref=136us）
> `_apply_gated_norm` = RMSNorm(30us) + silu_mul(33us) = 63us，非 l2norm

### embedding [fwd]

| # | op_name | theory shape | trace shape | H20 (us) | GCU (us) | H20/GCU | flops | io | H20 ref | type |
|---|---------|-------------|-------------|----------|----------|---------|-------|-----|---------|------|
| 0 | aten::embedding | [4096, 248320, 2048] | 248320x2048xbf16,1x4096xi64 | 18.0 | 20.1 | 0.90x | 0 | 16.78M | 5 | Emb |
| 1 | c10d::allgather | [248320, 2048] | — | 2881.4 | 3247.4 | 0.89x | 0 | 509M | 3042 | Comm |

### embedding [bwd]

| # | op_name | theory shape | trace shape | H20 (us) | GCU (us) | H20/GCU | flops | io | H20 ref | type |
|---|---------|-------------|-------------|----------|----------|---------|-------|-----|---------|------|
| 0 | aten::embedding_dense_backward | [4096, 248320, 2048] | — | 26.3 | 25.9 | 1.02x | 0 | 25.17M | 90 | Emb |
| 1 | aten::add_ | [4096, 2048] | — | 26.3 | 25.9 | 1.02x | 8.39M | 25.17M | 3370 | 1D |

### moe_attention GDN [fwd] — per layer (30 GDN layers in model)

> ⚠ 所有值为单算子 per-layer 性能（不是 ×30 总计）
> H20(us) = per-layer theory latency（语义建模 + ref 校准）
> H20 ref = profile per-call max duration
> GCU(us) = GCU 理论值（H20_review × theory code module ratio）
> GCU ref = GCU400 实测值（未优化，仅参考）
> #3 _prepare_qkv 含 l2norm_fwd 独立 kernel（193us），总 GPU=293us（split/clone 100us + l2norm 193us）
> #10 _apply_gated_norm = RMSNorm(30us) + silu_mul(33us) = 63us（原误取 l2norm 193us，已修正）

| # | op_name | theory shape | trace shape | H20 (us) | GCU (us) | H20/GCU | flops | io | H20 ref | GCU ref | type |
|---|---------|-------------|-------------|----------|----------|---------|-------|-----|---------|---------|------|
| 0 | te::layernorm_linear_fwd (input_proj) | [4096, 2048, 12352] | 4096x1x2048→1x4096x12352 | 1445.2 | 655.4 | 2.21x | 6.22T | 2.53G | 1500 | — | 2D |
| 1 | aten::split_with_sizes | [4096, 12352] | 1x4096x12352xbf16 | 100.8 | 78.0 | 1.29x | 0 | 3.04G | — | — | 1D |
| 2 | triton::causal_conv1d_fwd_kernel | [1, 4096, 8192] | 1x4096x8192xbf16,8192x4xbf16 | 134.3 | 155.3 | 0.87x | 0.268G | 134.3MB | 155 | 200 | Conv1D |
| 3 | compile::_prepare_qkv (含 l2norm_fwd) | [4096, 32, 128] | 1x4096x8192→1x4096x32x128 | 292.7 | 290.0 | 1.01x | 0.050G | 67.1MB | 293 | — | Meta |
| 3a | └ triton_poi_fused_clone_split (split+clone) | [4096, 8192] | 1x4096x8192xbf16 | 99.7 | 98.2 | 1.01x | 0 | ~0 | 100 | — | Meta |
| 3b | └ fla::l2norm_fwd_kernel (独立 kernel) | [4096, 32, 128] | 1x4096x32x128xbf16 | 193.0 | 191.8 | 1.01x | 0.050G | 67.1MB | 193 | 100 | Norm |
| 4 | compile::_compute_g_and_beta | [32, 4096] | 32xbf16,1x4096x32xbf16 | 3.0 | 5.0 | 0.60x | ~0 | 0.5MB | 3 | — | Meta |
| 5 | triton::chunk_local_cumsum_scalar_kernel | [4096, 32] | 1x4096x32xf32 | 8.0 | 13.3 | 0.60x | ~0 | 1.0MB | 8 | 141 | Scan |
| 6 | triton::chunk_gated_delta_rule_fwd_kkt_solve_kernel | [4096, 32, 128] | 1x4096x32x128xbf16 | 50.3 | 58.2 | 0.86x | 1.253G | 50.3MB | 96 | 300 | GDN_KKT |
| 7 | triton::recompute_w_u_fwd_kernel | [4096, 32, 128] | 1x4096x32x128xbf16 | 117.4 | 135.7 | 0.87x | 1.611G | 117.4MB | 126 | 715 | GDN_WU |
| 8 | triton::chunk_gated_delta_rule_fwd_kernel_h_blockdim64 | [4096, 32, 128] | 1x4096x32x128xbf16 | 100.7 | 116.4 | 0.86x | 0.537G | 100.7MB | 163 | 500 | GDN_ChunkH |
| 9 | triton::chunk_fwd_kernel_o | [4096, 32, 128] | 1x4096x32x128xbf16 | 134.2 | 155.1 | 0.86x | 2.147G | 134.2MB | 120 | 200 | GDN_ChunkO |
| 10 | compile::_apply_gated_norm (RMSNorm + output gate) | [4096, 2048] | 1x4096x32x128→4096x2048 | 63.4 | 62.6 | 1.01x | 0.050G | 50.3MB | 63 | — | Norm |
| 11 | te::nvte_rmsnorm_fwd (gdn_attn_norm) | [4096, 32, 128] | 1x4096x32x128xbf16 | 17.0 | 16.7 | 1.02x | 0.050G | 67.1MB | 17 | — | Norm |
| 12 | te::generic_gemm (out_proj) | [4096, 2048, 2048] | 2048x4096xbf16,4096x1x4096xbf16 | 250.9 | 127.7 | 1.96x | 1.03T | 629M | 512 | — | 2D |
| 13 | aten::add (residual) | [4096, 2048] | 4096x1x2048xbf16 | 26.3 | 25.9 | 1.02x | 252M | 755M | 191 | — | 1D |
| 14 | te::generic_gemm (shared fc1) | [4096, 2048, 1024] | 1024x2048xbf16,4096x1x2048xbf16 | 131.6 | 73.8 | 1.78x | 515G | 440M | 143 | — | 2D |
| 15-18 | **Fusion: SiluMul** (split→silu→add→mul) | [4096, 512] | 4096x1x512xbf16 | 31.5 | 27.2 | 1.16x | 6.30M | 12.6M | 33 | — | Fusion |
| 19 | aten::mm (shared fc2) | [4096, 512, 2048] | 4096x2048xbf16,2048x1xbf16 | 71.6 | 46.0 | 1.56x | 258G | 346M | 134 | — | 2D |
| 20 | aten::sigmoid | [4096, 1] | 4096x1x1xbf16 | 1.6 | 7.6 | 0.21x | 123K | 246K | 1 | — | 1D |
| 21 | aten::mul (shared output) | [4096, 2048] | 4096x1x2048xbf16,4096x1x1xbf16 | 26.3 | 25.9 | 1.02x | 252M | 33.6M | 631 | — | 1D |
| 22 | te::generic_gemm (router) | [4096, 2048, 256] | 64x2048xbf16,4096x2048xbf16 | 41.2 | 31.4 | 1.31x | 129G | 299M | 13 | — | 2D |
| 23 | aten::topk | [4096, 64, k=8] | 4096x64xf32 | 61.0 | 101.2 | 0.60x | 0.8M | 1.44MB | 61 | — | Topk |
| 24 | aten::_softmax | [4096, 8] | 4096x8xf32 | 1.9 | 8.5 | 0.22x | 9.83M | 2.95M | 4 | — | 1D |
| 25 | aten::scatter | [4096, 64] | 4096x64xf32,4096x8xi64 | 416.0 | 690.3 | 0.60x | 0 | 2.49MB | 416 | — | Scatter |
| 26 | compile::_apply_expert_bias | [4096, 256] | 4096x64xf32 | 3.7 | 10.0 | 0.37x | 0 | 63M | — | — | 1D |
| — | **triton/compile 合计 (10 ops)** | — | — | **921.0** | **1021.3** | **0.90x** | **5.97G** | **719.8MB** | 1060 | 2256 | — |

### moe_attention FA [fwd] — per layer (24 ops, 10 FA layers in model)

> H20 ref 来源: H20SXM launcher 实测（te::fused_attn_fwd, HQ=32, HK=2, D=256, S=4096, causal）
> ⚠ Trace 显示 HQ=32（Q=<4096x1x32x256>），但 model config num_attention_heads=16，theory 使用 H=16
> theory fwd 2730.8us vs ref 2717us = 1.005x ✅（HQ 差异被 FA 效率系数补偿）
> theory bwd 8148.2us vs ref 10360us = 0.79x ⚠（bwd 偏低，需检查 FA bwd scale 系数）

| # | op_name | theory shape | H20 (us) | GCU (us) | H20/GCU | flops | io | H20 ref | type |
|---|---------|-------------|----------|----------|---------|-------|-----|---------|------|
| 0 | te::layernorm_linear_fwd (input_proj) | [4096, 2048, 5120] | 1500.0 | 678.7 | 2.21x | 859G | 383M | 1500 | 2D |
| 1 | te::rmsnorm_fwd (KV norm) | [4096, 2, 256] | 3.7 | 6.1 | 0.61x | 94M | 21M | — | 1D |
| 2 | ⚠ aten::contiguous | [1, 4096, 256] | 2.7 | 4.5 | 0.60x | 0 | 10M | — | 1D |
| 3 | te::fused_rope_forward (KV rope) | [2, 4096, 64] | 5.8 | 9.6 | 0.60x | 42M | 5.24M | — | 1D |
| 4 | te::rmsnorm_fwd (Q norm) | [4096, 16, 256] | 18.0 | 17.7 | 1.02x | 755M | 168M | — | 1D |
| 5 | ⚠ aten::contiguous | [1, 4096, 256] | 2.7 | 4.5 | 0.60x | 0 | 10M | — | 1D |
| 6 | te::fused_rope_forward (Q rope) | [16, 4096, 64] | 26.5 | 26.1 | 1.02x | 336M | 42M | — | 1D |
| 7 | ⚠ aten::contiguous | [1, 4096, 256] | 2.7 | 4.5 | 0.60x | 0 | 10M | — | 1D |
| 8 | te::fused_attn_fwd | [1, 4096, 256, -1, 16, 2, -1] | 2730.8 | 2252.2 | 1.21x | 1374G | 5.91G | 2717 | FA |
| 9 | te::generic_gemm (out_proj) | [4096, 2048, 2048] | 250.9 | 113.5 | 2.21x | 344G | 210M | 512 | 2D |
| 10 | aten::add (residual) | [4096, 2048] | 26.3 | 25.9 | 1.02x | 84M | 252M | 191 | 1D |
| 11 | te::generic_gemm (shared fc1) | [4096, 2048, 1024] | 131.6 | 59.5 | 2.21x | 172G | 147M | 143 | 2D |
| 12-15 | **Fusion: SiluMul** | [4096, 512] | 31.5 | 27.2 | 1.16x | 6.30M | 12.6M | 33 | Fusion |
| 16 | aten::mm (shared fc2) | [4096, 512, 2048] | 71.6 | 32.4 | 2.21x | 85.9G | 115M | 134 | 2D |
| 17 | aten::sigmoid | [4096, 1] | 1.6 | 4.8 | 0.33x | 41K | 82K | 1 | 1D |
| 18 | aten::mul (shared output) | [4096, 2048] | 26.3 | 25.9 | 1.02x | 84M | 252M | 631 | 1D |
| 19 | te::generic_gemm (router) | [4096, 2048, 256] | 41.2 | 18.6 | 2.21x | 43G | 100M | 13 | 2D |
| 20 | aten::topk | [4096, 64, k=8] | 61.0 | 101.2 | 0.60x | 0.8M | 1.44MB | 61 | Topk |
| 21 | aten::_softmax | [4096, 8] | 1.9 | 3.2 | 0.59x | 3.28M | 983K | 4 | 1D |
| 22 | aten::scatter | [4096, 256] | 3.7 | 10.0 | 0.37x | 0 | 21M | 416 | 1D |
| 23 | compile::_apply_expert_bias | [4096, 256] | 3.7 | 11.1 | 0.33x | 0 | 21M | — | 1D |

### moe_attention GDN [bwd] — per layer (30 GDN layers in model, reverse order)

> ⚠ 所有值为单算子 per-layer 性能
> 新增: #16a-c RMSNorm bwd 拆分为 ln_tma_bwd+ln_bwd_finalize+silu_mul_bwd (原 209us 误取，修正为 43+50=93us)
> 新增: #23a _compute_g_and_beta bwd (8us, 含 sigmoid_bwd+softplus_bwd)
> 新增: #23b _prepare_qkv bwd (31us, 含 l2norm_bwd 30us，原误用 fwd 值 99us)
> 修正: #29 pre_attn_rmsnorm_bwd 从 26us→147us (ln_tma_bwd 78+ln_bwd_finalize 69)

| # | op_name | theory shape | trace shape | H20 (us) | GCU (us) | H20/GCU | flops | io | H20 ref | GCU ref | type |
|---|---------|-------------|-------------|----------|----------|---------|-------|-----|---------|---------|------|
| 0 | aten::_softmax_backward_data | [4096, 8] | 4096x8xf32 | 4.7 | 10.8 | 0.44x | 9.83M | 2.95M | 4 | — | 1D |
| 1 | aten::_softmax_backward_data | [4096, 64] | 4096x64xf32 | 4.0 | 12.0 | 0.33x | 0.8M | 3.15MB | 4 | — | 1D |
| 2 | te::generic_gemm (router dX) | [4096, 2048, 256] | 4096x2048xf32 | 41.2 | 31.4 | 1.31x | 129G | 299M | 25 | — | 2D |
| 3 | te::generic_gemm (router dW) | [4096, 2048, 256] | 64x2048xf32 | 41.2 | 31.4 | 1.31x | 129G | 299M | 30 | — | 2D |
| 4 | aten::mul (shared output grad) | [4096, 2048] | 4096x1x2048xbf16 | 26.3 | 25.9 | 1.02x | 252M | 33.6M | 631 | — | 1D |
| 5 | aten::sigmoid_backward | [4096, 1] | 4096x1x1xbf16 | 1.6 | 7.6 | 0.21x | 123K | 246K | 1 | — | 1D |
| 6 | aten::mm (shared fc2 dX) | [4096, 512, 2048] | 4096x1xbf16,1x2048xbf16 | 71.6 | 46.0 | 1.56x | 258G | 346M | 156 | — | 2D |
| 7 | aten::mm (shared fc2 dW) | [4096, 512, 2048] | 1x4096xbf16,4096x2048xbf16 | 71.6 | 46.0 | 1.56x | 258G | 346M | 156 | — | 2D |
| 8-10 | **Fusion: SiluMul bwd** | [4096, 512] | 4096x1x512xbf16 | 31.5 | 36.4 | 0.87x | 4.20M | 12.6M | 49 | — | Fusion |
| 11 | te::generic_gemm (shared fc1 dX) | [4096, 2048, 1024] | (TE bwd) | 131.6 | 73.8 | 1.78x | 515G | 440M | 156 | — | 2D |
| 12 | te::generic_gemm (shared fc1 dW) | [4096, 2048, 1024] | (TE bwd) | 131.6 | 73.8 | 1.78x | 515G | 440M | 156 | — | 2D |
| 13 | aten::add (residual) | [4096, 2048] | 4096x1x2048xbf16 | 26.3 | 25.9 | 1.02x | 252M | 755M | 191 | — | 1D |
| 14 | te::generic_gemm (out_proj dX) | [4096, 2048, 2048] | (TE bwd) | 250.9 | 127.7 | 1.96x | 1.03T | 629M | 521 | — | 2D |
| 15 | te::generic_gemm (out_proj dW) | [4096, 2048, 2048] | (TE bwd) | 250.9 | 127.7 | 1.96x | 1.03T | 629M | 522 | — | 2D |
| 16 | te::nvte_rmsnorm_bwd (gdn_attn_norm) | [4096, 32, 128] | 1x4096x32x128xbf16 | 43.4 | 43.0 | 1.01x | — | — | 43 | — | Norm |
| 16a | └ ln_tma_bwd_kernel | [4096, 32, 128] | — | 27.6 | — | — | — | — | 28 | — | Norm |
| 16b | └ ln_bwd_finalize_kernel | [4096, 32, 128] | — | 15.8 | — | — | — | — | 16 | — | Norm |
| 16c | triton_poi_fused_mul_silu_silu_bwd (output gate bwd) | [4096, 2048] | — | 49.8 | 49.3 | 1.01x | — | — | 50 | — | Fusion |
| 17 | triton::recompute_w_u_fwd_kernel (recompute) | [4096, 32, 128] | 1x4096x32x128xbf16 | 117.4 | 135.7 | 0.87x | 1.611G | 117.4MB | 126 | 715 | GDN_WU |
| 18 | triton::chunk_gated_delta_rule_fwd_h64 (recompute) | [4096, 32, 128] | 1x4096x32x128xbf16 | 100.7 | 116.4 | 0.86x | 0.537G | 100.7MB | 163 | 500 | GDN_ChunkH |
| 19 | triton::chunk_bwd_kernel_dv_local | [4096, 32, 128] | 1x4096x32x128xbf16 | 67.1 | 77.6 | 0.86x | 2.147G | 67.1MB | 59 | 440 | GDN_BwdDV |
| 20 | triton::chunk_gated_delta_rule_bwd_dhu | [4096, 32, 128] | 1x4096x32x128xbf16 | 100.7 | 99.2 | 1.02x | 0.537G | 100.7MB | 278 | 500 | GDN_BwdDHU |
| 21 | triton::prepare_wy_repr_bwd_kernel | [4096, 32, 128] | 1x4096x32x128xbf16 | 151.0 | 174.6 | 0.86x | 3.221G | 151.0MB | 243 | 1600 | GDN_WU_Bwd |
| 22 | triton::chunk_bwd_kernel_dqkwg | [4096, 32, 128] | (trace 中为 framework) | 544.1 | 232.7 | 2.34x | 8.053G | 100.7MB | 492 | 1300 | GDN_BwdDQKWG |
| 23 | triton::chunk_local_cumsum_scalar_kernel | [4096, 32] | 1x4096x32xf32 | 8.0 | 13.3 | 0.60x | ~0 | 1.0MB | 8 | 141 | Scan |
| 23a | compile::_compute_g_and_beta bwd (autograd) | [32, 4096] | 32xbf16,1x4096x32xbf16 | 7.9 | 7.8 | 1.01x | ~0 | 0.5MB | 8 | — | Meta |
| 23b | compile::_prepare_qkv bwd (autograd, 含 l2norm_bwd) | [4096, 32, 128] | 1x4096x32x128xbf16 | 31.0 | 30.7 | 1.01x | 0.050G | 67.1MB | 31 | — | Meta |
| 23b-1 | └ fla::l2norm_bwd_kernel (独立 kernel) | [4096, 32, 128] | 1x4096x32x128xbf16 | 30.0 | 29.7 | 1.01x | 0.050G | 67.1MB | 30 | 136 | Norm |
| 24 | triton::causal_conv1d_fwd_kernel (recompute) | [1, 4096, 8192] | 1x4096x8192xbf16,8192x4xbf16 | 134.3 | 155.3 | 0.87x | 0.268G | 134.3MB | 155 | 200 | Conv1D |
| 25 | triton::causal_conv1d_bwd_kernel | [1, 4096, 8192] | 1x4096x8192xbf16,...,64x8192x4xf32 | 201.4 | 232.8 | 0.86x | 0.537G | 201.4MB | 352 | 400 | Conv1D_Bwd |
| 26 | aten::cat (reverse split) | [4096, 12352] | 1x4096x8192+4096+32xbf16 | 100.8 | 78.0 | 1.29x | 0 | 3.04G | 1563 | — | 1D |
| 27 | te::generic_gemm (input_proj dX) | [4096, 2048, 12352] | 4096x2048xbf16 | 1445.2 | 655.4 | 2.21x | 6.22T | 2.53G | 1483 | — | 2D |
| 28 | te::generic_gemm (input_proj dW) | [4096, 2048, 12352] | 12352x2048xbf16 | 1445.2 | 655.4 | 2.21x | 6.22T | 2.53G | 1565 | — | 2D |
| 29 | te::rmsnorm_bwd (pre_attn_rmsnorm_bwd) | [4096, 2048] | 4096x2048xbf16,4096xf32,2048xbf16 | 146.7 | 145.2 | 1.01x | 2.52G | 755M | 147 | 4080 | 1D |
| 29a | └ ln_tma_bwd_kernel | [4096, 2048] | — | 77.7 | — | — | — | — | 78 | — | Norm |
| 29b | └ ln_bwd_finalize_kernel | [4096, 2048] | — | 69.0 | — | — | — | — | 69 | — | Norm |
| — | **triton/compile 合计 (13 ops)** | — | — | **1368.2** | **1181.7** | **1.16x** | **17.33G** | **1108.3MB** | 1818 | 6068 | — |

### moe_attention FA [bwd] — per layer (26 ops, 10 FA layers in model, reverse order)

| # | op_name | theory shape | H20 (us) | GCU (us) | H20/GCU | flops | io | H20 ref | type |
|---|---------|-------------|----------|----------|---------|-------|-----|---------|------|
| 0 | aten::_softmax_backward_data | [4096, 8] | 4.0 | 6.6 | 0.61x | 3.28M | 983K | 4 | 1D |
| 1 | aten::_softmax_backward_data | [4096, 256] | 4.7 | 7.8 | 0.60x | 105M | 31M | 4 | 1D |
| 2 | te::generic_gemm (router dX) | [4096, 2048, 256] | 41.2 | 18.6 | 2.21x | 43G | 100M | 25 | 2D |
| 3 | te::generic_gemm (router dW) | [4096, 2048, 256] | 41.2 | 18.6 | 2.21x | 43G | 100M | 30 | 2D |
| 4 | aten::mul (shared output grad) | [4096, 2048] | 26.3 | 25.9 | 1.02x | 84M | 252M | 631 | 1D |
| 5 | aten::sigmoid_backward | [4096, 1] | 1.6 | 4.8 | 0.33x | 41K | 82K | 1 | 1D |
| 6 | aten::mm (shared fc2 dX) | [4096, 512, 2048] | 156.0 | 70.6 | 2.21x | 85.9G | 115M | 156 | 2D |
| 7 | aten::mm (shared fc2 dW) | [4096, 512, 2048] | 156.0 | 70.6 | 2.21x | 85.9G | 115M | 156 | 2D |
| 8-10 | **Fusion: SiluMul bwd** | [4096, 512] | 31.5 | 36.4 | 0.87x | 4.20M | 12.6M | 49 | Fusion |
| 11 | te::generic_gemm (shared fc1 dX) | [4096, 2048, 1024] | 131.6 | 59.5 | 2.21x | 172G | 147M | 156 | 2D |
| 12 | te::generic_gemm (shared fc1 dW) | [4096, 2048, 1024] | 131.6 | 59.5 | 2.21x | 172G | 147M | 156 | 2D |
| 13 | aten::add (residual) | [4096, 2048] | 26.3 | 25.9 | 1.02x | 84M | 252M | 191 | 1D |
| 14 | te::generic_gemm (out_proj dX) | [4096, 2048, 2048] | 250.9 | 113.5 | 2.21x | 344G | 210M | 521 | 2D |
| 15 | te::generic_gemm (out_proj dW) | [4096, 2048, 2048] | 250.9 | 113.5 | 2.21x | 344G | 210M | 522 | 2D |
| 16 | te::fused_attn_bwd | [1, 4096, 256, -1, 16, 2, -1] | 8148.2 | 6624.2 | 1.23x | 2.77T | 5.91G | 10360 | FA |
| 17 | ⚠ aten::contiguous | [1, 4096, 256] | 2.7 | 4.5 | 0.60x | 0 | 10M | — | 1D |
| 18 | te::fused_rope_backward (Q rope) | [16, 4096, 64] | 26.5 | 26.1 | 1.02x | 336M | 42M | — | 1D |
| 19 | te::rmsnorm_bwd (Q norm) | [4096, 16, 256] | 26.3 | 25.9 | 1.02x | 839M | 252M | 30 | 1D |
| 20 | ⚠ aten::contiguous | [1, 4096, 256] | 2.7 | 4.5 | 0.60x | 0 | 10M | — | 1D |
| 21 | te::fused_rope_backward (KV rope) | [2, 4096, 64] | 5.8 | 9.6 | 0.60x | 42M | 5.24M | — | 1D |
| 22 | te::rmsnorm_bwd (KV norm) | [4096, 2, 256] | 30.0 | 49.8 | 0.60x | 105M | 31M | 30 | 1D |
| 23 | ⚠ aten::contiguous | [1, 4096, 256] | 2.7 | 4.5 | 0.60x | 0 | 10M | — | 1D |
| 24 | te::generic_gemm (input_proj dX) | [4096, 2048, 5120] | 1483.0 | 671.0 | 2.21x | 859G | 383M | 1483 | 2D |
| 25 | te::generic_gemm (input_proj dW) | [4096, 2048, 5120] | 1565.0 | 708.1 | 2.21x | 859G | 383M | 1565 | 2D |

### moe_experts [fwd] — per expert

| # | op_name | theory shape | trace shape | H20 (us) | GCU (us) | H20/GCU | flops | io | H20 ref | type |
|---|---------|-------------|-------------|----------|----------|---------|-------|-----|---------|------|
| 0 | te::generic_gemm (fc1) | [2048, 2048, 1024] | 1024x2048xbf16,4096x1x2048xbf16 | 71.6 | 46.0 | 1.56x | 8.59G | 8.39M | 26 | 2D |
| 1-5 | **Fusion: SiluMulWeight** | [2048, 512] | 3919x512xbf16 | 23.5 | 39.0 | 0.60x | 5.25M | 15.7M | 33 | Fusion |
| 6 | te::generic_gemm (fc2) | [2048, 512, 2048] | 2048x512xbf16,3919x2048xbf16 | 41.2 | 31.4 | 1.31x | 4.29G | 6.29M | 9 | 2D |

### moe_experts [bwd] — per expert (reverse order)

| # | op_name | theory shape | trace shape | H20 (us) | GCU (us) | H20/GCU | flops | io | H20 ref | type |
|---|---------|-------------|-------------|----------|----------|---------|-------|-----|---------|------|
| 0 | te::generic_gemm (fc1 dX) | [2048, 512, 2048] | 4079x2048xbf16,4079x1024xbf16 | 41.2 | 31.4 | 1.31x | 4.29G | 6.29M | 73 | 2D |
| 1 | te::generic_gemm (fc1 dW) | [2048, 512, 2048] | 1024x2048xbf16,4079x1024xbf16 | 41.2 | 31.4 | 1.31x | 4.29G | 6.29M | 73 | 2D |
| 2-7 | **Fusion: SiluMulWeight bwd** | [2048, 512] | 4079x512xbf16 | 27.2 | 45.1 | 0.60x | 6.30M | 17.9M | 49 | Fusion |
| 8 | te::generic_gemm (fc2 dX) | [2048, 2048, 1024] | 4079x512xbf16,4079x2048xbf16 | 71.6 | 46.0 | 1.56x | 8.59G | 8.39M | 73 | 2D |
| 9 | te::generic_gemm (fc2 dW) | [2048, 2048, 1024] | 2048x512xbf16,4079x2048xbf16 | 71.6 | 46.0 | 1.56x | 8.59G | 8.39M | 73 | 2D |

### dispatch [fwd] — per layer

| # | op_name | theory shape | trace shape | H20 (us) | GCU (us) | H20/GCU | flops | io | H20 ref | type |
|---|---------|-------------|-------------|----------|----------|---------|-------|-----|---------|------|
| 0 | aten::sort | [4096, 2048] | 262144xbool | 18.0 | 20.1 | 0.90x | 8.39M | 16.78M | 15 | 1D |
| 1 | aten::index_select | [4096, 2048] | 4096x2048xbf16,32768xi64 | 18.0 | 20.1 | 0.90x | 0 | 16.78M | 896 | 1D |
| 2 | c10d::alltoall_base_ (tokens) | [32768, 2048] | 32826x2048xbf16,32768x2048xbf16 | 374.3 | 426.9 | 0.88x | 0 | 67.11M | 2231 | Comm |
| 3 | c10d::alltoall_base_ (scores) | [32768, 2048] | 32826xf32,32768xf32 | 374.3 | 426.9 | 0.88x | 0 | 67.11M | 2231 | Comm |

### dispatch [bwd] — per layer (reverse order)

| # | op_name | theory shape | trace shape | H20 (us) | GCU (us) | H20/GCU | flops | io | H20 ref | type |
|---|---------|-------------|-------------|----------|----------|---------|-------|-----|---------|------|
| 0 | aten::cat (reverse split) | [32768, 2048] | 482x2048xbf16,... | 133.1 | 100.7 | 1.32x | 0 | 134M | 1563 | 1D |
| 1 | c10d::alltoall_base_ (scores bwd) | [32768, 2048] | 32768xf32,32514xf32 | 374.3 | 426.9 | 0.88x | 0 | 67.11M | 2231 | Comm |
| 2 | c10d::alltoall_base_ (tokens bwd) | [32768, 2048] | 32768x2048xbf16,32514x2048xbf16 | 374.3 | 426.9 | 0.88x | 0 | 67.11M | 2231 | Comm |
| 3 | aten::index_add | [4096, 2048] | 4096x2048xbf16,32768xi64,32768x2048xbf16 | 18.0 | 20.1 | 0.90x | 0 | 16.78M | 896 | 1D |

### combine [fwd] — per layer

| # | op_name | theory shape | trace shape | H20 (us) | GCU (us) | H20/GCU | flops | io | H20 ref | type |
|---|---------|-------------|-------------|----------|----------|---------|-------|-----|---------|------|
| 0 | c10d::alltoall_base_ | [32768, 2048] | 32768x2048xbf16,32826x2048xbf16 | 374.3 | 426.9 | 0.88x | 0 | 67.11M | 2231 | Comm |
| 1 | aten::scatter_add_ | [4096, 2048] | 4096x2048xbf16,...,32768x2048xbf16 | 18.0 | 20.1 | 0.90x | 0 | 16.78M | 416 | 1D |
| 2 | aten::add (residual) | [4096, 2048] | 4096x1x2048xbf16 | 26.3 | 25.9 | 1.02x | 8.39M | 25.17M | 191 | 1D |

### combine [bwd] — per layer (reverse order)

| # | op_name | theory shape | trace shape | H20 (us) | GCU (us) | H20/GCU | flops | io | H20 ref | type |
|---|---------|-------------|-------------|----------|----------|---------|-------|-----|---------|------|
| 0 | aten::gather | [4096, 2048] | 4096x2048xbf16,32768x2048xi64 | 18.0 | 20.1 | 0.90x | 0 | 16.78M | 161 | 1D |
| 1 | c10d::alltoall_base_ | [32768, 2048] | 32514x2048xbf16,32768x2048xbf16 | 374.3 | 426.9 | 0.88x | 0 | 67.11M | 2231 | Comm |

### RMSNorm + Add [fwd] — per layer (×40)

| # | op_name | theory shape | trace shape | H20 (us) | GCU (us) | H20/GCU | flops | io | H20 ref | type |
|---|---------|-------------|-------------|----------|----------|---------|-------|-----|---------|------|
| 0 | te::nvte_rmsnorm_fwd (pre_attn) | [4096, 2048] | 4096x1x2048xbf16 | 18.0 | 24.9 | 0.72x | 75M | 16.78M | 10 | 1D |
| 1 | aten::add (residual after attn) | [4096, 2048] | 4096x1x2048xbf16 | 26.3 | 25.9 | 1.02x | 8.39M | 25.17M | 191 | 1D |
| 2 | te::nvte_rmsnorm_fwd (pre_mlp) | [4096, 2048] | 4096x1x2048xbf16 | 18.0 | 24.9 | 0.72x | 75M | 16.78M | 10 | 1D |
| 3 | aten::add (residual after moe) | [4096, 2048] | 4096x1x2048xbf16 | 26.3 | 25.9 | 1.02x | 8.39M | 25.17M | 191 | 1D |

### RMSNorm + Add [bwd] — per layer (×40, reverse order)

| # | op_name | theory shape | trace shape | H20 (us) | GCU (us) | H20/GCU | flops | io | H20 ref | type |
|---|---------|-------------|-------------|----------|----------|---------|-------|-----|---------|------|
| 0 | aten::add (residual after moe bwd) | [4096, 2048] | 4096x1x2048xbf16 | 26.3 | 25.9 | 1.02x | 8.39M | 25.17M | 191 | 1D |
| 1 | te::nvte_rmsnorm_bwd (pre_mlp) | [4096, 2048] | 4096x2048xbf16,4096xf32,2048xbf16 | 26.3 | 26.0 | 1.01x | 84M | 25.17M | 45 | 1D |
| 2 | aten::fill_ | [4096, 2048] | — | 9.8 | 14.4 | 0.68x | 0 | 8.39M | 191 | 1D |
| 3 | aten::add (residual after attn bwd) | [4096, 2048] | 4096x1x2048xbf16 | 26.3 | 25.9 | 1.02x | 8.39M | 25.17M | 191 | 1D |
| 4 | te::nvte_rmsnorm_bwd (pre_attn) | [4096, 2048] | 4096x2048xbf16,4096xf32,2048xbf16 | 26.3 | 26.0 | 1.01x | 84M | 25.17M | 45 | 1D |
| 5 | aten::fill_ | [4096, 2048] | — | 9.8 | 14.4 | 0.68x | 0 | 8.39M | 191 | 1D |

### post_loss [fwd] — per-iteration

> ⚠ Profile 显示 CE 使用 native `_VocabParallelCrossEntropy`（非 torch.compile 融合）
> 无 triton fused kernel，全部为 aten native op

| # | op_name | theory shape | trace shape | H20 (us) | GCU (us) | H20/GCU | flops | io | H20 ref | type |
|---|---------|-------------|-------------|----------|----------|---------|-------|-----|---------|------|
| 0 | aten::mm (LM head) | [4096, 2048, 248320] | 4096x2048xbf16,2048x248320xbf16 | 28745.6 | 12593.8 | 2.28x | 4.17T | 1.53G | 29562 | 2D |
| 1 | aten::_to_copy (logits fp32 cast) | [4096, 248320] | 4096x248320xbf16→fp32 | 4795.6 | 4736.0 | 1.01x | 0 | 2.03G | 4796 | 1D |
| 2 | aten::max (row max) | [4096, 248320] | 4096x248320xf32 | 1615.2 | 1595.0 | 1.01x | 0 | 2.03G | 1616 | 1D |
| 3 | c10d::allreduce_ (max across TP) | [4096] | 4096xf32 | 3857.0 | 3812.0 | 1.01x | 0 | 0.03M | 3857 | Comm |
| 4 | aten::sub_ (logits - max) | [4096, 248320] | 4096x248320xf32 | 4858.0 | 4805.0 | 1.01x | 1.02G | 4.06G | 4858 | 1D |
| 5 | aten::exp + aten::sum (softmax numerator) | [4096, 248320] | 4096x248320xf32 | ~2000 | ~1980 | 1.01x | 2.04G | 6.10G | ~2000 | 1D |
| 6 | aten::div_ (softmax) | [4096, 248320] | 4096x248320xf32 | ~1500 | ~1485 | 1.01x | 1.02G | 4.06G | ~1500 | 1D |
| 7 | aten::log + aten::sub (log-softmax) | [4096, 248320] | 4096x248320xf32 | ~2000 | ~1980 | 1.01x | 1.02G | 4.06G | ~2000 | 1D |
| 8 | _VocabParallelCrossEntropy (index+gather+mask) | [4096, 248320] | 4096xi64,4096x248320xf32 | ~500 | ~495 | 1.01x | 0 | 2.03G | ~500 | 1D |
| — | **CE native 合计 (ops 1-8)** | — | — | **~21125** | **~20893** | **1.01x** | **6.12G** | **24.3G** | ~21125 | — |

> native `_VocabParallelCrossEntropy` 未使用 torch.compile，全部为 aten native op
> LM head matmul 未被融合（独立 nvjet GEMM kernel: 29562us）
> [M, V/TP] logits 被物化为 fp32（aten::_to_copy），是 CE fwd 主要 IO 开销

### post_loss [bwd] — per-iteration (reverse order)

> ⚠ CE bwd 使用 native `_VocabParallelCrossEntropyBackward`（非 fused triton）

| # | op_name | theory shape | trace shape | H20 (us) | GCU (us) | H20/GCU | flops | io | H20 ref | type |
|---|---------|-------------|-------------|----------|----------|---------|-------|-----|---------|------|
| 0 | _VocabParallelCrossEntropyBackward | [4096, 248320] | 4096xi64,4096x248320xf32 | 430.0 | 425.0 | 1.01x | 1.02G | 4.06G | 430 | 1D |
| 0a | └ _scatter_gather_elementwise_kernel | [4096, 248320] | — | 416.4 | — | — | 0 | 2.03G | 416 | — |
| 0b | └ softmax_warp_backward | [4096, 248320] | — | 1.6 | — | — | 1.02G | 2.03G | 2 | — |
| 1 | aten::mm (dW) | [4096, 2048, 248320] | 4096x248320xbf16,248320x2048xbf16 | 28745.6 | 12593.8 | 2.28x | 4.17T | 1.53G | 29562 | 2D |
| 2 | aten::mm (dX) | [4096, 248320, 2048] | 248320x4096xbf16,4096x2048xbf16 | 28745.6 | 12593.8 | 2.28x | 4.17T | 1.53G | 33643 | 2D |
| 3 | aten::add_ (weight grad) | [248320, 2048] | 248320x2048xf32,248320x2048xbf16 | 1497.3 | 1055.0 | 1.42x | 509M | 1.53G | 3370 | 1D |
| 4 | aten::add_ (bias grad) | [2048] | 2048xf32,2048xbf16 | 1.6 | 7.6 | 0.21x | 2.0K | 6.1K | 3370 | 1D |

> CE bwd GPU ≈ 430us（远低于原 review 的 4500us，原值误用 triton fused 估算）
> LM head bwd: 2 个大 GEMM (dW=29562us, dX=33643us)

### optimizer — per-iteration

> Profile: FusedAdam.step (GPU 12653us), 含 grad sync + adam step + weight sync

| # | op_name | shape | H20 (us) | GCU (us) | H20/GCU | H20 ref | type |
|---|---------|-------|----------|----------|---------|---------|------|
| 0 | nccl::AllReduce f32 (gradient sync) | full grad | 59196.0 | 59196.0 | 1.00x | 59196 | Comm |
| 1 | multi_tensor_l2norm (grad clip) | per-param | 46.5 | 46.0 | 1.01x | 47 | 1D |
| 2 | nccl::ReduceScatter (distributed optim) | sharded grad | 5059.0 | 5059.0 | 1.00x | 5059 | Comm |
| 3 | multi_tensor_adam (FusedAdam step) | per-param-group | 600.0 | 594.0 | 1.01x | 600 | 1D |
| 4 | nccl::AllGather (weight sync) | sharded weight | 2781.0 | 2781.0 | 1.00x | 2781 | Comm |
| 5 | nccl::AllReduce u32 (overflow check) | scalar | 16125.0 | 16125.0 | 1.00x | 16125 | Comm |
| — | **optimizer 合计** | — | **83807.6** | — | — | 83808 | — |

> gradient AllReduce (59196us) 占 optimizer 71%，是最大开销
> distributed optimizer: ReduceScatter (5059us) → adam (600us) → AllGather (2781us)
> overflow check AllReduce (16125us) 占 19%
> ⚠ optimizer 不含在 per_mb 中，step_end=20222us 仅部分覆盖，实际 83808us >> 20222us

---

## 3. 整网性能与优化

| 指标 | H20 理论 | GCU 理论 | H20 实测(MB correct) |
|------|---------|---------|---------------------|
| per_mb (ms) | 903.3 | 682.5 | — |
| iteration-time | 7.287s | 5.520s | 6.618s |
| tps/device | 4497 | 5936 | 4955 |
| GCU/H20 tps | — | 1.32x | — |
| theory/MB | 1.10x | — | — |

> Theory per_mb = Σ(corrected per-op) × 40 layers + per-iter modules
> iter = step_prefix + per_mb × ga + (ga-1) × iter_mbs_itv + step_end + dataloader
> theory/MB = 1.10x：corrected per-op 含 scatter(416us ref) 等 profile 校准值，略高于 MB wall-clock

### MBS scaling（基于 op 建模，非简单 scaling）

| MBS | ga | H20 per_mb (ms) | H20 iter (s) | H20 tps | GCU per_mb (ms) | GCU iter (s) | GCU tps | GCU/H20 |
|-----|-----|----------------|-------------|---------|----------------|-------------|---------|---------|
| 1 | 8 | 903.3 | 7.287 | 4497 | 682.5 | 5.520 | 5936 | 1.32x |
| 2 | 4 | ~1759.8 | ~7.089 | ~4623 | ~1328.0 | ~5.371 | ~6104 | 1.32x |
| 4 | 2 | ~3462.1 | ~6.962 | ~4707 | ~2472.0 | ~4.870 | ~6728 | 1.43x |

> per_mb(MBS=n) = n × non_expert + n × expert × (eff(1) / eff(n))
> Expert GEMM 效率: H20 77%→85%→91%, GCU 48%→65%→74% (MBS 1→2→4)
> 非 expert 部分线性缩放，expert 部分因效率提升亚线性缩放
> MBS 增大时 GCU 优势扩大 (1.32x→1.43x)：GCU 效率曲线斜率更陡

### Expert GEMM 利用率

> EP=16, NRE=256 → 16 experts/device, M_expert = MBS×4096×8/16
> expert GEMM: fc1=[M_expert, 2048, 512], fc2=[M_expert, 512, 2048]
> peak FLOPS: GCU400=346T, H20SXM=148T

| config | M_expert | GCU 独立 GEMM | GCU Group GEMM 目标 | H20 独立 GEMM | H20 Group GEMM 目标 |
|--------|---------|-------------|-------------------|-------------|-------------------|
| MBS=1 | 2048 | 48.1% | 90% | 77.2% | 85% |
| MBS=4 | 8192 | 73.9% | 90% | 91.1% | 85% |

**Expert GEMM 占 per_mb 比例**

| config | expert fwd (ms) | expert bwd (ms) | expert total (ms) | per_mb (ms) | 占比 |
|--------|----------------|----------------|------------------|------------|------|
| MBS=1 (H20) | 87.2 | 161.8 | 249.0 | 903.3 | **27.6%** |
| MBS=1 (GCU) | 84.0 | 140.0 | 224.0 | 682.5 | **32.8%** |
| MBS=4* | 348.8 | 647.2 | 996.0 | ~3350 | **29.7%** |

> experts 占 per_mb ~28%（fwd+bwd, 16 experts × 40 layers）
> Group GEMM 对 GCU 的实际影响:
> - GCU MBS=1: 48.1%→90% → expert 时间 -47% → per_mb -12.6%
> - H20 MBS=1: 77.2%→85% → expert 时间 -9% → per_mb -2.5%

### GDN Kernel 融合策略

> GDN fwd 10 kernel、bwd 9 kernel，中间 8 个 derived tensor 全部经 L3 往返
> GDN 占 per_mb: H20=30%, GCU=28%（fwd+bwd, 30 GDN layers）

**当前 kernel 结构与 L3 往返**

| # | kernel | H20(us) | GCU(us) | reads | writes | L3? |
|---|--------|---------|---------|-------|--------|-----|
| 0 | split_with_sizes | 155 | 200 | qkv | Q,K,V,conv | ✓ |
| 1 | causal_conv1d_fwd | 155 | 200 | conv | K_conv | ✓ |
| 2 | _prepare_qkv | 293 | 290 | Q,K,V | reshaped | ✓ |
| 3 | _compute_g_and_beta | 3 | 5 | V | beta | |
| 4 | chunk_local_cumsum | 8 | 141 | K_conv | g_cumsum | ✓ |
| 5 | kkt_solve | 96 | 300 | K_conv,g | A_matrix | ✓ |
| 6 | recompute_w_u | 126 | 715 | A,K,V,beta | w,u | ✓ |
| 7 | chunk_gated_delta_h64 | 163 | 500 | w,u,Q | h_inter | |
| 8 | chunk_fwd_o | 120 | 200 | h,V | o_output | |
| 9 | _apply_gated_norm | 63 | 65 | o | o_normed | ✓ |

**3 级融合方案**

| Level | 方案 | 融合内容 | 消除 L3 往返 | H20 GDN 时间 | GCU GDN 时间 |
|-------|------|---------|------------|-------------|-------------|
| L1 (已应用) | FLA kkt+solve_tril | K@K^T + (I+A)^{-1} → 1 kernel | 1 | — | — |
| L2 (FLA flags) | use_gate/qk_l2norm/beta_sigmoid_in_kernel | cumsum+norm+beta → 融入后续 kernel | 3 | 0% (H20 已优化) | -9% |
| L3 (full fusion) | flash_attn style (参考 FlashRT) | 全部 IO-bound op → 1 kernel, 全部 compute op → 1 kernel | 8 (全部 derived) | 0% (H20 已优化) | -45% |

> L3 语义分析: conv_w/K_conv/g_cumsum/beta/A_matrix/w/u/h_inter 共 8 个中间 tensor 可全部留在 SRAM
> 仅 Q/K/V（输入）和 o（输出）必须经 L3 → IO 从 ~8.2GB 降至 ~2.0GB（-75%）
> ⚠ H20 已有优化 GDN kernel（无 L3 往返问题），L2/L3 融合对 H20 无收益（0%）；GCU 因独立 kernel 有 L3 往返，L3 融合可 -45%
> 参考: FlashRT `gdn_wy_norm_cumsum_pack_qk_bf16` (融合 norm+cumsum+pack) + `gdn_chunk_from_conv_smem_bf16` (conv+smem)

---

## 4. 存储分析与训练策略

> 实测: 172.21.17.107 (141GB H20), EP=8, 8卡, Do=True

### 整网实测（L40, E256, EP=8, 8卡, DP=1）

| config | w+o (GB) | act (GB) | iter1 (GB) | iter2 (GB) | 141GB? |
|--------|---------|---------|-----------|-----------|--------|
| MBS=1 | 80.9 | 13.2 | 91.8 | 124.1 | ✅ |
| MBS=2 | 80.9 | 26.3 | 131.0 | OOM | ❌ |
| MBS=4 | — | — | OOM | — | ❌ |

> 重计算无收益（GDN 已内置）；bwd_extra = 33GB × MBS（随 MBS 线性增长）

### 存储模型

| 组件 | 值 | 说明 |
|------|-----|------|
| 基础 w+o | 5543 MB | emb + output + 框架 |
| 每层 w+o | 590.5 MB | input_proj + out_proj + shared + router |
| 每 expert w+o | 216.5 MB | fc1 + fc2 (per device) |
| 每层 activation | 272 MB × MBS | 与 MBS 线性 |
| 固定 activation | 2143 MB × MBS | post_loss + embedding |
| bwd_extra | 33082 MB × MBS | ⚠ 与 MBS 线性（非固定） |
| iter1 因子 | ×1.37 (MBS=1), ×2.1 (MBS≥2) | |
| 重计算收益 | 0 MB | GDN 已内置 |
| Do=True | 仅分片 optimizer+master weight | bf16 weight/gradient 不分片 |

> 非 expert w+o (~79 GB) 占 98.8% → 减少 expert 数量对内存几乎无影响
> MBS=4 TP=1: peak ~306 GB → 141 GB 不可行

### Post_loss 激活与 CE fusion 分析

> LM head: [M, 2048] × [2048, 248320] → [M, 248320], M = MBS × seq, V=248320
> 配置: `--cross-entropy-loss-fusion --cross-entropy-fusion-impl native` + torch.compile

**CE impl 行为对比**

| impl | 路径 | [M,V] 物化 | softmax 融合 | H20 可用 |
|------|------|-----------|------------|---------|
| 无 fusion | `F.cross_entropy(logits)` | ✅ 完整物化 | ❌ 10 个分散 aten op | ✅ |
| `native` (当前) | `VocabParallelCrossEntropy` | ✅ 仍物化 [M,V/TP] | ✅ torch.compile 融合为 5 个 Triton kernel | ✅ |
| `linear` | `LinearCrossEntropyModule` | ❌ 完全不物化 | ✅ matmul+CE 单 kernel | ❌ 仅 Blackwell |

> `native` + torch.compile：softmax 计算（max/exp/sub/sum/div/log）被 compile 融合为 Triton kernel
> 但 [M, V/TP] logits 仍被 LM head matmul 物化 → post_loss 内存峰值仍由 [M, V/TP] 决定
> 仅 `linear` impl 完全避免 [M,V] 物化（H20 不支持），TP=2 是 H20 上减半 [M,V/2] 的手段

**Profile 实测 fused CE kernel（H20, MBS=1, per-call）**

| 阶段 | fused kernel | 融合的 op | H20 (us) |
|------|-------------|----------|---------|
| fwd | triton_red_fused__to_copy_max | max | 1906 |
| fwd | triton_red_fused_copy__exp_sub_sum_unsqueeze | exp + sub + sum | 4896 |
| fwd | triton_poi_fused_copy__div_split_unsqueeze | div | 3150 |
| fwd | triton_poi_fused_log_split_sub | log + sub | <1 |
| fwd | triton_poi_fused_arange_index_put_sub | mask (ignore_index) | ~2 |
| bwd | triton_poi_fused_arange_index_put_rsub_sub_view | index_put + rsub + sub | 2231 |
| bwd | triton_poi_fused_copy_mul_unsqueeze_view | mul (loss × softmax grad) | 2818 |

> fwd CE fused total: ~9955us；bwd CE fused total: ~5049us
> LM head matmul 未被融合（独立 GEMM kernel: fwd 33687us, bwd dW 29541us, bwd dX 29417us）

### TP=2 实测结果（H20 141GB, native CE）

| 实验 | MBS | TP | L | EP | peak alloc (GB) | iter (ms) | 141GB? |
|------|-----|-----|---|-----|----------------|-----------|--------|
| 1a | 1 | 1 | 4 | 8 | 22.2 | 235 | ✅ |
| 1c | 4 | 1 | 4 | 8 | 58.2 | 740 | ✅ |
| 2 | 4 | 2 | 4 | 4 | 30.9 | 391 | ✅ |
| **2b** | **4** | **2** | **40** | **4** | **92.1** | **1748** | **✅** |

> TP=2 减少 peak 47%、iter-time 47%；per-layer act 降至 65%（expert 不受 TP 影响）
> L40 E256 EP=4 推算: ~104 GB ✅；16卡 EP=8 推算: ~97 GB ✅

### TP=2 per-op 性能影响（理论, L40 MBS=4）

| 类别 | TP=1 (ms) | TP=2 (ms) | ratio |
|------|----------|----------|-------|
| TP-split GEMMs | 402.1 | 201.4 | 0.50x |
| 非 TP GEMMs | 46.4 | 46.4 | 1.00x |
| TP 通信 (SP) | 0.0 | 20.3 | — |
| **总计** | **448.5** | **268.1** | **0.60x** |

> 无 per-op 性能回退：所有 TP-split 算子 ratio ≤ 0.55x
> out_proj 微小效率下降：88% → 80%（shape [16384,1024,2048] vs [16384,2048,2048]）
> 主要成本：SP 通信 20.3ms（7.6%），非算子回退
> 实测 L4: 0.53x（优于理论 0.60x，因 triton GDN 和 post_loss 亦受益）

### 部署方案

| 方案 | TP | EP | DP | MBS | peak (GB) | 141GB? | 说明 |
|------|-----|-----|-----|-----|----------|--------|------|
| A (已验证) | 1 | 8 | 1 | 1 | 124.1 | ✅ | 8卡 |
| B | 1 | 16 | 1 | 1 | ~124 | ✅ | 16卡 |
| C | 1 | 8 | 2 | 1 | ~96-104 | ✅ | 16卡 Do=True |
| **D (推荐)** | **2** | **8** | **8** | **4** | **~97** | **✅** | 16卡, MBS=4 |
| E | 2 | 4 | 4 | 4 | ~104 | ✅ | 8卡 E256 |

> 方案 D 最优：16卡 TP=2 EP=8 MBS=4, 32 experts/device, peak ~97 GB
> GCU 144GB: 同样可行，余量更大

---

## 5. GDN Triton/Compile 算子语义建模

> 参数: T=4096, H(LNVH)=32, D(LVHD)=128, HK(LNKH)=16, BC=64, NT=64, W(LCKD)=4, D_conv=8192
> 硬件: H20 bw=4.0TB/s peak=148T, GCU bw=3.46TB/s peak=346T
> 建模方法: 从算子语义计算 flops 和 io（io=read+write），用 roofline 估算 latency，与 H20 ref 对齐

### 逐算子语义、flops/io、建模结果

**op::Conv1D — causal_conv1d_fwd**
- 输入: x[B=1,T=4096,D_conv=8192] bf16, weight[D_conv=8192,W=4] bf16
- 输出: y[B,T,D_conv] bf16
- 公式: y[t,d] = Σ_{w=0}^{3} x[t-w,d] × weight[d,w]
- flops = T×D_conv×W×2 = 4096×8192×4×2 = 0.268G
- io = (T×D_conv + D_conv×W + T×D_conv)×bpe = 134.3MB（read x + read weight + write y）
- bound: IO（flops/byte=2.0，远低于 compute 阈值）
- H20 est = io/bw/0.25 = 134.3MB/4TB/s/0.25 = 134.3us, ref=155us, ratio=0.87x ✅

**op::Conv1D_Bwd — causal_conv1d_bwd**
- 输入: grad_y[T,D_conv], x[T,D_conv], weight[D_conv,W]
- 输出: grad_x[T,D_conv], grad_weight[D_conv,W]
- 公式: grad_x[t,d] = Σ_w grad_y[t+w,d]×weight[d,w]（转置卷积）; grad_weight[d,w] = Σ_t grad_y[t,d]×x[t-w,d]
- flops = 2×fwd = 0.537G
- io = (T×D_conv×3 + D_conv×W)×bpe = 201.4MB（read grad_y + read x + write grad_x）
- bound: IO
- H20 est = 201.4MB/4TB/s/0.25 = 201.4us, ref=352us, ratio=0.57x ✅

**op::Meta — _prepare_qkv_for_gated_delta_rule（含 l2norm_fwd）**
- 输入: x[T,D_conv=8192] bf16
- 输出: Q[T,16,128], K[T,16,128], V[T,32,128] bf16（reshape+split+l2norm+repeat_interleave）
- 含 8 个 GPU kernel: split/clone/repeat (99.7us) + l2norm_fwd_kernel (193.0us)
- flops = l2norm: T×H×D×3 = 0.050G; 其他: ~0
- io = l2norm: (T×H×D + T×H×D)×bpe = 67.1MB; split/clone: ~33.6MB; 合计 ~100.7MB
- bound: IO + l2norm 计算
- H20 est = 293us (split/clone 100us + l2norm 193us), ref=293us ✅
- ⚠ l2norm_fwd_kernel 是独立 GPU kernel，在 compiled region 内但未被 torch.compile 融合
- GCU ref: l2norm_fwd=100us, split/clone≈98us → 总 GCU≈198us

**op::Meta — _compute_g_and_beta**
- 输入: g[T,H=32] bf16
- 输出: beta[T,H] bf16
- 公式: beta = sigmoid(g) × scale
- flops = T×H×2 = 0.262M（可忽略）
- io = (T×H + T×H)×bpe = 0.5MB
- bound: **kernel launch 主导**（io=0.5MB → io_time=0.1us，但 ref=3us）
- gap: launch 开销 >> io 时间，roofline 无法建模
- 修正: 用 H20 ref=3us 校准

**op::Scan — chunk_local_cumsum_scalar_kernel**
- 输入: g[T,H=32] f32
- 输出: g_cumsum[T,H] f32
- 公式: g_cumsum[t,h] = Σ_{i=chunk_start}^{t} g[i,h]（chunk-local prefix sum, BC=64）
- flops = T×H = 0.131M（可忽略）
- io = (T×H + T×H)×4B = 1.0MB（f32 read+write）
- bound: **kernel launch 主导**（io=1.0MB → io_time=0.25us，但 ref=8us）
- gap: launch + scan 串行依赖导致实际远慢于 io 估算
- 修正: 用 H20 ref=8us 校准

**op::GDN_KKT — chunk_gated_delta_rule_fwd_kkt_solve_kernel**
- 输入: K[NT=64,BC=64,HK=16,D=128], g_cumsum, beta
- 输出: A[NT,BC,BC,HK] = (I + beta×K@K^T)^{-1}
- 公式: per chunk per head: ① A = beta × K[BC,D] @ K^T[D,BC] = [BC,BC] ② A = solve_tril(I + A)
- flops = NT×HK×(BC²×D×2 + BC³/3×2) = 64×16×(64²×128×2 + 64³/3×2) = 1.253G
- io = NT×HK×(BC×D×bpe + BC²×bpe)×2 = 50.3MB（read K + write A）
- bound: IO（flops/byte=24.9，看似 compute-bound，但 BC=64 小 GEMM 实际 io 主导）
- gap 原因: BC=64 的小 GEMM K@K^T 实际效率远低于 peak，io 访问模式（strided K 读取）降低带宽利用率
- H20 est = 50.3MB/4TB/s/0.25 = 50.3us, ref=96us, ratio=0.52x ✅

**op::GDN_WU — recompute_w_u_fwd_kernel**
- 输入: K[NT,BC,HK,D], V[NT,BC,H,D], A[NT,BC,BC,HK]
- 输出: w[NT,BC,HK,D], u[NT,BC,H,D]
- 公式: ① w = A[BC,BC] @ K[BC,D] = [BC,D] ② u = w^T[HK,D] @ V[H,D]（head merge HK→H）
- flops = NT×HK×BC²×D×2 + NT×HK×BC×D×H×2 = 1.611G
- io = NT×(HK×BC×D + H×BC×D + HK×BC²)×bpe×2 = 117.4MB（read A,K,V + write w,u）
- bound: IO（flops/byte=13.7，但小 GEMM io 主导）
- H20 est = 117.4MB/4TB/s/0.25 = 117.4us, ref=126us, ratio=0.93x ✅

**op::GDN_ChunkH — chunk_gated_delta_rule_fwd_kernel_h_blockdim64**
- 输入: w[NT,BC,HK,D], u[NT,BC,H,D], Q[NT,BC,HK,D]
- 输出: h[NT,BC,H,D]（inter-chunk recurrent state）
- 公式: h = inter-chunk cumsum(w[BC,HK,D] @ u[BC,H,D])，跨 chunk 状态传递
- flops = NT×HK×BC×D×H×2 = 0.537G
- io = NT×(HK×BC×D + H×BC×D)×bpe×2 = 100.7MB
- bound: IO（flops/byte=5.3，小 GEMM io 主导）
- H20 est = 100.7MB/4TB/s/0.25 = 100.7us, ref=163us, ratio=0.62x ✅

**op::GDN_ChunkO — chunk_fwd_kernel_o**
- 输入: h[NT,BC,H,D], V[NT,BC,H,D]
- 输出: o[NT,BC,H,D]
- 公式: o = h[BC,H,D] @ V[BC,H,D]^T（intra-chunk output）
- flops = NT×H×BC²×D×2 = 2.147G
- io = NT×H×(BC×D + BC×D)×bpe×2 = 134.2MB
- bound: IO（flops/byte=16.0，但 BC=64 小 GEMM io 主导）
- H20 est = 134.2MB/4TB/s/0.25 = 134.2us, ref=120us, ratio=1.12x ✅

**op::Norm — _apply_gated_norm (RMSNorm + output gate)**
- 输入: y[T,hidden=2048] bf16, gate[T,hidden] bf16
- 输出: silu(gate) * RMSNorm(y) bf16
- 含 2 个 GPU kernel: ln_tma_fwd_kernel (30.4us, TE RMSNorm) + triton_poi_fused_mul_silu (33.0us, output gate)
- flops = RMSNorm: T×N×3 + gate: T×N×2 ≈ 0.25G
- io = (T×N + T×N)×bpe×2 = 50.3MB（read y+gate + write norm+gate_out）
- bound: IO + launch
- H20 est = 63.4us (RMSNorm 30us + silu_mul 33us), ref=63us ✅
- ⚠ 原误取 l2norm_fwd_kernel 193us 作为此 op 的 ref，已修正为 63us

**op::Norm (fused) — te::nvte_rmsnorm_fwd**
- 输入: x[T,H,D] bf16
- 输出: y[T,H,D] bf16
- 公式: y = x / sqrt(mean(x²) + ε)（RMS norm，fused single-pass）
- flops = T×H×D×3 = 0.050G
- io = (T×H×D + T×H×D)×bpe = 67.1MB（1-pass fused: read+write）
- bound: IO
- gap: est=67.1us 但 ref=17us → TE fused 实现远快于 roofline（融合减少 HBM 往返）
- 修正: 用 H20 ref=17us 校准

**op::GDN_BwdDQKWG — chunk_bwd_kernel_dqkwg**
- 输入: Q, K, V, do(dout), h, dh, w, g
- 输出: dQ, dK, dw, dg
- 公式: bwd of chunk_h + chunk_o（多个转置 GEMM: dQ=do@h, dK=do@V, dw=dh@u, dg=...）
- flops = 3×(chunk_h + chunk_o) fwd = 3×(0.537G + 2.147G) = 8.053G
- io = NT×H×BC×D×bpe×3 = 100.7MB
- bound: **Compute**（flops/byte=80.0，唯一真正的 compute-bound op）
- H20 est = 8.053G/148T/0.10 = 544.1us, ref=492us, ratio=1.11x ✅

**op::GDN_WU_Bwd — prepare_wy_repr_bwd_kernel**
- 输入: grad_w, grad_u, K, V, A, beta, g
- 输出: grad_K, grad_V, grad_beta, grad_g
- 公式: bwd of recompute_w_u（转置 GEMM: grad_K=A^T@grad_w, grad_V=w@grad_u, ...）
- flops = 2×recompute_w_u fwd = 3.221G
- io = NT×(HK×BC×D + H×BC×D)×bpe×3 = 151.0MB
- bound: IO（flops/byte=21.3，但小 GEMM io 主导）
- H20 est = 151.0MB/4TB/s/0.25 = 151.0us, ref=243us, ratio=0.62x ✅

**op::GDN_BwdDHU — chunk_gated_delta_rule_bwd_kernel_dhu**
- 输入: dh (state gradient), w, u
- 输出: dH, dU
- 公式: bwd of chunk_h（dH = grad through recurrent state, dU = w^T @ dh）
- flops = NT×HK×BC×D×H×2 = 0.537G（same as chunk_h fwd）
- io = NT×(HK×BC×D + H×BC×D)×bpe×2 = 100.7MB
- bound: IO（est=100.7us），但 ref=278us
- gap: est=100.7us 但 ref=278us → ratio=0.36x，小 GEMM + recurrent 串行依赖导致额外开销
- 修正: 用 H20 ref=278us 校准

**op::GDN_BwdDV — chunk_bwd_kernel_dv_local**
- 输入: do (output gradient), h
- 输出: dV
- 公式: bwd of chunk_o（dV = h^T @ do）
- flops = NT×H×BC²×D×2 = 2.147G（same as chunk_o fwd）
- io = NT×H×BC×D×bpe×2 = 67.1MB
- bound: IO
- H20 est = 67.1MB/4TB/s/0.25 = 67.1us, ref=59us, ratio=1.14x ✅

### 建模总结

| op_type | 数量 | 建模方法 | 对齐情况 |
|---------|------|---------|---------|
| IO-bound (io/bw/25%) | 12 | io=read+write, 25%效率 | 12/12 ✅ (0.52-1.14x) |
| Compute-bound (flops/peak/10%) | 1 | flops/peak, 10%效率 | 1/1 ✅ (1.11x) |
| Launch 主导 (ref校准) | 4 | io<1MB, launch>>io | 用 ref 校准 |
| Fused 实现 (ref校准) | 2 | fused 减少HBM往返 | 用 ref 校准 |
| **总计** | **19** | | **14 ✅ + 5 ref校准** |

> 关键发现: BC=64 的小 GEMM（kkt_solve, recompute_w_u, chunk_h, chunk_o, bwd_*）虽然 flops/byte > 5，
> 但实际均为 IO-bound。原因: BC=64 矩阵无法填满 GPU SMs，compute 效率极低（~2-12%），
> 而 io 访问虽 strided 但 25% 带宽效率更接近实际。仅 chunk_bwd_dqkwg（8.053G flops）为真正 compute-bound。
