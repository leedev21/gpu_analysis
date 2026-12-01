# Operator Semantic Model Format Specification
#
# 定位: 算子建模分析文档 (NOT 计算引擎)
#
# 职责:
#   1. 描述算子数学公式和语义
#   2. 手动推导 flops/io/bound 分析 (建模工作表)
#   3. 估算 latency 并与实测 ref 对比
#   4. 分析结果用于构建 basic/*.yaml + trace/*.yaml
#
# 与 basic/trace 的关系:
#   - 计算 (维度提取, flops/io 计算) 由 basic + trace 双层机制负责
#   - semantic model 是分析层, 与 basic op:: 条目 1:1 映射
#   - semantic model 的分析结论写入 basic (flops/io 系数, schema) 和 trace (mapping)
#
# 不包含:
#   - bindings (维度提取) → 由 basic schema 模式匹配负责
#   - flops_formula/io_formula (计算公式) → 由 basic 系数 + performance/*.py 负责
#   - handler (Python 委托) → 不需要, 计算走 basic+trace

# ============================================================================
# 格式规范
# ============================================================================

# --- 基本信息 ---
# op_name:           对应 basic/*.yaml 中的 op::XXX (1:1 映射)
# description:       人类可读描述
# category:          计算类别 (gemm/elementwise/reduction/attention/comm/memory/conv/custom)
# formula:           数学公式 (LaTeX 或伪代码)
# inputs:            输入描述 (name + 语义 shape + dtype)
# outputs:           输出描述

# --- flops 分析 ---
# flops_analysis:
#   derivation:       推导过程 (如 "T×D_conv×W×2 (MAC=2 ops)")
#   result:           数值结果 (如 "0.268G" 或精确数字)
#   breakdown:        可选, 分类拆解 (如 {2D: ..., 1D: ...})

# --- io 分析 ---
# io_analysis:
#   derivation:       推导过程 (如 "read x + read weight + write y")
#   read:             读取量明细
#   write:            写入量明细
#   total_bytes:      总 IO 字节数 (含 bpe 换算)
#   total_elements:   总 IO 元素数 (不含 bpe)

# --- bound 分析 ---
# bound_analysis:
#   type:             compute | io | balanced
#   flops_per_byte:   计算密度 (flops / bytes)
#   threshold:        compute/io 分界阈值 (来自硬件参数)
#   explanation:      判定说明

# --- latency 估算 ---
# latency_estimate:
#   method:           估算方法 (io_bound / compute_bound / roofline)
#   formula:          估算公式 (如 "io / bw / efficiency")
#   hw_estimates:     per-hardware 估算值 + 实测 ref + ratio
#     H20SXM:
#       estimated:    估算 latency (us)
#       measured_ref: 实测 latency (us) (来自 profile/launcher)
#       ratio:        estimated / measured
#       status:       ✅ / ❌ / ⚠

# --- basic/trace 映射 ---
# basic_ref:         对应的 basic op:: 条目名 (1:1)
# trace_refs:        对应的 trace 条目名列表 (1:N)
# basic_config:      建议写入 basic/*.yaml 的配置 (flops 系数, io 系数, schema)
# trace_config:      建议写入 trace/*.yaml 的配置 (mapping)

# --- 精度模型 ---
# precision:
#   sensitive:        是否精度敏感
#   ulp:              per-dtype ULP 误差上限
#   risk_ops:         精度风险子操作
#   ref_impl:         参考实现路径

# ============================================================================
# 示例: Conv1D (causal_conv1d_fwd)
# ============================================================================

op::Conv1D:
  description: "Causal 1D convolution: y[t,d] = Σ_{w=0}^{W-1} x[t-w,d] × weight[d,w]"
  category: conv
  formula: "y[t,d] = Σ_{w=0}^{W-1} x[t-w,d] × weight[d,w]"

  inputs:
    - name: x
      shape: [B, T, D_conv]
      dtype: bf16
      example: [1, 4096, 8192]
    - name: weight
      shape: [D_conv, W]
      dtype: bf16
      example: [8192, 4]

  outputs:
    - name: y
      shape: [B, T, D_conv]
      dtype: bf16

  flops_analysis:
    derivation: "T×D_conv×W×2 (每个元素 W 次 MAC, MAC=2 ops) + silu ~5 ops/elt"
    result: "4096×8192×(4×2+5) = 436,207,616 (0.44G)"
    breakdown: {mac: "T×D_conv×W", scale: 2, silu: "5×T×D_conv"}

  io_analysis:
    derivation: "fla causal_conv1d_fwd_kernel 每程序对 [BT,BD] x tile 做 W 次移位
      load (for i_w in tl.static_range(-W+1, 1)) + 1 次 y store — 按发射的
      load/store 指令计数 (L1<->L2 级), 而非理想 DRAM 流量"
    read:
      x_tap_loads: "W×B×T×D = 4×1×4096×8192 = 134,217,728 elements (W 次重复 load)"
      weight: "D_conv×W = 8192×4 = 32,768 elements"
    write:
      y: "B×T×D_conv = 33,554,432 elements"
    total_elements: "167,804,928"
    total_bytes: "335.6MB (bf16, bpe=2)"

  bound_analysis:
    type: io
    flops_per_byte: "436M / 335.6MB = 1.3"
    threshold: "~100 (H20 compute/memory 分界)"
    explanation: "flops/byte=1.3 远低于阈值, IO bound"

  latency_estimate:
    method: io_bound
    formula: "io_bytes / bw / efficiency"
    hw_estimates:
      H20SXM:
        estimated: 106.9
        measured_ref: 156.0
        ratio: 0.69
        status: "✅"
        params: {bw: "4TB/s", efficiency: 0.8, io_units: "W+1=5"}
        note: >-
          2026-09-03 校准: 旧模型 (理想 DRAM io=2 单位) est 43.96µs, 0.28x 低估。
          根因: (1) kernel 每 tap 重复 load x tile W 次; (2) 1024 线程/块 + 46-48
          regs → ~1 块/SM, 4096 小块 50+ 波次, 有效带宽仅 ~0.96TB/s (24% 峰值);
          (3) x 为 input_proj 输出切片, 行 stride 12352 vs D 8192 (66% 行利用率)。
          按 W+1 io 单位计数后 0.69x (trace p50 139.8µs → 0.76x)。

  basic_ref: "op::Conv1D"
  trace_refs: ["triton::causal_conv1d_fwd_kernel"]
  basic_config:
    type: "std,1D"
    schema:
      - "x:<TxD>, weight:<DxW> -> <TxD>"
      - "x:<BxTxD>, weight:<DxW> -> <BxTxD>"
    flops: 13
    io: 5
  trace_config:
    triton::causal_conv1d_fwd_kernel:
      basic: op::Conv1D
      mapping: {inputs: [0, 2], outputs: [1]}

  precision:
    sensitive: true
    ulp: {fp16: 2, bf16: 2, fp32: 0}
    risk_ops: [mac_accumulation]

# ============================================================================
# 示例: GDN (gated_delta_net) — 复杂算子, profile ref 校准
# ============================================================================

op::GDN:
  description: "Gated DeltaNet: linear attention with gated delta rule update"
  category: custom
  formula: |
    h_t = h_{t-1} × (1-α_t) + β_t × v_t × k_t^T
    o_t = q_t × h_t

  inputs:
    - {name: q, shape: [B, T, D], dtype: bf16}
    - {name: k, shape: [B, T, D], dtype: bf16}
    - {name: v, shape: [B, T, D], dtype: bf16}
    - {name: alpha, shape: [B, T, D], dtype: bf16}
    - {name: beta, shape: [B, T, D], dtype: bf16}
  outputs:
    - {name: y, shape: [B, T, D], dtype: bf16}

  flops_analysis:
    derivation: "Per timestep: state update (2×D²) + output (2×D²) + gates (3×D) ≈ 4×D²"
    result: "4096 × 4 × 128² = 268,435,456 (0.268G, D=128)"
    breakdown: {state_update: "2×D²×T", output: "2×D²×T", gate: "3×D×T"}

  io_analysis:
    derivation: "read q/k/v/α/β (5×B×T×D) + read/write h (2×D²) + write y (B×T×D)"
    total_elements: "~3,178,496"
    total_bytes: "~6.4MB (bf16)"

  bound_analysis:
    type: compute
    flops_per_byte: "268M / 6.4MB = 41.9"
    threshold: "~100"
    explanation: "flops/byte=41.9, 接近 compute bound 但含 recurrent state 读写"

  latency_estimate:
    method: compute_bound
    formula: "flops / peak_flops / efficiency"
    hw_estimates:
      H20SXM:
        estimated: 6.0
        measured_ref: 96.0
        ratio: 0.06
        status: "❌"
        note: "DTE(io-based) 模型无法捕捉 gated delta rule 实际计算量; 需用 profile ref 校准"
      H20SXM_calibrated:
        estimated: 96.0
        measured_ref: 96.0
        ratio: 1.0
        status: "✅ (calibrated)"
        note: "使用 profile ref 直接校准"

  basic_ref: "op::GDN"
  trace_refs: ["triton::kkt_solve", "triton::chunk_fwd_kernel_o"]
  basic_config:
    type: "customer"
    schema: ["q:<BxTxD>, k:<BxTxD>, v:<BxTxD>, alpha:<BxTxD>, beta:<BxTxD> -> <BxTxD>"]
    flops: 0
    io: 0
    note: "GDN 的 recurrent 计算无法用 basic 系数模型表达, 使用 profile ref 校准"

  precision:
    sensitive: true
    ulp: {fp16: 4, bf16: 4, fp32: 1}
    risk_ops: [recurrent_state_update, delta_rule, matmul_accumulation]
