"""GDN recurrent performance calculator.

fused_recurrent_gated_delta_rule (fla ops/gated_delta_rule/fused_recurrent.py,
sglang decode 腿 fused_recurrent_gated_delta_rule_packed_decode 同源):
per token per v-head, state S [K,V] 寄存器驻留, 串行 T 步:
  S *= exp(g)                    (decay: K·V mults + 1 SFU exp)
  v' = β·(v − S^T k)             (K·V mul + K·V add + V scale)
  S += k ⊗ v'                    (K·V FMA)
  o  = S^T q                     (K·V mul + K·V add)
→ 1D ≈ 8·K·V FLOPs per (B,T,HV); SFU = exp(HV) + qk-l2norm rsqrt(2·HK) per (B,T)。
io: 状态 h0/ht 读+写 (元素当量随状态 dtype): fp32 flavor 4·B·HV·K·V (各 2×
    宽 — fla 原生语义 fused_recurrent.py final_state dtype=torch.float32
    源码实证, H20 默认部署) / bf16 flavor 2·B·HV·K·V (P76 GCU 生产
    mamba_ssm_dtype=bfloat16, 状态池 32.21GB/step); 状态 dtype 是部署配置
    语义 (同 KV cache dtype), 由 run-conf feature.mamba_state_bpe 驱动
    (4=fp32 缺省 / 2=bf16), 语义面不写死单一 flavor (mt-01e7e393f88c);
    decode T 小时状态项主导) + 每 token 激活 q,k (2·HK·K) + v,o (2·HV·V)
    + g,β (2·HV)。
GVA (Qwen3-Next/q36: HK=16, HV=32, D=128): q/k 按 i_h = i_hv//(HV/HK) 共享读。

Registered as 'op::GDN_RecurrentFwd'。
"""
from theory.core.common.op import Op as OpBase
from .base import register_op


@register_op('op::GDN_RecurrentFwd')
class GDNRecurrentOp(OpBase):
    def __init__(self, name=''):
        # C11a-W: OpManager 精确名分发无参构造 (name=''), backend.exec 的 op 键
        # 随之为空串 — 结构域 wiring (hardware_base GDN_SERIAL_GRID_OPS) 与
        # 其他 per-op 硬件面不可见。同 gemm.py GroupMM 先例: 类名自锚。
        super().__init__(name or 'op::GDN_RecurrentFwd')

    @staticmethod
    def get_dims(shape):
        """shape = [q, k, v, g, beta, h0, ht, o] (末位 = 输出 o)。

        q/k: <BxTxHKxK>, v/o: <BxTxHVxV>, g/beta: <BxTxHV>,
        h0/ht: <BxHVxKxV> (状态, 每 v-head 一份)。
        """
        q = shape[0] if isinstance(shape[0], list) else [shape[0]]
        b = t = 1
        # 扁平 5 元素快捷路径 (ms-e5d76e48 Phase1b): [B, HK, K, HV, V] —
        # 模块 conf 条目 (GDNAttnSgl decode 段) 传扁平符号表, decode t=1 固定;
        # 语义与 8 元素 trace 形状路径等价 (q/k/v/g/beta/h0/ht/o)。
        if len(shape) == 5 and all(not isinstance(x, list) for x in shape):
            b, hk, k, hv, v = shape[0], shape[1], shape[2], shape[3], shape[4]
            return {'b': b, 't': 1, 'hk': hk, 'hv': hv, 'k': k, 'v': v}
        if len(q) >= 4:
            b, t, hk, k = q[-4], q[-3], q[-2], q[-1]
        elif len(q) == 3:
            t, hk, k = q
        elif len(q) == 2:
            hk, k = q
        else:
            hk, k = 1, q[0]
        hv, v = hk, k
        if len(shape) > 2 and isinstance(shape[2], list) and len(shape[2]) >= 2:
            hv, v = shape[2][-2], shape[2][-1]
        if len(shape) > 5 and isinstance(shape[5], list) and len(shape[5]) >= 3:
            # h0: <BxHVxKxV> — K/V 以状态为准 (q 的 K 与状态 K 必须一致)
            k, v = shape[5][-2], shape[5][-1]
            if len(shape[5]) >= 4:
                hv = shape[5][-3]
        return {'b': b, 't': t, 'hk': hk, 'hv': hv, 'k': k, 'v': v}

    def __call__(self, shape, decoding=False, **kwargs):
        d = self.get_dims(shape)
        b, t, hk, hv, k, v = d['b'], d['t'], d['hk'], d['hv'], d['k'], d['v']
        # 状态 dtype (mamba_state_bpe, mt-01e7e393f88c ①): 4=fp32 (fla 原生
        # 语义, H20 默认部署) / 2=bf16 (P76 GCU 生产 mamba_ssm_dtype); 缺省
        # 4 = 既有口径零漂。run-conf feature 键注入 (fp8_weight_bpe / kv_cache
        # dtype 先例, R1: 状态精度是部署配置语义 — 理论写死 fp32 曾致 bs512
        # 状态字节 ×2.0 高估, GDN x=0.453 主因, 反演 bf16 口径 x=0.897)。
        state_bpe = int(kwargs.get('mamba_state_bpe') or 4)
        state_w = state_bpe // 2
        # 每 (B,T,HV): 8·K·V 1D flops (4 组 state 尺寸乘加, 源码核心循环)
        flops = 8 * b * t * hv * k * v
        # SFU: exp(g) 每 (B,T,HV) + q/k l2norm rsqrt 每 (B,T,HK)
        sfu = b * t * (hv + 2 * hk)
        # io: 状态 h0 读 + ht 写 (各 state_bpe 宽, bf16 元素当量口径: fp32
        # 2× / bf16 1×) + 每 token q,k,v,o,g,β
        io = 2 * state_w * b * hv * k * v + b * t * (2 * hk * k + 2 * hv * v + 2 * hv)
        return {
            'op_type': '1D',
            'T': t, 'B': b, 'HK': hk, 'HV': hv, 'K': k, 'V': v,
            'shape': shape,
            'flops': {'1D': [flops], 'SFU': [sfu]},
            'io': io,
            'params': 0,
            'activation': b * t * hv * v,
        }


@register_op('op::GDN_RecurrentFwdEager')
class GDNRecurrentEagerOp(GDNRecurrentOp):
    """C11a-W (mt-f12dfc252dda): fused_recurrent wrapper eager flavor 语义名。

    同 GDN_RecurrentFwd 串行递推语义 (公式/flops/io 完全继承), 区别仅在 GCU400
    曲线模式结构域消费: device.yaml serial_grid_anchors.gdn_decode_us_per_seq
    (137.5µs/seq, E-leg sglang-sfla wrapper eager flavor grid[1,4,N·HV]) 由
    hardware_base GDN_SERIAL_GRID_OPS 本名消费; packed rsqrt 形态 (r4 分立
    flavor, 语义名 op::GDN_RecurrentFwd 承载, q36 trace packed_decode 行
    34.6µs@B2 vs wrapper 292.4µs@B2) 禁跨 flavor 互代, 恒走标准路径。
    trace 别名 triton::fused_recurrent_gated_delta_rule (fla 直调 kernel) →
    本名 (conf/trace/triton.yaml)。
    """

    def __init__(self, name=''):
        super().__init__(name or 'op::GDN_RecurrentFwdEager')


@register_op('op::ChunkGatedDeltaFwd')
class ChunkGatedDeltaFwdOp(OpBase):
    """chunk_gated_delta_rule_fwd_h (fla chunk_delta_h.py L466; sglang_fla/q36k
    trace 同源 kernel chunk_gated_delta_rule_fwd_kernel_h): 逐 chunk (BT=64)
    串行递推: v_new = u − w @ h; h ← exp(g_last)·h + k^T @ v_new; 写出
    per-chunk h checkpoint [B,NT,HV,K,V] + 终态 ht (fp32 flavor 恒 fp32 —
    wrapper final_state = new_empty(N,H,K,V,dtype=torch.float32) 源码实证;
    状态 dtype 参数化 mt-01e7e393f88c: mamba_state_bpe=2 (bf16, P76 GCU
    生产 mamba_ssm_dtype) 时 h0/ht 状态项减半, 缺省 4=fp32 既有口径) +
    v_new (SAVE_NEW_VALUE 路径)。

    shape = [k, w, u, g] (全量重算) 或 [k, w, u, g, h0] (增量: h0=initial_state
    fp32 状态 cache, 增量模式有 h0 读项):
      k: <BxTxHKxK> (GVA 共享读, HK<HV, L2 理想口径), w: <BxTxHVxK>,
      u: <BxTxHVxV>, g: <BxTxHV> fp32, h0: <BxHVxKxV> fp32。

    C9 源码级审计 (2026-11-12) 公式 — 原 conf flat io:6 (~6·T·H·D 激活) 漏计
    状态与写侧 (common.get_io 多输入 op 只数 Σinputs):
      io = T·(HK·K + HV·K + HV·V + 2·HV [g f32 2×宽])
           + T·HV·V [v_new 写] + NT·HV·K·V [h checkpoint 写]
           + 2·HV·K·V [ht 写 fp32] (+ 2·HV·K·V [h0 读 fp32, 增量])
      flops: 2D = 4·T·HV·K·V (w@h + k^T@v_new), 1D = 3·T·HV·K,
      SFU = NT·HV·(V/BV) (exp(g_last), BV=64)。

    Registered as 'op::ChunkGatedDeltaFwd' (conf/basic/1D.yaml 同名条目为
    schema/文档登记, 精确名分发优先本类)。
    """

    def __init__(self, name=''):
        # C11a-W: 同上 — 精确名分发无参构造时自锚类名 (wiring 可见性)。
        super().__init__(name or 'op::ChunkGatedDeltaFwd')

    @staticmethod
    def get_dims(shape):
        """shape = [k, w, u, g(, h0)] — 末位 g 为 fp32 标量门控。

        conf/调度器扁平形 [t, hv, d]([b, t, hk, k]) 先包装为单张量嵌套 —
        2026-11-13 model-API 核验发现: 原路径 q=[shape[0]] 把扁平 [4096,32,128]
        读成 k=4096, t=1, io∝M² (model 级 prefill bs32 点 fwd_h 占理论 48%
        为 M² 垃圾项, (8192,32) 理论 8.11s 中 3.87s 无效); 嵌套调用方 (A1
        est_flah/W2a 审计链/tests) 语义不变。
        """
        if shape and not isinstance(shape[0], (list, tuple)):
            shape = [list(shape)]
        q = shape[0] if isinstance(shape[0], list) else [shape[0]]
        b = t = 1
        if len(q) >= 4:
            b, t, hk, k = q[-4], q[-3], q[-2], q[-1]
        elif len(q) == 3:
            t, hk, k = q
        elif len(q) == 2:
            hk, k = q
        else:
            hk, k = 1, q[0]
        hv = hk
        if len(shape) > 1 and isinstance(shape[1], list) and len(shape[1]) >= 2:
            hv = shape[1][-2]                     # w: <BxTxHVxK>
            if len(shape[1]) >= 3:
                k = shape[1][-1]
        v = k
        if len(shape) > 2 and isinstance(shape[2], list) and len(shape[2]) >= 2:
            v = shape[2][-1]                       # u: <BxTxHVxV>
        bt = 64                                    # fla chunk_size=64 (源码钉死)
        nt = max(1, (t + bt - 1) // bt)
        inc = len(shape) > 4 and shape[4] is not None
        return {'b': b, 't': t, 'hk': hk, 'hv': hv, 'k': k, 'v': v,
                'nt': nt, 'inc': inc}

    def __call__(self, shape, decoding=False, **kwargs):
        d = self.get_dims(shape)
        b, t, hk, hv, k, v, nt, inc = (d['b'], d['t'], d['hk'], d['hv'],
                                       d['k'], d['v'], d['nt'], d['inc'])
        # 状态 dtype (mamba_state_bpe): 同 GDN_RecurrentFwd — 4=fp32 缺省
        # (fla 原生语义) / 2=bf16 (P76 生产), 只作用于 h0/ht 状态项。
        state_bpe = int(kwargs.get('mamba_state_bpe') or 4)
        state_w = state_bpe // 2
        flops2d = 4 * b * t * hv * k * v
        flops1d = 3 * b * t * hv * k
        sfu = nt * hv * max(1, v // 64)
        io = (b * t * (hk * k + hv * k + hv * v + 2 * hv)
              + b * t * hv * v                       # v_new 写 (SAVE_NEW_VALUE)
              + nt * hv * k * v                      # h checkpoint 写 (激活宽)
              + state_w * b * hv * k * v)            # ht 写 (state_bpe 宽)
        if inc:
            io += state_w * b * hv * k * v           # h0 读 (state_bpe 宽)
        return {
            'op_type': '1D',
            'T': t, 'B': b, 'HK': hk, 'HV': hv, 'K': k, 'V': v, 'NT': nt,
            'INC': inc,
            'shape': shape,
            'flops': {'2D': [flops2d], '1D': [flops1d], 'SFU': [sfu]},
            'io': io,
            'params': 0,
            'activation': b * t * hv * v,
        }
