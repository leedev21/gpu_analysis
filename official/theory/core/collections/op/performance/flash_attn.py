from theory.core.common.op import Op as OpBase
from .base import register_op


@register_op('flash_attn')
class Op(OpBase):
    def __init__(self, name, args=None, bwd=False):
        super().__init__(name)
        self.r = args
        self.bwd = bwd
        # input: [[B, np, Q, D], [-1, 32768, K, D], [-1, 32768, V, D]]     Q, K=V
        # output: [32768, 16, 192]                                          KV
        # exec:
        # aten::baddbmm [[B * np, Q, K], [B * np, Q, D], [B * np, D, K]]    gqa: Q != K; decoding: Q != K
        # aten::_softmax [[B, np, Q, K]]                                    decoding Q=1 & K=s_kv_cache
        # aten::bmm [[B * np, Q, K], [B * np, V, D]]
        # input0: B (Batch size)
        # input1: Q (input length of query)
        # input2: D (headdim; headdim_v)
        # input3: KV -1 if KV == Q (input length of Key, Value)
        # input4: Num of Head for Q (nheads_q)
        # input5: Num of Head for KV (nheads_kv)
        # input6: Head Dims for QK (headdim_qk)
        # eg:
        # aten::repeat_interleave [[128, 1, 2, 64], [], [], []] -> 6.656us
        # aten::repeat_interleave [[128, 1, 2, 64], [], [], []] -> 6.592us
        # aten::baddbmm [[14, 128, 128], [14, 128, 64], [14, 64, 128], [], []] -> 8.065us
        # aten::masked_fill_ [[1, 14, 128, 128], [1, 1, 128, 128], []] -> 8.512us
        # aten::_softmax [[1, 14, 128, 128], [], []] -> 9.216us
        # aten::bmm [[14, 128, 128], [14, 128, 64]] -> 9.248us
        # aten::copy_ [[128, 1, 14, 64], []] -> 7.616us
        # mha: nheads_q=nheads_kv; 
        # gqa: nheads_kv=(max(nheads_q // 8, 1);
        # mqa:
        # mla: nheads_kv=1; headdim_v!=headdim; has_qv if rope;
        # gla: headdim_v!=headdim; has_qv if rope;

    def get_mkn(self, shape, decoding, sdpa=False, layout='BSHD'):
        res = {'in': [], 'out': []}
        if isinstance(shape, list):
            if isinstance(shape[0], list):
                if len(shape) == 1:
                    res['b'] = 1
                    res['d_v'] = shape[0][-1]
                    if len(shape[0]) == 5:
                        res['b'] = shape[0][0]
                        res['s_q'] = shape[0][1]
                        res['s_kv'] = res['s_q']
                        res['d_qk'] = res['d_v']
                        res['nh_q'] = shape[0][-2]
                        res['nh_kv'] = shape[0][-2]
                    elif len(shape[0]) == 4:
                        res['b'] = shape[0][0]
                        res['s_q'] = shape[0][-2]
                        res['s_kv'] = res['s_q']
                        res['d_qk'] = res['d_v']
                        res['nh_q'] = 1
                        res['nh_kv'] = 1
                    else:
                        res['s_q'] = shape[0][-3]
                        res['s_kv'] = res['s_q']
                        res['d_qk'] = res['d_v']
                        res['nh_q'] = shape[0][-2]
                        res['nh_kv'] = res['nh_q']
                else:
                    # Multiple tensors (Q, K, V) — standard flash attention input
                    # Shape format: [Q, K, V] where each is [S, B, NH, D] or [B, S, NH, D]
                    res['b'] = 1
                    res['s_q'] = 1
                    res['s_kv'] = 1
                    res['nh_q'] = 1
                    res['nh_kv'] = 1
                    res['d_v'] = shape[0][-1]
                    res['d_qk'] = shape[1][-1]
                    if sdpa:
                        for i in range(2, 4):
                            if i == 2:
                                res['s_q'] = shape[0][-i]
                                res['s_kv'] = shape[1][-i]
                            elif shape[0][-i] == shape[1][-i] and res['b'] == 1:
                                res['b'] *= shape[0][-i]
                            else:
                                res['nh_q'] *= shape[0][-i]
                                res['nh_kv'] *= shape[1][-i]
                    else:
                        # Q/K/V 三张量 4D 输入。torch 标准 (flash_attn_func /
                        # scaled_dot_product_attention / trace 记录) 为 BSHD
                        # [B, S, NH, D]; SBHD ([S, B, NH, D], fla 系) 经
                        # layout='SBHD' 显式声明。
                        # (mt-589b4a078d2f 修复: 原 SBHD 假设把 BSHD 的 B 解析
                        #  成 S、S 解析成 1 → GEMM 折减维坍缩, flops 缩水
                        #  S² 倍 — AttnFwd 19 点 2.4~30.6x 失配根因)
                        res['nh_q'] = shape[0][-2]
                        res['nh_kv'] = shape[1][-2]
                        res['s_q'] = shape[0][-3]
                        res['s_kv'] = shape[1][-3]
                        res['d_v'] = shape[2][-1]
                        if len(shape[0]) == 4:
                            if layout == 'SBHD':
                                res['b'] = shape[0][1]
                                res['s_q'] = shape[0][0]
                                res['s_kv'] = shape[1][0]
                            else:  # BSHD (default)
                                res['b'] = shape[0][0]
                                res['s_q'] = shape[0][1]
                                res['s_kv'] = shape[1][1]
                        elif len(shape[0]) == 3:
                            # THD or BHD layout — no batch dim, or batch already merged
                            res['b'] = 1
                res['in'] = shape
        
                res['out'] = [res['b'] * res['nh_q'], res['s_q'], res['d_v']]
            else:
                res['b'] = shape[0]
                res['s_q'] = shape[1]
                res['d_v'] = shape[2]
                res['s_kv'] = shape[1]
                res['nh_q'] = 1
                res['nh_kv'] = 1
                res['d_qk'] = shape[2]
                if len(shape) >= 4 and shape[3] != -1:
                    if decoding:
                        res['s_kv'] += shape[3]
                    else:
                        res['s_kv'] = shape[3]
                if len(shape) >= 5 and shape[4] != -1:
                    res['nh_q'] = shape[4]
                    if len(shape) >= 6 and shape[5] != -1:
                        res['nh_kv'] = shape[5]
                    else:
                        res['nh_kv'] = res['nh_q']
                if len(shape) == 7 and shape[6] != -1:
                    res['d_qk'] = shape[6]
                res['in'] =  [[res['b'], res['s_q'], res['d_qk']],
                              [res['b'], res['s_kv'], res['d_qk']],
                              [res['b'], res['s_kv'], res['d_v']]]
        
                res['out'] = [res['b'] * res['nh_q'], res['s_q'], res['d_v']]
        return res

    def __call__(self, shape, decoding=False, causal=False, grad=False, bwd=False, **kwargs):

        data = self.get_mkn(shape, decoding, **kwargs)
        if bwd:
            self.bwd = bwd
        # GEMM structure (per q-head; FA2 flash_bwd_kernel.h / FA3
        # mainloop_bwd_sm90_tma_gmma_ws.hpp / cuDNN sdpa_backward all match):
        #   fwd:      QK^T (1) + AV (1)
        #   bwd:      QK^T recompute (1) + dP = dO·V^T (1) + dV = P^T·dO (1)
        #             + dQ = dS·K (1) + dK = dS^T·Q (1)  → QK-family 3, AV-family 2
        #   bwd+grad: recompute fwd once more → +1 QK, +1 AV
        # (TE cuDNN max512 backend saves P and skips QK^T recompute → 4 GEMMs,
        #  but that path is seqlen<=512 only; arbitrary-seqlen sdpa_backward
        #  takes Q/K/V/O/dO/stats and recomputes internally → 5 GEMMs.)
        qk_gemm_count = 3 if self.bwd else 1
        av_gemm_count = 2 if self.bwd else 1
        if self.bwd and grad:
            qk_gemm_count += 1
            av_gemm_count += 1
        # causal halves every S_q×S_kv-sized work unit (2D GEMMs, softmax 1D/SFU,
        # attn-matrix io in get_io — only the lower triangle is computed)
        causal_scale = 0.5 if causal else 1

        # QK-family matmuls (reduction dim d_qk): QK^T / dQ / dK
        flops_2d_in_fwd = self.gemm_flops(data['s_q'], data['d_qk'], data['s_kv'],
                                          data['b'] * data['nh_q'] * qk_gemm_count * causal_scale)

        # 1D ops (softmax scaling, masking) — coefficient 7 from config
        flops_1d_fwd = self.get_flops(data['b'] * data['nh_q'], data['s_q'], data['s_kv'],
                                      self.r['flops']['1D'] * causal_scale)
        # SFU ops (exp, reciprocal for softmax) — coefficient 1 from config
        flops_sfu_fwd = self.get_flops(data['b'] * data['nh_q'], data['s_q'], data['s_kv'],
                                       self.r['flops']['SFU'] * causal_scale)

        # AV-family matmuls (reduction dim s_kv): AV / dP = dO·V^T / dV = P^T·dO
        flops_2d_fwd = self.gemm_flops(data['s_q'], data['s_kv'], data['d_v'],
                                       data['b'] * data['nh_q'] * av_gemm_count * causal_scale)

        # Total 2D flops: fwd = QK + AV; bwd = 3×QK-family + 2×AV-family
        flops_2d_total = flops_2d_in_fwd + flops_2d_fwd

        res = {
            'op_type': 'FA',
            'B': self._int(data['b'] * data['nh_q']),
            'M': self._int(data['s_q']),
            'K': self._int(data['s_kv']),
            'N': self._int(data['d_v']),
            'shape': self._int(shape),
            'flops': {'2D': [flops_2d_in_fwd, flops_2d_fwd], '1D': [flops_1d_fwd], 'SFU': [flops_sfu_fwd]},
            'flops_fwd_bwd': 3 * flops_2d_total,
            '2D_flops': flops_2d_total,
            'io': self.get_io(data['s_q'], data['s_kv'], data['nh_q'], data['nh_kv'], data['d_qk'], data['d_v'], data['b'], causal, grad),
            'params': self.get_weight(data['s_q'], data['s_kv'], data['d_v']),
            'activation': self.get_activation(data['s_q'], data['s_kv'], data['nh_q'] *  data['d_v'], data['b']),
        }
        return res

    @staticmethod
    def get_flops(b, m, n, r=1):
        return b * m * n * r

    @staticmethod
    def gemm_flops(m, k, n, b=1):
        # 𝐴𝑚×𝑘 ×𝑋𝑘×𝑛 matrix multiplication requires 2𝑚 ×𝑘 ×𝑛 FLOPs
        return 2 * m * k * n * b

    @staticmethod
    def get_io(seqlen_q, seqlen_kv, nheads_q, nheads_kv, headdim_qk, headdim_v, b=1, causal=False, grad=False):
        io = 0
        # Each ×2 accounts for read+write of the tensor (1 read + 1 write = 2× elements transferred)
        io += b * seqlen_q * nheads_q * headdim_qk * 2 # Q: read + write (or read fwd + read bwd)
        io += b * seqlen_kv * nheads_kv * (headdim_qk + headdim_v) * 2 # K+V: read + write
        io += b * seqlen_q * nheads_q * headdim_v * 2 # QV (if has_qv): read + write
        io += b * seqlen_q * nheads_q * headdim_v * 2 # Output: write + read (bwd reads output grad)
        # Attention matrix IO: causal halves the matrix size (lower triangle only)
        attn_matrix_io = b * nheads_q * seqlen_q * seqlen_kv
        if causal:
            attn_matrix_io *= 0.5  # causal mask: only lower triangle is computed
        io += attn_matrix_io * 2  # read + write attention scores
        if grad:
            io += attn_matrix_io * 2  # extra attention matrix IO for gradient computation
        return io

    @staticmethod
    def get_weight(m, k, n):
        return 0

    @staticmethod
    def get_activation(m, k, n, b):
        # add expsum and xmax
        return b * m * n + b * m
