"""Conv1D performance calculator.

Causal 1D convolution: y[t,d] = Σ_{w=0}^{W-1} x[t-w,d] × weight[d,w]

Registered as 'Conv1D' and 'Conv1DBwd'.
Routes via basic config `type: std,1D` + schema matching → op_object dispatches by schema_op name.
"""
from theory.core.common.op import Op as OpBase
from .base import register_op


@register_op('op::Conv1D')
class Conv1DOp(OpBase):
    def __init__(self, name=''):
        super().__init__(name)

    @staticmethod
    def _locate_weight(shape, d):
        """Structurally locate the [D, W] weight tensor in a case/trace footprint.

        Launcher cases and oplist io_unique projections carry the full kernel
        footprint (fwd: x, y, weight; bwd: x, y, weight, dy, dx) — weight is
        the unique 2-D tensor whose first dim matches x's channel dim. The
        classic 3-tensor form [[B,T,D],[D,W],[B,T,D]] resolves to idx 1
        (previous fixed-position behavior, unchanged).
        """
        for i, s in enumerate(shape[1:], start=1):
            if (isinstance(s, list) and len(s) == 2 and s[0] == d) or (
                not isinstance(s, list) and i == 1
            ):
                return i
        return 1

    def get_tdw(self, shape):
        """Extract T, D, W from shape.

        shape = [[B, T, D], [D, W]] or [[T, D], [D, W]]
        """
        b = 1
        s0 = shape[0] if isinstance(shape[0], list) else [shape[0]]

        if len(s0) >= 3:
            b = s0[0]
            t = s0[-2]
            d = s0[-1]
        elif len(s0) >= 2:
            t = s0[-2]
            d = s0[-1]
        else:
            s1 = shape[1] if isinstance(shape[1], list) else [shape[1]]
            t = s0[0]
            d = s1[0]

        s1 = shape[self._locate_weight(shape, d)]
        s1 = s1 if isinstance(s1, list) else [s1]

        w = s1[-1] if len(s1) >= 1 else 1
        # Verify D matches
        if s1[0] != d and len(s1) >= 2:
            d = s1[0]
            w = s1[-1]

        return {'b': b, 't': t, 'd': d, 'w': w}

    def __call__(self, shape, decoding=False, **kwargs):
        data = self.get_tdw(shape)
        b, t, d, w = data['b'], data['t'], data['d'], data['w']

        # fla causal_conv1d_fwd_kernel: W taps × (mul+add) per element + silu
        # activation (~5 ops: neg+exp+add+div+mul) = (2W+5) flops/element
        flops = (2 * w + 5) * b * t * d
        # io: kernel loads the [BT, BD] x tile W times (one shifted load per
        # tap, `for i_w in tl.static_range(-W+1, 1)`), then stores y once.
        # Count issued load/store traffic (L1<->L2 level): W tap loads + 1
        # y store + weight (L2-hot). Ideal DRAM-only io (2 units) gives 44us
        # on H20 vs 140-156us measured — the kernel is occupancy-limited
        # (1024-thread blocks, ~1 block/SM, 50+ waves) at ~0.96TB/s effective;
        # counting the W redundant tap loads absorbs this gap.
        # H20 calibration 2026-09-03: est 106.9us vs measured 156.0us (0.69x)
        io = w * b * t * d + b * t * d + d * w

        return {
            'op_type': '1D',
            'T': t, 'D': d, 'W': w, 'B': b,
            'shape': shape,
            'flops': flops,
            'io': io,
            'params': d * w,
            'activation': b * t * d,
        }


@register_op('op::Conv1DBwd')
class Conv1DBwdOp(OpBase):
    def __init__(self, name=''):
        super().__init__(name)

    def __call__(self, shape, decoding=False, **kwargs):
        """Backward: given x, weight, dy → compute dx, dw.

        shape = [[B,T,D], [D,W], [B,T,D]]  (x, weight, dy)
        fla causal_conv1d_bwd_kernel (fla/modules/conv/triton/kernels.py,
        ACTIVATION=silu, HAS_WEIGHT=True; initial_state/dht/db=None constexpr
        剔除): grid (D/BD, T/BT, B), 每 program [BT,BD] tile, per tap i_w∈[0,W):
        x 1 次 + dy (移位 +i_w) W 次 + y (silu 重算) W 次 load + dx 1 次 store
        → io = (2W+2)·B·T·D (dw/db store ((T/BT)·D·W) 可忽略)。
        flops 每 tap 每元素: silu-bwd 5 (dy·σ(y)·(1+y·(1−σ(y)))) + wdy mul 1
        + dw mul+归约 add 2 + dx add 1 = 9 (1D) + sigmoid 1 (SFU)
        → 1D 9W + SFU W per element (kb E-KRN-136)。
        H20 校准 2026-09-03 (L4E128 profile@82 kernel 直配 p50=354.75µs,
        autotune winner BD=32/4 warps/86 regs): est 211.7µs = 0.60x loose_ok;
        残余低估 = 64B 行段 load + ~31% occupancy + strided fp32 dw store →
        有效 issued BW 1.91TB/s (3.2TB/s 平坦模型的 0.60x, 同 fwd 0.69x 约定);
        旧模型 io=3·B·T·D+2·D·W 只计理想 DRAM 流量 → 64.96µs (0.18x)。
        """
        b = 1
        s0 = shape[0] if isinstance(shape[0], list) else [shape[0]]

        if len(s0) >= 3:
            b = s0[0]
            t = s0[-2]
            d = s0[-1]
        elif len(s0) >= 2:
            t = s0[-2]
            d = s0[-1]
        else:
            s1 = shape[1] if isinstance(shape[1], list) else [shape[1]]
            t = s0[0]
            d = s1[0]

        s1 = shape[Conv1DOp._locate_weight(shape, d)]
        s1 = s1 if isinstance(s1, list) else [s1]

        w = s1[-1]

        flops = {'1D': [9 * w * b * t * d], 'SFU': [w * b * t * d]}
        io = (2 * w + 2) * b * t * d

        return {
            'op_type': '1D',
            'T': t, 'D': d, 'W': w, 'B': b,
            'shape': shape,
            'flops': flops,
            'io': io,
            'params': d * w,
            'activation': b * t * d,
        }
