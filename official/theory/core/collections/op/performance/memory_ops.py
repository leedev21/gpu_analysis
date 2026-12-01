from theory.core.common.op import Op as OpBase
from .base import register_op

class MemoryOp(OpBase):
    def __init__(self, name, args=None):
        super().__init__(name)
        self.r = args if args is not None else {'flops': 1, 'io': 1}

    def get_mkn(self, shape):
        res = {'m': -1, 'n': -1, 'b': -1, 'in': [], 'out': []}
        if isinstance(shape, list):
            if isinstance(shape[0], list):
                if len(shape) >= 2:
                    res['in'] = shape[:-1]
                    res['out'] = shape[-1]
                if len(shape) == 1:
                    res['in'] = [shape[0]]
                    res['out'] = shape[0]
                if len(shape[0]) >= 2:
                    res['m'] = shape[0][-2]
                    res['n'] = shape[0][-1]
                    if len(shape[0]) == 3:
                        res['b'] = shape[0][-3]
            else:
                res['in'] = [shape]
                res['out'] = shape
        return res

    def __call__(self, shape, **kwargs):
        data = self.get_mkn(shape)
        if not self.r:
            return {'op_type': 'failed', 'flops': 0, 'io': 0, 'params': 0, 'activation': 0}
        res = {
            'op_type': '1D',
            'M': self._int(data['m']),
            'N': self._int(data['n']),
            'shape': self._int(shape),
            'flops': self.get_flops(data['in'], self.r['flops']),
            'io': self.get_io(data['in'], self.r['io']),
            'params': self.get_weight(data['in']),
            'activation': self.get_activation(data['out']),
        }
        if data['b'] != -1:
            res['B'] = data['b']
        # L2 分段带 opt-in (轮九簇2④, mt-b16970c91425): 调用方经
        # run_op(..., l2_resident=True) 显式声明测量循环 L2 驻留 →
        # compute_L3_BW 按 L2 有效带宽缩放 io 项 (1D 类同款 opt-in,
        # mt-e0b09ed7a8cf 先例); 默认不声明 = 纯 HBM, 存量零触碰
        # (aten::copy_ 中尺寸行 4.4-4.8TB/s 超 HBM 峰值实证, 簇2④)。
        if kwargs.get('l2_resident'):
            res['io_pattern'] = 'l2_resident'
        return res

    def get_flops(self, shape, r=1):
        # 内存操作算子的FLOPS是基于元素数量的
        if isinstance(r, (float, int)):
            flops = r
            for a in shape[0]:
                flops *= a
        else:
            flops = {}
            for typ in r:
                flops[typ] = [self.get_flops(shape, r[typ])]
        return flops

    @staticmethod
    def get_io(shape, r=1):
        # 内存操作的IO量通常是输入张量的大小
        io = 0
        for _t in shape:
            tmp = r
            for a in _t:
                tmp *= a
            io += tmp
        return io

    @staticmethod
    def get_weight(shape):
        # 内存操作没有权重参数
        return 0

    @staticmethod
    def get_activation(shape):
        # 激活值是输出张量的大小
        return 0


class CopyModelMixin:
    """D2D 拷贝两段式带宽模型 (calibrated 口径专用, 2026-11-11)。

    op-analyze 20261111-opanalyze-e2e2 collect t-24cb27696eb1 裁决①
    (mt-47e003261d29 消费): 连续 memcpy 走通用 calibrated 曲线
    (L3_bandwidth sigmoid max ~51%) 系统性低估拷贝带宽 — 107 H20HGX141
    graph S1 四 shape 实测: HBM 区 t = 2.35us + traffic_MB/3.90TB/s
    (3 大 shape 拟合残差 <0.5%, 3.9TB/s = 4.0TB/s HBM peak 的 97.5%,
    旧口径隐含 2.03-2.43TB/s → clone 理论高估 1.49-2.22x, db_ratio<1
    全源); L2 驻留区 (traffic<=20MB, 张量<=~10MB) t = traffic_MB/4.50TB/s
    (24576x192x1 9.4MB 张量 4.52TB/s 实证, 无 launch 项)。

    常数落 device.yaml storage.copy_model (per-HW 标定资产); 未配置 HW /
    upper_bound 口径 / run_op(..., legacy_curve=True) 显式豁免 → 回落
    通用曲线 (存量零触碰: backfill ub 代理族 + foreach/div 标量态
    calibrated 校准行 — 后者实测 2.0-2.2TB/s 非 memcpy 3.9TB/s)。
    """

    def __call__(self, shape, **kwargs):
        res = super().__call__(shape, **kwargs)
        if (res.get('op_type') != 'failed'
                and not kwargs.get('legacy_curve')):
            res['copy_model'] = True
        return res

    def _copy_model_latency(self, res, backend, precision):
        storage = getattr(backend, '_storage', None) or {}
        model = storage.get('copy_model')
        eff = getattr(backend, '_efficiency', None)
        if not (model and res.get('copy_model') and eff is not None
                and not eff.upper_bound and res.get('io')):
            return None
        bpe = backend.bpe(precision if precision else self.precision)
        traffic_mb = res['io'] * bpe / 1e6
        if traffic_mb <= float(model.get('l2_gate_mb', 20)):
            return traffic_mb / float(model['l2_gbs']) * 1000.0
        return (float(model.get('alpha_us', 0.0))
                + traffic_mb / float(model['hbm_gbs']) * 1000.0)

    def exec(self, res, backend, decoding=False, precision=None):
        latency = self._copy_model_latency(res, backend, precision)
        if latency is not None:
            return latency
        return super().exec(res, backend, decoding, precision)


@register_op('aten::copy_')
class Copy(CopyModelMixin, MemoryOp):
    def __init__(self):
        super().__init__('aten::copy_', {
            'flops': 1,  # 每个元素一次操作
            'io': 2,     # 读一次，写一次
        })


@register_op('aten::clone')
class Clone(CopyModelMixin, MemoryOp):
    def __init__(self):
        super().__init__('aten::clone', {
            'flops': 0,  # 纯 D2D 拷贝无计算 (与 op::DTE conf 口径一致)
            'io': 2,     # traffic = 2*numel*sizeof
        })


@register_op('aten::slice')
class Slice(MemoryOp):
    def __init__(self):
        super().__init__('aten::slice', {
            'flops': 0,  # 切片操作基本没有计算
            'io': 1,     # 只读取必要的数据
        })


@register_op('aten::contiguous')
class Contiguous(CopyModelMixin, MemoryOp):
    def __init__(self):
        super().__init__('aten::contiguous', {
            'flops': 0,  # 内存布局转换，计算量很小
            'io': 2,     # 读取源数据并写入新的内存区域
        })
