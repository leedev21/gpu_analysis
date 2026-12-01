from theory.core.common.op import Op as OpBase
from .base import register_op


@register_op('embedding')
class Op(OpBase):
    def __init__(self, name, args=None):
        super().__init__(name)
        self.r = args

    def get_mkn(self, shape):
        res = {'m': -1, 'k': -1, 'n': -1}
        if isinstance(shape, list):
            if isinstance(shape[0], list):
                res['m'] = shape[0][-1]
                res['e'] = shape[1][-2]
                res['n'] = shape[1][-1]
            else:
                res['m'] = shape[0]
                res['e'] = shape[1]
                res['n'] = shape[2]
        return res

    def __call__(self, shape, **kwargs):
        data = self.get_mkn(shape)
        bwd = ('bwd' in self.name.lower()) or ('backward' in self.name.lower())
        res = {
            'op_type': 'Emb',
            'M': self._int(data['m']),
            'K': self._int(data['e']),
            'N': self._int(data['n']),
            'shape': self._int(shape),
            'io': self.get_io(data['m'], data['e'], data['n'], self.r['io'], bwd),
            'params': self.get_weight(data['m'], data['e'], data['n']),
            'activation': self.get_activation(data['m'], data['e'], data['n']),
        }
        # Propagate io_pattern from op config (common.py 同款; EmbeddingBwd
        # scatter 写 + 聚合读 → gather_scatter, conf/basic/Emb.yaml 声明).
        if self.r and 'io_pattern' in self.r:
            res['io_pattern'] = self.r['io_pattern']
        return res

    @staticmethod
    def get_io(m, e, n, r, bwd=False):
        # 轮五簇② (mt-4d1606146cce): EmbeddingBwd 输出稠密 grad_weight
        # [V,H] 全量写 (zero-init + scatter) — io 须含 V·H 项 (e=V, m=H);
        # 旧 3·N·H 只计 grad 读 + 聚散, 69 mis 行主因 (V=75968-248320 行
        # 实测写主导 1.1-2.1TB/s, H20/GCU 63 行取证)。
        io = m * n * r
        if bwd:
            io += e * m
        return io

    @staticmethod
    def get_weight(m, e, n):
        return e * n

    @staticmethod
    def get_activation(m, e, n):
        return m * n + 8 * m
