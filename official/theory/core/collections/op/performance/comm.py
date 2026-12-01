from theory.core.common.op import Op as OpBase
from .base import register_op


@register_op('comm')
class Op(OpBase):
    def __init__(self, name, args=None):
        super().__init__(name)
        self.r = args  # basic_op conf (仅 basic_op 型 Comm op 传入; c10d 型为 None)

    def get_mkn(self, shape):
        res = {'in': [], 'out': []}
        if isinstance(shape, list):
            if isinstance(shape[0], list):
                if len(shape) >= 2:
                    res['in'] =  shape[:-1]
                    res['out'] =  shape[-1]
                if len(shape) == 1:
                    res['in'] =  [shape[0]]
                    res['out'] =  shape[0]
            else:
                res['in'] =  [shape]
                res['out'] =  shape
        return res

    def __call__(self, shape, **kwargs):
        data = self.get_mkn(shape)
        # ReduceScatter io counts the output shard (per-rank traffic); match
        # both trace ('c10d::reduce_scatter_*') and basic ('op::ReduceScatter')
        # spellings.
        name_l = self.name.lower()
        is_reduce_scatter = 'reduce_scatter' in name_l or 'reducescatter' in name_l
        res = {
            'op_type': 'Comm',
            'shape': self._int(shape),
            'io': self.get_io(data['in'], self.r),
            'params': self.get_weight(data['in']),
            'activation': self.get_activation(data['out']),
        }
        return res

    @staticmethod
    def get_io(shape, args=None):
        """Comm message 元素数 (get_ccl_latency data_shape 口径, 非字节)。

        coeff (basic Comm.yaml `io`) = 网络流量乘子, 作用于消息元素数:
        DeepEP Dispatch/Combine topk=6 (每 token 发 topk 份); 标准集合通信
        (AG/RS/AR/A2A) 恒为 1 — ring 因子与 ×bpe 字节换算均在
        hardware_base.get_ccl_latency 内部完成, 此处叠加会双乘流量。
        """
        io = 1
        for a in shape[0]:
            io *= a
        if args and isinstance(args, dict):
            coeff = args.get('io')
            if isinstance(coeff, (int, float)) and coeff != 0:
                io *= coeff
        return io

    @staticmethod
    def get_weight(shape):
        return 0

    @staticmethod
    def get_activation(shape):
        return 0
