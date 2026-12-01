import os
from omegaconf.omegaconf import OmegaConf
from theory.core.utils import collection_path, each_file, read_yaml_by_omegaconf

# Comm-family basic ops route through the collective performance model
# (ring traffic + alpha-beta latency in hardware_base.get_ccl_latency).
# Without this they fell through to the 1D/L3 path, modeling a collective
# as a local elementwise op (no link traffic, no NCCL latency).
COMM_BASIC_OPS = ('op::AllReduce', 'op::AllGather', 'op::ReduceScatter', 'op::AllToAll',
                  'op::CustomAllReduce',
                  'op::DeepEPDispatch', 'op::DeepEPCombine',
                  # sglang q36 flavor (M1a-4, mt-9903443582f9): topk=8 @q36,
                  # 命名含 alltoall 使 ccl 家族选择器命中 (见 Comm.yaml 注记)。
                  'op::DeepEPAllToAllDispatch', 'op::DeepEPAllToAllCombine')


class OpManager(object):
    def __init__(self, config=None):
        self.objects = {}
        self.base_config_path = os.path.join(collection_path(), 'op/conf')
        self.trace_ops = self._load_trace_ops()
        self.basic_ops = self._load_basic_ops()
        self._load_default_yaml()

    def _load_trace_ops(self):
        """Load all trace config YAMLs — same source as op_trace.py.

        trace/*.yaml maps op names (from trace oplist AND transformer.yaml)
        to basic schema ops via the 'basic' field.
        """
        trace_path = os.path.join(self.base_config_path, 'trace')
        ops = {}
        for f in each_file(trace_path, '.yaml'):
            config = read_yaml_by_omegaconf(f)
            if not config:
                continue
            for op_name in config:
                ops[op_name] = config[op_name]
        return ops

    def _load_basic_ops(self):
        """Load basic/*.yaml — standard schema op definitions with coefficients."""
        basic_path = os.path.join(self.base_config_path, 'basic')
        ops = {}
        for f in each_file(basic_path, '.yaml'):
            config = read_yaml_by_omegaconf(f)
            if not config:
                continue
            for op_name in config:
                ops[op_name] = config[op_name]
        return ops

    def _load_default_yaml(self):
        """Load default.yaml as backward-compatible fallback."""
        path = os.path.join(self.base_config_path, 'default.yaml')
        if os.path.exists(path):
            self.aten_ops = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
            for op in self.aten_ops:
                self.op_tree(op)
        else:
            self.aten_ops = {}

    def resolve_schema(self, op_name, direction=None):
        """Resolve op_name to standard schema op via trace configs.

        Follows 'basic' chains: aten::matmul → op::MM.
        Returns 'op::AttnFwd', 'op::MM', 'framework', or None.

        direction (fwd/bwd, optional): 同名 kernel 正反向语义不同时取
        conf 的 direction 覆盖 (per-direction basic, 2026-10-09);
        无 direction 键或 direction=None → 现行为不变 (向后兼容)。
        """
        visited = set()
        current = op_name
        while current and current not in visited:
            visited.add(current)
            if current in self.trace_ops:
                entry = self.trace_ops[current]
                if isinstance(entry, dict):
                    if entry.get('type') == 'framework':
                        return 'framework'
                    if direction:
                        directioned = (entry.get('direction') or {}).get(direction)
                        if directioned and directioned.startswith('op::'):
                            return directioned
                    basic = entry.get('basic')
                    if basic and basic.startswith('op::'):
                        return basic
                    if basic:
                        current = basic
                        continue
                    call = entry.get('call')
                    if call:
                        current = call
                        continue
                return None
            if current in self.basic_ops:
                return current
            break
        return None

    def config_op_attr(self, op, attr, value):
        if isinstance(value, dict):
            if attr not in self.aten_ops[op]:
                self.aten_ops[op][attr] = {}
            elif not isinstance(self.aten_ops[op][attr], dict):
                self.aten_ops[op][attr] = {'1D': self.aten_ops[op][attr]}
            for k in value:
                if k not in self.aten_ops[op][attr]:
                    self.aten_ops[op][attr][k] = 0
                self.aten_ops[op][attr][k] += value[k]
        else:
            if attr not in self.aten_ops[op]:
                self.aten_ops[op][attr] = 0
            if isinstance(self.aten_ops[op][attr], dict):
                if '1D' not in self.aten_ops[op][attr]:
                    self.aten_ops[op][attr]['1D'] = 0
                self.aten_ops[op][attr]['1D'] += value
            else:
                self.aten_ops[op][attr] += value

    def op_tree(self, op, father=None):
        if op not in self.aten_ops:
            return
        if 'flops' in self.aten_ops[op] or 'io' in self.aten_ops[op]:
            pass
        elif 'split' in self.aten_ops[op]:
            for child in self.aten_ops[op]['split']:
                _child = f'aten::{child}'
                for k in ['aten', 'customer']:
                    _child = f'{k}::{child}'
                    if _child in self.aten_ops:
                        break
                self.op_tree(_child, op)
        if father:
            if 'flops' not in self.aten_ops[op] and 'io' not in self.aten_ops[op]:
                return
            self.config_op_attr(father, 'flops', self.aten_ops[op]['flops'])
            self.config_op_attr(father, 'io', self.aten_ops[op]['io'])

    def add(self, cls, cls_name):
        self.objects[cls_name] = cls

    def get_op_info(self, op_name, direction=None):
        """Get op coefficients via trace→basic resolution, falling back to default.yaml.

        direction 透传 per-direction basic 覆盖 (2026-10-09 P1)。
        """
        schema_op = self.resolve_schema(op_name, direction=direction)
        if schema_op == 'framework':
            return None
        if schema_op and schema_op in self.basic_ops:
            if schema_op == 'op::Base':
                default_info = self._get_default_info(op_name)
                if default_info and ('flops' in default_info or 'io' in default_info):
                    return default_info
            return self.basic_ops[schema_op]
        return self._get_default_info(op_name)

    def _get_default_info(self, op_name):
        """default.yaml fallback lookup."""
        items = op_name.split('::')
        op_item = op_name
        if len(items) == 1:
            if not op_name.startswith('aten'):
                op_item = 'customer::' + op_name
        elif len(items) == 2:
            if not op_name.startswith('aten'):
                if op_name in self.aten_ops:
                    return self.aten_ops[op_name]
                op_item = 'customer::' + items[1]
        return self.aten_ops.get(op_item)

    def __call__(self, op_name, shape, backend=None, duration=None, decoding=False, precision=None, direction=None, **kwargs):
        op_info = None
        schema_op = self.resolve_schema(op_name, direction=direction)

        # Per-trace-op causal default (e.g. te::fused_attn_fwd NVTE_CAUSAL_MASK):
        # caller-passed causal (True/False) wins; None/unset → trace config value.
        if kwargs.get('causal') is None:
            trace_entry = self.trace_ops.get(op_name)
            if isinstance(trace_entry, dict) and 'causal' in trace_entry:
                kwargs['causal'] = bool(trace_entry['causal'])

        # Per-trace-op tensor layout (flash_attn get_mkn): TE fused_attn 传
        # NVTE SBHD 张量, torch/flash_attn_func/trace 记录为 BSHD (默认)。
        # caller 显式 layout= 传参优先 (mt-589b4a078d2f)。
        if kwargs.get('layout') is None:
            trace_entry = self.trace_ops.get(op_name)
            if isinstance(trace_entry, dict) and 'layout' in trace_entry:
                kwargs['layout'] = trace_entry['layout']

        if schema_op == 'framework':
            op = self.objects['1D'](op_name, args=None)
            # framework 腿同 serial_grid/moe_e_act_hist/mamba_state_bpe 剥离
            # 口径 (1D get_mkn 签名固定, 见下方注记)。
            fw_kwargs = {k: v for k, v in kwargs.items()
                         if k not in ('moe_e_act_hist', 'mamba_state_bpe')}
            res = op(shape, decoding=decoding, **fw_kwargs)
            res['op_type'] = 'framework'
            if backend:
                res['latency'] = 0
            return res

        if op_name in self.objects:
            op = self.objects[op_name]()
        elif schema_op in ['op::Conv1D', 'op::Conv1DBwd']:
            op = self.objects[schema_op]()
        elif op_name.startswith('c10d') or schema_op in COMM_BASIC_OPS:
            # 传入 basic_op conf (含 comm io 网络流量乘子, 如 DeepEP topk=6)。
            # 注意 (mt-def8d8d7ab96): c10d/vllm trace op 经 resolve_schema 同样
            # 解析到 op::AllGather 等白名单 op → 系数对所有拼写一致生效
            # (910b41c 注释所称 "c10d 型 args=None" 从未成立)。系数语义已钉死为
            # 网络流量乘子 (标准集合通信=1, 见 basic/Comm.yaml), 不存在 HBM
            # 读写系数与 get_ccl_latency 内 bpe 双乘的问题。
            op_info = self.get_op_info(op_name, direction=direction) if schema_op in COMM_BASIC_OPS else None
            op = self.objects['comm'](op_name, args=op_info)
        elif schema_op in ['op::EmbeddingFwd', 'op::EmbeddingBwd'] or (op_name.startswith('aten') and 'embedding' in op_name):
            op_info = self.get_op_info(op_name, direction=direction)
            op = self.objects['embedding'](op_name, args=op_info)
        elif op_name.startswith('aten') and 'conv' in op_name and op_name != 'aten::convolution':
            op_info = self.get_op_info(op_name, direction=direction)
            op = self.objects['conv'](op_name, args=op_info)
        elif schema_op in ['op::AttnFwd', 'op::AttnBwd']:
            op_info = self.get_op_info(op_name, direction=direction)
            if not op_info:
                op_info = {'type': 'customer', 'flops': {'1D': 7, 'SFU': 1}, 'io': 1}
            bwd = schema_op == 'op::AttnBwd' or any(k in op_name for k in ['bwd', 'Backward', 'backward'])
            op = self.objects['flash_attn'](op_name, args=op_info, bwd=bwd)
        elif any(k in op_name for k in ['FlashAttn', 'flash_attn', 'attention', 'AttnFwd', 'AttnBwd', 'fused_attn']) and not schema_op:
            op_info = self.get_op_info(op_name, direction=direction)
            if not op_info:
                op_info = {'type': 'customer', 'flops': {'1D': 7, 'SFU': 1}, 'io': 1}
            bwd = schema_op == 'op::AttnBwd' or any(k in op_name for k in ['bwd', 'Backward', 'backward'])
            op = self.objects['flash_attn'](op_name, args=op_info, bwd=bwd)
        elif schema_op == 'op::GroupMM' or op_name == 'op::GroupMM':
            op = self.objects['op::GroupMM']()
        elif schema_op == 'op::MM':
            op = self.objects['2D'](op_name)
        elif schema_op in self.objects:
            # ms-e5d76e48 Phase2 (mt-cb8d67639321): trace 名条目分发到已注册语义类。
            # 此前仅精确 basic 名 (op::GDN_RecurrentFwd) 命中注册类; 模块级
            # run-conf/trace 名 (sglang_fla::fused_recurrent_...) 落入通用 1D
            # 路径按 conf 系数 × 形状积估算 — GDN_RecurrentFwd 曾 32× io 高估
            # (decode 87% 主导, 模型级 tpot ~4x 偏差主因)。类为唯一语义真源
            # (C9 源码级审计公式), conf/basic 条目退为 schema/文档登记。
            # 以 schema_op 实例化: hardware 侧 per-op wiring (GDN_SERIAL_GRID_OPS
            # 等) 以 basic 名为键 (类名自锚约定), trace 名仅用于 op 行展示。
            # 无参构造类 (MMExpert 等) 回退缺省构造 (类名自锚)。
            try:
                op = self.objects[schema_op](schema_op)
            except TypeError:
                op = self.objects[schema_op]()
        else:
            op_info = self.get_op_info(op_name, direction=direction)
            if op_info and op_info.get('2D'):
                op = self.objects['2D'](op_name)
            else:
                op = self.objects['1D'](op_name, args=op_info)
        # serial_grid=False (2026-11-16, q35rl bf16 补面): vllm bulk 形态 per-call
        # 旁路 GDN_SERIAL_GRID_OPS 串行锚 — 锚为 sglang-sfla E-leg flavor 常数
        # (device.yaml 注记: 禁止跨 flavor 平均/互代), vllm bulk chunk 并行结构
        # 不同 (kkt 12µs/chunk vs sglang 117.5µs 实测分叉)。旁路后走标准
        # roofline+efficiency 曲线路径 (kkt conf 注记: 串行链开销由实测比值
        # 反映, 理论为 roofline)。默认 None = 既有行为零漂移。kwarg 在本层
        # 剥离, 不透传 op 类 (flash_attn/2D get_mkn 签名固定)。
        # moe_e_act_hist (mt-4f299153d7fc, 2026-11-20): 实测路由直方图路径仅
        # op::FusedMoEGemm 族在 __call__ 内消费 (e_act 语义输入修正), 其余 op
        # 子方法签名固定同 serial_grid — 本层选择性透传, 未消费面剥离零影响。
        # mamba_state_bpe (mt-01e7e393f88c, 2026-11-21): GDN 状态 dtype (fp32/
        # bf16 双 flavor, 与部署 mamba_ssm_dtype 对齐) 仅 GDN 状态族在
        # __call__ 内消费 (gdn.py io 状态项), 同选择性透传口径。
        _moe_hist_ops = ('op::FusedMoEGemm', 'op::FusedMoEGemmBF16')
        _gdn_state_ops = ('op::GDN_RecurrentFwd', 'op::GDN_RecurrentFwdEager',
                          'op::ChunkGatedDeltaFwd')
        call_kwargs = {k: v for k, v in kwargs.items()
                       if k != 'serial_grid'
                       and (k != 'moe_e_act_hist' or schema_op in _moe_hist_ops)
                       and (k != 'moe_e_act_uniq' or schema_op in _moe_hist_ops)
                       and (k != 'moe_e_act_per_layer' or schema_op in _moe_hist_ops)
                       and (k != 'mamba_state_bpe' or schema_op in _gdn_state_ops)}
        res = op(shape, decoding=decoding, **call_kwargs)
        if kwargs.get('serial_grid') is not None:
            res['serial_grid'] = kwargs['serial_grid']
        if duration:
            res.update(op.utilization(res, backend, duration))
        elif backend:
            precision = precision if res['op_type'] in ['2D'] and op_name != 'aten::linear' else None
            if precision == 'fp8':
                res['precision'] = 'fp8'
            res['latency'] = op.exec(res, backend, decoding, precision)
        return res

    def __repr__(self):
        return str(self.engine)

    def __contains__(self, e):
        return True if e in self.engine else False

    def get(self, e, obj_name, cfg):
        return self.objects[e](obj_name, cfg)

    def get_func(self, e, *args, **kwargs):
        return self.engine[e](*args, **kwargs)

op_object = OpManager()

def register_op(cls_name):
    def wrapper(cls):
        op_object.add(cls, cls_name)
        return cls
    return wrapper
