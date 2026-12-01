from theory.core.collections.op.performance import op_object
from theory.core.common.op import TimeObj
from copy import deepcopy
import re


def _split_top(s):
    """Top-level ', ' split — bracket/paren aware (PD-4, 2026-11-16)。

    嵌套形状条目 (如 conv1d [[B,M,C],[C,W]]) 需要 ", " 只在顶层生效;
    无括号串与原 split(', ') 逐位一致 (既有 conf 行为不变), 括号内
    ", " 不再撕裂嵌套元素 (原实现把 [B, M, C] 撕成 '[B' 碎片)。
    """
    parts, depth, cur, i = [], 0, '', 0
    while i < len(s):
        c = s[i]
        if c in '[(':
            depth += 1
        elif c in '])':
            depth -= 1
        if depth == 0 and s.startswith(', ', i):
            parts.append(cur)
            cur = ''
            i += 2
            continue
        cur += c
        i += 1
    parts.append(cur)
    return parts


class Module(object):
    def __init__(self, ops, name='', stage='', module_info=None, module_cfg=None, feature_override=None):
        self.name = name
        self.stage = stage
        self.ops = ops
        self.num_layers = 1
        self.launched_layers = 1
        self.module_info = module_info
        self.module_cfg = module_cfg
        self.feature_override = feature_override
        self.type = None
        self.func_memory = None
        self.func_comm = None
        self.precision = {}
        self.debug = False
        self.fusion = module_info['fusion'] if module_info and 'fusion' in module_info else False
        self.sub_module = self.create_module_by_config() if module_info else []

    def get_this_module(self, this_module, shape, feature):
        if this_module.get('shape'):
            if not shape:
                shape = this_module['shape']
                self.shape[0] = this_module['shape']
            if isinstance(shape, str):
                shape = _split_top(shape[1:-1])
            # print('shape:', self.shape, this_module['shape'], shape)
            if isinstance(self.shape[1], list):
                this_module['size'] = self.get_shape_info(self.shape[0], self.shape[1], shape)
        else:
            if not shape:
                shape = self.shape[0]
            if isinstance(shape, str):
                shape = _split_top(shape[1:-1])
            # print('shape:', self.shape, shape)
            if isinstance(self.shape[1], list):
                this_module['size'] = self.get_shape_info(self.shape[0], self.shape[1], shape)
        if 'num_layers' in this_module and isinstance(this_module['num_layers'], str):
            try:
                this_module['num_layers'] = this_module['size'][this_module['shape'].index(this_module['num_layers'])]
            except:
                this_module['num_layers'] = self.module_cfg.shape(this_module['num_layers'])
        else:
            this_module['num_layers'] = 1
        return this_module, feature

    def get_value(self, item, input_item=None, input_size=None):
        def get_value(k, input_item, input_size):
            try:
                v = eval(k)
            except:
                # 符号环境二次求值 (ms-e5d76e48 Phase1b): 形状符号按位绑定 input_size
                # + feature 形状表全符号注入后整体 eval — 支持嵌套括号复合表达式
                # (如 (2*H+2*NKV)*KC, 原 '+'/'*' 逐段 split 会撕碎括号);
                # 求值失败仍走原 split fallback, 既有行为不变。
                env = {}
                if input_item and input_size:
                    env.update({s: input_size[i] for i, s in enumerate(input_item) if i < len(input_size)})
                for sym in set(re.findall(r'[A-Za-z_][A-Za-z_0-9]*', k)):
                    if sym not in env:
                        try:
                            env[sym] = self.module_cfg.shape(sym)
                        except Exception:
                            pass
                try:
                    return eval(k, {'__builtins__': {}}, env)
                except Exception:
                    pass
                if '*' in k:
                    parts = k.split('*')
                    v = 1
                    for p in parts:
                        pv = get_value(p.strip(), input_item, input_size)
                        if pv is None:
                            v = None
                            break
                        v *= pv
                elif '/' in k:
                    parts = k.split('/')
                    v = None
                    for p in parts:
                        pv = get_value(p.strip().strip('()'), input_item, input_size)
                        if v is None:
                            v = pv
                        elif pv and pv != 0:
                            v = v / pv
                elif input_item and k in input_item and input_item.index(k) < len(input_size):
                    v = input_size[input_item.index(k)]
                else:
                    v = self.module_cfg.shape(k)
            return v
        item = item.strip()
        # ms-e5d76e48 Phase4 (mt-33eab4f4d005): 复合式整体 env-eval 前置。
        # 外层 '+'/'/' legacy 预处理按朴素 split 撕碎括号复合式 —
        # (2*H+2*NKV)*KC 曾解析为 0 (FA qkv mm N=0 / qk_rmsnorm_rope io=0,
        # 模型级 FA 面漏计; Phase2 host_step 标定余项吸收掩盖)。
        # 与内层同源 env (ctx 按位绑定 + 全符号 shape() 注入) 整体求值,
        # 成功即返回; 失败走原 legacy 路径 — 既有可解析式行为逐位不变
        # (6*N+64 / NRE/EP / M*MRT/(NRE/EP) 等已验证 env-eval 等价)。
        env = {}
        if input_item and input_size:
            env.update({s: input_size[i] for i, s in enumerate(input_item)
                        if i < len(input_size)})
        if self.module_cfg is not None:
            for sym in set(re.findall(r'[A-Za-z_][A-Za-z_0-9]*', item)):
                if sym not in env:
                    try:
                        env[sym] = self.module_cfg.shape(sym)
                    except Exception:
                        pass
        try:
            return eval(item, {'__builtins__': {}}, env)
        except Exception:
            pass
        scale = 1
        processed = False
        if '+' in item:
            items = item.split('+')
            value = 0
            for k in items:
                sub = get_value(k.strip(), input_item, input_size)
                if sub is None:
                    sub = 0
                value += sub
            processed = True
        if '/' in item:
            # Handle nested divisions like M*MRT/(NRE/EP)
            # Split on the last '/' to separate numerator and denominator
            depth = 0
            split_idx = -1
            for i, c in enumerate(item):
                if c == '(':
                    depth += 1
                elif c == ')':
                    depth -= 1
                elif c == '/' and depth == 0:
                    split_idx = i
            if split_idx > 0:
                numerator = item[:split_idx].strip()
                denominator = item[split_idx+1:].strip()
                num_val = get_value(numerator, input_item, input_size)
                # Denominator may be a compound expression like (NRE/EP)
                if denominator.startswith('(') and denominator.endswith(')'):
                    denominator = denominator[1:-1]
                den_val = get_value(denominator, input_item, input_size)
                if den_val and den_val != 0:
                    return num_val / den_val
                else:
                    return num_val
            items = item.split('/')
            if len(items) != 2:
                print('Not support Now:', items)
                exit()
            scale = get_value(items[1].strip(), input_item, input_size) if items[1] else 1
            item = items[0]
            processed = False
        if '*' in item and not processed:
            items = item.split('*')
            value = 1
            for k in items:
                value *= get_value(k.strip(), input_item, input_size)
            processed = True
        if not processed:
            value = get_value(item.strip(), input_item, input_size)
        try:
            value /= scale
        except:
            print('failed scale:', item, value, scale)
            exit()
        return value

    def get_shape_info(self, input_item, input_size, target_item):
        if self.debug:
            print(input_item, input_size, target_item)
        if isinstance(target_item, str):
            target_item = target_item[1:-1].split(',')
        target_size = []
        def get_value(k, input_item, input_size):
            try:
                v = eval(k)
            except:
                if k in input_item:
                    v = input_size[input_item.index(k)]
                else:
                    v = self.module_cfg.shape(k)
            return v
        for item in target_item:
            target_size.append(self.get_value(item, input_item, input_size))
        return target_size

    def create_module_by_config(self):
        module_list = []
        module_info = self.module_info
        self.num_layers = module_info['num_layers'] if module_info.get('num_layers') else 1
        self.launched_layers = self.get_value(module_info['launched_layers']) if module_info.get('launched_layers') else 1
        self.shape = [module_info['shape'], module_info['size']]
        module_with_no_feature = True
        # Check feature_override first (for GDN/FA per-layer-type selection)
        if self.feature_override:
            for item in module_info:
                if item in self.feature_override and self.feature_override[item]:
                    module_info = module_info[item]
                    module_with_no_feature = False
                    break
        if module_with_no_feature:
            for item in module_info:
                if item in self.module_cfg.tags() and self.module_cfg.tags()[item]:
                    module_info = module_info[item]
                    module_with_no_feature = False
                    break
        if module_with_no_feature and 'base' in module_info:
            module_info = module_info['base']
        if self.debug:
            print('='*50, 'new', '='*50)
            print(self.name, self.module_info)
        stage = self.stage if self.stage in module_info else 'fwd'
        for item in module_info[stage]:
            feature = {}
            if ';' in item:
                items = item.split(';')
                item = items[0]
                i = 0
                if items[1].startswith('['):
                    shape = items[1]
                    i = 2
                else:
                    shape = []
                    i = 1
                for k in range(i, len(items)):
                    feature[items[k]] = True
            else:
                shape = []
            try:
                # 三段命名空间 (q36seg::fla::qkvzba_split 等): cls=首段, 余下为
                # 完整 trace op 名 — layer 判定只看首段 (ms-e5d76e48 Phase1b)
                parts = item.split('::')
                cls, module = parts[0], '::'.join(parts[1:])
            except:
                print('Err split ::', item)
                exit()
            # print('next_module:', cls, module, shape)
            if cls == 'layer':
                this_module = self.get_this_module(deepcopy(self.module_cfg.graph[module]), shape, feature)
                # Override num_layers for GDN/FA split (Qwen3.5 hybrid)
                # HF config layer_types: 3 GDN + 1 FA per group of LAF layers
                # So GDN = L * (LAF-1) / LAF, FA = L / LAF
                if 'gdn_layers' in feature or 'fa_layers' in feature:
                    laf = self.module_cfg.shape('LAF') if hasattr(self.module_cfg, 'shape') else 4
                    if laf and laf > 0 and laf != -1:
                        total_layers = int(self.num_layers) if self.num_layers else 1
                        n_fa = total_layers // laf
                        n_gdn = total_layers - n_fa
                    else:
                        n_gdn = int(self.num_layers) if self.num_layers else 1
                        n_fa = 0
                    target_layers = n_gdn if 'gdn_layers' in feature else n_fa
                    if target_layers <= 0:
                        continue  # Skip this sub-module (no layers of this type)
                    # Set num_layers to target_layers; parent will NOT multiply
                    # because we mark this module with _skip_parent_scaling
                    this_module[0]['num_layers'] = target_layers
                    this_module[0]['_skip_parent_scaling'] = True
                    # Set feature tag for sub-Module variant selection
                    if 'gdn_layers' in feature:
                        feature['gdn'] = True
                        # PD-4 图②: gdn_fused tag 激活时 (megatron master GDN
                        # fusion 双开, feature.py 'set' 镜像) 传给 moe_attention
                        # 选 gdn_fused 变体 (插入序先于 gdn)。
                        if self.module_cfg is not None and self.module_cfg.tags().get('gdn_fused'):
                            feature['gdn_fused'] = True
                    elif 'fa_layers' in feature:
                        feature['fa'] = True
                # Pass feature as override for sub-Module variant selection
                sub_feature = {k: v for k, v in feature.items() if k in ('gdn', 'fa', 'gdn_fused')} if feature else None
                module_list.append((item, (Module(None, module, self.stage, this_module[0], self.module_cfg, feature_override=sub_feature), this_module[1])))
            else:
                this_module = self.get_this_module({}, shape, feature)
                # print('op:', cls, module, this_module)
                module_list.append((item, this_module))
        return module_list

    def __call__(self, backend, runtime, args={}):
        this_args = deepcopy(args)
        if self.fusion:
            this_args['fusion'] = True
        # Track module context for op-to-module assignment
        if not hasattr(runtime, '_module_stack'):
            runtime._module_stack = []
        runtime._module_stack.append(self.name)
        summary = {'2D': 0, 'FA': 0, '2D_flops': 0, 'comm': 0, 'comm_data': 0, 'weight_update': 0}
        op_child_refs = []
        for module_name, module in self.sub_module:
            module, feature = module
            if isinstance(module, dict):
                # moe_e_act_hist (mt-4f299153d7fc, 2026-11-20): run-conf
                # feature.moe_e_act_hist 指向实测路由直方图 JSON 时透传给 op
                # (op::FusedMoEGemm/BF16 e_act 语义输入修正); 缺省 None —
                # 全部 op __call__ 均为 (shape, **kwargs), 未消费面自然吸收。
                _hist = (self.module_cfg.feature_cfg or {}).get('moe_e_act_hist') \
                    if getattr(self.module_cfg, 'feature_cfg', None) is not None else None
                # moe_e_act_uniq (P6 病灶 B, 2026-11-21): 实测逐步 distinct
                # uniq JSON (route_ab DoD1); 优先于 hist, 未覆盖 bs 回退零漂。
                _uniq = (self.module_cfg.feature_cfg or {}).get('moe_e_act_uniq') \
                    if getattr(self.module_cfg, 'feature_cfg', None) is not None else None
                # moe_e_act_per_layer (mt-07d8eb270e40 后继, 2026-11-22;
                # mt-cc6998fa52ce ① 回填/② 512 重裁): 模型模板 feature
                # 默认层 (q36-35b per-layer e_act, boot2 uniq v3 per_bs
                # 64/128/256/512 same 161.1/195.9/225.2/240.6) — per-layer
                # 优先于 uniq/hist; res['E_ACT_PER_LAYER'] 仅 FusedMoEGemm
                # 族携带, 逐层时长均值在 hardware 曲线层求取; 未覆盖 bs
                # 回退零漂。
                _epl = (self.module_cfg.feature_cfg or {}).get('moe_e_act_per_layer') \
                    if getattr(self.module_cfg, 'feature_cfg', None) is not None else None
                # mamba_state_bpe (mt-01e7e393f88c, 2026-11-21): run-conf
                # feature.mamba_state_bpe (4=fp32 缺省 / 2=bf16, 与部署
                # mamba_ssm_dtype 对齐 — GDN 状态 dtype 是部署配置语义)
                # 透传给 GDN 状态族 (gdn.py io 状态项, base.py 选择性注入);
                # 缺省 None = fp32 既有口径零漂。
                _sbpe = (self.module_cfg.feature_cfg or {}).get('mamba_state_bpe') \
                    if getattr(self.module_cfg, 'feature_cfg', None) is not None else None
                res = op_object(module_name, module['size'], backend, decoding=this_args.get('decoding'),
                                   precision=self.module_cfg.tags('runner').get('precision'),
                                   moe_e_act_hist=_hist, moe_e_act_uniq=_uniq,
                                   moe_e_act_per_layer=_epl, mamba_state_bpe=_sbpe, **feature)
                if 'c10d::barrier' in module_name:
                    res['latency'] = 0
                if runtime.stage in ['optim', 'bwd']:
                    del res['params']
                    del res['activation']
                elif res['activation']:
                    print('activation:', module_name, res['activation']/1000/1000/1000, 'G', module['size'], )
                if not this_args.get('fusion'):
                    fusion_det = runtime('op', module_name, res)
                    op_child_refs.append(res)
                # if res['op_type'] in ['2D', 'FA']:
                if res['op_type'] in ['FA']:
                    summary['FA'] += res['latency']
                elif res['op_type'] in ['2D']:
                    summary['2D'] += res['latency']
                elif res['op_type'] in ['Comm']:
                    summary['comm'] += res['latency']
            else:
                res = module(backend, runtime, this_args)
            if 'w_up' in feature:
                res['weight_update'] += res['latency']
            # Scale non-split children by parent num_layers
            # (split children like GDN/FA already have their own num_layers)
            is_split_child = False
            if not isinstance(module, dict) and hasattr(module, 'module_info') and module.module_info:
                is_split_child = module.module_info.get('_skip_parent_scaling', False)
            if not is_split_child and self.num_layers > 1:
                for k in list(res.keys()):
                    if k in ['op_type', 'shape', 'B', 'M', 'K', 'N', 'num_layers', 'precision', 'io_pattern', 'module_path', 'compute_pattern', 'E_ACT_PER_LAYER']:
                        continue
                    if isinstance(res[k], (int, float)):
                        res[k] *= self.num_layers
                    elif isinstance(res[k], dict):
                        for subk in res[k]:
                            if isinstance(res[k][subk], list):
                                res[k][subk] = [v * self.num_layers for v in res[k][subk]]
            for k, v in res.items():
                if k in ['op_type', 'shape', 'B', 'M', 'K', 'N', 'num_layers', 'precision', 'io_pattern', 'module_path', 'compute_pattern', 'E_ACT_PER_LAYER']:
                    continue
                if k not in summary:
                    summary[k] = 0
                if isinstance(v, dict):
                    for key in v:
                        for item in v[key]:
                            summary[k] += item
                else:
                    summary[k] += v
            if not isinstance(module, dict) and not this_args.get('fusion'):
                if not module.fusion:
                    runtime('module', module_name, res)
                else:
                    runtime('op', module_name, res)
        # Parent num_layers scaling is now handled per-child above
        # (non-split children scaled individually, split children handle their own)
        # PD-4 数值对齐 (2026-11-16): op 行 duration/io/flops 已按直接父模块
        # num_layers 聚合 (上方原地缩放), 记录除数 → op_table per_inst =
        # duration/layer_instances 落 "instances = 每步该 op 的层实例数"
        # 契约 (dump_op_table docstring), 免 tail 名猜测 (_layer_counts 仅覆盖
        # sglang 命名, megatron train 模块此前全落 default=1 → per_inst 虚高
        # ×n_layers)。仅标 op 行, 不入 summary (避免污染模块级累计)。
        for _r in op_child_refs:
            _r['layer_instances'] = self.num_layers
        if self.num_layers > 1 and self.debug:
            print('********************************* check loop:', self.num_layers)
        elif self.launched_layers > 1:
            for k in summary:
                if k in ['shape', 'num_layers', 'op_type', 'precision', 'io_pattern', 'module_path']:
                    continue
                if isinstance(summary[k], (int, float)):
                    summary[k] *= self.launched_layers
                elif isinstance(summary[k], dict):
                    for subk in summary[k]:
                        if isinstance(summary[k][subk], list):
                            summary[k][subk] = [v * self.launched_layers for v in summary[k][subk]]
        summary['shape'] = self.shape
        summary['num_layers'] = self.num_layers
        # Pop module context
        if hasattr(runtime, '_module_stack') and runtime._module_stack:
            runtime._module_stack.pop()
        return summary


class Block():
    def __init__(self, ops, name=None, stage=None, start= None, end= None, duration=None) -> None:
        self.ops = ops
        self.start = start
        self.end = end
        self.duration = None
        self.name = name
        self.stage = stage
        self.desp = set()
        self.add_duration(duration)

    def set(self, k, v):
        if k in ['duration']:
            self.add_duration(v)
        elif hasattr(self, k):
            setattr(self, k, v)
        if k in ['start', 'end']:
            self.add_duration(None)

    def add_duration(self, duration):
        if self.start is not None and self.end:
            if duration:
                if duration != self.end - self.start:
                    print('Err:', self.start, self.end, duration)
                    input('Pause')
                else:
                    self.duration = duration
            else:
                self.duration = self.end - self.start
        else:
            if duration:
                self.duration = duration
                if self.start is not None:
                    self.end = self.start + self.duration
                elif self.end:
                    self.start = self.end - self.duration
        if self.start is not None and self.end:
            self.desp.clear()
            for i in range(self.start, self.end):
                self.desp.add(self.ops[i].name)

    def print(self, name, ops=None, feature_dict={}):
        if not ops:
            ops = self.ops
        res = ['-'*20  + name + '-'*20]
        for i in range(self.start, self.end):
            line = [str(i), ops[i].name, ops[i].op_id, ':'.join(ops[i].stack)]
            if i in feature_dict:
                line.append(feature_dict[i].stage)
            res.append('->'.join(line))
        return res

    def print_tag(self, name=None, ops=None):
        res = str([self.start, self.end, self.end - self.start])
        return res

    def info(self, k):
        return self._info(k, typ='check')

    def _info(self, k, typ='std'):
        module_info = '{}_{} <{}, {}, {}>'.format(self.name, self.stage, self.start, self.end, self.duration)
        res = ['-'*20  + ' ' + str(k) + ':' + module_info  + ' ' + '-'*20]
        if typ == 'check':
            start = self.start - 10 if self.start >= 10 else 0
            end = self.end + 10 if self.end < len(self.ops) - 10 else len(self.ops) - 1
        else:
            start = self.start
            end = self.end
        jump = ''
        for i in range(start, end):
            if typ == 'check' and i > self.start + 10 and i < self.end - 10:
                jump += '.'
                continue
            tag = '-' if i < self.start else '+' if i >= self.end else ' '
            name = '  '*len(self.ops[i].stack) + self.ops[i].name
            if jump:
                res.append(jump)
                jump = ''
            line = '{} {} {:40} <{}> {}'.format(tag, i, name, self.ops[i].op_id,
                                              ':'.join(self.ops[i].stack))
            res.append(line)
        return res

    def desp_info(self):
        for i in range(self.start, self.end):
            yield self.ops[i]

    def match(self, ops_id, ops, back=True):
        matched = True
        module_index = self.end if back else self.start
        for i in range(100):
            index = -i if back else i
            op_obj = ops[ops_id + index]
            module_obj = ops[module_index + index]
            if module_obj.name != op_obj.name:
                matched = False
                break
        if i > 10:
            matched = True
        if not matched:
            return self._match(ops_id, ops, back)
        return matched, i, self.end - self.start - i

    def _match(self, ops_id, ops, back=True):
        block_zise = self.duration
        matched = {'pass': 0, 'fail': 0}
        last_match = 0
        for i in range(block_zise):
            index = -i if back else i
            op_obj = ops[ops_id + index]
            if op_obj.name in self.desp:
                matched['pass'] += 1
                last_match = index
            else:
                matched['fail'] += 1
        if matched['pass'] > block_zise * 0.9:
            matched = True
            print(ops_id, last_match, self.end - self.start - last_match)
            for i in range(ops_id + last_match - 1, ops_id + 1):
                print('\t', ops[i].name)
        else:
            matched = False
        return matched, last_match, self.end - self.start - last_match

    def leaky_match(self, desp):
        # print('leaky_match:', len(desp), len(self.desp))
        if desp == self.desp:
            return True
        return False


class RuntimeModule(Block, Module):
    def __init__(self, ops, block=None, name=None, stage=None, start= None, end= None) -> None:
        self.idx = 0
        self.inputs = []
        self.outputs = []
        self.theory_duration = 0
        self.desp = set()
        self.flops_utilization = 0.0
        self.use_count = 0
        self.memory = {}
        self.comm = {}
        if block:
            super().__init__(ops, block.name, block.stage, block.start, block.end, block.duration)
        else:
            super().__init__(ops, name, stage, start, end)

    def set(self, k, v):
        if hasattr(self, k):
            setattr(self, k, v)

    def print_module_info(self, device_id, index=0):
        module_info = self.module_info()
        duration = TimeObj(self.time('end') - self.time('start'), unit='ns')
        line = f"{device_id}:{module_info}-> {duration.to_str()}"
        return index, line

    def report_module_info(self):
        duration = TimeObj(self.time('end') - self.time('start'), unit='ns')
        info = '<{}, {}, {}> {}'.format(self.start, self.end, (self.end-self.start+1), duration.to_str())
        return self.name, self.stage,  info

    def module_info(self):
        return '{}_{} <{}, {}, {}>'.format(self.name, self.stage, self.start, self.end, self.duration)

    def block(self, *args, **kargs):
        return Block(self.ops, *args, **kargs)

    def new(self, *args, **kargs):
        return RuntimeModule(self.ops, *args, **kargs)

    def time(self, attr):
        id = getattr(self, attr)
        if attr == 'end':
            id -= 1
        return getattr(self.ops[id], attr)

    def module_match(self, block):
        if not self.leaky_match(block.desp):
            # print('leaky_match: failed')
            return False
        if self.name and block.name and self.name != block.name:
            # print('name_match: failed')
            return False
        if self.stage and block.stage and self.stage != block.stage:
            # print('stage_match: failed')
            return False
        return True


# class RuntimeModule(Module):
#     def __init__(self, ops, name='', stage='', start=None, end=None, duration=None) -> None:
#         super().__init__(ops, name, stage)
#         self.idx = 0
#         self.inputs = []
#         self.outputs = []
#         self.use_count = 0
#         self.start = start
#         self.end = end
#         self.duration = 0.0
#         self.theory_duration = 0
#         self.desp = set()
#         self.memory = {}
#         self.comm = {}
#         self.flops_utilization = 0.0


class RuntimeModuleSum(Module):
    def __init__(self):
        super().__init__()
        self.params = []
        self.params_count = 0
        self.use_count = 0
        self.flops_utilization = 0.0
