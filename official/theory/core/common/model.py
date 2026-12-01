from theory.core.common.module import Module
from copy import deepcopy


class Model(object):
    def __init__(self, cfg, name='', config=None, graph=None, customer=None, create_by_conf=False):
        self.name = name
        self.cfg = cfg['module']
        self.config = deepcopy(config)
        self.precision = {}
        self.run = 'training' if config.training else 'inference'
        self.set_config(graph, cfg['config'])
        if self.config['num_image_tokens']:
            self.config['seq_length'] += self.config['num_image_tokens']

        self.decoding = {}
        self.percent = {}
        self.create_by_conf = create_by_conf
        self.customer_config = customer
        self.sub_module = self.create_model_by_config(customer) if self.create_by_conf else self.create_model_by_loading(customer)
        # self.print()

    def set_config(self, graph, config):
        if config.get('modules'):
            self.config.set('modules', config.get('modules'))
        elif config.get('exec'):
            self.config.set('modules', config['exec'].get('workload'))
        else:
            print('Err: failed to load workload', config)
            exit()
        self.config.set('graph', graph)
        self.config.set('target', config.get('target'))

    def create_model_by_config(self, args, stage='fwd'):
        module_list = []
        module_cfg = self.config.modules
        for module_name in module_cfg:
            if module_name == 'optim' and stage == 'bwd':
                continue
            this_module = self.get_this_module(module_name, module_cfg[module_name], args)
            module_list.append((module_name, Module(None, module_name, stage, this_module, self.config)))
        return module_list

    def get_item(self, key, item, args):
        if key and key in args:
            value = args[key]
        elif isinstance(item, int) or isinstance(item, dict):
            value = item
        elif item in args:
            value = args[item]
        else:
            value = self.config.shape(item)
        return value

    def get_this_module(self, module_name, this_module, args):
        if 'shape' not in this_module:
            this_module['shape'] = []
        if 'loop' in this_module:
            this_module['num_layers'] = self.get_item(None, this_module['loop'], args)
        if 'decoding' in this_module:
            self.decoding[module_name] = self.get_item(None, this_module['decoding'], args)
        if 'percent' in this_module:
            self.percent[module_name] = self.get_item(None, this_module['percent'], args)
        this_module['size'] = deepcopy(this_module['shape'])
        for i in range(len(this_module['shape'])):
            this_shape = self.get_item(None, this_module['shape'][i], args)
            this_module['size'][i] = this_shape
        # print('this module:', this_module)
        return this_module

    def create_model_by_loading(self, args, stage='fwd'):
        module_list = []
        return module_list

    def apply_feature(self):
        pass

    def __call__(self, backend, runtime):
        runtime.new(self.config, backend)
        runtime.config('iter', 0)
        runtime.add_target(self.config)
        # ms-e5d76e48 Phase2 (mt-cb8d67639321): chunked prefill — run-conf
        # inference.chunked_prefill_size (>0 且 < prefill tokens) 显式启用;
        # 缺省 0 = 单发, 行为不变。按 per-seq 维切分 (seq_c = chunk, 尾块余量),
        # 每块重建模块树 (符号随 seq_length/kv_cache 重解析):
        #   - 线性 op (mm/norm/embedding/lm_head) 总量与单发逐项一致 (精确);
        #   - FA s_kv 随块累积 (KV=(c+1)·chunk) — causal 总量等价;
        #   - GDN chunk 族 NT=seq_c/BT 逐块, h checkpoint 写总量 = T_total/BT
        #     与单发一致 (块间状态经 h0 增量链传递口径)。
        chunk = 0
        if self.run == 'inference' and self.create_by_conf:
            chunk = int(self.config['chunked_prefill_size'] or 0)
        total_seq = self.config['seq_length']
        use_chunks = bool(chunk and total_seq and chunk < total_seq)
        if use_chunks:
            n_chunks = -(-int(total_seq) // int(chunk))
            for chunk_idx in range(n_chunks):
                seq_c = min(int(chunk), int(total_seq) - chunk_idx * int(chunk))
                self.config['seq_length'] = seq_c
                self.config['kv_cache'] = min((chunk_idx + 1) * int(chunk), int(total_seq))
                sub_module = self.create_model_by_config(self.customer_config)
                for module_name, module in sub_module:
                    if module_name == 'optim':
                        runtime.config('stage', 'optim')
                    res = module(backend, runtime)
                    scale = self.percent[module_name]['base'] if self.percent and module_name in self.percent and 'base' in self.percent[module_name] else 1
                    runtime.load(module_name, res, scale)
            self.config['seq_length'] = total_seq
            self.config['kv_cache'] = total_seq
        else:
            for module_name, module in self.sub_module:
                if module_name == 'optim':
                    runtime.config('stage', 'optim')
                res = module(backend, runtime)
                scale = self.percent[module_name]['base'] if self.percent and module_name in self.percent and 'base' in self.percent[module_name] else 1
                runtime.load(module_name, res, scale)
        if self.run == 'training':
            runtime.config('stage', 'bwd')
            sub_module = self.create_model_by_config(self.customer_config, 'bwd') if self.create_by_conf else self.create_model_by_loading(self.customer_config, 'bwd')
            for module_name, module in sub_module:
                res = module(backend, runtime)
                scale = self.percent[module_name]['base'] if self.percent and module_name in self.percent and 'base' in self.percent[module_name] else 1
                runtime.load(module_name, res, scale)
        runtime.config('tokens_in', self.config['seq_length'] * self.config['micro_batch_size'])
        if self.decoding:
            runtime.config('text_to_image', self.config['seq_length'] < 500) # tmp check!!!
            self.config['kv_cache'] = self.config['seq_length']
            self.config['seq_length'] = 1
            runtime.config('decoding', True)
            # ms-e5d76e48 Phase2 (mt-cb8d67639321): step 级 host 开销单列
            # (graph/eager 双模式经 run-conf inference.host_step_us 显式
            # 标定 — C4 终裁口径: 端到端 wall = busy + step host; busy 由 op
            # 语义链独立推导, host_step 为实测标定余项, 不摊入 op、不猜隐式
            # 常数。缺省 0 = 纯 busy 口径。cuda_graph 键仅作模式 provenance
            # 登记在 inference_cfg, 由测试/对齐脚本消费)。
            host_step_s = 0.0
            host_step_us = self.config['host_step_us']
            if host_step_us:
                host_step_s = float(host_step_us) * 1e-6
            accept_len = 1.0
            for module_name in self.decoding:
                tokens = self.decoding[module_name]
                runtime.cfg_obj.name += f"Out{self.config.size2str(tokens)}"
                if 'decoding' in self.customer_config:
                    name = self.config.update_test_id({'inference': self.customer_config['decoding']})
                    runtime.cfg_obj.name += f"_{name}"
                runtime.config('tokens', tokens)
                for i in range(tokens):
                    runtime.config('iter', i + 1)
                    self.config['kv_cache'] += 1
                    this_module = self.get_this_module(module_name, self.config.modules[module_name], self.customer_config)
                    # sglang 推理 decode 腿: 模块图谱有 decode 段则用之, 否则 fallback
                    # fwd (create_module_by_config 的 stage 查找兜底) — ms-e5d76e48 Phase1b
                    # 修复: 原实现误传外层遗留 `module` (Module 对象) 作 name —
                    # _module_stack 压入 Module 实例致 runner._get_module_axis TypeError。
                    module = Module(None, module_name, 'decode', this_module, self.config)
                    res = module(backend, runtime, args={'decoding': True})
                    # ms-e5d76e48 Phase2 (mt-cb8d67639321): MTP/spec-decode 乘子 —
                    # run-conf inference.mtp_layers/mtp_accept_len。
                    # MTP 头按 mtp_layers 个同构 decoder 层 busy 计 (per-layer =
                    # step_busy/num_layers; 头部 lm_head/sampler 与主链同构带
                    # 内近似, qwen36 卡 1.8 accept 为 provisional 带待 G4 α 实测
                    # 重标); accept_len 将 step 时长摊薄为 per-accepted-token
                    # 口径 (tpot 语义 = 每产出 token)。缺省 0/1.0 = 无 MTP,
                    # 行为逐位不变。
                    mtp_layers = int(self.config['mtp_layers'] or 0)
                    accept_len = float(self.config['mtp_accept_len'] or 1.0)
                    if mtp_layers:
                        n_layers = max(1, int(self.config['num_layers'] or 1))
                        mtp_head_s = res['latency'] * mtp_layers / n_layers
                        res['latency'] += mtp_head_s
                        res['mtp_head'] = mtp_head_s
                    if accept_len and accept_len != 1.0:
                        res['latency'] /= accept_len
                        res['accept_len'] = accept_len
                    if host_step_s:
                        # res['latency'] 单位为 µs (summary.exec 统一 ×1e-6 转 s) —
                        # host_step_us 同单位累加 (原按秒加 2.2e-3µs 不可见, 已修)。
                        res['latency'] += host_step_us
                        res['step_host'] = host_step_us
                    scale = self.percent[module_name]['decoding'] if self.percent and module_name in self.percent and 'decoding' in self.percent[module_name] else 1
                    runtime.load(module_name, res, scale, stage='decoding')
                runtime('module', module_name, res)
            runtime.config('tokens_out', tokens * self.config['micro_batch_size'] * (accept_len if self.decoding else 1))
            # ms-e5d76e48 Phase2: GQA kv_dim 修正 — 2·NKV·KC (原 2·H·D 对
            # GQA 模型 8x 高估 q36: 2·2·256 vs 2·16·256; PD KV 字节面消费)。
            if self.config.tags().get('mla'):
                runtime.config('kv_dim', self.config.shape('KVR') + self.config.shape('QKR'))
            elif self.config.tags().get('gqa'):
                runtime.config('kv_dim', 2 * self.config.shape('NKV') * self.config.shape('KC'))
            else:
                runtime.config('kv_dim', 2 * self.config.shape('H') * self.config.shape('D'))
        else:
            runtime.config('tokens_out', 0)
        if module_name in self.percent and self.percent[module_name].get('L3_requirement'):
            runtime.config('L3_requirement', self.percent[module_name]['L3_requirement'])
            runtime.config('optim', self.percent[module_name]['optim'])

        # ms-e5d76e48 Phase2 (mt-cb8d67639321): PD 分离字节面 — theory 只产
        # per-phase 迁移字节面, P:D 平衡/link 带宽敏感性留 factory 组合器
        # (q36_pd_scenario_eval.py 升级消费本面; 边界裁定见升级方案 §Phase2-5)。
        # 口径与 factory 公式对拍 (q36_pd_scenario_eval.py:25-26):
        #   gdn_state = L×(LNVH·LKHD·LVHD + 2·LNVH·LVHD·(LCKD-1))×2B
        #   (bf16 迁移口径, q36 = 43.9MB/seq; conv 面 2·LNVH·LVHD=8192 通道);
        #   kv/token = 2·NKV·KC×2B (bf16 KV)。
        try:
            lnvh = self.config.shape('LNVH')
            lkhd = self.config.shape('LKHD')
            lvhd = self.config.shape('LVHD')
            lckd = self.config.shape('LCKD')
            n_layers = int(self.config['num_layers'] or 1)
            gdn_state_bytes = n_layers * (lnvh * lkhd * lvhd
                                         + 2 * lnvh * lvhd * (lckd - 1)) * 2
            kv_bytes_per_token = 2 * self.config.shape('NKV') \
                * self.config.shape('KC') * 2 if self.config.tags().get('gqa') \
                else 2 * self.config.shape('H') * self.config.shape('D') * 2
            kv_cache_len = int(self.config['kv_cache'] or self.config['seq_length'] or 0)
            runtime.summary.set('pd_plane', {
                'gdn_state_bytes_per_seq': gdn_state_bytes,
                'kv_bytes_per_token': kv_bytes_per_token,
                'kv_bytes_per_seq': kv_bytes_per_token * kv_cache_len,
                'kv_cache_len': kv_cache_len,
                'num_layers': n_layers,
                'formula_prov': 'q36_pd_scenario_eval.py:25-26 parity (bf16)',
            }, 'default')
        except Exception:
            pass  # 非 GDN/GQA 模型 (l4e128 训练件等) 无 LNVH 符号 — 无 PD 面

        runtime.exec(backend, self.customer_config if self.customer_config else 'model')

    def __map__(self):
        if not self.cfg:
            return

    def __iter__(self):
        if not self.cfg:
            return
        for struct in self.cfg:
            for stage in self.cfg[struct]:
                for layers in self.cfg[struct][stage]:
                    for layer_name in layers:
                        if isinstance(layers[layer_name], list):
                            for op_info in layers[layer_name]:
                                if isinstance(op_info, dict):
                                    yield struct, stage, layer_name, op_info['name'], op_info
                                else:
                                    yield struct, stage, layer_name, op_info, {}
                        elif isinstance(layers[layer_name], dict):
                            yield struct, stage, layer_name, layer_name, layers[layer_name]
                        else:
                            yield struct, stage, layer_name, layers[layer_name], {}

    def print(self):
        for struct, stage, layer_name, op_name, op_info in self:
            op_info = op_name + ': ' + str(op_info)
            print(struct, stage, layer_name, op_info)

    def save(self):
        pass
