from theory.core.common.report import Report
from copy import deepcopy


class Stream():
    def __init__(self, obj_name, config) -> None:
        # device: 当不同device执行不同的runtime时，需单独执行
        # runtime; 执行n个stream，根据sync逻辑顺序执行各个stream上workload，创建执行流并输出结果
        # stream; 将workload放入stream中，一个stream内顺序执行，2个stream间需要定义sync，支持多micro bs
        # workload; 一个workload为一个block的执行，输入硬件配置，输出含op，module层级的执行信息，并存储
        # blocks; 计算图按block和module进行构建，block会单独创建workload，module仅作递归调用至op
        # cudaLaunchKernelExC; 发布workload
        # runtime重点支持pp，ep，decoding，pd分离，rl等机制
        self.device = 'default'
        self.work_load  = dict()
        self.stack = list()

    def __call__(self, cls, item, data):
        pass

    def new(self):
        # new work load
        pass

    def add(self):
        # new op/module
        pass

    def __iter__(self):
        return self

    def __next__(self):
        pass


class Runtime():
    def __init__(self, obj_name, config) -> None:
        # device: 当不同device执行不同的runtime时，需单独执行
        # runtime; 执行n个stream，根据sync逻辑顺序执行各个stream上workload，创建执行流并输出结果
        # stream; 将workload放入stream中，一个stream内顺序执行，2个stream间需要定义sync，支持多micro bs
        # workload; 一个workload为一个block的执行，输入硬件配置，输出含op，module层级的执行信息，并存储
        # blocks; 计算图按block和module进行构建，block会单独创建workload，module仅作递归调用至op
        # cudaLaunchKernelExC; 发布workload
        # runtime重点支持pp，ep，decoding，pd分离，rl等机制
        self.device = 'default'
        self.streams = list()

    def __call__(self, cls, item, data):
        pass

    def new(self):
        # new work load
        pass

    def add(self):
        # new op/module
        pass


class RunnerBase():
    def __init__(self, obj_name, config) -> None:
        self.reporter = Report(obj_name)
        self.cfg_obj = config
        self.run = 'training' if config.training else 'inference'
        self.summary = Summary()
        self.decoding = False
        self.conf = None
        self.blocks = []
        self.stage = 'fwd'
        self.module_latency = {}
        self.stacks = []
        self.precision = {
            'params': config['main_params_dtype'],
            'optim': config['exp_avg_dtype'] if config['exp_avg_dtype'] == config['exp_avg_sq_dtype'] else None,
            'activation': config['main_grads_dtype'],
            'grad': config['main_grads_dtype'],
            'exp_avg': config['exp_avg_dtype'],
            'exp_avg_sq': config['exp_avg_dtype'],
        }
        self.state = dict()
        self.work_load = dict()
        self.fusion = dict()
        # experts: total experts; 存储分配
        # experts: activation experts; act experts per cards; work load;
        # stage：定义训练阶段
        # blocks: 在外面定义
        # 调度器, load profile负载
        # mla task

    def new(self, config, backend):
        self.run = 'training' if self.cfg_obj.training else 'inference'
        self.decoding = False
        self.stage = 'fwd'
        self.blocks.clear()
        self.stacks.clear()
        self.state.clear()
        self.work_load.clear()
        self.module_latency = {}
        self.conf = None
        self.summary = Summary()
        self.state = config.tags('runner')
        self.cfg_obj = config
        self.stream = {}
        self.debug = False
        self.config('device', backend.name)
        self.cfg_obj.check(backend.name)
        # Set parallel sizes on backend for comm latency computation
        backend._parallel['tp'] = self.state.get('tensor_model_parallel_size', 1)
        backend._parallel['ep'] = self.state.get('expert_model_parallel_size', 1)
        backend._parallel['pp'] = self.state.get('pipeline_model_parallel_size', 1)
        backend._parallel['dp'] = self.state.get('data_parallel_size', 1)

    def init_fusion(self, graph):
        for k, v in graph.items():
            if 'fusion' in v and v['fusion']:
                pattern = [a.split(';')[0] for a in v['base']['fwd']]
                # self.fusion[k] = {'name': k, 'pattern': pattern}
                self.fusion[pattern[0]] = {'name': k, 'pattern': pattern}
        for k, v in self.fusion.items():
            print('init_fusion:', k, v)

    def add_target(self, config):
        self.conf = config
        if config.target:
            self.reporter.add_target(config.target)

    def config(self, attr, value):
        if attr == 'decoding':
            self.decoding = value
            self.summary.set('seq_out', self.decoding, 'decoding')
        if attr == 'stage':
            self.stage = value
            return
        if attr in ['tokens_in', 'tokens_out', 'L3_requirement', 'kv_dim']:
            self.state[attr] = value
            return
        self.reporter.config(attr, value)

    def replay(self):
        for i in range(len(self.stacks)):
            self.reporter(*self.stacks[-i-1])

    def __call__(self, cls, item, data, stream='default'):
        # Capture sub-module latency for by_axis breakdown
        # module_latency is keyed by model_benchmark metric key (e.g. moe_attention_fwd)
        if cls == 'module' and data and 'latency' in data:
            axis = self._get_module_axis(item)
            if axis:
                if axis not in self.module_latency:
                    self.module_latency[axis] = 0
                self.module_latency[axis] += data['latency']
        # Attach module_path to op data — use metric key, not internal module name
        if cls == 'op' and isinstance(data, dict):
            stack = getattr(self, '_module_stack', [])
            # Translate internal module names to model_benchmark metric keys
            mb_stack = []
            for s in stack:
                axis = self._get_module_axis(s)
                if axis:
                    # Strip _fwd/_bwd suffix for path display
                    base = axis.rsplit('_', 1)[0] if axis.endswith(('_fwd', '_bwd')) else axis
                    mb_stack.append(base)
                else:
                    mb_stack.append(s)
            data['module_path'] = ' > '.join(mb_stack) if mb_stack else ''
        if self.stream:
            self.stream.append(cls, item, data, stream)
        else:
            if self.stage == 'fwd':
                if cls == 'op':
                    if self.state.get('fusion_tag') and item == self.fusion[self.state['fusion_tag']]['pattern'][self.state['fusion_i']]:
                        self.stacks.append((cls, item, data, self.stage))
                        if self.state['fusion_i'] == len(self.fusion[self.state['fusion_tag']]['pattern']) - 1:
                            self.reporter(cls, self.fusion[self.state['fusion_tag']]['name'], data, self.stage)
                            self.stacks.clear()
                            self.state['fusion_tag'] = None
                            if self.debug:
                                print('end:', cls, item, data, self.stage)
                            # input()
                        else:
                            self.state['fusion_i'] += 1
                            if self.debug:
                                print('continue:', cls, item, data, self.stage)
                    elif item in self.fusion:
                        self.stacks.append((cls, item, data, self.stage))
                        self.state['fusion_tag'] = item
                        self.state['fusion_i'] = 1
                        if self.debug:
                            print('start:', cls, item, data, self.stage)
                    else:
                        if self.stacks:
                            for i in range(len(self.stacks)):
                                self.reporter(*self.stacks[i])
                            self.stacks.clear()
                            self.state['fusion_tag'] = None
                            if self.debug:
                                print('failed:', cls, item, data, self.stage)
                            # input()
                        self.reporter(cls, item, data, self.stage)
                else:
                    self.reporter(cls, item, data, self.stage)
            elif self.stage == 'bwd':
                self.stacks.append((cls, item, data, self.stage))
            else:
                self.reporter(cls, item, data, self.stage)

    def add_work_load(self, stage, value):
        if stage not in self.work_load:
            self.work_load[stage] = []
        self.work_load[stage].append(value)

    def load(self, module_name, res, scale, stage='base'):
        self.add_work_load(self.stage, res['latency'])
        if self.stage == 'bwd':
            self.add_work_load('weight_update', res['weight_update'])
        # Collect per-module latency for by_axis breakdown
        # module_latency is keyed by model_benchmark metric key
        axis = self._get_module_axis(module_name)
        if axis:
            if axis not in self.module_latency:
                self.module_latency[axis] = 0
            self.module_latency[axis] += res['latency'] / scale
        if stage == 'decoding':
            self.summary.add(res, scale, stage)
        else:
            self.summary.add(res, scale)
            self('module', module_name, res)

    def _get_module_axis(self, module_name):
        """Map module name to model_benchmark by_axis metric keys.

        Uses _module_stack to find the parent metric key for 2-level sub-modules.
        """
        name = module_name.split('::')[-1] if '::' in module_name else module_name
        name = name.split(';')[0]
        stage_suffix = '_bwd' if self.stage == 'bwd' else '_fwd'

        # Direct 1:1 mapping with model_benchmark metric keys
        if name in ('embedding', 'moe_attention', 'moe_experts', 'dispatch', 'post_loss'):
            return f'{name}{stage_suffix}'
        if name == 'combine':
            return 'combine'

        # 2-level sub-modules: find parent metric key from module_stack
        stack = getattr(self, '_module_stack', [])
        metric_keys = {'embedding', 'moe_attention', 'moe_experts', 'dispatch', 'post_loss', 'combine'}
        for s in reversed(stack):
            s_name = s.split(';')[0]
            if s_name in metric_keys:
                if s_name == 'combine':
                    return 'combine'
                return f'{s_name}{stage_suffix}'

        # Legacy/internal names
        if name in ('Embedding',):
            return f'embedding{stage_suffix}'
        if name in ('Loss', 'Post&Loss', 'ColumnParallelLinear'):
            return f'post_loss{stage_suffix}'
        if name in ('DSv4Attention', 'Attention', 'SelfAttention', 'CrossAttention'):
            return f'moe_attention{stage_suffix}'
        return None

    def pipeline_parallel(self):
        if 'pipeline_model_parallel_size' in self.state and self.state['pipeline_model_parallel_size'] > 1:
            typ = self.cfg_obj['pipeline_type']
            PP = self.state['pipeline_model_parallel_size']
            M = self.state.get('gradient_accumulation_steps')
            F = self.work_load['fwd'][0]
            B = self.work_load['bwd'][0] if 'bwd' in self.work_load else 0
            FB = F + B
            W = self.work_load['weight_update'][0] if 'weight_update' in self.work_load else 0
            V = 0
            if 'virtual_pipeline_model_parallel_size' in self.state:
                typ = 'VirtualPipe'
                V = self.state['virtual_pipeline_model_parallel_size']
            return get_bubble(typ, PP, FB, F, B, W, V=V, M=M, cfg=self.cfg_obj)
        return {}

    def experts_parallel(self):
        '''
        "n_group": 8,
        "n_routed_experts": 256, # 非共享专家数
        "n_shared_experts": 1, # 共享专家书
        "num_experts_per_tok": 8, # 每个token激活抓夹数
        "num_hidden_layers": 61, #transformer层数
        "pretraining_tp": 1, # 预训练tp数
        topk2 * 8; choose top8
        '''
        if 'pipeline_model_parallel_size' in self.state and self.state['pipeline_model_parallel_size'] > 1:
            PP = self.state['pipeline_model_parallel_size']
            M = self.state['gradient_accumulation_steps']
            FB = self.work_load['fwd'][0] + self.work_load['bwd'][0]
            F = self.work_load['fwd'][0]
            B = self.work_load['bwd'][0]
            W = self.work_load['weight_update'][0]
            M = self.state['gradient_accumulation_steps']
            if 'virtual_pipeline_model_parallel_size' in self.state:
                typ = 'VirtualPipe'
                V = self.state['virtual_pipeline_model_parallel_size']
            return get_bubble(typ, PP, FB, F, B, W, V=V, M=M)
        return {}

    def _exec(self, device, backend, workload, streams, cfg):
        for stream in streams:
            pass

    @staticmethod
    def compose_step_wall(per_layer_ms, state=None, model_cfg=None, training_cfg=None):
        """torchtrace step-wall composition (compute_card_step_wall_ms) on module values.

        Canonical weighted sum of module-level data for one optimizer step
        (n layers × k gradient-accumulation microbatches). Single-source
        formula — compute_full_network delegates here; external callers
        (model_benchmark module_perf Σ(iter 裁剪)) pass frontend column values.

        per_layer_ms conventions (ms, model_benchmark metric keys):
          layer-class, per-layer per-MB (× num_layers × grad_accum applied
            inside): moe_attention_fwd/bwd, moe_experts_fwd/bwd,
            dispatch_fwd/bwd, combine, rmsnorm_add_fwd/bwd (optional;
            torchtrace attention timer usually absorbs it — pass None/0 for
            measured columns to avoid double counting)
          per-MB (× grad_accum): embedding_fwd, post_loss_fwd, post_loss_bwd;
            iter_mbs_itv applied ×(grad_accum-1) (host inter-MB interval)
          per-step (×1): embedding_bwd, dataloader, step_prefix,
            step_end_optimizer

        state: gradient_accumulation_steps / pipeline_model_parallel_size /
          virtual_pipeline_model_parallel_size / num_microbatches (megatron args)
        model_cfg: num_layers / first_k_dense_replace / moe_overlap
        Returns {'per_mb_ms', 'step_wall_ms', 'iteration_ms', 'bubble',
                 'missing', 'composition'}.
        """
        state = state or {}
        model_cfg = model_cfg or {}
        training_cfg = training_cfg or {}
        grad_accum = state.get('gradient_accumulation_steps', 1)
        pp = state.get('pipeline_model_parallel_size', 1)
        vpp = state.get('virtual_pipeline_model_parallel_size', 1)
        num_microbatches = state.get('num_microbatches', grad_accum)
        num_layers = model_cfg.get('num_layers', 1)
        first_k_dense = model_cfg.get('first_k_dense_replace', 0)
        n_moe = num_layers - min(first_k_dense, num_layers)
        moe_overlap = model_cfg.get('moe_overlap', state.get('moe_overlap', False))

        def val(key):
            v = per_layer_ms.get(key)
            return float(v) if isinstance(v, (int, float)) else 0.0

        missing = [k for k in (
            'moe_attention_fwd', 'moe_attention_bwd', 'moe_experts_fwd',
            'moe_experts_bwd', 'dispatch_fwd', 'dispatch_bwd', 'combine',
            'embedding_fwd', 'embedding_bwd', 'post_loss_fwd', 'post_loss_bwd',
            'dataloader', 'step_prefix', 'step_end_optimizer')
            if not isinstance(per_layer_ms.get(k), (int, float))]

        # per-layer block totals (per MB)
        attn_fwd = val('moe_attention_fwd') + val('rmsnorm_add_fwd')
        attn_bwd = val('moe_attention_bwd') + val('rmsnorm_add_bwd')
        experts_fwd = val('moe_experts_fwd')
        experts_bwd = val('moe_experts_bwd')
        dispatch_fwd = val('dispatch_fwd')
        dispatch_bwd = val('dispatch_bwd')
        combine = val('combine')

        if moe_overlap and n_moe > 0:
            moe_fwd = max(attn_fwd, dispatch_fwd) + max(experts_fwd, combine)
            moe_bwd = max(attn_bwd, dispatch_bwd) + max(experts_bwd, combine)
        else:
            moe_fwd = attn_fwd + experts_fwd + dispatch_fwd + combine
            moe_bwd = attn_bwd + experts_bwd + dispatch_bwd + combine

        # per-microbatch time (layer block × num_layers)
        per_mb = (val('embedding_fwd') + val('embedding_bwd')
                  + val('post_loss_fwd') + val('post_loss_bwd')
                  + (moe_fwd + moe_bwd) * num_layers)

        # per-step overheads
        step_prefix = training_cfg.get('step_prefix_ms',
                                       per_layer_ms.get('step_prefix', 0))
        step_end = training_cfg.get('step_end_optimizer_ms',
                                    per_layer_ms.get('step_end_optimizer', 0))
        iter_mbs_itv = training_cfg.get('iter_mbs_itv_ms',
                                        per_layer_ms.get('iter_mbs_itv', 0))
        dataloader = training_cfg.get('dataloader_ms',
                                      per_layer_ms.get('dataloader', 0))
        for name, src in (('step_prefix', step_prefix), ('step_end', step_end),
                          ('iter_mbs_itv', iter_mbs_itv), ('dataloader', dataloader)):
            if not isinstance(src, (int, float)):
                src = 0.0
                if name == 'step_prefix':
                    step_prefix = 0.0
                elif name == 'step_end':
                    step_end = 0.0
                elif name == 'iter_mbs_itv':
                    iter_mbs_itv = 0.0
                else:
                    dataloader = 0.0

        step_wall = (step_prefix + per_mb * grad_accum
                     + (grad_accum - 1) * iter_mbs_itv + step_end)
        compute_ms = dataloader + step_wall

        if pp > 1:
            bubble = (pp - 1) / (num_microbatches * vpp + pp - 1)
            iteration_ms = compute_ms / (1 - bubble)
        else:
            bubble = 0.0
            iteration_ms = compute_ms

        return {
            'per_mb_ms': per_mb,
            'step_wall_ms': step_wall,
            'iteration_ms': iteration_ms,
            'bubble': bubble,
            'missing': missing,
            'composition': {
                'num_layers': num_layers, 'grad_accum': grad_accum,
                'layer_block_per_mb_ms': moe_fwd + moe_bwd,
                'per_mb_total_ms': per_mb, 'step_prefix_ms': step_prefix,
                'iter_mbs_itv_ms': iter_mbs_itv * (grad_accum - 1),
                'step_end_ms': step_end, 'dataloader_ms': dataloader,
            },
        }

    def compute_full_network(self, backend, cfg):
        """Compute full-network prediction aligned with torchtrace/model_benchmark.

        Module-level latencies (ms) are classified into model_benchmark metric keys:
          flat: embedding_fwd/bwd, post_loss_fwd/bwd, dense_mlp_fwd/bwd
          by_axis.attention: moe_attention_fwd/bwd, dense_attention_fwd/bwd
          by_axis.moe_experts: moe_experts_fwd/bwd
          by_axis.dispatch_combine: dispatch_fwd/bwd, combine

        Formula (torchtrace compute_card_step_wall_ms + compute_iteration_and_globals):
          per_mb = emb_fwd + emb_bwd + post_loss_fwd + post_loss_bwd
                 + n_dense × (dense_fwd + dense_bwd)
                 + n_moe × (moe_fwd + moe_bwd)
          step_wall = step_prefix + per_mb × grad_accum + (grad_accum-1) × iter_mbs_itv + step_end
          iteration_time = (dataloader + step_wall) / 1000 / (1 - bubble)
          bubble = (pp-1) / (num_microbatches × vpp + pp-1)
          tps = seq × mbs × grad_accum / iteration_time
          tflops = flops / (iteration_time × 1e12 × world_size)
          MFU% = tflops / peak_tflops × 100
        """
        ml = self.module_latency
        grad_accum = self.state.get('gradient_accumulation_steps', 1)
        num_microbatches = self.state.get('num_microbatches', grad_accum)
        seq_length = self.state.get('seq_length', 4096)
        mbs = self.state.get('micro_batch_size', 1)

        # Model architecture: dense vs MoE layer counts
        model_cfg = self.conf.model_cfg if self.conf else {}
        num_layers = model_cfg.get('num_layers', 1)
        training_cfg = self.cfg_obj.training_cfg if self.cfg_obj else {}

        # Convert module latencies from us to ms (op.exec returns us)
        def ms(key):
            return ml.get(key, 0) / 1e3

        # module_latency layer-class keys are already ×num_layers (Module
        # scaling); compose_step_wall takes per-layer per-MB values → divide
        # back. Per-MB / per-step keys pass through unchanged.
        def per_layer(key):
            v = ms(key)
            return v / num_layers if num_layers else 0.0

        per_layer_ms = {
            'moe_attention_fwd': per_layer('moe_attention_fwd'),
            'moe_attention_bwd': per_layer('moe_attention_bwd'),
            'moe_experts_fwd': per_layer('moe_experts_fwd'),
            'moe_experts_bwd': per_layer('moe_experts_bwd'),
            'dispatch_fwd': per_layer('dispatch_fwd'),
            'dispatch_bwd': per_layer('dispatch_bwd'),
            'combine': per_layer('combine'),
            'embedding_fwd': ms('embedding_fwd'),
            'embedding_bwd': ms('embedding_bwd'),
            'post_loss_fwd': ms('post_loss_fwd'),
            'post_loss_bwd': ms('post_loss_bwd'),
        }
        composed = self.compose_step_wall(per_layer_ms, self.state, model_cfg,
                                          training_cfg)
        per_mb = composed['per_mb_ms']
        step_wall = composed['step_wall_ms']
        bubble = composed['bubble']
        iter_sec = composed['iteration_ms'] / 1000

        # ×num_layers totals for module_metrics reporting (original口径)
        attn_fwd = ms('moe_attention_fwd')
        attn_bwd = ms('moe_attention_bwd')
        moe_experts_fwd = ms('moe_experts_fwd')
        moe_experts_bwd = ms('moe_experts_bwd')
        dispatch_fwd = ms('dispatch_fwd')
        dispatch_bwd = ms('dispatch_bwd')
        combine = ms('combine')
        emb_fwd = ms('embedding_fwd')
        emb_bwd = ms('embedding_bwd')
        post_loss_fwd = ms('post_loss_fwd')
        post_loss_bwd = ms('post_loss_bwd')

        # Throughput
        tokens_per_step = seq_length * mbs * grad_accum
        tps = tokens_per_step / iter_sec if iter_sec > 0 else 0

        # MFU: flops_per_step / (iter_sec × peak_tflops × world_size) × 100
        # 2D_flops in summary includes both fwd and bwd op flops (each op's 2D_flops
        # is forward-only 2*M*K*N). Total training = fwd + 2*bwd = 3*fwd.
        # Since 2D_flops = fwd + bwd = 2*fwd, actual = 1.5 × 2D_flops.
        total_flops = self.summary.data.get('default', {}).get('2D_flops', 0)
        if isinstance(total_flops, dict):
            total_flops = sum(total_flops.get(k, [0])[0] if isinstance(total_flops.get(k), list) else total_flops.get(k, 0) for k in total_flops)
        total_flops_per_step = total_flops * 1.5 * grad_accum  # 1.5x: 2D_flops has fwd+bwd, training = 3*fwd = 1.5*(fwd+bwd)
        # world_size from hardware config (total GPUs)
        world_size = self.cfg_obj.hw_cfg.get('n_device', 1) if self.cfg_obj else 1
        peak_tflops = backend._compute.get('2D_fp16', 0)
        tflops = total_flops_per_step / (iter_sec * 1e12 * world_size) if iter_sec > 0 else 0
        mfu = tflops / peak_tflops * 100 if peak_tflops > 0 else 0

        # Module-level latencies in model_benchmark key format (ms)
        module_metrics = {
            'embedding_fwd': emb_fwd,
            'embedding_bwd': emb_bwd,
            'post_loss_fwd': post_loss_fwd,
            'post_loss_bwd': post_loss_bwd,
            'moe_attention_fwd': attn_fwd,
            'moe_attention_bwd': attn_bwd,
            'moe_experts_fwd': moe_experts_fwd,
            'moe_experts_bwd': moe_experts_bwd,
            'dispatch_fwd': dispatch_fwd,
            'dispatch_bwd': dispatch_bwd,
            'combine': combine,
        }

        return {
            'iteration-time': iter_sec,
            'MFU%': mfu,
            'tflops_per_sec_per_device': tflops,
            'tokens_per_sec_per_device': tps,
            'step_wall_ms': step_wall,
            'per_mb_ms': per_mb,
            'bubble': bubble,
            'n_dense_layers': min(model_cfg.get('first_k_dense_replace', 0), num_layers),
            'n_moe_layers': num_layers - min(model_cfg.get('first_k_dense_replace', 0), num_layers),
            'moe_overlap': model_cfg.get('moe_overlap', self.state.get('moe_overlap', False)),
            'module_metrics': module_metrics,
        }

    def exec(self, backend, cfg):
        summary = self.summary
        if self.stage == 'bwd':
            self.replay()
        pp_ratio = self.pipeline_parallel()
        for key in ['2D', 'FA', 'comm', 'latency', 'total_latency']:
            for stage in ['default', 'decoding']:
                summary.compute('mul', key, 1 / 1000 / 1000, stage=stage)
        if pp_ratio:
            for stage in ['default', 'decoding']:
                for key in ['params', 'activation']:
                    print(key, pp_ratio[key])
                    summary.compute('mul', key, pp_ratio[key], stage=stage)
                # exit()
                for key in ['latency', 'total_latency', '2D_flops']:
                    summary.compute('mul', key, 1/8, stage=stage)
                # for key in ['latency', 'total_latency']:
                #     summary.compute('mul', key, 1/(1-pp_ratio['bubble_rate'][stage]), stage=stage)
            summary.set('bubble_rate', pp_ratio['bubble_rate']['default'], 'default')
            summary.set('bubble', pp_ratio['bubble']['default'] / 1000 / 1000, stage='default')
        if self.stage == 'bwd':
            summary.compute('mul', 'optim', backend.bpe(self.precision['optim']) * 3 / 1000 / 1000 / 1000, 'params', stage='default')
        if self.decoding:
            summary.data['default']['activation'] = self.state['kv_dim'] * (self.state['tokens_in'] + self.state['tokens_out']) * backend.bpe(self.precision['activation'])
            # print(self.state['kv_dim'], self.state['tokens_in'], self.state['tokens_out'], summary.data['default']['activation'])
        for key in ['params', 'activation']:
            for stage in ['default']:
                summary.compute('mul', key, backend.bpe(self.precision[key]) / 1000 / 1000 / 1000, stage=stage)
        summary.compute('add', 'total_mem', 'params', 'activation', stage='default')
        if self.stage == 'bwd':
            summary.compute('add', 'total_mem', 'optim', stage='default')

        if self.state.get('L3_requirement') and backend._storage['L3'] < self.state['L3_requirement']:
            zero1_latency = backend.compute_DD_in_Node('all_gather', [self.state['optim'], 1000000000], 'fp32') / 1000 / 1000
            latency_added = min(zero1_latency, summary.total()['default']['latency'])
            if latency_added != zero1_latency:
                summary.compute('mul', '2D_flops', 4/3, stage='default')
                summary.compute('mul', '2D_flops', latency_added, stage='decoding')
            else:
                for stage in ['default', 'decoding']:
                    summary.compute('add', 'comm', latency_added, stage=stage)
            for key in ['latency', 'total_latency']:
                for stage in ['default', 'decoding']:
                    summary.compute('add', key, latency_added, stage=stage)
            # summary.compute('add', 'comm', backend._storage['L3'] - self.state['L3_requirement'], stage='decoding')
        else:
            for stage in ['default', 'decoding']:
                summary.compute('add', 'comm', 0.001, stage=stage)

        summary.summary()
        summary.compute('div', 'tps', self.state['tokens_in'], 'total_latency', 'default')
        summary.compute('div', 'tps', self.state['tokens_out'], 'total_latency', 'decoding')
        summary.compute('div', 'tps', self.state['tokens_in'] + self.state['tokens_out'], 'total_latency', 'total')
        for stage in ['default', 'decoding', 'total']:
            summary.compute(backend.flops_utilization_cluster, 'MFU', self.conf, ('2D_flops', 'latency'), stage=stage)
        for key in ['comm', '2D', 'FA']:
            for stage in ['default', 'decoding', 'total']:
                summary.compute('div', key + '_percent', key, 'latency', stage=stage)
        summary.set('HW', backend.name)

        # Compute full-network prediction aligned with model_benchmark
        fn = self.compute_full_network(backend, cfg)
        for k, v in fn.items():
            if k == 'module_metrics':
                continue
            summary.set(k, v, stage='default')
            summary.set(k, v, stage='total')
        # Store module metrics as flat keys for easy comparison
        for mk, mv in fn.get('module_metrics', {}).items():
            summary.set(f'mod_{mk}', mv, stage='default')
            summary.set(f'mod_{mk}', mv, stage='total')

        self.reporter('model', cfg, summary.total(), test_id=self.cfg_obj.name)

    def report(self):
        return self.reporter.report()


class ClusterRunner(RunnerBase):
    def __init__(self, cfg_obj, model, hw_object) -> None:
        super().__init__(cfg_obj, model, hw_object)
        self.obj_on_single_card = None
        self.obj_on_cluster = None
        self.obj_swap_by_tensor_parallel = None


class Summary():
    def __init__(self):
        self.data = {'default': {}, 'decoding': {}, 'total': {}}

    def add(self, values, scale, stage='default'):
        for k, v in values.items():
            if k in ['shape', 'op_type', 'num_layers']:
                continue
            if k in self.data[stage]:
                self.data[stage][k] += v
            else:
                self.data[stage][k] = v
        self.data[stage]['total_latency'] = self.data[stage]['latency'] / scale

    def compute(self, op, out, value, attr=None, stage='total'):
        if not self.data[stage]:
            return
        if not attr:
            attr = out
        if isinstance(value, str):
            value = self.data[stage][value]
        if op == 'mul':
            self.data[stage][out] = value * self.data[stage][attr]
        elif op == 'add':
            self.data[stage][out] = value + self.data[stage][attr]
        elif op == 'div':
            self.data[stage][out] = value / self.data[stage][attr]
        elif out == 'MFU':
            self.data[stage][out] = op(self.data[stage][attr[0]],
                                       # value['n_device'],
                                       1,
                                       value['precision'],
                                       self.data[stage][attr[1]])

    def set(self, key, value, stage='default'):
        self.data[stage][key] = value

    def summary(self):
        self.data['total'] = deepcopy(self.data['default'])
        if self.data['decoding']:
            for k, v in self.data['decoding'].items():
                if k in ['params', 'activation']:
                    continue
                if k not in self.data['total']:
                    self.data['total'][k] = v
                else:
                    self.data['total'][k] += v

    def total(self):
        return self.data


def get_bubble(typ, PP, FB, F=0, B=0, W=0, V=1, M=1, cfg=None):
    ratio = {'bubble': {'default': 0, 'decoding': 0},
             'bubble_rate': {'default': 0, 'decoding': 0},
             'params':1, 'activation': 1}
    if typ == 'chunked_prefill':
        ratio = {'bubble': {'default': 1/cfg['chunked_prefill']*F, 'decoding': 0.05*F},
                 'bubble_rate': {'default': 1/cfg['chunked_prefill'], 'decoding': 0.05},
                 'params':1/PP, 'activation': 1}
    if typ == '1F1B':
        ratio['bubble']['default'] = (PP-1) * (F+B)
        ratio.update({'params':1/PP, 'activation': 1})
    if typ == 'ZB1P':
        ratio['bubble']['default'] = (PP-1) * (F+B-W)
        ratio.update({'params':1/PP, 'activation': 1})
    if typ == 'ZeroPipe':
        ratio['bubble']['default'] = (PP/2-1) * (FB+B-3*W)
        ratio.update({'params':2/PP, 'activation': PP+1/PP})
    if typ == 'VirtualPipe':
        ratio['bubble']['default'] = (PP-1) * (F+B)
        ratio['bubble_rate']['default'] = (PP-1) / M / V
        ratio.update({'params':1/PP, 'activation': M//PP})
    if ratio['bubble_rate']['default'] == 0:
        ratio['bubble_rate']['default'] = ratio['bubble']['default'] / M * (F+B)
    return ratio
