#!/usr/bin/env python3
"""Generate model-module-op description files for CodeEnv2.5/2.6 models.

Output format (aligned with model_benchmark/metrics/perf):
  model:        architecture params + target_config + theory output
  modules:      by_axis aligned module latencies (ms) + op_list per module
  ops:          per-op detail (trace_op_name, base_op_name, shape, schema, theory)
  measured:     model_benchmark measured values for comparison
"""
import os, sys, yaml
os.environ['PYTHONPATH'] = './'
sys.path.insert(0, '.')

from theory.core.common.module import Module
from theory.core.common.scheduler import Scheduler
from theory.core.backend.hardware import HardwareLoader
from theory.core.collections.op.performance import op_object
from theory.core.collections.module.module_graph import ModuleGraphObject
from theory.core.loaders import loader

MODELS = [
    ('deepseek_v4_flash', 'readout/model/H100PCIE_deepseek_v4_flash_pretrain_bf16_4k.yaml'),
    ('qwen3_5_35b',       'readout/model/H100PCIE_qwen3_5_35b_pretrain_bf16_4k.yaml'),
    ('qwen3_235b',        'readout/model/H100PCIE_qwen3_235b_pretrain_bf16_4k.yaml'),
    ('deepseek_v3',       'readout/model/H100PCIE_deepseek_v3_pretrain_bf16_4k.yaml'),
    ('hunyuan_image3',    'readout/model/H100PCIE_hunyuan_image3_pretrain_bf16_14k.yaml'),
    ('hunyuan3_30b',      'readout/model/H100PCIE_hunyuan3_30b_sft_bf16_8k.yaml'),
]

MB_PERF_DIR = '/home/zhong.li/mount_data/code/tops/system_test/model_benchmark/metrics/perf'
MB_MAP = {
    'deepseek_v4_flash': 'deepseek-v3.yaml',
    'deepseek_v3':       'deepseek-v3.yaml',
    'qwen3_5_35b':       'qwen35-35b.yaml',
    'qwen3_235b':        'qwen3-235b.yaml',
    'hunyuan_image3':    'hunyuanimage3.yaml',
    'hunyuan3_30b':      None,
}


def load_mb_data(model_key):
    """Load model_benchmark data for comparison."""
    mb_file = MB_MAP.get(model_key)
    if not mb_file:
        return {}
    path = os.path.join(MB_PERF_DIR, mb_file)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        data = yaml.safe_load(f)
    result = {}
    target = data.get('target', {})
    for hw_name, hw_data in target.items():
        result[hw_name] = {'flat': hw_data.get('flat', {}),
                           'by_axis': hw_data.get('by_axis', {})}
    ref = data.get('reference', {})
    for ref_key, ref_data in ref.items():
        hw = ref_key.split('_')[0]
        if hw not in result:
            result[hw] = {}
        result[hw]['reference'] = ref_data
    result['target_config'] = data.get('target_config', {})
    result['model_config'] = data.get('model_config', {})
    return result


def resolve_op(op_name):
    """Resolve op name to schema op and get basic info."""
    schema_op = op_object.resolve_schema(op_name)
    if schema_op == 'framework':
        return 'framework', None, 'framework'
    basic_info = op_object.get_op_info(op_name)
    schema_str = None
    if basic_info and schema_op and schema_op in op_object.basic_ops:
        schema_str = op_object.basic_ops[schema_op].get('schema', [])
    return schema_op, basic_info, schema_str


def capture_model(run_config_path, hw_name):
    """Run model theory and capture ops, modules, and full-network output."""
    update_cfg = {'path': run_config_path, 'hw_cfg': {'hardware': [hw_name]}}
    run_config = loader.load('run_config', cfg=update_cfg)['this']
    graph_dict = ModuleGraphObject(None)('transformer', None)
    hw_loader = HardwareLoader()
    runner = Scheduler(f'{hw_name}_run', run_config, hw_loader)
    runner.create_schedule(graph_dict, create_by_conf=True)
    try:
        runner()
    except SystemExit:
        pass
    except Exception:
        pass

    # Extract ops from Report (module_path is set by RunnerBase.__call__)
    report = runner.runtime.reporter
    ops = []
    for item in report.op:
        if len(item) >= 4:
            d = item[3]
            trace_name = item[0].split(';')[0]
            schema_op, basic_info, schema_str = resolve_op(trace_name)
            latency_us = d.get('latency', 0)
            ops.append({
                'trace_op_name': trace_name,
                'base_op_name': schema_op or 'unknown',
                'shape': d.get('shape'),
                'schema': schema_str if schema_str else None,
                'variables': {k: d.get(k) for k in ['M', 'N', 'K', 'B'] if d.get(k) is not None},
                'theory': {
                    'flops': d.get('flops'),
                    'io': d.get('io'),
                    'io_pattern': d.get('io_pattern'),
                    'latency_us': round(latency_us, 3) if latency_us else 0,
                    'latency_ms': round(latency_us / 1e3, 6) if latency_us else 0,
                },
                'module_path': d.get('module_path', ''),
            })

    # Extract modules from Report
    modules_raw = []
    for item in report.module:
        if len(item) >= 4:
            mname = item[0].replace('layer::', '').split(';')[0]
            modules_raw.append({
                'name': mname,
                'stage': item[3],
                'latency_us': item[1].get('latency', 0),
                'latency_ms': round(item[1].get('latency', 0) / 1e3, 6),
                'num_layers': item[1].get('num_layers', 1),
            })

    fn = runner.runtime.compute_full_network(runner.hw_object, run_config)
    return ops, modules_raw, fn


def build_module_entries(ops, modules_raw, fn, graph_dict=None):
    """Build module entries aligned with model_benchmark by_axis structure."""
    mm = fn.get('module_metrics', {})

    # model_benchmark aligned module metrics (per-layer, ms)
    module_entries = []
    mb_keys = [
        ('embedding_fwd', 'Embedding (fwd)'),
        ('embedding_bwd', 'Embedding (bwd)'),
        ('post_loss_fwd', 'Post-loss (fwd)'),
        ('post_loss_bwd', 'Post-loss (bwd)'),
        ('dense_attention_fwd', 'Dense Attention (fwd)'),
        ('dense_attention_bwd', 'Dense Attention (bwd)'),
        ('dense_mlp_fwd', 'Dense MLP (fwd)'),
        ('dense_mlp_bwd', 'Dense MLP (bwd)'),
        ('moe_attention_fwd', 'MoE Attention (fwd)'),
        ('moe_attention_bwd', 'MoE Attention (bwd)'),
        ('moe_experts_fwd', 'MoE Experts (fwd)'),
        ('moe_experts_bwd', 'MoE Experts (bwd)'),
        ('dispatch_fwd', 'Dispatch (fwd)'),
        ('dispatch_bwd', 'Dispatch (bwd)'),
        ('combine', 'Combine'),
    ]
    for key, label in mb_keys:
        val = mm.get(key, 0)
        if val > 0 or key in ('embedding_fwd', 'post_loss_fwd', 'moe_attention_fwd', 'moe_experts_fwd'):
            module_entries.append({
                'metric_key': key,
                'description': label,
                'latency_ms': round(val, 6),
            })

    # Build aligned module_list: only model_benchmark aligned modules, ops in order
    # Determine fwd/bwd from op name
    def is_bwd_op(name):
        return any(k in name for k in ['bwd', 'Backward', 'backward', '_backward'])

    # Map: metric_key → (module_names_in_path, stage)
    # Only include ops whose module_path contains one of the target module names
    aligned_modules = [
        ('embedding_fwd',   ['Embedding'],                    'fwd'),
        ('embedding_bwd',   ['Embedding'],                    'bwd'),
        ('post_loss_fwd',   ['ColumnParallelLinear', 'Loss'], 'fwd'),
        ('post_loss_bwd',   ['ColumnParallelLinear', 'Loss'], 'bwd'),
        ('moe_attention_fwd', ['Attention', 'DSv4Attention', 'Qwen35Attention', 'SelfAttention'], 'fwd'),
        ('moe_attention_bwd', ['Attention', 'DSv4Attention', 'Qwen35Attention', 'SelfAttention'], 'bwd'),
        ('moe_experts_fwd', ['MOE'],                          'fwd'),
        ('moe_experts_bwd', ['MOE'],                          'bwd'),
        ('dispatch_fwd',    ['MoEDispatch'],                  'fwd'),
        ('dispatch_bwd',    ['MoEDispatch'],                  'bwd'),
        ('combine',         ['MoECombine'],                   'both'),
    ]

    module_op_list = []
    for metric_key, target_names, stage in aligned_modules:
        # Filter ops: module_path has target as exact path component AND stage matches
        op_list = []
        for op in ops:
            path = op.get('module_path', '')
            path_parts = path.split(' > ') if path else []
            # Exact match against path components (not substring)
            if not any(p in target_names for p in path_parts):
                continue
            op_bwd = is_bwd_op(op['trace_op_name'])
            if stage == 'fwd' and op_bwd:
                continue
            if stage == 'bwd' and not op_bwd:
                continue
            op_list.append({
                'trace_op_name': op['trace_op_name'],
                'base_op_name': op['base_op_name'],
                'shape': op['shape'],
                'latency_ms': op['theory']['latency_ms'],
            })
        if op_list:
            latency = mm.get(metric_key, 0)
            module_op_list.append({
                'metric_key': metric_key,
                'latency_ms': round(latency, 6),
                'op_list': op_list,
            })

    return module_entries, module_op_list


def generate_model_desc(model_key, run_config_path, mb_data):
    """Generate description for one model."""
    print(f'\n=== {model_key} ===')

    # Load model config
    model_cfg_path = f'theory/core/collections/model/conf/{model_key}.yaml'
    if not os.path.exists(model_cfg_path):
        model_cfg_path = 'theory/core/collections/model/conf/models.yaml'
    with open(model_cfg_path) as f:
        all_cfg = yaml.safe_load(f)
    model_cfg = all_cfg.get(model_key, all_cfg)

    # Capture on H100
    ops, modules_raw, fn = capture_model(run_config_path, 'H100PCIE')

    # Load graph dict for module→op mapping
    graph_dict = ModuleGraphObject(None)('transformer', None)

    # Build module entries
    module_metrics, module_list = build_module_entries(ops, modules_raw, fn, graph_dict)

    # Model section (aligned with model_benchmark)
    model_section = {
        'name': model_cfg.get('name', model_key),
        'size': model_cfg.get('size'),
        'num_layers': model_cfg.get('num_layers'),
        'hidden_size': model_cfg.get('hidden_size'),
        'num_attention_heads': model_cfg.get('num_attention_heads'),
        'attention_type': model_cfg.get('attention_type'),
        'experimental_attention_variant': model_cfg.get('experimental_attention_variant'),
        'first_k_dense_replace': model_cfg.get('first_k_dense_replace', 0),
        'n_routed_experts': model_cfg.get('n_routed_experts'),
        'moe_router_topk': model_cfg.get('moe_router_topk'),
        'n_shared_experts': model_cfg.get('n_shared_experts'),
        'vocab_size': model_cfg.get('vocab_size'),
    }

    # Theory output (aligned with model_benchmark reference keys)
    theory_output = {
        'iteration-time': round(fn.get('iteration-time', 0), 6),
        'MFU%': round(fn.get('MFU%', 0), 2),
        'tflops_per_sec_per_device': round(fn.get('tflops_per_sec_per_device', 0), 2),
        'tokens_per_sec_per_device': round(fn.get('tokens_per_sec_per_device', 0), 2),
        'per_mb_ms': round(fn.get('per_mb_ms', 0), 6),
        'step_wall_ms': round(fn.get('step_wall_ms', 0), 6),
        'bubble': round(fn.get('bubble', 0), 6),
        'n_dense_layers': fn.get('n_dense_layers', 0),
        'n_moe_layers': fn.get('n_moe_layers', 0),
        'moe_overlap': fn.get('moe_overlap', False),
    }

    # Build op entries with module assignment
    # Deduplicate ops by (trace_op_name, shape)
    ops_by_key = {}
    for op in ops:
        key = (op['trace_op_name'], str(op.get('shape')))
        if key not in ops_by_key:
            ops_by_key[key] = op

    desc = {
        'model': model_section,
        'theory_output': theory_output,
        'modules': module_metrics,
        'module_list': module_list,
        'ops': list(ops_by_key.values()),
        'measured': {k: v for k, v in mb_data.items() if k != 'target_config' and k != 'model_config'},
    }

    return desc


def main():
    output_dir = 'theory/tests/model_module_op_desc'
    os.makedirs(output_dir, exist_ok=True)

    for model_key, run_config_path in MODELS:
        try:
            mb_data = load_mb_data(model_key)
            desc = generate_model_desc(model_key, run_config_path, mb_data)
            out_path = os.path.join(output_dir, f'{model_key}.yaml')
            with open(out_path, 'w') as f:
                yaml.dump(desc, f, default_flow_style=False, allow_unicode=True, sort_keys=False, width=120)
            print(f'  -> {out_path} ({len(desc["ops"])} ops, {len(desc["modules"])} module metrics, {len(desc["module_list"])} modules)')
        except Exception as e:
            import traceback
            print(f'  ERROR: {e}')
            traceback.print_exc()

    print(f'\nDone. Output in {output_dir}/')


if __name__ == '__main__':
    main()
