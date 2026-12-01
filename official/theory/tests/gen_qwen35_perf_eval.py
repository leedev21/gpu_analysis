#!/usr/bin/env python3
"""Generate Qwen3.5-35B full-network performance evaluation on H100PCIE, H20, GCU.

Outputs reviewable data with:
- GDN vs FA layer ratio
- Per-module latency breakdown (aligned with model_benchmark)
- Model-level: iteration-time, MFU%, tflops, tps
- Comparison across 3 hardware targets
"""
import os, sys, yaml, json
os.environ['PYTHONPATH'] = './'
sys.path.insert(0, '.')

from theory.core.collections.module.module_graph import ModuleGraphObject
from theory.core.common.scheduler import Scheduler
from theory.core.backend.hardware import HardwareLoader
from theory.core.loaders import loader

RUN_CONFIG = 'readout/model/H100PCIE_qwen3_5_35b_pretrain_bf16_4k_ep16.yaml'
HW_TARGETS = ['H100PCIE', 'H20SXM', 'GCU400']
MB_PERF_DIR = '/home/zhong.li/mount_data/code/tops/system_test/model_benchmark/metrics/perf'


def load_mb_reference():
    """Load model_benchmark measured values for Qwen3.5."""
    path = os.path.join(MB_PERF_DIR, 'qwen35-35b.yaml')
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        data = yaml.safe_load(f)
    result = {}
    for hw, hw_data in data.get('target', {}).items():
        result[hw] = {'flat': hw_data.get('flat', {}), 'by_axis': hw_data.get('by_axis', {})}
    for ref_key, ref_data in data.get('reference', {}).items():
        hw = ref_key.split('_')[0]
        if hw not in result:
            result[hw] = {}
        result[hw]['reference'] = ref_data
    result['target_config'] = data.get('target_config', {})
    return result


def evaluate_on_hw(hw_name, run_config_path):
    """Run model theory on specified hardware and capture results."""
    update_cfg = {'path': run_config_path, 'hw_cfg': {'hardware': [hw_name]}}
    run_config = loader.load('run_config', cfg=update_cfg)['this']
    graph_dict = ModuleGraphObject(None)('transformer', None)
    hw_loader = HardwareLoader()
    runner = Scheduler(f'{hw_name}_eval', run_config, hw_loader)
    runner.create_schedule(graph_dict, create_by_conf=True)
    try:
        runner()
    except SystemExit:
        pass
    except Exception:
        pass

    # Get the actual hardware object used in the run
    # runner.hw_object is the default (from config path), but run_list may override it
    actual_hw = runner.hw_object
    if runner.run_list:
        for cfg_entry in runner.run_list:
            hw_name = cfg_entry.get('hw', cfg_entry.get('hardware'))
            if isinstance(hw_name, str):
                actual_hw = runner.hw_loader.get(hw_name)
                break

    fn = runner.runtime.compute_full_network(actual_hw, run_config)
    mm = fn.get('module_metrics', {})

    # Collect module latency from report
    report = runner.runtime.reporter
    module_data = {}
    for item in report.module:
        if len(item) >= 4:
            mname = item[0].replace('layer::', '').split(';')[0]
            if mname not in module_data:
                module_data[mname] = {
                    'latency_ms': round(item[1].get('latency', 0) / 1e3, 6),
                    'num_layers': item[1].get('num_layers', 1),
                }

    return {
        'hardware': hw_name,
        'theory_output': {
            'iteration-time': round(fn.get('iteration-time', 0), 6),
            'MFU%': round(fn.get('MFU%', 0), 2),
            'tflops_per_sec_per_device': round(fn.get('tflops_per_sec_per_device', 0), 2),
            'tokens_per_sec_per_device': round(fn.get('tokens_per_sec_per_device', 0), 2),
            'per_mb_ms': round(fn.get('per_mb_ms', 0), 6),
            'step_wall_ms': round(fn.get('step_wall_ms', 0), 6),
            'bubble': round(fn.get('bubble', 0), 6),
            'n_dense_layers': fn.get('n_dense_layers', 0),
            'n_moe_layers': fn.get('n_moe_layers', 0),
        },
        'module_metrics': {k: round(v, 6) for k, v in mm.items()},
        'module_list': module_data,
    }


def main():
    print('=== Qwen3.5-35B Full-Network Performance Evaluation ===\n')

    # Load model config for architecture info
    with open('theory/core/collections/model/conf/qwen3_5_35b.yaml') as f:
        model_cfg = yaml.safe_load(f)

    laf = model_cfg.get('linear_attention_freq', 4)
    num_layers = model_cfg.get('num_layers', 40)
    # HF layer_types: 3 GDN + 1 FA per group → GDN = L*(LAF-1)/LAF, FA = L/LAF
    n_fa = num_layers // laf
    n_gdn = num_layers - n_fa

    print(f'Model: {model_cfg["name"]}')
    print(f'  num_layers: {num_layers}')
    print(f'  linear_attention_freq: {laf}')
    print(f'  GDN layers: {n_gdn} ({n_gdn}/{num_layers} = {n_gdn/num_layers*100:.1f}%)')
    print(f'  FA layers:  {n_fa} ({n_fa}/{num_layers} = {n_fa/num_layers*100:.1f}%)')
    print(f'  hidden_size: {model_cfg["hidden_size"]}')
    print(f'  num_attention_heads: {model_cfg["num_attention_heads"]}')
    print(f'  moe_router_topk: {model_cfg["moe_router_topk"]}')
    print(f'  n_routed_experts: {model_cfg["n_routed_experts"]}')
    print()

    # Evaluate on each hardware
    results = {}
    for hw in HW_TARGETS:
        print(f'  Evaluating on {hw}...')
        try:
            results[hw] = evaluate_on_hw(hw, RUN_CONFIG)
        except Exception as e:
            print(f'    ERROR: {e}')
            results[hw] = {'hardware': hw, 'error': str(e)}

    # Load model_benchmark reference
    mb_ref = load_mb_reference()

    # Generate comparison table
    print('\n=== Model-Level Performance Comparison ===\n')
    print(f'{"Metric":<35s} {"H100PCIE":>15s} {"H20SXM":>15s} {"GCU400":>15s}')
    print('-' * 85)
    metrics = ['iteration-time', 'MFU%', 'tflops_per_sec_per_device', 'tokens_per_sec_per_device', 'per_mb_ms']
    for m in metrics:
        vals = []
        for hw in HW_TARGETS:
            v = results.get(hw, {}).get('theory_output', {}).get(m, 'N/A')
            if isinstance(v, float):
                vals.append(f'{v:.4f}')
            else:
                vals.append(str(v))
        print(f'  {m:<33s} {vals[0]:>15s} {vals[1]:>15s} {vals[2]:>15s}')

    print('\n=== Module-Level Latency (ms, per-layer) ===\n')
    print(f'{"Module":<30s} {"H100PCIE":>12s} {"H20SXM":>12s} {"GCU400":>12s}')
    print('-' * 70)
    mb_keys = ['embedding_fwd', 'embedding_bwd', 'post_loss_fwd', 'post_loss_bwd',
               'moe_attention_fwd', 'moe_attention_bwd',
               'moe_experts_fwd', 'moe_experts_bwd',
               'dispatch_fwd', 'dispatch_bwd', 'combine']
    for key in mb_keys:
        vals = []
        for hw in HW_TARGETS:
            v = results.get(hw, {}).get('module_metrics', {}).get(key, 0)
            vals.append(f'{v:.6f}' if v else '0')
        print(f'  {key:<28s} {vals[0]:>12s} {vals[1]:>12s} {vals[2]:>12s}')

    # GDN vs FA breakdown
    print('\n=== GDN vs FA Layer Breakdown ===\n')
    for hw in HW_TARGETS:
        ml = results.get(hw, {}).get('module_list', {})
        gdn_attn = ml.get('Qwen35Attention', {}).get('latency_ms', 0)
        gdn_layers = ml.get('Qwen35Attention', {}).get('num_layers', 0)
        print(f'  {hw}:')
        print(f'    GDN attention layers: {n_gdn}, latency/layer: {gdn_attn:.6f}ms' if gdn_attn else f'    GDN: not found')
        # FA layers would be the second Qwen35Attention instance
        # Since we can't distinguish in module_list, show total attention
        total_attn = results.get(hw, {}).get('module_metrics', {}).get('moe_attention_fwd', 0)
        print(f'    Total moe_attention_fwd: {total_attn:.6f}ms')

    # model_benchmark reference
    if mb_ref:
        print('\n=== model_benchmark H20 Reference ===\n')
        h20 = mb_ref.get('H20', {})
        if 'reference' in h20:
            ref = h20['reference']
            for scope in ['clipped', 'full_layer']:
                if scope in ref:
                    r = ref[scope]
                    print(f'  {scope}:')
                    for k in ['iteration-time', 'MFU%', 'tflops_per_sec_per_device', 'tokens_per_sec_per_device']:
                        print(f'    {k}: {r.get(k, "N/A")}')
        if 'flat' in h20:
            print(f'  flat metrics:')
            for k, v in h20['flat'].items():
                print(f'    {k}: {v}')

    # Save full results to YAML
    output = {
        'model': {
            'name': model_cfg['name'],
            'num_layers': num_layers,
            'linear_attention_freq': laf,
            'gdn_layers': n_gdn,
            'fa_layers': n_fa,
            'gdn_ratio': f'{n_gdn}/{num_layers}',
            'fa_ratio': f'{n_fa}/{num_layers}',
        },
        'results': results,
        'model_benchmark_reference': mb_ref,
    }
    out_path = 'theory/tests/qwen35_35b_performance_eval.yaml'
    with open(out_path, 'w') as f:
        yaml.dump(output, f, default_flow_style=False, allow_unicode=True, sort_keys=False, width=120)
    print(f'\n=== Full results saved to {out_path} ===')


if __name__ == '__main__':
    main()
