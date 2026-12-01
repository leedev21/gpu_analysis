#!/usr/bin/env python3
"""CLI: 获取算子语义信息 (function 描述 + flops 分类 + io 说明)。

用法: theory op-info --op triton::prepare_wy_repr_bwd_kernel
"""
import click
import yaml
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_basic_ops():
    basic_ops = {}
    basic_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             'core/collections/op/conf/basic')
    for yaml_file in sorted(glob.glob(os.path.join(basic_dir, "*.yaml"))):
        with open(yaml_file) as f:
            ops = yaml.safe_load(f) or {}
        for name, d in ops.items():
            if isinstance(d, dict):
                d['_source_file'] = os.path.basename(yaml_file)
                basic_ops[name] = d
    return basic_ops


def load_trace_mapping():
    mapping = {}
    trace_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             'core/collections/op/conf/trace')
    for yaml_file in sorted(glob.glob(os.path.join(trace_dir, "*.yaml"))):
        with open(yaml_file) as f:
            ops = yaml.safe_load(f) or {}
        for name, d in ops.items():
            if isinstance(d, dict) and d.get('basic'):
                mapping[name] = d['basic']
    return mapping


@click.command()
@click.option('--op', required=True, help='trace op 名 (如 triton::prepare_wy_repr_bwd_kernel)')
@click.option('--json', 'as_json', is_flag=True, help='JSON 输出')
def op_info(op, as_json):
    """获取算子的语义描述、flops 分类、io 说明。"""
    basic_ops = load_basic_ops()
    trace_map = load_trace_mapping()

    basic_name = trace_map.get(op, op)
    basic = basic_ops.get(basic_name)
    if not basic:
        click.echo(f"未找到: {op} (basic: {basic_name})", err=True)
        sys.exit(1)

    info = {
        'trace_op': op,
        'basic_op': basic_name,
        'function': (basic.get('function') or '').strip(),
        'schema': basic.get('schema', []),
        'flops': basic.get('flops'),
        'io': basic.get('io'),
        'type': basic.get('type', ''),
        'source': basic.get('_source_file', ''),
    }
    # flops 分类解释
    if isinstance(info['flops'], dict):
        info['flops_breakdown'] = {
            '2D': f"矩阵运算: {info['flops'].get('2D', 0)} FLOPs/element",
            '1D': f"逐元素运算: {info['flops'].get('1D', 0)} FLOPs/element",
            'SFU': f"特殊函数: {info['flops'].get('SFU', 0)} ops/element",
        }
    elif isinstance(info['flops'], (int, float)):
        info['flops_breakdown'] = {'total': f"{info['flops']} FLOPs/element"}
    info['io_explanation'] = f"io coefficient = {info['io']} (读+写总字节数/element)"

    if as_json:
        import json
        click.echo(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        click.echo(f"=== {op} → {basic_name} ===")
        click.echo(f"类型: {info['type']}")
        if info['function']:
            click.echo(f"\n计算过程:\n  {info['function']}")
        if info['schema']:
            click.echo(f"\nSchema:")
            for s in info['schema']:
                click.echo(f"  {s}")
        if info['flops_breakdown']:
            click.echo(f"\nFlops 分类:")
            for k, v in info['flops_breakdown'].items():
                click.echo(f"  {k}: {v}")
        click.echo(f"\nIO: {info['io_explanation']}")


if __name__ == '__main__':
    op_info()
