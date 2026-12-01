#!/usr/bin/env python3
"""VPD (topsprof sqlite) profile report — GCU 解析报告 CLI.

用法: PYTHONPATH=<code root> python3 run/vpd_report.py <path.vpd> [--top N] [--json out.json]

产出 (对齐 readout/theory/vpd_parsing_design.md §7):
  - 每卡 (dev_view) kernel busy/gaps/launch-lag/sync/memcpy 统计
  - op→kernel 归因: per-op kernel 数/时长 (self) + 含嵌套区间 (inclusive) + shape 签名
  - 多卡通信等待 (eccl/allreduce/... kernel 时间轴对齐)
"""
import argparse
import importlib.util
import json
import sys
import types


def _stub_optional_deps():
    """宿主机无 torch 时也可解析 VPD: loaders 包 __init__ 引入 torch, stub 掉即可。"""
    for mod in ('torch',):
        if importlib.util.find_spec(mod) is None:
            sys.modules[mod] = types.ModuleType(mod)


def _load_trace_keys():
    """trace yaml 全量 op 名集合 (覆盖检查用, 轻量 yaml 直读)。"""
    import glob
    import os
    import yaml
    keys = set()
    conf = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'core/collections/op/conf/trace')
    for path in glob.glob(os.path.join(conf, '*.yaml')):
        try:
            with open(path) as handle:
                data = yaml.safe_load(handle) or {}
            keys.update(data.keys())
        except (OSError, yaml.YAMLError):
            continue
    return keys


def _emit_opsig(report, trace_keys, path):
    """by_signature → torchtrace 格式签名行 + 映射覆盖率。"""
    from theory.core.loaders.profiler.vpd_loader import triton_candidates
    lines, stats, hit_ns, miss = [], [], 0.0, set()
    for row in report.get('op_attribution', {}).get('by_signature', []):
        name = row['op']
        if name.startswith('triton kernel:'):
            cands = triton_candidates(name.split(':', 1)[1])
            resolved = next((c for c in cands if c in trace_keys), cands[0])
        else:
            resolved = name
        sig_in, sig_out = row['sig_in'], row['sig_out']
        if not sig_out and sig_in:
            sig_out = sig_in.split(', ')[0]   # in-place: output aliases input 0
        if not sig_in:
            continue
        lines.append(f"%{len(lines) + 1}% {resolved}({sig_in}) -> {sig_out}")
        stats.append({'line': len(lines), 'op': resolved, 'count': row['count'],
                      'kernel_ns': row['kernel_ns']})
        if resolved in trace_keys:
            hit_ns += row['kernel_ns']
        else:
            miss.add(resolved)
    with open(path, 'w') as handle:
        handle.write('\n'.join(lines) + '\n')
    with open(path + '.stats.json', 'w') as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=1)
    total_ns = sum(s['kernel_ns'] for s in stats)
    print(f"[opsig] {len(lines)} signature lines -> {path} (+ .stats.json)")
    print(f"[opsig] mapping coverage: {hit_ns / total_ns:.1%} of attributed kernel ns")
    if miss:
        print(f"[opsig] unmapped ops ({len(miss)}): "
              + ', '.join(sorted(miss)[:12]) + (' ...' if len(miss) > 12 else ''))
    return lines


def main():
    parser = argparse.ArgumentParser(
        description='GCU topsprof VPD profile report')
    parser.add_argument('vpd', help='.vpd (topsprof sqlite) 文件路径')
    parser.add_argument('--top', type=int, default=20,
                        help='by_op 输出条数 (default 20)')
    parser.add_argument('--json', default=None,
                        help='完整报告 JSON 输出路径')
    parser.add_argument('--opsig', default=None,
                        help='torchtrace 格式 op 签名行输出路径 (理论比对管线输入)')
    parser.add_argument('--align-export', default=None,
                        help='双源对齐导出: 每 step 的 tname op 序列 + per-实例 kernel ns')
    ns = parser.parse_args()

    _stub_optional_deps()
    from theory.core.loaders.profiler.vpd_loader import Loader
    from theory.core.backend.profile.profile_analyzer import NsysAnalyzer

    data = Loader().parse_vpd(ns.vpd)
    print(f"kernels={len(data['kernels'])} ops={len(data['ops'])} "
          f"sync={len(data['sync_events'])} memcpy={len(data['memcpy_events'])}")

    analyzer = NsysAnalyzer('vpd', None)
    report = analyzer.load_vpd(data)

    for dev, stats in sorted(report.items(), key=lambda kv: str(kv[0])):
        if dev in ('op_attribution', 'multi_device', 'steps', 'phases',
                   'hierarchy'):
            continue
        print(f"[device {dev}] busy={stats['busy_ratio']:.1%} "
              f"span={stats['span_ns'] / 1e9:.2f}s kernels={stats['op_count']} "
              f"lag_med={stats['launch_lag_us_median']}us "
              f"sync={stats['sync_total_us']:.0f}us")
    if 'multi_device' in report:
        md = report['multi_device']
        print(f"[multi-device] devices={md['devices']} "
              f"comm_kernels={md['comm_kernel_count']} "
              f"comm_wait_us={md['comm_wait_us']}")

    attr = report.get('op_attribution', {})
    print(f"[op attribution] {attr.get('kernels_attributed', 0)}/"
          f"{attr.get('kernels_total', 0)} kernels "
          f"(launch_api={attr.get('kernels_with_launch_api', 0)})")
    for row in attr.get('by_op', [])[:ns.top]:
        print(f"  {row['kernel_ns'] / 1e6:10.1f}ms n={row['kernel_count']:6d} "
              f"incl={row['kernel_ns_inclusive'] / 1e6:10.1f}ms  {row['op']}")

    st = report.get('steps')
    if st:
        extra = (f" +{len(st['markers']) - 3}" if len(st['markers']) > 3
                 else '')
        print(f"[steps] {st['count']} steps, period p50="
              f"{st['period_ms_median']:.1f}ms min={st['period_ms_min']:.1f} "
              f"max={st['period_ms_max']:.1f} | markers: "
              f"{', '.join(st['markers'][:3])}{extra} | pre_gap p50="
              f"{st['pre_gap_ms_median']:.1f}ms")
        if st['anomalies'] or st['optim_steps']:
            print(f"[steps] anomalies: {st['anomalies']} "
                  f"optim_steps: {st['optim_steps']}")

    ph = report.get('phases')
    if ph:
        s = ph['summary']
        print(f"[phases] fwd p50={s['fwd_ms_median']:.1f}ms "
              f"bwd p50={s['bwd_ms_median']:.1f}ms "
              f"opt p50={s['opt_ms_median'] or 0:.1f}ms | kernel: "
              f"fwd {s['fwd_kernel_ms_median']:.1f}ms "
              f"bwd {s['bwd_kernel_ms_median']:.1f}ms "
              f"opt {s['opt_kernel_ms_median'] or 0:.1f}ms")

    hier = report.get('hierarchy')
    if hier:
        mods = {}
        for st in hier['steps']:
            for lay in st['layers']:
                for m in lay['modules']:
                    mods[(m['module'], m['direction'])] = \
                        mods.get((m['module'], m['direction']), 0) + m['count']
        mod_s = ', '.join(f"{m}:{d}x{n}" for (m, d), n in
                          sorted(mods.items(), key=lambda kv: -kv[1])[:6])
        print(f"[hierarchy] {len(hier['steps'])} steps × "
              f"{hier['layers_per_step']:.0f} layers/step | {mod_s}")

    if ns.json:
        with open(ns.json, 'w') as handle:
            json.dump(report, handle, ensure_ascii=False, indent=1)
        print(f"report -> {ns.json}")

    if ns.opsig:
        _emit_opsig(report, _load_trace_keys(), ns.opsig)

    if ns.align_export:
        steps = getattr(analyzer, '_vpd_steps', None)
        payload = {'steps': []}
        if steps:
            for k, group in enumerate(steps.group):
                ops = [{'n': (getattr(o, 'tname', None) or o.name),
                        'kns': getattr(o, 'kns', 0)}
                       for o in group]
                payload['steps'].append({'step': k, 'ops': ops})
        with open(ns.align_export, 'w') as handle:
            json.dump(payload, handle, ensure_ascii=False)
        total = sum(len(s['ops']) for s in payload['steps'])
        kns = sum(o['kns'] for s in payload['steps'] for o in s['ops'])
        print(f"[align-export] {len(payload['steps'])} steps, {total} ops, "
              f"kernel {kns / 1e6:.1f}ms -> {ns.align_export}")


if __name__ == '__main__':
    main()
