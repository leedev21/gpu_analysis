#!/usr/bin/env python3
"""Nsys sqlite profile report — GPU nsys 解析报告 CLI (对齐链 nsys 入口)。

用法: PYTHONPATH=<code root> python3 run/nsys_report.py <path.sqlite>
        [--top 15] [--module-prefix vllm::] [--json out.json]

复用 VPD 全引擎 (nsys_sqlite_loader 同一归一契约):
  - step 边界: detect_steps (标记自动选择; vLLM 捕获实测 ~66-70 forward)
  - kernel 归因: attribute_kernels 线程作用域 (lane = globalTid)
  - module 表: op 层中 module-prefix 命中的区间 (inclusive kernel ns,
    vllm::mhc_pre ↔ HyperConnection, deepseek_v4_attention ↔ MLA,
    sparse_attn_indexer ↔ DSA 等, 与 trace 词表同构)
"""
import argparse
import importlib.util
import json
import sys
import types


def _stub_optional_deps():
    for mod in ('torch',):
        if importlib.util.find_spec(mod) is None:
            sys.modules[mod] = types.ModuleType(mod)


def main():
    parser = argparse.ArgumentParser(description='GPU nsys sqlite report')
    parser.add_argument('nsys', help='nsys export sqlite 路径')
    parser.add_argument('--top', type=int, default=15, help='by_op 输出条数')
    parser.add_argument('--module-prefix', default='vllm::',
                        help='module 区间名前缀 (default vllm::)')
    parser.add_argument('--json', default=None, help='完整报告 JSON 输出路径')
    ns = parser.parse_args()

    _stub_optional_deps()
    from theory.core.loaders.profiler.nsys_sqlite_loader import Loader
    from theory.core.backend.profile.profile_analyzer import NsysAnalyzer

    data = Loader().parse_nsys(ns.nsys)
    print(f"kernels={len(data['kernels'])} ops={len(data['ops'])} "
          f"sync={len(data['sync_events'])} memcpy={len(data['memcpy_events'])}")

    analyzer = NsysAnalyzer('nsys', None)
    report = analyzer.load_vpd(data)

    for dev, stats in sorted(report.items(), key=lambda kv: str(kv[0])):
        if dev in ('op_attribution', 'multi_device', 'steps', 'phases',
                   'hierarchy'):
            continue
        print(f"[device {dev}] busy={stats['busy_ratio']:.1%} "
              f"span={stats['span_ns'] / 1e9:.2f}s kernels={stats['op_count']} "
              f"lag_med={stats['launch_lag_us_median']}us")

    st = report.get('steps')
    if st:
        extra = (f" +{len(st['markers']) - 3}" if len(st['markers']) > 3
                 else '')
        print(f"[steps] {st['count']} steps, period p50="
              f"{st['period_ms_median']:.1f}ms min={st['period_ms_min']:.1f} "
              f"max={st['period_ms_max']:.1f} | markers: "
              f"{', '.join(st['markers'][:3])}{extra}")

    attr = report.get('op_attribution', {})
    print(f"[op attribution] {attr.get('kernels_attributed', 0)}/"
          f"{attr.get('kernels_total', 0)} kernels "
          f"(launch_api={attr.get('kernels_with_launch_api', 0)})")

    # module 表: module-prefix 区间的 inclusive kernel ns
    by_op = attr.get('by_op', [])
    mods = [r for r in by_op if r['op'].startswith(ns.module_prefix)]
    total_ns = sum(r['kernel_ns_inclusive'] for r in mods)
    print(f"[modules] prefix '{ns.module_prefix}': {len(mods)} modules, "
          f"inclusive kernel {total_ns / 1e6:.1f}ms")
    for r in mods:
        print(f"  {r['kernel_ns_inclusive'] / 1e6:9.1f}ms incl  "
              f"self={r['kernel_ns'] / 1e6:8.1f}ms n={r['kernel_count']:6d}  "
              f"{r['op'][:52]}")

    for r in by_op[:ns.top]:
        print(f"  {r['kernel_ns'] / 1e6:9.1f}ms n={r['kernel_count']:6d} "
              f"incl={r['kernel_ns_inclusive'] / 1e6:9.1f}ms  {r['op'][:52]}")

    if ns.json:
        slim = {k: v for k, v in report.items() if k != 'hierarchy'}
        with open(ns.json, 'w') as handle:
            json.dump(slim, handle, ensure_ascii=False, indent=1)
        print(f"report -> {ns.json}")


if __name__ == '__main__':
    main()
