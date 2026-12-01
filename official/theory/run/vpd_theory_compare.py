#!/usr/bin/env python3
"""VPD theory vs measured 对比 (P1-3, te-gemm 校准经验复用).

输入: vpd_report.py --json 产物 (含 op_attribution.by_signature)
用法: PYTHONPATH=<code root> python3 run/vpd_theory_compare.py <report.json>
        [--hw GCU400] [--top 20] [--json out.json] [--min-count 3]

产出:
  - per-signature 对比表: measured_us (kernel_ns/count 实例均值) vs
    theory_us (op_theory_estimate 同一估算路径), rel_diff + 效率比
  - 效率曲线拟合点 (flops, theory_us, measured_us) — 供 te-gemm 校准 CLI
    (scripts/te_gemm_calibration.py) 消费
注意: measured 为 host 侧归因 kernel 时间; 模型标注行的 ApiTrace 签名可能
携带内部调用 (design §8), gcu:: 标注来源行置信度较低。
"""
import argparse
import importlib.util
import json
import statistics
import sys
import types


def _stub_optional_deps():
    """宿主机无 torch 时也可运行: backend 包 __init__ 引入 torch, stub 掉即可。"""
    for mod in ('torch',):
        if importlib.util.find_spec(mod) is None:
            sys.modules[mod] = types.ModuleType(mod)


def main():
    parser = argparse.ArgumentParser(description='VPD theory vs measured')
    parser.add_argument('report', help='vpd_report.py --json 产物路径')
    parser.add_argument('--hw', default='GCU400',
                        help='理论估算硬件 (device.yaml 键, default GCU400)')
    parser.add_argument('--top', type=int, default=20, help='输出条数')
    parser.add_argument('--min-count', type=int, default=3,
                        help='签名最小实例数 (过滤偶发 shape)')
    parser.add_argument('--json', default=None, help='完整结果 JSON 输出路径')
    ns = parser.parse_args()

    _stub_optional_deps()
    from theory.run.op_theory_estimate import estimate_one, normalize_shape

    with open(ns.report) as handle:
        report = json.load(handle)
    sigs = report.get('op_attribution', {}).get('by_signature', [])
    rows, errors = [], []
    for row in sigs:
        if row['count'] < ns.min_count or not row['sig_in']:
            continue
        sig_out = row['sig_out'] or row['sig_in'].split(', ')[0]
        line = f"%1% {row['op']}({row['sig_in']}) -> {sig_out}"
        try:
            shape, _outs = normalize_shape(line)
        except Exception as exc:  # noqa: BLE001 — 记录并跳过
            errors.append((row['op'], f'shape parse: {exc!r}'))
            continue
        est_rows, est_errors = estimate_one(row['op'], shape, [ns.hw],
                                            upper_bound=True)
        if not est_rows:
            errors.append((row['op'], est_errors[0][1] if est_errors else '?'))
            continue
        theory_us = est_rows[0]['theory_latency_us']
        if theory_us is None:
            errors.append((row['op'], 'no latency'))
            continue
        measured_us = row['kernel_ns'] / row['count'] / 1e3
        rows.append({
            'op': row['op'], 'count': row['count'],
            'sig_in': row['sig_in'][:100],
            'theory_us': round(theory_us, 3),
            'measured_us': round(measured_us, 3),
            'rel_diff': round((measured_us - theory_us) / measured_us, 4)
            if measured_us else None,
            'efficiency': round(theory_us / measured_us, 4)
            if measured_us else None,
            'flops': est_rows[0]['flops'],
            'kernel_ns_total': row['kernel_ns'],
        })
    rows.sort(key=lambda r: -r['kernel_ns_total'])

    print(f"{'op':<44} {'n':>5} {'theory_us':>10} {'meas_us':>9} "
          f"{'rel_diff':>9} {'eff':>6}")
    for r in rows[:ns.top]:
        print(f"{r['op'][:44]:<44} {r['count']:>5} {r['theory_us']:>10.1f} "
              f"{r['measured_us']:>9.1f} {r['rel_diff']:>9.1%} "
              f"{r['efficiency']:>6.1%}")
    effs = [r['efficiency'] for r in rows if r['efficiency']]
    if effs:
        print(f"\n[summary] {len(rows)} signatures compared, "
              f"efficiency p50={statistics.median(effs):.1%} "
              f"p90={sorted(effs)[int(len(effs) * 0.9)]:.1%} "
              f"(theory/measured, 越低=实测越慢于理论上界)")
    if errors:
        print(f"[skipped] {len(errors)}: "
              + '; '.join(f"{o}({e[:40]})" for o, e in errors[:5]))

    if ns.json:
        with open(ns.json, 'w') as handle:
            json.dump({'rows': rows, 'errors': errors,
                       'hw': ns.hw}, handle, ensure_ascii=False, indent=1)
        print(f"result -> {ns.json}")


if __name__ == '__main__':
    main()
