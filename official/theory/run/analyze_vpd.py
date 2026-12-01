#!/usr/bin/env python3
"""VPD gap/sync/memcpy 独立分析报告 (design §3/§4)。

用法: PYTHONPATH=<code root> python3 run/analyze_vpd.py <path.vpd> [--top 10] [--json out.json]

产出:
  - 每卡 (dev_view) busy/bubble + top gaps (含起始时间戳)
  - gaps × memcpy 重叠 = launch 间隙中被拷贝填充的部分 (dataloader_time 等价物)
  - sync 画像: 次数/总时长/p50/p95
  - op 级 bubble: top op 的 span vs 归因 kernel busy (异步执行可超出 op 区间)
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


def merge(intervals):
    """区间 union, 输入 [(start, end)] (无序), 输出排序合并后的区间列表。"""
    ints = sorted((s, e) for s, e in intervals if e > s)
    merged = []
    for s, e in ints:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def overlap_ns(a_list, b_list):
    """两组 (已合并) 区间的重叠总时长。"""
    total = 0
    i = j = 0
    while i < len(a_list) and j < len(b_list):
        s = max(a_list[i][0], b_list[j][0])
        e = min(a_list[i][1], b_list[j][1])
        if e > s:
            total += e - s
        if a_list[i][1] < b_list[j][1]:
            i += 1
        else:
            j += 1
    return total


def main():
    parser = argparse.ArgumentParser(description='VPD gap/sync/memcpy 分析')
    parser.add_argument('vpd', help='.vpd (topsprof sqlite) 文件路径')
    parser.add_argument('--top', type=int, default=10, help='每类 top 条数')
    parser.add_argument('--json', default=None, help='完整报告 JSON 输出路径')
    ns = parser.parse_args()

    _stub_optional_deps()
    from theory.core.loaders.profiler.vpd_loader import Loader
    from theory.core.backend.profile.profile_analyzer import NsysAnalyzer

    data = Loader().parse_vpd(ns.vpd)
    analyzer = NsysAnalyzer('vpd', None)
    analyzer.load_vpd(data)
    agg = getattr(analyzer, '_vpd_agg', {})

    kernels_by_dev = {}
    for k in data['kernels']:
        kernels_by_dev.setdefault(k.rank if k.rank is not None else k.deviceId,
                                  []).append(k)
    # memcpy / sync 行的 dev_view 是 host 侧视图 (非 1-24 设备通道) → 全局池
    mc_all = merge([(m.start, m.end) for m in data['memcpy_events']])
    sync_durations = sorted(s.duration for s in data['sync_events'])

    out = {'devices': {}}
    print(f"{'dev':>4} {'kernels':>8} {'busy%':>6} {'bubble_ms':>10} "
          f"{'gaps':>6} {'mc_ovlp_ms':>10}")
    for dev, ks in sorted(kernels_by_dev.items()):
        ints = merge([(k.start, k.end) for k in ks])
        busy = sum(e - s for s, e in ints)
        span = (ints[-1][1] - ints[0][0]) if ints else 0
        gaps = [(ints[i][1], ints[i + 1][0]) for i in range(len(ints) - 1)]
        bubble = sum(e - s for s, e in gaps)
        mc_overlap = overlap_ns(gaps, mc_all)
        row = {
            'kernel_count': len(ks), 'busy_ns': busy, 'span_ns': span,
            'bubble_ns': bubble, 'gap_count': len(gaps),
            'top_gaps': [{'start_ns': s, 'ns': e - s} for s, e in
                         sorted(gaps, key=lambda g: g[1] - g[0],
                                reverse=True)[:ns.top]],
            'memcpy_overlap_ns': mc_overlap,
            'memcpy_overlap_pct_of_bubble': (mc_overlap / bubble
                                             if bubble else 0.0)}
        out['devices'][dev] = row
        print(f"{dev:>4} {len(ks):>8} {busy / span:>6.1%} "
              f"{bubble / 1e6:>10.1f} {len(gaps):>6} "
              f"{mc_overlap / 1e6:>10.1f}")

    out['sync'] = {
        'count': len(sync_durations),
        'total_ms': sum(sync_durations) / 1e6,
        'p50_us': sync_durations[len(sync_durations) // 2] / 1e3
        if sync_durations else 0,
        'p95_us': sync_durations[int(len(sync_durations) * 0.95)] / 1e3
        if sync_durations else 0}
    top_syncs = sorted(data['sync_events'],
                       key=lambda s: -s.duration)[:ns.top]
    out['sync']['top'] = [{'name': s.name, 'start_ns': s.start,
                           'us': s.duration / 1e3} for s in top_syncs]
    print(f"\n[sync] n={out['sync']['count']} total={out['sync']['total_ms']:.1f}ms "
          f"p50={out['sync']['p50_us']:.1f}us p95={out['sync']['p95_us']:.1f}us")
    for s in top_syncs[:5]:
        print(f"  top: {s.name} {s.duration / 1e3:.1f}us @ {s.start}")

    ops_by_name = {}
    for o in data['ops']:
        ops_by_name.setdefault(o.name, []).append(o)
    out['op_bubble'] = []
    top_ops = sorted(agg.items(), key=lambda kv: -kv[1]['ns'])[:ns.top]
    print(f"\n{'op':<40} {'inst':>5} {'span_ms':>9} {'kern_ms':>9} "
          f"{'kern_dev_ms':>11} {'bubble_ms':>10} {'bubble%':>8}")
    for name, row in top_ops:
        op_span = merge([(o.start, o.end) for o in ops_by_name.get(name, [])])
        span_ns = sum(e - s for s, e in op_span)
        kern_ns = row['ns']
        # 8 卡 kernel 全归到单一 host op 流: 按设备分组取最大 busy (关键路径卡)
        by_rank = {}
        for s, e, r in row['intervals']:
            by_rank.setdefault(r, []).append((s, e))
        kern_dev_ns = max((sum(e - s for s, e in merge(v))
                           for v in by_rank.values()), default=0)
        bubble_ns = max(0, span_ns - kern_dev_ns)
        entry = {'op': name, 'instances': len(ops_by_name.get(name, [])),
                 'span_ns': span_ns, 'kernel_ns': kern_ns,
                 'kernel_dev_ns': kern_dev_ns,
                 'bubble_ns': bubble_ns,
                 'bubble_pct': bubble_ns / span_ns if span_ns else 0.0}
        out['op_bubble'].append(entry)
        print(f"{name[:40]:<40} {entry['instances']:>5} {span_ns / 1e6:>9.1f} "
              f"{kern_ns / 1e6:>9.1f} {kern_dev_ns / 1e6:>11.1f} "
              f"{bubble_ns / 1e6:>10.1f} {entry['bubble_pct']:>8.1%}")

    if ns.json:
        with open(ns.json, 'w') as handle:
            json.dump(out, handle, ensure_ascii=False, indent=1)
        print(f"\nreport -> {ns.json}")


if __name__ == '__main__':
    main()
