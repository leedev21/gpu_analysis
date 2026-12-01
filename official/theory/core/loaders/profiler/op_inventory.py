"""Per-phase torch-level op inventory (name + shape) — W4 共用件。

推理与 training torchtrace 同构的 op 清单: 按 (op, sig) 聚合 count /
cpu_us / kernel_us, 双窗 (=相边界) 或显式 window 切相; decode 相按
steps 归一 per-step。GPU/GCU 双形态:
  chrome (GPU): cpu_op 行 (name + args['Input Dims']/['Input type'] →
      torchtrace 风格 sig), kernel 经 External id → cuda_runtime
      correlation 桥 join (与 segments.segment_totals 同链);
  VPD (GCU): ops 已由 vpd_loader 归一 (tname = topsaten→aten 等) 且
      ApiTrace 携带 sig_in; kernel 经 attribute_kernels 线程栈归因
      (launch tid), 聚合键 = (tname, sig_in)。

W4-r2 (用户裁决 2026-10-22 — 对齐 training per_op 执行流, 复用训练资产
勿另造): 行结构对齐训练五段链 (mmr_rebuild MODULE_RULES → mmr_order
排序权威):
  module      = SegmentVocab.segment_of (profile_mapping.yaml segments
               段 = 推理版 module 词表, GDN/KV-cache 等推理特有已补);
  first_ts    = 行首现时间 (timeline 执行流序原始锚);
  exec_seq    = (module_rank, first_ts) 排序后的执行序号 — 排序权威
               复刻 mmr_order.apply_order 语义 (module 序 + 组内时序,
               trace_seq 单一刻度), 不按 kernel_us 降序 (乱序缺陷修)。

(bs, seq_len) 参数化 = 调用侧锚点 schema: inventory 点顶层携带
{engine, device, phase, bs, seq_len, steps, eager}, ops[] 为构成 —
本模块保持纯函数, 相边界与步数由调用者给出 (chrome 双窗约定
win0=prefill/win1=decode 由 factory 件① meta 绑定)。
"""
import re
from collections import defaultdict

from theory.core.loaders.profiler.segments import SegmentVocab
from theory.core.loaders.profiler.torch_loader import (
    INFERENCE_DECODE_MARKERS, _cluster_ts)

_VALID_KERNEL_CATS = {"kernel", "Kernel", "gpu_op"}

# attn 二级细分 (训练 MODULE_RULES 的 GDN/FA 拆分推理版 —
# 'self_attention_GatedDeltaNet'→GDN / 'core_attention'→FA 同原则,
# 推理按 engine op 名分类)
_GDN_PAT = re.compile(
    r"gdn|mamba|gated_delta|causal_conv1d|fla_|fused_recurrent|"
    r"chunk_delta|delta_rule", re.I)
_PFA_PAT = re.compile(
    r"unified_attention|fa3|flash_attn|_fa_C|paged_attn|core_attention",
    re.I)


def attn_sub(op_name):
    """attn module 二级细分: gdn / pfa / '' (未命中)。"""
    if _GDN_PAT.search(op_name or ""):
        return "gdn"
    if _PFA_PAT.search(op_name or ""):
        return "pfa"
    return ""

# 推理 module 序 (mmr_order.MODULE_ORDER 的推理版 — 按 decoder 执行流):
# embedding → attn (pfa/gdn) → norm_rope → dense (qkv/o 投影+lm_head) →
# moe (router/permute/experts/sum) → comm → sampling → other。
# 与训练同原则: 模块序优先, 组内 first_ts (timeline 首现) 定执行序。
INFERENCE_MODULE_ORDER = [
    "embedding", "attn", "norm_rope", "dense_gemm", "moe",
    "comm", "samp", "other",
]
_MODULE_RANK = {m: i for i, m in enumerate(INFERENCE_MODULE_ORDER)}


def apply_exec_order(rows):
    """mmr_order.apply_order 推理版: (module_rank, first_ts) 稳定排序。

    返回新列表 (不动输入); exec_seq = 1..n (组内位置序号, 单一刻度,
    对齐训练 trace_seq 语义 — 原始 first_ts 保留供分析)。
    """
    ordered = sorted(
        rows,
        key=lambda r: (_MODULE_RANK.get(r.get("module"), len(_MODULE_RANK)),
                       r.get("first_ts") or 0))
    seq = defaultdict(int)
    for r in ordered:
        seq[r.get("module")] += 1
        r["exec_seq"] = seq[r["module"]]
    return ordered


def chrome_timeline(events, top=1200, vocab=None, block=None):
    """chrome-tracing 时间线载荷 (W4-r7/r8: stream 泳道 + 层去重)。

    block=None: 全窗; block="step": 单步代表块; block="layer": 层代表
    块 — 步内 (可检测时) 切层, 仅展示第 2 层 (完整代表层), 变体折叠
    (variants: [{label, n}] — GDN×30 + PFA×10 类), n_layers/layer_us
    入 meta; prefill 无步结构时直接在窗内切层。
    泳道 = kernel stream: 计算事件 (cpu_op join kernel) → s·N;
    comm kernel 同 stream 同泳道 (条形红色 module 区分); 纯 host op →
    host。条形按 module 着色 (结构可读性)。
    """
    vocab = vocab or SegmentVocab.load()
    step_meta = None
    if block == "step":
        bounds = step_boundaries(events)
        if bounds and len(bounds) >= 3:
            lo, hi = bounds[1], bounds[2]
            events = [e for e in events
                      if lo <= (e.get("ts") or 0) < hi]
            step_meta = {"n_steps": len(bounds), "step_us": hi - lo}
            block_meta = {"type": "decode-step",
                          "block_us": hi - lo,
                          "n_blocks": len(bounds)}
        else:
            block_meta = {"type": "window", "block_us": None,
                          "n_blocks": 1}
    elif block == "layer":
        # 层代表块: step-first (步窗内均匀锚, q8b) → 全窗 burst 锚
        # (q36 host run-ahead, step_boundaries 会抓后台假周期故仅作
        # 候选窗且须层检测通过才采信)
        det = None
        sb = step_boundaries(events)
        if sb and len(sb) >= 3:
            inner = detect_layer_bounds(events, sb[1], sb[2])
            if inner and len(inner[0]) >= 6:
                det = (inner[0], len(sb))       # 步计数 = 步边界数
        if det is None:
            det = detect_layer_bounds(events, float("-inf"),
                                      float("inf"))
        if det:
            lbounds, _ = det
            ded = layer_dedupe(events, float("-inf"), float("inf"))
        else:
            ded = None
        if ded and det and len(lbounds) >= 4:
            # 代表层 = 第 2 层窗 (首层可能残缺)
            if len(lbounds) >= 3:
                llo, lhi = lbounds[1], lbounds[2]
            else:
                llo, lhi = lbounds[0], lbounds[-1]
            events = [e for e in events
                      if llo <= (e.get("ts") or 0) < lhi]
            block_meta = {"type": "layer",
                          "block_us": lhi - llo,
                          "n_layers": ded["n_layers"],
                          "variants": ded["variants"],
                          "layer_us_med": ded["layer_us_med"],
                          "n_blocks": ded.get("n_steps", 1)}
        else:
            block_meta = {"type": "window", "block_us": None,
                          "n_blocks": 1}
    else:
        block_meta = {"type": "window", "block_us": None, "n_blocks": 1}
    ext2op = {}
    for ev in events:
        if ev.get("cat") == "cpu_op" and ev.get("ph") == "X":
            ext = (ev.get("args") or {}).get("External id")
            if ext is None:
                continue
            prev = ext2op.get(ext)
            if prev is None or ev.get("ts", 0) >= prev.get("ts", 0):
                ext2op[ext] = ev
    kernel_by_eid = {}
    stream_by_eid = {}
    corr2ext = {}
    for ev in events:
        if ev.get("cat") == "cuda_runtime":
            a = ev.get("args") or {}
            c, x = a.get("correlation"), a.get("External id")
            if c is not None and x is not None:
                corr2ext[c] = x
    comm_kernels = []
    for ev in events:
        if ev.get("ph") != "X" or ev.get("cat") not in _VALID_KERNEL_CATS:
            continue
        dur = ev.get("dur", 0) or 0
        if not dur:
            continue
        a = ev.get("args") or {}
        kname = ev.get("name", "")
        stream = a.get("stream")
        if vocab.segment_of("", kname) == "comm":
            # 同 stream 同泳道 (W4-r7 实证: 本采集 compute+comm 同在
            # s23 — 无独立通信流, comm 与计算串行; 条形红色 module 区分)
            comm_kernels.append({
                "op": kname, "sig": "", "module": "comm",
                "lane": f"s{stream}" if stream is not None else "host",
                "ts": ev.get("ts", 0), "dur": dur, "kus": dur})
            continue
        eid = a.get("External id")
        if eid is None:
            c = a.get("correlation")
            eid = corr2ext.get(c) if c is not None else None
        if eid is not None:
            kernel_by_eid[eid] = kernel_by_eid.get(eid, 0.0) + dur
            if stream is not None and eid not in stream_by_eid:
                stream_by_eid[eid] = stream
    evs = []
    for ev in ext2op.values():
        args = ev.get("args") or {}
        name = ev.get("name", "")
        eid = args.get("External id")
        module = vocab.segment_of(name, "")
        if module == "comm":
            continue                      # comm 走 kernel stream 泳道
        stream = stream_by_eid.get(eid)
        evs.append({"op": name,
                    "sig": _sig_from_args(args),
                    "module": module,
                    "lane": f"s{stream}" if stream is not None else "host",
                    "ts": ev.get("ts", 0),
                    "dur": ev.get("dur", 0) or 0,
                    "kus": round(kernel_by_eid.get(eid, 0.0), 1)})
        if evs[-1]["module"] == "attn":
            evs[-1]["sub"] = attn_sub(name)
    evs.extend(comm_kernels)
    if not evs:
        return {"t0": 0, "t1": 0, "events": [], "block": block_meta}
    if len(evs) > top:
        evs = sorted(evs, key=lambda e: -e["dur"])[:top]
    evs.sort(key=lambda e: e["ts"])
    return {"t0": evs[0]["ts"],
            "t1": max(e["ts"] + e["dur"] for e in evs),
            "events": evs, "block": block_meta}


def step_boundaries(events):
    """步边界全列表 (W4-r6): 采样标记簇首 / 周期锚标记 ts。

    返回 [b0, b1, ...] 或 None — chrome_timeline block 划分与
    step_window 共用同一检测 (A 簇 → C 周期锚)。
    """
    ts = []
    for e in events:
        if e.get("cat") in ("cpu_op", "kernel") and e.get("ts") is not None:
            name = (e.get("name") or "").lower()
            if any(m in name for m in INFERENCE_DECODE_MARKERS):
                ts.append(e["ts"])
    if ts:
        ts.sort()
        clusters = _cluster_ts(ts)
        if clusters and len(clusters) >= 3:
            return [c[0] for c in clusters]
        if len(ts) >= 3:
            import statistics
            gaps = [b - a for a, b in zip(ts, ts[1:])]
            med = statistics.median(gaps)
            if med > 0 and statistics.pstdev(gaps) / med < 0.5:
                return ts
    anchor = _periodic_anchor_ts(events)
    return anchor


def detect_layer_bounds(events, lo, hi, min_layers=6, max_layers=160,
                        max_cv=0.35, min_gap_us=50):
    """层边界检测 (W4-r8): 均匀锚或 burst 锚 (host run-ahead)。

    A 均匀锚: 逐层 op 等距 (兜底; 覆盖率 >= 0.5 数据范围防局部假锚)。
    B burst 锚 (优先): 逐层 op 的 ts 按 3×中位 gap 切 run (容忍步连发
    合并 — q36 实证簇可并成 400=10 步; prefill 层节奏被 chunk 间隙
    打断 → 均匀锚退化为 per-chunk 假锚, burst 路径簇=chunk 内含 40
    层仍可解); 层计数 = 合格 run 长度中位数 (抗合并倍数离群), 代表
    边界 = 最长 run 中段取 n_layers 个连续 ts; 锚选择限定计算模块
    (moe/attn/dense/norm — comm/other 噪声锚排除) 且最大层计数优先
    (moe 40 全层 > gdn 29 仅 GDN 层)。
    返回 (layer_bounds, n_steps|None) 或 None。
    """
    import statistics
    from theory.core.loaders.profiler.segments import SegmentVocab
    vocab = SegmentVocab.load()
    by_name = {}
    data_t0 = data_t1 = None
    for e in events:
        if (e.get("cat") == "cpu_op" and e.get("ph") == "X"
                and e.get("ts") is not None
                and lo <= e["ts"] < hi):
            by_name.setdefault(e.get("name", ""), []).append(
                (e["ts"], e.get("dur", 0) or 0))
            t = e["ts"]
            data_t0 = t if data_t0 is None else min(data_t0, t)
            data_t1 = t if data_t1 is None else max(data_t1, t)
    data_span = (data_t1 - data_t0) if (data_t0 is not None
                                        and data_t1 > data_t0) else None
    # B burst 锚 (优先 — q36 host run-ahead / prefill chunk 形态)
    _COMPUTE_MODS = {"moe", "attn", "dense_gemm", "norm_rope"}
    # attn 覆盖门素材: attn 模块 op 的时间轴 (真层窗每窗含 attention,
    # sub-layer 假锚 (mm 2×/layer 类) 过半窗无 attn → 拒)
    attn_ts = sorted(
        e["ts"] for e in events
        if e.get("cat") == "cpu_op" and e.get("ph") == "X"
        and e.get("ts") is not None
        and vocab.segment_of(e.get("name", ""), "") == "attn"
        and lo <= e["ts"] < hi)

    def attn_coverage(rep):
        if not attn_ts or len(rep) < 2:
            return 0.0
        import bisect
        ends = rep[1:] + [rep[-1] + (rep[-1] - rep[-2]
                                     if len(rep) >= 2 else 1)]
        hit = 0
        for b, e_hi in zip(rep, ends):
            i = bisect.bisect_left(attn_ts, b)
            if i < len(attn_ts) and attn_ts[i] < e_hi:
                hit += 1
        return hit / len(rep)

    burst_cands = []
    burst_raw = []                   # 未过门候选 (兜底)
    for name, pairs in by_name.items():
        if vocab.segment_of(name, "") not in _COMPUTE_MODS:
            continue                 # 噪声锚排除 (comm/other/samp)
        n = len(pairs)
        if n < min_layers * 3:
            continue
        pairs.sort()
        ts = [t for t, _ in pairs]
        total_dur = sum(d for _, d in pairs)
        gaps = [b - a for a, b in zip(ts, ts[1:])]
        g_med = statistics.median(gaps)
        if not g_med or g_med < min_gap_us:
            continue
        if max(gaps) < g_med * 4:    # 无双峰 → 非 burst 形态
            continue
        runs = [[ts[0]]]
        for prev, cur in zip(ts, ts[1:]):
            if cur - prev > 3 * g_med:
                runs.append([])
            runs[-1].append(cur)
        base = [r for r in runs
                if min_layers <= len(r) <= max_layers]
        if len(base) < 2:
            continue
        longest = max(runs, key=len)
        if len(longest) < min_layers:
            continue
        # 最长 run 内部再切分 (2×run 内中位 gap): 合并簇 (步连发,
        # q36 moe 400=10×40) 切回步片段; 完整簇 (q8b 36) 不切 —
        # n_layers = 最大片段长, rep = 该片段
        r_gaps = [b - a for a, b in zip(longest, longest[1:])]
        r_med = statistics.median(r_gaps) if r_gaps else 0
        frags = [[longest[0]]]
        for p, c in zip(longest, longest[1:]):
            if r_med and c - p > 2 * r_med:
                frags.append([])
            frags[-1].append(c)
        rep_frag = max(frags, key=len)
        n_layers = len(rep_frag)
        if n_layers < min_layers or n_layers > max_layers:
            continue
        b_cv = 0.0
        rep = rep_frag
        n_steps = max(1, round(n / n_layers))
        entry = (-n_layers, -total_dur, b_cv, rep, n_steps)
        if attn_coverage(rep) >= 0.6:
            burst_cands.append(entry)
        burst_raw.append(entry)
    if burst_cands:
        burst_cands.sort()
        return burst_cands[0][3], burst_cands[0][4]
    if burst_raw:
        burst_raw.sort()
        return burst_raw[0][3], burst_raw[0][4]
    # A 均匀锚 (兜底 — 无 chunk/run-ahead 间隙的干净形态)
    best = None
    for name, pairs in by_name.items():
        n = len(pairs)
        if n < min_layers or n > max_layers:
            continue
        ts = sorted(t for t, _ in pairs)
        gaps = [b - a for a, b in zip(ts, ts[1:])]
        med = statistics.median(gaps)
        if not med or med < min_gap_us:
            continue
        cv = statistics.pstdev(gaps) / med
        if cv >= max_cv:
            continue
        if data_span and ts[-1] - ts[0] < 0.5 * data_span:
            continue                 # 覆盖率不足 → 局部周期假锚
        cand = (cv, -n, ts)
        if best is None or cand[:2] < best[:2]:
            best = cand
    if best:
        return best[2], None
    return None


def layer_dedupe(events, lo, hi, vocab=None):
    """层去重 (W4-r8): 层边界切窗 → 按层拓扑键 (attn_sub × moe) 分组 →
    变体 (代表层) + 计数。拓扑键抗 chunk 边界碎裂 (exact op-set 过脆,
    实测 prefill 层跨 chunk 签名不稳)。

    返回 {'n_layers', 'variants': [...], 'layer_us_med', 'n_steps'?}
    或 None。
    """
    import statistics
    vocab = vocab or SegmentVocab.load()
    det = detect_layer_bounds(events, lo, hi)
    if not det:
        return None
    bounds, n_steps = det
    if len(bounds) < min_layers_needed(hi - lo):
        return None
    hi_eff = hi if hi < float("inf") else max(
        (e.get("ts") or 0) for e in events) + 1
    # 末层窗按层周期外推封顶 (burst 模式下 hi_eff 含后续步, 不作末窗
    # 边界 — 否则最后一层吞掉整窗, 变体计数漂移)
    if len(bounds) >= 2:
        period = bounds[-1] - bounds[-2]
    else:
        period = 0
    layer_end_last = bounds[-1] + period if period else hi_eff
    layer_ends = bounds[1:] + [min(layer_end_last, hi_eff)]
    cpu_ops = sorted(
        (e for e in events
         if e.get("cat") == "cpu_op" and e.get("ph") == "X"
         and e.get("ts") is not None
         and bounds[0] <= e["ts"] < hi_eff),
        key=lambda e: e["ts"])
    groups = {}
    order = []
    layer_us = []
    for b, e_hi in zip(bounds, layer_ends):
        names = set()
        for ev in cpu_ops:
            if ev["ts"] < b:
                continue
            if ev["ts"] >= e_hi:
                break
            names.add(ev.get("name", ""))
        subs = {attn_sub(n) for n in names} - {""}
        mods = {vocab.segment_of(n, "") for n in names}
        key = ("gdn" if "gdn" in subs else "pfa" if "pfa" in subs else "",
               "moe" if "moe" in mods else "")
        g = groups.get(key)
        if g is None:
            g = {"n": 0, "t0": b, "t1": e_hi, "op_count": 0}
            groups[key] = g
            order.append(key)
        g["n"] += 1
        g["op_count"] = max(g["op_count"], len(names))
        layer_us.append(e_hi - b)
    variants = []
    for key in order:
        g = groups[key]
        label = {"gdn": "GDN layer", "pfa": "PFA layer"}.get(
            key[0], "MoE layer" if key[1] == "moe" else "Dense layer")
        variants.append({"label": label, "n": g["n"],
                         "op_names": g["op_count"],
                         "t0": g["t0"], "t1": g["t1"]})
    out = {"n_layers": len(bounds), "variants": variants,
           "layer_us_med": round(statistics.median(layer_us), 1)
           if layer_us else None}
    if n_steps:
        out["n_steps"] = n_steps
    return out


def min_layers_needed(span_us):
    """层去重最少层数门槛: 大窗 (prefill) 要求更多层提高置信。"""
    return 8 if span_us > 1e6 else 6


def _periodic_anchor_ts(events, min_period_us=5000, max_cv=0.45,
                        min_n=6, max_n=200):
    """通用周期锚: 返回锚 op 的全部 ts (或 None)。"""
    import statistics
    by_name = {}
    for e in events:
        if (e.get("cat") == "cpu_op" and e.get("ph") == "X"
                and e.get("ts") is not None):
            by_name.setdefault(e.get("name", ""), []).append(e["ts"])
    best = None
    for name, ts in by_name.items():
        n = len(ts)
        if n < min_n or n > max_n:
            continue
        ts.sort()
        gaps = [b - a for a, b in zip(ts, ts[1:])]
        med = statistics.median(gaps)
        if not med or med < min_period_us:
            continue
        cv = statistics.pstdev(gaps) / med
        if cv >= max_cv:
            continue
        cand = (cv, -n, name, ts)
        if best is None or cand[:2] < best[:2]:
            best = cand
    return best[3] if best else None


def _periodic_anchor_window(events, min_period_us=5000, max_cv=0.45,
                            min_n=6, max_n=200):
    """通用周期锚: 按 op 名分组, 找间隔均匀 (cv<max_cv, 周期≥5ms) 的
    周期性 op — 其标记即步边界 (greedy 形态采样标记脏时的兜底;
    scheduler/all_gather 类 op 每步一次, 天然周期)。"""
    ts = _periodic_anchor_ts(events, min_period_us, max_cv, min_n, max_n)
    return (ts[1], ts[2]) if ts else None


def step_window(events):
    """decode 单步窗口 (W4-r5: 复用训练构建口径 — 单次执行, 勿混多步)。

    步边界检测三级回退:
      A 采样标记簇 (torch_loader _cluster_ts 双峰判据, 取第 2-3 簇);
      B 采样标记周期 (greedy 单标记/步, 间隔均匀 cv<0.5);
      C 通用周期锚 (按 op 名分组找均匀周期 op — scheduler/all_gather
        类每步一次; 采样标记脏/缺失形态的兜底)。
    无步结构返回 None (prefill 单遍执行本就无需切)。
    """
    ts = []
    for e in events:
        if e.get("cat") in ("cpu_op", "kernel") and e.get("ts") is not None:
            name = (e.get("name") or "").lower()
            if any(m in name for m in INFERENCE_DECODE_MARKERS):
                ts.append(e["ts"])
    if ts:
        ts.sort()
        clusters = _cluster_ts(ts)
        if clusters and len(clusters) >= 3:
            return (clusters[1][0], clusters[2][0])
        # B: 周期性 (单标记/步 greedy), 间隔均匀即步边界
        if len(ts) >= 3:
            import statistics
            gaps = [b - a for a, b in zip(ts, ts[1:])]
            med = statistics.median(gaps)
            if med > 0 and statistics.pstdev(gaps) / med < 0.5:
                return (ts[1], ts[2])
    # C: 通用周期锚
    return _periodic_anchor_window(events)


def kernel_top(events, top=40, vocab=None):
    """kernel 名级 Top-N (W4-r5 ④: 底部 topn kernel 面板数据)。

    聚合键 = kernel 名 (非 (op,sig)); module 归属走 SegmentVocab
    (kernel 名 → 段), 供前端 label 切换过滤。
    """
    vocab = vocab or SegmentVocab.load()
    agg = {}
    total = 0.0
    for ev in events:
        if ev.get("ph") != "X" or ev.get("cat") not in _VALID_KERNEL_CATS:
            continue
        dur = ev.get("dur", 0) or 0
        if not dur:
            continue
        name = ev.get("name", "")
        r = agg.setdefault(name, {"name": name, "count": 0, "us": 0.0,
                                  "module": vocab.segment_of("", name)})
        r["count"] += 1
        r["us"] += dur
        total += dur
    rows = sorted(agg.values(), key=lambda r: -r["us"])[:top]
    for r in rows:
        r["us"] = round(r["us"], 1)
        r["pct"] = round(r["us"] / total * 100, 2) if total else 0
    return {"kernels": rows, "total_us": round(total, 1),
            "n_kernels": sum(r["count"] for r in agg.values()),
            "n_unique": len(agg)}


def _sig_from_args(args):
    """chrome record_shapes args → torchtrace 风格 sig。

    Input Dims: [[2,64],...]; Input type: ['BF16', ...] (缺 type 时
    不带 dtype)。形状缺失返回 '' (op 无形状信息时聚合退化为纯 name)。
    """
    dims = args.get("Input Dims")
    if not dims:
        return ""
    types = args.get("Input type") or []
    parts = []
    for i, d in enumerate(dims):
        shape = "x".join(str(x) for x in (d or [])) or "scalar"
        dt = str(types[i]).lower() if i < len(types) else ""
        parts.append(f"<{shape}x{dt}>" if dt else f"<{shape}>")
    return ", ".join(parts)


def chrome_op_inventory(events, steps=None, top=None):
    """chrome trace events → per-(op, sig) 清单 (GPU 形态)。

    steps 给定时 decode 相按步归一 (count_per_step / kernel_us_per_step)。
    行含 module (segments 词表) + first_ts + exec_seq (执行流序, 复刻
    mmr_order 排序权威 — 不按 kernel_us 降序)。
    返回 {'ops': [{op, module, exec_seq, first_ts, sig, count, cpu_us,
    kernel_us, ...per_step...}], 'total_kernel_us', 'total_cpu_us',
    'n_cpu_ops', 'n_kernels', 'unattributed_kernel_us', 'modules'}。
    """
    vocab = SegmentVocab.load()
    ext2op = {}
    corr2ext = {}
    for ev in events:
        cat = ev.get("cat")
        if cat == "cpu_op":
            ext = (ev.get("args") or {}).get("External id")
            if ext is not None:
                prev = ext2op.get(ext)
                if prev is None or ev.get("ts", 0) >= prev.get("ts", 0):
                    ext2op[ext] = ev
        elif cat == "cuda_runtime":
            a = ev.get("args") or {}
            c, x = a.get("correlation"), a.get("External id")
            if c is not None and x is not None:
                corr2ext[c] = x
    agg = {}

    def row(op_name, sig):
        key = (op_name, sig)
        if key not in agg:
            r = {"op": op_name, "sig": sig, "count": 0,
                 "cpu_us": 0.0, "kernel_us": 0.0,
                 "first_ts": None,
                 "module": vocab.segment_of(op_name, "")}
            if r["module"] == "attn":
                r["sub"] = attn_sub(op_name)
            agg[key] = r
        return agg[key]

    n_cpu = 0
    for ev in events:
        if ev.get("cat") != "cpu_op" or ev.get("ph") != "X":
            continue
        args = ev.get("args") or {}
        ext = args.get("External id")
        if ext is None:
            continue
        # eid 归 innermost (与 torch_loader.get_op_durations 同语义)
        if ext2op.get(ext) is not ev:
            continue
        n_cpu += 1
        ts = ev.get("ts", 0)
        r = row(ev.get("name", ""), _sig_from_args(args))
        r["count"] += 1
        r["cpu_us"] += ev.get("dur", 0)
        if r["first_ts"] is None or ts < r["first_ts"]:
            r["first_ts"] = ts
    n_k = 0
    unattr = 0.0
    for ev in events:
        if ev.get("ph") != "X" or ev.get("cat") not in _VALID_KERNEL_CATS:
            continue
        dur = ev.get("dur", 0) or 0
        if not dur:
            continue
        n_k += 1
        a = ev.get("args") or {}
        op_ev = ext2op.get(a.get("External id"))
        if op_ev is None:
            c = a.get("correlation")
            op_ev = ext2op.get(corr2ext.get(c)) if c is not None else None
        if op_ev is None:
            unattr += dur
            continue
        r = row(op_ev.get("name", ""), _sig_from_args(op_ev.get("args") or {}))
        r["kernel_us"] += dur
        k_ts = op_ev.get("ts", 0)
        if r["first_ts"] is None or k_ts < r["first_ts"]:
            r["first_ts"] = k_ts
    ops = apply_exec_order(list(agg.values()))
    total_k = sum(r["kernel_us"] for r in ops)
    for r in ops:
        r["pct_phase"] = round(r["kernel_us"] / total_k * 100, 2) if total_k else 0
        if steps:
            r["count_per_step"] = round(r["count"] / steps, 2)
            r["kernel_us_per_step"] = round(r["kernel_us"] / steps, 3)
    modules = {}
    for r in ops:
        modules.setdefault(r["module"], 0.0)
        modules[r["module"]] += r["kernel_us"]
    out = {"ops": ops[:top] if top else ops,
           "modules": modules,
           "total_kernel_us": total_k, "total_cpu_us": sum(
               r["cpu_us"] for r in ops),
           "n_cpu_ops": n_cpu, "n_kernels": n_k,
           "unattributed_kernel_us": unattr}
    if steps:
        out["steps"] = steps
    return out


def vpd_op_inventory(ops, kernels, window=None, steps=None, top=None):
    """VPD (GCU) 形态: (tname, sig_in) 聚合, 线程栈归因。

    ops: vpd_loader 产 RuntimeOp (tname 已归一 topsaten→aten, sig_in 已
    torchtrace 化); kernels: RuntimeOp (api_start/tid)。window=(lo, hi)
    ns 切相 (ops 按 start, kernels 按 api_start)。
    """
    from theory.core.backend.profile.profile_analyzer import attribute_kernels
    if window:
        lo, hi = window
        ops = [o for o in ops if lo <= o.start < hi]
        kernels = [k for k in kernels
                   if k.api_start is not None and lo <= k.api_start < hi]
    if not ops or not kernels:
        return {"ops": [], "modules": {}, "total_kernel_us": 0,
                "total_cpu_us": 0, "n_cpu_ops": 0, "n_kernels": 0,
                "unattributed_kernel_us": 0}
    vocab = SegmentVocab.load()
    _, sig_agg = attribute_kernels(ops, kernels)
    agg = {}
    for v in sig_agg.values():
        key = (v["op"], v["sig_in"])
        r = agg.setdefault(key, {
            "op": v["op"], "sig": v["sig_in"], "count": 0, "kernel_us": 0.0,
            "first_ts": None, "module": vocab.segment_of(v["op"], "")})
        r["count"] += v["count"]
        r["kernel_us"] += v["ns"] / 1e3
    rows = []
    for (op_name, sig), r in agg.items():
        first = min(o.start for o in ops if o.tname == op_name
                    and o.sig_in == sig) if ops else 0
        r["first_ts"] = first
        rows.append(r)
    rows = apply_exec_order(rows)
    total_k = sum(r["kernel_us"] for r in rows)
    for r in rows:
        r["kernel_us"] = round(r["kernel_us"], 3)
        r["pct_phase"] = round(r["kernel_us"] / total_k * 100, 2) if total_k else 0
        if steps:
            r["count_per_step"] = round(r["count"] / steps, 2)
            r["kernel_us_per_step"] = round(r["kernel_us"] / steps, 3)
    modules = {}
    for r in rows:
        modules.setdefault(r["module"], 0.0)
        modules[r["module"]] += r["kernel_us"]
    return {"ops": rows[:top] if top else rows, "modules": modules,
            "total_kernel_us": total_k, "total_cpu_us": 0,
            "n_cpu_ops": len(ops),
            "n_kernels": sum(1 for k in kernels if k.api_start is not None),
            "unattributed_kernel_us": 0, **({"steps": steps} if steps else {})}


def phase_inventory_from_windows(windows_events, phase_steps):
    """双窗约定 → {'prefill': inventory, 'decode': inventory}。

    windows_events: {'prefill': [events], 'decode': [events]} (chrome);
    phase_steps: {'prefill': None, 'decode': N}。
    """
    out = {}
    for phase, evs in windows_events.items():
        out[phase] = chrome_op_inventory(evs, steps=phase_steps.get(phase))
    return out
