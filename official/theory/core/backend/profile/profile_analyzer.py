import bisect
import json
import os
import re
import statistics
import torch
from theory.core.backend.bridge import BackendObject, register_object
from theory.core.common.op import TimeObj, RuntimeOp
from theory.core.common.module import RuntimeModule
from theory.core.loaders.profiler.utils import per_step_busy_gaps
from .kernel_op import KernelOp
from .time_line import TimeLine


class STATE():
    def __init__(self) -> None:
        self.start = 0
        self.end = 0
        self.total = 0
        self.args = None
        self.last_latency = 0
        self.max_latency = 0
        self.optim_duration = 0
        self.pre_post_gap = 0
        self.step_spliter = None
        self.iter_spliter = []
        self.module_obj = None
        self.modules = []

    def set(self, k, v):
        if hasattr(self, k):
            setattr(self, k, v)

    def step_group(self, step_no):
        return self.step_spliter.group[step_no]

    def add_modules(self, blocks, step):
        # print('add_modules:', step, len(blocks), len(self.modules))
        for iter, block in blocks:
            if not self.modules:
                self.modules.append(self.module_obj.new(block=block))
                continue
            module_found = False
            for b in self.modules:
                if b.module_match(block):
                    if step == -1:
                        step, iter = iter, -1
                    b.add(block, step, iter)
                    module_found = True
                    break
            if not module_found:
                self.modules.append(self.module_obj.new(block=block))


class G_Device():
    def __init__(self, device_id) -> None:
        self.ops = []
        self.device_id = device_id
        self.start = -1
        self.end = -1
        self.state = STATE()
        self.state.set('module_obj', RuntimeModule(self.ops))
        self.op_list = []
        self.features = {'split_by_cfg': {}}
        # extended event lanes (vpd / torch_profile): annotate the timeline
        # without entering self.ops — op graph and step splitting unchanged
        self.sync_events = []     # [SyncEvent] host<->device sync points
        self.memcpy_events = []   # [MemcpyEvent] H2D/D2H/D2D copies
        # self.features_iter = []
        self.tasks = {'split_by_cfg': [self.ops, self.features['split_by_cfg'], self.state, False]}
        # self.tasks = [('split_step', self.ops, self.features, self.state, False),
        #               ('recognize_optim', self.ops, self.features, self.state, True),
        #               ('recognize_iter', self.ops, self.features_iter, self.state, True)
        #              ]
        # self.feature_creator = FeatureStack()
        # self.config = {}
        # self.training_info = {}
        # self.module_info = {}
        # self.analysis = {}
        # self.steps_dict = {}
        # self.gpu_dict = {}

    def add(self, op_object):
        if op_object.name == '':
            return
        elif op_object.name not in self.op_list:
            self.op_list.append(op_object.name)
        self.ops.append(op_object)
        self.state.total += 1

    def add_sync(self, sync_event):
        """Attach a SyncEvent lane entry (not an op; does not touch op graph)."""
        self.sync_events.append(sync_event)

    def add_memcpy(self, memcpy_event):
        """Attach a MemcpyEvent lane entry (not an op; does not touch op graph)."""
        self.memcpy_events.append(memcpy_event)

    def summary(self):
        if not self.ops:
            return
        self.start = 0
        self.end = self.state.total
        self.start = self.ops[self.start].start
        self.end = self.ops[self.end - 1].end
        if not self.state.modules:
            self.state.add_modules([(0, self.state.module_obj.block(start=0, end=len(self.ops),
                                                          name='full', stage='fwd_bwd'))], -1)

    def create_workers(self, workers):
        if workers:
            for k, func in workers.items():
                func(*self.tasks[k])

    def schedule(self):
        self.summary()

    def set_features(self, k, features):
        self.features[k] = features
        self.tasks[k][1] = features

    def len(self):
        return self.state.total


def split_by_cfg(ops, features, state, tag):
    i = 0
    for module in features:
        for stage in features[module]:
            state.add_modules([(i, state.module_obj.block(start=features[module][stage][0], end=features[module][stage][1],
                                                          name=module, stage=stage))], -1)
            i += 1
            print('split:', i, module, stage, features[module][stage][0], features[module][stage][1])

class Graph():
    def __init__(self) -> None:
        self.pids = set()
        self.graph_device = {}
        self.official_time = None
        # self.split_success = False
        self.device_id = -1
        self.workers = {'split_by_cfg': split_by_cfg}
        # self.workers = {
        #     'split_step': 'split_step_by_max_nvtx_latency',
        #     'recognize_optim': 'split_step_by_avg_step_duration',
        #     'recognize_iter': 'recognize_iter_by_op_feature',
        # }
        # self.features = {
        #     'iter': ['aten::embedding', 'aten::embedding_dense_backward'],
        #     'step': ['rms_norm'],
        #     'recognize_iter': 'recognize_iter_by_op_feature',
        # }
        self.user_annotation_graph_ops = {}
        # 注解/launch 行宿主 pid 自适应识别: chrome trace 中注解与 launch 行
        # deviceId=None 而 kernel 行 deviceId=int (nsys 行 deviceId=pid 不受影响);
        # 旧版硬编码 1166 换 trace 即失效, 会导致设备选择被注解 pid 污染
        self.user_annotation_pids = set()

    # def set(self, model):
    #     self.args = Args(model)

    def add(self, op_object):
        device = op_object.pid
        self.pids.add(device)
        if device not in self.graph_device:
            self.graph_device[device] = G_Device(device)
        self.graph_device[device].add(op_object)

    def detect_annotation_pids(self):
        """注解/launch 行宿主 pid 自适应识别: 该 pid 下全部 op 的
        deviceId 均为 None (chrome trace 注解与 launch 行) 而 kernel 行
        deviceId 为 int; nsys 行 deviceId=pid 不受影响。"""
        self.user_annotation_pids = {
            pid for pid, gd in self.graph_device.items()
            if gd.ops and all(getattr(op, 'deviceId', None) is None for op in gd.ops)
        }
        return self.user_annotation_pids

    def create(self, ops, profiler_format, modules_split, multi_device=False):
        res = {}
        for line in ops:
            self.add(RuntimeOp(line, kernel_op=KernelOp))
        self.detect_annotation_pids()
        filtered_devices = {k: v for k, v in self.graph_device.items()
                            if k not in self.user_annotation_pids}
        if not filtered_devices:
            filtered_devices = dict(self.graph_device)
        if multi_device:
            # keep every device graph (vpd multi-card / multi-rank runs);
            # downstream cross-device analysis iterates graph_device.items()
            self.pids = list(sorted(self.pids))
            self.device_id = max(filtered_devices.items(), key=lambda a: a[1].len())[0]
            all_ops = {}
            for dev_id, g in filtered_devices.items():
                g.create_workers(self.workers if modules_split else {})
                if modules_split:
                    g.set_features('split_by_cfg', modules_split)
                g.schedule()
                all_ops[dev_id] = g.ops
            return all_ops
        device_id, torch_ops = max(filtered_devices.items(), key=lambda a: a[1].len())
        self.pids = list(sorted(self.pids))
        # if all(device_id != self.pids[k] for k in self.args.ranks):
        #     print('Err: device ID not matched:', device_id, self.args.ranks, self.pids)
        #     exit(0)
        # else:
        #     print('Device ID:', device_id, self.args.ranks, self.pids)
        self.device_id = device_id
        if modules_split:
            self.graph_device[device_id].set_features('split_by_cfg', modules_split)
            self.graph_device[device_id].create_workers(self.workers)
        else:
            self.graph_device[device_id].create_workers({})
        # 执行分析调度
        self.graph_device[device_id].schedule()
        # if self.user_annotation_pid == -1:
        #     stats, res = self.graph_device[device_id].schedule(profiler_format, None)
        #     report = {
        #         'config': res['config'],                    # 配置信息
        #         'training_info': res['training_info'],      # 训练性能信息
        #         'module_info': res['module_info'],          # 模块统计信息
        #         'analysis': res['analysis']                  # 详细分析结果
        #     }
        # else:
        #     stats, res = self.graph_device[device_id].schedule(profiler_format, self.graph_device[self.user_annotation_pid])
        #     report = {
        #         'config': res['config'],                    # 配置信息
        #         'training_info': res['training_info'],      # 训练性能信息
        #         'module_info': res['module_info'],          # 模块统计信息
        #         'analysis': res['analysis'],
        #         'module': res['module']                   # 详细分析结果
        #     }
           
        return torch_ops.ops
        # if profiler_format == 'nsys':
        #     self.graph_device[device_id].create_workers(self.workers)
        # stats, res = self.graph_device[device_id].schedule(profiler_format)
        # return {'config': res['config'],
        #         'training_info': res['training_info'],
        #         'module_info': res['module_info'],
        #         'analysis': res['analysis']
        #         }, torch_ops.ops

    def available_device(self):
        k = self.device_id
        self.official_time = {
            'start': self.graph_device[k].start,
            'end': self.graph_device[k].end
        }
        return 0

    def device_modules(self):
        k = self.device_id
        print('state.modules:', len(self.graph_device[k].state.modules))
        return self.graph_device[k].state.modules

    def get_op_list(self, device_id):
        return self.graph_device[device_id].op_list


def attribute_kernels(ops_all, kernels_all):
    """线程作用域事件扫描归因 (design §2 / review P0)。

    kernel 经其 launch 行的 thread (k.tid, 来自 topstx detail 表) 归因到该线程
    的 op 栈 — 消除跨线程区间错配 (op 层实测分布 8 进程主线程, 全局活跃集会把
    其他线程的区间误当祖先)。tid 缺失时 (无 detail 表的旧文件) 退化为单一
    全局 lane, 行为同旧版。

    返回 (agg, sig_agg):
      agg:      op name -> {count, ns, incl_count, incl_ns, desp, kernels, intervals}
      sig_agg:  (theory name, sig_in) -> {op, sig_in, sig_out, count, ns}
    """
    agg = {}
    sig_agg = {}

    def credit(stack, kernel):
        inner = stack[-1]
        row = agg.setdefault(inner.name, {
            'count': 0, 'ns': 0, 'incl_count': 0, 'incl_ns': 0,
            'desp': inner.desp, 'kernels': {}, 'intervals': []})
        row['count'] += 1
        row['ns'] += kernel.duration
        row['intervals'].append((kernel.start, kernel.end,
                                 kernel.rank if kernel.rank is not None
                                 else kernel.deviceId))
        row['kernels'][kernel.s_kernel] = \
            row['kernels'].get(kernel.s_kernel, 0) + kernel.duration
        # per-实例 kernel 时间 (双源对齐: 对位后挂到 trace op)
        inner.kns = getattr(inner, 'kns', 0) + kernel.duration
        tname = getattr(inner, 'tname', None) or inner.name
        sig_in = getattr(inner, 'sig_in', None) or ''
        srow = sig_agg.setdefault((tname, sig_in), {
            'op': tname, 'sig_in': sig_in,
            'sig_out': getattr(inner, 'sig_out', None) or '',
            'count': 0, 'ns': 0})
        srow['count'] += 1
        srow['ns'] += kernel.duration
        for a in stack:
            r2 = agg.setdefault(a.name, {
                'count': 0, 'ns': 0, 'incl_count': 0, 'incl_ns': 0,
                'desp': a.desp, 'kernels': {}, 'intervals': []})
            r2['incl_count'] += 1
            r2['incl_ns'] += kernel.duration

    ops_by_lane, kernels_by_lane = {}, {}
    for o in ops_all:
        ops_by_lane.setdefault(getattr(o, 'tid', None), []).append(o)
    for k in kernels_all:
        if k.api_start is None:
            continue
        kernels_by_lane.setdefault(getattr(k, 'tid', None), []).append(k)

    for lane, lane_ops in ops_by_lane.items():
        lane_kernels = kernels_by_lane.pop(lane, [])
        if not lane_kernels:
            continue
        events = []
        for o in lane_ops:
            events.append((o.start, 0, o))
            events.append((o.end, 2, o))
        for k in lane_kernels:
            events.append((k.api_start, 1, k))
        events.sort(key=lambda e: (e[0], e[1]))
        stack = []   # ops open at current ts; start events arrive sorted
        for _ts, typ, obj in events:
            if typ == 0:
                stack.append(obj)
            elif typ == 2:
                for i in range(len(stack) - 1, -1, -1):
                    if stack[i] is obj:
                        del stack[i]
                        break
            else:
                if stack:
                    credit(stack, obj)
    # kernels_by_lane 剩余 lane (launch 线程无 op 行) 无法归因
    return agg, sig_agg


class StepSpliter:
    """step 分割结果 — 旧设计 step_spliter 骨架的落地 (STATE.step_group 消费)。

    group:       [[RuntimeOp, ...]]  每 step 的 op 组 (检测 lane 内, 时间序)
    boundaries:  [ts, ...]           每 step 起始时间戳 (ns, 簇内最早标记)
    markers:     [name, ...]         参与共识的标记算子名
    periods_ns:  [d, ...]            相邻边界间隔
    anomalies:   [k, ...]            周期 > 2× 中位数的异常步索引
    optim_steps: [k, ...]            含优化器标记 (adam/multi_tensor/l2norm) 的步
    pre_gap_ns:  [d, ...]            每步步前间隙 (边界前最近标记 → 本步边界)
    """

    def __init__(self, group, boundaries, markers, periods_ns, anomalies,
                 optim_steps, pre_gap_ns):
        self.group = group
        self.boundaries = boundaries
        self.markers = markers
        self.periods_ns = periods_ns
        self.anomalies = anomalies
        self.optim_steps = optim_steps
        self.pre_gap_ns = pre_gap_ns


# 'hadamard' 不误匹配: adam 后跟 'ard' 排除
_OPT_NAME = re.compile(r'adam(?!ard)|multi_tensor|l2_?norm')
# bwd 标记 (l4e128_profile_align BWD_MARKERS 迁移; 大小写不敏感子串)
_BWD_MARKERS = ('backward', 'bwd', '_grad', 'bprop')


def _is_bwd(name):
    low = (name or '').lower()
    return any(m in low for m in _BWD_MARKERS)


# VPD 模型标注 → trace module 词表 (mmr_build_sequential_v2 对齐, 双源融合键)
_VPD_MODULE_MAP = {
    'opSparseAttnBackward': 'moe_attention DSA',
    'SparseAttnBackward': 'moe_attention DSA',
    'SparseAttnScoreRecompute': 'moe_attention DSA',
    'DenseIndexerScoreRecompute': 'moe_attention DSA',
    'IndexerBackward': 'moe_attention DSA',
    'IndexerTopKOp': 'moe_attention DSA',
    'fmSparsePrefillFwd': 'moe_attention DSA',
    'HadamardTransformOp': 'moe_attention MLA',
    'FusedTopkWithScoreFuntionFwd': 'dispatch',
    'FusedTopkWithScoreFuntionBwd': 'dispatch',
    'FusedScoreForMoeAuxLossForward': 'dispatch',
}


def _split_by_gap(seq, threshold):
    clusters = [[seq[0]]]
    for prev, cur in zip(seq, seq[1:]):
        if cur - prev > threshold:
            clusters.append([])
        clusters[-1].append(cur)
    return clusters


def _marker_candidates(lane_ops, min_steps=3):
    """L1 recognize_iter_by_op_feature: 自动选择标记算子。

    判据: 到达间隔双峰 (max/median > 4, 即层间节奏 vs step 间隙) 且
    自适应 gap 分割后簇数 >= min_steps、簇内计数稳定 (cv < 0.5)。
    """
    by_name = {}
    for o in lane_ops:
        by_name.setdefault(o.name, []).append(o.start)
    out = []
    for name, ts in by_name.items():
        ts.sort()
        if len(ts) < min_steps * 2:
            continue
        gaps = [b - a for a, b in zip(ts, ts[1:])]
        med = statistics.median(gaps)
        mx = max(gaps)
        if not med or mx < med * 4:
            continue
        clusters = _split_by_gap(ts, (med * mx) ** 0.5)
        if len(clusters) < min_steps:
            continue
        counts = [len(c) for c in clusters]
        mean_c = statistics.mean(counts)
        cv = (statistics.pstdev(counts) / mean_c) if mean_c else 1.0
        if cv > 0.5:
            continue
        out.append({'name': name, 'clusters': clusters,
                    'score': (mx / med) * (1 - min(cv, 1.0))})
    return out


def detect_steps(ops, marker_hints=None, min_steps=3):
    """三层 step 边界检测 (旧自适应分割策略的落地实现)。

    L1 recognize_iter_by_op_feature: 标记算子自动选择 (marker_hints 可显式指定);
    L2 split_step_by_max_nvtx_latency: 自适应阈值 gap 分割 (thr = √(median×max)),
       边界 = 共识候选簇首最早时刻 (跨候选错位时回退最优单候选);
    L3 split_step_by_avg_step_duration: 周期校验 (>2× 中位周期 = 异常步;
       优化器标记所在步 = 优化器步, 实证: 每 8 微步一次含 8×~1.4s 主机同步)。

    检测 lane = op 最多的线程 (标记跨 rank 近似同步, 单 lane 定界即可)。
    返回 StepSpliter 或 None (无 step 结构)。
    """
    if not ops:
        return None
    lanes = {}
    for o in ops:
        lanes.setdefault(getattr(o, 'tid', None), []).append(o)
    lane_ops = sorted(max(lanes.values(), key=len), key=lambda o: o.start)

    cands = _marker_candidates(lane_ops, min_steps)
    if marker_hints:
        cands = [c for c in cands if c['name'] in marker_hints] or cands
    if not cands:
        return None

    # 共识: 簇数占多数的档位 (候选间簇数一致是强信号)
    counts = {}
    for c in cands:
        counts[len(c['clusters'])] = counts.get(len(c['clusters']), 0) + 1
    want = max(counts, key=lambda k: counts[k])
    cands = [c for c in cands if len(c['clusters']) == want]

    boundaries = [statistics.median(c['clusters'][k][0] for c in cands)
                  for k in range(want)]
    if any(b >= a for a, b in zip(boundaries, boundaries[1:])):
        # 候选间簇错位 → 回退最优单候选
        best = max(cands, key=lambda c: c['score'])
        boundaries = [c[0] for c in best['clusters']]
    # 合并过近边界 (捕获窗口尾部碎片 / 候选错位): < 25% 中位周期并入前一步
    if len(boundaries) >= 3:
        med_gap = statistics.median([b - a for a, b in
                                     zip(boundaries, boundaries[1:])])
        merged = [boundaries[0]]
        for b in boundaries[1:]:
            if b - merged[-1] >= med_gap * 0.25:
                merged.append(b)
        boundaries = merged
    markers = [c['name'] for c in cands]

    periods = [boundaries[i + 1] - boundaries[i] for i in range(len(boundaries) - 1)]
    med_p = statistics.median(periods) if periods else 0
    anomalies = [i for i, p in enumerate(periods) if med_p and p > med_p * 2]
    all_marker_ts = sorted(t for c in cands for cl in c['clusters'] for t in cl)
    pre_gap = [0] + [b - all_marker_ts[bisect.bisect_left(all_marker_ts, b) - 1]
                     for b in boundaries[1:]]
    optim_steps = []
    for o in lane_ops:
        if _OPT_NAME.search(o.name.lower()):
            k = bisect.bisect_right(boundaries, o.start) - 1
            if 0 <= k < len(boundaries) and k not in optim_steps:
                optim_steps.append(k)

    starts = [o.start for o in lane_ops]
    group = []
    for k, b in enumerate(boundaries):
        i0 = bisect.bisect_left(starts, b)
        i1 = (bisect.bisect_left(starts, boundaries[k + 1])
              if k + 1 < len(boundaries) else len(starts))
        group.append(lane_ops[i0:i1])
    return StepSpliter(group, boundaries, markers, periods, anomalies,
                       optim_steps, pre_gap)


def attribute_phases(ops, steps, kernels=None):
    """每 step fwd/bwd/opt 相位切分 (l4e128_profile_align 经验迁移)。

    t_bwd = step 内首个 bwd 标记 op (跨 lane, bwd 在反向线程);
    t_opt = t_bwd 后首个优化器标记 op;
    fwd = [b, t_bwd), bwd = [t_bwd, t_opt), opt = [t_opt, end)。
    kernel 时间按 launch-api 时间戳 (api_start) 落窗聚合。
    返回 per-step 相位表 或 None。
    """
    if not ops or not steps:
        return None
    sorted_ops = sorted(ops, key=lambda o: o.start)
    op_starts = [o.start for o in sorted_ops]
    k_pairs = None
    if kernels:
        k_pairs = sorted(((k.api_start, k.duration) for k in kernels
                          if k.api_start is not None), key=lambda p: p[0])
        k_ts = [p[0] for p in k_pairs]

        def kernel_ns(lo, hi):
            i0 = bisect.bisect_left(k_ts, lo)
            i1 = bisect.bisect_left(k_ts, hi)
            return sum(d for _t, d in k_pairs[i0:i1])
    else:
        def kernel_ns(lo, hi):
            return 0

    per_step = []
    for k, b in enumerate(steps.boundaries):
        end = (steps.boundaries[k + 1]
               if k + 1 < len(steps.boundaries) else float('inf'))
        i0 = bisect.bisect_left(op_starts, b)
        i1 = bisect.bisect_left(op_starts, end)
        t_bwd = t_opt = None
        for o in sorted_ops[i0:i1]:
            if t_bwd is None:
                if _is_bwd(o.name):
                    t_bwd = o.start
            elif t_opt is None and _OPT_NAME.search(o.name.lower()):
                t_opt = o.start
                break
        t_bwd = end if t_bwd is None else t_bwd
        t_opt = end if t_opt is None else t_opt
        per_step.append({
            'step': k,
            'fwd_ms': (t_bwd - b) / 1e6,
            'bwd_ms': (t_opt - t_bwd) / 1e6,
            'opt_ms': (end - t_opt) / 1e6 if end != float('inf') else None,
            'fwd_ops': bisect.bisect_left(op_starts, t_bwd) - i0,
            'bwd_ops': bisect.bisect_left(op_starts, t_opt)
                       - bisect.bisect_left(op_starts, t_bwd),
            'opt_ops': i1 - bisect.bisect_left(op_starts, t_opt),
            'fwd_kernel_ms': kernel_ns(b, t_bwd) / 1e6,
            'bwd_kernel_ms': kernel_ns(t_bwd, t_opt) / 1e6,
            'opt_kernel_ms': (kernel_ns(t_opt, end) / 1e6
                              if end != float('inf') else None),
        })
    summary = {}
    for ph in ('fwd_ms', 'bwd_ms', 'opt_ms', 'fwd_kernel_ms',
               'bwd_kernel_ms', 'opt_kernel_ms'):
        vals = [s[ph] for s in per_step if s[ph] is not None]
        summary[ph.replace('_ms', '_ms_median')] = (
            statistics.median(vals) if vals else None)
    return {'per_step': per_step, 'summary': summary}


def build_vpd_hierarchy(steps, ops, phases=None):
    """VPD 侧 step→layer→module 层级 (与 factory trace_hierarchy 同构)。

    layer = fwd 相位内共识标记流的自适应 gap 分割 (簇 = 层, L0..Ln 按位置,
    与 trace 侧 L0-L3/MTP 的对应由对齐阶段解决); bwd 标注归入 'bwd' 伪层
    (VPD bwd 逐层归属需 bwd 标记分析, 暂记为后续项; trace 侧已有完整
    layer×direction 结构)。
    module = 层窗口内的模型标注实例, 名字经 _VPD_MODULE_MAP 归一到 trace
    词表 (双源融合键: module + direction)。
    返回 {'steps': [...], 'layers_per_step': p50} 或 None。
    """
    if not steps or not ops:
        return None
    marker_names = set(steps.markers)
    ann_ops = sorted((o for o in ops if o.name in _VPD_MODULE_MAP),
                     key=lambda o: o.start)
    ann_starts = [o.start for o in ann_ops]
    # 段组成流: 每线程上 标注 → 下一标注 之间的 op 流 (tname 归一),
    # 聚合到 (module, direction) — 供 module_align_verify 与 trace 侧
    # module 组成对比 (段比 trace @M 区间粗, 可比性由验证函数度量)
    by_tid = {}
    for o in ops:
        by_tid.setdefault(getattr(o, 'tid', None), []).append(o)
    streams = {}
    for lane_ops in by_tid.values():
        lane_ops = sorted(lane_ops, key=lambda o: o.start)
        prev_ann = None
        for o in lane_ops:
            if o.name in _VPD_MODULE_MAP:
                prev_ann = o
            elif prev_ann is not None:
                key = (_VPD_MODULE_MAP[prev_ann.name],
                       'bwd' if _is_bwd(prev_ann.name) else 'fwd')
                tname = getattr(o, 'tname', None) or o.name
                row = streams.setdefault(key, {})
                row[tname] = row.get(tname, 0) + 1
    per_step_phase = (phases or {}).get('per_step') or []
    out = []
    for k, b in enumerate(steps.boundaries):
        end = (steps.boundaries[k + 1]
               if k + 1 < len(steps.boundaries) else float('inf'))
        t_bwd = end
        if k < len(per_step_phase):
            t_bwd = min(end, b + per_step_phase[k]['fwd_ms'] * 1e6)
        # 层标记: 本 step (检测 lane) 内到达 2~8 次的共识标记 (层节奏,
        # 如 EmbeddingLookUpOp 5/step); 高频标记 (SetDeterministic 14/step)
        # 会桥接/碎片化层间隙, 排除
        group_ops = steps.group[k] if k < len(steps.group) else []
        cnt = {}
        for o in group_ops:
            if o.name in marker_names:
                cnt[o.name] = cnt.get(o.name, 0) + 1
        layer_markers = {n for n, c in cnt.items() if 2 <= c <= 8}
        mts = sorted(o.start for o in group_ops
                     if o.name in layer_markers and b <= o.start < t_bwd)
        if len(mts) >= 4:
            gaps = [t2 - t1 for t1, t2 in zip(mts, mts[1:])]
            thr = (statistics.median(gaps) * max(gaps)) ** 0.5
            clusters = _split_by_gap(mts, thr)
        else:
            clusters = [mts] if mts else []

        def mods_in(lo, hi):
            i0 = bisect.bisect_left(ann_starts, lo)
            i1 = bisect.bisect_left(ann_starts, hi)
            found = {}
            for o in ann_ops[i0:i1]:
                key = (_VPD_MODULE_MAP[o.name],
                       'bwd' if _is_bwd(o.name) else 'fwd')
                found.setdefault(key, []).append(
                    round((o.start - b) / 1e6, 3))
            return [{'module': m, 'direction': d, 'count': len(ts),
                     'starts_rel_ms': ts[:12]}
                    for (m, d), ts in sorted(found.items())]

        layers = []
        for li, cl in enumerate(clusters):
            lw_end = clusters[li + 1][0] if li + 1 < len(clusters) else t_bwd
            layers.append({
                'layer': f'L{li}',
                'span_ms': round((lw_end - cl[0]) / 1e6, 3),
                'modules': mods_in(cl[0], lw_end)})
        if end > t_bwd:
            layers.append({'layer': 'bwd',
                           'span_ms': round((end - t_bwd) / 1e6, 3)
                           if end != float('inf') else None,
                           'modules': mods_in(t_bwd, end)})
        out.append({'step': k, 'layers': layers})
    counts = [len(s['layers']) for s in out]
    return {'steps': out,
            'layers_per_step': statistics.median(counts) if counts else 0,
            'module_streams': {f'{m}|{d}': cnt
                               for (m, d), cnt in streams.items()}}


@register_object('profile')
class NsysAnalyzer(BackendObject):
    def __init__(self, obj_name, cfg) -> None:
        super().__init__(obj_name, cfg)
        self.graph = Graph()

    def load_nvtx(self, kernel_trace, nvtx_kern_sum, nvtx_proj_trace, modules_split=None, only_graph=False):
        profiler_format = 'torch' if only_graph else 'nsys'

        # self.graph.set(model)
        torch_ops = self.graph.create(nvtx_proj_trace, profiler_format, modules_split)
        device = self.graph.available_device()
        if only_graph:
            kernel_trace = torch_ops
        op_list = self.graph.get_op_list(self.graph.device_id)

        if all('aten' not in op for op in op_list):
            time_line = TimeLine(kernel_trace, None, profiler_format, device)
            op_info, check_ops = time_line.get(device)
        else:
            time_line = TimeLine(kernel_trace, self.graph.official_time, profiler_format, device)
            op_info, check_ops = time_line.merge(self.graph.device_modules(), nvtx_kern_sum, device)

        print('-'*50, 'op_list', '-'*50)
        for op in op_list:
            print(op)
        print('-'*50, 'has_kernel', '-'*50)
        for op in op_info:
            has_kernel = []
            for case in op_info[op]:
                if case['has_kernel'] not in has_kernel:
                    has_kernel.append(case['has_kernel'])
            print(op, has_kernel)
        print('-'*50, 'check_ops', '-'*50)
        for op in check_ops:
            print(op)

        return {}

    def load_vpd(self, vpd_data, cfg=None):
        """VPD (topsprof sqlite) analysis: kernels + op attribution + sync/memcpy
        lanes + multi-device communication-wait analysis.

        vpd_data: dict from theory.core.loaders.profiler.vpd_loader:
            kernels:      [RuntimeOp]  (extended rows: correlation_id/api_name/rank)
            ops:          [RuntimeOp]  (topsaten*/cpu op intervals)
            sync_events:  [SyncEvent]
            memcpy_events:[MemcpyEvent]
        Returns a report dict (op attribution / launch lag / gaps / sync / memcpy /
        steps + per-step busy/gap (训练空泡与推理 decode 间隔共用件) /
        multi-card wait).
        """
        from theory.core.common.op import SyncEvent  # noqa: F401  (re-exported convenience)

        g = self.graph
        report = {}
        # kernels carry rank (dev_view_id) — route to that device's graph;
        # ops (host side) land on their pid device as before
        for op in vpd_data.get('ops', []):
            g.add(op)
        for k in vpd_data.get('kernels', []):
            dev = k.rank if k.rank is not None else k.deviceId
            if dev not in g.graph_device:
                g.graph_device[dev] = G_Device(dev)
            g.graph_device[dev].add(k)
        for ev in vpd_data.get('sync_events', []):
            # sync/memcpy 是 host 侧 API 行 (dev_view 为 host 视图而非计算设备),
            # 统一挂 host lane (0); 事件对象保留原始 rank 供参考
            g.graph_device.setdefault(0, G_Device(0)).add_sync(ev)
        for ev in vpd_data.get('memcpy_events', []):
            g.graph_device.setdefault(0, G_Device(0)).add_memcpy(ev)

        # ---- per-device kernel timeline stats (need #2: duration/gaps) ----
        for dev_id, gd in sorted(g.graph_device.items()):
            ints = [(o.start, o.end) for o in gd.ops if o.name]
            ints.sort()
            merged = []
            for s, e in ints:
                if merged and s <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], e)
                else:
                    merged.append([s, e])
            union = sum(e - s for s, e in merged)
            span = (merged[-1][1] - merged[0][0]) if merged else 0
            gaps = [(merged[i][1], merged[i + 1][0], merged[i + 1][0] - merged[i][1])
                    for i in range(len(merged) - 1)]
            gaps.sort(key=lambda x: -x[2])
            # launch lag (need #2): kernel.start - api_start where attribution exists
            lags = [o.start - o.api_start for o in gd.ops
                    if o.api_start is not None and o.start >= o.api_start]
            sync_total = sum(e.duration for e in gd.sync_events)
            mc = [e for e in gd.memcpy_events]
            by_dir = {}
            for e in mc:
                d = by_dir.setdefault(e.direction, {'count': 0, 'ns': 0, 'bytes': 0})
                d['count'] += 1
                d['ns'] += e.duration
                d['bytes'] += e.size_bytes or 0
            report[dev_id] = {
                'op_count': gd.state.total,
                'busy_ns': union,
                'span_ns': span,
                'busy_ratio': (union / span) if span else 0.0,
                'top_gaps_ns': gaps[:10],
                'launch_lag_us_median': (sorted(lags)[len(lags) // 2] / 1e3) if lags else None,
                'launch_lag_us_max': (max(lags) / 1e3) if lags else None,
                'sync_count': len(gd.sync_events),
                'sync_total_us': sync_total / 1e3,
                'memcpy_by_direction': {
                    k: {'count': v['count'], 'total_us': v['ns'] / 1e3,
                        'total_mib': v['bytes'] / 2**20} for k, v in by_dir.items()},
            }

        # ---- op -> kernel attribution (design §2) ----
        ops_all = vpd_data.get('ops', [])
        kernels_all = vpd_data.get('kernels', [])
        report['op_attribution'] = {
            'kernels_total': len(kernels_all),
            'kernels_with_launch_api': sum(1 for k in kernels_all
                                           if k.api_start is not None)}
        if ops_all and kernels_all:
            agg, sig_agg = attribute_kernels(ops_all, kernels_all)
            self._vpd_agg = agg   # transient detail for analyze_vpd
            attributed = sum(row['count'] for row in agg.values())
            by_op = []
            for name, row in agg.items():
                top_kernels = sorted(row['kernels'].items(),
                                     key=lambda kv: -kv[1])[:5]
                by_op.append({
                    'op': name,
                    'kernel_count': row['count'],
                    'kernel_ns': row['ns'],
                    'kernel_count_inclusive': row['incl_count'],
                    'kernel_ns_inclusive': row['incl_ns'],
                    'shape': (row['desp'] or '')[:160],
                    'top_kernels': [{'kernel': k[:120], 'ns': v}
                                    for k, v in top_kernels],
                })
            by_op.sort(key=lambda r: -r['kernel_ns'])
            report['op_attribution']['kernels_attributed'] = attributed
            report['op_attribution']['by_op'] = by_op
            by_sig = [{'op': v['op'], 'sig_in': v['sig_in'],
                       'sig_out': v['sig_out'], 'count': v['count'],
                       'kernel_ns': v['ns']} for v in sig_agg.values()]
            by_sig.sort(key=lambda r: -r['kernel_ns'])
            report['op_attribution']['by_signature'] = by_sig[:200]

        # ---- step detection (旧自适应分割策略落地) ----
        steps = detect_steps(ops_all)
        if steps:
            self._vpd_steps = steps   # per-step op 组 (双源对齐导出用)
        if steps:
            periods = steps.periods_ns
            report['steps'] = {
                'count': len(steps.boundaries),
                'markers': steps.markers,
                'period_ms_median': (statistics.median(periods) / 1e6
                                     if periods else 0.0),
                'period_ms_min': (min(periods) / 1e6 if periods else 0.0),
                'period_ms_max': (max(periods) / 1e6 if periods else 0.0),
                'boundaries_rel_ms': [(b - steps.boundaries[0]) / 1e6
                                      for b in steps.boundaries],
                'anomalies': steps.anomalies,
                'optim_steps': steps.optim_steps,
                'pre_gap_ms_median': (statistics.median(steps.pre_gap_ns) / 1e6
                                      if steps.pre_gap_ns else 0.0),
            }
            # 激活旧骨架: STATE.step_spliter / step_group() / optim_duration
            host = g.graph_device.get(0)
            if host is not None:
                host.state.step_spliter = steps
                med_p = statistics.median(periods) if periods else 0
                host.state.set('optim_duration', sum(
                    periods[k] - med_p for k in steps.optim_steps
                    if k < len(periods)))
                host.state.set('pre_post_gap', steps.pre_gap_ns)
                if periods:
                    host.state.set('last_latency', periods[-1])
                    host.state.set('max_latency', max(periods))

            # ---- per-step busy/gap (训练空泡/推理 decode 间隔共用件) ----
            for dev_id, gd in sorted(g.graph_device.items()):
                if gd.ops and dev_id in report:
                    report[dev_id]['steps_busy_gap'] = per_step_busy_gaps(
                        steps.boundaries,
                        ((o.start, o.end) for o in gd.ops if o.name))

            # ---- phase 归属 (fwd/bwd/opt, l4e128 经验迁移) ----
            phases = attribute_phases(ops_all, steps,
                                      vpd_data.get('kernels', []))
            if phases:
                report['phases'] = phases

            # ---- step→layer→module 层级 (与 trace_hierarchy 同构, 对齐前置) ----
            hierarchy = build_vpd_hierarchy(steps, ops_all, phases)
            if hierarchy:
                report['hierarchy'] = hierarchy

        # ---- multi-device communication wait (need #4) ----
        devices = sorted(g.graph_device.keys())
        if len(devices) > 1:
            comm_names = ('eccl', 'allreduce', 'all_reduce', 'broadcast', 'all_gather',
                          'reduce_scatter', 'send', 'recv', 'barrier')
            waits = []
            for dev_id in devices:
                gd = g.graph_device[dev_id]
                for o in gd.ops:
                    if o.name and any(c in o.name.lower() for c in comm_names):
                        waits.append((dev_id, o.start, o.end, o.name, o.duration))
            waits.sort(key=lambda x: x[1])
            # per comm kernel: earliest-end peer means this rank arrived late
            comm_wait_ns = {d: 0 for d in devices}
            for i, (dev, s, e, name, dur) in enumerate(waits):
                peers = [w for w in waits[max(0, i - len(devices)):i + len(devices)]
                         if w[0] != dev and w[3] == name and abs(w[1] - s) < dur * 2 + 1e6]
                if peers:
                    peer_end = min(w[2] for w in peers)
                    if e > peer_end:
                        comm_wait_ns[dev] += e - peer_end
            report['multi_device'] = {
                'devices': devices,
                'comm_kernel_count': len(waits),
                'comm_wait_us': {d: v / 1e3 for d, v in comm_wait_ns.items() if v},
            }
        return report
