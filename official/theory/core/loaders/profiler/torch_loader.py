import os
import gzip
import json
import statistics
from collections import defaultdict
from omegaconf import OmegaConf, DictConfig
from theory.core.loaders.bridge import LoaderBase, register_loader
from theory.core.utils import collection_path
from theory.core.utils import read_file, read_json
import csv


# ---------------------------------------------------------------------------
# 相位标记词表 — 训练/推理分叉的唯一语义项 (机制层共用, 词表插件化)
# ---------------------------------------------------------------------------
TRAINING_PHASE_MARKERS = {
    'bwd_start': ('Backward', 'autograd::engine::evaluate_function'),
    'bwd_last_anchor': 'FusedAttnFuncBackward',
    'optim_start': 'record_param_comms',
}
INFERENCE_DECODE_MARKERS = (
    'top_p', 'top_k', 'topk', 'sampl', 'multinomial', 'argmax',
    'softmax_lastdim', 'renorm',
)


def _cluster_ts(ts_sorted, min_clusters=3):
    """采样标记到达簇分割: 间隔双峰 (max/median > 4) 时按 √(med×max) 自适应
    阈值分簇 (与 profile_analyzer._marker_candidates 同判据); 无 step 结构
    (簇数不足/单峰) 返回 None。"""
    if len(ts_sorted) < min_clusters * 2:
        return None
    gaps = [b - a for a, b in zip(ts_sorted, ts_sorted[1:])]
    med, mx = statistics.median(gaps), max(gaps)
    if not med or mx < med * 4:
        return None
    thr = (med * mx) ** 0.5
    clusters = [[ts_sorted[0]]]
    for prev, cur in zip(ts_sorted, ts_sorted[1:]):
        if cur - prev > thr:
            clusters.append([])
        clusters[-1].append(cur)
    return clusters if len(clusters) >= min_clusters else None


def read_csv(file_path, typ='op'):
    if typ == 'op':
        rows = []
        with open(file_path, "r") as csvfile:
            read_res = csv.reader(csvfile, delimiter=",")
            OP_INDEX = 0
            for i, items in enumerate(read_res):
                if i == 0:
                    for ii, key in enumerate(items):
                        if key == 'Range':
                            OP_INDEX = ii
                            break
                else:
                    rows.append(items[OP_INDEX])
        return rows
    if typ == 'dict':
        rows = {}
        with open(file_path, "r") as csvfile:
            read_res = csv.reader(csvfile, delimiter=",")
            for i, items in enumerate(read_res):
                rows[items[0]] = items[-1]
        return rows

def read_csv_all(file_path):
    rows = []
    with open(file_path, "r") as csvfile:
        read_res = csv.reader(csvfile, delimiter=",")
        for i, items in enumerate(read_res):
            rows.append(items)
    return rows


def load_trace_events(path):
    """Load traceEvents from a PyTorch profiler JSON file (.json or .json.gz)."""
    if path.endswith('.gz'):
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            data = json.load(f)
    else:
        data = read_json('', path)
    if isinstance(data, dict) and 'traceEvents' in data:
        return data['traceEvents']
    return data


@register_loader('torch_profile')
class Loader(LoaderBase):

    def __init__(self, cfg: DictConfig = None) -> None:
        self.cfg = cfg
        self.base_config_path = os.path.join(collection_path(), 'config/params/models')
        self.graph_objs = {}
        self.db = None
        self._events = None
        self._op_durations = None
        self._orphan_kernels = None

    @staticmethod
    def get_op(ops):
        for i, _dict in enumerate(ops):
            if 'cat' not in _dict or _dict['cat'] not in ['kernel', 'gpu_memcpy']:
                if 'cat' not in _dict or _dict['cat'] not in ['user_annotation']:
                    if 'cat' not in _dict or _dict['cat'] not in ['cuda_runtime'] or _dict['name'] not in ['cudaLaunchKernel', 'cudaLaunchKernelExC', 'cudaMemcpyAsync']:
                        if 'cat' not in _dict or _dict['cat'] not in ['cuda_driver'] or _dict['name'] not in ['cuLaunchKernel']:
                            continue
                        yield None, _dict['ts'], _dict['dur'], None, None, _dict['pid'], _dict['name'], _dict['args']['External id']
                        continue
                    yield None, _dict['ts'], _dict['dur'], None, None, _dict['pid'], _dict['name'], _dict['args']['External id']
                    continue
                yield None, _dict['ts'], _dict['dur'], None, None, _dict['pid'], _dict['name'], _dict['args']['External id']
                continue
            yield None, _dict['ts'], _dict['dur'], _dict['args']['device'], _dict['args']['stream'], _dict['pid'], _dict['name'], _dict['args']['External id']

    def load(self, backend, cfg):
        pass
        if cfg.d:
            data = read_json('', cfg.d)
            ops = data['traceEvents']
        else:
            raise ValueError(f"no cfg.d: {cfg}")
        benchmark_obj = backend('OpBenchmark', 'benchmark_name')
        self.graph_objs[cfg.d] = benchmark_obj.load_nvtx('', '', self.get_op(ops), cfg.model, only_graph=True)
        return self.graph_objs

    def get_all(self):
        return self.graph_objs

    def __getitem__(self, key):
        return self.graph_objs[key]

    # ---- New methods for profile alignment ----

    def load_events(self, path):
        """Load trace events from file (.json or .json.gz). Caches result."""
        if self._events is None:
            self._events = load_trace_events(path)
        return self._events

    def get_op_durations(self, path=None):
        """Build per-CPU-op duration list from External id correlation.

        Returns: {cpu_op_name: [total_kernel_dur_per_instance, ...]}
        Each instance's kernel durations are summed (multi-kernel ops).
        Nested cpu_op rows sharing one External id credit the innermost row
        only (latest start; shortest dur on ties).
        """
        if self._op_durations is not None:
            return self._op_durations

        if path:
            self.load_events(path)
        if self._events is None:
            return {}

        # Build External id → kernels
        cpu_by_eid = defaultdict(list)
        for e in self._events:
            if e.get('cat') == 'cpu_op' and 'args' in e and e.get('ts') is not None:
                eid = e['args'].get('External id')
                if eid is not None:
                    cpu_by_eid[eid].append(e)

        kernel_by_eid = defaultdict(list)
        for e in self._events:
            if e.get('cat') == 'kernel' and 'args' in e:
                eid = e['args'].get('External id')
                if eid is not None:
                    kernel_by_eid[eid].append(e)

        # Build per-op duration list (sorted by ts)
        # 嵌套 cpu_op 行共享同一 External id 时, kernel 只归 innermost 一行
        # (最晚 start, 同 start 取更短 dur) — 旧版按行数重复入账会高估时长
        op_durations = defaultdict(list)
        for eid, cpu_ops in cpu_by_eid.items():
            kernels = kernel_by_eid.get(eid, [])
            if not kernels:
                continue
            total_kdur = sum(k.get('dur', 0) for k in kernels)
            owner = max(cpu_ops,
                        key=lambda o: (o.get('ts', 0), -(o.get('dur', 0) or 0)))
            op_durations[owner.get('name', '')].append((owner.get('ts', 0),
                                                        total_kdur))

        # Sort each op's durations by ts
        for name in op_durations:
            op_durations[name] = [d for _, d in sorted(op_durations[name])]

        self._op_durations = dict(op_durations)
        return self._op_durations

    def get_orphan_kernels(self, path=None, patterns=None):
        """Find kernels without External id correlation, grouped by name pattern.

        Args:
            patterns: list of substrings to group by (e.g. ['multi_tensor_adam', 'multi_tensor_l2norm'])
                      If None, auto-detect common patterns.

        Returns: {pattern: [durations sorted descending]}
        """
        if self._orphan_kernels is not None:
            return self._orphan_kernels

        if path:
            self.load_events(path)
        if self._events is None:
            return {}

        # Build set of External ids that have CPU ops
        cpu_eids = set()
        for e in self._events:
            if e.get('cat') == 'cpu_op' and 'args' in e:
                eid = e['args'].get('External id')
                if eid is not None:
                    cpu_eids.add(eid)

        # Auto-detect patterns if not provided
        if patterns is None:
            patterns = ['multi_tensor_adam', 'multi_tensor_l2norm', 'multi_tensor_scale',
                        'cleanup', 'ncclDevKernel']

        orphans = defaultdict(list)
        for e in self._events:
            if e.get('cat') != 'kernel' or e.get('ts') is None:
                continue
            eid = e.get('args', {}).get('External id')
            if eid is not None and eid in cpu_eids:
                continue  # matched, skip

            name = e.get('name', '')
            dur = e.get('dur', 0)
            for pattern in patterns:
                if pattern in name:
                    orphans[pattern].append(dur)
                    break

        # Sort descending
        for pattern in orphans:
            orphans[pattern] = sorted(orphans[pattern], reverse=True)

        self._orphan_kernels = dict(orphans)
        return self._orphan_kernels

    def detect_phases(self, path=None, profile='training', windows=None):
        """Phase boundary detection (训练/推理共用入口, 标记词表与策略分叉)。

        profile='training': fwd/bwd/optim 三相 (autograd 标记), 返回
            {'fwd_end_ts', 'bwd_end_ts', 'optim_start_ts', 'first_bwd_idx'}。
        profile='inference': prefill/decode 分相。windows 显式给定
            ([{'phase', 'start_ts', 'end_ts'}, ...]) 时直接采用 (双窗采集
            等外部定相); 否则自动: 周期采样标记 (top_k/multinomial/...) 的
            到达簇 = decode 步, 簇间显著超周期 (>3× 中位周期) 且含 kernel
            活动的 span = prefill。返回 {'profile', 'phases',
            'decode_boundaries', 'decode_steps', 'tpot_us_median',
            'markers', 'source'}; 无结构时返回 {}。
        """
        if path:
            self.load_events(path)
        if self._events is None:
            return {}
        if profile == 'inference':
            return self._detect_inference_phases(self._events, windows)
        return self._detect_training_phases(self._events)

    def _detect_training_phases(self, events):
        """FWD/BWD/OPTIM 相位边界 (标记表: TRAINING_PHASE_MARKERS)。"""
        # Build sorted CPU op timeline
        cpu_ops = sorted(
            [(e.get('ts', 0), e.get('name', '')) for e in events
             if e.get('cat') == 'cpu_op' and e.get('ts') is not None],
            key=lambda x: x[0]
        )

        # Find first backward op
        first_bwd_idx = None
        for i, (ts, name) in enumerate(cpu_ops):
            if any(m in name for m in TRAINING_PHASE_MARKERS['bwd_start']):
                first_bwd_idx = i
                break

        if first_bwd_idx is None:
            return {}

        first_bwd_ts = cpu_ops[first_bwd_idx][0]

        # Find last major backward op
        last_attn_bwd_ts = first_bwd_ts
        for i in range(first_bwd_idx, len(cpu_ops)):
            if TRAINING_PHASE_MARKERS['bwd_last_anchor'] in cpu_ops[i][1]:
                last_attn_bwd_ts = cpu_ops[i][0]

        # Find optimizer start: first record_param_comms after last backward
        # with no more backward ops in the next 20
        optim_start_ts = cpu_ops[-1][0]  # fallback
        for i in range(first_bwd_idx, len(cpu_ops)):
            ts, name = cpu_ops[i]
            if ts < last_attn_bwd_ts:
                continue
            if TRAINING_PHASE_MARKERS['optim_start'] in name:
                following = [cpu_ops[j][1] for j in range(i, min(i + 20, len(cpu_ops)))]
                has_bwd = any(any(m in n for m in
                                  TRAINING_PHASE_MARKERS['bwd_start'])
                              for n in following)
                if not has_bwd:
                    optim_start_ts = ts
                    break

        return {
            'fwd_end_ts': first_bwd_ts,
            'bwd_end_ts': optim_start_ts,
            'optim_start_ts': optim_start_ts,
            'first_bwd_idx': first_bwd_idx,
        }

    def _detect_inference_phases(self, events, windows):
        """prefill/decode 分相: 采样标记周期簇 = decode 步; 簇间超周期
        且含 kernel 的 span = prefill; windows 显式定相时直接采用。"""
        if windows:
            phases = sorted(
                ({'phase': w.get('phase'), 'start_ts': w['start_ts'],
                  'end_ts': w.get('end_ts')} for w in windows),
                key=lambda w: w['start_ts'])
            dec = [p['start_ts'] for p in phases if p.get('phase') == 'decode']
            return {'profile': 'inference', 'phases': phases,
                    'decode_boundaries': dec, 'decode_steps': len(dec),
                    'source': 'explicit_windows'}
        import bisect
        ts_list = []
        names = set()
        for e in events:
            if e.get('cat') not in ('cpu_op', 'kernel') or e.get('ts') is None:
                continue
            name = e.get('name') or ''
            if any(m in name.lower() for m in INFERENCE_DECODE_MARKERS):
                ts_list.append(e['ts'])
                names.add(name)
        if not ts_list:
            return {}
        clusters = _cluster_ts(sorted(ts_list))
        if not clusters:
            return {}
        boundaries = [c[0] for c in clusters]
        periods = [b - a for a, b in zip(boundaries, boundaries[1:])]
        med_p = statistics.median(periods) if periods else 0
        kernel_ts = sorted(e['ts'] for e in events
                           if e.get('cat') in ('kernel', 'gpu_memcpy')
                           and e.get('ts') is not None)
        phases = []
        for k, b in enumerate(boundaries):
            step_end = boundaries[k + 1] if k + 1 < len(boundaries) \
                else clusters[k][-1]
            trailing = step_end - clusters[k][-1]
            is_prefill_tail = (med_p and k + 1 < len(boundaries)
                               and trailing > med_p * 3)
            if is_prefill_tail:
                n_kernels = (bisect.bisect_left(kernel_ts, step_end)
                             - bisect.bisect_left(kernel_ts, clusters[k][-1]))
                is_prefill_tail = n_kernels > 0
            if is_prefill_tail:
                phases.append({'phase': 'decode', 'start_ts': b,
                               'end_ts': clusters[k][-1]})
                phases.append({'phase': 'prefill', 'start_ts': clusters[k][-1],
                               'end_ts': step_end})
            else:
                phases.append({'phase': 'decode', 'start_ts': b,
                               'end_ts': step_end})
        phases.sort(key=lambda p: p['start_ts'])
        return {'profile': 'inference', 'phases': phases,
                'decode_boundaries': boundaries,
                'decode_steps': len(boundaries),
                'tpot_us_median': med_p or None,
                'markers': sorted(names),
                'source': 'sampling_markers'}
