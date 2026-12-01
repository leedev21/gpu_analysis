"""Inference/training phase-segment attribution — 分相分段归属共用件 (W2)。

词表 SoT = op/conf/profile_mapping.yaml 的 ``segments:`` 段 (custom-op 边界段
优先 + 名字兜底桶, 桶序即匹配序); 归因 join 链与 torch_loader.get_op_durations
同构 (External id → cpu_op, cuda_runtime correlation 桥), miss 走 kernel 名兜底。

训练/推理共用: 训练段归属走 cpu_op 名 (te::/aten::), 推理段走 engine
custom-op (vllm::/sglang); 本模块不含任何相位语义 — 相位切分见
torch_loader.detect_phases。
"""
import glob
import os
import re

import yaml

_VALID_KERNEL_CATS = {"kernel", "Kernel", "gpu_op"}
_UMBRELLA_PREFIX = "execute_context_"    # CUDA graph umbrella kernel, skip


def _default_vocab_path():
    from theory.core.utils import collection_path
    return os.path.join(collection_path(), 'op', 'conf', 'profile_mapping.yaml')


class SegmentVocab:
    """Segment 归属词表: custom_ops (op 名精确前缀, 归属优先) + fallback 桶
    (op 名 miss 后按 kernel 名, 桶序即 yaml 序 — attn 必须在 dense_gemm 前,
    GDN/FA kernel 名常含 cutlass/gemm 字样, 先归 attn 防桶污染)。"""

    def __init__(self, custom_ops, fallback, path=None):
        self.path = path
        self.custom_ops = [(seg, re.compile(pat, re.I))
                           for seg, pat in custom_ops]
        self.fallback = [(seg, re.compile(pat, re.I)) for seg, pat in fallback]

    @classmethod
    def load(cls, path=None):
        path = path or _default_vocab_path()
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        seg_cfg = data.get('segments') or {}
        custom_ops = [(e['segment'], e['pattern'])
                      for e in seg_cfg.get('custom_ops') or []]
        fallback = [(e['segment'], e['pattern'])
                    for e in seg_cfg.get('fallback') or []]
        if not custom_ops and not fallback:
            raise ValueError(f'no segments section in {path}')
        return cls(custom_ops, fallback, path=path)

    def segment_of(self, op_name, kernel_name=None):
        for seg, pat in self.custom_ops:
            if pat.search(op_name or ''):
                return seg
        for seg, pat in self.fallback:
            if pat.search(op_name or '') or pat.search(kernel_name or ''):
                return seg
        return 'other'


def segment_totals(events, vocab=None):
    """One trace file's events -> ({segment: total_kernel_us}, n_kernels)。

    Join 链: kernel.args['External id'] → cpu_op 名; 缺失时经
    cuda_runtime.args['correlation'→'External id'] 桥 (实测 ~97% 覆盖);
    双 miss 走 kernel 名兜底。execute_context_* (CUDA graph umbrella) 排除。
    """
    vocab = vocab or SegmentVocab.load()
    ext2op = {}
    corr2ext = {}
    for ev in events:                       # pass 1: id maps
        cat = ev.get('cat')
        if cat == 'cpu_op':
            ext = (ev.get('args') or {}).get('External id')
            if ext is not None:
                ext2op[ext] = ev.get('name', '')
        elif cat == 'cuda_runtime':
            a = ev.get('args') or {}
            c, x = a.get('correlation'), a.get('External id')
            if c is not None and x is not None:
                corr2ext[c] = x
    seg_us = {}
    n_k = 0
    for ev in events:                       # pass 2: kernels -> segments
        if ev.get('ph') != 'X' or ev.get('cat') not in _VALID_KERNEL_CATS:
            continue
        name = ev.get('name', '')
        if name.startswith(_UMBRELLA_PREFIX):
            continue
        dur = ev.get('dur', 0)
        if not dur:
            continue
        a = ev.get('args') or {}
        op_name = ext2op.get(a.get('External id'), '')
        if not op_name:
            c = a.get('correlation')
            if c is not None:
                op_name = ext2op.get(corr2ext.get(c), '')
        seg = vocab.segment_of(op_name, name)
        seg_us[seg] = seg_us.get(seg, 0.0) + dur
        n_k += 1
    return seg_us, n_k


def collect_rank_windows(trace_src):
    """trace path(s) -> [(window_tag, [rank_files])] — 多 rank 多窗分拣。

    文件名 rank<rank>.<tail> (.pt.trace.json[.gz]): 同 rank 按 tail 排序 = 窗序
    (win0=prefill, win1=decode — vllm_phase_prof 双窗产出约定); 单文件 =
    win0。窗内多 rank 供上层聚合 (per-rank 均值)。
    """
    if os.path.isfile(trace_src):
        files = [trace_src]
    else:
        files = sorted(glob.glob(os.path.join(trace_src, '*.pt.trace.json*')))
    by_rank = {}
    for fp in files:
        base = os.path.basename(fp)
        m = re.search(r'rank(\d+)\.(\d+)$', base.split('.pt.')[0]) \
            or re.search(r'rank(\d+)\.(\d+)\.', base)
        key = int(m.group(1)) if m else 0
        tail = m.group(2) if m else base
        by_rank.setdefault(key, []).append((tail, fp))
    win_files = {}
    for rank, lst in sorted(by_rank.items()):
        lst.sort()
        for idx, (_tail, fp) in enumerate(lst):
            win_files.setdefault(f'win{idx}', []).append(fp)
    return sorted(win_files.items())
