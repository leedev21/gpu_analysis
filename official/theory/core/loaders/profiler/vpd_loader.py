"""VPD (topsprof sqlite) loader — same normalized contract as nsys/torch loaders.

Reads the raw VPD tables and produces the theory-native structures:
  kernels:       [RuntimeOp] extended rows (correlation_id / api_name / api_start / rank)
  ops:           [RuntimeOp] host op intervals (cpu_kernel_origin when present,
                 else topstx op rows: torch_gcu ops / model annotations /
                 triton kernel wrappers / topsaten* API rows) with
                 torchtrace-style shapes
  sync_events:   [SyncEvent]  topsDeviceSynchronize / event synchronize rows
  memcpy_events: [MemcpyEvent] topsMemcpyAsync + Copy*Op rows

Table map (verified against real VPD, 457k kernels / 3M API rows):
  gcu_kernel_base_origin  name(string_ids), start/end/duration ns, correlation_id, dev_view_id
  gcu_kernel_detail_origin stream/device per kernel detail_index
  topstx_trace_base_origin host API rows; correlation_id; str_value = ApiTrace
                           text carrying tensor dims/strides/dtype
  cpu_kernel_origin        aten op intervals (only when --trace torch_gcu was on)
"""
import re
import sqlite3
from typing import Dict, List, Optional

from theory.core.common.op import MemcpyEvent, RuntimeOp, SyncEvent
from theory.core.loaders.bridge import LoaderBase, register_loader

_LAUNCH_APIS = ('topsLaunchKernel', 'topsLaunchKernelExC', 'topsLaunchCooperativeKernel',
                'topsModuleLaunchKernelEx')
_SYNC_APIS = ('topsDeviceSynchronize', 'topsEventSynchronize', 'topsStreamSynchronize')
_MEMCPY_API = 'topsMemcpyAsync'
# device-side copy ops (they carry correlation too on some captures)
_COPY_OPS = ('CopyOp', 'CopyLinearOp', 'CopyConvertOp', 'CopyGeneralOp', 'CopySliceOp')
# op-layer topstx domains (detail.domain → string_ids name):
# TopsFlame = torch op host trace (ApiTrace), triton = triton kernel wrappers.
# 注: TopsFlame 另有 ~42% 无 str_value 的外层包装行 (Mm/BlasGemm/BINARY_Add...,
# 与 *Op 行 1:1 嵌套且区间更大), 仅取带 ApiTrace 的内层行, 避免区间/计数翻倍。
_OP_DOMAINS = ('TopsFlame', 'triton')

_DTYPE_MAP = {
    'TOPSOP_DATA_F16': 'f16', 'TOPSOP_DATA_FP16': 'f16',
    'TOPSOP_DATA_BF16': 'bf16', 'TOPSOP_DATA_F32': 'fp32',
    'TOPSOP_DATA_FP32': 'fp32', 'TOPSOP_DATA_F64': 'fp64',
    'TOPSOP_DATA_I32': 'i32', 'TOPSOP_DATA_I64': 'i64', 'TOPSOP_DATA_I8': 'i8',
    'TOPSOP_DATA_U8': 'u8', 'TOPSOP_DATA_I16': 'i16', 'TOPSOP_DATA_BOOL': 'bool',
    'TOPSATEN_DATA_NONE': 'none',
}

_API_KEY = re.compile(r'^(\w+)(?:\s*\(\))? called:')
_FUNC = re.compile(r'(?:function|kernel)\s+(\w+)\s*\(\)\s*called:')
_LABEL = re.compile(r'^([A-Za-z_]\w*)\s*$')
_DIMS = re.compile(r'dims:\s*type=long;\s*value=\[([^\]]*)\]')
_STRIDES = re.compile(r'strides:\s*type=long;\s*value=\[([^\]]*)\]')
_DTYPE = re.compile(r'data_type:\s*type=\w+;\s*value=(\w+)')

# ApiTrace tensor labels that mark output tensors (everything else = input)
_OUT_LABELS = ('out', 'output', 'result', 'grad_input', 'intermediate_output')
# header func → theory trace-op name (default derivation: topsatenX → aten::x)
_FUNC_ALIAS = {
    'topsatenSoftmaxBackwardData': 'aten::_softmax_backward_data',
    'topsatenCopy': 'aten::copy_',
    'topsatenEmbeddingBackward': 'aten::embedding_dense_backward',
    'topsatenAddmmActivation': 'aten::addmm',
    'topsteBlasGemm': 'te::blas_gemm',
    'topsteFusedTopkWithScoreFunctionForward': 'gcu::FusedTopkWithScoreFuntionFwd',
    'topsteFusedTopkWithScoreFunctionBackward': 'gcu::FusedTopkWithScoreFuntionBwd',
    'topsteFusedScoreForMoeAuxLossForward': 'gcu::FusedScoreForMoeAuxLossForward',
}
# model-level annotation rows (topstx name wins over the ApiTrace header func:
# annotation rows may carry an inner api call's ApiTrace, e.g. a copy)
_ANNOTATIONS = {
    'DenseIndexerScoreRecompute', 'FusedScoreForMoeAuxLossForward',
    'FusedTopkWithScoreFuntionBwd', 'FusedTopkWithScoreFuntionFwd',
    'IndexerBackward', 'IndexerTopKOp', 'SparseAttnBackward',
    'SparseAttnScoreRecompute', 'fmSparsePrefillFwd', 'opSparseAttnBackward',
    'HadamardTransformOp',
}


def parse_apitrace(text: Optional[str]):
    """Parse an ApiTrace blob into (func, per-tensor torchtrace-style signatures).

    'function topsatenMm() called:' / 'kernel _x_gcu() called:' -> func name
    'data_type: TOPSOP_DATA_I32; rank: 1; dims: [4]; strides: [1]'
    -> (func, [{'label': 'lhs', 'dtype': 'i32', 'dims': [4], 'strides': [1]}])
    """
    if not text:
        return None, []
    func = None
    m = _FUNC.search(text)
    if m:
        func = m.group(1)
    out = []
    blocks = re.split(r'\n\s*\n', text) if text else []
    for block in blocks:
        # a block may itself contain the api header + several named tensors
        sub_blocks = re.split(r'\n(?=\S)', block)
        for sub in sub_blocks:
            # bare-identifier first line = tensor label (out / lhs / rhs / ...)
            label = None
            first = sub.strip().splitlines()[0].strip() if sub.strip() else ''
            if _LABEL.match(first):
                label = first
            dims = _DIMS.search(sub)
            strides = _STRIDES.search(sub)
            dtype = _DTYPE.search(sub)
            if dims and dtype:
                out.append({
                    'label': label,
                    'dtype': _DTYPE_MAP.get(dtype.group(1), dtype.group(1).lower()),
                    'dims': [int(x) for x in dims.group(1).split(',') if x.strip()],
                    'strides': ([int(x) for x in strides.group(1).split(',') if x.strip()]
                                if strides else []),
                })
    return func, out


def tensor_sig(t: Dict) -> str:
    """torchtrace standard form: <2x64x128xbf16>{strides, ...}"""
    shape = 'x'.join(str(d) for d in t['dims']) or 'scalar'
    s = t.get('strides') or [1]
    return f"<{shape}x{t['dtype']}>" + '{' + ', '.join(str(x) for x in s) + '}'


def theory_op_name(func: Optional[str], nm: str) -> Optional[str]:
    """header func / topstx name → theory trace-op name (aten::/te::/gcu::).

    Annotation rows keep their topstx name (the ApiTrace header may belong to
    an inner api call). triton rows return None (resolution needs the
    trace-yaml key set, see triton_candidates).
    """
    if nm.startswith('triton kernel:'):
        return None
    if nm in _ANNOTATIONS:
        return 'gcu::' + nm
    if func:
        if func in _FUNC_ALIAS:
            return _FUNC_ALIAS[func]
        if func.startswith('topsaten'):
            rest = func[len('topsaten'):]
            return 'aten::' + re.sub(r'(?<!^)(?=[A-Z])', '_', rest).lower()
        if func.startswith('topste'):
            rest = func[len('topste'):]
            return 'te::' + re.sub(r'(?<!^)(?=[A-Z])', '_', rest).lower()
    return 'gcu::' + nm


def triton_candidates(kernel_name: str) -> List[str]:
    """VPD triton kernel name → candidate theory trace-op names, best first.

    VPD: '_mla_rope_bwd_inplace_gcu' / '_make_chunk_sort_map_kernel_gcu' /
    '_hpb_fwd_gcu_kernel'; yaml: 'triton::_mla_rope_bwd_inplace_kernel' /
    'triton::_make_chunk_sort_map_kernel' / 'triton::_triton_hpb_fwd_kernel'.
    """
    base = re.sub(r'_gcu(_v\d+|_unroll|_vec)*$', '', kernel_name)
    cands = []
    for b in (base, base.lstrip('_')):
        for prefix in ('', '_triton_'):
            for suffix in ('_kernel', ''):
                cands.append('triton::' + prefix + b.lstrip('_') + suffix)
    seen = set()
    return [c for c in cands if not (c in seen or seen.add(c))]


@register_loader('vpd')
class Loader(LoaderBase):
    def __init__(self, cfg=None) -> None:
        self.cfg = cfg
        self.objs = {}

    def load(self, backend, cfg):
        path = cfg['path'] if isinstance(cfg, dict) else cfg.path
        data = self.parse_vpd(path)
        self.objs[path] = data
        return self.objs

    # ------------------------------------------------------------------
    # raw table access
    # ------------------------------------------------------------------
    def parse_vpd(self, path: str) -> Dict:
        conn = sqlite3.connect(path)
        try:
            strings = dict(conn.execute("SELECT id, value FROM string_ids"))
            # detail_index -> (thread_id, domain name): 线程作用域归因 + op 域过滤
            tx_detail = {}
            for (did, _t, _pid, tid, dom, _cat) in conn.execute(
                    "SELECT id, type, process_id, thread_id, domain, category "
                    "FROM topstx_trace_detail_origin"):
                tx_detail[did] = (tid, strings.get(dom, str(dom)))

            # 1) kernels -> extended RuntimeOp rows (need #1: kernel time + strong link)
            launch_by_corr = {}
            for corr, name, s, e, sv, didx in conn.execute(
                    "SELECT correlation_id, name, start_timestamp, end_timestamp, "
                    "str_value, detail_index FROM topstx_trace_base_origin"):
                if corr is None:
                    continue
                nm = strings.get(name, str(name))
                if nm in _LAUNCH_APIS:
                    launch_by_corr[corr] = (nm, s, e, sv,
                                            tx_detail.get(didx, (None, None))[0])

            kernels = []
            stream_by_detail = {r[0]: (r[1], r[2]) for r in conn.execute(
                "SELECT id, stream_id, device_id FROM gcu_kernel_detail_origin")}
            for (name_id, s, e, dur, corr, detail, dev_view) in conn.execute(
                    "SELECT name, start_timestamp, end_timestamp, duration_timestamp, "
                    "correlation_id, detail_index, dev_view_id "
                    "FROM gcu_kernel_base_origin ORDER BY start_timestamp"):
                kname = strings.get(name_id, str(name_id))
                stream_id = -1
                if detail in stream_by_detail:
                    stream_id = stream_by_detail[detail][0]
                api_name = api_start = api_tid = None
                if corr in launch_by_corr:
                    api_name, api_start, _ae, _sv, api_tid = launch_by_corr[corr]
                k = RuntimeOp([
                    kname, s, dur, dev_view, stream_id, dev_view,
                    f'{kname}', corr, api_name, api_start, dev_view,
                ])
                k.name = kname
                k.tid = api_tid   # launching thread (thread-scoped attribution)
                kernels.append(k)

            # 2) host op intervals (need #1/#2): cpu_kernel when present else topsaten*
            ops = []
            for (name_id, s, e, dur, pid) in conn.execute(
                    "SELECT name, start_timestamp, end_timestamp, duration_timestamp, process_id "
                    "FROM cpu_kernel_origin ORDER BY start_timestamp"):
                ops.append(RuntimeOp([strings.get(name_id, str(name_id)), s, dur,
                                      pid, -1, pid, '', None, None, None, None]))
            if not ops:
                # fallback: op-layer rows from topstx (ApiTrace inner rows).
                # Primary filter = detail domain (TopsFlame/triton); legacy name
                # heuristic only when the detail table is absent. Runtime API rows
                # (topsLaunchKernel / sync / memcpy) never carry ApiTrace.
                for (name_id, s, e, corr, sv, didx) in conn.execute(
                        "SELECT name, start_timestamp, end_timestamp, correlation_id, "
                        "str_value, detail_index FROM topstx_trace_base_origin "
                        "WHERE str_value IS NOT NULL ORDER BY start_timestamp"):
                    nm = strings.get(name_id, str(name_id))
                    tid, dom = tx_detail.get(didx, (None, None))
                    if tx_detail:
                        if dom not in _OP_DOMAINS:
                            continue
                    elif nm.startswith('tops') and not nm.startswith('topsaten'):
                        continue
                    tensors_func, tensors = parse_apitrace(sv)
                    ins = [t for t in tensors if t['label'] not in _OUT_LABELS]
                    outs = [t for t in tensors if t['label'] in _OUT_LABELS]
                    sig_in = ', '.join(tensor_sig(t) for t in ins)
                    sig_out = ', '.join(tensor_sig(t) for t in outs)
                    op = RuntimeOp([nm, s, e - s, 0, -1, 0, '', corr, None, None, None])
                    op.name = nm
                    op.tid = tid
                    op.desp = ', '.join(tensor_sig(t) for t in tensors)
                    op.tname = theory_op_name(tensors_func, nm)
                    op.triton_name = (nm.split(':', 1)[1]
                                      if nm.startswith('triton kernel:') else None)
                    op.sig_in = sig_in
                    op.sig_out = sig_out
                    ops.append(op)

            # 3) sync events (need #2/#3)
            sync_events = []
            for (name_id, s, e, corr, dv) in conn.execute(
                    "SELECT name, start_timestamp, end_timestamp, correlation_id, dev_view_id "
                    "FROM topstx_trace_base_origin ORDER BY start_timestamp"):
                nm = strings.get(name_id, str(name_id))
                if nm in _SYNC_APIS:
                    sync_events.append(SyncEvent(nm, s, e - s, rank=dv,
                                                 correlation_id=corr))

            # 4) memcpy events (need #3): API rows; direction from enum table if present
            dir_map = {}
            try:
                for r in conn.execute("SELECT * FROM enum_memcpy_oper"):
                    dir_map[r[0]] = str(r[-1])
            except sqlite3.Error:
                pass
            memcpy_events = []
            for (name_id, s, e, corr, dv) in conn.execute(
                    "SELECT name, start_timestamp, end_timestamp, correlation_id, dev_view_id "
                    "FROM topstx_trace_base_origin WHERE name IS NOT NULL "
                    "ORDER BY start_timestamp"):
                nm = strings.get(name_id, str(name_id))
                if nm == _MEMCPY_API or nm in _COPY_OPS:
                    memcpy_events.append(MemcpyEvent('D2D', s, e - s, rank=dv,
                                                     correlation_id=corr))

            return {
                'kernels': kernels,
                'ops': ops,
                'sync_events': sync_events,
                'memcpy_events': memcpy_events,
                'strings': strings,
            }
        finally:
            conn.close()
