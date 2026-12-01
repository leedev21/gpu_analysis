"""Nsys sqlite loader — same normalized contract as vpd/torch loaders.

Reads a raw `nsys export --type sqlite` database (e.g. ds-v4-profiling
ds-v4-flash-tp4ep4.sqlite: 3.2M NVTX / 539K kernels, vLLM inference with
record_shapes + custom vllm:: module ranges):

  NVTX_EVENTS (PushPop, inline text)   → ops (aten::/vllm::/compiled ranges;
        text carries 'sizes = [[...], ...]' input shapes → torchtrace sig)
  CUPTI_ACTIVITY_KIND_KERNEL           → kernels (correlationId joins the
        cudaLaunchKernel runtime row: api_start + globalTid lane)
  CUPTI_ACTIVITY_KIND_RUNTIME          → sync apis (cuda*Synchronize)
  CUPTI_ACTIVITY_KIND_MEMCPY           → memcpy events (bytes + direction)

Lane key = globalTid (thread-scoped attribution, same engine as VPD).
NVTX rows with negative timestamps (clock artifacts, rare) are dropped.
"""
import re
import sqlite3
from typing import Dict

from theory.core.common.op import MemcpyEvent, RuntimeOp, SyncEvent
from theory.core.loaders.bridge import LoaderBase, register_loader

_SYNC_APIS = ('cudaDeviceSynchronize', 'cudaStreamSynchronize',
              'cudaEventSynchronize', 'cudaStreamWaitEvent',
              'cudaEventRecord')


def _is_sync_api(name: str) -> bool:
    """nsys 新版 runtime API 名带版本后缀 (cudaEventSynchronize_v3020)。"""
    base = name.split('_v3')[0].split('_v2')[0]
    return base in _SYNC_APIS
# mempies direction enum (nsys ENUM_CUDA_MEMCPY_OPER): 0=Unknown 1=HtoH
# 2=HtoD 3=DtoH 4=DtoD 5=DtoA 6=AtoD 7=AtoA (names resolved via enum table
# when present; fallback = raw code)
_SIZES = re.compile(r'sizes\s*=\s*\[(\[[^\]]*\](?:,\s*\[[^\]]*\])*)\]')
_OP_ID = re.compile(r'op_id\s*=\s*(\d+)')


def parse_nvtx_text(text: str):
    """'aten::slice, op_id = 1973358, sizes = [[1024], [], []], ...'
    → (name, sig_in, op_id)."""
    if not text:
        return None, '', None
    head = text.split(',', 1)
    name = head[0].strip()
    sizes = _SIZES.search(text)
    sig = ''
    if sizes:
        dims_list = re.findall(r'\[([^\]]*)\]', sizes.group(1))
        parts = []
        for dims in dims_list:
            d = dims.replace(' ', '')
            parts.append(f"<{d.replace(',', 'x') or 'scalar'}>")
        sig = ', '.join(parts)
    oid = _OP_ID.search(text)
    return name, sig, (int(oid.group(1)) if oid else None)


@register_loader('nsys_sqlite')
class Loader(LoaderBase):
    def __init__(self, cfg=None) -> None:
        self.cfg = cfg
        self.objs = {}

    def load(self, backend, cfg):
        path = cfg['path'] if isinstance(cfg, dict) else cfg.path
        data = self.parse_nsys(path)
        self.objs[path] = data
        return self.objs

    def parse_nsys(self, path: str) -> Dict:
        conn = sqlite3.connect(path)
        try:
            strings = dict(conn.execute('SELECT id, value FROM StringIds'))

            # 1) launch apis: correlation → (start, globalTid)
            launch_by_corr = {}
            for corr, s, tid in conn.execute(
                    "SELECT r.correlationId, r.start, r.globalTid "
                    "FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
                    "JOIN StringIds s ON r.nameId = s.id "
                    "WHERE s.value LIKE 'cudaLaunch%'"):
                if corr is not None:
                    launch_by_corr[corr] = (s, tid)

            # 2) kernels → extended RuntimeOp rows
            kernels = []
            for (name_id, s, e, corr, dev, stream) in conn.execute(
                    "SELECT demangledName, start, end, correlationId, "
                    "deviceId, streamId FROM CUPTI_ACTIVITY_KIND_KERNEL"):
                kname = strings.get(name_id, str(name_id))
                api_start = api_tid = None
                if corr in launch_by_corr:
                    api_start, api_tid = launch_by_corr[corr]
                k = RuntimeOp([kname, s, e - s, dev, stream, dev,
                               f'{kname}', corr, None, api_start, dev])
                k.name = kname
                k.tid = api_tid
                kernels.append(k)

            # 3) ops: NVTX PushPop ranges (inline text, lane = globalTid)
            ops = []
            for (s, e, text, tid) in conn.execute(
                    "SELECT start, end, text, globalTid FROM NVTX_EVENTS "
                    "WHERE eventType = 59 AND text IS NOT NULL AND start >= 0"):
                name, sig, _oid = parse_nvtx_text(text)
                op = RuntimeOp([name, s, e - s, 0, -1, 0, '', None,
                                None, None, None])
                op.name = name
                op.tid = tid
                op.desp = sig
                op.tname = name
                op.sig_in = sig
                op.sig_out = ''
                ops.append(op)

            # 4) sync events (runtime apis; name may carry _vNNNN suffix)
            sync_events = []
            for (nm_id, s, e, tid) in conn.execute(
                    "SELECT r.nameId, r.start, r.end, r.globalTid "
                    "FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
                    "JOIN StringIds s ON r.nameId = s.id"):
                nm = strings.get(nm_id, '')
                if _is_sync_api(nm):
                    sync_events.append(SyncEvent(
                        nm, s, e - s, rank=None, correlation_id=None))
                    sync_events[-1].tid = tid

            # 5) memcpy events (bytes + direction from enum table when present)
            dir_map = {}
            try:
                for row in conn.execute(
                        'SELECT id, name FROM ENUM_CUDA_MEMCPY_OPER'):
                    dir_map[row[0]] = str(row[1])
            except sqlite3.Error:
                pass
            memcpy_events = []
            try:
                cols = [r[1] for r in conn.execute(
                    'PRAGMA table_info(CUPTI_ACTIVITY_KIND_MEMCPY)')]
                has_bytes = 'bytes' in cols
                for row in conn.execute(
                        'SELECT start, end, bytes, copyKind '
                        'FROM CUPTI_ACTIVITY_KIND_MEMCPY'):
                    s, e, b, ck = row
                    memcpy_events.append(MemcpyEvent(
                        dir_map.get(ck, f'copy{ck}'), s, e - s,
                        size_bytes=b if has_bytes else None, rank=None))
            except sqlite3.Error:
                pass

            return {
                'kernels': kernels,
                'ops': ops,
                'sync_events': sync_events,
                'memcpy_events': memcpy_events,
                'strings': strings,
            }
        finally:
            conn.close()
