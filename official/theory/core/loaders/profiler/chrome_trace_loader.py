"""Unified Chrome Trace loader for PyTorch profiler output.

Wraps torch_loader to provide a clean, well-documented interface for
loading and analysing PyTorch profiler trace files (.json / .json.gz).

The PyTorch profiler outputs Chrome trace format (also used by Chrome
DevTools and the standard ``torch.profiler`` export).  This loader
abstracts the low-level event-walking logic so callers can focus on
per-op durations, orphan kernels, and phase boundaries.

Usage::

    from theory.core.loaders.profiler.chrome_trace_loader import ChromeTraceLoader

    ctl = ChromeTraceLoader()
    events  = ctl.load("rank-0.json.gz")
    op_durs = ctl.get_op_durations("rank-0.json.gz")
    orphans = ctl.get_orphan_kernels("rank-0.json.gz")
    phases  = ctl.detect_phases("rank-0.json.gz")
"""
from __future__ import annotations

import os
from collections import defaultdict
from typing import Dict, List, Optional

from theory.core.loaders.profiler.torch_loader import (
    Loader as TorchLoader,
    load_trace_events,
)


class ChromeTraceLoader:
    """Unified loader for PyTorch profiler (Chrome trace) output.

    All methods accept an optional *path* on first call; subsequent calls
    reuse cached results unless *path* changes.
    """

    def __init__(self) -> None:
        self._loader = TorchLoader()
        self._events: Optional[list] = None
        self._path: Optional[str] = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_loaded(self, path: Optional[str] = None) -> list:
        """Load events from *path* if not already cached."""
        if path and path != self._path:
            self._path = path
            self._events = load_trace_events(path)
            self._loader = TorchLoader()
            self._loader.load_events(path)
        if self._events is None and path:
            self._events = load_trace_events(path)
            self._loader.load_events(path)
            self._path = path
        return self._events or []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self, path: str) -> list:
        """Load and return the raw trace events list.

        Args:
            path: Path to ``.json`` or ``.json.gz`` trace file.

        Returns:
            List of event dicts (each has ``cat``, ``name``, ``ts``, ``dur``, etc.)
        """
        return self._ensure_loaded(path)

    def get_op_durations(self, path: Optional[str] = None) -> Dict[str, List[float]]:
        """Build per-CPU-op kernel duration list.

        Each CPU op is correlated to its GPU kernels via the ``External id``
        field.  Multi-kernel ops have their kernel durations summed per
        instance.

        Returns:
            ``{cpu_op_name: [total_kernel_dur_per_instance, ...]}``
        """
        self._ensure_loaded(path)
        return self._loader.get_op_durations(path)

    def get_orphan_kernels(
        self,
        path: Optional[str] = None,
        patterns: Optional[List[str]] = None,
    ) -> Dict[str, List[float]]:
        """Find GPU kernels without a matching CPU op (External id).

        Useful for detecting ops that bypass the standard PyTorch
        profiler correlation (e.g. ``multi_tensor_adam`` fused kernels).

        Args:
            patterns: Substrings to group by.  Auto-detected if ``None``.

        Returns:
            ``{pattern: [durations sorted descending]}``
        """
        self._ensure_loaded(path)
        return self._loader.get_orphan_kernels(path, patterns)

    def detect_phases(self, path: Optional[str] = None, profile: str = 'training',
                      windows: Optional[list] = None) -> dict:
        """Detect phase boundaries (training: FWD/BWD/OPTIM; inference: prefill/decode).

        Returns:
            training — ``{'fwd_end_ts': float, 'bwd_end_ts': float, 'optim_start_ts': float}``;
            inference — ``{'profile', 'phases', 'decode_boundaries', ...}``
            (explicit *windows* override auto-detection).
        """
        self._ensure_loaded(path)
        return self._loader.detect_phases(path, profile=profile, windows=windows)

    def get_step_busy_gaps(self, path: Optional[str] = None,
                           boundaries: Optional[list] = None,
                           profile: str = 'training') -> Optional[dict]:
        """Per-step GPU busy/gap — 训练 step 空泡与推理 decode 间隔共用件消费端。

        boundaries 缺省: training 走 ProfilerStep 注解步边界; inference 走
        detect_phases decode 边界 (采样标记周期簇)。单位 us (chrome trace)。
        返回 per_step_busy_gaps 结果或 None (无步结构)。
        """
        from theory.core.loaders.profiler.utils import per_step_busy_gaps

        events = self._ensure_loaded(path)
        if boundaries is None:
            if profile == 'inference':
                ph = self.detect_phases(path, profile='inference')
                boundaries = (ph or {}).get('decode_boundaries')
            else:
                boundaries = [s for _n, s, _e in
                               (self.detect_step_boundaries(path) or [])]
        boundaries = list(boundaries or [])
        if len(boundaries) < 2:
            return None
        kints = [(e['ts'], e['ts'] + e.get('dur', 0)) for e in events
                 if e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')
                 and e.get('ts') is not None]
        return per_step_busy_gaps(boundaries, kints)

    def get_segment_durations(self, path: Optional[str] = None,
                              vocab=None) -> dict:
        """Per-segment kernel totals for one trace file — 分相分段归属消费端。

        Returns: ``({segment: total_us}, n_kernels)`` (execute_context_* umbrella
        排除; join 链 External id → correlation 桥 → kernel 名兜底)。
        词表缺省 = profile_mapping.yaml segments 段 (SoT)。
        """
        from theory.core.loaders.profiler.segments import segment_totals
        events = self._ensure_loaded(path)
        return segment_totals(events, vocab=vocab)

    @staticmethod
    def collect_rank_windows(trace_src: str) -> list:
        """Multi-rank multi-window file grouping: [(win_tag, [rank_files])].

        文件名 rank<rank>.<tail> tail 序 = 窗序 (win0=prefill, win1=decode
        双窗约定); 窗内多 rank 供上层 per-rank 均值聚合。
        """
        from theory.core.loaders.profiler.segments import collect_rank_windows
        return collect_rank_windows(trace_src)

    def get_event_stats(self, path: Optional[str] = None) -> dict:
        """Return summary statistics about the trace.

        Returns:
            ``{'total_events': int, 'by_category': dict, 'cpu_ops': int, 'kernels': int}``
        """
        events = self._ensure_loaded(path)
        cats = defaultdict(int)
        for e in events:
            cats[e.get("cat", "unknown")] += 1
        return {
            "total_events": len(events),
            "by_category": dict(cats),
            "cpu_ops": cats.get("cpu_op", 0),
            "kernels": cats.get("kernel", 0),
        }

    # ------------------------------------------------------------------
    # Dataloader / inter-step gap analysis
    # ------------------------------------------------------------------

    def detect_step_boundaries(self, path: Optional[str] = None) -> list:
        """Detect training step boundaries from profiler annotations.

        Looks for ``ProfilerStep#N`` user_annotation events.  Falls back to
        ``DataLoader.__next__`` / ``Optimizer.step`` patterns if no step markers.

        Returns:
            ``[(step_name, start_ts, end_ts), ...]``
        """
        events = self._ensure_loaded(path)
        step_markers = [
            e for e in events
            if e.get("cat") == "user_annotation"
            and "ProfilerStep" in e.get("name", "")
        ]
        if step_markers:
            return [(e["name"], e["ts"], e["ts"] + e.get("dur", 0)) for e in step_markers]
        # Fallback: use DataLoader.__next__ as step-start markers
        dl_markers = sorted(
            [e for e in events
             if e.get("cat") == "user_annotation"
             and "DataLoader" in e.get("name", "")],
            key=lambda x: x["ts"],
        )
        if len(dl_markers) < 2:
            return []
        result = []
        for i in range(len(dl_markers)):
            start = dl_markers[i]["ts"]
            end = dl_markers[i + 1]["ts"] if i + 1 < len(dl_markers) else start + dl_markers[i].get("dur", 0)
            result.append((dl_markers[i]["name"], start, end))
        return result

    def measure_gpu_gaps(self, path: Optional[str] = None, threshold_us: float = 1000) -> list:
        """Find GPU idle gaps between consecutive kernels.

        Args:
            threshold_us: Minimum gap duration to report (default 1ms).

        Returns:
            ``[(gap_us, gap_start_ts, gap_end_ts), ...]`` sorted descending.
        """
        events = self._ensure_loaded(path)
        kernels = sorted(
            [e for e in events if e.get("cat") == "kernel" and e.get("ts") is not None],
            key=lambda x: x["ts"],
        )
        gaps = []
        for i in range(1, len(kernels)):
            prev_end = kernels[i - 1]["ts"] + kernels[i - 1].get("dur", 0)
            curr_start = kernels[i]["ts"]
            gap = curr_start - prev_end
            if gap > threshold_us:
                gaps.append((gap, prev_end, curr_start))
        return sorted(gaps, reverse=True)

    def get_gpu_utilization(self, path: Optional[str] = None) -> dict:
        """Compute GPU busy / idle / total span.

        Returns:
            ``{'busy_us': float, 'idle_us': float, 'total_span_us': float, 'busy_ratio': float}``
        """
        events = self._ensure_loaded(path)
        kernels = [e for e in events if e.get("cat") == "kernel" and e.get("ts") is not None]
        if not kernels:
            return {"busy_us": 0, "idle_us": 0, "total_span_us": 0, "busy_ratio": 0}
        kernels.sort(key=lambda x: x["ts"])
        busy = sum(k.get("dur", 0) for k in kernels)
        span = kernels[-1]["ts"] + kernels[-1].get("dur", 0) - kernels[0]["ts"]
        idle = span - busy
        return {
            "busy_us": busy,
            "idle_us": idle,
            "total_span_us": span,
            "busy_ratio": busy / span if span > 0 else 0,
        }

    def get_dataloader_time(self, path: Optional[str] = None) -> dict:
        """Measure dataloader time from user_annotation events.

        Returns:
            ``{'total_us': float, 'num_calls': int, 'per_call_us': [float], 'names': [str]}``
        """
        events = self._ensure_loaded(path)
        dl_events = sorted(
            [e for e in events
             if e.get("cat") == "user_annotation"
             and "DataLoader" in e.get("name", "")],
            key=lambda x: x["ts"],
        )
        if not dl_events:
            return {"total_us": 0, "num_calls": 0, "per_call_us": [], "names": []}
        durs = [e.get("dur", 0) for e in dl_events]
        return {
            "total_us": sum(durs),
            "num_calls": len(durs),
            "per_call_us": durs,
            "names": [e["name"] for e in dl_events],
        }

    def get_gap_breakdown(self, path: Optional[str] = None, threshold_us: float = 1000) -> list:
        """For each GPU gap, find CPU ops running during that gap.

        Returns:
            ``[(gap_us, gap_start, gap_end, [(cpu_op_name, dur), ...]), ...]``
        """
        events = self._ensure_loaded(path)
        gaps = self.measure_gpu_gaps(path, threshold_us)
        if not gaps:
            return []
        cpu_ops = sorted(
            [e for e in events if e.get("cat") == "cpu_op" and e.get("ts") is not None],
            key=lambda x: x["ts"],
        )
        result = []
        for gap_us, gap_start, gap_end in gaps:
            overlap_ops = []
            for op in cpu_ops:
                op_end = op["ts"] + op.get("dur", 0)
                if op["ts"] >= gap_end:
                    break
                if op_end > gap_start and op["ts"] < gap_end:
                    overlap_us = min(op_end, gap_end) - max(op["ts"], gap_start)
                    overlap_ops.append((op["name"], overlap_us))
            # Sum by op name
            from collections import Counter
            name_totals = Counter()
            for name, dur in overlap_ops:
                name_totals[name] += dur
            top_ops = name_totals.most_common(5)
            result.append((gap_us, gap_start, gap_end, top_ops))
        return result

    # ------------------------------------------------------------------
    # Deep-dive: backward gap & sync-wait analysis
    # ------------------------------------------------------------------

    def analyze_backward_gap(
        self, path: Optional[str] = None,
        op_pattern: str = "Backward",
        min_dur_us: float = 100000,
    ) -> list:
        """Find long backward CPU ops and analyze their internal GPU timeline.

        For each backward op longer than *min_dur_us*, extracts:
        - GPU kernels inside (with inter-kernel gaps)
        - Streams used
        - GPU busy ratio within the op's time range
        - Classification: compute-bound vs sync-wait

        Returns:
            ``[{
                'name': str, 'ts': float, 'dur_us': float,
                'gpu_kernels': int, 'gpu_busy_us': float, 'gpu_busy_ratio': float,
                'streams': [str], 'internal_gaps': [(gap_us, gap_start, gap_end), ...],
                'classification': 'compute' | 'sync_wait' | 'mixed',
            }, ...]``
        """
        events = self._ensure_loaded(path)
        backward_ops = [
            e for e in events
            if e.get("cat") == "cpu_op"
            and op_pattern in e.get("name", "")
            and e.get("dur", 0) > min_dur_us
        ]
        backward_ops.sort(key=lambda x: -x.get("dur", 0))
        results = []
        for be in backward_ops[:10]:
            start = be["ts"]
            end = be["ts"] + be.get("dur", 0)
            in_range = [
                e for e in events
                if e.get("ts") is not None and start <= e["ts"] < end
            ]
            gpu_kernels = sorted(
                [e for e in in_range
                 if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")],
                key=lambda x: x["ts"],
            )
            gpu_busy = sum(k.get("dur", 0) for k in gpu_kernels)
            streams = sorted(set(
                f"dev{e.get('args', {}).get('device', '?')}_str{e.get('args', {}).get('stream', '?')}"
                for e in gpu_kernels
            ))
            internal_gaps = []
            for i in range(1, len(gpu_kernels)):
                prev_end = gpu_kernels[i - 1]["ts"] + gpu_kernels[i - 1].get("dur", 0)
                gap = gpu_kernels[i]["ts"] - prev_end
                if gap > 1000:
                    internal_gaps.append((gap, prev_end, gpu_kernels[i]["ts"]))
            ratio = gpu_busy / (end - start) if (end - start) > 0 else 0
            if ratio < 0.05:
                classification = "sync_wait"
            elif ratio > 0.80:
                classification = "compute"
            else:
                classification = "mixed"
            results.append({
                "name": be["name"],
                "ts": start,
                "dur_us": be.get("dur", 0),
                "gpu_kernels": len(gpu_kernels),
                "gpu_busy_us": gpu_busy,
                "gpu_busy_ratio": ratio,
                "streams": streams,
                "internal_gaps": sorted(internal_gaps, reverse=True)[:5],
                "classification": classification,
            })
        return results

    # ------------------------------------------------------------------
    # Nsys analysis (CSV-based)
    # ------------------------------------------------------------------

    @staticmethod
    def load_nsys_csv(nsys_csv_dir: str) -> dict:
        """Load nsys stats CSV outputs produced by nsys_loader.process_nsys_rep.

        Args:
            nsys_csv_dir: Directory containing *_aten_op_list.csv,
                          *_nvtx_kern_sum.csv, *_nvtx_gpu_proj_trace.csv

        Returns:
            {'aten_op_list': list[dict], 'nvtx_kern_sum': list[dict],
             'nvtx_gpu_proj_trace': list[dict]}
        """
        import csv as _csv
        results = {}
        for suffix in ("aten_op_list", "nvtx_kern_sum", "nvtx_gpu_proj_trace"):
            path = None
            for f in os.listdir(nsys_csv_dir):
                if f.endswith(f"_{suffix}.csv"):
                    path = os.path.join(nsys_csv_dir, f)
                    break
            if path is None:
                continue
            rows = []
            with open(path) as fh:
                reader = _csv.DictReader(fh)
                for row in reader:
                    rows.append(row)
            results[suffix] = rows
        return results

    @staticmethod
    def nsys_op_summary(nsys_csv_dir: str, top_n: int = 20) -> list:
        """Get top-N ops by total time from nsys aten_op_list CSV.

        Returns:
            [(op_name, total_ns, instances, avg_ns), ...] sorted by total descending
        """
        data = ChromeTraceLoader.load_nsys_csv(nsys_csv_dir)
        ops = data.get("aten_op_list", [])
        result = []
        for row in ops:
            name = row.get("Range", "")
            total = int(float(row.get("Total Time (ns)", 0)))
            inst = int(row.get("Instances", 0))
            avg = int(float(row.get("Avg (ns)", 0)))
            result.append((name, total, inst, avg))
        return sorted(result, key=lambda x: -x[1])[:top_n]

    @staticmethod
    def nsys_nvtx_kern_summary(nsys_csv_dir: str, top_n: int = 20) -> list:
        """Get top-N NVTX ranges by GPU kernel time.

        Returns:
            [(nvtx_range, total_ns, kern_count, top_kernel), ...]
        """
        data = ChromeTraceLoader.load_nsys_csv(nsys_csv_dir)
        rows = data.get("nvtx_kern_sum", [])
        agg = {}
        for row in rows:
            nvtx = row.get("NVTX Range", "")
            total = int(float(row.get("Total Time (ns)", 0)))
            kern = row.get("Kernel Name", "")
            if nvtx not in agg:
                agg[nvtx] = {"total": 0, "kernels": {}, "count": 0}
            agg[nvtx]["total"] += total
            agg[nvtx]["count"] += 1
            if kern not in agg[nvtx]["kernels"]:
                agg[nvtx]["kernels"][kern] = 0
            agg[nvtx]["kernels"][kern] += total
        result = []
        for nvtx, info in agg.items():
            top_kern = max(info["kernels"].items(), key=lambda x: x[1]) if info["kernels"] else ("", 0)
            result.append((nvtx, info["total"], info["count"], top_kern[0]))
        return sorted(result, key=lambda x: -x[1])[:top_n]

    @staticmethod
    def nsys_gpu_gap_analysis(nsys_csv_dir: str, threshold_ns: int = 1_000_000) -> list:
        """Analyze GPU gaps from nsys nvtx_gpu_proj_trace CSV.

        Finds gaps between consecutive GPU kernel projections.

        Returns:
            [(gap_ns, prev_op, next_op), ...] sorted by gap descending
        """
        data = ChromeTraceLoader.load_nsys_csv(nsys_csv_dir)
        rows = data.get("nvtx_gpu_proj_trace", [])
        gpu_rows = [r for r in rows if int(r.get("NumGPUOps", 0) or 0) > 0]
        gpu_rows.sort(key=lambda r: int(float(r.get("Projected Start (ns)", 0) or 0)))
        gaps = []
        for i in range(1, len(gpu_rows)):
            prev_end = int(float(gpu_rows[i - 1].get("Projected Start (ns)", 0) or 0)) + int(
                float(gpu_rows[i - 1].get("Projected Duration (ns)", 0) or 0)
            )
            curr_start = int(float(gpu_rows[i].get("Projected Start (ns)", 0) or 0))
            gap = curr_start - prev_end
            if gap > threshold_ns:
                gaps.append((
                    gap,
                    gpu_rows[i - 1].get("Name", "")[:60],
                    gpu_rows[i].get("Name", "")[:60],
                ))
        return sorted(gaps, key=lambda x: -x[0])[:20]

    def detect_sync_waits(
        self, path: Optional[str] = None,
        gap_threshold_us: float = 100000,
    ) -> list:
        """Detect NCCL/CUDA sync-wait patterns during GPU idle gaps.

        Looks for ``cudaEventQuery`` polling (busy-wait) during GPU idle
        periods — classic signature of NCCL collective barrier waits.

        Returns:
            ``[{
                'gap_us': float, 'gap_start': float, 'gap_end': float,
                'polling_threads': int, 'cudaEventQuery_count': int,
                'cudaEventQuery_tids': [int],
                'other_cpu_ops': [(name, dur_us), ...],
                'classification': 'nccl_barrier' | 'cuda_sync' | 'unknown',
            }, ...]``
        """
        events = self._ensure_loaded(path)
        gaps = self.measure_gpu_gaps(path, gap_threshold_us)
        if not gaps:
            return []
        results = []
        for gap_us, gap_start, gap_end in gaps:
            in_range = [
                e for e in events
                if e.get("ts") is not None and gap_start <= e["ts"] < gap_end
                and e.get("cat") in ("cuda_runtime", "cuda_driver", "cpu_op")
            ]
            eq_events = [e for e in in_range if "cudaEventQuery" in e.get("name", "")]
            tids = sorted(set(e.get("tid", 0) for e in eq_events))
            other_ops = [
                (e["name"], e.get("dur", 0))
                for e in in_range
                if "cudaEventQuery" not in e.get("name", "")
                and e.get("dur", 0) > 0
            ]
            if len(eq_events) > 5 and len(tids) >= 2:
                classification = "nccl_barrier"
            elif any("cudaStreamSynchronize" in e.get("name", "") for e in in_range):
                classification = "cuda_sync"
            else:
                classification = "unknown"
            results.append({
                "gap_us": gap_us,
                "gap_start": gap_start,
                "gap_end": gap_end,
                "polling_threads": len(tids),
                "cudaEventQuery_count": len(eq_events),
                "cudaEventQuery_tids": tids,
                "other_cpu_ops": sorted(other_ops, key=lambda x: -x[1])[:5],
                "classification": classification,
            })
        return results
