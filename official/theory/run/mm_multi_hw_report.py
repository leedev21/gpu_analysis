#!/usr/bin/env python
#
# Copyright 2024 Enflame. All Rights Reserved.
#
"""Wide-table multi-HW readout + theory reports (aten::mm, IO, unary 1D, flash-attn FA)."""

from __future__ import annotations

import io
import os
import tempfile
from collections import defaultdict
from contextlib import redirect_stdout
from typing import Callable, Dict, List, Optional, Tuple, Union

from theory.core.utils.op_exec import (
    UNARY_1D_IO_PAIR_BUNDLE_ORDER,
    OpExecutor,
    op_efficiency,
    run_op,
)
from theory.core.utils.report_generator import ReportGenerator

# Display name -> readout log HW prefix (basename before first _)
_HW_ORDER: Tuple[Tuple[str, str], ...] = (
    ("GC400", "GCU400"),
    ("H20", "H20SXM"),
    ("A100", "A100PCIE"),
    ("H100", "H100PCIE"),
)


def _ratio(numer: float, denom: float) -> Union[float, str]:
    if denom == 0:
        return "N/A"
    return round(float(numer) / float(denom), 4)


def _ratio_pair(
    numer: Union[float, str], denom: Union[float, str]
) -> Union[float, str]:
    """Like ``_ratio`` but returns ``N/A`` when either operand is missing (e.g. no readout for that HW)."""
    if numer == "N/A" or denom == "N/A":
        return "N/A"
    try:
        return _ratio(float(numer), float(denom))
    except (TypeError, ValueError):
        return "N/A"


def _flops_efficiency_percent(eff: dict) -> float:
    fu = eff.get("flops_utilization", 0.0)
    if isinstance(fu, dict):
        fu = fu.get("2D", fu.get("base", next(iter(fu.values()), 0.0)))
    return round(float(fu) * 100, 2)


def _io_efficiency_percent(eff: dict) -> float:
    iu = eff.get("io_utilization", 0.0)
    if isinstance(iu, dict):
        iu = iu.get("base", next(iter(iu.values()), 0.0))
    return round(float(iu) * 100, 2)


def _flops_1d_efficiency_percent_from_eff(eff: dict) -> float:
    """Map ``op_efficiency`` ``flops_utilization`` to a single percentage (1D-bound vs mixed dict)."""
    flu = eff.get("flops_utilization", 0.0)
    if isinstance(flu, dict):
        if "1D" in flu:
            return round(float(flu["1D"]) * 100, 2)
        if "base" in flu:
            return round(float(flu["base"]) * 100, 2)
        acc = 0.0
        for k in ("1D", "SFU", "2D"):
            if k in flu:
                acc += float(flu[k])
        if acc > 0:
            return round(acc * 100, 2)
        if len(flu) == 1:
            return round(float(next(iter(flu.values()))) * 100, 2)
        return 0.0
    return round(float(flu) * 100, 2)


def _quiet_op_efficiency_dict(
    hw: str, op_name: str, input_shape: list, duration_us: float
) -> dict:
    buf = io.StringIO()
    with redirect_stdout(buf):
        return op_efficiency(hw, op_name, input_shape, duration_us, upper_bound=False)


def _quiet_run_op_theory(hw: str, op_name: str, input_shape: list) -> float:
    buf = io.StringIO()
    with redirect_stdout(buf):
        out = run_op(hw, op_name, input_shape, upper_bound=False)
    return round(float(out["latency"]), 2)


def _quiet_op_efficiency_metric(
    hw: str, op_name: str, input_shape: list, duration_us: float, metric: str
) -> float:
    buf = io.StringIO()
    with redirect_stdout(buf):
        eff = op_efficiency(hw, op_name, input_shape, duration_us, upper_bound=False)
    if metric == "flops":
        return _flops_efficiency_percent(eff)
    if metric == "io":
        return _io_efficiency_percent(eff)
    raise ValueError(f"unknown metric {metric!r}")


def _io_info_column_order(keys) -> List[str]:
    preferred = [
        "M",
        "N",
        "K",
        "Z",
        "input_shape",
        "_tensor",
        "_tensor_1",
        "_val",
        "eps",
        "zero_centered_gamma",
        "dtype",
    ]
    ks = set(keys)
    return [k for k in preferred if k in ks] + sorted(k for k in ks if k not in preferred)


def _hw_codes() -> List[str]:
    return [code for _, code in _HW_ORDER]


def _scan_io_rows_by_op(input_dir: str) -> Dict[str, Dict[str, Dict[tuple, dict]]]:
    """op_name -> hw_code -> row_key -> meta (input_shape, duration_min, op_info)."""
    ex = OpExecutor()
    out: Dict[str, Dict[str, Dict[tuple, dict]]] = defaultdict(lambda: defaultdict(dict))
    for hw, op_name, input_shape, duration_min, _dtype, key, op_info in ex.iter_io_op_forward_rows(
        input_dir
    ):
        out[op_name][hw][key] = {
            "input_shape": input_shape,
            "duration_min": round(duration_min, 2),
            "op_info": op_info,
        }
    return {op: dict(hmap) for op, hmap in out.items()}


def _scan_unary_1d_io_rows_by_op(input_dir: str) -> Dict[str, Dict[str, Dict[tuple, dict]]]:
    """Like ``_scan_io_rows_by_op`` but only ``UNARY_1D_IO_REPORT_OPS`` (silu/div/cos/sin/sigmoid)."""
    ex = OpExecutor()
    out: Dict[str, Dict[str, Dict[tuple, dict]]] = defaultdict(lambda: defaultdict(dict))
    for hw, op_name, input_shape, duration_min, _dtype, key, op_info in ex.iter_unary_1d_io_op_forward_rows(
        input_dir
    ):
        out[op_name][hw][key] = {
            "input_shape": input_shape,
            "duration_min": round(duration_min, 2),
            "op_info": op_info,
        }
    return {op: dict(hmap) for op, hmap in out.items()}


def _common_keys_across_hw(by_hw: Dict[str, Dict[tuple, dict]]) -> set:
    codes = _hw_codes()
    common = None
    for code in codes:
        ks = set(by_hw.get(code, {}).keys())
        common = ks if common is None else (common & ks)
    return common or set()


def _nonempty_hw_codes(by_hw: Dict[str, Dict[tuple, dict]]) -> List[str]:
    """Hardware codes that have at least one readout row (order preserved from ``_HW_ORDER``)."""
    return [code for _, code in _HW_ORDER if by_hw.get(code)]


def _common_keys_across_nonempty_hw(by_hw: Dict[str, Dict[tuple, dict]]) -> set:
    """Intersection of row keys only across **non-empty** hardware maps (missing HW ignored)."""
    nonempty = _nonempty_hw_codes(by_hw)
    if not nonempty:
        return set()
    common = None
    for code in nonempty:
        ks = set(by_hw[code].keys())
        common = ks if common is None else (common & ks)
    return common or set()


def _union_keys_across_hw(by_hw: Dict[str, Dict[tuple, dict]]) -> set:
    u: set = set()
    for code in _hw_codes():
        u |= set(by_hw.get(code, {}).keys())
    return u


def _fa_ref_meta_for_key(by_hw: Dict[str, Dict[tuple, dict]], key: tuple) -> dict:
    """Prefer GCU400, then H20, … for identity columns when a key is missing on some HW."""
    for code in _hw_codes():
        if key in by_hw.get(code, {}):
            return by_hw[code][key]
    raise KeyError(key)


def _safe_op_file_tag(op_name: str) -> str:
    return op_name.replace("::", "_")


def _column_order(op_info: List[str], metric_col: str) -> List[str]:
    cols = list(op_info)
    for short, _ in _HW_ORDER:
        cols += [
            f"{short}_duration_min(us)",
            f"{short}_theory_latency(us)",
            f"{short}_{metric_col}",
        ]
        if short == "H20":
            cols += [
                "GCU400 vs H20",
                "GCU400 vs H20(theory)",
            ]
    return cols


def _column_order_io_1d_duplex(op_info: List[str]) -> List[str]:
    """Per-HW: duration, theory, flops_1D_efficiency, io_efficiency, then GCU400 vs H20 after H20."""
    cols = list(op_info)
    for short, _ in _HW_ORDER:
        cols += [
            f"{short}_duration_min(us)",
            f"{short}_theory_latency(us)",
            f"{short}_flops_1D_efficiency(%)",
            f"{short}_io_efficiency(%)",
        ]
        if short == "H20":
            cols += [
                "GCU400 vs H20",
                "GCU400 vs H20(theory)",
            ]
    return cols


def _collect_mm_by_hw(input_dir: str) -> Dict[str, Dict[tuple, dict]]:
    executor = OpExecutor()
    by_hw: Dict[str, Dict[tuple, dict]] = {}
    for (
        hw,
        input_shape,
        duration_min,
        dtype,
        m,
        k,
        n,
        t0,
        t1,
    ) in executor.iter_aten_mm_forward_rows(input_dir):
        key = (m, k, n, dtype)
        by_hw.setdefault(hw, {})[key] = {
            "input_shape": input_shape,
            "duration_min": round(duration_min, 2),
            "M": m,
            "K": k,
            "N": n,
            "_tensor": t0,
            "_tensor_1": t1,
            "dtype": dtype,
        }
    return by_hw


def _write_io_multi_hw_table(
    by_hw: Dict[str, Dict[tuple, dict]],
    output_log: str,
    op_name: str,
    name: str,
) -> str:
    common = _common_keys_across_hw(by_hw)
    if not common:
        raise SystemExit(
            f"No common rows across GCU400/H20SXM/A100PCIE/H100PCIE for {op_name!r}."
        )
    hc0 = _hw_codes()[0]
    union_keys = set()
    for k in common:
        union_keys |= set(by_hw[hc0][k]["op_info"].keys())
    op_info_cols = _io_info_column_order(union_keys)

    def row_builder(key, by_hw_, hw_codes_):
        info = by_hw_[hw_codes_[0]][key]["op_info"]
        return {c: info.get(c, "N/A") for c in op_info_cols}

    return _write_multi_hw_log(
        by_hw=by_hw,
        output_log=output_log,
        name=name,
        op_name=op_name,
        metric="io",
        metric_col="io_efficiency(%)",
        metric_label="io_efficiency",
        op_info=op_info_cols,
        preamble_metric_line=(
            "io_efficiency(%) = op_efficiency(..., upper_bound=False) io_utilization * 100"
        ),
        row_builder=row_builder,
        column_order_fn=lambda: _column_order(op_info_cols, "io_efficiency(%)"),
        no_rows_msg="No common IO rows across all four hardware profiles.",
    )


def write_io_op_multi_hw_log(
    input_dir: str,
    output_log: str,
    op_name: str,
    name: Optional[str] = None,
) -> str:
    """Wide table for one IO op (``IO_CALIBRATION_OPS``); ``io_efficiency(%)`` from ``op_efficiency``."""
    idx = _scan_io_rows_by_op(input_dir)
    if op_name not in idx:
        raise SystemExit(f"No IO readout rows for {op_name!r} under {input_dir!r}.")
    by_hw = {code: idx[op_name].get(code, {}) for _, code in _HW_ORDER}
    return _write_io_multi_hw_table(
        by_hw,
        output_log,
        op_name,
        name or f"{op_name} multi-HW (readout + theory recompute)",
    )


def write_all_io_ops_multi_hw_logs(
    input_dir: str,
    output_dir: str,
    suffix: str = "2026_Q2",
) -> List[str]:
    """Emit one ``.log`` per IO op that has a non-empty four-way row intersection."""
    idx = _scan_io_rows_by_op(input_dir)
    os.makedirs(output_dir, exist_ok=True)
    paths: List[str] = []
    for op_name in sorted(idx.keys()):
        by_hw = {code: idx[op_name].get(code, {}) for _, code in _HW_ORDER}
        if not _common_keys_across_hw(by_hw):
            print(
                f"[io_multi_hw] skip {op_name!r}: no common row keys on all four hardware profiles"
            )
            continue
        fn = f"io_multi_hw_{_safe_op_file_tag(op_name)}_{suffix}.log"
        path = _write_io_multi_hw_table(
            by_hw,
            os.path.join(output_dir, fn),
            op_name,
            f"{op_name} multi-HW (readout + theory recompute)",
        )
        paths.append(path)
    return paths


def _write_io_1d_pair_multi_hw_table(
    by_hw: Dict[str, Dict[tuple, dict]],
    output_log: str,
    op_name: str,
    name: str,
) -> str:
    """Wide table with both ``flops_1D_efficiency(%)`` and ``io_efficiency(%)`` per hardware.

    Row keys are the intersection over **hardware that have readouts** only; a profile with no
    ``.log`` (e.g. missing A100/H100) is skipped for the intersection and gets ``N/A`` columns.
    """
    nonempty = _nonempty_hw_codes(by_hw)
    common = _common_keys_across_nonempty_hw(by_hw)
    if not common:
        raise SystemExit(
            f"No common rows across hardware with readouts for {op_name!r} "
            f"(nonempty HW: {nonempty or 'none'})."
        )
    union_keys: set = set()
    for k in common:
        for code in nonempty:
            if k in by_hw[code]:
                union_keys |= set(by_hw[code][k]["op_info"].keys())
    op_info_cols = _io_info_column_order(union_keys)

    gen = ReportGenerator(name)
    for key in sorted(common):
        row = {
            c: _fa_ref_meta_for_key(by_hw, key)["op_info"].get(c, "N/A") for c in op_info_cols
        }
        for short, code in _HW_ORDER:
            meta = by_hw.get(code, {}).get(key)
            if meta is None:
                row[f"{short}_duration_min(us)"] = "N/A"
                row[f"{short}_theory_latency(us)"] = "N/A"
                row[f"{short}_flops_1D_efficiency(%)"] = "N/A"
                row[f"{short}_io_efficiency(%)"] = "N/A"
            else:
                shape = meta["input_shape"]
                dmin = float(meta["duration_min"])
                row[f"{short}_duration_min(us)"] = round(dmin, 2)
                row[f"{short}_theory_latency(us)"] = _quiet_run_op_theory(code, op_name, shape)
                ed = _quiet_op_efficiency_dict(code, op_name, shape, dmin)
                row[f"{short}_flops_1D_efficiency(%)"] = _flops_1d_efficiency_percent_from_eff(ed)
                row[f"{short}_io_efficiency(%)"] = _io_efficiency_percent(ed)
            if short == "H20":
                row["GCU400 vs H20"] = _ratio_pair(
                    row.get("H20_duration_min(us)"),
                    row.get("GC400_duration_min(us)"),
                )
                row["GCU400 vs H20(theory)"] = _ratio_pair(
                    row.get("H20_theory_latency(us)"),
                    row.get("GC400_theory_latency(us)"),
                )
        gen.DataFrame(row)

    gen.reindex(columns=_column_order_io_1d_duplex(op_info_cols))
    preamble = [
        f"# {op_name} | theory_latency(us) = op_exec.run_op(upper_bound=False); "
        "flops_1D_efficiency(%) from op_efficiency flops_utilization (prefer 1D, else base / sum); "
        "io_efficiency(%) = io_utilization * 100",
        "# If flops_utilization is a dict (e.g. te::rmsnorm_fwd / te::rmsnorm_bwd with 1D+SFU), the 1D channel is used for flops_1D_efficiency.",
        "# Row keys = intersection over hardware that have readout rows; missing-HW columns are N/A.",
        "# op_info: "
        + ", ".join(op_info_cols)
        + " | per HW: duration_min, theory_latency, flops_1D_efficiency, io_efficiency | "
        + "after H20: GCU400 vs H20 (duration & theory ratios)",
    ]
    return gen.to_report(output_log, preamble_lines=preamble)


def _scan_te_rmsnorm_fwd_io_rows_by_op(input_dir: str) -> Dict[str, Dict[str, Dict[tuple, dict]]]:
    """``te::rmsnorm_fwd`` only: same structure as unary-1D scan."""
    ex = OpExecutor()
    out: Dict[str, Dict[str, Dict[tuple, dict]]] = defaultdict(lambda: defaultdict(dict))
    for hw, op_name, input_shape, duration_min, _dtype, key, op_info in ex.iter_te_rmsnorm_fwd_io_pair_forward_rows(
        input_dir
    ):
        out[op_name][hw][key] = {
            "input_shape": input_shape,
            "duration_min": round(duration_min, 2),
            "op_info": op_info,
        }
    return {op: dict(hmap) for op, hmap in out.items()}


def write_te_rmsnorm_fwd_io_pair_multi_hw_log(
    input_dir: str,
    output_log: str,
    name: Optional[str] = None,
) -> str:
    """Wide table for ``te::rmsnorm_fwd``: ``flops_1D_efficiency(%)`` + ``io_efficiency(%)`` (same layout as ``io_1d_pair``).

    Theory uses ``op::RMSNormFwd``-style 1D+SFU; ``flops_1D_efficiency`` takes the ``1D`` channel from ``op_efficiency``.
    """
    idx = _scan_te_rmsnorm_fwd_io_rows_by_op(input_dir)
    op_name = "te::rmsnorm_fwd"
    if op_name not in idx:
        raise SystemExit(
            f"No te::rmsnorm_fwd readout rows under {input_dir!r} "
            "(expect forward *.log from launcher te rmsnorm_fwd benchmarks)."
        )
    by_hw = {code: idx[op_name].get(code, {}) for _, code in _HW_ORDER}
    return _write_io_1d_pair_multi_hw_table(
        by_hw,
        output_log,
        op_name,
        name or f"{op_name} multi-HW 1D+IO (readout + theory recompute)",
    )


def _scan_te_rmsnorm_bwd_io_rows_by_op(input_dir: str) -> Dict[str, Dict[str, Dict[tuple, dict]]]:
    """``te::rmsnorm_bwd`` only."""
    ex = OpExecutor()
    out: Dict[str, Dict[str, Dict[tuple, dict]]] = defaultdict(lambda: defaultdict(dict))
    for hw, op_name, input_shape, duration_min, _dtype, key, op_info in ex.iter_te_rmsnorm_bwd_io_pair_forward_rows(
        input_dir
    ):
        out[op_name][hw][key] = {
            "input_shape": input_shape,
            "duration_min": round(duration_min, 2),
            "op_info": op_info,
        }
    return {op: dict(hmap) for op, hmap in out.items()}


def write_te_rmsnorm_bwd_io_pair_multi_hw_log(
    input_dir: str,
    output_log: str,
    name: Optional[str] = None,
) -> str:
    """Wide table for ``te::rmsnorm_bwd`` (same columns as ``te_rmsnorm_fwd_1d_pair``).

    Theory uses ``op::RMSNormBwd``-style 1D+SFU; input_shape is ``[[M,N],[M,N],[M],[N]]`` from launcher.
    """
    idx = _scan_te_rmsnorm_bwd_io_rows_by_op(input_dir)
    op_name = "te::rmsnorm_bwd"
    if op_name not in idx:
        raise SystemExit(
            f"No te::rmsnorm_bwd readout rows under {input_dir!r} "
            "(expect forward *.log from launcher te rmsnorm_bwd benchmarks)."
        )
    by_hw = {code: idx[op_name].get(code, {}) for _, code in _HW_ORDER}
    return _write_io_1d_pair_multi_hw_table(
        by_hw,
        output_log,
        op_name,
        name or f"{op_name} multi-HW 1D+IO (readout + theory recompute)",
    )


def write_unary_1d_io_pair_multi_hw_log(
    input_dir: str,
    output_log: str,
    op_name: str,
    name: Optional[str] = None,
) -> str:
    """Dual-metric table for one of ``UNARY_1D_IO_REPORT_OPS``."""
    idx = _scan_unary_1d_io_rows_by_op(input_dir)
    if op_name not in idx:
        raise SystemExit(
            f"No unary-1D/IO readout rows for {op_name!r} under {input_dir!r}."
        )
    by_hw = {code: idx[op_name].get(code, {}) for _, code in _HW_ORDER}
    return _write_io_1d_pair_multi_hw_table(
        by_hw,
        output_log,
        op_name,
        name or f"{op_name} multi-HW 1D+IO (readout + theory recompute)",
    )


def write_all_unary_1d_io_pair_multi_hw_logs(
    input_dir: str,
    output_dir: str,
    suffix: str = "2026_Q2",
) -> List[str]:
    """One ``.log`` per op in ``UNARY_1D_IO_REPORT_OPS`` with row intersection on nonempty HW."""
    idx = _scan_unary_1d_io_rows_by_op(input_dir)
    os.makedirs(output_dir, exist_ok=True)
    paths: List[str] = []
    for op_name in sorted(idx.keys()):
        by_hw = {code: idx[op_name].get(code, {}) for _, code in _HW_ORDER}
        if not _common_keys_across_nonempty_hw(by_hw):
            print(
                f"[io_1d_pair] skip {op_name!r}: no common row keys on hardware with readouts "
                f"({_nonempty_hw_codes(by_hw) or 'none'})"
            )
            continue
        fn = f"io_1d_pair_{_safe_op_file_tag(op_name)}_{suffix}.log"
        path = _write_io_1d_pair_multi_hw_table(
            by_hw,
            os.path.join(output_dir, fn),
            op_name,
            f"{op_name} multi-HW 1D+IO (readout + theory recompute)",
        )
        paths.append(path)
    return paths


def write_unary_1d_io_pair_bundle_log(
    input_dir: str,
    output_log: str,
    suffix: str = "2026_Q2",
) -> str:
    """Single ``.log`` concatenating silu / div / cos / sin / sigmoid (nonempty-HW row intersection each)."""
    idx = _scan_unary_1d_io_rows_by_op(input_dir)
    _dir = os.path.dirname(output_log)
    if _dir:
        os.makedirs(_dir, exist_ok=True)
    chunks: List[str] = []
    for op_name in UNARY_1D_IO_PAIR_BUNDLE_ORDER:
        chunks.append(
            f"################################################################################\n"
            f"# {op_name}\n"
            f"################################################################################\n"
        )
        if op_name not in idx:
            chunks.append(f"# SKIP: no readout rows for {op_name!r}\n\n")
            continue
        by_hw = {code: idx[op_name].get(code, {}) for _, code in _HW_ORDER}
        if not _common_keys_across_nonempty_hw(by_hw):
            chunks.append(
                f"# SKIP: no common row keys on hardware with readouts for {op_name!r} "
                f"({_nonempty_hw_codes(by_hw) or 'none'})\n\n"
            )
            continue
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".log", delete=False, encoding="utf-8"
        ) as tf:
            tmp = tf.name
        try:
            _write_io_1d_pair_multi_hw_table(
                by_hw,
                tmp,
                op_name,
                f"{op_name} multi-HW 1D+IO (readout + theory recompute)",
            )
            with open(tmp, encoding="utf-8") as f:
                chunks.append(f.read())
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        chunks.append("\n")
    with open(output_log, "w", encoding="utf-8") as f:
        f.write(
            "# Bundle: aten::silu, aten::div, aten::cos, aten::sin, aten::sigmoid "
            f"(suffix={suffix})\n"
            "# Each section is a full io_1d_pair wide table (flops_1D_efficiency + io_efficiency).\n\n"
        )
        f.write("".join(chunks))
    return os.path.abspath(output_log)


# Merge ``flash_attn::flash_attn_func`` vs ``flash_attn::flash_attn_interface.flash_attn_func`` rows
# that share the same Q/K/V tensors and causal / deterministic / dtype (ignore other columns).
FA_MERGE_FLASH_FUNC_OPS = frozenset(
    {
        "flash_attn::flash_attn_func",
        "flash_attn::flash_attn_interface.flash_attn_func",
    }
)
FA_MERGE_THEORY_OP = "flash_attn::flash_attn_func"
FA_MERGE_DISPLAY_COLS = [
    "_tensor",
    "_tensor_1",
    "_tensor_2",
    "causal",
    "deterministic",
    "dtype",
]


def _norm_nested_for_key(x):
    if isinstance(x, list):
        return tuple(_norm_nested_for_key(e) for e in x)
    if isinstance(x, tuple):
        return tuple(_norm_nested_for_key(e) for e in x)
    return x


def _fa_merge_identity_key(op_info: dict) -> tuple:
    t0 = _norm_nested_for_key(op_info.get("_tensor"))
    t1 = _norm_nested_for_key(op_info.get("_tensor_1"))
    t2 = _norm_nested_for_key(op_info.get("_tensor_2"))
    c = bool(op_info.get("causal", False))
    det = bool(op_info.get("deterministic", False))
    dt = str(op_info.get("dtype", "")).strip()
    return (t0, t1, t2, c, det, dt)


def _scan_fa_merged_flash_func_by_hw(input_dir: str) -> Dict[str, Dict[tuple, dict]]:
    """Build ``hw_code -> merge_key -> meta`` for the two flash_attn_func variants; same HW+key keeps min duration."""
    ex = OpExecutor()
    best: Dict[tuple, Dict[str, dict]] = defaultdict(dict)
    for (
        hw,
        op_name,
        input_shape,
        duration_min,
        dtype,
        _key,
        op_info,
        causal,
    ) in ex.iter_fa_forward_rows(input_dir):
        if op_name not in FA_MERGE_FLASH_FUNC_OPS:
            continue
        mk = _fa_merge_identity_key(op_info)
        d = round(float(duration_min), 2)
        meta = {
            "input_shape": input_shape,
            "duration_min": d,
            "causal": bool(op_info.get("causal")) if op_info.get("causal") is not None else bool(causal),
            "op_info": {
                "_tensor": op_info.get("_tensor"),
                "_tensor_1": op_info.get("_tensor_1"),
                "_tensor_2": op_info.get("_tensor_2"),
                "causal": op_info.get("causal"),
                "deterministic": op_info.get("deterministic"),
                "dtype": str(op_info.get("dtype", dtype)).strip(),
            },
        }
        cur = best[mk].get(hw)
        if cur is None or d < cur["duration_min"]:
            best[mk][hw] = meta

    by_hw: Dict[str, Dict[tuple, dict]] = {code: {} for code in _hw_codes()}
    for mk, hmap in best.items():
        for hw, meta in hmap.items():
            by_hw[hw][mk] = meta
    return by_hw


def _write_fa_merged_flash_func_multi_hw_table(
    by_hw: Dict[str, Dict[tuple, dict]],
    output_log: str,
    name: str,
) -> str:
    """Merged FA table; theory + efficiency use ``FA_MERGE_THEORY_OP``.

    Rows are the **union** of merge keys over all hardware (not only four-way intersection), so
    cases present only on a subset of GPUs (e.g. MLA 192/128 heads on H20/interface but not A100)
    still appear; missing HW columns are ``N/A``.
    """
    all_keys = _union_keys_across_hw(by_hw)
    if not all_keys:
        raise SystemExit(
            "No merged FA rows (check _tensor/_tensor_1/_tensor_2 + causal + deterministic + dtype)."
        )
    op_name = FA_MERGE_THEORY_OP
    op_info_cols = list(FA_MERGE_DISPLAY_COLS)

    gen = ReportGenerator(name)
    for key in sorted(all_keys):
        ref = _fa_ref_meta_for_key(by_hw, key)
        row = {c: ref["op_info"].get(c, "N/A") for c in op_info_cols}
        for short, code in _HW_ORDER:
            if key not in by_hw.get(code, {}):
                row[f"{short}_duration_min(us)"] = "N/A"
                row[f"{short}_theory_latency(us)"] = "N/A"
                row[f"{short}_flops_2D_efficiency(%)"] = "N/A"
                row[f"{short}_flops_1D_efficiency(%)"] = "N/A"
                row[f"{short}_flops_SFU_efficiency(%)"] = "N/A"
                row[f"{short}_io_efficiency(%)"] = "N/A"
            else:
                meta = by_hw[code][key]
                shape = meta["input_shape"]
                causal = bool(meta["causal"])
                dmin = float(meta["duration_min"])
                row[f"{short}_duration_min(us)"] = round(dmin, 2)
                row[f"{short}_theory_latency(us)"] = _quiet_run_op_theory_fa(
                    code, op_name, shape, causal
                )
                ed = _quiet_op_efficiency_dict_fa(code, op_name, shape, dmin, causal)
                row[f"{short}_flops_2D_efficiency(%)"] = _fa_flops_component_percent(ed, "2D")
                row[f"{short}_flops_1D_efficiency(%)"] = _fa_flops_component_percent(ed, "1D")
                row[f"{short}_flops_SFU_efficiency(%)"] = _fa_flops_component_percent(ed, "SFU")
                row[f"{short}_io_efficiency(%)"] = _io_efficiency_percent(ed)
            if short == "H20":
                g4 = row.get("GC400_duration_min(us)")
                h2 = row.get("H20_duration_min(us)")
                gt = row.get("GC400_theory_latency(us)")
                ht = row.get("H20_theory_latency(us)")
                if g4 == "N/A" or h2 == "N/A":
                    row["GCU400 vs H20"] = "N/A"
                else:
                    row["GCU400 vs H20"] = _ratio(float(h2), float(g4))
                if gt == "N/A" or ht == "N/A":
                    row["GCU400 vs H20(theory)"] = "N/A"
                else:
                    row["GCU400 vs H20(theory)"] = _ratio(float(ht), float(gt))
        gen.DataFrame(row)

    gen.reindex(columns=_column_order_fa_sixplex(op_info_cols))
    n_full = len(_common_keys_across_hw(by_hw))
    preamble = [
        "# Merged: flash_attn::flash_attn_func + flash_attn::flash_attn_interface.flash_attn_func | "
        "row key = (_tensor, _tensor_1, _tensor_2, causal, deterministic, dtype); "
        "if both variants exist on same HW, duration_min = min(...).",
        f"# Rows = union of keys over all HW (missing HW → N/A). Four-way overlap count = {n_full}.",
        f"# theory + op_efficiency use op_name={FA_MERGE_THEORY_OP!r}, run_op/ op_efficiency upper_bound=False.",
        "# Columns: "
        + ", ".join(op_info_cols)
        + " | per HW: duration_min, theory, 2D/1D/SFU/IO | after H20: GCU400 vs H20",
    ]
    return gen.to_report(output_log, preamble_lines=preamble)


def write_fa_merged_flash_attn_func_multi_hw_log(
    input_dir: str,
    output_log: str,
    name: Optional[str] = None,
) -> str:
    """Single merged wide table for the two flash_attn_func naming variants (tensor identity key)."""
    by_hw = _scan_fa_merged_flash_func_by_hw(input_dir)
    return _write_fa_merged_flash_func_multi_hw_table(
        by_hw,
        output_log,
        name or "FA merged flash_attn_func + flash_attn_interface (readout + theory recompute)",
    )


def _fa_flops_component_percent(eff: dict, comp: str) -> float:
    fu = eff.get("flops_utilization") or 0.0
    if not isinstance(fu, dict) or comp not in fu:
        return 0.0
    return round(float(fu[comp]) * 100, 2)


def _quiet_op_efficiency_dict_fa(
    hw: str, op_name: str, input_shape: list, duration_us: float, causal: bool
) -> dict:
    buf = io.StringIO()
    with redirect_stdout(buf):
        return op_efficiency(
            hw, op_name, input_shape, duration_us, causal=causal, upper_bound=False
        )


def _quiet_run_op_theory_fa(
    hw: str, op_name: str, input_shape: list, causal: bool
) -> float:
    buf = io.StringIO()
    with redirect_stdout(buf):
        out = run_op(hw, op_name, input_shape, causal=causal, upper_bound=False)
    return round(float(out["latency"]), 2)


def _scan_fa_rows_by_op(input_dir: str) -> Dict[str, Dict[str, Dict[tuple, dict]]]:
    """op_name -> hw_code -> row_key -> meta (input_shape, duration_min, op_info, causal)."""
    ex = OpExecutor()
    out: Dict[str, Dict[str, Dict[tuple, dict]]] = defaultdict(lambda: defaultdict(dict))
    for (
        hw,
        op_name,
        input_shape,
        duration_min,
        _dtype,
        key,
        op_info,
        causal,
    ) in ex.iter_fa_forward_rows(input_dir):
        out[op_name][hw][key] = {
            "input_shape": input_shape,
            "duration_min": round(duration_min, 2),
            "op_info": op_info,
            "causal": causal,
        }
    return {op: dict(hmap) for op, hmap in out.items()}


def _column_order_fa_sixplex(op_info: List[str]) -> List[str]:
    cols = list(op_info)
    for short, _ in _HW_ORDER:
        cols += [
            f"{short}_duration_min(us)",
            f"{short}_theory_latency(us)",
            f"{short}_flops_2D_efficiency(%)",
            f"{short}_flops_1D_efficiency(%)",
            f"{short}_flops_SFU_efficiency(%)",
            f"{short}_io_efficiency(%)",
        ]
        if short == "H20":
            cols += [
                "GCU400 vs H20",
                "GCU400 vs H20(theory)",
            ]
    return cols


def _write_fa_multi_hw_table(
    by_hw: Dict[str, Dict[tuple, dict]],
    output_log: str,
    op_name: str,
    name: str,
) -> str:
    """Wide table: per HW ``flops_2D / 1D / SFU`` and ``io`` efficiency (``op_efficiency``, upper_bound=False)."""
    common = _common_keys_across_hw(by_hw)
    if not common:
        raise SystemExit(
            f"No common rows across GCU400/H20SXM/A100PCIE/H100PCIE for {op_name!r}."
        )
    hc0 = _hw_codes()[0]
    union_keys = set()
    for k in common:
        union_keys |= set(by_hw[hc0][k]["op_info"].keys())
    op_info_cols = _io_info_column_order(union_keys)

    gen = ReportGenerator(name)
    for key in sorted(common):
        row = {c: by_hw[hc0][key]["op_info"].get(c, "N/A") for c in op_info_cols}
        for short, code in _HW_ORDER:
            meta = by_hw[code][key]
            shape = meta["input_shape"]
            causal = bool(meta["causal"])
            dmin = float(meta["duration_min"])
            row[f"{short}_duration_min(us)"] = round(dmin, 2)
            row[f"{short}_theory_latency(us)"] = _quiet_run_op_theory_fa(
                code, op_name, shape, causal
            )
            ed = _quiet_op_efficiency_dict_fa(code, op_name, shape, dmin, causal)
            row[f"{short}_flops_2D_efficiency(%)"] = _fa_flops_component_percent(ed, "2D")
            row[f"{short}_flops_1D_efficiency(%)"] = _fa_flops_component_percent(ed, "1D")
            row[f"{short}_flops_SFU_efficiency(%)"] = _fa_flops_component_percent(ed, "SFU")
            row[f"{short}_io_efficiency(%)"] = _io_efficiency_percent(ed)
            if short == "H20":
                row["GCU400 vs H20"] = _ratio(
                    row["H20_duration_min(us)"],
                    row["GC400_duration_min(us)"],
                )
                row["GCU400 vs H20(theory)"] = _ratio(
                    row["H20_theory_latency(us)"],
                    row["GC400_theory_latency(us)"],
                )
        gen.DataFrame(row)

    gen.reindex(columns=_column_order_fa_sixplex(op_info_cols))
    preamble = [
        f"# {op_name} (FA) | theory_latency(us) = run_op(upper_bound=False, causal from readout); "
        "flops_2D/1D/SFU_efficiency(%) = op_efficiency flops_utilization components × 100; "
        "io_efficiency(%) = io_utilization × 100",
        "# op_info: "
        + ", ".join(op_info_cols)
        + " | per HW: duration_min, theory, 2D/1D/SFU/IO | after H20: GCU400 vs H20",
    ]
    return gen.to_report(output_log, preamble_lines=preamble)


def write_fa_op_multi_hw_log(
    input_dir: str,
    output_log: str,
    op_name: str,
    name: Optional[str] = None,
) -> str:
    idx = _scan_fa_rows_by_op(input_dir)
    if op_name not in idx:
        raise SystemExit(f"No FA readout rows for {op_name!r} under {input_dir!r}.")
    by_hw = {code: idx[op_name].get(code, {}) for _, code in _HW_ORDER}
    return _write_fa_multi_hw_table(
        by_hw,
        output_log,
        op_name,
        name or f"{op_name} multi-HW FA (readout + theory recompute)",
    )


def write_all_fa_ops_multi_hw_logs(
    input_dir: str,
    output_dir: str,
    suffix: str = "2026_Q2",
) -> List[str]:
    """One ``.log`` per FA op with four-way row overlap (Q/K/V tensor logs)."""
    idx = _scan_fa_rows_by_op(input_dir)
    os.makedirs(output_dir, exist_ok=True)
    paths: List[str] = []
    for op_name in sorted(idx.keys()):
        by_hw = {code: idx[op_name].get(code, {}) for _, code in _HW_ORDER}
        if not _common_keys_across_hw(by_hw):
            print(
                f"[fa_multi_hw] skip {op_name!r}: no common row keys on all four hardware profiles"
            )
            continue
        fn = f"fa_multi_hw_{_safe_op_file_tag(op_name)}_{suffix}.log"
        path = _write_fa_multi_hw_table(
            by_hw,
            os.path.join(output_dir, fn),
            op_name,
            f"{op_name} multi-HW FA (readout + theory recompute)",
        )
        paths.append(path)
    return paths


def _write_multi_hw_log(
    *,
    by_hw: Dict[str, Dict[tuple, dict]],
    output_log: str,
    name: str,
    op_name: str,
    metric: str,
    metric_col: str,
    metric_label: str,
    op_info: List[str],
    preamble_metric_line: str,
    row_builder: Callable[[tuple, Dict[str, Dict[tuple, dict]], List[str]], dict],
    column_order_fn: Callable[[], List[str]],
    no_rows_msg: str,
) -> str:
    hw_codes = [code for _, code in _HW_ORDER]
    missing = [code for code in hw_codes if code not in by_hw or not by_hw[code]]
    if missing:
        raise SystemExit(f"No {op_name} forward rows for HW: {missing}. Check logs.")

    common = None
    for code in hw_codes:
        keys = set(by_hw[code].keys())
        common = keys if common is None else (common & keys)
    if not common:
        raise SystemExit(no_rows_msg)

    gen = ReportGenerator(name)
    for key in sorted(common):
        row = row_builder(key, by_hw, hw_codes)
        for short, code in _HW_ORDER:
            meta = by_hw[code][key]
            shape = meta["input_shape"]
            dmin = float(meta["duration_min"])
            row[f"{short}_duration_min(us)"] = round(dmin, 2)
            row[f"{short}_theory_latency(us)"] = _quiet_run_op_theory(code, op_name, shape)
            row[f"{short}_{metric_col}"] = _quiet_op_efficiency_metric(
                code, op_name, shape, dmin, metric
            )
            if short == "H20":
                row["GCU400 vs H20"] = _ratio(
                    row["H20_duration_min(us)"],
                    row["GC400_duration_min(us)"],
                )
                row["GCU400 vs H20(theory)"] = _ratio(
                    row["H20_theory_latency(us)"],
                    row["GC400_theory_latency(us)"],
                )
        gen.DataFrame(row)

    gen.reindex(columns=column_order_fn())
    preamble = [
        f"# {op_name} | theory_latency(us) = op_exec.run_op(upper_bound=False); "
        f"{preamble_metric_line}",
        "# op_info: "
        + ", ".join(op_info)
        + " | "
        + " | ".join(
            f"{short}: duration_min, theory_latency, {metric_label}"
            for short, _ in _HW_ORDER
        )
        + " | after H20: GCU400 vs H20 = H20_duration_min / GC400_duration_min; "
        "GCU400 vs H20(theory) = H20_theory_latency / GC400_theory_latency",
    ]
    return gen.to_report(output_log, preamble_lines=preamble)


def write_mm_multi_hw_log(
    input_dir: str,
    output_log: str,
    name: str = "aten::mm multi-HW (readout + theory recompute)",
) -> str:
    """Wide table for GEMM; ``flops_efficiency(%)`` from ``op_efficiency`` (flops_utilization)."""
    by_hw = _collect_mm_by_hw(input_dir)

    def row_builder(key, by_hw_, hw_codes_):
        m, k, n, dtype = key
        meta0 = by_hw_[hw_codes_[0]][key]
        return {
            "M": m,
            "K": k,
            "N": n,
            "_tensor": meta0["_tensor"],
            "_tensor_1": meta0["_tensor_1"],
            "dtype": dtype,
        }

    return _write_multi_hw_log(
        by_hw=by_hw,
        output_log=output_log,
        name=name,
        op_name="aten::mm",
        metric="flops",
        metric_col="flops_efficiency(%)",
        metric_label="flops_efficiency",
        op_info=["M", "K", "N", "_tensor", "_tensor_1", "dtype"],
        preamble_metric_line=(
            "flops_efficiency(%) = op_efficiency(..., upper_bound=False) flops_utilization * 100"
        ),
        row_builder=row_builder,
        column_order_fn=lambda: _column_order(
            ["M", "K", "N", "_tensor", "_tensor_1", "dtype"],
            "flops_efficiency(%)",
        ),
        no_rows_msg="No common (M,K,N,dtype) rows across all four hardware profiles.",
    )


