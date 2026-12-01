#!/usr/bin/env python
#
# Copyright 2024 Enflame. All Rights Reserved.
#
"""Recompute theory latency and utilization from launcher GEMM-style markdown logs."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import statistics
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import click

from theory.core.utils.op_exec import op_efficiency, run_op


@contextlib.contextmanager
def _silence_stdout():
    buf = io.StringIO()
    old = sys.stdout
    try:
        sys.stdout = buf
        yield
    finally:
        sys.stdout = old


def _filename_op_to_canonical(slug: str) -> str:
    """``aten-mm`` / ``te-generic_gemm`` -> ``aten::mm`` / ``te::generic_gemm``."""
    return slug.replace("-", "::", 1) if "-" in slug else slug


def _theory_op_for_launcher_op(op: str) -> str:
    """Map launcher / trace op names to a theory ``op_efficiency`` op name (GEMM family)."""
    o = op.strip()
    if o in ("te::generic_gemm", "aten::mm", "aten::matmul", "aten::baddbmm", "aten::bmm"):
        return "aten::mm"
    return o


def _parse_test_case_header(line: str) -> Tuple[Optional[str], Optional[str]]:
    """Parse ``Test Case: H100PCIE_aten-mm`` -> (H100PCIE, aten::mm)."""
    line = line.strip()
    if not line.startswith("Test Case:"):
        return None, None
    rest = line.split(":", 1)[1].strip()
    m = re.match(r"^([A-Za-z0-9]+)_(.+)$", rest)
    if not m:
        return None, None
    hw, tail = m.group(1), m.group(2)
    op = _filename_op_to_canonical(tail)
    return hw, op


def _split_table_row(line: str) -> List[str]:
    parts = [p.strip() for p in line.strip().split("|")]
    if parts and parts[0] == "":
        parts = parts[1:]
    if parts and parts[-1] == "":
        parts = parts[:-1]
    return parts


def _header_col_index(headers: Sequence[str], *substrings: str) -> Optional[int]:
    for i, h in enumerate(headers):
        low = h.lower().replace(" ", "")
        if all(s.lower().replace(" ", "") in low for s in substrings):
            return i
    return None


def _discover_log_files(root: str) -> List[str]:
    """Recursively collect ``*.log`` under ``root``."""
    found: List[str] = []
    for dirpath, _, filenames in os.walk(os.path.abspath(root)):
        for fn in filenames:
            if fn.endswith(".log"):
                found.append(os.path.join(dirpath, fn))
    return sorted(found)


def _normalize_op_filter(ops: Tuple[str, ...]) -> List[str]:
    """Flatten ``--op`` values (comma-separated / bracketed ok)."""
    out: List[str] = []
    for o in ops:
        for part in re.split(r"[,，]", o.replace("[", "").replace("]", "")):
            p = part.strip()
            if p:
                out.append(p)
    return out


def _normalize_hw_patterns(hw: Tuple[str, ...]) -> List[str]:
    """Flatten ``--hw`` (e.g. ``H100`` matches ``H100PCIE``, ``H100SXM``)."""
    out: List[str] = []
    for h in hw:
        for part in re.split(r"[,，]", h.replace("[", "").replace("]", "")):
            p = part.strip()
            if p:
                out.append(p)
    return out


def _row_matches_hw(hw_name: str, patterns: Optional[Sequence[str]]) -> bool:
    if not patterns:
        return True
    u = hw_name.upper()
    for p in patterns:
        if p.upper() in u:
            return True
    return False


def _parse_launcher_log(
    path: str,
    op_filter: Optional[Sequence[str]],
) -> List[Dict[str, Any]]:
    """
    Parse markdown table from launcher logs.

    Returns list of row dicts: hw, file_op, m, k, n, duration_*, theory_latency_log_us.
    """
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    hw: Optional[str] = None
    file_op: Optional[str] = None
    for line in lines:
        if line.strip().startswith("Test Case:"):
            hw, file_op = _parse_test_case_header(line)
            break

    if not file_op or not hw:
        raise ValueError(f"Could not parse Test Case header in {path!r}")

    if op_filter is not None:
        allowed = set()
        for x in op_filter:
            x = x.strip()
            allowed.add(x)
            allowed.add(_theory_op_for_launcher_op(x))
        if file_op not in allowed and _theory_op_for_launcher_op(file_op) not in allowed:
            return []

    header_idx = None
    headers: List[str] = []
    for i, line in enumerate(lines):
        if "|" not in line or "M" not in line:
            continue
        parts = _split_table_row(line)
        if len(parts) >= 4 and parts[0].strip().upper() == "M":
            header_idx = i
            headers = [p.strip() for p in parts]
            break

    if header_idx is None:
        raise ValueError(f"No table header row found in {path!r}")

    i_m = _header_col_index(headers, "M") or 0
    i_k = _header_col_index(headers, "K")
    i_n = _header_col_index(headers, "N")
    if i_k is None or i_n is None:
        i_k, i_n = 1, 2

    i_dmin = _header_col_index(headers, "duration_min")
    i_dmean = _header_col_index(headers, "duration_mean")
    i_dmax = _header_col_index(headers, "duration_max")
    i_theory = _header_col_index(headers, "theory_latency")

    rows_out: List[Dict[str, Any]] = []
    for line in lines[header_idx + 1 :]:
        line = line.strip()
        if not line.startswith("|"):
            continue
        parts = _split_table_row(line)
        if len(parts) <= max(i_m, i_k, i_n, i_dmin or 0):
            continue
        try:
            m, k, n = int(parts[i_m]), int(parts[i_k]), int(parts[i_n])
        except (ValueError, IndexError):
            continue
        try:
            dmin = float(parts[i_dmin]) if i_dmin is not None and i_dmin < len(parts) else None
            dmean = float(parts[i_dmean]) if i_dmean is not None and i_dmean < len(parts) else None
            dmax = float(parts[i_dmax]) if i_dmax is not None and i_dmax < len(parts) else None
            tlog = float(parts[i_theory]) if i_theory is not None and i_theory < len(parts) else None
        except (ValueError, IndexError):
            continue
        if dmin is None:
            continue
        rows_out.append(
            {
                "log_path": path,
                "hw": hw,
                "file_op": file_op,
                "m": m,
                "k": k,
                "n": n,
                "duration_min_us": dmin,
                "duration_mean_us": dmean,
                "duration_max_us": dmax,
                "theory_latency_log_us": tlog,
            }
        )
    return rows_out


def _merge_rows_by_hw_op_shape(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Merge rows with same (hw, file_op, m, k, n).

    Aggregates: min of duration_min, max of duration_max (or max of mins), mean of duration_mean.
    ``duration_measured_final_us`` is the merged minimum (best-case measured), used for theory util.
    """
    groups: Dict[Tuple[str, str, int, int, int], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = (r["hw"], r["file_op"], r["m"], r["k"], r["n"])
        groups[key].append(r)

    merged: List[Dict[str, Any]] = []
    for key, items in groups.items():
        dmins = [float(x["duration_min_us"]) for x in items]
        dmeans = [float(x["duration_mean_us"]) for x in items if x.get("duration_mean_us") is not None]
        dmaxs = [float(x["duration_max_us"]) for x in items if x.get("duration_max_us") is not None]
        tlogs = [float(x["theory_latency_log_us"]) for x in items if x.get("theory_latency_log_us") is not None]
        logs_sorted = sorted({x["log_path"] for x in items})

        dmin_merged = min(dmins)
        dmax_merged = max(dmaxs) if dmaxs else max(dmins)
        if dmeans:
            dmean_merged = float(statistics.mean(dmeans))
        else:
            dmean_merged = float(statistics.mean(dmins))

        tlog_merged = float(statistics.mean(tlogs)) if tlogs else None

        hw, file_op, m, k, n = key
        if len(logs_sorted) == 1:
            log_disp = os.path.basename(logs_sorted[0])
        else:
            log_disp = "|".join(os.path.basename(p) for p in logs_sorted[:3]) + (
                "..." if len(logs_sorted) > 3 else ""
            )
        merged.append(
            {
                "hw": hw,
                "file_op": file_op,
                "m": m,
                "k": k,
                "n": n,
                "merge_count": len(items),
                "source_logs": logs_sorted,
                "duration_min_us": dmin_merged,
                "duration_max_us": dmax_merged,
                "duration_mean_us": dmean_merged,
                "duration_measured_final_us": dmin_merged,
                "theory_latency_log_us": tlog_merged,
                "log_path": log_disp,
            }
        )
    merged.sort(key=lambda r: (r["hw"], r["file_op"], r["m"], r["k"], r["n"]))
    return merged


def _row_shape_gemm(row: Dict[str, Any]) -> List[List[int]]:
    return [[row["m"], row["k"]], [row["k"], row["n"]]]


def _recalc_row(hw: str, theory_op: str, row: Dict[str, Any]) -> Dict[str, Any]:
    """Use ``duration_measured_final_us`` (minimum measured) for ``op_efficiency``."""
    shape = _row_shape_gemm(row)
    d_us = float(row["duration_measured_final_us"])
    with _silence_stdout():
        th = run_op(hw, theory_op, shape)
        eff = op_efficiency(hw, theory_op, shape, d_us)
    tlat = float(th.get("latency") or 0.0)
    util = eff.get("flops_utilization", 0.0)
    if isinstance(util, dict):
        util = float(util.get("base", util.get("f16", 0.0)))
    else:
        util = float(util)
    iout = eff.get("io_utilization", 0.0)
    if isinstance(iout, dict):
        iout = float(iout.get("base", 0.0))
    else:
        iout = float(iout)
    return {
        **row,
        "theory_op": theory_op,
        "theory_latency_recalc_us": tlat,
        "flops_utilization": util,
        "io_utilization": iout,
    }


def _write_comparison_figure(rows: List[Dict[str, Any]], out_path: str) -> None:
    """Grouped bars: theory (recalc) vs measured final (min) per shape, one subplot per ``file_op``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    by_op: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_op[r["file_op"]].append(r)

    n_sub = len(by_op)
    if n_sub == 0:
        return

    fig, axes = plt.subplots(n_sub, 1, figsize=(max(14, min(28, 0.35 * max(len(r) for r in by_op.values()) + 6)), 4.2 * n_sub))
    if n_sub == 1:
        axes = [axes]

    for ax, (fop, sub) in zip(axes, sorted(by_op.items(), key=lambda x: x[0])):
        sub = sorted(sub, key=lambda r: (r["m"], r["k"], r["n"]))
        labels = [f"{r['m']}×{r['k']}×{r['n']}" for r in sub]
        x = np.arange(len(sub))
        w = 0.35
        th = np.array([r["theory_latency_recalc_us"] for r in sub], dtype=float)
        ms = np.array([r["duration_measured_final_us"] for r in sub], dtype=float)

        ax.bar(x - w / 2, th, width=w, label="theory (recalc)", color="steelblue")
        ax.bar(x + w / 2, ms, width=w, label="measured (min)", color="darkorange")
        ax.set_ylabel("latency (µs)")
        ax.set_title(f"{fop}  [{sub[0]['hw']}]  theory vs measured")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
        ax.legend(loc="upper left")
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    _dir = os.path.dirname(os.path.abspath(out_path))
    if _dir:
        os.makedirs(_dir, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _print_full_report(
    all_rows: List[Dict[str, Any]],
    log_path: str,
    hw_patterns: Optional[Sequence[str]],
    op_filter: Sequence[str],
) -> None:
    """Print a full, readable comparison to stdout (markdown-style sections)."""
    width = min(120, max(100, shutil.get_terminal_size(fallback=(120, 24)).columns))
    sep = "=" * width
    click.echo(sep)
    click.echo("GEMM 实测 vs theory（theory.run log compare）")
    click.echo(f"  log-path : {os.path.abspath(log_path)}")
    click.echo(f"  --op     : {', '.join(op_filter)}")
    click.echo(f"  --hw     : {', '.join(hw_patterns) if hw_patterns else '(all)'}")
    click.echo(f"  rows     : {len(all_rows)}")
    click.echo(sep)

    by_hw: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in all_rows:
        by_hw[r["hw"]].append(r)

    for hw in sorted(by_hw.keys()):
        click.echo("")
        click.echo(f"## 硬件: {hw}")
        by_fop: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in by_hw[hw]:
            by_fop[r["file_op"]].append(r)
        for fop in sorted(by_fop.keys()):
            sub = sorted(by_fop[fop], key=lambda x: (x["m"], x["k"], x["n"]))
            click.echo("")
            click.echo(f"### {fop}  (theory 映射: {_theory_op_for_launcher_op(fop)})")
            click.echo("")
            hdr = (
                "| M | K | N | n_src | dur_min | dur_mean | dur_max | "
                "**meas(min)** | th_log | th_recalc | flops_util | io_util |"
            )
            click.echo(hdr)
            click.echo(
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
            )
            for r in sub:
                tlog = r.get("theory_latency_log_us")
                tlog_s = f"{tlog:.2f}" if tlog is not None else "N/A"
                click.echo(
                    f"| {r['m']} | {r['k']} | {r['n']} | {r['merge_count']} | "
                    f"{r['duration_min_us']:.2f} | {r['duration_mean_us']:.2f} | {r['duration_max_us']:.2f} | "
                    f"**{r['duration_measured_final_us']:.2f}** | {tlog_s} | {r['theory_latency_recalc_us']:.2f} | "
                    f"{r['flops_utilization']:.4f} | {r['io_utilization']:.4f} |"
                )
            # Source files (compact)
            logs_set = set()
            for r in sub:
                for p in r.get("source_logs") or []:
                    logs_set.add(os.path.basename(p))
            if logs_set:
                click.echo("")
                click.echo(f"_来源日志_: {', '.join(sorted(logs_set))}")

    click.echo("")
    click.echo(sep)
    click.echo(
        "说明: **meas(min)** = 同硬件同 shape 多来源合并后的 `duration_min` 最小值，作为实测代表；"
        "flops_util / io_util 由 theory 按该值重算。"
    )
    click.echo(sep)


class LogTheoryCompare:
    """Recompute theory metrics from launcher performance logs."""

    @staticmethod
    @click.command(
        "compare",
        help="Scan --log-path for .log files, merge duplicate shapes, recalc theory & utilization (GEMM family).",
    )
    @click.option(
        "--log-path",
        "log_path",
        required=True,
        type=click.Path(exists=True, file_okay=False, path_type=str),
        help="Root directory: recursively load all *.log (e.g. readout/op-list/2026_Q2).",
    )
    @click.option(
        "--op",
        "ops",
        multiple=True,
        default=("aten::mm", "te::generic_gemm"),
        show_default=True,
        help="Launcher Test Case ops to include (repeat or comma-separated). Default: GEMM aten + TE.",
    )
    @click.option(
        "--hw",
        "hws",
        multiple=True,
        default=None,
        help="Only keep rows whose Test Case HW string contains any pattern (e.g. H100 → H100PCIE). "
        "Repeat or comma-separated. Default: no filter (all hardware).",
    )
    @click.option(
        "--json",
        "json_out",
        type=click.Path(dir_okay=False),
        default=None,
        help="Optional path to write full comparison as JSON.",
    )
    @click.option(
        "--plot",
        "plot_out",
        type=click.Path(dir_okay=False),
        default=None,
        help="Optional PNG path for theory vs measured (min) grouped bar chart.",
    )
    def compare_logs(
        log_path: str,
        ops: Tuple[str, ...],
        hws: Optional[Tuple[str, ...]],
        json_out: Optional[str],
        plot_out: Optional[str],
    ):
        """Build comparison: merged min/max/mean per shape; efficiency uses minimum measured."""
        op_filter = _normalize_op_filter(ops)
        if not op_filter:
            op_filter = ["aten::mm", "te::generic_gemm"]
        hw_patterns: Optional[List[str]] = _normalize_hw_patterns(hws) if hws else None

        log_files = _discover_log_files(log_path)
        if not log_files:
            click.echo(f"No .log files under {log_path!r}", err=True)
            raise SystemExit(1)

        raw_rows: List[Dict[str, Any]] = []
        for path in log_files:
            try:
                parsed = _parse_launcher_log(path, op_filter)
            except ValueError as e:
                click.echo(f"[skip] {path}: {e}", err=True)
                continue
            if not parsed:
                continue
            if hw_patterns is not None:
                parsed = [r for r in parsed if _row_matches_hw(r["hw"], hw_patterns)]
            raw_rows.extend(parsed)

        if not raw_rows:
            click.echo(
                "No table rows after scan (check --op / --hw filters and log contents).",
                err=True,
            )
            raise SystemExit(1)

        merged = _merge_rows_by_hw_op_shape(raw_rows)

        all_rows: List[Dict[str, Any]] = []
        for row in merged:
            theory_op = _theory_op_for_launcher_op(row["file_op"])
            try:
                rec = _recalc_row(row["hw"], theory_op, row)
            except Exception as exc:
                click.echo(
                    f"[err] {row['file_op']} MKN=({row['m']},{row['k']},{row['n']}): {exc}",
                    err=True,
                )
                continue
            all_rows.append(rec)

        if not all_rows:
            click.echo("No rows after theory recalculation.", err=True)
            raise SystemExit(1)

        _print_full_report(all_rows, log_path, hw_patterns, op_filter)

        if json_out:
            out = [
                {
                    "hw": r["hw"],
                    "file_op": r["file_op"],
                    "theory_op": r["theory_op"],
                    "shape_m": r["m"],
                    "shape_k": r["k"],
                    "shape_n": r["n"],
                    "merge_count": r["merge_count"],
                    "source_logs": r.get("source_logs"),
                    "duration_min_merged_us": r["duration_min_us"],
                    "duration_mean_merged_us": r["duration_mean_us"],
                    "duration_max_merged_us": r["duration_max_us"],
                    "duration_measured_final_us": r["duration_measured_final_us"],
                    "theory_latency_log_us": r.get("theory_latency_log_us"),
                    "theory_latency_recalc_us": r["theory_latency_recalc_us"],
                    "flops_utilization": r["flops_utilization"],
                    "io_utilization": r["io_utilization"],
                }
                for r in all_rows
            ]
            _dir = os.path.dirname(os.path.abspath(json_out))
            if _dir:
                os.makedirs(_dir, exist_ok=True)
            with open(json_out, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2, ensure_ascii=False)
            click.echo(f"\nWrote JSON: {json_out}")

        if plot_out:
            try:
                _write_comparison_figure(all_rows, plot_out)
                click.echo(f"Wrote plot: {plot_out}")
            except Exception as exc:
                click.echo(f"[plot] failed: {exc}", err=True)


if __name__ == "__main__":
    LogTheoryCompare.compare_logs.main(standalone_mode=True)
