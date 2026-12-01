#!/usr/bin/env python
#
# Copyright 2024 Enflame. All Rights Reserved.
#
"""CLI: theoretical roofline estimates via ``run_op`` for arbitrary ops/shapes and multiple hardware.

Shape input formats (auto-detected):
  1. Profile style:  [[4096,512],[512,32768]]        — list of tensor shapes (no output)
  2. Flat params:    [4096,512,32768]                  — single list [M,K,N] (transformer.yaml style)
  3. Trace line:     "%json% aten::mm(<4096x512xbf16>, <512x32768xbf16>) -> <4096x32768xbf16>"
  4. JSON with I/O:  {"inputs": [[4096,512],[512,32768]], "outputs": [[4096,32768]]}
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
from typing import Any, List, Optional, Sequence, Tuple

import click

from theory.core.backend.hardware import hw_loader
from theory.core.utils.op_exec import run_op, op_efficiency


@contextlib.contextmanager
def _silence_stdout():
    buf = io.StringIO()
    old = sys.stdout
    try:
        sys.stdout = buf
        yield
    finally:
        sys.stdout = old

# Typical GPUs from ``device.yaml`` (datacenter + recent accelerators + GCU400).
DEFAULT_HW: Tuple[str, ...] = (
    "GCU400",
    "H100SXM",
    "H200SXM",
    "A100SXM40G",
    "H20SXM",
    "H800SXM",
)


# ---------------------------------------------------------------------------
# Shape normalization — auto-detect and normalize multiple input formats
# ---------------------------------------------------------------------------

def _parse_trace_tensor(token: str) -> list:
    """Parse a trace tensor descriptor like '<4096x512xbf16>' → [4096, 512]."""
    token = token.strip().strip('<>')
    parts = token.split('x')
    dims = []
    for p in parts[:-1]:  # skip last (dtype)
        try:
            dims.append(int(p))
        except ValueError:
            break
    return dims if dims else [1]


def normalize_shape(shape_input: str) -> Tuple[list, Optional[list]]:
    """Auto-detect and normalize shape input string.

    Returns (input_shapes, output_shapes) where output_shapes may be None.

    Supported formats:
      1. JSON list of lists: '[[4096,512],[512,32768]]'        → profile style
      2. JSON flat list:     '[4096,512,32768]'                 → transformer.yaml style
      3. JSON with I/O:      '{"inputs":[[4096,512],[512,32768]],"outputs":[[4096,32768]]}'
      4. Trace line:         '%json% aten::mm(<4096x512xbf16>, <512x32768xbf16>) -> <4096x32768xbf16>'
    """
    s = shape_input.strip()

    # Format 4: Trace line (contains '%' and '->')
    if '%' in s and '->' in s:
        parts = s.split('%')[-1].split(' -> ')
        left = parts[0]  # "aten::mm(<4096x512xbf16>, <512x32768xbf16>)"
        right = parts[1] if len(parts) > 1 else ''  # "<4096x32768xbf16>"

        # Extract op name and tensor descriptors
        paren_idx = left.index('(')
        # op_name = left[:paren_idx].strip()  # not needed, caller has --op
        args_str = left[paren_idx + 1:].rstrip(')')

        input_tensors = re.findall(r'<[^>]+>', args_str)
        input_shapes = [_parse_trace_tensor(t) for t in input_tensors]

        output_tensors = re.findall(r'<[^>]+>', right)
        output_shapes = [_parse_trace_tensor(t) for t in output_tensors] if output_tensors else None

        return input_shapes, output_shapes

    # Parse as JSON
    try:
        parsed = json.loads(s)
    except json.JSONDecodeError as e:
        raise ValueError(f"Cannot parse shape input as JSON or trace line: {e}")

    # Format 3: JSON with inputs/outputs keys
    if isinstance(parsed, dict) and 'inputs' in parsed:
        inputs = parsed['inputs']
        outputs = parsed.get('outputs')
        return inputs, outputs

    # Format 1 & 2: JSON list (list of lists or flat list)
    if isinstance(parsed, list):
        if _is_flat_list(parsed):
            # Flat list like [4096, 512, 32768] — only safe for GEMM/1D, ambiguous for multi-input ops
            # Pass through as-is; calculators with dual-path get_mkn() (GEMM, common) handle it.
            # Multi-input ops (FA, etc.) will likely misinterpret — caller should use list-of-lists.
            pass
        return parsed, None

    raise ValueError(f"Unrecognized shape format: {s}")


def _is_flat_list(lst: list) -> bool:
    """Check if a list is flat (all elements are scalars) vs list-of-lists."""
    return all(not isinstance(x, list) for x in lst)


# Op types that REQUIRE multi-tensor input (list-of-lists) and cannot use flat format safely.
# These ops' get_mkn() lacks a flat-list fallback path.
_MULTI_INPUT_OPS = {
    'flash_attn::flash_attn_func',
    'flash_attn::flash_attn_qkvpacked_func',
    'flash_attn::flash_attn_interface.flash_attn_func',
    'flash_attn::flash_attn_varlen_func',
    'flash_mla::flash_mla_sparse_fwd',
    'flash_mla::flash_attn_varlen_func',
    'aten::scaled_dot_product_attention',
    'aten::baddbmm',
}


def validate_shape_for_op(op_name: str, shape: list) -> Optional[str]:
    """Validate shape format compatibility with op type.

    Returns warning message if flat list is used with a multi-input op, else None.
    """
    if _is_flat_list(shape) and op_name in _MULTI_INPUT_OPS:
        return (
            f"WARNING: op '{op_name}' requires multiple input tensors (Q/K/V etc.), "
            f"but flat shape {shape} was provided. This will likely produce INCORRECT results. "
            f"Use list-of-lists format instead, e.g.: --shape '[[4,4096,16,128],[4,4096,16,128],[4,4096,16,128]]'"
        )
    return None


def _load_calibration(hw_list: Sequence[str], calib_dir: str = 'data/op_calibration') -> None:
    """Load calibration data into hw_loader for --calibrated mode.

    Looks for calibration_*.json in calib_dir and updates hw efficiency popt.
    """
    if not os.path.isdir(calib_dir):
        return
    for f in os.listdir(calib_dir):
        if not f.startswith('calibration_') or not f.endswith('.json'):
            continue
        try:
            with open(os.path.join(calib_dir, f)) as fh:
                data = json.load(fh)
            for key, calib_data in data.items():
                # key format: "{hw}_{op}_{dtype}" e.g. "H20SXM_aten.mm.bf16"
                parts = key.split('_', 1)
                if len(parts) < 2:
                    continue
                hw_name = parts[0]
                if hw_name not in hw_list:
                    continue
                hw_obj = hw_loader.hw_objs.get(hw_name)
                if not hw_obj:
                    continue
                popt = calib_data.get('efficiency_popt', [])
                calib_list = calib_data.get('calibration_list', [])
                for i, cal in enumerate(calib_list):
                    if i < len(popt) and isinstance(popt[i], list) and popt[i]:
                        hw_obj._efficiency.popt[cal] = {
                            'asymmetric_sigmoid': popt[i]
                        }
        except Exception:
            pass

# User typos / inplace names that are not in ``default.yaml`` but match another op's roofline model.
THEORY_OP_ALIASES = {
    "aten:mm": "aten::mm",
    "aten::mul_": "aten::mul",
}


def canonical_theory_op(op: str) -> str:
    name = op.strip()
    return THEORY_OP_ALIASES.get(name, name)


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def _fmt_flops_io(res: dict) -> Tuple[str, str]:
    flops = res.get("flops")
    io = res.get("io")
    if isinstance(flops, (dict, list)):
        flops_s = json.dumps(flops, ensure_ascii=False)
    else:
        flops_s = str(flops)
    if isinstance(io, (dict, list)):
        io_s = json.dumps(io, ensure_ascii=False)
    else:
        io_s = str(io)
    return flops_s, io_s


def estimate_one(
    display_op: str,
    shape: list,
    hw_list: Sequence[str],
    *,
    upper_bound: bool = True,
    duration: Optional[float] = None,
) -> Tuple[List[dict], List[Tuple[str, str]]]:
    theory_op = canonical_theory_op(display_op)
    rows: List[dict] = []
    errors: List[Tuple[str, str]] = []
    for hw in hw_list:
        if hw not in hw_loader.hw_objs and hw not in hw_loader.aliases:
            errors.append((hw, "unknown hardware (not in device.yaml)"))
            continue
        try:
            with _silence_stdout():
                res = run_op(hw, theory_op, shape, upper_bound=upper_bound)
        except Exception as e:  # noqa: BLE001 — surface backend/shape errors to CLI
            errors.append((hw, repr(e)))
            continue
        if res.get("op_type") == "failed":
            errors.append((hw, "op returned failed (missing op definition in default.yaml?)"))
            continue
        lat = res.get("latency")
        flops_s, io_s = _fmt_flops_io(res)
        row = {
            "original_op": display_op,
            "theory_op": theory_op,
            "shape": shape,
            "hardware": hw,
            "op_type": res.get("op_type"),
            "theory_latency_us": round(float(lat), 6) if lat is not None else None,
            "flops": res.get("flops"),
            "io": res.get("io"),
            "flops_str": flops_s,
            "io_str": io_s,
            "params": res.get("params"),
            "activation": res.get("activation"),
            "flops_fwd_bwd": res.get("flops_fwd_bwd"),
            "M": res.get("M"),
            "K": res.get("K"),
            "N": res.get("N"),
        }
        if duration is not None:
            try:
                with _silence_stdout():
                    eff = op_efficiency(hw, theory_op, shape, duration, upper_bound=upper_bound)
                row["flops_utilization"] = eff.get("flops_utilization")
                row["io_utilization"] = eff.get("io_utilization")
                row["measured_duration_us"] = duration
                row["theory_vs_measured_gap_pct"] = round(
                    abs(float(lat) - duration) / duration * 100, 2
                ) if lat is not None else None
            except Exception:
                pass
        rows.append(row)
    return rows, errors


def render_markdown_table(rows: List[dict], full: bool = False) -> str:
    if full:
        lines = [
            "| op | hw | op_type | M | K | N | latency_us | flops | io | params | activation | flops_fwd_bwd |",
            "|---|---|---|---|---|---|---:|---|---|---|---|---|",
        ]
        for r in rows:
            lines.append(
                f"| {r['original_op']} | {r['hardware']} | {r['op_type']} | "
                f"{r.get('M', '-')} | {r.get('K', '-')} | {r.get('N', '-')} | "
                f"{r['theory_latency_us']} | {r.get('flops_str', r.get('flops', '-'))} | "
                f"{r.get('io_str', r.get('io', '-'))} | {r.get('params', '-')} | "
                f"{r.get('activation', '-')} | {r.get('flops_fwd_bwd', '-')} |"
            )
        if rows and "flops_utilization" in rows[0]:
            lines.append("")
            lines.append("| op | hw | measured_us | theory_us | gap_pct | flops_util | io_util |")
            lines.append("|---|---|---:|---:|---:|---|---|")
            for r in rows:
                fu = r.get("flops_utilization", "-")
                iu = r.get("io_utilization", "-")
                if isinstance(fu, dict):
                    fu = fu.get("base", fu)
                if isinstance(iu, dict):
                    iu = iu.get("base", iu)
                lines.append(
                    f"| {r['original_op']} | {r['hardware']} | {r.get('measured_duration_us', '-')} | "
                    f"{r['theory_latency_us']} | {r.get('theory_vs_measured_gap_pct', '-')}% | "
                    f"{fu} | {iu} |"
                )
    else:
        lines = [
            "| original_op | theory_op | shape | hardware | op_type | theory_latency_us | flops (summary) | io (elements) |",
            "|---|---|---|---|---|---:|---|---|",
        ]
        for r in rows:
            shape_s = json.dumps(r["shape"], ensure_ascii=False)
            flops_short = r["flops_str"]
            if len(flops_short) > 80:
                flops_short = flops_short[:77] + "..."
            io_short = r["io_str"]
            if len(io_short) > 40:
                io_short = io_short[:37] + "..."
            lines.append(
                f"| {r['original_op']} | {r['theory_op']} | `{shape_s}` | {r['hardware']} | {r['op_type']} | "
                f"{r['theory_latency_us']} | {flops_short} | {io_short} |"
            )
    return "\n".join(lines) + "\n"


class OpTheoryEstimate:
    """Theoretical performance estimation (``run_op`` roofline) for arbitrary aten/custom ops."""

    @staticmethod
    @click.command(
        "estimate",
        help="Estimate theoretical latency (μs) for one op and shape on multiple hardware backends.\n\n"
             "Shape formats (auto-detected):\n"
             "  --shape '[[4096,512],[512,32768]]'           profile style (list of tensor shapes)\n"
             "  --shape '[4096,512,32768]'                   flat params [M,K,N] (transformer.yaml style)\n"
             '  --shape \'{"inputs":[[4096,512],[512,32768]],"outputs":[[4096,32768]]}\'  with I/O\n'
             "  --trace-line '%json% aten::mm(<4096x512xbf16>, <512x32768xbf16>) -> <4096x32768xbf16>'",
    )
    @click.option("--op", "op_name", required=True, help="Operator name, e.g. aten::mm, aten::add_")
    @click.option(
        "--shape",
        default=None,
        help='Shape as JSON: \'[[4096,512],[512,32768]]\' (profile) or \'[4096,512,32768]\' (flat) or \'{"inputs":...,"outputs":...}\'.',
    )
    @click.option(
        "--trace-line",
        "trace_line",
        default=None,
        help='Trace line: \'%json% aten::mm(<4096x512xbf16>, <512x32768xbf16>) -> <4096x32768xbf16>\'. Auto-extracts op name and shape.',
    )
    @click.option(
        "--hw",
        multiple=True,
        default=DEFAULT_HW,
        show_default=True,
        help="Hardware key from theory device.yaml (repeatable).",
    )
    @click.option(
        "--upper-bound/--calibrated",
        "upper_bound",
        default=True,
        help="upper_bound=True (roofline, default) or False (calibrated curve from data/op_calibration/).",
    )
    @click.option("--json-out", "json_out", is_flag=True, help="Print JSON array instead of markdown table.")
    @click.option("--full", is_flag=True, default=False, help="Show all metrics: M/K/N, params, activation, flops_fwd_bwd.")
    @click.option("--duration", type=float, default=None, help="Measured latency (μs). If set, also computes flops/io utilization and gap.")
    @click.option("--calib-dir", default='data/op_calibration', help="Calibration data directory for --calibrated mode.")
    @click.option("-o", "--output", type=click.Path(), default=None, help="Write rendered report (stdout format) to this file.")
    @click.option("--out", "out_json", type=click.Path(), default=None,
                  help="Write machine-readable JSON payload (meta+summary+rows+errors) to this file. "
                       "CLI 三要素: exit code (0=ok / 1=no rows / 2=partial errors) + stderr log + 结果 JSON 落盘.")
    def estimate_cmd(
        op_name: str,
        shape: Optional[str],
        trace_line: Optional[str],
        hw: Tuple[str, ...],
        upper_bound: bool,
        json_out: bool,
        full: bool,
        duration: Optional[float],
        calib_dir: str,
        output: Optional[str],
        out_json: Optional[str],
    ) -> None:
        # Parse shape from --shape or --trace-line
        raw_input = trace_line if trace_line else shape
        if raw_input is None:
            raise click.ClickException("Either --shape or --trace-line is required.")
        try:
            shape_obj, output_shapes = normalize_shape(raw_input)
        except ValueError as e:
            raise click.ClickException(str(e)) from e

        # If trace-line provided, also extract op name
        if trace_line and '%' in trace_line:
            s = trace_line.strip().split('%')[-1]
            if '(' in s:
                auto_op = s[:s.index('(')].strip()
                if auto_op:
                    op_name = auto_op

        # Validate shape format compatibility with op type
        warning = validate_shape_for_op(op_name, shape_obj)
        if warning:
            click.echo(f"⚠ {warning}", err=True)

        # Load calibration data for --calibrated mode
        if not upper_bound:
            _load_calibration(hw, calib_dir)

        rows, errors = estimate_one(op_name, shape_obj, hw, upper_bound=upper_bound, duration=duration)
        _emit(
            rows, errors, json_out, output, full=full, out=out_json,
            meta={
                "cli": "theory estimate",
                "op": op_name,
                "shape": shape_obj,
                "hardware": list(hw),
                "upper_bound": upper_bound,
                "duration": duration,
            },
        )

    @staticmethod
    @click.command(
        "sample_report",
        help="Run a fixed battery of op/shape cases (user-requested) and print a multi-HW report.",
    )
    @click.option(
        "--hw",
        multiple=True,
        default=DEFAULT_HW,
        show_default=True,
        help="Hardware keys (repeatable).",
    )
    @click.option(
        "--upper-bound/--calibrated",
        "upper_bound",
        default=True,
        help="run_op upper_bound flag.",
    )
    @click.option("--json-out", "json_out", is_flag=True, help="JSON instead of markdown.")
    @click.option(
        "-o",
        "--output",
        type=click.Path(),
        default=None,
        help="Optional path to write the same report (stdout always printed).",
    )
    @click.option("--out", "out_json", type=click.Path(), default=None,
                  help="Write machine-readable JSON payload (meta+summary+rows+errors) to this file. "
                       "CLI 三要素: exit code + stderr log + 结果 JSON 落盘.")
    def sample_report_cmd(
        hw: Tuple[str, ...],
        upper_bound: bool,
        json_out: bool,
        output: Optional[str],
        out_json: Optional[str],
    ) -> None:
        cases: List[Tuple[str, list]] = [
            ("aten:mm", [[4096, 512], [512, 32768]]),
            ("aten::add_", [[7168], [7168]]),
            ("aten::add_", [[1536], [1536]]),
            ("aten::add_", [[512], [512]]),
            ("aten::mul_", [[264241152], [264241152]]),
            ("aten::mul_", [[58662400], [58662400]]),
            ("aten::cat", [[4096, 1, 512], [4096, 1, 512]]),
            ("aten::contiguous", [[4096, 1, 512]]),
        ]
        all_rows: List[dict] = []
        all_errors: List[Tuple[str, str, str]] = []
        for display_op, shape_obj in cases:
            rows, errs = estimate_one(display_op, shape_obj, hw, upper_bound=upper_bound)
            all_rows.extend(rows)
            for h, msg in errs:
                all_errors.append((display_op, h, msg))

        header = (
            "# Op theory sample report\n\n"
            "Theoretical latency from `theory.core.utils.op_exec.run_op` "
            f"(upper_bound={upper_bound}).\n\n"
        )
        if json_out:
            payload = {"rows": all_rows, "errors": [{"op": a, "hw": b, "error": c} for a, b, c in all_errors]}
            text = _json_dumps(payload)
        else:
            text = header + render_markdown_table(all_rows)
            if all_errors:
                text += "\n## Errors\n\n"
                for op_e, hw_e, msg in all_errors:
                    text += f"- **{op_e}** / `{hw_e}`: {msg}\n"
                text += "\n"

        click.echo(text)
        if output is not None:
            with open(output, "w", encoding="utf-8") as f:
                f.write(text)
            click.echo(f"Wrote {output}", err=True)
        if out_json is not None:
            payload = {
                "meta": {
                    "cli": "theory sample-report",
                    "hardware": list(hw),
                    "upper_bound": upper_bound,
                    "generated_at": _now_iso(),
                },
                "summary": {"rows": len(all_rows), "errors": len(all_errors), "all_ok": not all_errors},
                "rows": all_rows,
                "errors": [{"op": a, "hw": b, "error": c} for a, b, c in all_errors],
            }
            with open(out_json, "w", encoding="utf-8") as f:
                f.write(_json_dumps(payload))
            click.echo(f"Wrote {out_json} (machine-readable JSON)", err=True)
        if all_errors:
            click.echo(f"sample_report: {len(all_errors)} error(s), {len(all_rows)} row(s)", err=True)
        if all_errors and not all_rows:
            sys.exit(1)
        if all_errors and all_rows:
            sys.exit(2)


def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _emit(
    rows: List[dict],
    errors: List[Tuple[str, str]],
    json_out: bool,
    output: Optional[str],
    full: bool = False,
    out: Optional[str] = None,
    meta: Optional[dict] = None,
) -> None:
    if json_out:
        payload = {"rows": rows, "errors": [{"hw": h, "error": m} for h, m in errors]}
        text = _json_dumps(payload)
    else:
        text = render_markdown_table(rows, full=full)
        if errors:
            text += "\n### Errors\n\n"
            for h, m in errors:
                text += f"- `{h}`: {m}\n"
    click.echo(text)
    if output:
        with open(output, "w", encoding="utf-8") as f:
            f.write(text)
        click.echo(f"Wrote {output}", err=True)
    if out:
        payload = {
            "meta": dict(meta or {}, generated_at=_now_iso()),
            "summary": {"rows": len(rows), "errors": len(errors), "all_ok": not errors},
            "rows": rows,
            "errors": [{"hw": h, "error": m} for h, m in errors],
        }
        with open(out, "w", encoding="utf-8") as f:
            f.write(_json_dumps(payload))
        click.echo(f"Wrote {out} (machine-readable JSON)", err=True)
    if errors:
        click.echo(f"estimate: {len(errors)} error(s), {len(rows)} row(s) — exit 2 (partial) or 1 (no rows)", err=True)
    if errors and not rows:
        sys.exit(1)
    if errors and rows:
        sys.exit(2)


# Click multi-command group (registered in app.py)
@click.group(help="Theoretical op performance (roofline) via run_op.")
def theory_cli():
    pass


theory_cli.add_command(OpTheoryEstimate.estimate_cmd)
theory_cli.add_command(OpTheoryEstimate.sample_report_cmd)
