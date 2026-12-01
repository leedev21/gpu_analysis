#!/usr/bin/env python
#
# Copyright 2024 Enflame. All Rights Reserved.
#

import click
import os
import numpy as np
import json
from datetime import datetime
from tqdm import tqdm
from theory.core.utils.op_exec import OpExecutor
from theory.run.mm_multi_hw_report import (
    write_all_fa_ops_multi_hw_logs,
    write_all_io_ops_multi_hw_logs,
    write_all_unary_1d_io_pair_multi_hw_logs,
    write_fa_merged_flash_attn_func_multi_hw_log,
    write_fa_op_multi_hw_log,
    write_io_op_multi_hw_log,
    write_mm_multi_hw_log,
    write_te_rmsnorm_bwd_io_pair_multi_hw_log,
    write_te_rmsnorm_fwd_io_pair_multi_hw_log,
    write_unary_1d_io_pair_bundle_log,
    write_unary_1d_io_pair_multi_hw_log,
)


def _safe_filename_part(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)[:200]


class OpCalibration:
    """Operator calibration module"""

    @staticmethod
    def _draw(entry_key: str, data: dict, path: str) -> None:
        """Plot utilization / duration / gap from ``OpExecutor.run_op_calibration`` JSON-shaped dict."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        os.makedirs(path, exist_ok=True)
        safe = _safe_filename_part(entry_key)

        x_rows = np.atleast_2d(np.asarray(data["x_data"], dtype=float))
        eff_rows = np.atleast_2d(np.asarray(data["efficiency"], dtype=float))
        cal_rows = data.get("efficiency_calib") or []
        ver_rows = data.get("efficiency_verify") or []

        duration = np.asarray(data["duration"], dtype=float).ravel()
        theory_upper = np.asarray(data["theory_upper"], dtype=float).ravel()
        theory_calib = np.asarray(data["theory_calib"], dtype=float).ravel()
        gap_upper = np.asarray(data["gap_upper"], dtype=float).ravel()
        gap_calib = np.asarray(data["gap_calib"], dtype=float).ravel()

        n_groups = x_rows.shape[0]
        for g in range(n_groups):
            suffix = f"_g{g}" if n_groups > 1 else ""
            xg = x_rows[g].ravel()
            yg = eff_rows[g].ravel()
            if xg.size == 0 or yg.size == 0:
                continue
            cal = np.asarray(cal_rows[g], dtype=float).ravel() if g < len(cal_rows) else None
            ver = np.asarray(ver_rows[g], dtype=float).ravel() if g < len(ver_rows) else None

            fig, ax = plt.subplots()
            ax.scatter(xg, yg, label="utilization")
            if cal is not None and cal.size == xg.size:
                ax.plot(xg, cal, color="red", label="calibration")
            if ver is not None and ver.size == xg.size:
                ax.plot(xg, ver, color="orange", label="verification")
            ax.set_xlabel("log(metric)")
            ax.set_ylabel("efficiency (%)")
            ax.set_title(f"utilization {entry_key} group {g}")
            ax.legend()
            fig.savefig(f"{path}/savefig_{safe}{suffix}_utilization.png", transparent=True, bbox_inches="tight")
            plt.close(fig)

        # Duration / theory: align with first group x (same row count as duration)
        x0 = x_rows[0].ravel()
        if x0.size == duration.size:
            fig, ax = plt.subplots()
            ax.scatter(x0, duration, label="measured")
            ax.scatter(x0, theory_upper, color="red", label="theory_upper")
            ax.scatter(x0, theory_calib, color="orange", label="theory_calib")
            ax.set_xlabel("log(metric)")
            ax.set_ylabel("duration (us)")
            ax.set_title(f"duration {entry_key}")
            ax.legend()
            fig.savefig(f"{path}/savefig_{safe}_duration.png", transparent=True, bbox_inches="tight")
            plt.close(fig)

            fig, ax = plt.subplots()
            snd = float(np.max(duration) / 10) if duration.size else 0.0
            ax.errorbar(
                x0,
                duration,
                yerr=gap_upper,
                fmt="-",
                elinewidth=2,
                capsize=2,
                capthick=1,
                ecolor="red",
                label="gap vs upper theory",
                barsabove=True,
            )
            ax.errorbar(
                x0,
                duration + snd,
                yerr=gap_calib,
                fmt="|",
                elinewidth=2,
                capsize=2,
                capthick=1,
                ecolor="orange",
                label="gap vs calib theory",
                barsabove=True,
            )
            ax.set_xlabel("log(metric)")
            ax.set_ylabel("duration (us)")
            ax.set_title(f"theory gap (%) {entry_key}")
            ax.legend()
            fig.savefig(f"{path}/savefig_{safe}_difference.png", transparent=True, bbox_inches="tight")
            plt.close(fig)

        plt.close("all")

    @staticmethod
    @click.command(help='Operator benchmark testing tool')
    @click.option('--method', type=str, default='asymmetric_sigmoid',
                 help='Fitting method, default is asymmetric_sigmoid')
    @click.option('--case', type=click.Choice(['IO', '2D', '1D', 'Comm', 'FA']), multiple=True,
                 help='Case types to process, can specify multiple cases')
    @click.option('--input', type=str, default='../readout/op-list',
                 help='Input directory path')
    @click.option('--output', type=str, default='data/op_calibration',
                 help='Output directory path (JSON + figures when --draw)')
    @click.option('--draw', is_flag=True, default=False,
                 help='Save matplotlib PNGs (utilization / duration / gap) under --output')
    def calibrate(method, case, input, output, draw):
        """Run operator calibration process"""
        # If no cases specified, use default cases
        case_list = list(case) if case else ['IO', '2D', '1D', 'Comm', 'FA']

        # Create OpExecutor instance
        executor = OpExecutor()
        # Create output directory if it doesn't exist
        os.makedirs(output, exist_ok=True)

        # Generate standardized filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"calibration_{'_'.join(case_list)}_{timestamp}.json"
        filepath = os.path.join(output, filename)

        # Initialize data collection dictionary
        all_data = {}

        # Process each case
        for c in tqdm(case_list, desc="Running calibration"):
            # Run calibration and collect data
            data = executor.run_op_calibration(method, c, input)
            hw_info = executor.get_hardware_info()
            all_data.update(data)

            # Save specific case operator data
            ops = executor.select_data_group(c)
            ops_path = os.path.join(output, f"{c}_ops.json")
            with open(ops_path, 'w') as f:
                json.dump(ops, f, indent=4)

            # Save specific case hardware information
            hw_info_path = os.path.join(output, f"{c}_hw_info.json")
            with open(hw_info_path, 'w') as f:
                json.dump(hw_info, f, indent=4)

        # Get method information and display parameters
        method_info = executor.get_method_list()
        display_name = executor.get_plot_params()

        # Save method information
        with open(os.path.join(output, "method.json"), 'w') as f:
            json.dump(method_info, f, indent=4)

        # Save display name parameters
        with open(os.path.join(output, "display_name.json"), 'w') as f:
            json.dump(display_name, f, indent=4)

        # Save collected calibration data
        print(f"Saving calibration data to {filepath}...")
        with open(filepath, 'w') as f:
            json.dump(all_data, f, indent=4)
        print("Calibration data saved successfully!")

        if draw:
            for entry_key, entry_data in all_data.items():
                try:
                    OpCalibration._draw(entry_key, entry_data, output)
                except Exception as exc:
                    print(f"[draw] skip {entry_key!r}: {exc}")

    @staticmethod
    @click.command(
        "mm_multi_hw_log",
        help=(
            "Wide-table aten::mm .log for GC400/H20/A100/H100: readout duration_min from 2026_Q2 logs; "
            "theory_latency via op_exec.run_op(upper_bound=False); "
            "flops_efficiency(%) via op_efficiency (same as calibration). "
            "Uses ReportGenerator for pipe-table layout."
        ),
    )
    @click.option(
        "--input",
        type=str,
        default="readout/op-list/2026_Q2",
        help="Directory containing readout *.log files (e.g. readout/op-list/2026_Q2)",
    )
    @click.option(
        "--output",
        type=str,
        default="data/op_calibration/aten_mm_multi_hw_2026_Q2.log",
        help="Output .log path (pipe table from ReportGenerator)",
    )
    def mm_multi_hw_log(input, output):
        """Emit multi-hardware aten::mm comparison log (see mm_multi_hw_report)."""
        path = write_mm_multi_hw_log(input, output)
        print(f"Wrote {path}")

    @staticmethod
    @click.command(
        "io_multi_hw_log",
        help=(
            "Wide-table IO-op .log(s) for GC400/H20/A100/H100 (same set as op calibrate case IO): "
            "readout duration_min; theory_latency via run_op(upper_bound=False); "
            "io_efficiency(%) via op_efficiency. Without --op, writes one file per IO op under "
            "--output-dir. With --op, writes a single --output file."
        ),
    )
    @click.option(
        "--input",
        type=str,
        default="readout/op-list/2026_Q2",
        help="Directory containing readout *.log files",
    )
    @click.option(
        "--op",
        "op_name",
        type=str,
        default=None,
        help="Single op, e.g. aten::add. Omit to generate all IO calibration ops that align on four HWs.",
    )
    @click.option(
        "--output",
        type=str,
        default=None,
        help="Output .log path when --op is set (default: readout/theory/io_multi_hw_<op>_2026_Q2.log)",
    )
    @click.option(
        "--output-dir",
        "output_dir",
        type=str,
        default="readout/theory/io_multi_hw_2026_Q2",
        help="Directory for per-op logs when --op is omitted",
    )
    @click.option(
        "--suffix",
        type=str,
        default="2026_Q2",
        help="Filename suffix when writing multiple files (io_multi_hw_<op>_<suffix>.log)",
    )
    def io_multi_hw_log(input, op_name, output, output_dir, suffix):
        """Emit multi-hardware IO comparison log(s)."""
        if op_name:
            out = output or os.path.join(
                "readout/theory",
                f"io_multi_hw_{op_name.replace('::', '_')}_{suffix}.log",
            )
            path = write_io_op_multi_hw_log(input, out, op_name)
            print(f"Wrote {path}")
        else:
            paths = write_all_io_ops_multi_hw_logs(input, output_dir, suffix=suffix)
            if not paths:
                print("[io_multi_hw] no IO multi-HW logs written (no op had four-way overlap).")
            for p in paths:
                print(f"Wrote {p}")

    @staticmethod
    @click.command(
        "io_1d_pair_multi_hw_log",
        help=(
            "Wide-table .log(s) for unary 1D ops (silu/div/cos/sin/sigmoid): per HW both "
            "flops_1D_efficiency(%%) and io_efficiency(%%) from op_efficiency (upper_bound=False), "
            "plus theory_latency. Same readout layout as io_multi_hw_log but filtered to those ops."
        ),
    )
    @click.option(
        "--input",
        type=str,
        default="readout/op-list/2026_Q2",
        help="Directory containing readout *.log files",
    )
    @click.option(
        "--op",
        "op_name",
        type=str,
        default=None,
        help="Single op, e.g. aten::silu. Omit to generate all unary-1D ops with nonempty-HW row overlap.",
    )
    @click.option(
        "--output",
        type=str,
        default=None,
        help="Output .log path when --op is set (default: readout/theory/io_1d_pair_<op>_2026_Q2.log)",
    )
    @click.option(
        "--output-dir",
        "output_dir",
        type=str,
        default="readout/theory/io_1d_pair_2026_Q2",
        help="Directory for per-op logs when --op is omitted",
    )
    @click.option(
        "--suffix",
        type=str,
        default="2026_Q2",
        help="Filename suffix (io_1d_pair_<op>_<suffix>.log)",
    )
    @click.option(
        "--bundle-output",
        "bundle_output",
        type=str,
        default=None,
        help=(
            "When batching (no --op): also write one combined .log with all five ops in order "
            "(silu→div→cos→sin→sigmoid). Default: <output-dir>/io_1d_pair_unary1d_bundle_<suffix>.log"
        ),
    )
    @click.option(
        "--no-bundle",
        "no_bundle",
        is_flag=True,
        default=False,
        help="When batching: skip the combined bundle file.",
    )
    def io_1d_pair_multi_hw_log(
        input, op_name, output, output_dir, suffix, bundle_output, no_bundle
    ):
        """Emit multi-HW logs with both 1D FLOPS and IO efficiency columns."""
        if op_name:
            out = output or os.path.join(
                "readout/theory",
                f"io_1d_pair_{op_name.replace('::', '_')}_{suffix}.log",
            )
            path = write_unary_1d_io_pair_multi_hw_log(input, out, op_name)
            print(f"Wrote {path}")
        else:
            paths = write_all_unary_1d_io_pair_multi_hw_logs(
                input, output_dir, suffix=suffix
            )
            if not paths:
                print(
                    "[io_1d_pair] no unary-1D multi-HW logs written "
                    "(no op had common rows on hardware with readouts)."
                )
            for p in paths:
                print(f"Wrote {p}")
            if not no_bundle:
                bpath = bundle_output or os.path.join(
                    output_dir, f"io_1d_pair_unary1d_bundle_{suffix}.log"
                )
                bwritten = write_unary_1d_io_pair_bundle_log(
                    input, bpath, suffix=suffix
                )
                print(f"Wrote {bwritten}")

    @staticmethod
    @click.command(
        "te_rmsnorm_fwd_1d_pair_multi_hw_log",
        help=(
            "Wide-table .log for te::rmsnorm_fwd (same columns as io_1d_pair_multi_hw_log): per HW "
            "flops_1D_efficiency(%%) (1D channel from op_efficiency; theory uses RMSNorm 1D+SFU) and "
            "io_efficiency(%%). Row keys = intersection over hardware that have readout logs; "
            "profiles with no data (e.g. missing A100/H100) get N/A columns."
        ),
    )
    @click.option(
        "--input",
        type=str,
        default="readout/op-list/2026_Q2",
        help="Directory containing readout *.log files (te-rmsnorm_fwd forward logs)",
    )
    @click.option(
        "--output",
        type=str,
        default=None,
        help="Output .log path (default: readout/theory/io_1d_pair_te_rmsnorm_fwd_<suffix>.log)",
    )
    @click.option(
        "--suffix",
        type=str,
        default="2026_Q2",
        help="Filename suffix when --output is omitted",
    )
    def te_rmsnorm_fwd_1d_pair_multi_hw_log(input, output, suffix):
        """Emit te::rmsnorm_fwd multi-HW 1D+IO efficiency log."""
        out = output or os.path.join(
            "readout/theory",
            f"io_1d_pair_te_rmsnorm_fwd_{suffix}.log",
        )
        path = write_te_rmsnorm_fwd_io_pair_multi_hw_log(input, out)
        print(f"Wrote {path}")

    @staticmethod
    @click.command(
        "te_rmsnorm_bwd_1d_pair_multi_hw_log",
        help=(
            "Wide-table .log for te::rmsnorm_bwd (same columns as te_rmsnorm_fwd_1d_pair_multi_hw_log): "
            "per HW flops_1D_efficiency(%%) and io_efficiency(%%); theory uses RMSNorm bwd 1D+SFU. "
            "Launcher input: dy/x [M,N], rstd [M] fp32, weight [N]."
        ),
    )
    @click.option(
        "--input",
        type=str,
        default="readout/op-list/2026_Q2",
        help="Directory containing readout *.log files (te-rmsnorm_bwd forward logs)",
    )
    @click.option(
        "--output",
        type=str,
        default=None,
        help="Output .log path (default: readout/theory/io_1d_pair_te_rmsnorm_bwd_<suffix>.log)",
    )
    @click.option(
        "--suffix",
        type=str,
        default="2026_Q2",
        help="Filename suffix when --output is omitted",
    )
    def te_rmsnorm_bwd_1d_pair_multi_hw_log(input, output, suffix):
        """Emit te::rmsnorm_bwd multi-HW 1D+IO efficiency log."""
        out = output or os.path.join(
            "readout/theory",
            f"io_1d_pair_te_rmsnorm_bwd_{suffix}.log",
        )
        path = write_te_rmsnorm_bwd_io_pair_multi_hw_log(input, out)
        print(f"Wrote {path}")

    @staticmethod
    @click.command(
        "fa_multi_hw_log",
        help=(
            "Flash-attention multi-HW .log(s): readout duration_min; theory_latency via "
            "run_op(upper_bound=False, causal from log); per HW report flops_2D_efficiency(%%), "
            "flops_1D_efficiency(%%), flops_SFU_efficiency(%%), and io_efficiency(%%) from "
            "op_efficiency (upper_bound=False). Requires Q/K/V ``_tensor`` columns."
        ),
    )
    @click.option(
        "--input",
        type=str,
        default="readout/op-list/2026_Q2",
        help="Directory containing readout *.log files",
    )
    @click.option(
        "--op",
        "op_name",
        type=str,
        default=None,
        help=(
            "Single FA op, e.g. flash_attn::flash_attn_func. Omit to write one file per op "
            "that has four-way overlap."
        ),
    )
    @click.option(
        "--output",
        type=str,
        default=None,
        help="Output .log path when --op is set",
    )
    @click.option(
        "--output-dir",
        "output_dir",
        type=str,
        default="readout/theory/fa_multi_hw_2026_Q2",
        help="Directory for per-op logs when --op is omitted",
    )
    @click.option(
        "--suffix",
        type=str,
        default="2026_Q2",
        help="Filename suffix (fa_multi_hw_<op>_<suffix>.log)",
    )
    def fa_multi_hw_log(input, op_name, output, output_dir, suffix):
        """Emit FA multi-HW comparison log(s) with 2D/1D/SFU/IO efficiency columns."""
        if op_name:
            out = output or os.path.join(
                "readout/theory",
                f"fa_multi_hw_{op_name.replace('::', '_')}_{suffix}.log",
            )
            path = write_fa_op_multi_hw_log(input, out, op_name)
            print(f"Wrote {path}")
        else:
            paths = write_all_fa_ops_multi_hw_logs(input, output_dir, suffix=suffix)
            if not paths:
                print(
                    "[fa_multi_hw] no FA multi-HW logs written "
                    "(no op had four-way overlap on all hardware)."
                )
            for p in paths:
                print(f"Wrote {p}")

    @staticmethod
    @click.command(
        "fa_merged_flash_attn_func_multi_hw_log",
        help=(
            "Merge flash_attn::flash_attn_func and flash_attn::flash_attn_interface.flash_attn_func readouts "
            "by (_tensor, _tensor_1, _tensor_2, causal, deterministic, dtype); per HW pick min duration_min "
            "when both exist. Theory uses flash_attn::flash_attn_func. Same efficiency columns as fa_multi_hw_log."
        ),
    )
    @click.option(
        "--input",
        type=str,
        default="readout/op-list/2026_Q2",
        help="Directory containing readout *.log files",
    )
    @click.option(
        "--output",
        type=str,
        default="readout/theory/fa_multi_hw_2026_Q2/fa_merged_flash_attn_funcs_2026_Q2.log",
        help="Output merged .log path",
    )
    def fa_merged_flash_attn_func_multi_hw_log(input, output):
        path = write_fa_merged_flash_attn_func_multi_hw_log(input, output)
        print(f"Wrote {path}")


if __name__ == "__main__":
    # theory op calibrate --input --input=readout/op-list/2026_Q2
    OpCalibration.calibrate.main(standalone_mode=True)
