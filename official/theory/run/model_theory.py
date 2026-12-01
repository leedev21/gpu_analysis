#!/usr/bin/env python
#
# Copyright 2024 Enflame. All Rights Reserved.
#

import click
import json
import os
import time

from theory.core.loaders import loader
from theory.core import Module
from theory.core.common.scheduler import Scheduler
from theory.core.backend.hardware import hw_loader


class ModelTheory:
    """Model theory analysis module — uses Scheduler directly (same pattern as test_model_theory.py)."""

    @staticmethod
    @click.command(help='Model theory performance analysis tool')
    @click.option('--path', type=str, required=True,
                 help='Model configuration file path (e.g. readout/model/H100PCIE_qwen3_5_35b_pretrain_bf16_4k.yaml)')
    @click.option('--hw', type=str, multiple=True, default=['A100SXM'],
                 help='Specify hardware type, can specify multiple, e.g.: --hw A100SXM --hw H20SXM')
    @click.option('--n_device', type=int, default=1,
                 help='Number of devices')
    @click.option('--output', type=str, default='model_theory_output',
                 help='Output directory path')
    @click.option('--case_name', type=str, default=None,
                 help='Test case name (default inferred from model path)')
    @click.option('--draw', is_flag=True, default=True,
                 help='Whether to draw result charts')
    @click.option('--op_table', type=str, default=None,
                 help='Dump per-phase per-op theory table (JSON) — q36 Phase3 '
                      'single-source contract: alignment scripts join this table '
                      'instead of carrying local estimators (ms-e5d76e48)')
    @click.option('--trace', type=str, default=None,
                 help='Export chrome-trace (Perfetto-loadable) JSON per mode — '
                      'writes <prefix>.upper.trace.json / <prefix>.curve.trace.json. '
                      'Events follow Scheduler emission order; ts = serial busy '
                      'timeline per hw (pid), tid = callsite module_path (PD-2, '
                      'ms-e5d76e48 roadmap §3)')
    def theory(path, hw, n_device, output, case_name, draw, op_table, trace):
        """Run model theory analysis using Scheduler directly."""
        if not os.path.exists(path):
            click.echo(f"Error: Model configuration file not found: {path}")
            return

        os.makedirs(output, exist_ok=True)

        if case_name is None:
            case_name = os.path.basename(os.path.normpath(path))
            if not case_name:
                case_name = 'model_analysis'

        hw_cfg = {'hardware': list(hw), 'n_device': n_device}
        update_cfg = {'path': path, 'hw_cfg': hw_cfg}

        click.echo(f"Starting model analysis: {os.path.basename(path)}")
        click.echo(f"Hardware type: {', '.join(hw)}")
        click.echo(f"Number of devices: {n_device}")
        click.echo(f"Test case name: {case_name}")

        start_time = time.time()

        run_config = loader.load('run_config', cfg=update_cfg)['this']
        graph = Module(update_cfg.get('graph', 'transformer'), 'graph')
        runner = Scheduler(case_name, run_config, hw_loader)
        runner.create_schedule(graph, create_by_conf=True)
        result = runner()

        elapsed_time = time.time() - start_time
        click.echo(f"Analysis completed, total execution time: {elapsed_time:.2f} seconds")
        click.echo(f"Results saved to: {output}")
        if op_table or trace:
            modes = _both_modes(result, runner, case_name, run_config, graph)
        if op_table:
            dump_op_table(modes, op_table, path, hw, n_device, case_name)
        if trace:
            dump_traces(modes, trace, case_name)
        return result


def _both_modes(result, runner, case_name, run_config, graph):
    """upper (入口缺省 roofline) + curve (config_upper_bound=False, 进程内即弃)
    双模式一次收集 — dump_op_table / dump_traces 共用, 避免重复跑 curve 腿
    (d7d2259 pin campaign 纪律: 不翻转任何全局缺省)。"""
    import contextlib
    import io as _io
    modes = {'upper': _collect_ops(result, runner)}
    runner2 = Scheduler(case_name + '_curve', run_config, hw_loader)
    runner2.create_schedule(graph, create_by_conf=True)
    runner2.config_upper_bound = False
    with contextlib.redirect_stdout(_io.StringIO()):
        result2 = runner2()
    modes['curve'] = _collect_ops(result2, runner2)
    return modes


def _collect_ops(result, runner):
    """result['op'] 行 → 规范化 op 行 (per-instance 除数来自 config 符号)。"""
    counts = _layer_counts(runner)
    ops = []
    for row in result.get('op') or []:
        item, test_id, iter_num, data = row
        phase = 'prefill' if not iter_num else 'decode'
        mpath = str(data.get('module_path') or '')
        tail = mpath.rsplit('>', 1)[-1].strip() if mpath else ''
        # PD-4 (2026-11-16): 优先消费 module.py 发射的 layer_instances (直接父
        # 模块 num_layers 聚合除数, 见 Module.__call__); _layer_counts tail 表
        # 仅作旧表/无标记行 fallback (sglang GDNAttnSgl/FAAttnSgl 命中同值,
        # megatron train tail 此前全落 default=1 是 per_inst 虚高根因)。
        inst = data.get('layer_instances') or counts.get(tail, counts['default'])
        dur = data.get('duration')
        rec = {
            'hw': test_id, 'phase': phase, 'op': str(item),
            'module_path': mpath, 'instances': inst, 'iter': iter_num,
            'duration_us': _jsonable(dur),
            'per_inst_us': _jsonable(dur / inst) if dur is not None else None,
            'io': _jsonable(data.get('io')),
            'flops': _jsonable(data.get('flops')),
            'dtype': data.get('dtype'),
            'input_shape': _jsonable(data.get('input_shape')),
        }
        for k in ('M', 'K', 'N', 'B', 'T', 'E', 'ROWS', 'E_ACT', 'weight',
                  'forward_activation', 'compute_pattern', 'precision'):
            if k in data:
                rec[k] = _jsonable(data[k])
        ops.append(rec)
    model_meta = {}
    for item, test_id, data in result.get('model') or []:
        stages = {}
        for stage, sd in (data or {}).items():
            if isinstance(sd, dict):
                stages[stage] = {k: _jsonable(v) for k, v in sd.items()
                                 if not isinstance(v, (dict, list))}
        model_meta[test_id] = stages
    return {'layer_counts': counts, 'ops': ops, 'model': model_meta}


def dump_op_table(modes, out_path, conf_path, hw_list, n_device, case_name):
    """入口 per-phase per-op 表导出 (q36 Phase3 单源契约, ms-e5d76e48 卡4)。

    双模式一次落盘: upper (roofline 上界, 入口缺省 — 模型级轴/卡3 口径
    连续) + curve (efficiency.yaml 工程包络 — q36 op 级判定标准, d7d2259,
    对齐脚本 join 消费面)。行粒度: 每 (hw, phase, op, callsite) 一行,
    module_path 区分 callsite; duration_us = 入口原口径 (所属模块全部
    层实例的每步聚合); instances = 每步该 op 的层实例数 (GDN/FA 分裂层
    或 1); per_inst_us = duration_us / instances — 与对齐脚本
    meas_per_inst (kern_us/count) 同口径, q36_gate 直接消费。
    modes 由 _both_modes 提供 (不翻转任何全局缺省)。
    """
    doc = {
        'schema': 'q36_theory_entry_op_table/2',
        'case': case_name, 'conf_path': conf_path, 'hw': list(hw_list),
        'n_device': n_device, 'modes': modes,
        'contract': 'modes.curve.ops[].per_inst_us = duration_us/instances; '
                    'join with module_graph meas_per_inst via q36_gate v2 '
                    '(single gate); modes.upper = 入口缺省 roofline (模型级轴)',
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or '.', exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    click.echo(f"op table -> {out_path} (curve {len(modes['curve']['ops'])} + "
               f"upper {len(modes['upper']['ops'])} rows, hw={list(hw_list)})")


def dump_traces(modes, out_prefix, case_name):
    """Chrome/Perfetto trace 导出 (PD-2, roadmap §3, ms-e5d76e48)。

    每模式一文件: <prefix>.upper.trace.json / <prefix>.curve.trace.json。
    事件 = modes.X.ops 规范化行 (与 op_table 同源同契约):
    - ph=X, name=op, pid=hw (int + process_name 元数据), tid=callsite
      module_path (int + thread_name 元数据), args 携 phase/iter/instances/
      per_inst_us/io/flops/dtype/input_shape;
    - ts = 每 hw 串行 busy 时钟 (Scheduler 发射序), dur=duration_us —
      Σdur per (hw, phase) 与 op_table 同模式 Σduration_us 逐位一致
      (同源行, 验收门 0 偏差);
    - 不含 launch/host (busy 仿真口径, C4 终裁: op 级理论不含 launch)。
    """
    written = []
    for mode, data in modes.items():
        events = []
        pid_of, tid_of, clocks = {}, {}, {}
        for rec in data['ops']:
            hw = str(rec['hw'])
            if hw not in pid_of:
                pid_of[hw] = 1000 + len(pid_of)
                events.append({'ph': 'M', 'name': 'process_name',
                               'pid': pid_of[hw], 'args': {'name': hw}})
            pid = pid_of[hw]
            path = rec.get('module_path') or rec['op']
            tkey = (pid, path)
            if tkey not in tid_of:
                tid_of[tkey] = 100 + len(tid_of)
                events.append({'ph': 'M', 'name': 'thread_name', 'pid': pid,
                               'tid': tid_of[tkey], 'args': {'name': path}})
            dur = float(rec.get('duration_us') or 0.0)
            ts = clocks.get(pid, 0.0)
            clocks[pid] = ts + dur
            args = {'mode': mode}
            for key in ('phase', 'iter', 'instances', 'per_inst_us', 'io',
                        'flops', 'dtype', 'input_shape'):
                if rec.get(key) is not None:
                    args[key] = rec[key]
            events.append({'ph': 'X', 'cat': 'op', 'name': rec['op'],
                           'pid': pid, 'tid': tid_of[tkey],
                           'ts': ts, 'dur': dur, 'args': args})
        doc = {'traceEvents': events,
               'otherData': {'schema': 'q36_model_theory_trace/1',
                             'case': case_name, 'mode': mode,
                             'source': 'model_theory.py --trace',
                             'contract': 'Σdur per (hw,phase) == op_table '
                                         'modes.<mode> Σduration_us (0 diff)'}}
        out = f"{out_prefix}.{mode}.trace.json"
        os.makedirs(os.path.dirname(os.path.abspath(out)) or '.', exist_ok=True)
        with open(out, 'w', encoding='utf-8') as f:
            json.dump(doc, f, ensure_ascii=False)
        written.append((mode, out, len(events)))
    for mode, out, n_ev in written:
        click.echo(f"trace[{mode}] -> {out} ({n_ev} events)")
    return written


def _layer_counts(runner):
    """Per-module layer instance counts for per-instance normalization.

    q36 混合层 (HF layer_types 3×GDN + 1×FA, LAF): GDNAttnSgl 行聚合 ×n_gdn,
    FAAttnSgl ×n_fa; MOE/共享行本就是单层实例 (num_layers=1 模块, 汇报于
    缩放前)。除数只来自 config 符号 (L/LAF), 不含手写魔数。
    """
    counts = {'default': 1}
    try:
        cfg = runner.model.config
        total = int(cfg.shape('num_layers') or 0)
        laf = int(cfg.shape('LAF') or 0)
        if total and laf and laf > 0:
            n_fa = total // laf
            counts['GDNAttnSgl'] = total - n_fa
            counts['FAAttnSgl'] = n_fa
    except Exception:
        pass
    return counts


def _jsonable(v):
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (int,)) or v is None or isinstance(v, str) or isinstance(v, bool):
        return v
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v)
