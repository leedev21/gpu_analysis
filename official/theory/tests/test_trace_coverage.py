#!/usr/bin/env python
"""Automated trace op coverage test.

Loads a trace oplist, runs run_op for each unique op, validates results.
Outputs PASS/FAIL/WARN per op +异常 review for unexpected results.

Usage:
    PYTHONPATH=<repo_root> python3 theory/tests/test_trace_coverage.py
    PYTHONPATH=<repo_root> python3 theory/tests/test_trace_coverage.py --trace <path>
    PYTHONPATH=<repo_root> python3 theory/tests/test_trace_coverage.py --hw H20SXM --hw GCU400
"""

import sys
import os
import io
import contextlib
import json
import argparse

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)


def extract_shape(op, trace_mapping=None):
    """Extract tensor shapes from trace op, applying trace mapping if available.

    Priority:
      1. within_dtype + mapping (correct tensor selection via trace/*.yaml)
      2. within_dtype without mapping (all tensors)
      3. only_name fallback (for named-param ops where within_dtype fails)
    """
    # Method 1: within_dtype with trace mapping (selects correct tensors)
    if trace_mapping:
        try:
            inp, _ = op.get_by_schema('within_dtype', trace_mapping)
            shapes = []
            for t in inp:
                if isinstance(t, dict) and 'size' in t:
                    s = t['size']
                    if isinstance(s, list) and all(isinstance(x, int) for x in s):
                        shapes.append(s)
                    elif isinstance(s, int):
                        shapes.append([s])
            if shapes:
                return shapes
        except Exception:
            pass

    # Method 2: within_dtype without mapping (all tensors)
    try:
        inp_data = op.inputs.get('within_dtype')
    except Exception:
        inp_data = None

    if inp_data:
        shapes = []
        for t in inp_data:
            if isinstance(t, dict) and 'size' in t:
                s = t['size']
                if isinstance(s, list) and all(isinstance(x, int) for x in s):
                    shapes.append(s)
                elif isinstance(s, int):
                    shapes.append([s])
        if shapes:
            return shapes

    # Method 3: only_name fallback (for named-param ops)
    # Apply trace mapping to select correct tensors from full arg list
    try:
        all_args = op.inputs.get('only_name')
        if all_args:
            if trace_mapping and 'inputs' in trace_mapping:
                # Select tensors at mapped indices from full arg list
                shapes = []
                for idx in trace_mapping['inputs']:
                    if idx < len(all_args) and isinstance(all_args[idx], dict):
                        s = all_args[idx].get('size')
                        if isinstance(s, list) and all(isinstance(x, int) for x in s):
                            shapes.append(s)
                        elif isinstance(s, int):
                            shapes.append([s])
                if shapes:
                    return shapes
            else:
                # No mapping: extract all tensors
                shapes = []
                for t in all_args:
                    if isinstance(t, dict) and 'size' in t:
                        s = t['size']
                        if isinstance(s, list) and all(isinstance(x, int) for x in s):
                            shapes.append(s)
                        elif isinstance(s, int):
                            shapes.append([s])
                if shapes:
                    return shapes
    except Exception:
        pass

    return None


def run_trace_test(trace_path, hw_list):
    """Run theory estimation on all ops in a trace file."""
    from theory.core.loaders.oplist_loader import Loader
    from theory.core.utils.op_exec import run_op
    from theory.core.collections.op.performance.base import op_object as perf_op_object

    with contextlib.redirect_stdout(io.StringIO()):
        loader = Loader(None)
        loader.load(None, {'path': trace_path, 'debug': {}})

    results = []
    for name in sorted(loader.objs.keys()):
        ops = loader.objs[name]
        sample = ops[0]

        # Get trace mapping for this op (from trace/*.yaml)
        trace_cfg = perf_op_object.trace_ops.get(name, {})
        trace_mapping = trace_cfg.get('mapping')

        shape = extract_shape(sample, trace_mapping)

        if shape is None:
            results.append({'op': name, 'count': len(ops), 'status': 'FAIL',
                            'reason': 'no tensor shape in trace', 'shape': None})
            continue

        # Run on first hardware only for status, collect all hw for detail
        hw_results = {}
        status = 'PASS'
        reason = ''
        for hw in hw_list:
            try:
                buf = io.StringIO(); old = sys.stdout; sys.stdout = buf
                res = run_op(hw, name, shape, upper_bound=True)
                sys.stdout = old
                ot = res.get('op_type', '?')
                lat = res.get('latency')
                hw_results[hw] = {'op_type': ot, 'latency': lat}

                if ot == 'failed' and lat != 0:
                    status = 'FAIL'
                    reason = f'{hw}: op_type=failed, latency={lat}'
                elif lat is None:
                    status = 'FAIL'
                    reason = f'{hw}: latency=None'
                elif lat > 1e8:
                    if status != 'FAIL':
                        status = 'WARN'
                        reason = f'{hw}: latency={lat:.1f}us (suspicious)'
            except MemoryError:
                sys.stdout = old
                status = 'FAIL'
                reason = f'{hw}: MemoryError'
            except Exception as e:
                sys.stdout = old
                status = 'FAIL'
                reason = f'{hw}: {type(e).__name__}: {str(e)[:50]}'

        first_hw = hw_list[0] if hw_list else 'N/A'
        first_res = hw_results.get(first_hw, {})
        detail = f"type={first_res.get('op_type', '?')} lat={first_res.get('latency', '?')}"
        if len(hw_list) > 1:
            for hw in hw_list[1:]:
                r = hw_results.get(hw, {})
                detail += f" | {hw}: {r.get('latency', '?')}"

        results.append({'op': name, 'count': len(ops), 'status': status,
                        'reason': reason if status != 'PASS' else detail,
                        'shape': str(shape)[:50], 'hw_results': hw_results})

    return results, loader.total


def print_report(results, total_ops, trace_path, hw_list):
    """Print test report +异常 review."""
    pass_n = sum(1 for r in results if r['status'] == 'PASS')
    warn_n = sum(1 for r in results if r['status'] == 'WARN')
    fail_n = sum(1 for r in results if r['status'] == 'FAIL')
    pass_inst = sum(r['count'] for r in results if r['status'] in ('PASS', 'WARN'))
    fail_inst = sum(r['count'] for r in results if r['status'] == 'FAIL')

    print(f'{"="*100}')
    print(f'Trace Coverage Test: {os.path.basename(trace_path)}')
    print(f'  HW: {", ".join(hw_list)}')
    print(f'  Total ops: {total_ops} instances, {len(results)} unique')
    print(f'  PASS: {pass_n}  WARN: {warn_n}  FAIL: {fail_n}')
    print(f'  Instances: PASS+WARN={pass_inst} ({pass_inst/total_ops*100:.1f}%)  FAIL={fail_inst} ({fail_inst/total_ops*100:.1f}%)')
    print(f'{"="*100}')
    print()

    # PASS/WARN table
    print(f'{"op_name":<55} {"cnt":>4} {"status":<6} {"detail"}')
    print(f'{"-"*55} {"-"*4} {"-"*6} {"-"*50}')
    for r in results:
        flag = '✅' if r['status'] == 'PASS' else '⚠️' if r['status'] == 'WARN' else '❌'
        print(f'{flag} {r["op"]:<53} {r["count"]:>4} {r["status"]:<6} {r["reason"]}')

    # Exception review
    exceptions = [r for r in results if r['status'] in ('FAIL', 'WARN')]
    if exceptions:
        print(f'\n{"="*100}')
        print(f'Exception Review ({len(exceptions)} ops)')
        print(f'{"="*100}')
        for r in exceptions:
            print(f'\n  {r["op"]} ({r["count"]}x) — {r["status"]}')
            print(f'    reason: {r["reason"]}')
            print(f'    shape:  {r["shape"]}')
            if r.get('hw_results'):
                for hw, res in r['hw_results'].items():
                    print(f'    {hw}: type={res.get("op_type")} lat={res.get("latency")}')

    return fail_n == 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Trace op coverage test')
    parser.add_argument('--trace', default=None,
                        help='Trace oplist file path')
    parser.add_argument('--hw', nargs='+', default=['H20SXM'],
                        help='Hardware list (default: H20SXM)')
    args = parser.parse_args()

    if args.trace is None:
        args.trace = '/home/zhong.li/mount_data/code/training/trace/model/CodeEnv2.6/Qwen3-3.5/Qwen35-35B_pretrain_E8_4KMB1GB16_BF16L4E128FGDo.oplist'

    if not os.path.exists(args.trace):
        print(f'ERROR: trace file not found: {args.trace}')
        sys.exit(1)

    results, total = run_trace_test(args.trace, args.hw)
    all_pass = print_report(results, total, args.trace, args.hw)
    sys.exit(0 if all_pass else 1)
