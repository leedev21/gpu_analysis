"""PD-2 (ms-e5d76e48 roadmap §3): dump_traces chrome-trace 导出回归。

跑法: PYTHONPATH=<theory_root> python -m pytest tests/test_model_theory_trace.py -q

契约: trace 事件与 op_table 同源 — Σdur per (hw, phase) 逐位等于
modes.<mode>.ops Σduration_us; ts = 每 hw 串行 busy 时钟 (Scheduler
发射序); duration_us=None 行落 dur=0 事件 (不丢行)。
"""
import json

from theory.run.model_theory import dump_traces


def _modes():
    ops = [
        {'hw': 'H20SXM', 'phase': 'prefill', 'op': 'op::MM',
         'module_path': 'a>mm', 'instances': 1, 'iter': 0,
         'duration_us': 10.0, 'per_inst_us': 10.0, 'io': 100, 'flops': 200,
         'dtype': 'fp8', 'input_shape': [1, 1]},
        {'hw': 'H20SXM', 'phase': 'decode', 'op': 'op::MM',
         'module_path': 'a>mm', 'instances': 30, 'iter': 1,
         'duration_us': 5.0, 'per_inst_us': 5.0, 'io': 10, 'flops': 20,
         'dtype': 'fp8', 'input_shape': [1, 1]},
        {'hw': 'H20SXM', 'phase': 'decode', 'op': 'op::Add',
         'module_path': 'a>mm', 'instances': 1, 'iter': 1,
         'duration_us': 2.0, 'per_inst_us': 2.0, 'io': 1, 'flops': 2,
         'dtype': 'fp8', 'input_shape': [1, 1]},
        {'hw': 'H20SXM', 'phase': 'decode', 'op': 'op::Add',
         'module_path': 'b>add', 'instances': 1, 'iter': 1,
         'duration_us': None, 'per_inst_us': None, 'io': 1, 'flops': 2,
         'dtype': 'fp8', 'input_shape': [1, 1]},
    ]
    return {'upper': {'ops': [dict(r) for r in ops]},
            'curve': {'ops': [dict(r) for r in ops]}}


def test_dump_traces_format_and_sums(tmp_path):
    prefix = str(tmp_path / 't')
    written = dump_traces(_modes(), prefix, 'unittest')
    assert {m for m, _, _ in written} == {'upper', 'curve'}
    for mode in ('upper', 'curve'):
        doc = json.load(open(f'{prefix}.{mode}.trace.json'))
        assert doc['otherData']['schema'] == 'q36_model_theory_trace/1'
        evs = doc['traceEvents']
        xevs = [e for e in evs if e['ph'] == 'X']
        mevs = [e for e in evs if e['ph'] == 'M']
        assert len(xevs) == 4 and len(mevs) == 3  # 1 process + 2 thread names
        assert all(isinstance(e['ts'], (int, float)) and e['dur'] >= 0
                   for e in xevs)
        pid_hw = {e['pid']: e['args']['name'] for e in mevs
                  if e['name'] == 'process_name'}
        assert pid_hw and set(pid_hw.values()) == {'H20SXM'}
        h20 = sorted(xevs, key=lambda e: e['ts'])
        assert abs(h20[0]['ts'] - 0.0) < 1e-12 and h20[0]['dur'] == 10.0
        assert abs(h20[1]['ts'] - 10.0) < 1e-12
        assert abs(h20[2]['ts'] - 15.0) < 1e-12
        assert abs(h20[3]['dur'] - 0.0) < 1e-12  # None duration -> dur=0 事件不丢行
        tsum = {}
        for e in xevs:
            key = (pid_hw[e['pid']], e['args']['phase'])
            tsum[key] = tsum.get(key, 0.0) + e['dur']
        assert tsum == {('H20SXM', 'prefill'): 10.0, ('H20SXM', 'decode'): 7.0}
        tss = [e['ts'] for e in h20]
        assert tss == sorted(tss)  # 串行 busy 时钟单调
