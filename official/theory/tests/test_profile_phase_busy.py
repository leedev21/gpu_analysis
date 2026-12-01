"""W1 tests: torch_loader 相位插件化 + eid innermost 归因 + per-step busy/gap
共用件 + Graph 注解 pid 自适应 (theory profile 基座通用化, 训练/推理共道)。

全部合成数据, 零外部 trace 依赖。
"""
import gzip
import json

import pytest

from theory.core.loaders.profiler.chrome_trace_loader import ChromeTraceLoader
from theory.core.loaders.profiler.torch_loader import _cluster_ts
from theory.core.loaders.profiler.utils import per_step_busy_gaps


def _write_trace(tmp_path, events, name="trace.json.gz"):
    path = tmp_path / name
    with gzip.open(path, "wt") as f:
        json.dump({"traceEvents": events}, f)
    return str(path)


def _ev(cat, name, ts, dur, eid=None, pid=0, device=None, stream=None):
    args = {}
    if eid is not None:
        args["External id"] = eid
    if device is not None:
        args["device"] = device
        args["stream"] = stream
    return {"cat": cat, "name": name, "ts": ts, "dur": dur, "pid": pid,
            "args": args}


def test_per_step_busy_gaps_unit():
    r = per_step_busy_gaps(
        [0, 1000, 2000],
        [(100, 150), (120, 180), (900, 1100), (1500, 1600), (2500, 2600)])
    s = r["per_step"]
    assert s[0]["busy_ns"] == 180          # 重叠并集 + 跨步界裁剪
    assert s[0]["gap_ns"] == 820
    assert s[0]["top_gaps_ns"][0] == 720
    assert s[1]["busy_ns"] == 200          # (1000,1100)+(1500,1600)
    assert s[2]["period_ns"] is None        # 末步开窗
    assert s[2]["busy_ns"] == 100
    assert r["summary"]["busy_ns_median"] == 180


def test_cluster_ts_bimodal_split():
    assert _cluster_ts([0, 5, 10, 1000, 1005, 1010, 2000, 2005, 2010]) == [
        [0, 5, 10], [1000, 1005, 1010], [2000, 2005, 2010]]
    assert _cluster_ts([0, 1, 2, 3, 4]) is None          # 单峰: 无 step 结构
    assert _cluster_ts([0, 5]) is None                  # 样本不足


def test_get_op_durations_multi_kernel_and_innermost(tmp_path):
    events = [
        _ev("cpu_op", "aten::mm", 0, 10, eid=1),
        _ev("kernel", "gemm_a", 1, 4, eid=1, device=0, stream=1),
        _ev("kernel", "gemm_b", 5, 3, eid=1, device=0, stream=1),
        _ev("cpu_op", "aten::outer", 100, 50, eid=7),
        _ev("cpu_op", "vllm::inner", 110, 20, eid=7),
        _ev("kernel", "fused_k", 120, 10, eid=7, device=0, stream=1),
    ]
    ctl = ChromeTraceLoader()
    durs = ctl.get_op_durations(_write_trace(tmp_path, events))
    assert durs["aten::mm"] == [7]                 # 多 kernel 求和
    assert durs["vllm::inner"] == [10]             # 嵌套 eid 归 innermost
    assert "aten::outer" not in durs               # 不再重复入账


def test_detect_phases_training(tmp_path):
    events = [
        _ev("cpu_op", "aten::mm", 0, 10, eid=1),
        _ev("cpu_op", "FusedAttnFunc", 100, 10, eid=2),
        _ev("cpu_op", "MyBackward0", 150, 5, eid=3),
        _ev("cpu_op", "FusedAttnFuncBackward", 200, 10, eid=4),
        _ev("cpu_op", "record_param_comms", 300, 5, eid=5),
        _ev("cpu_op", "aten::add", 400, 5, eid=6),
    ]
    ctl = ChromeTraceLoader()
    ph = ctl.detect_phases(_write_trace(tmp_path, events))
    assert ph["fwd_end_ts"] == 150
    assert ph["bwd_end_ts"] == 300
    assert ph["optim_start_ts"] == 300
    assert ph["first_bwd_idx"] == 2


def _inference_events():
    events = []
    eid = 0
    for k in range(8):
        base = k * 1000 if k < 5 else 10000 + (k - 5) * 1000
        for off in (0, 5, 10):
            events.append(_ev("kernel", "top_p_renorm_kernel", base + off, 2,
                              eid=eid, device=0, stream=1))
            eid += 1
        for off in (20, 30):
            events.append(_ev("kernel", "fused_moe_kernel", base + off, 2,
                              eid=eid, device=0, stream=1))
            eid += 1
    for off in range(4200, 9900, 100):            # step4 与 step5 间 prefill 突发
        events.append(_ev("kernel", "flash_gemm_kernel", off, 50,
                          eid=eid, device=0, stream=1))
        eid += 1
    return events


def test_detect_phases_inference_auto(tmp_path):
    ctl = ChromeTraceLoader()
    ph = ctl.detect_phases(_write_trace(tmp_path, _inference_events()),
                           profile="inference")
    assert ph["decode_steps"] == 8
    assert ph["decode_boundaries"][0] == 0
    assert ph["decode_boundaries"][4] == 4000
    assert ph["decode_boundaries"][5] == 10000
    assert ph["tpot_us_median"] == 1000.0
    prefill = [p for p in ph["phases"] if p["phase"] == "prefill"]
    assert len(prefill) == 1
    assert prefill[0]["start_ts"] == 4010         # step4 末采样标记
    assert prefill[0]["end_ts"] == 10000          # step5 首采样标记
    dec4 = [p for p in ph["phases"] if p["phase"] == "decode"
            and p["start_ts"] == 4000][0]
    assert dec4["end_ts"] == 4010                # decode 让位于 prefill span


def test_detect_phases_inference_explicit_windows(tmp_path):
    ctl = ChromeTraceLoader()
    ph = ctl.detect_phases(
        _write_trace(tmp_path, _inference_events()), profile="inference",
        windows=[{"phase": "prefill", "start_ts": 0, "end_ts": 500},
                 {"phase": "decode", "start_ts": 500, "end_ts": None}])
    assert ph["source"] == "explicit_windows"
    assert ph["decode_boundaries"] == [500]
    assert len(ph["phases"]) == 2


def test_get_step_busy_gaps_inference(tmp_path):
    ctl = ChromeTraceLoader()
    r = ctl.get_step_busy_gaps(_write_trace(tmp_path, _inference_events()),
                                profile="inference")
    assert r is not None
    s0 = r["per_step"][0]
    assert s0["period_ns"] == 1000
    assert s0["busy_ns"] == 10                   # 3x top_p + 2x moe, 各 2us
    assert s0["gap_ns"] == 990
    assert s0["busy_ratio"] == pytest.approx(0.01)
    assert r["summary"]["gap_ns_median"] > 0


def test_graph_annotation_pid_autodetect():
    from theory.core.backend.profile.profile_analyzer import Graph
    from theory.core.common.op import RuntimeOp

    g = Graph()
    for i in range(5):
        op = RuntimeOp(("k", i * 10, 5, 0, 7, 0, "gemm_kernel", i))
        op.name = "gemm"
        g.add(op)
    for i in range(20):
        op = RuntimeOp(("k", i * 10, 5, None, None, 1166, "step", 100 + i))
        op.name = "ProfilerStep#%d" % i
        g.add(op)
    assert g.detect_annotation_pids() == {1166}   # chrome 形态: 注解行 deviceId=None

    g2 = Graph()
    op = RuntimeOp(("nvtx_row", 0, 5, 0, 42, 0, 1, None, []))
    op.name = "nvtx_row"
    g2.add(op)
    assert g2.detect_annotation_pids() == set()   # nsys 形态: deviceId=pid 不误伤


def test_load_vpd_steps_busy_gap():
    """load_vpd 端到端: step 检测 + per-step busy/gap 共用件接线 (vpd 形态,
    单位 ns; 训练空泡与推理 decode 间隔同一机制)。"""
    from theory.core.backend.profile.profile_analyzer import NsysAnalyzer
    from theory.core.common.op import RuntimeOp

    step_ns = 1_000_000
    ops = []
    for k in range(8):
        base = k * step_ns
        for off in (0, 20, 40, 60):               # 每 step 4 个标记 op
            op = RuntimeOp(["topsatenMm", base + off, 10, 0, -1, 0,
                            "", None, None, None, None])
            op.name = "topsatenMm"
            ops.append(op)
    kernels = []
    for k in range(8):
        start = k * step_ns + 100_000
        kn = RuntimeOp(["gemm_kernel", start, 300_000, 1, 7, 1,
                        "gemm_kernel", start, "topsLaunchKernel",
                        start - 5_000, 1])
        kn.name = "gemm_kernel"
        kn.tid = None
        kernels.append(kn)

    analyzer = NsysAnalyzer("profile", None)
    report = analyzer.load_vpd({"kernels": kernels, "ops": ops,
                                "sync_events": [], "memcpy_events": []})
    assert report["steps"]["count"] == 8
    dev1 = report[1]["steps_busy_gap"]
    s0 = dev1["per_step"][0]
    assert s0["period_ns"] == step_ns
    assert s0["busy_ns"] == 300_000
    assert s0["gap_ns"] == 700_000
    assert dev1["summary"]["gap_ns_median"] == 700_000
