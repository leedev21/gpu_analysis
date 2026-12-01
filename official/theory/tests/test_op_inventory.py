"""W4 tests: op_inventory (chrome GPU / VPD GCU 双形态) — torch 层级
op (name+shape) 清单聚合, (bs,seq_len) 参数化锚点由调用侧承载。
合成数据, 零外部依赖。
"""
from theory.core.loaders.profiler.op_inventory import (
    chrome_op_inventory, chrome_timeline, phase_inventory_from_windows,
    vpd_op_inventory)


def _cpu_op(name, ts, dur, eid, dims=None, types=None):
    args = {"External id": eid}
    if dims is not None:
        args["Input Dims"] = dims
        args["Input type"] = types or ["BF16"] * len(dims)
    return {"ph": "X", "cat": "cpu_op", "name": name, "ts": ts,
            "dur": dur, "args": args}


def _kernel(ts, dur, eid=None, corr=None, stream=None):
    args = {}
    if eid is not None:
        args["External id"] = eid
    if corr is not None:
        args["correlation"] = corr
    if stream is not None:
        args["stream"] = stream
    return {"ph": "X", "cat": "kernel", "name": "gemm_k", "ts": ts,
            "dur": dur, "args": args}


def _chrome_events():
    return [
        _cpu_op("aten::mm", 10, 5, 1, dims=[[256, 2048], [2048, 512]]),
        _cpu_op("aten::mm", 100, 6, 2, dims=[[1024, 2048], [2048, 512]]),
        _cpu_op("aten::mm", 200, 7, 3, dims=[[1024, 2048], [2048, 512]]),
        _cpu_op("vllm::moe_forward_shared", 300, 8, 4),
        _cpu_op("aten::view", 400, 1, 5, dims=[[1024, 512]]),
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel",
         "ts": 11, "dur": 1, "args": {"correlation": 91, "External id": 1}},
        _kernel(12, 40, eid=1),
        _kernel(102, 50, corr=91),              # corr 桥 → eid 1? no: corr→ext 1
        _kernel(12, 40, eid=None, corr=None),   # placeholder replaced below
    ]


def test_chrome_inventory_agg_and_sig():
    evs = [
        _cpu_op("aten::mm", 10, 5, 1, dims=[[256, 2048], [2048, 512]]),
        _cpu_op("aten::mm", 100, 6, 2, dims=[[1024, 2048], [2048, 512]]),
        _cpu_op("aten::mm", 200, 7, 3, dims=[[1024, 2048], [2048, 512]]),
        _cpu_op("vllm::moe_forward_shared", 300, 8, 4),
        _cpu_op("aten::view", 400, 1, 5, dims=[[1024, 512]]),
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel",
         "ts": 11, "dur": 1, "args": {"correlation": 91, "External id": 1}},
        _kernel(12, 40, eid=1),
        _kernel(112, 50, corr=91),
        _kernel(202, 60, eid=3),
        _kernel(302, 70, eid=4),
        _kernel(402, 10, corr=999),              # 无归属 → unattributed
    ]
    inv = chrome_op_inventory(evs, steps=10)
    by = {(r["op"], r["sig"]): r for r in inv["ops"]}
    mm_1024 = by[("aten::mm", "<1024x2048xbf16>, <2048x512xbf16>")]
    assert mm_1024["count"] == 2
    assert mm_1024["kernel_us"] == 60.0          # 50 + 60? no: eid3=60, corr91→eid1
    mm_256 = by[("aten::mm", "<256x2048xbf16>, <2048x512xbf16>")]
    assert mm_256["kernel_us"] == 90.0            # eid1 40 + corr 桥 50
    assert mm_256["count_per_step"] == 0.1        # steps=10 归一
    assert mm_256["kernel_us_per_step"] == 9.0
    moe = by[("vllm::moe_forward_shared", "")]
    assert moe["kernel_us"] == 70.0
    assert moe["sig"] == ""                        # 无 shape args → 空 sig
    assert inv["unattributed_kernel_us"] == 10.0
    assert inv["n_cpu_ops"] == 5
    assert inv["n_kernels"] == 5
    total = sum(r["kernel_us"] for r in inv["ops"])
    assert abs(sum(r["pct_phase"] for r in inv["ops"]) - 100.0) < 0.01
    # W4-r2: module 归属 + 执行流序 (mmr_order 语义: module 序 + first_ts)
    assert mm_256["module"] == "dense_gemm"
    assert moe["module"] == "moe"
    assert by[("vllm::moe_forward_shared", "")]["first_ts"] <= moe["first_ts"]
    assert inv["modules"]["moe"] == 70.0
    seq_dense = [r["exec_seq"] for r in inv["ops"] if r["module"] == "dense_gemm"]
    assert seq_dense == sorted(seq_dense)        # 组内 exec_seq 单调 = 时序
    # module_rank 权威序: embedding/attn/norm/dense 在 moe/comm/samp/other 前
    mods = []
    for r in inv["ops"]:
        if r["module"] not in mods:
            mods.append(r["module"])
    ranks = [{m: i for i, m in enumerate(
        ["embedding", "attn", "norm_rope", "dense_gemm", "moe",
         "comm", "samp", "other"])}[m] for m in mods]
    assert ranks == sorted(ranks)


def test_chrome_inventory_nested_eid_innermost():
    # 嵌套 cpu_op 共享 eid: innermost (ts 更晚) 拥有 kernel
    evs = [
        _cpu_op("aten::outer", 10, 20, 7, dims=[[4, 8]]),
        _cpu_op("aten::inner", 15, 10, 7, dims=[[4, 4]]),
        _kernel(20, 30, eid=7),
    ]
    inv = chrome_op_inventory(evs)
    by = {r["op"]: r for r in inv["ops"]}
    assert by["aten::inner"]["kernel_us"] == 30.0
    assert "aten::outer" not in by           # innermost 替换后 outer 行整体不入账
    assert inv["n_cpu_ops"] == 1             # 仅 innermost 行计数


def test_phase_windows_mapping():
    pf_ev = [_cpu_op("aten::mm", 1, 5, 1, dims=[[256, 2048]]), _kernel(2, 30, eid=1)]
    dec_ev = [_cpu_op("aten::mm", 1, 5, 2, dims=[[1024, 2048]]), _kernel(2, 50, eid=2)]
    inv = phase_inventory_from_windows(
        {"prefill": pf_ev, "decode": dec_ev},
        {"prefill": None, "decode": 16})
    assert inv["prefill"]["ops"][0]["sig"] == "<256x2048xbf16>"
    assert inv["decode"]["ops"][0]["kernel_us_per_step"] == 50 / 16


def test_vpd_inventory_window_and_sigkey():
    from theory.core.common.op import RuntimeOp

    def op_row(name, tname, sig, ts, dur=20_000):
        o = RuntimeOp([name, ts, dur, 0, -1, 0, "", None, None, None, None])
        o.name = name
        o.tname = tname
        o.sig_in = sig
        o.tid = 1
        return o

    def k_row(ts, dur, api_ts):
        k = RuntimeOp(["gemm_k", ts, dur, 1, 7, 1, "gemm_k", ts,
                       "topsLaunchKernel", api_ts, 1])
        k.name = "gemm_k"
        k.tid = 1
        return k

    # ns 尺度 (VPD 原生单位; vpd_op_inventory ns→us)
    ops = [op_row("topsatenMm", "aten::mm", "<1024x2048xbf16>", 100_000),
           op_row("topsatenMm", "aten::mm", "<1024x2048xbf16>", 200_000),
           op_row("topsatenAdd", "aten::add", "<1024x2048xbf16>", 900_000)]
    kernels = [k_row(110_000, 40_000, 105_000),
               k_row(210_000, 60_000, 205_000),
               k_row(910_000, 99_000, 905_000)]
    inv = vpd_op_inventory(ops, kernels, window=(0, 500_000), steps=2)
    assert inv["n_cpu_ops"] == 2                    # 窗内 2 op
    by = {(r["op"], r["sig"]): r for r in inv["ops"]}
    mm = by[("aten::mm", "<1024x2048xbf16>")]
    assert mm["count"] == 2
    assert mm["kernel_us"] == 100.0
    assert mm["kernel_us_per_step"] == 50.0
    assert "aten::add" not in {r["op"] for r in inv["ops"]}   # 窗外剔除
    assert inv["total_kernel_us"] == 100.0


def test_chrome_timeline_real_events():
    """W4-r4/r6: 时间线 = 真实事件序列 (ts 序); comm 走 kernel stream 泳道。"""
    evs = [
        _cpu_op("aten::mm", 100, 50, 1, dims=[[256, 2048]]),
        _cpu_op("vllm::moe_forward_shared", 200, 80, 2),
        _cpu_op("aten::mm", 300, 40, 3, dims=[[256, 2048]]),
        _cpu_op("vllm::all_reduce", 400, 10, 4),      # comm cpu_op → 排除
        _kernel(110, 45, eid=1, stream=7),
        _kernel(210, 70, eid=2, stream=7),
        _kernel(310, 35, eid=3, stream=7),
        {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce",
         "ts": 400, "dur": 10, "args": {"stream": 23}},   # comm kernel 泳道
    ]
    tl = chrome_timeline(evs)
    assert tl["t0"] == 100 and tl["t1"] == 410
    assert [e["op"] for e in tl["events"]] == [
        "aten::mm", "vllm::moe_forward_shared", "aten::mm",
        "ncclDevKernel_AllReduce"]                     # ts 序 (非聚合)
    by_ts = {e["ts"]: e for e in tl["events"]}
    assert by_ts[100]["module"] == "dense_gemm"
    assert by_ts[100]["kus"] == 45.0              # kernel join
    assert by_ts[200]["module"] == "moe"
    assert by_ts[100]["lane"] == "s7"             # W4-r7: 计算按 stream 泳道
    assert by_ts[400]["module"] == "comm"
    assert by_ts[400]["lane"] == "s23"            # 同 stream 同泳道 (comm 红色条区分)
    assert by_ts[100]["sig"] == "<256x2048xbf16>"
    # top 截断: 只留 dur 最大者 (moe 80, mm@100 50) 后仍按 ts 序
    tl2 = chrome_timeline(evs, top=2)
    assert [e["op"] for e in tl2["events"]] == [
        "aten::mm", "vllm::moe_forward_shared"]


def test_step_window_and_kernel_top_and_sub():
    """W4-r5: 单步窗口 (训练口径) + kernel top-N + attn pfa/gdn 细分。"""
    from theory.core.loaders.profiler.op_inventory import (
        attn_sub, kernel_top, step_window)

    # attn 细分: 训练 MODULE_RULES GDN/FA 拆分推理版
    assert attn_sub("vllm::gdn_attention_core") == "gdn"
    assert attn_sub("_vllm_fa3_C::fwd") == "pfa"
    assert attn_sub("vllm::unified_attention_with_output") == "pfa"
    assert attn_sub("aten::mm") == ""

    # step_window: 4 步采样标记簇 → 第 2-3 簇窗口 (簇内近邻 + 步间疏,
    # 双峰判据 max/median>4)
    evs = []
    for k in range(4):                       # 4 steps, 1000us 周期
        base = k * 1000
        for off in (0, 10):                  # 簇内两个近邻标记
            evs.append({"cat": "cpu_op", "ph": "X", "name": "aten::top_k",
                        "ts": base + off, "dur": 2,
                        "args": {"External id": 100 + k}})
        evs.append({"cat": "kernel", "ph": "X", "name": "gemm_k",
                    "ts": base + 30, "dur": 50, "args": {"External id": 100 + k}})
    w = step_window(evs)
    assert w == (1000, 2000)
    # 无步结构 (单遍) → None
    assert step_window([{"cat": "cpu_op", "ph": "X", "name": "aten::mm",
                         "ts": 1, "dur": 1, "args": {}}]) is None

    # kernel_top: 名级聚合 + module 归属 + pct
    evs2 = [
        _kernel(10, 40, eid=1),
        _kernel(110, 40, eid=2),
        _kernel(210, 20, corr=91),
        {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce",
         "ts": 300, "dur": 10, "args": {}},
    ]
    evs2[0]["name"] = "fused_moe_kernel"
    evs2[1]["name"] = "fused_moe_kernel"
    evs2[2]["name"] = "nvjet_gemm"
    kt = kernel_top(evs2)
    by = {r["name"]: r for r in kt["kernels"]}
    assert by["fused_moe_kernel"]["count"] == 2
    assert by["fused_moe_kernel"]["us"] == 80.0
    assert by["fused_moe_kernel"]["module"] == "moe"
    assert by["nvjet_gemm"]["module"] == "dense_gemm"
    assert by["ncclDevKernel_AllReduce"]["module"] == "comm"
    assert kt["total_us"] == 110.0
    assert abs(sum(r["pct"] for r in kt["kernels"]) - 100.0) < 0.01

    # chrome_op_inventory 行带 sub (attn)
    inv = chrome_op_inventory([
        _cpu_op("vllm::gdn_attention_core", 10, 5, 7),
        _cpu_op("_vllm_fa3_C::fwd", 100, 5, 8),
        _kernel(12, 30, eid=7),
    ])
    by2 = {r["op"]: r for r in inv["ops"]}
    assert by2["vllm::gdn_attention_core"]["sub"] == "gdn"
    assert by2["_vllm_fa3_C::fwd"]["sub"] == "pfa"


def test_step_window_periodic_fallback():
    """W4-r5: greedy 形态 (每步单 argmax, 无簇内密度) — 周期性回退。"""
    from theory.core.loaders.profiler.op_inventory import step_window
    evs = []
    for k in range(5):                       # 5 步, 2000us 均匀周期, 每步 1 标记
        evs.append({"cat": "cpu_op", "ph": "X", "name": "aten::argmax",
                    "ts": k * 2000, "dur": 2, "args": {"External id": k}})
    w = step_window(evs)
    assert w == (2000, 4000)                 # 第 2-3 标记 = 一个完整步
    # 非均匀 (cv>0.5) 也无双峰 (max/med<4) → None
    evs2 = [{"cat": "cpu_op", "ph": "X", "name": "aten::argmax",
             "ts": t, "dur": 2, "args": {}}
            for t in (0, 100, 200, 300, 680)]
    assert step_window(evs2) is None


def test_step_window_generic_periodic_anchor():
    """W4-r5 C: 通用周期锚 — 采样标记缺失/脏时, 周期性 op 兜底。"""
    from theory.core.loaders.profiler.op_inventory import step_window
    # 无任何采样标记; 但 scheduler op 每步一次 (64ms 均匀周期)
    evs = []
    for k in range(6):
        evs.append({"cat": "cpu_op", "ph": "X",
                    "name": "_vllm_fa3_C::get_scheduler_metadata",
                    "ts": k * 64000, "dur": 5, "args": {}})
        evs.append({"cat": "kernel", "ph": "X", "name": "gemm_k",
                    "ts": k * 64000 + 100, "dur": 2000, "args": {}})
    w = step_window(evs)
    assert w == (64000, 128000)
    # 非周期噪声 op 不干扰 (cv 高被排除)
    evs.append({"cat": "cpu_op", "ph": "X", "name": "aten::noise",
                "ts": 1000, "dur": 1, "args": {}})
    evs.append({"cat": "cpu_op", "ph": "X", "name": "aten::noise",
                "ts": 900000, "dur": 1, "args": {}})
    assert step_window(evs) == (64000, 128000)


def test_chrome_timeline_block_and_comm_stream():
    """W4-r6/r7: block 划分 (仅展示 1 段) + stream 泳道 (计算 sN/通信 comm·sN)。"""
    # 8 步, 周期 10ms (满足周期锚判据 n>=6, period>=5ms); 每步:
    # mm (计算, kernel s7) + nccl kernel on stream 23 (并行通信流)
    evs = []
    for k in range(8):
        base = k * 10000
        evs.append(_cpu_op("aten::mm", base + 100, 500, 100 + k,
                           dims=[[64, 64]]))
        evs.append(_kernel(base + 200, 400, eid=100 + k, stream=7))
        evs.append({"ph": "X", "cat": "kernel",
                    "name": "ncclDevKernel_AllReduce", "ts": base + 500,
                    "dur": 800, "args": {"stream": 23}})
    # 代表 block = 第 2 步 [10000, 20000)
    tl = chrome_timeline(evs, block="step")
    assert tl["block"]["type"] == "decode-step"
    assert tl["block"]["n_blocks"] == 8
    assert all(10000 <= e["ts"] < 20000 for e in tl["events"])  # 仅 1 段
    lanes = {(e["op"], e.get("lane")) for e in tl["events"]}
    assert ("aten::mm", "s7") in lanes                    # 计算 stream 泳道
    assert ("ncclDevKernel_AllReduce", "s23") in lanes    # comm 同 stream 同泳道
    # comm 条形靠 module=comm 红色区分 (同流不拆泳道)
    nccl = [e for e in tl["events"]
            if e["op"] == "ncclDevKernel_AllReduce"]
    assert nccl and all(e["module"] == "comm" for e in nccl)
    # block=None 全窗
    tl_full = chrome_timeline(evs)
    assert tl_full["block"]["type"] == "window"
    assert tl_full["t0"] < 10000


def test_layer_dedupe_and_timeline_layer_block():
    """W4-r8: 层边界检测 + 变体去重 (代表层呈现)。"""
    from theory.core.loaders.profiler.op_inventory import (
        detect_layer_bounds, layer_dedupe)

    # 12 层 × 周期 2ms; 9 层 GDN 变体 + 3 层 PFA 变体 (interval=4 形态)
    evs = []
    eid = 0
    for k in range(12):
        base = k * 2000
        evs.append({"cat": "cpu_op", "ph": "X", "name": "aten::rms_norm_",
                    "ts": base + 10, "dur": 5, "args": {"External id": eid}})
        eid += 1
        if k % 4 == 3:                      # PFA 层
            names = ["vllm::unified_attention_with_output", "_vllm_fa3_C::fwd"]
        else:                               # GDN 层
            names = ["vllm::gdn_attention_core", "vllm::moe_forward_shared"]
        for nm in names:
            evs.append({"cat": "cpu_op", "ph": "X", "name": nm,
                        "ts": base + 100, "dur": 20,
                        "args": {"External id": eid}})
            eid += 1

    det = detect_layer_bounds(evs, 0, 10**9)
    lb, n_steps = det
    assert lb and len(lb) == 12 and n_steps is None   # 均匀锚
    ded = layer_dedupe(evs, 0, 10**9)
    assert ded["n_layers"] == 12
    by_label = {v["label"]: v["n"] for v in ded["variants"]}
    assert by_label == {"GDN layer": 9, "PFA layer": 3}
    assert ded["layer_us_med"] == 2000.0

    # timeline block="layer": 仅展示第 2 层, meta 携带变体
    tl = chrome_timeline(evs, block="layer")
    assert tl["block"]["type"] == "layer"
    assert tl["block"]["n_layers"] == 12
    labels = {v["label"]: v["n"] for v in tl["block"]["variants"]}
    assert labels == {"GDN layer": 9, "PFA layer": 3}
    # 第 2 层 = [2000, 4000) (GDN 变体, 无 fa3 op)
    ops = {e["op"] for e in tl["events"]}
    assert "vllm::gdn_attention_core" in ops
    assert "_vllm_fa3_C::fwd" not in ops
    assert all(2000 <= e["ts"] < 4000 for e in tl["events"])


def test_layer_burst_mode_host_run_ahead():
    """W4-r8 B: burst 锚 — host run-ahead (每步全部层 launch 挤簇内,
    步间大间隔; q36 形态), 均匀锚判据必败。"""
    from theory.core.loaders.profiler.op_inventory import (
        detect_layer_bounds, layer_dedupe)
    # 3 步 × 12 层: 簇内层间隔 2ms, 步间隔 500ms
    evs = []
    eid = 0
    for step in range(3):
        base = step * (12 * 2000 + 500000)
        for k in range(12):
            t = base + k * 2000
            evs.append({"cat": "cpu_op", "ph": "X",
                        "name": "vllm::moe_forward_shared",
                        "ts": t, "dur": 30,
                        "args": {"External id": eid}})
            eid += 1
            attn = ("_vllm_fa3_C::fwd" if k % 4 == 3
                    else "vllm::gdn_attention_core")
            evs.append({"cat": "cpu_op", "ph": "X", "name": attn,
                        "ts": t + 50, "dur": 20,
                        "args": {"External id": eid}})
            eid += 1
    det = detect_layer_bounds(evs, 0, 10**12)
    lb, n_steps = det
    assert lb and len(lb) == 12              # 代表步内 12 层边界
    assert n_steps == 3                      # burst = 步
    ded = layer_dedupe(evs, 0, 10**12)
    assert ded["n_layers"] == 12
    assert ded.get("n_steps") == 3
    by_label = {v["label"]: v["n"] for v in ded["variants"]}
    assert by_label == {"GDN layer": 9, "PFA layer": 3}
