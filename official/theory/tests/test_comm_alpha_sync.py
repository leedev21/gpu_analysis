"""alpha-beta comm latency + scalar-sync barrier-wait regression tests.

L4E128 scalar-sync AllReduce case (qwen3.5-35b optimizer phase):
  7 x 1-element allreduces per iter (loss / grad-norm / overflow flags,
  ncclDevKernel_AllReduce_*_RING_LL), wall total 84964.4us per step —
  dominated by straggler waits (58.5/59.2ms + 9.6/15.9ms; CPU-side
  c10d::allreduce_ blocks while the NCCL kernel spins, GPU otherwise idle).
  Model: per-call = launch + comm_alpha + ring beta + comm_sync_wait
  (scalar class <= 64B); per-step row = per-call x calls_per_iter.
"""
import pytest
from theory.core.utils.op_exec import run_op, op_efficiency

CALLS_PER_ITER = 7
MEASURED_H20_STEP_US = 84964.4
MEASURED_GCU_STEP_US = 44260.4
# H20SXM: launch 2 + comm_alpha 25 + comm_sync_wait 12138 (device.yaml)
H20_PER_CALL_US = 2 + 25 + 12138
# GCU400: launch 4 + comm_alpha 45 + comm_sync_wait 6323
GCU_PER_CALL_US = 4 + 45 + 6323


def test_scalar_allreduce_sync_wait_h20():
    res = run_op('H20SXM', 'c10d::allreduce_', [[1]])
    assert res['op_type'] == 'Comm'
    assert res['latency'] == pytest.approx(H20_PER_CALL_US, abs=0.5)
    step_total = res['latency'] * CALLS_PER_ITER
    assert 0.5 <= step_total / MEASURED_H20_STEP_US <= 2.0


def test_scalar_allreduce_step_aggregate_ratio():
    # per-step row theory (per-call x calls) vs profile total_per_step
    res = run_op('H20SXM', 'c10d::allreduce_', [[1]])
    assert res['latency'] * CALLS_PER_ITER == pytest.approx(
        MEASURED_H20_STEP_US, rel=0.01)


def test_scalar_allreduce_basic_op_routing():
    # basic op name must select the same comm model as the trace name
    # (previously fell through to the 1D/L3 path: no link traffic, no alpha)
    basic = run_op('H20SXM', 'op::AllReduce', [[1]])
    trace = run_op('H20SXM', 'c10d::allreduce_', [[1]])
    assert basic['op_type'] == 'Comm'
    assert basic['latency'] == pytest.approx(trace['latency'], abs=0.01)


def test_allreduce_above_sync_threshold():
    # 1024 fp16 elements = 2KB > max_bytes 64: alpha + ring beta only,
    # no barrier sync wait: 2 x 1024 x 1.75 / 0.8 / 450000 + 25 + 2
    expected = 1024 * 2 * 1.75 / 0.8 / 450000 + 25 + 2
    res = run_op('H20SXM', 'c10d::allreduce_', [[1024]])
    assert res['latency'] == pytest.approx(expected, abs=0.01)
    assert res['latency'] < 100


def test_scalar_allreduce_gcu():
    res = run_op('GCU400', 'c10d::allreduce_', [[1]])
    assert res['latency'] == pytest.approx(GCU_PER_CALL_US, abs=0.5)
    step_total = res['latency'] * CALLS_PER_ITER
    assert 0.5 <= step_total / MEASURED_GCU_STEP_US <= 2.0


def test_sync_wait_only_below_max_bytes():
    # threshold applies to raw message bytes (before ring factor):
    # 4 f32-like elements (8B @ bpe 2) stay in the sync class, 1024 do not.
    small = run_op('H20SXM', 'c10d::allreduce_', [[4]])
    assert small['latency'] == pytest.approx(H20_PER_CALL_US, abs=0.5)


def test_allreduce_alpha_only_no_hw_config():
    # hardware without comm_alpha/comm_sync_wait in device.yaml keeps the
    # legacy bandwidth-only model (backward compatibility):
    # H100SXM: 2 x 1.75 / 0.8 / 450000 + 2us launch
    res = run_op('H100SXM', 'c10d::allreduce_', [[1]])
    assert res['latency'] == pytest.approx(2 * 1.75 / 0.8 / 450000 + 2, abs=0.01)


def test_allreduce_utilization_mode_no_alpha():
    # utilization (duration) mode computes raw busbw only — alpha/sync wait
    # must not leak into the numerator (raw traffic / duration / BW, no
    # efficiency adjustment in the duration branch)
    eff = op_efficiency('H20SXM', 'c10d::allreduce_', [[1]], H20_PER_CALL_US)
    busbw_only = 2 * 1.75 / H20_PER_CALL_US / 450000
    assert eff['io_utilization'] == pytest.approx(busbw_only, rel=0.01)


# --- small-message AllGather sync class (L4E128 dispatch AG, E-KRN-125) ---
# MoE dispatch AG: 128xi64 shard -> 1024xi64 gathered (G=8), ncclDevKernel_
# AllGather_RING_LL wall p50 92.06us (n=72, clean instances 85-92us) —
# LL kernel spins waiting for peer ranks, absorbing inter-rank skew.
# Model: launch 2 + comm_alpha 25 + ring beta (~0 for 1KB) + allgather
# sync wait 65 (device.yaml per-ccl gate max_bytes 4096).
MEASURED_H20_DISPATCH_AG_US = 92.06
AG_SYNC_WAIT_US = 65


def test_dispatch_allgather_sync_wait_h20():
    res = run_op('H20SXM', 'c10d::_allgather_base_', [[128]])
    assert res['op_type'] == 'Comm'
    expected = 2 + 25 + 128 * 2 * 7 / 0.8 / 450000 + AG_SYNC_WAIT_US
    assert res['latency'] == pytest.approx(expected, abs=0.5)
    assert 0.5 <= res['latency'] / MEASURED_H20_DISPATCH_AG_US <= 2.0


def test_dispatch_allgather_basic_op_routing():
    # op::AllGather basic name and the c10d::_allgather_base_ trace name must
    # select the same comm model (previously the trace op was mis-mapped to
    # op::DTE and only the c10d:: prefix kept it on the comm path)
    basic = run_op('H20SXM', 'op::AllGather', [[128]])
    trace = run_op('H20SXM', 'c10d::_allgather_base_', [[128]])
    assert basic['op_type'] == 'Comm'
    assert basic['latency'] == pytest.approx(trace['latency'], abs=0.01)


def test_allgather_sync_wait_gate():
    # per-ccl gate: 4096B covers metadata AGs (128 elems @ bpe2 = 256B, and
    # the output-size convention 1024 elems = 2048B); above the gate only
    # alpha + ring beta apply (e.g. 8192 elems = 16KB)
    small = run_op('H20SXM', 'c10d::_allgather_base_', [[1024]])
    assert small['latency'] == pytest.approx(
        1024 * 2 * 7 / 0.8 / 450000 + 25 + 2 + AG_SYNC_WAIT_US, abs=0.5)
    big = run_op('H20SXM', 'c10d::_allgather_base_', [[8192]])
    assert big['latency'] == pytest.approx(
        8192 * 2 * 7 / 0.8 / 450000 + 25 + 2, abs=0.5)


def test_allgather_sync_wait_not_shared_with_allreduce():
    # a 2KB allreduce stays above the shared 64B scalar gate: no 12138us
    # barrier term (nor the allgather 65us one) — bandwidth model only
    res = run_op('H20SXM', 'c10d::allreduce_', [[1024]])
    assert res['latency'] == pytest.approx(
        1024 * 2 * 1.75 / 0.8 / 450000 + 25 + 2, abs=0.01)


def test_dispatch_allgather_gcu_no_wait():
    # GCU400 has no allgather entry in comm_sync_wait (GCU 优化期数据不可靠,
    # 未标定): legacy alpha + ring beta only
    res = run_op('GCU400', 'c10d::_allgather_base_', [[128]])
    assert res['latency'] == pytest.approx(
        128 * 2 * 7 / 0.8 / 300000 + 45 + 4, abs=0.5)
