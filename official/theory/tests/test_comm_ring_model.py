"""Ring collective traffic model regression tests (hardware_base.get_ccl_latency).

L4E128 weight-sync AllGather case (qwen3.5-35b, H20SXM 8-GPU node):
  trace N = 346226080 bf16 shard elements per rank per iter
  measured = 14334.0us (profile total per step)
  ring theory = (T-1) x N x bpe / (eff x D-D/2) + comm_alpha + launch
  (comm_alpha = 25us fixed NCCL latency, device.yaml link.comm_alpha)
"""
import pytest
from theory.core.utils.op_exec import run_op, op_efficiency

N_AG = 346226080
MEASURED_AG_US = 14334.0
MEASURED_RS_US = 11507.5
COMM_ALPHA_H20 = 25


def test_allgather_ring_model_h20():
    # W=8 ring: 7 x 692.45MB / (0.8 x 450GB/s) + 25us alpha + 2us launch = 13491.35us
    # (reset dp first: hw_loader backend is a process-wide singleton whose
    # hw_cfg parallel state persists across run_op calls)
    run_op('H20SXM', 'c10d::allgather_into_tensor_coalesced_', [[N_AG]],
           hw_cfg={'parallel': {'dp': 1}})
    res = run_op('H20SXM', 'c10d::allgather_into_tensor_coalesced_', [[N_AG]])
    assert res['op_type'] == 'Comm'
    assert res['latency'] == pytest.approx(13491.35, abs=0.5)
    assert 0.5 <= res['latency'] / MEASURED_AG_US <= 2.0


def test_reduce_scatter_ring_model_h20():
    res = run_op('H20SXM', 'c10d::reduce_scatter_tensor_coalesced_', [[N_AG]])
    assert res['latency'] == pytest.approx(13491.35, abs=0.5)
    assert 0.5 <= res['latency'] / MEASURED_RS_US <= 2.0


def test_ring_model_t2_legacy_equivalence():
    # At T=2 the ring traffic term must degenerate exactly to the legacy
    # data / (eff x D-D/T) formula; the full latency additionally carries
    # the fixed comm_alpha term: N x bpe / (0.8 x 450GB/s) + 25 + 2us.
    legacy = N_AG * 2 / 0.8 / 450000 + COMM_ALPHA_H20 + 2
    for op in ('c10d::allgather_into_tensor_coalesced_',
               'c10d::reduce_scatter_tensor_coalesced_',
               'c10d::allreduce_'):
        res = run_op('H20SXM', op, [[N_AG]], hw_cfg={'parallel': {'dp': 2}})
        assert res['latency'] == pytest.approx(legacy, abs=0.01), op


def test_allgather_explicit_world_matches_default():
    # Unconfigured run_op falls back to the standard 8-GPU comm world.
    # (hw_loader backend is a process-wide singleton: hw_cfg parallel state
    # persists across run_op calls, so reset dp explicitly first.)
    reset = run_op('H20SXM', 'c10d::allgather_into_tensor_coalesced_', [[N_AG]],
                   hw_cfg={'parallel': {'dp': 1}})
    default = run_op('H20SXM', 'c10d::allgather_into_tensor_coalesced_', [[N_AG]])
    assert default['latency'] == pytest.approx(reset['latency'], abs=0.01)
    explicit = run_op('H20SXM', 'c10d::allgather_into_tensor_coalesced_', [[N_AG]],
                      hw_cfg={'parallel': {'dp': 8}})
    assert default['latency'] == pytest.approx(explicit['latency'], abs=0.01)


def test_alltoall_unchanged():
    # alltoall keeps the legacy ep-based model (T=2 default, no ring factor):
    # N x bpe / (0.8 x D-D/2) + launch. Calibrated a2a rows rely on this.
    res = run_op('H20SXM', 'c10d::alltoall_base_', [[32768, 2048]])
    legacy = 32768 * 2048 * 2 / 0.8 / 450000 + 2
    assert res['latency'] == pytest.approx(legacy, abs=0.01)


def test_allgather_utilization_busbw_convention():
    # utilization mode: ring factor applied -> NCCL busbw / (D-D/2) ~= 75%.
    eff = op_efficiency('H20SXM', 'c10d::allgather_into_tensor_coalesced_',
                        [[N_AG]], MEASURED_AG_US)
    assert eff['io_utilization'] == pytest.approx(0.7516, abs=0.002)
