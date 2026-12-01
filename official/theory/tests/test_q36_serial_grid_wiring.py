"""C11a-W (mt-f12dfc252dda, 2026-11-12): GCU400 serial_grid_anchors 曲线模式
消费侧 wiring 回归锚。

理论锚: theory/core/backend/hardware/conf/device.yaml GCU400 serial_grid_anchors
(C11a commit 50789a1); 实测锚: E-leg 200 case
runs/q36_c11a_serialgrid/q36_c11a_serialgrid_GCU410.json (factory 仓, @62[3],
t-0e487307fd37)。判定带 [0.5, 2.0] (x = 实测/理论, calibration skill 口径)。

wiring 契约 (hardware_base._serial_grid_gdn_us + exec launch 加法):
  - 曲线模式 (upper_bound=False) + serial_grid_anchors 已配置 (仅 GCU400);
  - chunk 族 = gdn_chunk_us per-chunk 常数 × NT + launch (E-leg 常数为 T 线性段
    斜率, launch 单列 — 与标准路径 max(compute,io)+launch+bias 同构, C12e 先例;
    NT=1 消费面 q36 对齐 T_eff=64 增量步依赖此项进带: kkt 117.5+4.66 vs 实测
    198.9 → x 1.63);
  - fwd_h = max(launch_floor_us, h ckpt 写/h_write_bw_tbs) + launch;
  - decode (T=1) = B × gdn_decode_us_per_seq + launch — 仅 wrapper eager flavor
    (语义名 op::GDN_RecurrentFwdEager / triton::fused_recurrent_gated_delta_rule
    别名); packed rsqrt 形态 (r4 分立 flavor, 语义名 op::GDN_RecurrentFwd 承载,
    q36 trace packed_decode 34.6µs@B2 vs wrapper 292.4µs@B2) 禁跨 flavor 互代,
    恒走标准路径;
  - flat / 未配置 SKU (GCU400PCIE/GCU500) / H20 / T>1 decode → 标准路径不变。
"""
import pytest

from theory.core.backend.hardware import hw_loader
from theory.core.utils.op_exec import run_op


def _curve_launch():
    backend = hw_loader.get('GCU400')
    backend.config('efficiency', 'upper_bound', False)
    return backend._efficiency['launch']


LAUNCH = _curve_launch()


def _kkt(t):
    return [[t, 1, 32, 128], [t, 1, 32], [t, 1, 32], [t, 1, 32, 64]]


def _rwu(t):
    return [[t, 1, 16, 128], [t, 1, 32, 128], [t, 1, 32], [t, 1, 16, 128],
            [t, 1, 32, 128], [t, 1, 32, 64], [t, 1, 32], [t, 1, 16, 128]]


def _chunk_o(t, nt):
    return [[1, t, 32, 128], [1, t, 32, 128], [1, t, 32, 128], [1, nt, 32, 128, 128]]


def _cumsum(t):
    return [[t, 1, 32]]


def _fwd_h(t):
    return [[1, t, 16, 128], [1, t, 32, 128], [1, t, 32, 128], [1, t, 32]]


def _decode(b, t=1):
    return [[b, t, 16, 128], [b, t, 16, 128], [b, t, 32, 128], [b, t, 32],
            [b, t, 32], [b, 32, 128, 128], [b, 32, 128, 128], [b, t, 32, 128]]


# (op, shape 工厂, E-leg 实测 µs) — device.yaml gdn_chunk_us 常数 × NT + launch
CHUNK_ANCHORS = [
    ("op::ChunkKktSolve", _kkt, 512, 1006.91),
    ("op::ChunkKktSolve", _kkt, 2048, 3737.76),
    ("op::ChunkKktSolve", _kkt, 4096, 7567.79),
    ("op::ChunkKktSolve", _kkt, 16384, 30079.96),
    ("op::RecomputeWU", _rwu, 512, 90.19),
    ("op::RecomputeWU", _rwu, 4096, 651.96),
    ("op::GDN_ChunkO", _chunk_o, 512, 240.72),
    ("op::GDN_ChunkO", _chunk_o, 4096, 1921.86),
    ("op::ChunkCumsum", _cumsum, 512, 61.06),
    ("op::ChunkCumsum", _cumsum, 4096, 459.22),
]
CHUNK_US = {"op::ChunkKktSolve": 117.5, "op::RecomputeWU": 10.4,
            "op::GDN_ChunkO": 30.2, "op::ChunkCumsum": 7.3}


@pytest.mark.parametrize("op, shape_fn, t, e_us", CHUNK_ANCHORS)
def test_chunk_family_curve_anchor(op, shape_fn, t, e_us):
    """gdn_chunk_us × NT + launch; E-leg 实测 x ∈ [0.5, 2.0] (T512→16384 线性段)。"""
    nt = max(1, -(-t // 64))
    r = run_op("GCU400", op, shape_fn(t, nt) if op == "op::GDN_ChunkO" else shape_fn(t),
               upper_bound=False)
    assert r["latency"] == pytest.approx(CHUNK_US[op] * nt + LAUNCH, rel=1e-9), r
    assert 0.5 <= e_us / r["latency"] <= 2.0


def test_fwd_h_curve_structural():
    """fwd_h T 无关结构域: 小 NT launch 地板 70µs; 大 NT h ckpt 写 3.4TB/s 钉住
    (NT=256: 268MB → 78.95µs)。E-leg: NT8 69.17 / NT32 73.10 / NT256 77.94。"""
    r = run_op("GCU400", "op::ChunkGatedDeltaFwd", _fwd_h(512), upper_bound=False)
    assert r["latency"] == pytest.approx(70.0 + LAUNCH, rel=1e-9)
    r = run_op("GCU400", "op::ChunkGatedDeltaFwd",
               _fwd_h(512) + [[1, 32, 128, 128]], upper_bound=False)   # 增量 h0
    assert r["latency"] == pytest.approx(70.0 + LAUNCH, rel=1e-9)
    r = run_op("GCU400", "op::ChunkGatedDeltaFwd", _fwd_h(16384), upper_bound=False)
    assert r["latency"] == pytest.approx(256 * 32 * 128 * 128 * 2 / (3.4 * 1e6) + LAUNCH,
                                         rel=1e-9)
    assert r["latency"] == pytest.approx(83.61, rel=1e-3)
    r = run_op("GCU400", "triton::chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
               _fwd_h(512), upper_bound=False)                          # trace 别名
    assert r["latency"] == pytest.approx(70.0 + LAUNCH, rel=1e-9)


@pytest.mark.parametrize("b, e_us", [(1, 157.69), (2, 292.41), (4, 570.15)])
def test_decode_curve_anchor(b, e_us):
    """decode (T=1) = B × 137.5µs/seq + launch (sglang-sfla wrapper eager flavor,
    E-leg B1/2/4 线性斜率); 语义名与 triton 别名双键等值。"""
    r = run_op("GCU400", "op::GDN_RecurrentFwdEager", _decode(b), upper_bound=False)
    assert r["latency"] == pytest.approx(137.5 * b + LAUNCH, rel=1e-9), r
    assert 0.5 <= e_us / r["latency"] <= 2.0
    r_alias = run_op("GCU400", "triton::fused_recurrent_gated_delta_rule",
                     _decode(b), upper_bound=False)
    assert r_alias["latency"] == pytest.approx(r["latency"], rel=1e-9)


def test_decode_packed_flavor_unwired():
    """packed rsqrt 形态 (r4 分立 flavor, 语义名 op::GDN_RecurrentFwd) 禁跨
    flavor 互代 — 不消费 wrapper 137.5µs/seq 锚, 恒走标准路径 (q36 trace
    packed_decode 行口径)。"""
    r = run_op("GCU400", "op::GDN_RecurrentFwd", _decode(2), upper_bound=False)
    assert r["latency"] != pytest.approx(137.5 * 2 + LAUNCH, rel=1e-3)


def test_decode_t_gt1_wiring_off():
    """T>1 fused_recurrent (非 decode 形态) 不在锚 (T=1) 域内 → 标准路径。"""
    r = run_op("GCU400", "op::GDN_RecurrentFwdEager", _decode(1, t=2048),
               upper_bound=False)
    assert r["latency"] != pytest.approx(137.5 + LAUNCH, rel=1e-3)


# wiring 落地时刻 (2026-11-12) 的非消费面钉值 — flat 模式零漂移 +
# 未配置 SKU (GCU400PCIE/GCU500 未镜像) 与 H20 曲线模式现状保持。
PIN_FLAT_GCU400 = {
    "op::ChunkKktSolve": (lambda: _kkt(512), 19.163778),
    "op::RecomputeWU": (lambda: _rwu(512), 18.848178),
    "op::GDN_ChunkO": (lambda: _chunk_o(512, 8), 20.281778),
    "op::ChunkCumsum": (lambda: _cumsum(512), 13.022756),
    "op::ChunkGatedDeltaFwd": (lambda: _fwd_h(512), 21.760889),
    "op::GDN_RecurrentFwd": (lambda: _decode(2), 15.929867),   # = v4_c12e 基线锚
    "op::GDN_RecurrentFwdEager": (lambda: _decode(2), 15.929867),  # 同公式 flat 等值
}
PIN_CURVE_UNWIRED = {
    # M2 (2026-11-13, mt-9903443582f9): GCU 曲线值刷新 — GCU400 efficiency.yaml
    # 换 Excel-target 校准面 (v2 §2, 替换 C1 L600 实测拟合) 后 curve 模式
    # pin 重录; H20SXM 两 pin 零漂移。
    ("H20SXM", "op::ChunkKktSolve"): (lambda: _kkt(512), 7.163505),
    ("H20SXM", "op::GDN_RecurrentFwd"): (lambda: _decode(2), 3.891968),
    ("GCU400PCIE", "op::ChunkKktSolve"): (lambda: _kkt(512), 25.901648),
    ("GCU400PCIE", "op::ChunkGatedDeltaFwd"): (lambda: _fwd_h(512), 29.685674),
    ("GCU400PCIE", "op::GDN_RecurrentFwd"): (lambda: _decode(2), 14.003478),
    ("GCU500", "op::ChunkKktSolve"): (lambda: _kkt(512), 15.999283),
    ("GCU500", "op::GDN_RecurrentFwd"): (lambda: _decode(2), 8.812657),
}


@pytest.mark.parametrize("op", list(PIN_FLAT_GCU400))
def test_flat_zero_drift(op):
    shape_fn, expected = PIN_FLAT_GCU400[op]
    r = run_op("GCU400", op, shape_fn(), upper_bound=True)
    assert r["latency"] == pytest.approx(expected, rel=1e-4), r


@pytest.mark.parametrize("hw_op", list(PIN_CURVE_UNWIRED))
def test_curve_unwired_surfaces_unchanged(hw_op):
    hw, op = hw_op
    shape_fn, expected = PIN_CURVE_UNWIRED[hw_op]
    r = run_op(hw, op, shape_fn(), upper_bound=False)
    assert r["latency"] == pytest.approx(expected, rel=1e-4), r
