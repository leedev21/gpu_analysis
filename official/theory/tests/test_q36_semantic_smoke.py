"""q36 P1 核心 op 语义 smoke — mission ms-e5d76e48 W7 回归腿 (theory 侧)。

锚点 shape 取 q36 原生 dims (hidden=2048, vocab=248320, L4E128,
GDN H=32 D=128); LM head 值钉 verdict 2026-11-09 已知良好锚
(measured 268µs, ub 320.2µs, x=0.84)。
完整回归门 (漂移对比) 在 agent 仓 scripts/theory_regression.py,
本文件只做存在性/有限性/锚点 sanity。
"""
import math

import pytest

from theory.core.utils.op_exec import run_op

DEVICES = ["H20SXM", "GCU400"]

P1_CASES = [
    ("op::MM", [2, 2048, 248320]),
    ("op::GroupMM", [[128, 8, 2048], [128, 2048, 768]]),
    ("op::TopkRadix", [2, 128]),
    ("op::ChunkGatedDeltaFwd",
     [[1, 4096, 32, 128], [1, 4096, 32, 128],
      [1, 4096, 32, 128], [1, 4096, 32]]),
    # W2a 收口 (2026-11-12): kernel 级 API (k,w,u,g[,h0]) — fla L466
    ("op::ChunkGatedDeltaFwd",
     [[1, 4096, 16, 128], [1, 4096, 32, 128],
      [1, 4096, 32, 128], [1, 4096, 32]]),
    ("op::ChunkGatedDeltaFwd",
     [[1, 64, 16, 128], [1, 64, 32, 128], [1, 64, 32, 128], [1, 64, 32],
      [1, 32, 128, 128]]),
    ("op::AttnFwd",
     [[2, 1, 16, 128], [2, 512, 4, 128], [2, 512, 4, 128]]),
    ("op::RMSNormFwd", [2, 2048]),
    ("op::NormTwo", [2, 16, 128]),
    ("op::Silu", [2, 768]),
    ("op::EmbeddingFwd", [[248320, 2048], [1, 2]]),
    ("op::AllReduce", [2, 2048]),
    ("op::KVCacheWrite", [2, 4, 128]),
    # W2a (2026-11-12): GDN decode 腿 + conv1d + recompute_w_u
    ("op::GDN_RecurrentFwd",
     [[2, 1, 16, 128], [2, 1, 16, 128], [2, 1, 32, 128], [2, 1, 32], [2, 1, 32],
      [2, 32, 128, 128], [2, 32, 128, 128], [2, 1, 32, 128]]),
    ("op::GDN_RecurrentFwd",
     [[1, 2048, 16, 128], [1, 2048, 16, 128], [1, 2048, 32, 128], [1, 2048, 32],
      [1, 2048, 32], [1, 32, 128, 128], [1, 32, 128, 128], [1, 2048, 32, 128]]),
    ("op::Conv1D", [[2, 1, 8192], [8192, 4]]),
    ("op::Conv1D", [[1, 64, 8192], [8192, 4]]),
    ("op::RecomputeWU",
     [[2048, 1, 16, 128], [2048, 1, 32, 128], [2048, 1, 32], [2048, 1, 16, 128],
      [2048, 1, 32, 128], [2048, 1, 32, 64], [2048, 1, 32], [2048, 1, 16, 128]]),
]


@pytest.mark.parametrize("op_name, shape", P1_CASES)
@pytest.mark.parametrize("hw", DEVICES)
def test_q36_p1_semantic_smoke(op_name, shape, hw):
    result = run_op(hw, op_name, shape)
    latency = result.get("latency")
    assert isinstance(latency, (int, float)), f"latency 非标量: {latency!r}"
    assert math.isfinite(latency) and latency > 0, result


@pytest.mark.parametrize("hw, expected_us, rel_tol", [
    ("H20SXM", 320.2, 0.05),
])
def test_q36_lm_head_anchor(hw, expected_us, rel_tol):
    result = run_op(hw, "op::MM", [2, 2048, 248320])
    assert result["latency"] == pytest.approx(expected_us, rel=rel_tol), result


@pytest.mark.parametrize("ub, expected_us", [
    (True, 5.05),   # flat:  roofline 2.08 + launch 2.0 + bias 2.96
    (False, 4.71),  # curve: roofline 0.21 + launch 1.5 + bias 2.96
])
def test_q36_small_m_mm_bias_anchor(ub, expected_us):
    """C12e (2026-11-12): 小 M 不满波加法项 — decode M=2 mm[2,2048,64] (1 CTA
    on 78 SM) flat/curve 双模式延迟锚。修前 ub 1.74µs vs 实测 4.7-5.1µs
    (x 2.7-2.9 🔴); 修后 x 1.00-1.08 ✅。锚: 4L h20 decode trace
    (runs/q36_mok_align/op_module_align_h20.json)。"""
    result = run_op("H20SXM", "op::MM", [2, 2048, 64], upper_bound=ub)
    assert result["latency"] == pytest.approx(expected_us, rel=0.05), result


def test_q36_gemm_bias_gating():
    """C12e bias 门控契约: 饱和 (tiles ≥ sms) / M > m_max / grouped ('E' 键)
    / GCU400 未配置 → 0; 未满波按 1 − tiles/sms 线性折减。"""
    from theory.core.backend.hardware import hw_loader
    h20 = hw_loader.get("H20SXM")
    assert h20._gemm_underoccupancy_bias("2D", {"M": 2, "N": 64}) == pytest.approx(
        3.0 * (1 - 1 / 78))
    assert h20._gemm_underoccupancy_bias("2D", {"M": 2, "N": 9216}) == pytest.approx(
        3.0 * (1 - 36 / 78))
    assert h20._gemm_underoccupancy_bias("2D", {"M": 2, "N": 248320}) == 0.0
    assert h20._gemm_underoccupancy_bias("2D", {"M": 64, "N": 9216}) == 0.0
    assert h20._gemm_underoccupancy_bias("2D", {"M": 2, "N": 64, "E": 128}) == 0.0
    assert h20._gemm_underoccupancy_bias("1D", {"M": 2, "N": 64}) == 0.0
    assert hw_loader.get("GCU400")._gemm_underoccupancy_bias("2D", {"M": 2, "N": 64}) == 0.0


@pytest.mark.parametrize("hw", DEVICES)
def test_q36_recurrent_flops_io_formula(hw):
    """W2a 源码推导锚: 1D = 8·B·T·HV·K·V, io = 4·B·HV·K·V (状态 h0 读+ht 写, 各 fp32
    2× 宽 — fused_recurrent.py final_state dtype=torch.float32 源码实证; C9 r3 2026-11-12
    由 2× 修 4×) + B·T·(2·HK·K+2·HV·V+2·HV)。"""
    shape = [[2, 1, 16, 128], [2, 1, 16, 128], [2, 1, 32, 128], [2, 1, 32], [2, 1, 32],
             [2, 32, 128, 128], [2, 32, 128, 128], [2, 1, 32, 128]]
    result = run_op(hw, "op::GDN_RecurrentFwd", shape)
    b, t, hk, hv, k, v = 2, 1, 16, 32, 128, 128
    assert result["flops"]["1D"] == [8 * b * t * hv * k * v]
    assert result["io"] == 4 * b * hv * k * v + b * t * (2 * hk * k + 2 * hv * v + 2 * hv)


@pytest.mark.parametrize("hw", DEVICES)
def test_q36_gdn_state_bpe_flavors(hw):
    """mt-01e7e393f88c ①: GDN 状态 dtype 参数化 — mamba_state_bpe=4 (fp32, 缺省)
    = 既有口径 4·B·HV·K·V 状态项 (fla 原生语义, H20 默认部署); =2 (bf16, P76
    GCU 生产 mamba_ssm_dtype) 状态项减半 2·B·HV·K·V (bs512 状态字节 64.4→
    32.2GB/step, ×2.0 高估消除)。注入通道 run-conf feature.mamba_state_bpe
    (fp8_weight_bpe / kv_cache dtype 先例); ChunkGatedDeltaFwd h0/ht 同口径。"""
    shape = [[2, 1, 16, 128], [2, 1, 16, 128], [2, 1, 32, 128], [2, 1, 32], [2, 1, 32],
             [2, 32, 128, 128], [2, 32, 128, 128], [2, 1, 32, 128]]
    b, t, hk, hv, k, v = 2, 1, 16, 32, 128, 128
    act = b * t * (2 * hk * k + 2 * hv * v + 2 * hv)
    r32 = run_op(hw, "op::GDN_RecurrentFwd", shape)
    r16 = run_op(hw, "op::GDN_RecurrentFwd", shape, mamba_state_bpe=2)
    assert r32["io"] == 4 * b * hv * k * v + act      # fp32 缺省零漂
    assert r16["io"] == 2 * b * hv * k * v + act      # bf16 状态项减半
    assert r16["flops"]["1D"] == r32["flops"]["1D"]   # flops 不随状态 dtype
    h_shape = [[2, 64, 16, 128], [2, 64, 32, 128], [2, 64, 32, 128], [2, 64, 32]]
    h32 = run_op(hw, "op::ChunkGatedDeltaFwd", h_shape)
    h16 = run_op(hw, "op::ChunkGatedDeltaFwd", h_shape, mamba_state_bpe=2)
    assert h32["io"] - h16["io"] == 2 * 32 * 128 * 128   # ht 写项 2×→1× (b·hv·k·v)


@pytest.mark.parametrize("hw, vol_bytes, expected_eff", [
    ("GCU400", 16 * 1024 * 1024, 0.75),          # 小体积 (mok4l bs2): legacy 平坦零漂
    ("GCU400", 134_217_728, 0.75),               # q35 bs32 fp32 状态流: 首锚下零漂
    ("GCU400", 268_435_456, 0.80),               # bs64 fp32 / bs128 bf16 大流段起点
    ("GCU400", 1_073_741_824, 0.83),             # bs512 bf16 状态流: 实测锚
    ("GCU400", 2_160_132_096, 0.83),             # bs512 fp32 全 io: 末锚 clamp
    ("GCU410_provisional", 1_073_741_824, 0.83), # L600 同硅镜像 (锚即采于 65)
    ("GCU400PCIE", 1_073_741_824, 0.75),         # 未配置 SKU: 平坦语义零漂
])
def test_q36_decode_eff_volume_axis(hw, vol_bytes, expected_eff):
    """mt-01e7e393f88c ②: GDN decode 效率面体积轴 — L3_bandwidth_s anchors 表
    (GCU400/GCU410_provisional) 按 io 字节体积 log 轴插值; 低于首锚回退
    below_first 0.75 (legacy 平坦); 高于末锚 clamp 0.83 (bs512 实测锚,
    2.98TB/s = 0.83×3.6T 物理峰, P76 65 L600 同窗 dprobe)。"""
    from theory.core.backend.hardware import hw_loader
    h = hw_loader.get(hw)
    raw = h._efficiency._efficiency.get("L3_bandwidth_s")
    if not (isinstance(raw, dict) and raw.get("anchors")):
        assert expected_eff == raw                      # 平坦 SKU 原值
        return
    eff = h._anchor_interp([(float(a), float(e)) for a, e in raw["anchors"]],
                           float(vol_bytes),
                           below_first=float(raw.get("below_first") or 0.75))
    assert eff == pytest.approx(expected_eff, rel=1e-9)


@pytest.mark.parametrize("hw", ["GCU400", "GCU410_provisional"])
def test_q36_decode_eff_volume_axis_1d_gate(hw):
    """mt-01e7e393f88c ② guard: 体积轴仅作用于 op_type='1D' io-bound 串行族
    (GDN 状态流); 2D GEMM 权重流 / FA KV 流维持 legacy 平坦 L3_bandwidth_s
    (独立校准面) — mok4l lm_head decode 行 (aten::mm ~1GB 权重流, 381.74→
    345.87µs 漂移) guard 实证钉值。"""
    from theory.core.backend.hardware import hw_loader
    h = hw_loader.get(hw)
    raw = h._efficiency._efficiency.get("L3_bandwidth_s")
    assert isinstance(raw, dict) and raw.get("anchors")
    io_words = 1_073_741_824 // 2          # ~1GB 字节体积 (bs512 bf16 状态流档)
    lat_1d = h.compute_L3_BW(2, io_words, decoding=True, op_type="1D")
    lat_2d = h.compute_L3_BW(2, io_words, decoding=True, op_type="2D")
    bw = float(h._storage["L3_bandwidth"])
    io_kb = 2 * io_words / 1000
    assert lat_1d == pytest.approx(io_kb / bw / 0.83, rel=1e-9)   # 1D: 体积轴锚值
    assert lat_2d == pytest.approx(io_kb / bw / 0.75, rel=1e-9)   # 2D: legacy 平坦


@pytest.mark.parametrize("hw", DEVICES)
def test_q36_topk_softmax_formula(hw):
    """C5 (2026-11-12): fused router 族 op::TopkSoftmax — 1D=12·N·K, SFU=2·N·K,
    io=N·K+3·N·k (k=8); 替代跨族误用的 TopkRadix SFU 1114 (aten::topk sync-bound 族)。
    锚: q35 Libra [8192,256] th=5.95µs ≈ 本模型 GCU400 无 launch 6.85µs (x=0.87)。"""
    result = run_op(hw, "op::TopkSoftmax", [8192, 256])
    n, k = 8192, 256
    assert result["flops"]["1D"] == [12 * n * k]
    assert result["flops"]["SFU"] == [2 * n * k]
    # conf io:2 (单输入系数路径): io = 2·N·K (读+写; 声明式 io_formula N·K+3·N·k
    # 为 semantic 文档口径, k<<K 时写侧 6Nk el 远小于 NK, io:2 保守覆盖)
    assert result["io"] == 2 * n * k
    assert math.isfinite(result["latency"]) and result["latency"] > 0


@pytest.mark.parametrize("hw", DEVICES)
def test_q36_chunk_delta_h_flops_io_formula(hw):
    """W2a 收口 (2026-11-12): C9 公式回灌 theory 专用类 (gdn.py) — fla0.2.2
    chunk_delta_h.py L466 chunk_gated_delta_rule_fwd_h(k, w, u, g, h0):
    io = T·(HK·K + HV·K + HV·V + 2·HV [g f32]) + T·HV·V [v_new 写]
         + NT·HV·K·V [h ckpt 写] + 2·HV·K·V [ht 写 f32]
         (+ 2·HV·K·V [h0 读 f32, 增量]);
    flops: 2D = 4·T·HV·K·V, 1D = 3·T·HV·K, SFU = NT·HV·(V/64)。"""
    t, hk, hv, k, v = 64, 16, 32, 128, 128
    nt = 1
    base = [[1, t, hk, k], [1, t, hv, k], [1, t, hv, v], [1, t, hv]]
    io_common = (t * (hk * k + hv * k + hv * v + 2 * hv) + t * hv * v
                 + nt * hv * k * v + 2 * hv * k * v)
    r = run_op(hw, "op::ChunkGatedDeltaFwd", base + [[1, hv, k, v]])
    assert r["flops"]["2D"] == [4 * t * hv * k * v]
    assert r["flops"]["1D"] == [3 * t * hv * k]
    assert r["flops"]["SFU"] == [nt * hv * (v // 64)]
    assert r["io"] == io_common + 2 * hv * k * v          # 增量: + h0 读 fp32
    r2 = run_op(hw, "op::ChunkGatedDeltaFwd", base)
    assert r2["io"] == io_common                          # 全量重算: 无 h0


def test_q36_c2_grouped_gemm_b3n2_curve():
    """C2 定稿 (mt-d2c76a51613e, 承 provisional mt-2fcd80c9eeec): b3n2
    per-expert-M 降额曲线访问器。H20 L-B 重锚 (mt-5312a1c69f36, 2026-11-21
    82 卡3 实卡 face sweep + graph 地板探针): io 平 0.568 (m_e 轴 e_act
    恒定面平坦, 旧 {1:0.568, 4:0.958, 8:1.0} bf16 trace/pre-fill 域值废除)
    + e_act 轴 {16:0.568 trace 保留 (fp8 graph 探针括住), 128:0.718,
    256:0.808 fp8 直测}; H20 tf face 本轮新增 (E-THRY-002 缺键回退修复):
    generic {16:0.34..2048:0.879} + per-shape 512x2048 (饱和 0.662)。
    GCU io 0.94 平 (mt-ef30abbe1ebc 锚源勘正: C2 硬件微基准字节加权包络,
    旧 {1:0.295, 4:0.71} mok trace 实现锚废除) + e_act 轴 {16:0.80 标准曲线
    体积外推, 128:0.94 sweep 包络}; GCU tf {32:0.264, 64:0.519,
    124:0.712, 256:0.834, 512:0.886, 2048:1.0} (62/65 b3n2 扫描大形状腿
    均值/588.2, 2048 保留 HY4 p32 生产锚); 未配置 face/SKU → 1.0 回退;
    m_e 低于首锚不外推降额; log 轴单调。"""
    from theory.core.backend.hardware import hw_loader
    h20 = hw_loader.get("H20SXM")
    assert h20.hbm_bandwidth() == pytest.approx(4000.0)
    assert h20.grouped_gemm_b3n2_eff("io_face", 1) == pytest.approx(0.568, abs=1e-3)
    assert h20.grouped_gemm_b3n2_eff("io_face", 4) == pytest.approx(0.568, abs=1e-3)  # L-B 平坦
    assert h20.grouped_gemm_b3n2_eff("io_face", 8) == pytest.approx(0.568, abs=1e-3)
    assert h20.grouped_gemm_b3n2_eff("io_face", 32) == pytest.approx(0.568, abs=1e-3)  # 高于末锚延拓
    assert h20.grouped_gemm_b3n2_eff("tf_face", 1) == 1.0          # 低于首锚 roofline
    # H20 e_act 体积轴 (L-B, mt-5312a1c69f36): 16 trace 保留 / 128, 256 fp8 直测
    assert h20.grouped_gemm_b3n2_eff("io_face", 1, e_act=16) == pytest.approx(0.568, abs=1e-3)
    assert h20.grouped_gemm_b3n2_eff("io_face", 1, e_act=128) == pytest.approx(0.718, abs=1e-3)
    assert h20.grouped_gemm_b3n2_eff("io_face", 1, e_act=256) == pytest.approx(0.808, abs=1e-3)
    assert h20.grouped_gemm_b3n2_eff("io_face", 1, e_act=64) == pytest.approx(0.668, abs=1e-3)  # 插值
    # H20 tf face (L-B 新增, E-THRY-002 修复): e_act=256 全激活 m_e 阶梯
    assert h20.grouped_gemm_b3n2_eff("tf_face", 16) == pytest.approx(0.34, abs=1e-3)
    assert h20.grouped_gemm_b3n2_eff("tf_face", 32) == pytest.approx(0.48, abs=1e-3)
    assert h20.grouped_gemm_b3n2_eff("tf_face", 128) == pytest.approx(0.83, abs=1e-3)
    assert h20.grouped_gemm_b3n2_eff("tf_face", 2048) == pytest.approx(0.879, abs=1e-3)
    assert h20.grouped_gemm_b3n2_eff("tf_face", 4096) == pytest.approx(0.879, abs=1e-3)  # 高于末锚延拓
    gcu = hw_loader.get("GCU400")
    assert gcu.hbm_bandwidth() == pytest.approx(3600.0)
    assert gcu.grouped_gemm_b3n2_eff("io_face", 1) == pytest.approx(0.94, abs=1e-3)
    assert gcu.grouped_gemm_b3n2_eff("io_face", 4) == pytest.approx(0.94, abs=1e-3)
    assert gcu.grouped_gemm_b3n2_eff("io_face", 8) == pytest.approx(0.94, abs=1e-3)
    assert gcu.grouped_gemm_b3n2_eff("io_face", 16) == pytest.approx(0.94, abs=1e-3)  # tail 平延
    # e_act 体积轴 (mt-ef30abbe1ebc): 16→0.80 标准曲线外推, 128→0.94 sweep 包络
    assert gcu.grouped_gemm_b3n2_eff("io_face", 1, e_act=16) == pytest.approx(0.80, abs=1e-3)
    assert gcu.grouped_gemm_b3n2_eff("io_face", 1, e_act=128) == pytest.approx(0.94, abs=1e-3)
    assert gcu.grouped_gemm_b3n2_eff("io_face", 1, e_act=64) == pytest.approx(0.8933, abs=1e-3)  # 插值
    assert gcu.grouped_gemm_b3n2_eff("tf_face", 16) == 1.0        # 低于首锚不降额
    assert gcu.grouped_gemm_b3n2_eff("tf_face", 32) == pytest.approx(0.264, abs=1e-3)
    assert gcu.grouped_gemm_b3n2_eff("tf_face", 64) == pytest.approx(0.519, abs=1e-3)
    assert gcu.grouped_gemm_b3n2_eff("tf_face", 124) == pytest.approx(0.712, abs=1e-3)
    assert gcu.grouped_gemm_b3n2_eff("tf_face", 256) == pytest.approx(0.834, abs=1e-3)
    assert gcu.grouped_gemm_b3n2_eff("tf_face", 512) == pytest.approx(0.886, abs=1e-3)
    assert gcu.grouped_gemm_b3n2_eff("tf_face", 2048) == 1.0
    assert gcu.grouped_gemm_b3n2_eff("tf_face", 4096) == 1.0       # 高于末锚延拓 (HY4 p32 族)
    uncfg = hw_loader.get("GCU400PCIE")
    assert uncfg.grouped_gemm_b3n2_eff("io_face", 1) == 1.0        # 未配置 SKU 回退
    assert h20.grouped_gemm_b3n2_eff("io_face", 2) == pytest.approx(0.568, abs=1e-3)  # L-B 平坦
    assert 0.264 < gcu.grouped_gemm_b3n2_eff("tf_face", 100) < 0.712  # log 插值单调
    # M2 per-shape tf 锚 (mt-9903443582f9): (512,2048) w2 小形状族 —
    # Excel 定标 0.476@256 (q35 stage2 th=489µs 隐含) + sweep 结构
    # (0.387@124/0.483@1024/0.497@2048); 未匹配形状/低于首锚/无 shape → generic。
    assert gcu.grouped_gemm_b3n2_eff("tf_face", 256, shape=(512, 2048)) \
        == pytest.approx(0.476, abs=1e-3)
    assert gcu.grouped_gemm_b3n2_eff("tf_face", 124, shape=(512, 2048)) \
        == pytest.approx(0.387, abs=1e-3)
    assert gcu.grouped_gemm_b3n2_eff("tf_face", 4096, shape=(512, 2048)) \
        == pytest.approx(0.497, abs=1e-3)                          # 高于末锚延拓
    assert gcu.grouped_gemm_b3n2_eff("tf_face", 64, shape=(512, 2048)) \
        == pytest.approx(0.519, abs=1e-3)                          # 低于首锚 → generic
    assert gcu.grouped_gemm_b3n2_eff("tf_face", 256, shape=(2048, 1024)) \
        == pytest.approx(0.834, abs=1e-3)                          # 未匹配形状 → generic
    assert gcu.grouped_gemm_b3n2_eff("tf_face", 256) \
        == pytest.approx(0.834, abs=1e-3)                          # 无 shape → generic
    assert h20.grouped_gemm_b3n2_eff("tf_face", 256, shape=(512, 2048)) \
        == pytest.approx(0.613, abs=1e-3)                    # L-B w2 形状表
    assert h20.grouped_gemm_b3n2_eff("tf_face", 2048, shape=(512, 2048)) \
        == pytest.approx(0.662, abs=1e-3)                    # L-B 饱和 0.662
    assert h20.grouped_gemm_b3n2_eff("tf_face", 256, shape=(2048, 1024)) \
        == pytest.approx(0.853, abs=1e-3)                    # 未匹配形状 → generic


def test_q35rl_bf16_grouped_face():
    """q35rl bf16 fused MoE 补面 (2026-11-16): grouped_gemm_bf16 face 键
    (GCU400 现状锚 provisional) + op::FusedMoEGemmBF16 期望触达 e_act 口径。
    锚: io 0.94@ m_e≈2.5 (bs80 decode 合并, e_act=235.8 uniform 期望);
    tf 0.559@193.6 (stage1 (2048,1024) 193.4T/346T) + per-shape
    (512,2048) 0.520; H20 未配置回退 1.0; fp8 face 键零漂移。"""
    from theory.core.backend.hardware import hw_loader
    from theory.core.utils.op_exec import run_op
    gcu = hw_loader.get("GCU400")
    h20 = hw_loader.get("H20SXM")
    # face 访问器: bf16 键独立于 fp8 b3n2
    assert gcu.grouped_gemm_b3n2_eff("io_face", 2.5,
                                     cfg_key="grouped_gemm_bf16") \
        == pytest.approx(0.94, abs=1e-3)
    assert gcu.grouped_gemm_b3n2_eff("tf_face", 193.6,
                                     cfg_key="grouped_gemm_bf16") \
        == pytest.approx(0.559, abs=1e-3)
    assert gcu.grouped_gemm_b3n2_eff("tf_face", 193.6, shape=(512, 2048),
                                     cfg_key="grouped_gemm_bf16") \
        == pytest.approx(0.520, abs=1e-3)
    assert gcu.grouped_gemm_b3n2_eff("tf_face", 64, shape=(512, 2048),
                                     cfg_key="grouped_gemm_bf16") \
        == 1.0       # 低于首锚不外推降额 (同 fp8 语义, 保守回退)
    assert h20.grouped_gemm_b3n2_eff("io_face", 2.5,
                                     cfg_key="grouped_gemm_bf16") == 1.0
    # fp8 键零漂移 (bf16 键不触碰 fp8 anchors)
    assert gcu.grouped_gemm_b3n2_eff("io_face", 1) \
        == pytest.approx(0.94, abs=1e-3)  # 锚源勘正后 fp8 键值 (mt-ef30abbe1ebc)
    assert gcu.grouped_gemm_b3n2_eff("tf_face", 256) \
        == pytest.approx(0.834, abs=1e-3)
    # op::FusedMoEGemmBF16: 期望触达 e_act (decode uniform 期望 235.8;
    # prefill rows≥E → 全触达 256)
    r = run_op("GCU400", "op::FusedMoEGemmBF16", [80, 8, 2048, 512, 256],
               upper_bound=False)
    assert r["E_ACT"] == pytest.approx(235.8, abs=0.2)
    assert r["ROWS"] == 640
    assert r["latency"] == pytest.approx(444.4, rel=0.02)   # bs80 decode 锚带
    rp = run_op("GCU400", "op::FusedMoEGemmBF16", [6196, 8, 2048, 512, 256],
                upper_bound=False)
    assert rp["E_ACT"] == 256
    assert rp["latency"] == pytest.approx(1657.3, rel=0.02)  # prefill 合并锚带
    # fp8 op (同 shape 走 fp8 face, 不受 bf16 键影响) — 腿② distinct 重定标
    # (mt-6bceba4940c2): E_ACT min 256 → uniform 期望 235.8; 锚源勘正
    # (mt-ef30abbe1ebc): io eff e_act≥128 clamp 0.71 → 0.94 → 586.88 → 444.4。
    r8 = run_op("GCU400", "op::FusedMoEGemm", [80, 8, 2048, 512, 256],
                upper_bound=False)
    assert r8["E_ACT"] == pytest.approx(235.8, abs=0.2)
    assert r8["latency"] == pytest.approx(444.42, rel=1e-3)
    # H20 无 bf16 face → 标准回退路径 (数值非 None, 无 grouped 降额)
    rh = run_op("H20SXM", "op::FusedMoEGemmBF16", [80, 8, 2048, 512, 256],
                upper_bound=False)
    assert rh["latency"] > 0


def test_serial_grid_bypass():
    """serial_grid=False per-call 旁路 (2026-11-16, q35rl bf16 补面):
    vllm bulk 形态跳过 GDN_SERIAL_GRID_OPS 串行锚 (sglang-sfla E-leg
    flavor 常数, device.yaml 注记禁止跨 flavor 互代), 走标准
    roofline+曲线。默认调用零漂移。"""
    from theory.core.utils.op_exec import run_op
    shp = [[1, 6150, 32, 64], [35], []]
    default = run_op("GCU400", "op::ChunkKktSolve", shp, upper_bound=False)
    bypass = run_op("GCU400", "op::ChunkKktSolve", shp, upper_bound=False,
                    serial_grid=False)
    # 默认 = 串行锚路径 (kkt nt=1 单 chunk 常数 + launch), 零漂移钉值
    assert default["latency"] == pytest.approx(122.26, rel=1e-3)
    # 旁路 = 标准路径 (roofline: 1D 15/k-elem 链 + io A 矩阵), 显著低于串行锚
    assert bypass["latency"] == pytest.approx(54.2, rel=0.05)
    assert bypass["latency"] < default["latency"]
    # res 载荷标记
    assert bypass.get("serial_grid") is False
    assert "serial_grid" not in default
    # eager decode 串行锚不受旁路 kwarg 缺省影响
    eager = run_op("GCU400", "op::GDN_RecurrentFwdEager",
                   [[4, 1, 16, 128], [4, 1, 16, 128], [4, 1, 32, 128],
                    [4, 1, 32], [4, 1, 32], [4, 32, 128, 128],
                    [4, 32, 128, 128]], upper_bound=False)
    assert eager["latency"] == pytest.approx(554.76, rel=1e-3)


def test_q35rl_bf16_elementwise_entries():
    """q35rl bf16 补面: op::SiluAndMul / op::RotaryEmbFwd 精确条目锚带
    (vllm GCU 实测互证); 既有 vllm::silu_and_mul→op::Silu 映射零漂移。"""
    from theory.core.utils.op_exec import run_op
    silu = run_op("GCU400", "op::SiluAndMul", [[49568, 1024], [49568, 512]],
                  upper_bound=False)
    assert silu["latency"] == pytest.approx(60.0, rel=0.03)   # 实测 60.4-60.9
    silu_small = run_op("GCU400", "op::SiluAndMul", [[6196, 1024], [6196, 512]],
                        upper_bound=False)
    assert silu_small["latency"] == pytest.approx(15.9, rel=0.05)  # 实测 12.1
    rope = run_op("GCU400", "op::RotaryEmbFwd", [[6196, 4608]],
                  upper_bound=False)
    assert rope["latency"] == pytest.approx(47.1, rel=0.05)    # 实测 39.66
    assert rope["latency"] > 39.6    # io 下界: 114MB @ 2.88TB/s
    # op::Rope (strided GPU 口径) 零漂移 — 不被新条目影响
    legacy = run_op("GCU400", "op::Rope", [[6196, 4608]], upper_bound=False)
    assert legacy["latency"] == pytest.approx(502.3, rel=0.02)
