"""decode TPOT 理论下限计算器回归 (mt-f927fc863c29, SoT §2.2 公式).

三实测锚 + HY4 参照公式复算, 判过线 15% (DoD ②/⑤):
  a1  qwen36-35b  H20 TP8 bf16 bs1  TPOT 4.10ms   — stream 全量流读工程等效口径
  a1b 同上激活口径 floor ≤ 实测 (下限序关系)
  a2  qwen3-8b   A100-PCIE-40G TP1 bf16 bs1 TPOT 13.603ms — dense 全量=激活同口径
  a3  HY4 性能目标拆解 sheet (输入 5120): 分解求和恒等 ≤1% + TPOT=ITL/accept 恒等
      + HY4 参照系 floor ≤ 27ms ITL 工程目标
门键分离 (SoT §3.1-4): dtype 档与 MTP 档独立成键, 禁跨 dtype 比。
"""
import pytest

from theory.run.decode_floor import (
    ANCHORS,
    HY4_SHEET_ITEMS_NS,
    HY4_SHEET_STEP_TOTAL_NS,
    build_table,
    compute_floor,
    load_models,
    run_anchor,
)

TOL_PCT = 15.0


def _anchor(anchor_id):
    models = load_models()
    for a in ANCHORS:
        if a['id'] == anchor_id:
            return run_anchor(models, a)
    raise KeyError(anchor_id)


def test_a1_qwen36_h20_tp8_bf16_bs1():
    r = _anchor('a1_qwen36_35b_h20_tp8_bf16_bs1')
    assert r['passed'], r
    assert r['deviation_pct'] <= TOL_PCT


def test_a1b_activated_floor_le_measured():
    r = _anchor('a1b_qwen36_activated_floor_sanity')
    assert r['passed'], r
    assert r['calc_ms'] <= r['measured_ms']


def test_a2_qwen3_8b_a100pcie40g_tp1_bf16_bs1():
    r = _anchor('a2_qwen3_8b_a100pcie40g_tp1_bf16_bs1')
    assert r['passed'], r
    assert r['deviation_pct'] <= TOL_PCT


def test_a3_hy4_sheet_decomposition_and_formula():
    r = _anchor('a3_hy4_step5120_decomposition')
    assert r['passed'], r
    assert r['sum_dev_pct'] <= 1.0
    assert r['tpot_dev_pct'] <= 1.0
    assert r['hy4_floor_le_target_27ms']


def test_gate_dtype_separation():
    """dtype 档门键分离: 同配置下 bf16/fp8/w4a8 floor 必须单调且互异。"""
    card = load_models()['qwen36_35b']
    floors = [compute_floor(card, 'H20SXM', 8, d, 1, 2048, False)['tpot_floor_ms']
              for d in ('bf16', 'fp8', 'w4a8')]
    assert floors[0] > floors[1] > floors[2]
    assert len(set(floors)) == 3


def test_gate_mtp_separation():
    """MTP 档独立成门: MTP on 时 accept_len>1, 且两档不可互相比较。"""
    card = load_models()['qwen36_35b']
    off = compute_floor(card, 'H20SXM', 8, 'bf16', 1, 2048, False)
    on = compute_floor(card, 'H20SXM', 8, 'bf16', 1, 2048, True)
    assert on['accept_len'] > 1.0
    assert on['tpot_floor_ms'] < off['tpot_floor_ms']
    assert on['itl_floor_ms'] >= off['itl_floor_ms']


def test_kv_scales_with_ctx_and_structure():
    """T_KV 随 ctx 增长; DSA/MSA 稀疏结构压低长 ctx 档的 KV 项。"""
    models = load_models()
    dense = compute_floor(models['qwen3_8b'], 'H20SXM', 8, 'bf16', 1, 2048, False)
    dense_long = compute_floor(models['qwen3_8b'], 'H20SXM', 8, 'bf16', 1, 262144, False)
    assert dense_long['t_kv_ms'] > dense['t_kv_ms'] * 50
    hy4 = compute_floor(models['hy4'], 'GCU400', 16, 'w4a8', 1, 262144, False)
    assert hy4['t_kv_ms'] < dense_long['t_kv_ms']


def test_table_schema_rows_and_fields():
    """换算表 ≥5 模型 × 双端 × ≥2 卡数档 × ctx 档, 每行含四分解与 floor。"""
    rows = build_table()
    assert len(rows) >= 500
    models = {r['model'] for r in rows}
    assert len(models) >= 5
    for m in models:
        hws = {r['hw'] for r in rows if r['model'] == m}
        cards = {r['cards'] for r in rows if r['model'] == m}
        ctxs = {r['ctx'] for r in rows if r['model'] == m}
        assert hws == {'H20SXM', 'GCU400'}
        assert len(cards) >= 2
        assert ctxs == {2048, 32768, 262144}
    for r in rows:
        for key in ('t_w_ms', 't_kv_ms', 't_comm_ms', 't_compute_ms',
                    'itl_floor_ms', 'tpot_floor_ms', 'tpot_target_ms',
                    'parallel', 'dtype', 'mtp', 'bs', 'ctx', 'fit'):
            assert key in r, key
    keys = {(r['model'], r['hw'], r['cards'], r['dtype'], r['mtp'], r['bs'], r['ctx'])
            for r in rows}
    assert len(keys) == len(rows)


def test_minimax_m3_card_msa_mtp_dtype():
    """MiniMax-M3 增量卡 (mt-0cc90a5d96b4): MTP 模块 + MSA 选中集 KV 封顶 + dtype 档单调。"""
    card = load_models()['minimax_m3']
    assert card['mtp']['layers'] == 1
    on = compute_floor(card, 'GCU400', 8, 'fp8', 1, 32768, True)
    off = compute_floor(card, 'GCU400', 8, 'fp8', 1, 32768, False)
    assert on['accept_len'] == 1.8
    assert on['tpot_floor_ms'] < off['tpot_floor_ms']
    kv_2k = compute_floor(card, 'GCU400', 8, 'fp8', 1, 2048, False)['t_kv_ms']
    kv_256k = compute_floor(card, 'GCU400', 8, 'fp8', 1, 262144, False)['t_kv_ms']
    assert kv_256k < kv_2k * 1.1  # MSA 选中集 2176 tok 封顶, 不随 ctx 线性涨
    floors = [compute_floor(card, 'GCU400', 8, d, 1, 2048, False)['tpot_floor_ms']
              for d in ('bf16', 'fp8', 'w4a8')]
    assert floors[0] > floors[1] > floors[2]


def test_hy4_sheet_items_source_of_truth():
    """sheet 直解值 (输入 5120 step) 常量与提取件一致 — 防回归漂移。"""
    total_ns = sum(HY4_SHEET_ITEMS_NS.values())
    assert abs(total_ns - HY4_SHEET_STEP_TOTAL_NS) / HY4_SHEET_STEP_TOTAL_NS <= 0.01
    assert HY4_SHEET_ITEMS_NS['attn_78L'] == 1_084_646_628
