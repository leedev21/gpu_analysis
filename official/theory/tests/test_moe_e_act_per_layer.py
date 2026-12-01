"""q36 MoE per-layer e_act 消费链 (mt-07d8eb270e40 后继; mt-cc6998fa52ce ①回填/②重裁 2026-11-22)。

模型模板 feature 默认层 (qwen3_6_35b.yaml feature.moe_e_act_per_layer,
boot2 uniq v3 (t-1c25f2572a0a) per_bs 64/128/256/512 same
161.1/195.9/225.2/240.6; 512 v2 键 48.4 系 fwd_h 竞态修复前栈读数已重裁)
→ config.load_model setdefault → feature_cfg → module/base 白名单透传 →
op::FusedMoEGemm res['E_ACT_PER_LAYER'] → hardware_base 逐层代换
E_ACT/io 过同一 b3n2 曲线求时长均值 (均值作用于逐层时长, 非 e_act —
face 对 e_act 非线性, 先平均 e_act 高估效率)。

验收门:
1. 配置默认生效: decode m_tok 命中 per_bs 键 (512 主检 + 64 抽检) →
   E_ACT=per_bs 层均值标量 + E_ACT_PER_LAYER 40 项 (字节/flops 线性
   守恒用标量); yaml per_bs 条目与数据件 q36_route_uniq_v3.json 逐位
   一致 (原样消费契约);
2. 零漂回退: 未覆盖 bs (m_tok=2 基线件) → 无 E_ACT_PER_LAYER,
   E_ACT=15.8 uniform 期望逐位不漂;
3. 双端 parity: 同 workload H20SXM/GCU400 E_ACT/E_ACT_PER_LAYER
   逐位一致 (语义输入硬件无关 — 对称性裁定);
4. per-layer 数学门: 逐层时长均值 > 层均值标量时长 (io_face 对 e_act
   凹, Jensen — 平均先于曲线会高估效率/低估时长);
5. mok4l 无段零漂: 无 feature 段模型 conf → feature_cfg 无键。

跑法: PYTHONPATH=<theory> python -m pytest tests/test_moe_e_act_per_layer.py -q
"""
import contextlib
import io
import json
import os
import sys
import tempfile

THEORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, THEORY_ROOT)

from theory.core.loaders.bridge import loader            # noqa: E402
from theory.core import Module                          # noqa: E402
from theory.core.common.scheduler import Scheduler      # noqa: E402
from theory.core.backend.hardware import hw_loader      # noqa: E402

CFG_TP1GRAPH = 'readout/model/qwen3_6/H20SXM_sglang_qwen3_6_inference_fp8_tp1graph.yaml'
CFG_MOK4L = 'readout/model/qwen3_6/H20SXM_sglang_q36_mok4l_bf16.yaml'
MODEL_CONF = 'core/collections/model/conf/qwen3_6_35b.yaml'
UNIQ_DATA = 'core/collections/op/performance/data/q36_route_uniq_v3.json'


def _run_path(path, hw='H20SXM'):
    update_cfg = {'path': path, 'hw_cfg': {'hardware': [hw], 'n_device': 1}}
    run_config = loader.load('run_config', cfg=update_cfg)['this']
    graph = Module(update_cfg.get('graph', 'transformer'), 'graph')
    runner = Scheduler('test_q36_epl', run_config, hw_loader)
    runner.create_schedule(graph, create_by_conf=True)
    with contextlib.redirect_stdout(io.StringIO()):
        return runner()


def _run_bs(bs, hw='H20SXM', extra_repl=()):
    src = open(os.path.join(THEORY_ROOT, CFG_TP1GRAPH)).read()
    assert 'micro_batch_size: 1' in src
    src = src.replace('micro_batch_size: 1', f'micro_batch_size: {bs}')
    for old, new in extra_repl:
        assert old in src, f'repl anchor missing: {old}'
        src = src.replace(old, new)
    with tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False) as f:
        f.write(src)
        tmp = f.name
    try:
        return _run_path(tmp, hw=hw)
    finally:
        os.unlink(tmp)


def _op_row(result, name, phase=None):
    for o in result['op']:
        n = str(o[0] if isinstance(o, tuple) else o)
        if n == name:
            row = o[3] if isinstance(o, tuple) else o[-1]
            ph = o[2] if isinstance(o, tuple) and len(o) > 3 else None
            if phase is None or ph == phase:
                return row
    return None


def _moe_row(result):
    return _op_row(result, 'sglang::outplace_fused_experts', phase=8)


def _load_per_bs_expect():
    # 数据件原样消费契约: yaml per_bs 条目逐位对照 v3 数据件 (e_act 标量 +
    # per_layer 数组), 键域/层数组结构由数据件自描述, 解析端不可修。
    doc = json.load(open(os.path.join(THEORY_ROOT, UNIQ_DATA)))
    model = __import__('yaml').safe_load(
        open(os.path.join(THEORY_ROOT, MODEL_CONF)))
    return doc, model['feature']['moe_e_act_per_layer']['per_bs']


def test_per_layer_default_on_bs512():
    # 门1: 模板 feature 默认层生效 — decode m_tok 命中 per_bs 键;
    # yaml per_bs 四键与数据件逐位一致 (原样消费), 512 主检 + 64 抽检。
    doc, per_bs_cfg = _load_per_bs_expect()
    assert set(per_bs_cfg) == {'64', '128', '256', '512'}, per_bs_cfg.keys()
    for bs_key, entry in per_bs_cfg.items():
        src = doc['per_bs'][bs_key]
        assert entry['e_act'] == src['e_act_same'], bs_key
        assert entry['per_layer'] == src['per_layer_same_mean'], bs_key
    result = _run_bs(512)
    row = _moe_row(result)
    assert row is not None, 'decode fused MoE 行缺失'
    assert row.get('E_ACT') == 240.6, f"E_ACT 层均值标量: {row.get('E_ACT')}"
    pl = row.get('E_ACT_PER_LAYER')
    assert isinstance(pl, list) and len(pl) == 40, f'per_layer: {type(pl)}'
    # e_act=240.6 为 per-step 跨层均值; 数组均值为 per-layer step-mean 的
    # 平均 (样本数加权), 两级字段语义不同 (数据件自描述, 均原样消费)。
    assert abs(sum(pl) / 40 - 238.8) < 0.1, f'per_layer 均值漂: {sum(pl)/40}'
    assert min(pl) == 224.7 and max(pl) == 254.7, f'分布端点: {min(pl)}/{max(pl)}'
    # ROWS 与 uniform 同 (路由后总行数与 e_act 语义正交)
    assert row.get('ROWS') == 4096, f"ROWS: {row.get('ROWS')}"
    # 抽检 bs64 覆盖 (① 扩表面): 标量 + 数组端点 + ROWS
    row64 = _moe_row(_run_bs(64))
    assert row64 is not None
    assert row64.get('E_ACT') == 161.1 and row64.get('ROWS') == 512, \
        f"bs64 默认层失效: E_ACT={row64.get('E_ACT')} ROWS={row64.get('ROWS')}"
    pl64 = row64.get('E_ACT_PER_LAYER')
    assert isinstance(pl64, list) and len(pl64) == 40
    assert pl64[0] == 196.8 and pl64[39] == 170.2


def test_zero_drift_uncovered_bs():
    # 门2: 未覆盖 bs (m_tok=2) 回退 uniform — 无 per-layer 键, 标量逐位不漂
    result = _run_bs(2)
    row = _moe_row(result)
    assert row is not None
    assert 'E_ACT_PER_LAYER' not in row, '未覆盖 bs 泄漏 per-layer'
    assert row.get('E_ACT') == 15.8 and row.get('ROWS') == 16, \
        f"uniform 零漂破坏: E_ACT={row.get('E_ACT')} ROWS={row.get('ROWS')}"


def test_hw_parity_h20_gcu():
    # 门3: 同 workload 双端 E_ACT/E_ACT_PER_LAYER 逐位一致 (语义输入硬件无关)
    r_h20 = _moe_row(_run_bs(512, hw='H20SXM'))
    r_gcu = _moe_row(_run_bs(512, hw='GCU400'))
    assert r_h20['E_ACT'] == r_gcu['E_ACT'] == 240.6
    assert r_h20['E_ACT_PER_LAYER'] == r_gcu['E_ACT_PER_LAYER']
    # 时长允许不同 (SKU face/物理面), 但都须有限正值
    assert r_h20['duration'] > 0 and r_gcu['duration'] > 0


def test_per_layer_math_jensen():
    # 门4: 曲线层 per-layer 消费 vs 标量 — 两级验证 (mt-cc6998fa52ce 重钉)。
    # (a) 生产窄带 (boot2 v3, bs512 数组散布 224.7-254.7): iso-mean 方差项
    #     ≈0 — face 在该段局部线性; v2 探针 +5.4% 系宽散布 8.5-89.9 跨
    #     io_face knee 的方差项, boot2 窄带下消失 (实测 H20 -0.008% /
    #     GCU -0.000%)。断言 |d|≤0.1% (窄带物理一致性)。
    # (b) 历史宽散布 fixture (v2 存档件数组重塑 temp doc): 方差项必须显形
    #     (v2 探针锚 +5.4%) — 引擎 mean-of-times 数学门: mean-first 回归
    #     (先平均 e_act 过曲线) 将把 d 压到恰 0, 被 (b) 捕获。
    # 标量-240.6 对照 (数据件 v3 per_bs.512): 字节面守恒 + scalar 路径。
    result_pl = _run_bs(512)
    result_scalar = _run_bs(512, extra_repl=[
        ('  feature:\n', '  feature:\n    moe_e_act_per_layer: {}\n'
         f'    moe_e_act_uniq: {UNIQ_DATA}\n'),
    ])
    row_pl, row_sc = _moe_row(result_pl), _moe_row(result_scalar)
    assert row_pl is not None and row_sc is not None
    assert row_sc.get('E_ACT') == 240.6 and 'E_ACT_PER_LAYER' not in row_sc, \
        f"标量对照未走 scalar 路径: {row_sc.get('E_ACT')}"
    # 字节面一致 (层均值标量守恒): io 逐位同 (表行 params 键不落, io 含 w_el 全量)
    assert row_pl['io'] == row_sc['io'], \
        f"字节账漂: {row_pl['io']} vs {row_sc['io']}"
    pl_prod = row_pl['E_ACT_PER_LAYER']
    e_iso = round(sum(pl_prod) / len(pl_prod), 2)
    # (a) iso-mean 标量腿: 双端 |d| ≤ 0.1%
    import tempfile as _tf
    iso = _tf.NamedTemporaryFile('w', suffix='.json', delete=False)
    json.dump({'per_bs': {'512': {'e_act': e_iso}}}, iso)
    iso.close()
    try:
        for hw in ('H20SXM', 'GCU400'):
            r_iso = _moe_row(_run_bs(512, hw=hw, extra_repl=[
                ('  feature:\n', '  feature:\n    moe_e_act_per_layer: {}\n'
                 f'    moe_e_act_uniq: {iso.name}\n')]))
            r_pl_hw = _moe_row(_run_bs(512, hw=hw))
            d = (r_pl_hw['duration'] - r_iso['duration']) / r_iso['duration']
            assert abs(d) <= 0.001, \
                f'{hw} 窄带 iso-mean 方差项漂出带: {d:.3%} (boot2 窄带应 ≈0)'
    finally:
        os.unlink(iso.name)
    # (b) 宽散布数学门: v2 存档件数组 (8.5-89.9) 重塑 per_layer fixture —
    # per-layer 时长均值必须 > iso-mean 标量时长 (face 非线性方差项显形)。
    v2_doc = json.load(open(os.path.join(
        THEORY_ROOT, 'core/collections/op/performance/data/q36_route_uniq_bs512.json')))
    v2_entry = v2_doc['per_bs']['512']
    wide = _tf.NamedTemporaryFile('w', suffix='.json', delete=False)
    json.dump({'per_bs': {'512': {'e_act': v2_entry['e_act'],
                                  'per_layer': v2_entry['per_layer_same_mean']}}},
              wide)
    wide.close()
    try:
        r_wide_pl = _moe_row(_run_bs(512, hw='GCU400', extra_repl=[
            ('  feature:\n', '  feature:\n    moe_e_act_per_layer: ' + wide.name + '\n')]))
        r_wide_sc = _moe_row(_run_bs(512, hw='GCU400', extra_repl=[
            ('  feature:\n', '  feature:\n    moe_e_act_per_layer: {}\n'
             f'    moe_e_act_uniq: {wide.name}\n')]))
        assert r_wide_sc.get('E_ACT') == 48.4 and 'E_ACT_PER_LAYER' not in r_wide_sc
        d_wide = (r_wide_pl['duration'] - r_wide_sc['duration']) / r_wide_sc['duration']
        assert 0.005 < d_wide < 0.15, \
            f'GCU 宽散布方差项漂出带: {d_wide:.2%} (v2 探针锚 +5.4%)'
    finally:
        os.unlink(wide.name)


def test_mok4l_no_feature_section():
    # 门5: 无 feature 段模型 (mok4l 4L 独立栈) → feature_cfg 无键零漂
    update_cfg = {'path': CFG_MOK4L, 'hw_cfg': {'hardware': ['H20SXM'], 'n_device': 1}}
    run_config = loader.load('run_config', cfg=update_cfg)['this']
    assert 'moe_e_act_per_layer' not in run_config.feature_cfg, \
        '无段模型泄漏 feature 默认层'
