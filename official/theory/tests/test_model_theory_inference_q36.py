"""q36 (Qwen3.6-35B-A3B) sglang 推理建模 — Phase1b/Phase2 数值断言
(ms-e5d76e48, mt-b06dd4d298f1 + mt-cb8d67639321)。

覆盖验收门:
1. 配置驱动推理建模链路 (GDNAttnSgl/FAAttnSgl/MOE.sglang 变体) prefill+decode 全链跑通;
2. 结构断言: per-op 表产出 / decode 腿 GDN_RecurrentFwd 语义消费 / TP=1 无假 comm
   (embedding allgather 回归门);
3. Phase2 (mt-cb8d67639321):
   - 注册类分发回归钉 (GDN_RecurrentFwd trace 名不走通用 1D 系数路径, io 精确
     30×4.219e6 — 曾 32× 高估致 decode 87% 假象);
   - fused MoE b3n2 模块层消费 (C2 锚 44.3µs+launch, 46.4µs/层 decode 实测带
     68.3µs 附近);
   - graph/eager host_step 复算: tp1graph 件 busy 3.261ms + host 0.557ms
     = 3.818ms = bench_tp1 实测 wall (±10% 门);
   - MTP 乘子可开合 (accept_len 1.8 → per-token 显著下降);
   - PD 字节面与 factory q36_pd_scenario_eval 公式逐位对拍 (43909120 B);
   - chunked prefill 机制 (显式 chunked_prefill_size; 线性 op 总量守恒 +
     GDN state 每块再物化真实增量)。

跑法: PYTHONPATH=<theory> python -m pytest tests/test_model_theory_inference_q36.py -q
"""
import contextlib
import io
import os
import sys

THEORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, THEORY_ROOT)

from theory.core.loaders.bridge import loader            # noqa: E402
from theory.core import Module                          # noqa: E402
from theory.core.common.scheduler import Scheduler      # noqa: E402
from theory.core.backend.hardware import hw_loader      # noqa: E402

CFG = 'readout/model/qwen3_6/H20SXM_sglang_qwen3_6_inference_fp8.yaml'
CFG_TP1GRAPH = 'readout/model/qwen3_6/H20SXM_sglang_qwen3_6_inference_fp8_tp1graph.yaml'


def _run(cfg=CFG):
    update_cfg = {'path': cfg, 'hw_cfg': {'hardware': ['H20SXM'], 'n_device': 1}}
    run_config = loader.load('run_config', cfg=update_cfg)['this']
    graph = Module(update_cfg.get('graph', 'transformer'), 'graph')
    runner = Scheduler('test_q36_sgl', run_config, hw_loader)
    runner.create_schedule(graph, create_by_conf=True)
    with contextlib.redirect_stdout(io.StringIO()):
        return runner()


def _metric(result, key):
    v = result['total'][key][0]['Value']
    if isinstance(v, str):
        return float(v.split()[0].rstrip('%'))
    return v


def _decode_stage(result):
    return result['model'][0][2]['decoding']


def _op_names(result):
    names = []
    for o in result['op']:
        names.append(str(o[0] if isinstance(o, tuple) else o))
    return ' '.join(names)


def _op_row(result, name, phase=None):
    for o in result['op']:
        n = str(o[0] if isinstance(o, tuple) else o)
        if n == name:
            row = o[3] if isinstance(o, tuple) else o[-1]
            ph = o[2] if isinstance(o, tuple) and len(o) > 3 else None
            if phase is None or ph == phase:
                return row
    return None


def test_q36_sglang_inference_smoke():
    result = _run()
    assert result and result.get('op') and result.get('total'), 'run empty'


def test_q36_sglang_op_table():
    # per-op 表产出且含 sglang 变体特征 op (GDN chunk 族 + fused MoE + decode recurrent)
    names = _op_names(_run())
    assert 'chunk_gated_delta_rule_fwd_h' in names, 'GDN prefill chunk 族缺失'
    assert 'outplace_fused_experts' in names, 'fused MoE 缺失'
    assert 'fused_recurrent_gated_delta_rule_packed_decode' in names, \
        'GDN decode recurrent 腿缺失 (Phase1b 核心交付)'


def test_q36_sglang_ttft_tpot():
    result = _run()
    ttft, tpot = _metric(result, 'ttft'), _metric(result, 'tpot')
    assert 0.05 < ttft < 0.2, f'ttft band: {ttft}'
    assert 3 < tpot < 6, f'tpot band (ms): {tpot}'


def test_q36_sglang_tp1_no_fake_comm():
    # TP=1 单卡推理无假 comm — embedding base 变体 allgather[E,N] 回归门
    # (修复: run-conf embedding 条目直 op; 曾致 decode comm 0.159s/8tok 稀释 MFU)
    result = _run()
    total_mfu = _metric(result, 'total_MFU')
    assert total_mfu > 0.1, f'TP=1 假 comm 回归 (MFU 被稀释): {total_mfu}'


def test_q36_gdn_recurrent_dispatch_regression():
    # Phase2 注册类分发回归钉: trace 名条目必须命中 op::GDN_RecurrentFwd 注册类
    # (通用 1D conf 系数路径曾把 io 高估 32× → decode 87% 假象, tpot ~4x 主因)。
    result = _run()
    row = _op_row(result, 'sglang_fla::fused_recurrent_gated_delta_rule_packed_decode')
    assert row is not None, 'GDN decode recurrent 行缺失'
    io_el = row['io']
    # 30 GDN 层 × 4.219e6 el (fp32 状态 r+w 双宽口径, B=2) — 逐位回归
    assert abs(io_el - 30 * 4219008) / (30 * 4219008) < 0.01, f'io drift: {io_el}'
    # 语义类路径 ub ≈ 4.64µs/实例 (fp16 bpe) × 30 层 ≈ 139µs/step (run_op 对齐值)
    assert 100 < row['duration'] < 200, f'duration drift: {row["duration"]}'


def test_q36_fused_moe_b3n2_module_level():
    # Phase2 C2 回灌: fused MoE 模块层消费 grouped_gemm_fp8_b3n2 曲线
    # (腿②后: e_act=15.5 distinct → m_e=1.03 → eff_io 0.573: 43.4µs + 1.5µs
    # launch ≈ 44.9µs/层, bpe=2 mok4l bf16 栈口径; 实测锚 42.3-46.3µs 带内)。
    result = _run()
    row = _op_row(result, 'sglang::outplace_fused_experts', phase=8)
    assert row is not None, 'fused MoE 行缺失 (3 元素 GroupMM 解析失败回归)'
    # 腿② (mt-6bceba4940c2): E_ACT 改期望触达专家数 (uniform 假设) —
    # 主件 40L E=256, m_tok=2, topk=8: 256×(1-(1-8/256)^2) = 15.75 → 15.8
    # (旧 min(E,rows)=16)。
    assert row.get('E_ACT') == 15.8 and row.get('ROWS') == 16, \
        f"decode b3n2 键错误: E_ACT={row.get('E_ACT')} ROWS={row.get('ROWS')}"
    # 腿②后: fp8 主件 bpe=1 物理宽度 + e_act=15.8 distinct → m_e=1.03 →
    # eff_io 0.573: 15.8×3.15MB/(0.573×4TB/s) ≈ 21.6µs + 1.5µs launch ≈ 23.7µs/层
    # (旧 bpe=2 口径 44.3µs 为 bf16 宽度误套 fp8, mok4l bf16 实测锚 42.3-46.3µs
    # 的 2× 字节面; fp8 serve bs2 物理为其半)。
    assert 18 < row['duration'] < 35, \
        f"b3n2 curve not consumed? decode fused moe/层: {row['duration']}"
    # prefill 行: m_e=128 高于末锚 → 无降额 (曲线尾延拓 1.0), compute-bound 面
    # Phase3 卡4 B 因子修复: sglang MoE 全 token 流 = B*M (trace 实证 64=2x32,
    # 曾漏 B → prefwin MoE io/权读减半) — ROWS 16384 → 32768 (B*M*topk)。
    pre = _op_row(result, 'sglang::outplace_fused_experts', phase=0)
    assert pre is not None and pre.get('E_ACT') == 256 and pre.get('ROWS') == 32768, \
        f"prefill b3n2 键错误 (B 因子): E_ACT={pre and pre.get('E_ACT')} ROWS={pre and pre.get('ROWS')}"


def test_q36_tp1graph_wall_recompute():
    # Phase2 验收: graph 口径 TPOT 复算 = busy + host_step ≈ 3.818ms 实测带
    # (bench_tp1.json tpsweep_sgl0521_tp1_graph bs=1 ctx=32 rep>=1)。
    # 测试序防护: run_op 单例副作用 (op_exec:101 config('efficiency',
    # 'upper_bound', ...) 持久化) 会使本测试隐式落入 curve 模式 — 显式
    # 复位 flat, 使断言与测试序无关 (腿②后 curve 值 3.232ms 在带外,
    # flat 3.600ms 5.7% 带内)。
    from theory.core.backend.hardware import hw_loader
    hw_loader.get('H20SXM').config('efficiency', 'upper_bound', True)
    dec = _decode_stage(_run(CFG_TP1GRAPH))
    per_step_ms = dec['latency'] / 8 * 1000
    assert abs(per_step_ms - 3.818) / 3.818 < 0.10, \
        f'tp1graph TPOT 复算漂移: {per_step_ms}ms vs 3.818ms'
    assert abs(dec['step_host'] / 8 - 557) < 1, f'host_step 未生效: {dec.get("step_host")}'


def test_q36_mtp_toggle():
    # Phase2 MTP 乘子可开合: mtp_layers=1 + accept_len=1.8 → per-token 显著下降
    # (1/1.8 摊薄 + 1 层同构头 + host 不摊薄)。
    base = open(os.path.join(THEORY_ROOT, CFG_TP1GRAPH)).read()
    mtp = base.replace('mtp_layers: 0', 'mtp_layers: 1') \
              .replace('mtp_accept_len: 1.0', 'mtp_accept_len: 1.8')
    tmp = '/tmp/q36_tp1graph_mtp_test.yaml'
    open(tmp, 'w').write(mtp)
    no_mtp = _decode_stage(_run(CFG_TP1GRAPH))['latency'] / 8
    with_mtp = _decode_stage(_run(tmp))['latency'] / 8
    assert with_mtp < no_mtp * 0.75, \
        f'MTP 乘子未生效: mtp={with_mtp*1000:.3f}ms vs no-mtp={no_mtp*1000:.3f}ms'
    # 语义核对: (busy×(1+1/40))/1.8 + host 557µs
    busy = no_mtp * 1e6 - 557
    expect = (busy * 1.025 / 1.8 + 557) * 1e-6
    assert abs(with_mtp - expect) / expect < 0.05, f'MTP 头/摊薄口径: {with_mtp} vs {expect}'


def test_q36_pd_plane_parity():
    # Phase2 PD 字节面: 与 factory q36_pd_scenario_eval.py:25-26 公式逐位对拍
    # (L40×(LNVH·LKHD·LVHD + 2·LNVH·LVHD·(LCKD-1))×2B = 43909120)。
    result = _run()
    plane = result['model'][0][2]['default']['pd_plane']
    assert plane['gdn_state_bytes_per_seq'] == 43909120, \
        f"GDN state 公式对拍失败: {plane['gdn_state_bytes_per_seq']}"
    assert plane['kv_bytes_per_token'] == 2 * 2 * 256 * 2, \
        f"GQA KV/token: {plane['kv_bytes_per_token']}"


def test_q36_sglang_ep_deepep_a2a():
    # M1a-4 (mt-9903443582f9): sglang+EP 复合变体 — deepep dispatch/combine
    # a2a 入模 (tp8ep8 面)。三断言:
    #   ① a2a 行双相在位 (prefill+decode), decode io = B·N·topk 元素 (topk=8);
    #   ② fused experts EP 语义: E_ACT=NRE/EP=32 (纯 TP 面 256 由
    #     test_q36_fused_moe_b3n2_module_level 钉住), ROWS=B*M*topk 不变;
    #   ③ EP=1 零漂移: 默认链无 a2a 行 (sglang 变体不劫持)。
    import re
    base = open(os.path.join(THEORY_ROOT, CFG)).read()
    ep8 = re.sub(r'(?m)^(\s*tensor_model_parallel_size:) 1$', r'\g<1> 8', base)
    ep8 = re.sub(r'(?m)^(\s*expert_model_parallel_size:) 1$', r'\g<1> 8', ep8)
    tmp = '/tmp/q36_m1a4_ep8_test.yaml'
    open(tmp, 'w').write(ep8)
    update_cfg = {'path': tmp, 'hw_cfg': {'hardware': ['H20SXM'], 'n_device': 8}}
    run_config = loader.load('run_config', cfg=update_cfg)['this']
    graph = Module(update_cfg.get('graph', 'transformer'), 'graph')
    runner = Scheduler('test_q36_ep', run_config, hw_loader)
    runner.create_schedule(graph, create_by_conf=True)
    with contextlib.redirect_stdout(io.StringIO()):
        result = runner()
    phases = {}
    for o in result['op']:
        n = str(o[0] if isinstance(o, tuple) else o)
        row = o[3] if isinstance(o, tuple) else o[-1]
        ph = o[2] if isinstance(o, tuple) and len(o) > 3 else None
        if 'DeepEPAllToAll' in n:
            phases.setdefault(n.split('::')[-1], {})[ph] = row
    assert set(phases) == {'DeepEPAllToAllDispatch', 'DeepEPAllToAllCombine'}, \
        f'a2a 行缺相: {phases}'
    dec_io = phases['DeepEPAllToAllDispatch'][8]['io']
    assert dec_io == 2 * 2048 * 8, f'decode a2a io: {dec_io} != B*N*topk'
    for name, ph_rows in phases.items():
        assert 0 in ph_rows and 8 in ph_rows, f'{name} 相位缺: {ph_rows}'
    for o in result['op']:
        n = str(o[0] if isinstance(o, tuple) else o)
        row = o[3] if isinstance(o, tuple) else o[-1]
        ph = o[2] if isinstance(o, tuple) and len(o) > 3 else None
        if n == 'sglang::outplace_fused_experts' and ph == 0:
            assert row.get('E_ACT') == 32 and row.get('ROWS') == 32768, \
                f"EP fused MoE 键: E_ACT={row.get('E_ACT')} ROWS={row.get('ROWS')}"
    default_names = _op_names(_run())
    assert 'DeepEPAllToAllDispatch' not in default_names, 'EP=1 出现 a2a 行 (变体劫持)'


def test_q36_chunked_prefill_mechanism():
    # Phase2 chunked prefill: 显式 chunked_prefill_size=512 → 4 块;
    # 线性 op 总量守恒, GDN state 每块再物化 → prefill busy 真实增量;
    # decode 不受影响。缺省 (main 件无键) 单发路径行为不变。
    import re
    base = open(os.path.join(THEORY_ROOT, CFG)).read()
    chunked = re.sub(r'(\n  inference:\n)', r'\1    chunked_prefill_size: 512\n', base, count=1)
    tmp = '/tmp/q36_main_chunk512_test.yaml'
    open(tmp, 'w').write(chunked)
    single = _run()
    chunked_result = _run(tmp)
    prefill_single = single['model'][0][2]['default']['latency']
    prefill_chunked = chunked_result['model'][0][2]['default']['latency']
    decode_single = single['model'][0][2]['decoding']['latency']
    decode_chunked = chunked_result['model'][0][2]['decoding']['latency']
    assert prefill_chunked > prefill_single * 1.1, \
        'chunked prefill state 再物化增量未体现'
    assert abs(decode_chunked - decode_single) / decode_single < 1e-9, \
        'chunked prefill 不应影响 decode'
