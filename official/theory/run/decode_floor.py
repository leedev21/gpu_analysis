"""Model-level decode TPOT theoretical floor (SoT hy4_extreme_inference_target_sot_20261107 §2.2).

TPOT_floor = (T_W + T_KV + T_comm + T_compute_exposed) / accept_len(MTP)

  T_W    = 激活权重字节/卡 ÷ HBM_BW_eff
           (bs 小 = 本卡被激活的专家; 满批 = 本卡全部专家权重流读)
  T_KV   = KV_bytes/tok × Σ_active_ctx/卡 ÷ BW
           (MLA (kv_lora+rope)/层; GQA 2*n_kv*head_dim; DSA/MSA 按选中集; SWA 按窗口; GDN 按状态)
  T_comm = dispatch/combine/allgather/allreduce alpha-beta (device.yaml comm_alpha/D-D)
  T_compute_exposed = max(0, GEMM+FLOPs/peak_eff − T_W)  (roofline 外露计算项)

设备口径 (SoT §5 钉版): GCU400 推理 3.2TB/s (训练 3.6TB), H20 4.0TB/s;
GCU400 2D_fp8 692T, H20 2D_fp16 148T; comm_alpha H20 25µs / GCU400 45µs。
"""

import math
import os

import click
import yaml

import theory
from theory.core.backend.hardware import hw_loader

MODEL_CONF = os.path.join(
    os.path.dirname(theory.__file__),
    'core', 'collections', 'model', 'conf', 'decode_models.yaml')

W_BYTES = {'bf16': 2.0, 'fp8': 1.0, 'w4a8': 0.5}
ACT_BYTES = {'bf16': 2.0, 'fp8': 1.0, 'w4a8': 1.0}
KV_BYTES = {'bf16': 2.0, 'fp8': 1.0, 'w4a8': 1.0}
INFER_BW_OVERRIDE = {'GCU400': 3200.0}
HW_CALIB_NOTE = {
    'GCU400': ('L600=GCU400 (triton target gcu-enflame-tops--gcu400, '
               'topsop_w4a8_fused_experts_impl_contract 20261029); '
               '标定来源 = device.yaml 在位值 (推理 3.2TB/s 训 3.6 / 2D_fp8 692T / '
               'ECCL comm_alpha 45µs — 70 节点 L600×8 profile 派生, 钉版勿重标)'),
    'H20SXM': '标定来源 = device.yaml 在位值 (4.0TB/s / 2D_fp16 148T / comm_alpha 25µs)',
}
US_PER_MS = 1000.0


def load_models():
    with open(MODEL_CONF) as f:
        return yaml.safe_load(f)


def get_hw(hw_name):
    return hw_loader.get(hw_name)


def peak_bw_gbs(hw):
    if hw.name in INFER_BW_OVERRIDE:
        return INFER_BW_OVERRIDE[hw.name]
    return float(hw._storage['L3_bandwidth'])


def peak_tops(hw, dtype):
    compute_key = '2D_fp8' if dtype in ('fp8', 'w4a8') else '2D_fp16'
    tops = float(hw._compute.get(compute_key, 0) or 0)
    if tops <= 0:
        tops = float(hw._compute['2D_fp16'])
    eff_key = '2D_fp8' if dtype in ('fp8', 'w4a8') else '2D_fp16'
    try:
        eff = float(hw._efficiency[eff_key])
    except Exception:
        eff = 0.9
    return tops, eff


def _attn_params_per_layer(card):
    if card.get('attn_params_per_layer'):
        return float(card['attn_params_per_layer'])
    attn = card['attn']
    hidden = card['hidden']
    if attn['type'] == 'gqa':
        q_heads = attn.get('q_heads', 32)
        qkv = hidden * (q_heads * attn.get('head_dim', 128)
                        + 2 * attn['kv_heads'] * attn.get('head_dim', 128))
        o = hidden * q_heads * attn.get('head_dim', 128)
        return qkv + o
    if attn['type'] == 'hybrid_gdn':
        full = attn['full']
        gdn = attn['gdn']
        q_heads = full.get('q_heads', 16)
        full_p = (hidden * (q_heads * full['head_dim']
                            + 2 * full['kv_heads'] * full['head_dim'])
                  + hidden * q_heads * full['head_dim'])
        gdn_p = (hidden * (2 * gdn['k_heads'] * gdn['head_dim']
                           + 2 * gdn['v_heads'] * gdn['head_dim']
                           + gdn['v_heads'] * 4)
                 + gdn['v_heads'] * gdn['head_dim'] * hidden)
        total = full['layers'] * full_p + gdn['layers'] * gdn_p
        return total / card['layers']
    raise ValueError(f"unsupported attn type: {attn['type']}")


def _kv_bytes_per_tok(card, dtype):
    attn = card['attn']
    bpe = KV_BYTES[dtype]
    if attn['type'] == 'mla':
        return (attn['kv_lora'] + attn['rope']) * bpe
    if attn['type'] == 'gqa':
        return 2 * attn['kv_heads'] * attn['head_dim'] * bpe
    if attn['type'] == 'hybrid_gdn':
        return 2 * attn['full']['kv_heads'] * attn['full']['head_dim'] * bpe
    raise ValueError(f"unsupported attn type: {attn['type']}")


def _kv_layers(card):
    attn = card['attn']
    if attn['type'] == 'hybrid_gdn':
        return float(attn['full']['layers'])
    return float(card['layers'])


def _active_ctx(card, ctx):
    """Attention 实际读的上下文长度 (DSA/MSA 选中集, SWA 窗口)。"""
    attn = card['attn']
    if 'indexer' in attn:
        sel = attn['indexer']['topk'] + attn['indexer'].get('local', 0)
        return float(min(ctx, sel))
    if 'sparse' in attn:
        s = attn['sparse']
        sel = s['topk_blocks'] * s['block'] + s.get('local_blocks', 0) * s['block']
        return float(min(ctx, sel))
    if 'swa' in attn:
        swa_sel = attn['swa']['layers'] * min(ctx, attn['swa']['window'])
        other = card['layers'] - attn['swa']['layers']
        other_sel = other * ctx
        return (swa_sel + other_sel) / card['layers']
    return float(ctx)


def _parallel_profile(card, cards, parallel=None):
    if parallel:
        prof = {}
        for kv in parallel.split(','):
            k, v = kv.split('=')
            prof[k.strip()] = int(v)
        return prof
    dep = card['deployments']
    if cards in dep:
        return dict(dep[cards])
    keys = sorted(dep)
    if cards <= keys[0]:
        return dict(dep[keys[0]])
    return dict(dep[keys[-1]])


def _weights_bytes_per_card(card, dtype, prof, bs, mtp_on, stream=False):
    """本卡一个 decode step 需流读的权重字节。

    stream=False (缺省, 物理下限): 路由激活口径 — bs 小 = 本卡被激活的专家;
    stream=True (工程等效复算口径): 本卡常驻权重全量流读 (SoT §3.2 dense 16GB 同型)。
    满批 (bs 大) 时激活口径自动收敛到全部本卡专家。
    """
    w = W_BYTES[dtype]
    hidden = card['hidden']
    moe = card.get('moe')
    tp = prof.get('tp', 1)
    ep = prof.get('ep', 1)
    dp = prof.get('dp', 1)
    attn_ppl = _attn_params_per_layer(card)
    layers = card['layers']
    moe_layers = card.get('moe_layers', layers if moe else 0)
    dense_layers = layers - moe_layers

    attn_bytes = attn_ppl * layers * w
    if dp > 1:
        attn_per_card = attn_bytes
    else:
        attn_per_card = attn_bytes / tp
    bytes_card = attn_per_card

    dense_bytes = dense_layers * 3 * card['dense_inter'] * hidden * w
    bytes_card += dense_bytes / (dp if dp > 1 else tp)

    vocab_bytes = 2 * card['vocab'] * hidden * w
    bytes_card += vocab_bytes / max(tp, dp, ep)

    if moe:
        expert_p = 3 * moe['inter'] * hidden
        shared_bytes = moe.get('shared', 0) * expert_p * moe_layers * w
        routed_total = moe['experts'] * expert_p * moe_layers
        if bs <= 1:
            act_frac = min(1.0, moe['topk'] / moe['experts'])
        else:
            act_frac = 1.0 - (1.0 - moe['topk'] / moe['experts']) ** bs
        if stream:
            act_frac = 1.0
        routed_div = ep if (dp > 1 or ep > 1) else tp
        bytes_card += routed_total * w * act_frac / routed_div
        if dp > 1:
            bytes_card += shared_bytes
        else:
            bytes_card += shared_bytes / tp

    mtp_card = card.get('mtp')
    if mtp_card and mtp_on:
        mtp_layer_p = attn_ppl + (3 * moe['inter'] * hidden * moe['topk'] / ep
                                  if moe else 3 * card['dense_inter'] * hidden)
        bytes_card += mtp_card['layers'] * mtp_layer_p * w
    return bytes_card


def _kv_state_bytes_per_card(card, dtype, prof, bs, ctx, kv_full_read=False):
    tp = prof.get('tp', 1)
    dp = prof.get('dp', 1)
    seqs_per_card = max(1.0, math.ceil(bs / dp))
    kv_bpt = _kv_bytes_per_tok(card, dtype)
    kv_heads = 1
    attn = card['attn']
    if attn['type'] == 'gqa':
        kv_heads = attn['kv_heads']
    elif attn['type'] == 'hybrid_gdn':
        kv_heads = attn['full']['kv_heads']
    heads_per_rank = max(1.0, kv_heads / tp)
    kv_frac = min(1.0, heads_per_rank / kv_heads)
    act_ctx = float(ctx) if kv_full_read else _active_ctx(card, ctx)
    kv_bytes = seqs_per_card * act_ctx * kv_bpt * _kv_layers(card) * kv_frac
    state_bytes = 0.0
    if attn['type'] == 'hybrid_gdn':
        gdn = attn['gdn']
        state_bytes = seqs_per_card * gdn['layers'] * gdn['ssm_bytes_per_layer'] * 2 / tp
    return kv_bytes, state_bytes


def _comm_us_per_step(card, hw, prof, bs, dtype):
    """每 step 集合通信 alpha-beta (device.yaml comm_alpha + D-D 环形流量)。"""
    link = hw._link
    hidden = card['hidden']
    act_bpe = ACT_BYTES[dtype]
    layers = card['layers']
    moe = card.get('moe')
    tp = prof.get('tp', 1)
    ep = prof.get('ep', 1)
    total_us = 0.0

    def ccl(ccl_type, elements, ranks):
        if ranks <= 1:
            return 0.0
        return hw.get_ccl_latency(ccl_type, link, [max(1, int(elements))],
                                  act_bpe, ranks, 'D-D', None)

    if tp > 1:
        ar_elems = bs * hidden
        total_us += layers * 2 * ccl('allreduce', ar_elems, tp)
    if ep > 1 and moe:
        dispatch_elems = bs * moe['topk'] * hidden / ep
        total_us += card.get('moe_layers', layers) * (
            ccl('alltoall', dispatch_elems, ep) + ccl('alltoall', dispatch_elems, ep))
        dp = prof.get('dp', 1)
        ag_elems = bs * hidden / dp
        total_us += card.get('moe_layers', layers) * ccl('allgather', ag_elems, dp)
    return total_us


def compute_floor(model_card, hw_name, cards, dtype, bs, ctx, mtp=False,
                  parallel=None, kv_full_read=False, stream=False):
    card = model_card
    hw = get_hw(hw_name)
    prof = _parallel_profile(card, cards, parallel)
    bw = peak_bw_gbs(hw)
    tops, eff = peak_tops(hw, dtype)

    w_bytes = _weights_bytes_per_card(card, dtype, prof, bs, mtp, stream=stream)
    t_w_ms = w_bytes / (bw * 1e9) * 1e3
    w_stream_bytes = _weights_bytes_per_card(card, dtype, prof, bs, mtp, stream=True)
    t_w_stream_ms = w_stream_bytes / (bw * 1e9) * 1e3

    kv_bytes, state_bytes = _kv_state_bytes_per_card(card, dtype, prof, bs, ctx, kv_full_read)
    t_kv_ms = (kv_bytes + state_bytes) / (bw * 1e9) * 1e3

    comm_us = _comm_us_per_step(card, hw, prof, bs, dtype)
    t_comm_ms = comm_us / US_PER_MS

    hidden = card['hidden']
    layers = card['layers']
    moe = card.get('moe')
    attn_ppl = _attn_params_per_layer(card)
    tp = prof.get('tp', 1)
    ep = prof.get('ep', 1)
    dp = prof.get('dp', 1)
    is_dp = dp > 1
    moe_layers = card.get('moe_layers', layers if moe else 0)
    dense_layers = layers - moe_layers

    attn_div = dp if is_dp else tp
    fixed_div = dp if is_dp else tp
    gemm_params = attn_ppl * layers / attn_div
    if moe:
        moe_div = ep if (dp > 1 or ep > 1) else tp
        gemm_params += moe_layers * moe['topk'] * 3 * moe['inter'] * hidden / moe_div
        gemm_params += moe_layers * moe.get('shared', 0) * 3 * moe['inter'] * hidden / fixed_div
    gemm_params += dense_layers * 3 * card['dense_inter'] * hidden / fixed_div
    gemm_params += 2 * card['vocab'] * hidden / max(tp, dp, ep)
    mtp_card = card.get('mtp')
    if mtp_card and mtp:
        mtp_act = moe['topk'] + moe.get('shared', 0) if moe else 1
        mtp_inter = moe['inter'] if moe else card['dense_inter']
        gemm_params += mtp_card['layers'] * (attn_ppl / attn_div
                                             + 3 * mtp_inter * hidden * mtp_act / ep)
    gemm_flops = 2 * gemm_params * bs
    t_gemm_ceil_ms = gemm_flops / (tops * 1e12 * eff) * 1e3

    attn = card['attn']
    if attn['type'] == 'gqa':
        q_dim = attn.get('q_heads', 32) * attn.get('head_dim', 128)
    elif attn['type'] == 'mla':
        q_dim = 128 * (128 + attn['rope'])
    else:
        q_dim = attn.get('full', {}).get('q_heads', 16) * attn.get('full', {}).get('head_dim', 256)
    act_ctx = float(ctx) if kv_full_read else _active_ctx(card, ctx)
    attn_flops = 4 * max(1.0, math.ceil(bs / dp)) * act_ctx * q_dim * _kv_layers(card)
    t_attn_ms = attn_flops / (tops * 1e12 * eff) * 1e3
    t_compute_ms = max(0.0, t_gemm_ceil_ms + t_attn_ms - t_w_ms - t_kv_ms)

    itl_floor_ms = t_w_ms + t_kv_ms + t_comm_ms + t_compute_ms
    accept = 1.0
    if mtp_card and mtp:
        accept = mtp_card['accept']
    tpot_floor_ms = itl_floor_ms / accept

    l3_gb = float(hw._storage['L3'])
    kv_resident_bytes = (max(1.0, math.ceil(bs / dp)) * float(ctx)
                         * _kv_bytes_per_tok(card, dtype) * _kv_layers(card))
    mem_need_gb = (w_stream_bytes + kv_resident_bytes) / 1e9
    return {
        'model': None, 'hw': hw.name, 'cards': cards, 'parallel': prof,
        'dtype': dtype, 'bs': bs, 'ctx': ctx, 'mtp': bool(mtp),
        't_w_ms': round(t_w_ms, 6), 't_kv_ms': round(t_kv_ms, 6),
        't_w_stream_ms': round(t_w_stream_ms, 6),
        'weights_stream_gb_per_card': round(w_stream_bytes / 1e9, 3),
        't_comm_ms': round(t_comm_ms, 6), 't_compute_ms': round(t_compute_ms, 6),
        'itl_floor_ms': round(itl_floor_ms, 6), 'accept_len': accept,
        'tpot_floor_ms': round(tpot_floor_ms, 6),
        'tpot_target_ms': round(1.25 * tpot_floor_ms, 6),
        'weights_gb_per_card': round(w_bytes / 1e9, 3),
        'kv_gb_per_card': round(kv_bytes / 1e9, 3),
        'fit': bool(mem_need_gb <= l3_gb * 0.92),
        'peak_bw_gbs': bw, 'peak_tops': tops, 'gemm_eff': eff,
        'hw_calib': HW_CALIB_NOTE.get(hw_name, '标定来源 = device.yaml 在位值'),
    }


ANCHORS = [
    {
        'id': 'a1_qwen36_35b_h20_tp8_bf16_bs1',
        'kind': 'measured_tpot',
        'calc': dict(model='qwen36_35b', hw='H20SXM', cards=8, parallel='tp=8',
                     dtype='bf16', bs=1, ctx=32, mtp=False, t_w_mode='stream'),
        'measured_ms': 4.10,
        'tol_pct': 15.0,
        'source': ('model_benchmark_factory docs/day0_qwen36_r3_w1_profile_20261024.md '
                   'T8-BF16 8卡 bs1 TPOT 4.10ms (vllm 0.22.1)'),
        'semantics': ('复算口径 = t_w stream (per-card 常驻权重全量流读, SoT §3.2 dense 16GB 同型) '
                      '+ alpha comm; bs1 实测含 host 链 ~1.5-2ms (HY4 SoT §2.2 定性: decode '
                      '极致化主战场在 host), 物理激活下限见 a1b'),
    },
    {
        'id': 'a1b_qwen36_activated_floor_sanity',
        'kind': 'floor_le_measured',
        'calc': dict(model='qwen36_35b', hw='H20SXM', cards=8, parallel='tp=8',
                     dtype='bf16', bs=1, ctx=32, mtp=False, t_w_mode='activated'),
        'measured_ms': 4.10,
        'source': '同 a1; 激活口径 floor 必须 ≤ 实测 (下限序关系)',
    },
    {
        'id': 'a2_qwen3_8b_a100pcie40g_tp1_bf16_bs1',
        'kind': 'measured_tpot',
        'calc': dict(model='qwen3_8b', hw='A100PCIE40G', cards=1, parallel='tp=1',
                     dtype='bf16', bs=1, ctx=32, mtp=False, t_w_mode='stream'),
        'measured_ms': 13.603,
        'tol_pct': 15.0,
        'source': ('model_benchmark_agent runs/perf-align/R1/01_model_matrix/gpu_a100/'
                   'results.jsonl a100pcie40g_t1_bf16 bs1 (vllm 0.12.1.dev cgraph, '
                   'input_len=32 decode_len=128)'),
        'semantics': 'dense 无路由, stream=activated 同一物理口径',
    },
    {
        'id': 'a3_hy4_step5120_decomposition',
        'kind': 'hy4_reference',
        'source': ('HY4_vllm xlsx 性能目标拆解 sheet (输入 5120, 1 step 3.335s, 直解值在案) '
                   '+ SoT §2.1/§2.2; 逐项「目标公式列」推导式未随 xlsx 提供, 取可复算面'),
    },
]

HY4_SHEET_ITEMS_NS = {
    'step_gaps': 13_384_528,
    'preprocess': 23_341_698,
    'indexer_21L': 251_031_119.1,
    'matmul_w_indexer_21L': 166_975_200,
    'matmul_wo_indexer_57L': 439_226_496,
    'attn_78L': 1_084_646_628,
    'moe_77L': 443_186_975,
    'mqa_21L': 124_967_178,
    'topk_21L': 83_484_513,
    'dispatch_77L': 367_027_815,
    'combine_77L': 272_958_070,
    'lmhead': 524_119,
    'mtp': 68_049_314,
}
HY4_SHEET_STEP_TOTAL_NS = 3_335_197_000
HY4_ITL_SLA_MS = 67.5
HY4_MTP3_ACCEPT = 2.7
HY4_SLA_TPOT_MS = 25.0
HY4_ITL_TARGET_MS = 27.0


def run_anchor(models, anchor):
    calc = dict(anchor.get('calc') or {})
    if not calc:
        calc = dict(model='hy4', hw='GCU400', cards=16, dtype='w4a8',
                    bs=96, ctx=32768, mtp=True)
    t_w_mode = calc.pop('t_w_mode', 'activated')
    parallel = calc.pop('parallel', None)
    card = models[calc['model']]
    result = compute_floor(card, calc['hw'], calc['cards'], calc['dtype'],
                           calc['bs'], calc['ctx'], calc['mtp'], parallel,
                           stream=(t_w_mode == 'stream'))
    if anchor['kind'] == 'measured_tpot':
        dev = abs(result['itl_floor_ms'] - anchor['measured_ms']) / anchor['measured_ms'] * 100
        passed = dev <= anchor['tol_pct']
        return {'id': anchor['id'], 'passed': passed, 'deviation_pct': round(dev, 2),
                'calc_ms': result['itl_floor_ms'], 'measured_ms': anchor['measured_ms'],
                'detail': result}
    if anchor['kind'] == 'floor_le_measured':
        passed = result['itl_floor_ms'] <= anchor['measured_ms']
        return {'id': anchor['id'], 'passed': passed,
                'calc_ms': result['itl_floor_ms'], 'measured_ms': anchor['measured_ms'],
                'detail': result}
    if anchor['kind'] == 'hy4_reference':
        total_ns = sum(HY4_SHEET_ITEMS_NS.values())
        sum_dev = abs(total_ns - HY4_SHEET_STEP_TOTAL_NS) / HY4_SHEET_STEP_TOTAL_NS * 100
        tpot_calc = HY4_ITL_SLA_MS / HY4_MTP3_ACCEPT
        tpot_dev = abs(tpot_calc - HY4_SLA_TPOT_MS) / HY4_SLA_TPOT_MS * 100
        hy4 = models['hy4']
        floor = compute_floor(hy4, 'GCU400', 16, 'w4a8', 96, 32768, True)
        floor_ok = floor['itl_floor_ms'] <= HY4_ITL_TARGET_MS
        return {'id': anchor['id'],
                'passed': bool(sum_dev <= 1.0 and tpot_dev <= 1.0 and floor_ok),
                'sum_items_ns': total_ns, 'sum_dev_pct': round(sum_dev, 3),
                'tpot_formula_ms': round(tpot_calc, 3), 'tpot_dev_pct': round(tpot_dev, 3),
                'hy4_floor_itl_ms': floor['itl_floor_ms'],
                'hy4_floor_le_target_27ms': floor_ok, 'detail': floor}
    raise ValueError(f"unknown anchor kind {anchor['kind']}")


def run_all_anchors():
    models = load_models()
    return [run_anchor(models, a) for a in ANCHORS]


def build_table():
    models = load_models()
    ends = ['H20SXM', 'GCU400']
    dtypes = ['bf16', 'fp8', 'w4a8']
    ctxs = [2048, 32768, 262144]
    bss = [1, 8]
    rows = []
    for name, card in models.items():
        for cards in sorted(card['deployments']):
            for hw in ends:
                for dtype in dtypes:
                    for mtp in (False, True):
                        if mtp and not card.get('mtp'):
                            continue
                        for bs in bss:
                            for ctx in ctxs:
                                r = compute_floor(card, hw, cards, dtype, bs, ctx, mtp)
                                r['model'] = name
                                rows.append(r)
    return rows


class DecodeFloorCLI:
    """decode-floor / decode-table / decode-anchors 命令 (run/app.py 装配为平铺命令)。"""

    @click.command(name='decode-floor')
    @click.option('--model', required=True, help='decode_models.yaml 卡名')
    @click.option('--hw', required=True, help='device.yaml 设备名')
    @click.option('--cards', required=True, type=int)
    @click.option('--dtype', type=click.Choice(['bf16', 'fp8', 'w4a8']), default='bf16')
    @click.option('--bs', type=int, default=1)
    @click.option('--ctx', type=int, default=2048)
    @click.option('--mtp', is_flag=True)
    @click.option('--parallel', default=None, help="如 'tp=8' 或 'dp=16,ep=16'")
    @click.option('--stream', is_flag=True, help='T_W 用常驻全量流读口径 (缺省激活口径)')
    def floor(model, hw, cards, dtype, bs, ctx, mtp, parallel, stream):
        card = load_models()[model]
        r = compute_floor(card, hw, cards, dtype, bs, ctx, mtp, parallel, stream=stream)
        r['model'] = model
        click.echo(yaml.safe_dump(r, sort_keys=True, allow_unicode=True))

    @click.command(name='decode-table')
    @click.option('--out', default=None, help='输出 yaml 路径 (缺省打印)')
    def table(out):
        rows = build_table()
        header = {
            'schema_version': 'v0',
            'artifact': 'decode-tpot-target-table',
            'task': 'mt-f927fc863c29 [P1·10ms-TPOT 目标体系·T2]',
            'generator': 'theory decode-table',
            'device_pinned': ('GCU400 推理 3.2TB/s (训 3.6TB) / 2D_fp8 692T; '
                              'H20SXM 4.0TB/s / 2D_fp16 148T; comm_alpha H20 25µs / GCU 45µs '
                              '(device.yaml 钉版, SoT §5)'),
            'formula': {
                'itl_floor': 'T_W + T_KV + T_comm + T_compute_exposed',
                'tpot_floor': 'itl_floor / accept_len(MTP)',
                't_w': '激活权重字节/卡 ÷ HBM_BW (满批收敛到本卡全部专家流读); '
                       't_w_stream_ms = 常驻全量流读参考口径',
                't_kv': 'KV_bytes/tok × Σactive_ctx/卡 ÷ BW (MLA (kv_lora+rope)/层, '
                        'GQA 2*n_kv*head_dim, DSA/MSA 选中集, SWA 窗口, GDN 状态)',
                't_comm': 'allreduce/dispatch+combine alltoall/allgather alpha-beta '
                          '(device.yaml comm_alpha + D-D)',
                't_compute_exposed': 'max(0, (GEMM+attn FLOPs)/peak_eff − T_W − T_KV)',
                'units': '全 *_ms 字段为毫秒; *_gb_per_card 为 GB',
            },
            'gate': {
                'judgement': 'measured_TPOT ≤ K_lat × TPOT_floor',
                'K_lat': 1.25,
                'key': ['model', 'hw', 'cards', 'parallel', 'dtype', 'mtp', 'bs', 'ctx'],
                'rule': '门键含 dtype 与 mtp 档 — 禁跨 dtype 比对 (SoT §3.1-4)',
            },
            'notes': [
                'fit=false 行 = 权重+KV 超单卡 L3 92%, 该部署档不可行 (消费侧过滤)',
                'GCU comm_alpha 45µs 为 ECCL 协议 floor; HY4 deepep_ll 实测 23µs — '
                'MoE dispatch/combine 的 floor 在此口径上界内 (SoT §4-L1)',
                'Step-5 CSA 层选中集口径未公开, floor 按 full ctx 读 (上界近似)',
                '锚回归口径见 run/decode_floor.py ANCHORS (a1 stream 工程等效 / '
                'a1b 激活下限序 / a2 dense / a3 HY4 公式复算)',
                'L600 = GCU400 SKU (triton target gcu-enflame-tops--gcu400, '
                'topsop_w4a8_fused_experts_impl_contract 20261029) — 表内 hw=GCU400 '
                '行即 L600 行, 行内 hw_calib 注明标定来源 (mt-0cc90a5d96b4 增量注记)',
            ],
        }
        doc = dict(header)
        doc['row_count'] = len(rows)
        doc['rows'] = rows
        text = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=120)
        if out:
            with open(out, 'w') as f:
                f.write(text)
            click.echo(f'wrote {out} rows={len(rows)}')
        else:
            click.echo(text)

    @click.command(name='decode-anchors')
    def anchors():
        results = run_all_anchors()
        for r in results:
            flag = 'PASS' if r['passed'] else 'FAIL'
            line = f"[{flag}] {r['id']}"
            if 'deviation_pct' in r:
                line += f" calc={r['calc_ms']}ms measured={r['measured_ms']}ms dev={r['deviation_pct']}%"
            elif 'sum_dev_pct' in r:
                line += (f" sum_dev={r['sum_dev_pct']}% tpot_formula={r['tpot_formula_ms']}ms"
                         f" (dev {r['tpot_dev_pct']}%) hy4_floor_itl={r['hy4_floor_itl_ms']}ms"
                         f" ≤27ms={r['hy4_floor_le_target_27ms']}")
            elif 'calc_ms' in r:
                line += f" floor={r['calc_ms']}ms measured={r['measured_ms']}ms"
            click.echo(line)
        if not all(r['passed'] for r in results):
            raise SystemExit(1)
