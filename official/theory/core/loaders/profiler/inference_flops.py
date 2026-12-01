"""Inference phase FLOPs model — 分相 FLOPs 分母 + device peak (W2)。

config 等式复算 (拒绝手写常数): 支持 qwen3_5/3_6 MoE-GDN 族 (同构
Qwen3.5/3.6-35B-A3B, arch Qwen3_5MoeForConditionalGeneration)。分相模式:
  base   = ctx 无关项 (moe + full-attn proj + GDN + lm_head)
  decode = base + full-attn KV 读 4*nq*dh*ctx*n_full    (ctx 敏感项)
  prefill= base + full-attn score 4*nq*dh*(len/2)*n_full (causal 平均分)
审计锚 (qwen36-35b_inference.yaml, 2026-10-14 mfu_audit config-exact):
base 5.339G / decode_ctx2048 5.674G / prefill_len2048 5.506G。

peak TFLOPS: 权威源 = hardware/conf/device.yaml compute.2D_fp16
(H20SXM=148 / GCU400=346, bf16 dense); 未知设备回退 cfg['_peak_tflops']。
"""
import os

from omegaconf import OmegaConf

_ALIAS = {'H20': 'H20SXM', 'H20-96G': 'H20SXM', 'H20SXM': 'H20SXM',
          'GCU': 'GCU400', 'GCU400': 'GCU400', 'GCU400PCIE': 'GCU400PCIE'}


def _device_yaml_path():
    from theory.core.utils import collection_path
    return os.path.join(os.path.dirname(collection_path()),
                        'backend', 'hardware', 'conf', 'device.yaml')


def peak_tflops(device='H20', cfg=None):
    """device → dense bf16 peak TFLOPS (device.yaml compute.2D_fp16)。

    cfg['_peak_tflops'] 显式注入优先 (GCU 未定峰值等场景); 未知设备且无
    注入返回 None (MFU 不可算, 上层置 null)。
    """
    if cfg and cfg.get('_peak_tflops'):
        return float(cfg['_peak_tflops'])
    key = _ALIAS.get(device, device)
    path = _device_yaml_path()
    if not os.path.isfile(path):
        return None
    try:
        # device.yaml 使用 ${multiply:} 自定义 resolver — 经 hardware 包注册
        from theory.core.backend import hardware as _hw  # noqa: F401
        data = OmegaConf.to_container(
            OmegaConf.load(path), resolve=True)
        compute = (data.get(key) or {}).get('compute') or {}
        val = compute.get('2D_fp16') or compute.get('2D')
        return float(val) if val else None
    except Exception:
        return None


def derive_flops(cfg, ctx_decode, prefill_len=None):
    """qwen3_5/3_6 MoE-GDN family; returns (flops_dict_parts, totals).

    parts: {moe, attn_proj, lm_head} (GF 单位由调用者换算);
    totals: {base, decode, prefill(None if no prefill_len)}。
    """
    def g(*names, default=None):
        for n in names:
            if n in cfg:
                return cfg[n]
        tc = cfg.get('text_config', {}) or {}
        for n in names:
            if n in tc:
                return tc[n]
        return default
    H = g('hidden_size')
    V = g('padded_vocab_size', 'vocab_size')
    L = g('num_hidden_layers')
    E, topk = g('num_experts'), g('num_experts_per_tok')
    I, I_sh = g('moe_intermediate_size'), g('shared_expert_intermediate_size')
    nq, nkv, dh = g('num_attention_heads'), g('num_key_value_heads'), g('head_dim')
    gkh, gk = g('linear_num_key_heads'), g('linear_key_head_dim')
    gvh, gvd = g('linear_num_value_heads'), g('linear_value_head_dim')
    convk = g('linear_conv_kernel_dim', default=4)
    fai = g('full_attention_interval')
    n_full = (L + fai - 1) // fai if fai else L      # interval=4 -> L/4
    n_gdn = L - n_full
    moe = 6 * H * I * topk * L + 6 * H * I_sh * L + 2 * H * E * L
    fa_proj = n_full * 2 * (H * nq * dh + H * nkv * dh * 2 + nq * dh * H)
    gdn = n_gdn * (2 * H * (2 * gkh * gk + gvh * gvd) + 2 * gvh * gvd * H
                   + 2 * (gkh * gk + gvh * gvd) * convk + gvh * 8 * gk * gvd)
    lm = 2 * H * V
    base = moe + fa_proj + gdn + lm
    fa_decode = n_full * 4 * nq * dh * ctx_decode
    f_dec = base + fa_decode
    # prefill_len 未给时显式 None (f_pf=base 恒真值, 'or None' 惰性陷阱)
    f_pf = (base + n_full * 4 * nq * dh * (prefill_len / 2)
            if prefill_len else None)
    parts = {'moe': moe, 'attn_proj': fa_proj + gdn, 'lm_head': lm}
    return parts, {'base': base, 'decode': f_dec, 'prefill': f_pf}
