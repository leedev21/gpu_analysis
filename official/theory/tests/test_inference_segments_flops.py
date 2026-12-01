"""W2 tests: segments vocab (yaml SoT) + segment_totals join 链 + 多 rank 窗
分拣 + inference FLOPs 等式 (审计锚) + device.yaml peak 源。
全部合成数据或仓内配置, 零外部 trace 依赖。
"""
import gzip
import json
import os

import pytest

from theory.core.loaders.profiler.chrome_trace_loader import ChromeTraceLoader
from theory.core.loaders.profiler.inference_flops import (derive_flops,
                                                          peak_tflops)
from theory.core.loaders.profiler.segments import (SegmentVocab,
                                                    collect_rank_windows,
                                                    segment_totals)

QWEN36_CFG = {"hidden_size": 2048, "padded_vocab_size": 248320,
              "num_hidden_layers": 40, "num_experts": 256,
              "num_experts_per_tok": 8, "moe_intermediate_size": 512,
              "shared_expert_intermediate_size": 512,
              "num_attention_heads": 16, "num_key_value_heads": 2,
              "head_dim": 256, "linear_num_key_heads": 16,
              "linear_key_head_dim": 128, "linear_num_value_heads": 32,
              "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
              "full_attention_interval": 4}


def _events():
    return [
        {"ph": "X", "cat": "cpu_op", "name": "vllm::moe_forward_shared",
         "ts": 1, "dur": 50, "args": {"External id": 11}},
        {"ph": "X", "cat": "cpu_op", "name": "aten::mm",
         "ts": 100, "dur": 20, "args": {"External id": 12}},
        {"ph": "X", "cat": "cpu_op", "name": "vllm::qwen_gdn_attention_core",
         "ts": 200, "dur": 30, "args": {"External id": 13}},
        {"ph": "X", "cat": "cpu_op", "name": "vllm::moe_forward_shared",
         "ts": 500, "dur": 10, "args": {"External id": 20}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel",
         "ts": 501, "dur": 1, "args": {"correlation": 99, "External id": 20}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel",
         "ts": 2, "dur": 1, "args": {"correlation": 11, "External id": 11}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel",
         "ts": 101, "dur": 1, "args": {"correlation": 12, "External id": 12}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel",
         "ts": 201, "dur": 1, "args": {"correlation": 13, "External id": 13}},
        {"ph": "X", "cat": "kernel", "name": "fused_moe_kernel",
         "ts": 2, "dur": 40, "args": {"correlation": 11}},
        {"ph": "X", "cat": "kernel",
         "name": "void cutlass::gemm_grouped_sm90_x",
         "ts": 3, "dur": 10, "args": {"correlation": 11}},
        {"ph": "X", "cat": "kernel", "name": "nvjet_sm90_gemm",
         "ts": 101, "dur": 18, "args": {"correlation": 12}},
        {"ph": "X", "cat": "kernel",
         "name": "void cutlass::device_kernel<flash...gemm_like>",
         "ts": 201, "dur": 25, "args": {"correlation": 13}},
        {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce",
         "ts": 300, "dur": 5, "args": {}},
        {"ph": "X", "cat": "kernel",
         "name": "execute_context_0(0)_generation_1024",
         "ts": 400, "dur": 999, "args": {}},
        # bridge case: 名字无信息的 kernel 经 cuda_runtime 桥归 moe op
        {"ph": "X", "cat": "kernel", "name": "triton_poi_fused_x",
         "ts": 502, "dur": 7, "args": {"correlation": 99}},
    ]


def _write(tmp_path, events, name):
    p = tmp_path / name
    with gzip.open(p, "wt") as f:
        json.dump({"traceEvents": events}, f)
    return str(p)


def test_vocab_sot_load_and_match():
    vocab = SegmentVocab.load()               # profile_mapping.yaml SoT
    assert vocab.segment_of("vllm::moe_forward_shared",
                            "triton_poi_fused_x") == "moe"
    assert vocab.segment_of("vllm::qwen_gdn_attention_core",
                             "cutlass::gemm_like_kernel") == "attn"
    assert vocab.segment_of("", "ncclDevKernel_AllReduce") == "comm"
    assert vocab.segment_of("", "rmsnorm_liger_x") == "norm_rope"
    assert vocab.segment_of("", "something_unknown") == "other"
    # 桶序防线: GDN/FA kernel 名含 gemm, 必须先归 attn 不落 dense
    assert vocab.segment_of("", "fused_recurrent_gemm_like") == "attn"
    assert vocab.segment_of("aten::mm", "nvjet_sm90_gemm") == "dense_gemm"
    # [82 nsys 采集补齐] GDN conv + KV cache 写归 attn (nsys other 桶缺口)
    assert vocab.segment_of("", "_causal_conv1d_fwd_kernel") == "attn"
    assert vocab.segment_of("", "vllm::reshape_and_cache_flash_kernel") == "attn"


def test_segment_totals_join_chain(tmp_path):
    ctl = ChromeTraceLoader()
    seg, nk = ctl.get_segment_durations(_write(tmp_path, _events(), "t.json.gz"))
    assert seg["moe"] == 57.0          # 40+10 direct + 7 bridge
    assert seg["attn"] == 25.0         # GDN prefill via custom-op 边界
    assert seg["dense_gemm"] == 18.0   # aten::mm join
    assert seg["comm"] == 5.0          # name fallback (无 eid/corr)
    assert nk == 6                     # umbrella excluded
    assert "execute_context" not in str(seg)
    seg2, _ = segment_totals(_events())
    assert seg2["moe"] == 57.0


def test_collect_rank_windows(tmp_path):
    for win in (1, 2):
        for rank in (0, 1):
            _write(tmp_path, _events(), f"pf_rank{rank}.{win}.pt.trace.json.gz")
    wins = collect_rank_windows(str(tmp_path))
    assert [w for w, _ in wins] == ["win0", "win1"]
    assert len(wins[0][1]) == 2        # 2 ranks per window
    single = _write(tmp_path, _events(), "solo.json.gz")
    assert collect_rank_windows(single) == [("win0", [single])]


def test_derive_flops_audited():
    parts, f = derive_flops(QWEN36_CFG, 2048, 2048)
    assert f["base"] / 1e9 == pytest.approx(5.339, abs=0.005)
    assert f["decode"] / 1e9 == pytest.approx(5.674, abs=0.005)
    assert f["prefill"] / 1e9 == pytest.approx(5.506, abs=0.005)
    assert parts["lm_head"] / 1e9 == pytest.approx(1.017, abs=0.005)
    # 恒等式: base = 分项和; decode−base = full-attn KV 读项; prefill = 半分
    assert f["base"] == pytest.approx(parts["moe"] + parts["attn_proj"]
                                      + parts["lm_head"])
    assert f["decode"] - f["base"] == pytest.approx(
        10 * 4 * 16 * 256 * 2048)
    assert f["prefill"] == pytest.approx(
        f["base"] + (f["decode"] - f["base"]) / 2)
    _p, f2 = derive_flops(QWEN36_CFG, 32)
    assert f2["prefill"] is None
    assert f2["decode"] == pytest.approx(f2["base"] + 10 * 4 * 16 * 256 * 32)


def test_peak_tflops_from_device_yaml():
    assert peak_tflops("H20") == 148.0
    assert peak_tflops("H20-96G") == 148.0
    assert peak_tflops("GCU400") == 346.0
    assert peak_tflops("UNKNOWN_DEV") is None
    assert peak_tflops("UNKNOWN_DEV", {"_peak_tflops": 99}) == 99.0
    assert peak_tflops("GCU", {"_peak_tflops": 123}) == 123.0  # 注入优先
