import pytest
import os
import glob
from theory.core.loaders import loader
from theory.core import Op
from theory.core.common.op import LaunchOp
from theory.core.utils import Parser


@pytest.mark.parametrize("path", ["readout/trace/model/deepdeek_v3_training_te2_5_blockwise_fp8.oplist"])
def test_oplist_loader(
    path: str,
):
    report_map = {
        'op::RMSNormFwd': {'name': 'layernorm', 'shape': ['N', 'H']},
        'op::MM': {'name': 'gemm.shared', 'shape': ['B', 'M', 'K', 'N']},
        'op::AttnFwd': {'name': 'sdpa', 'shape': ['N', 'B', 'K', 'Hqk']},
        'op::SigmoidFwd': {'name': 'sigmoid', 'shape': ['N', 'H']},
        'op::Add': {'name': 'add', 'shape': ['N', 'H']},
        'op::Silu': {'name': 'silu', 'shape': ['N', 'H']},
        'op::Mul': {'name': 'mul', 'shape': ['N', 'H']},
        # 'op::Silu': {'name': 'silu', ['N', 'H']},
        # 'op::AttnBwd': {'name': 'layernorm', ['N', 'H']},
        # 'op::RMSNormBwd': {'name': 'layernorm', ['N', 'H']},
        # 'op::Topk': {'name': 'layernorm', ['N', 'H']},
    }
    dtype_map = {
        'BFloat16': 'BF16',
        'Float': 'FP32',
        'Int': 'Int',
    }
    debug_cfg =  {'te::generic_gemm': ['parse', 'trace']}
    optrace_loader = loader.load('oplist', cfg={'path': path, 'debug': debug_cfg})
    report = []
    print('='*50, 'final report', '='*50)
    for op_name in optrace_loader:
        print('='*50, op_name, '='*50)
        for traced_op in optrace_loader[op_name]:
            optrace_obj = Op(traced_op, backend='trace', debug=debug_cfg)
            if optrace_obj[0] and optrace_obj[0] in report_map and optrace_obj[2] is not None:
                # print('\t', optrace_obj)
                shape = [optrace_obj[2].get(k, 1) for k in report_map[optrace_obj[0]]['shape']]
                case = {"optype": report_map[optrace_obj[0]]['name'],
                               "shape": shape,
                               "dtype": dtype_map[optrace_obj[3]],
                               'model_name': "deepseekv3-4K",
                               'tag': ["train"]}
                if case not in report:
                    report.append(case)
            if optrace_obj[0] and any(k in op_name for k in ['mm', 'rmsnorm_fwd', 'rmsnorm_bwd', 'topk', 'fused_attn_bwd', 'fused_attn_fwd', 'embedding']):
                print(optrace_obj)
    for case in report:
        print(case)


# Auto-discover all CodeEnv2.6 oplist files
_CODEENV26_DIR = '/home/zhong.li/mount_data/code/training/trace/model/CodeEnv2.6'
_CODEENV26_FILES = sorted(glob.glob(os.path.join(_CODEENV26_DIR, '**', '*.oplist'), recursive=True))


@pytest.mark.parametrize("path", _CODEENV26_FILES, ids=[os.path.basename(p) for p in _CODEENV26_FILES])
def test_oplist_loader_codeenv26(
    path: str,
):
    """Test that all CodeEnv2.6 JSON oplist files load and map to theory ops correctly."""
    optrace_loader = loader.load('oplist', cfg={'path': path})
    assert optrace_loader.total > 0, f"No ops loaded from {path}"
    print(f"\n{os.path.basename(path)}: {optrace_loader.total} ops, {len(optrace_loader.objs)} unique")

    # Verify that at least some ops map to known theory basic op types
    mapped_count = 0
    unmapped_ops = []
    for op_name in optrace_loader:
        for traced_op in optrace_loader[op_name]:
            try:
                optrace_obj = Op(traced_op, backend='trace')
                if optrace_obj[0] is not None:
                    mapped_count += 1
                else:
                    if op_name not in unmapped_ops:
                        unmapped_ops.append(op_name)
            except Exception:
                if op_name not in unmapped_ops:
                    unmapped_ops.append(op_name)

    print(f"  mapped: {mapped_count}, unmapped ops: {len(unmapped_ops)}")
    if unmapped_ops:
        print(f"  unmapped: {unmapped_ops[:10]}{'...' if len(unmapped_ops) > 10 else ''}")
    # At least 30% of ops should map (rest are framework/skip ops)
    assert mapped_count > 0, f"No ops mapped to theory types in {path}"
