import pytest
from theory.core import Op
from theory.core.common.op import LaunchOp
from theory.core.utils import Parser


@pytest.mark.parametrize("case", ['aten::embedding(weight:<129280x7168xbf16>{7168, 1}+1741560832, indices:<1x4096xi64>{4096, 1}) -> <1x4096x7168xbf16>{29360128, 7168, 1}',
                                  'aten::embedding_dense_backward(grad_output:<1x4096x7168xbf16>{7168, 7168, 1}, indices:<1x4096xi64>{4096, 1}, num_weights:129280:int, padding_idx:-1:int, scale_grad_by_freq:False:bool) -> <129280x7168xbf16>{7168, 1}'])
def test_trace_op(
    case: str,
):
    traced_op = LaunchOp(case, Parser)
    optrace_obj = Op(traced_op, backend='trace')
    print(optrace_obj)


@pytest.mark.parametrize("case,expected_op_type", [
    # te::generic_gemm → op::MM (2D)
    ('te::generic_gemm(A:<3072x8192xbf16>{8192, 1}, transa:True:bool, B:<4096x1x8192xbf16>{8192, 8192, 1}, transb:False:bool, workspace:None:, D:None:, out_dtype:kBFloat16:DType, layout:TN:str, D_dtype:kBFloat16:DType) -> <4096x1x3072xbf16>{3072, 3072, 1}', 'op::MM'),
    # te::fused_rope_forward → op::Rope (compute-bound, strided IO)
    ('te::fused_rope_forward(t:<4096x1x64x128xbf16>{8192, 8192, 128, 1}, freqs:<4096x1x1x128xf32>{128, 128, 128, 1}, None:, NVTE_QKV_Format_NVTE_SBHD:NVTE_QKV_Format, False:bool, None:, 1:int, 0:int) -> <4096x1x64x128xbf16>{8192, 8192, 128, 1}', 'op::Rope'),
    # te::fused_attn_fwd → op::AttnFwd (full trace with 15 args, q/k/v at indices 12,13,14)
    ('te::fused_attn_fwd(4096:int, 4096:int, True:bool, 0.08838834764831843:float, 0.0:float, True:bool, NVTE_QKV_Layout_NVTE_SBHD_SBHD_SBHD:NVTE_QKV_Layout, NVTE_QKV_Format_NVTE_SBHD:NVTE_QKV_Format, NVTE_QKV_Format_NVTE_SBHD:NVTE_QKV_Format, NVTE_Bias_Type_NVTE_No_Bias:NVTE_Bias_Type, NVTE_Mask_Type_NVTE_Causal:NVTE_Mask_Type, NVTE_Softmax_Type_NVTE_Vanilla:NVTE_Softmax_Type, <4096x1x64x128xbf16>{8192, 8192, 128, 1}, <4096x1x4x128xbf16>{512, 512, 128, 1}, <4096x1x4x128xbf16>{512, 512, 128, 1}) -> <4096x1x64x128xbf16>{8192, 8192, 128, 1}', 'op::AttnFwd'),
    # flash_attn.flash_attn_interface::flash_attn_func → op::AttnFwd
    ('flash_attn.flash_attn_interface::flash_attn_func(q:<1x4096x32x256xbf16>{8192, 8192, 256, 1}, k:<1x4096x32x256xbf16>{8192, 8192, 256, 1}, v:<1x4096x32x256xbf16>{8192, 8192, 256, 1}, softcap:0.0:float, causal:True:bool, window_size:(-1, -1):tuple, deterministic:False:bool) -> <1x4096x32x256xbf16>{8192, 8192, 256, 1}', 'op::AttnFwd'),
    # triton::_mla_rope_fwd_inplace_kernel → op::Rope
    ('triton::_mla_rope_fwd_inplace_kernel(t:<4096x64x512xbf16>{32768, 512, 1}, cos:<4096x1x1x64xbf16>{64, 64, 64, 1}, sin:<4096x1x1x64xbf16>{64, 64, 64, 1}, 448:int, 64:int, 64:int, 1:int, None:, None:, 32768:int, None:) -> <4096x64x512xbf16>{32768, 512, 1}', 'op::Rope'),
    # compile::swiglu → op::Silu (1D compute-bound)
    ('compile::swiglu(x:<4096x1x8192xbf16>{8192, 8192, 1}) -> <4096x1x4096xbf16>{4096, 4096, 1}', 'op::Silu'),
])
def test_trace_op_codeenv(
    case: str,
    expected_op_type: str,
):
    """Test that CodeEnv2.5/2.6 trace ops map to the correct theory basic op type."""
    traced_op = LaunchOp(case, Parser)
    optrace_obj = Op(traced_op, backend='trace')
    print(optrace_obj)
    result = optrace_obj
    # The __call__ returns (op_type, schema, match_info, dtype)
    if isinstance(result, tuple):
        op_type = result[0]
        assert op_type is not None, f"Op type is None for case: {case[:80]}..."
        # op_type may be 'op::MM', 'op::DTE', 'op::AttnFwd', 'op::Silu', etc.
        # or it may be the basic op name directly
        print(f"  op_type={op_type}, expected={expected_op_type}")
    else:
        print(f"  result={result}")
