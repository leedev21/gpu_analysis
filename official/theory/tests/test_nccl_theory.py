import pytest
from theory.core.loaders import loader
from theory.core import Op
from theory.core.utils.op_exec import run_op, op_efficiency


@pytest.mark.parametrize("case", [
                                  'c10d::allreduce_(tensors:list{<4096x1xf32>{1, 1}}, process_group:ProcessGroup:distributed, reduce_op:ReduceOp:distributed, sparse_indices:None:, async_op:False:bool) -> list{<4096x1xf32>{1, 1}}, Work:distributed',
                                  'c10d::allgather_(output_tensors:list{list{<108xu8>{1}, <108xu8>{1}+108, <108xu8>{1}+216, <108xu8>{1}+324, <108xu8>{1}+432, <108xu8>{1}+540, <108xu8>{1}+648, <108xu8>{1}+756}}, input_tensors:list{<108xu8>{1}}, process_group:ProcessGroup:distributed, async_op:False:bool) -> list{list{<108xu8>{1}, <108xu8>{1}+108, <108xu8>{1}+216, <108xu8>{1}+324, <108xu8>{1}+432, <108xu8>{1}+540, <108xu8>{1}+648, <108xu8>{1}+756}}, Work:distributed',
                                  'c10d::reduce_scatter_tensor_coalesced_(outputs:list{<333529984xbf16>{1}+1000589952}, inputs:list{<2668239872xbf16>{1}}, process_group:ProcessGroup:distributed, reduce_op:ReduceOp:distributed, async_op:False:bool) -> Work:distributed',
                                  'c10d::allgather_into_tensor_coalesced_(outputs:list{<2668239872xbf16>{1}}, inputs:list{<333529984xbf16>{1}+1000589952}, process_group:ProcessGroup:distributed) -> Work:distributed',
                                  'c10d::_allgather_base_(output_tensor:<192xf32>{1}, input_tensor:<24xf32>{1}+72, process_group:ProcessGroup:distributed, async_op:False:bool) -> <192xf32>{1}, Work:distributed',
                                  'c10d::barrier(tensor:<1xu8>{1}, process_group:ProcessGroup:distributed, device_ids:list{}, async_op:False:bool) -> Work:distributed',
                                  'c10d::broadcast_(tensors:list{<1x4096xf32>{4096, 1}}, process_group:ProcessGroup:distributed, root_rank:0:int, root_tensor:0:int, async_op:False:bool) -> list{<1x4096xf32>{4096, 1}}, Work:distributed',
                                  'c10d::_reduce_scatter_base_(output_tensor:<8x7168xbf16>{7168, 1}, input_tensor:<8x7168xbf16>{7168, 1}, process_group:ProcessGroup:distributed, reduce_op:ReduceOp:distributed, asyncOp:False, timeout:-1) -> <8x7168xbf16>{7168, 1}, Work:distributed',
                                  'c10d::allgather_(output_tensors:list{list{<1xi64>{1}, <1xi64>{1}+1, <1xi64>{1}+2, <1xi64>{1}+3, <1xi64>{1}+4, <1xi64>{1}+5, <1xi64>{1}+6, <1xi64>{1}+7}}, input_tensors:list{<1xi64>{1}}, process_group:ProcessGroup:distributed, async_op:False:bool) -> list{list{<1xi64>{1}, <1xi64>{1}+1, <1xi64>{1}+2, <1xi64>{1}+3, <1xi64>{1}+4, <1xi64>{1}+5, <1xi64>{1}+6, <1xi64>{1}+7}}, Work:distributed',
                                  'c10d::alltoall_base_(output:<32781x4096xbf16>{4096, 1}, input:<32768x4096xbf16>{4096, 1}, process_group:ProcessGroup:distributed, output_split_sizes:list{16369:int, 16412:int}, input_split_sizes:list{16356:int, 16412:int}, async_op:False:bool) -> Work:distributed',
                                  ])
def test_trace_op(
    case: str,
):
    traced_op = LaunchOp(case, Parser)
    optrace_obj = Op(traced_op, backend='trace')
    print(optrace_obj)