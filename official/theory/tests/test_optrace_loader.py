import pytest
from theory.core.loaders import loader
from theory.core import Op


# @pytest.mark.parametrize("path", ["readout/trace/mode/deepseek_v3_training.trace"])
@pytest.mark.parametrize("path", ["readout/trace/model/qwen3_8B_torchtitan_bf16_liger_kernel.trace"])
def test_graphtrace_loader(
    path: str,
):
    graphtrace_loader = loader.load('graphtrace', cfg={'path': path,})