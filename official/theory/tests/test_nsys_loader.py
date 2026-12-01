import pytest
from theory.core.loaders import loader
from theory.core.backend import backend


# @pytest.mark.parametrize("model, path", ["DeepSeek_V3", "readout/profiling/gpu/timeline_H20SXMML_DEEPSEEK_V3_no_graph_nsys-shape.nsys-rep"])
# @pytest.mark.parametrize("model, path", [("Qwen3_8B", "readout/profiling/gpu/timeline_H20TT_train_qwen3_8B-4kbf16_is_causal_nsys-shape.nsys-rep"),])
@pytest.mark.parametrize("detection", [{},])
# @pytest.mark.parametrize("detection", [{
#         'Dataloader&Emb': {'FWD': [61604, 61648], 'BWD': [67370, 67417]},
#         'Attention': {'FWD': [61648, 61683], 'BWD': [63459, 63529]},
#         # 'MLP': {'FWD': [61683, 61695], 'BWD': [63425, 63459]},
#         'MLP': {'FWD': [61683, 61695], 'BWD': [63529, 63569]},
#         'Post': {'FWD': [63340, 63347], 'BWD': [63394, 63425]},
#         'Loss': {'FWD': [63347, 63376], 'BWD': [63376, 63394]},
#         'Optim': {'Step': [67417, 67452]},
#     },])
# @pytest.mark.parametrize("model, path", [("DeepSeek_V3", "readout/profiling/gpu/DeepSeek-V3/timeline_H20-96_1x8_Megatron_dev_DeepSeek-V3_pretrain_E8_4KMB1GB16_BF16L2E64HFCGDo_nsys_nsys.nsys-rep"),])
# @pytest.mark.parametrize("detection", [{
#         'Dataloader&Emb': {'FWD': [7982, 8010], 'BWD': [6932, 6963]},
#         'Attention': {'FWD': [6477, 6506], 'BWD': [6875, 6932]},
#         'MLP': {'FWD': [6506, 6516], 'BWD': [6843, 6875]},
#         'Router': {'FWD': [6516, 6558], 'BWD': [6755, 6772]},
#         'MOE': {'FWD': [6558, 6587], 'BWD': [6669, 6750]},
#         'Dispatch&Combine': {'FWD': [6548, 6558], 'BWD': [6587, 6591]},
#         'Post': {'FWD': [6591, 6598], 'BWD': [6649, 6662]},
#         'Loss': {'FWD': [6598, 6605], 'BWD': [6605, 6649]},
#         'Optim': {'Step': [6963, 7982]},
#     },])

# @pytest.mark.parametrize("model, path", [("Qwen3-235B", "readout/profiling/gpu/Qwen3-235B/timeline_H20-96_1x8_Megatron_dev_Qwen3-235B_pretrain_E8_4KMB1GB16_BF16L2E32HFGDo_nsys.nsys-rep"),])
# @pytest.mark.parametrize("detection", [{
#         'Dataloader&Emb': {'FWD': [0, 34], 'BWD': [563, 579]},
#         'Attention': {'FWD': [34, 63], 'BWD': [380, 419]},
#         'Router': {'FWD': [63, 83], 'BWD': [334, 380]},
#         'Dispatch&Combine': {'FWD': [83, 93], 'BWD': [114, 123]},
#         'MOE': {'FWD': [93, 114], 'BWD': [278, 329]},
#         'Post': {'FWD': [208, 213], 'BWD': [264, 271]},
#         'Loss': {'FWD': [213, 245], 'BWD': [245, 264]},
#         'Optim': {'Step': [1159, 1689]},
#     },])

@pytest.mark.parametrize("model, path", [("Qwen3-235B", "readout/profiling/gpu/Qwen3-235B/timeline_H20-96_1x8_Megatron_dev_Qwen3-235B_pretrain_E8_4KMB1GB16_BF16L2E32FGDo_nsys-shape.nsys-rep"),])

def test_nsys_loader(
    model: str,
    path: str,
    detection: dict,
):
    print(model, path, detection)
    profile_backend = backend.get('profile', 'nsys')
    nsys_loader = loader.load('nsys', profile_backend, cfg={'path': path, 'modules': detection, 'model': model})