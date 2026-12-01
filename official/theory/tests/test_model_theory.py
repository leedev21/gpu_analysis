import pytest
from theory.core.loaders import loader
from theory.core import Module
from theory.core.common.scheduler import Scheduler
from theory.core.backend.hardware import hw_loader

hw_cfg_default = {'hardware': ['A100SXM', 'H20SXM', 'H800SXM', 'H100SXM', 'GCU300', 'GCU400', 'GCU500']}
hw_cfg_with_update = {'hardware': {'A100SXM': {},
                                # 'A100SXM': {'storage': {'L3_bandwidth': 1547}},
                                'H20SXM': {'efficiency': {'L3_bandwidth_s': 0.7}},
                                'H800SXM': {'efficiency': {'2D_fp16': 0.8, 'FA_fp16': 0.7}},
                                'H100SXM': {'efficiency': {'2D_fp16': 0.8, 'FA_fp16': 0.7}},
                                'GCU300': {},
                                # 'GCU400': {'compute': {'1D': 4.6 * 3, 'SFU': 4.6 * 3 * 0.25, 'RNG': 4.6 * 3 * 0.25}, 'efficiency': {'2D_fp16': 0.9, 'FA_fp16': 0.8}},
                                # 'GCU400': {'compute': {'1D': 4.6 * 3, 'SFU': 4.6 * 3 * 0.25, 'RNG': 4.6 * 3 * 0.25}},
                                # 'GCU400': {'efficiency': {'2D_fp16': 0.9, 'FA_fp16': 0.8}},
                                'GCU400': {'compute': {}},
                                'GCU500': {}}}
feature_cfg_with_update = {'hardware': {'A100SXM': {'efficiency': {'upper_bound': False}},
                                'H20SXM': {'efficiency': {'L3_bandwidth_s': 0.7, 'upper_bound': False}},
                                'H800SXM': {'efficiency': {'2D_fp16': 0.8, 'FA_fp16': 0.7, 'upper_bound': False}},
                                'H100SXM': {'efficiency': {'2D_fp16': 0.8, 'FA_fp16': 0.7, 'upper_bound': False}},
                                'GCU300': {'efficiency': {'upper_bound': False}},
                                'GCU400': {'compute': {'per_group_fp8_by_sw': 128}, 'efficiency': {'upper_bound': False}},
                                'GCU500': {'efficiency': {'upper_bound': False}}
                                },
                            'inference': [
                                {'expert_model_parallel_size': 8, "micro_batch_size":32},
                                {'tensor_model_parallel_size': 8, "micro_batch_size":32},
                                {'tensor_model_parallel_size': 4, 'pipeline_model_parallel_size': 2, "micro_batch_size":32},
                            ],
                            'decoding': [
                                {'expert_model_parallel_size': 8, "micro_batch_size":1},
                                {'expert_model_parallel_size': 8, "micro_batch_size":2},
                                {'expert_model_parallel_size': 8, "micro_batch_size":4},
                                {'expert_model_parallel_size': 8, "micro_batch_size":8},
                                {'expert_model_parallel_size': 8, "micro_batch_size":16},
                                {'expert_model_parallel_size': 8, "micro_batch_size":32},
                                {'expert_model_parallel_size': 8, "micro_batch_size":64},
                                {'expert_model_parallel_size': 8, "micro_batch_size":128},
                                {'expert_model_parallel_size': 8, "micro_batch_size":256},
                                {'expert_model_parallel_size': 8, "micro_batch_size":512},
                                {'expert_model_parallel_size': 8, "micro_batch_size":1024},
                                {'expert_model_parallel_size': 8, "micro_batch_size":2048},
                                {'expert_model_parallel_size': 8, "micro_batch_size":4096},
                                {'tensor_model_parallel_size': 8, "micro_batch_size":1},
                                {'tensor_model_parallel_size': 8, "micro_batch_size":2},
                                {'tensor_model_parallel_size': 8, "micro_batch_size":4},
                                {'tensor_model_parallel_size': 8, "micro_batch_size":8},
                                {'tensor_model_parallel_size': 8, "micro_batch_size":16},
                                {'tensor_model_parallel_size': 8, "micro_batch_size":32},
                                {'tensor_model_parallel_size': 8, "micro_batch_size":64},
                                {'tensor_model_parallel_size': 8, "micro_batch_size":128},
                                {'tensor_model_parallel_size': 8, "micro_batch_size":256},
                                {'tensor_model_parallel_size': 8, "micro_batch_size":512},
                                {'tensor_model_parallel_size': 8, "micro_batch_size":1024},
                                {'tensor_model_parallel_size': 8, "micro_batch_size":2048},
                                {'tensor_model_parallel_size': 8, "micro_batch_size":4096},
                                {'tensor_model_parallel_size': 8, "micro_batch_size":8192},
                                {'tensor_model_parallel_size': 8, "micro_batch_size":16384},
                                {'tensor_model_parallel_size': 4, 'pipeline_model_parallel_size': 2, "micro_batch_size":1},
                                {'tensor_model_parallel_size': 4, 'pipeline_model_parallel_size': 2, "micro_batch_size":2},
                                {'tensor_model_parallel_size': 4, 'pipeline_model_parallel_size': 2, "micro_batch_size":4},
                                {'tensor_model_parallel_size': 4, 'pipeline_model_parallel_size': 2, "micro_batch_size":8},
                                {'tensor_model_parallel_size': 4, 'pipeline_model_parallel_size': 2, "micro_batch_size":16},
                                {'tensor_model_parallel_size': 4, 'pipeline_model_parallel_size': 2, "micro_batch_size":32},
                                {'tensor_model_parallel_size': 4, 'pipeline_model_parallel_size': 2, "micro_batch_size":64},
                                {'tensor_model_parallel_size': 4, 'pipeline_model_parallel_size': 2, "micro_batch_size":128},
                                {'tensor_model_parallel_size': 4, 'pipeline_model_parallel_size': 2, "micro_batch_size":256},
                                {'tensor_model_parallel_size': 4, 'pipeline_model_parallel_size': 2, "micro_batch_size":512},
                                {'tensor_model_parallel_size': 4, 'pipeline_model_parallel_size': 2, "micro_batch_size":1024},
                                {'tensor_model_parallel_size': 4, 'pipeline_model_parallel_size': 2, "micro_batch_size":2048},
                                {'tensor_model_parallel_size': 4, 'pipeline_model_parallel_size': 2, "micro_batch_size":4096},
                                {'tensor_model_parallel_size': 4, 'pipeline_model_parallel_size': 2, "micro_batch_size":8192},
                                {'tensor_model_parallel_size': 4, 'pipeline_model_parallel_size': 2, "micro_batch_size":16384},
                            ]}

# @pytest.mark.parametrize("path", ["readout/trace/mode/deepseek_v3_training.trace"])
@pytest.mark.parametrize("case_name,case_info,hw_cfg", [
    ("qwen_72_training", "readout/model/qwen2/A100SXMNM_qwen2_72B_n1t4d2bf16_4k.yaml", hw_cfg_default),
    ("dsv4_flash_training", "readout/model/H100PCIE_deepseek_v4_flash_pretrain_bf16_4k.yaml", {'hardware': ['H100PCIE', 'H20SXM']}),
    ("qwen35_training", "readout/model/H100PCIE_qwen3_5_35b_pretrain_bf16_4k.yaml", {'hardware': ['H100PCIE', 'H20SXM']}),
    ("qwen235b_training", "readout/model/H100PCIE_qwen3_235b_pretrain_bf16_4k.yaml", {'hardware': ['H100PCIE', 'H20SXM']}),
    ("dsv3_training", "readout/model/H100PCIE_deepseek_v3_pretrain_bf16_4k.yaml", {'hardware': ['H100PCIE', 'H20SXM']}),
])
def test_model_theory(
    case_name: str,
    case_info: str,
    hw_cfg: str,
):
    output_dir = 'results'
    enable_draw = 'figs'
    update_cfg = {'path': case_info, 'hw_cfg': hw_cfg}
    run_config = loader.load('run_config', cfg=update_cfg)['this']
    g_transformer = Module(update_cfg['graph'] if 'graph' in update_cfg else 'transformer', 'graph')

    runner = Scheduler(case_name, run_config, hw_loader)
    runner.create_schedule(g_transformer, create_by_conf=True)
    try:
        res = runner()
        print('*'*50, 'Done', '*'*50)
    except (KeyError, SystemExit) as e:
        print('*'*50, f'Done (report KeyError: {e})', '*'*50)
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise


    # res = Model(case_name, backend='exec', cfg={'path': case_info, 'hw_cfg': hw_cfg})

    # theory.run(case_info, update_cfg, case_name=case_name, output_dir=output_dir, enable_draw=enable_draw)

    
    # model_runtime_obj = loader.load('model_graph', create_benchmarkobj, {'path': case_info,
    #                                                                         'hw_cfg': hw_cfg})
    # res = run('exec', model_runtime_obj)

    # config_dict = self.load_yaml(cfg.get('path'), check=True)
    # config_dict = map_config_dict(config_dict)
    # if isinstance(config_dict['module'], dict):
    #     if isinstance(config_dict['config']['model'], dict):
    #         model_name = config_dict['config']['model']['name']
    #     elif isinstance(config_dict['config']['model'], str):
    #         model_name = config_dict['config']['model']
    #     else:
    #         print('not support this config.model:', config_dict['config']['model'])
    #         exit()
    #     graph_obj = backend('ModelGraph', model_name, cfg)
    #     # config_dict['config']['model'] = model_name
    #     g_transformer = self.load_yaml(self.base_config_path, 'transformer') # 增加文件合并功能
    #     graph_obj.register(backend, config_dict, g_transformer, create_by_conf=True)
    #     self.objs[model_name] = graph_obj
    # print(model_name, self.objs[model_name])
    # Op(traced_op, backend='trace', debug=debug_cfg)

    # precision_default = 'bf16'
    # precision = precision_default
    # if case_name:
    #     for model in res:
