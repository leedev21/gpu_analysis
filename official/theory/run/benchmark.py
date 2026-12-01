from theory.core.loaders import loader
from theory.core.backend.bridge import create_benchmarkobj, run
from theory.core.utils.report_generator import ReportGenerator, format_data
from theory.core.utils.op_exec import op_efficiency

from copy import deepcopy
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def draw(name, data, path):
    plt.figure()
    color=['b','g','r','c','m','y','k','w']
    for i, case in enumerate(data):
        indices = sorted(range(len(data[case]['x_data'])), key=lambda i: data[case]['x_data'][i])
        data[case]['x_data'] = np.array([data[case]['x_data'][i] for i in indices])
        data[case]['y_data'] = np.array([data[case]['y_data'][i] for i in indices])
        plt.plot(data[case]['x_data'], data[case]['y_data'], color=color[i], label=case)
    plt.xlabel('TPS for 1 user')
    plt.ylabel('Throughput')
    plt.title('performance')
    plt.legend()
    if not os.path.exists(path):
        os.makedirs(path)
    plt.savefig(f'{path}/savefig_{name}_perf.png')
    print('save fig to:', f'{path}/savefig_{name}_perf.png')


def run(path, hw_cfg, case_name=None, output_dir='.', enable_draw=None):
    """Run model benchmark and generate op/module/model reports.

    Args:
        path: Model configuration YAML path
        hw_cfg: Hardware config dict, e.g. {'hardware': ['H20SXM'], 'n_device': 1}
        case_name: Case name for output files (default: inferred from path)
        output_dir: Output directory for .log files
        enable_draw: Directory for charts, or None to skip
    """
    model_runtime_obj = loader.load('model_graph', create_benchmarkobj, {'path': path,
                                                                          'hw_cfg': hw_cfg})
    res = run('exec', model_runtime_obj)
    precision_default = 'bf16'
    precision = precision_default
    if case_name is None:
        case_name = os.path.basename(os.path.normpath(path))

    for model in res:
        op_reporter = ReportGenerator(name=f'{case_name}_op')
        for i, v in enumerate(res[model]['op']):
            hardware = v[1]
            raw_data = {'config': {
                    'dtype': precision_default if 'precision' not in v[3] else v[3]['precision'],
                    'hardware': hardware,
                },
            }
            if raw_data['config']['dtype'] != precision_default:
                precision = raw_data['config']['dtype']
            raw_data['name'] = v[0]
            raw_data['shape'] = {'input_shape': v[3]['input_shape']}
            raw_data['duration'] = v[3]['duration']
            shape = deepcopy(v[3]['input_shape'])
            if len(shape) == 4 and shape[0] == v[3]['M']:
                shape.insert(0, 1)

            efficient_data = op_efficiency(hardware, v[0], shape, v[3]['duration'], decoding=False, causal=False)
            if 'flops_fwd_bwd' in efficient_data:
                del efficient_data['flops_fwd_bwd']

            raw_data['efficiency'] = efficient_data
            op_reporter.DataFrame(format_data(raw_data))
        op_reporter.reindex(columns=format_data._columns)
        op_reporter.to_report(f'{output_dir}/{case_name}_op.log', index=False)

        module_reporter = ReportGenerator(name=f'{case_name}_module')
        for i, module_data in enumerate(res[model]['module']):
            module_name, data, hardware, stage = module_data

            field_mapping = {
                'memory': ['weight', 'forward_activation'],
                'performance': ['total_time'],
                'efficiency': ['io', 'flops_2D', 'device_tflops'],
                'shape': ['input_shape'],
                'kwargs': ['num_layers']
            }

            categorized_data = {category: {} for category in field_mapping}

            for key, value in data.items():
                for category, fields in field_mapping.items():
                    if key in fields:
                        categorized_data[category][key] = value

            raw_data = {
                'config': {'precision': precision, 'hardware': hardware, 'stage': stage},
                'name': module_name,
                'efficiency': categorized_data['efficiency']
            }

            for category in ['memory', 'performance', 'shape', 'kwargs']:
                if categorized_data[category]:
                    raw_data[category] = categorized_data[category]

            module_reporter.DataFrame(format_data(raw_data))

        module_reporter.reindex(columns=format_data._columns)
        module_reporter.to_report(f'{output_dir}/{case_name}_module.log', index=False)
        print(f"Module data saved to: {output_dir}/{case_name}_module.log")

        data = {}
        model_reporter = ReportGenerator(name=f'{case_name}_model')
        for i, key in enumerate(res[model]['total']):
            for items in res[model]['total'][key]:
                hardware = items['hardware'].split('_')[0]
                test_id = '_'.join(items['hardware'].split('_')[1:])
                raw_data = {'config': {
                        'precision': precision,
                        'hardware': hardware,
                        'test_id': test_id,
                    },
                }
                if hardware not in data:
                    data[hardware] = {'x_data': [], 'y_data': []}
                if key == 'tpot':
                    data[hardware]['x_data'].append(1/eval(items['Value'].split(' ')[0]))
                if key == 'decoding_tps':
                    data[hardware]['y_data'].append(eval(items['Value'].split(' ')[0]))
                del items['hardware']
                raw_data['compare'] = items
                model_reporter.DataFrame(format_data(raw_data))
        model_reporter.to_report(f'{output_dir}/{case_name}_model.log', index=False)
        if enable_draw:
            draw(f'{case_name}', data, enable_draw)

    return res
