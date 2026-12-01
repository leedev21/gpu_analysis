from theory.core.loaders import loader
from theory.core import Op
from theory.core.utils.op_exec import run_op, op_efficiency, OpExecutor


def theory_check(op_name, shape_info):
    # print(op_name, shape_info)
    # if 'mm' not in op_name:
    #     continue
    # if 'exp' not in op_name:
    #     continue
    # if 'scaled_dot_product_attention' not in op_name:
    #     continue
    # if 'flash_attn_func' not in op_name:
    #     continue
    # if 'flash_attn_varlen_func' not in op_name:
    #     return
    op_shape = eval(shape_info)
    kwargs = {'upper_bound': False}
    if 'scaled_dot_product_attention' in op_name:
        kwargs['sdpa'] = True
        if len(op_shape) == 4:
            op_shape = op_shape[:-1]
    if op_shape[-1] == 'is_causal':
        op_shape = op_shape[:-1]
        kwargs['causal'] = True
    base = 'H20SXM'
    for bwd in oplog_loader[op_name][shape_info]:
        if bwd == '+grad':
            kwargs['grad'] = True
            kwargs['bwd'] = False
            return
        elif bwd == '+bwd':
            kwargs['grad'] = True
            kwargs['bwd'] = True
        else:
            kwargs['grad'] = False
            kwargs['bwd'] = False
        items = oplog_loader[op_name][shape_info][bwd]
        if base not in items:
            return
        line = [op_name, shape_info, str(bwd)]
        for hw in items:
            if hw == 'H100PCIE':
                return
            duration = items[hw]
            if bwd == 'fwd' and '+grad' in oplog_loader[op_name][shape_info]:
                duration = min(duration, oplog_loader[op_name][shape_info]['+grad'][hw])
            theory_latency = run_op(hw, op_name, op_shape, **kwargs)
            efficient = op_efficiency(hw, op_name, op_shape, duration, **kwargs)
            diff = abs(theory_latency['latency'] - duration) / duration * 100
            # print('---------------------------->', theory_latency)
            print(op_name, shape_info, bwd, hw, duration, theory_latency['latency'], efficient['flops_utilization'], efficient['io_utilization'], f"{round(diff, 2)}%", "Fail" if diff > 10 else "Pass")
            fa_efficient = efficient['flops_utilization']['2D'] + efficient['flops_utilization']['SFU'] if hw == base else efficient['flops_utilization']['2D']
            line = [op_name, str(theory_latency['B']), str(theory_latency['M']), str(theory_latency['K']), str(theory_latency['N']), bwd.replace('+', 'fwd&'), hw, str(duration), str(theory_latency['latency']), str(fa_efficient), str(efficient['io_utilization']), f"{round(diff, 2)}%", "Fail" if diff > 10 else "Pass"]
            print('|'.join(line))
            if base not in items:
                line.extend([hw, str(items[hw])])
            else:
                diff = items[hw] * 100 / items[base]
                line.extend([hw, str(items[hw]), f"{round(diff, 2)}%"])
        # print('|'.join(line))


def read_out(op_name, op_shape, op_info, kwargs, base):
    _shape = 'x'.join([str(k) for k in op_shape[0]])
    if len(op_shape) > 1:
        _shape += ',' + 'x'.join([str(k) for k in op_shape[1]])
    key = f"{op_name}@{_shape}"
    print('---------------------->', key)
    formatted_data = {'duration': []}
    for bwd in op_info:
        print(bwd, op_info)
        if bwd == '+grad':
            kwargs['grad'] = True
            kwargs['bwd'] = False
            continue
        elif bwd == '+bwd':
            kwargs['grad'] = True
            kwargs['bwd'] = True
        else:
            kwargs['grad'] = False
            kwargs['bwd'] = False
        items = op_info[bwd]
        if base not in items:
            continue
        line = [op_name, op_shape, str(bwd)]
        print(line)
        for hw in items:
            print(hw, items[hw])
            if hw == 'A100PCIE':
                continue
            duration = items[hw]
            if bwd == 'fwd' and '+grad' in op_info:
                duration = min(duration, op_info['+grad'][hw])
            theory_latency = run_op(hw, op_name, op_shape, **kwargs)
            efficient = op_efficiency(hw, op_name, op_shape, duration, **kwargs)
            diff = abs(theory_latency['latency'] - duration) / duration * 100
            # print('---------------------------->', theory_latency)
            print(op_name, op_shape, bwd, hw, duration, theory_latency['latency'], efficient['flops_utilization'], efficient['io_utilization'], f"{round(diff, 2)}%", "Fail" if diff > 10 else "Pass")
            if isinstance(efficient['flops_utilization'], dict):
                if '2D' in efficient['flops_utilization']:
                    fa_efficient = efficient['flops_utilization']['2D'] + efficient['flops_utilization']['SFU'] if hw == base else efficient['flops_utilization']['2D']
                else:
                    fa_efficient = efficient['flops_utilization']['SFU']
            else:
                fa_efficient = efficient['flops_utilization']
            # line = [op_name, str(theory_latency['B'] if 'B' in theory_latency else 1), str(theory_latency['M']), str(theory_latency['K']), str(theory_latency['N']), bwd.replace('+', 'fwd&'), hw, str(duration), str(theory_latency['latency']), str(fa_efficient), str(efficient['io_utilization']), f"{round(diff, 2)}%", "Fail" if diff > 10 else "Pass"]
            # print('|'.join(line))
            # if base not in items:
            #     line.extend([hw, str(items[hw])])
            # else:
            #     diff = items[hw] * 100 / items[base]
            #     line.extend([hw, str(items[hw]), f"{round(diff, 2)}%"])
            formatted_data['duration'].append(f"{bwd}:{hw}")
            formatted_data['duration'].append(duration)
        if 'GCU400' in items:
            diff = items['GCU400'] / items[base]
        formatted_data['duration'].append(f"{round(diff, 2)}%")
    return key, formatted_data


def test_graphtrace_loader(
    path: str,
    op_list: list=None,
):
    check_list = []
    with open('../official/theory/tests/test.txt', 'r') as file:
        content = file.readlines()
        for line in content:
            items = line.strip().split('	')
            print(items)
            if len(items) == 3:
                check_case = f"{items[0]}@{items[1]},{items[2]}"
            else:
                check_case = f"{items[0]}@{items[1]}"
            check_list.append(check_case)
            print(check_case)
    print('=============================')
    formatted_data = {}

    oplog_loader = loader.load('oplog', cfg={'path': path,})
    for op_name in oplog_loader:
        for shape_info in oplog_loader[op_name]:
            print(op_name, shape_info)
            if op_list and op_name not in op_list:
                continue

            op_shape = eval(shape_info)
            kwargs = {'upper_bound': False}
            if 'scaled_dot_product_attention' in op_name:
                kwargs['sdpa'] = True
                if len(op_shape) == 4:
                    op_shape = op_shape[:-1]
            if op_shape[-1] == 'is_causal':
                op_shape = op_shape[:-1]
                kwargs['causal'] = True
            base = 'H20SXM'

            import os, json
            from datetime import datetime
            from tqdm import tqdm
            method = 'asymmetric_sigmoid'
            case = '1D'
            output = 'op_calibration_jsons'
            case_list = list(case) if case else ['IO', '2D', '1D', 'Comm', 'FA']

            # Create OpExecutor instance
            executor = OpExecutor()
            # Create output directory if it doesn't exist
            os.makedirs(output, exist_ok=True)

            # Generate standardized filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"calibration_{'_'.join(case_list)}_{timestamp}.json"
            filepath = os.path.join(output, filename)

            # Initialize data collection dictionary
            all_data = {}

            # Process each case
            for c in tqdm(case_list, desc="Running calibration"):
                # Run calibration and collect data
                data = executor.run_op_calibration(method, c, input)
                hw_info = executor.get_hardware_info()
                all_data.update(data)

                # Save specific case operator data
                ops = executor.select_data_group(c)
                ops_path = os.path.join(output, f"{c}_ops.json")
                with open(ops_path, 'w') as f:
                    json.dump(ops, f, indent=4)

                # Save specific case hardware information
                hw_info_path = os.path.join(output, f"{c}_hw_info.json")
                with open(hw_info_path, 'w') as f:
                    json.dump(hw_info, f, indent=4)

            # Get method information and display parameters
            method_info = executor.get_method_list()
            display_name = executor.get_plot_params()

            # Save method information
            with open(os.path.join(output, "method.json"), 'w') as f:
                json.dump(method_info, f, indent=4)

            # Save display name parameters
            with open(os.path.join(output, "display_name.json"), 'w') as f:
                json.dump(display_name, f, indent=4)

            # Save collected calibration data
            print(f"Saving calibration data to {filepath}...")
            with open(filepath, 'w') as f:
                json.dump(all_data, f, indent=4)
            print("Calibration data saved successfully!")
            # check_case, case_info = read_out(op_name, op_shape, oplog_loader[op_name][shape_info], kwargs, base=base)
            # formatted_data[check_case] = case_info

            # line = []
            # for bwd in oplog_loader[op_name][shape_info]:
            #     if bwd == '+grad':
            #         kwargs['grad'] = True
            #         kwargs['bwd'] = False
            #         continue
            #     elif bwd == '+bwd':
            #         kwargs['grad'] = True
            #         kwargs['bwd'] = True
            #     else:
            #         kwargs['grad'] = False
            #         kwargs['bwd'] = False
            #     items = oplog_loader[op_name][shape_info][bwd]
            #     if base not in items:
            #         continue
            #     line = [op_name, shape_info, str(bwd)]
            #     for hw in items:
            #         if hw == 'H100PCIE':
            #             continue
            #         duration = items[hw]
            #         if bwd == 'fwd' and '+grad' in oplog_loader[op_name][shape_info]:
            #             duration = min(duration, oplog_loader[op_name][shape_info]['+grad'][hw])
            #         theory_latency = run_op(hw, op_name, op_shape, **kwargs)
            #         efficient = op_efficiency(hw, op_name, op_shape, duration, **kwargs)
            #         diff = abs(theory_latency['latency'] - duration) / duration * 100
            #         # print('---------------------------->', theory_latency)
            #         print(op_name, shape_info, bwd, hw, duration, theory_latency['latency'], efficient['flops_utilization'], efficient['io_utilization'], f"{round(diff, 2)}%", "Fail" if diff > 10 else "Pass")
            #         fa_efficient = efficient['flops_utilization']['2D'] + efficient['flops_utilization']['SFU'] if hw == base else efficient['flops_utilization']['2D']
            #         line = [op_name, str(theory_latency['B']), str(theory_latency['M']), str(theory_latency['K']), str(theory_latency['N']), bwd.replace('+', 'fwd&'), hw, str(duration), str(theory_latency['latency']), str(fa_efficient), str(efficient['io_utilization']), f"{round(diff, 2)}%", "Fail" if diff > 10 else "Pass"]
            #         print('|'.join(line))
            #         if base not in items:
            #             line.extend([hw, str(items[hw])])
            #         else:
            #             diff = items[hw] * 100 / items[base]
            #             line.extend([hw, str(items[hw]), f"{round(diff, 2)}%"])
                # print('|'.join(line))
    for check_case in check_list:
        if check_case in formatted_data:
            print(check_case, formatted_data[check_case]['duration'])


if __name__ == "__main__":
    test_graphtrace_loader(path='../official/readout/op-list/2026_Q2', op_list=['aten::add'])