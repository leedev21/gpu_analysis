import os
from tqdm import tqdm
from theory.core.loaders.bridge import LoaderBase, register_loader
from theory.core.utils import each_file, read_file, read_json


def normalize_input_shape(shape):
    if shape == 'N/A':
        return shape
    # If already in double brackets format, return as is
    if isinstance(shape, list) and len(shape) > 0 and isinstance(shape[0], list):
        return shape
    # If it's a single-level list, wrap it in another list
    if isinstance(shape, list):
        return [shape]
    # If it's something else, wrap it in double lists
    return [[shape]]


def extract_custom_fields(schema):
    """
    Extract custom fields from schema by excluding standard parameters
    and fields containing specific keywords.
    Args:
        schema (list): List of field names from the schema

    Returns:
        dict: Dictionary mapping field indices to field names for custom fields
    """
    # Combined exclusion criteria
    excluded_terms = [
        # Standard dimension parameters
        'B', 'M', 'N', 'K','MQKV', 'NHK','NHQ', '_causal_mask',
        # Performance and operation keywords
        'flops', 'io', 'efficiency', 'latency', 'duration',
        'shape', 'op_type', 'params', 'activation', 'utilization', 'precision',
        'input_shape', 'dtype'
    ]
    custom_fields = {}
    # print("Processing schema:", schema)
    for idx, field in enumerate(schema):
        field_lower = field
        # Check if field should be excluded
        should_exclude = False
        for term in excluded_terms:
            if term  in field_lower:
                should_exclude = True
                # print(f"Excluding field '{field}' because it contains '{term}'")
                break
        if not should_exclude:
            custom_fields[idx] = field
            # print(f"Including field '{field}' as custom field")
    # print("Final custom fields:", custom_fields)
    return custom_fields


@register_loader('oplog')
class Loader(LoaderBase):

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self.total = 0

    def load(self, backend, cfg):
        for log_file, log_path in tqdm(list(each_file(cfg['path'], '.log', True)), desc="Processing log files", unit="file"):
            if 'theory' in log_file:
                continue
            special_nameplace = ""
            if '[small]_' in log_file:
                special_nameplace = '[small]_'
            elif '[long]_' in log_file:
                special_nameplace = '[long]_'
            items = log_file.strip().replace('.log', '').split('_')
            hw = items[0]
            op_name = '_'.join(items[1:-2])
            op_name = op_name.replace('[small]_', '').replace('[long]_', '')
            op_name = op_name.replace('__', '::').replace('-', '::')
            if 'bwd' in op_name:
                op_name = op_name.replace('+bwd', '')
                bwd = '+bwd'
            elif 'grad' in op_name:
                op_name = op_name.replace('+grad', '')
                bwd = '+grad'
            else:
                bwd = 'fwd'
            print(hw, op_name)
            data = read_file('', log_path)
            schema = []
            # if op_name not in op_fliter:
            #     continue
            for line in data:
                line = line.strip().split('|')
                if len(line) == 1:
                    continue
                line = line[1:-1]
                if not schema:
                    schema = list(map(lambda x: x.strip(), line))
                    custom_fields = extract_custom_fields(schema)
                    print(list(schema))
                else:
                    items = list(map(lambda x: x[1].strip() if schema[x[0]] in ['dtype', 'precision', 'attn_mask_distributions'] or any(k in x[1] for k in['%', '...', 'N/A', 'Val', 'int32']) or x[1].strip() == '' else eval(x[1].strip()), enumerate(line)))
                    # print(list(items))
                    if 'input_shape' in schema:
                        input_shape = normalize_input_shape(items[schema.index('input_shape')])
                    else:
                        input_shape = []
                        for k in schema:
                            if '_tensor' in k:
                                _tensor = normalize_input_shape(items[schema.index(k)])
                                print(_tensor)
                                if _tensor not in ['N/A'] and 'Val' not in _tensor[0]:
                                    input_shape.append(_tensor[0])
                    duration_all = [items[schema.index('duration_min(us)')],  items[schema.index('duration_mean(us)')], items[schema.index('duration_max(us)')]]
                    duration = items[schema.index('duration_min(us)')]
                    dtype = items[schema.index('dtype')]
                    is_causal = items[schema.index('is_causal')] if 'is_causal' in schema else items[schema.index('causal')] if 'causal' in schema else False
                    print(hw, op_name, input_shape, duration, dtype, is_causal, duration)
                    if dtype == 'bf16':
                        if op_name not in self.objs:
                            self.objs[op_name] = {}
                        if is_causal:
                            input_shape.append('is_causal')
                        op_shape = str(input_shape)
                        if op_shape not in self.objs[op_name]:
                            self.objs[op_name][op_shape] = {}
                        if bwd not in self.objs[op_name][op_shape]:
                            self.objs[op_name][op_shape][bwd] = {}
                        if hw not in self.objs[op_name][op_shape][bwd]:
                            self.objs[op_name][op_shape][bwd][hw] = duration
                        else:
                            print('Err:', op_name, op_shape, bwd, hw, self.objs[op_name][op_shape][bwd][hw], str(duration))
        return self
