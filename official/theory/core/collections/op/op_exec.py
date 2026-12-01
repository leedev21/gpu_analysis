import os
from theory.core.utils import collection_path, each_file, read_yaml_by_omegaconf, Parser
from theory.core.collections.op.bridge import register_manager
from theory.core.collections.op.performance import op_object


@register_manager('exec')
class OpManager(object):
    def __init__(self, config=None):
        self.objs = {}
        self.print_log = False
        self.load(os.path.join(collection_path(), 'op/conf/trace'))

    def load(self, path, sep='\t'):
        for basic_file in each_file(path, '.yaml'):
            op_config = read_yaml_by_omegaconf(basic_file)
            for op in op_config:
                self.objs[op] = op_config[op]

    def __call__(self, op_manager, op, backend=None, mapping_model='only_shape', debug={}):
        op_name = op.name

