import os
from omegaconf import OmegaConf
from theory.core.utils import collection_path
from theory.core.collections.module.bridge import register_manager


@register_manager('graph')
class ModuleGraphObject(object):

    def __init__(self, cfg) -> None:
        self.objs = {}
        self.base_config_path = os.path.join(collection_path(), 'module/conf')

    def load_yaml(self, path, name=None, check=False):
        if name:
            file = os.path.join(path, name + '.yaml')
        else:
            file = path
        if os.path.exists(file):
            config = OmegaConf.load(file)
            config_dict = OmegaConf.to_container(config, resolve=True)
            if check:
                for k, data in config_dict.items():
                    pass
            return config_dict
        print('load yaml failed:', path, name)
        return None

    def load(self, obj_name, path):
        # Support directory loading: if obj_name is a directory, merge all *.yaml files
        dir_path = os.path.join(path, obj_name)
        if os.path.isdir(dir_path):
            g_module = {}
            for f in sorted(os.listdir(dir_path)):
                if f.endswith('.yaml') or f.endswith('.yml'):
                    file_path = os.path.join(dir_path, f)
                    config = OmegaConf.load(file_path)
                    config_dict = OmegaConf.to_container(config, resolve=True)
                    if config_dict:
                        g_module.update(config_dict)
        else:
            g_module = self.load_yaml(path, obj_name)
        self.objs[obj_name] = g_module
        return self.objs[obj_name]

    def __call__(self, key, backend):
        self.load(key, self.base_config_path)
        return self.objs[key]

# GCU 830
# H20 500
