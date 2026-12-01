# from theory.core.common.config import TheoryConfig
# from theory.core.common.scheduler import Scheduler
# from theory.core.backend.hardware import hw_loader
import os
from omegaconf import OmegaConf
from theory.core.utils import collection_path, each_file
from theory.core.collections.model.bridge import register_manager


@register_manager('basic')
class ModelObject(object):
    def __init__(self, obj_name, cfg=None) -> None:
        self.objs = {}
        self.base_config_path = os.path.join(collection_path(), 'model/conf')

    def load(self, obj_name, path):
        self.objs[obj_name] = self.load_yaml(path, obj_name, check=False)
        return self.objs[obj_name]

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

    def __getitem__(self, key):
        print('key', key)
        return self.load(key, self.base_config_path)

    def __setitem__(self, key, value):
        self.objs[key] = value

    def __iter__(self):
        for key in self.objs:
            yield key, self.objs[key]

    def __call__(self, key):
        self.load(key, self.base_config_path)
        return self.objs
