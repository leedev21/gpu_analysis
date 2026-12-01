import os
import json
import torch
from theory.core.loaders.bridge import LoaderBase, register_loader
from theory.core.utils.parameter_mapper import map_config_dict
from theory.core.common.config import TheoryConfig
from theory.core import Model


@register_loader('run_config')
class Loader(LoaderBase):

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self.total = 0

    def load(self, backend, cfg):
        self.total = 0
        config_dict = self.load_yaml(cfg.get('path'), check=False)
        config_dict = map_config_dict(config_dict)
        if isinstance(config_dict['module'], dict):
            if isinstance(config_dict['config']['model'], dict):
                model_name = config_dict['config']['model']['name']
            elif isinstance(config_dict['config']['model'], str):
                model_name = config_dict['config']['model']
            else:
                print('not support this config.model:', config_dict['config']['model'])
                exit()
        model_obj = Model(model_name, backend='basic')
        config = TheoryConfig(model_name, config_dict, cfg, model_obj)
        print('&'*100)
        config.print()
        print('&'*100)
        self.objs[model_name] = config
        self.objs['this'] = config
        return self.objs[model_name]