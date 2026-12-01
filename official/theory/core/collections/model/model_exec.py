from theory.core.utils import collection_path, each_file, read_yaml_by_omegaconf, Parser
from theory.core.collections.model.bridge import register_manager

from topsmodel_theory.core.common.config import TheoryConfig
from topsmodel_theory.core.common.scheduler import Scheduler
from topsmodel_theory.core.backend.hardware import hw_loader


@register_manager('exec')
class ModelGraphObject(BenchmarkObject):
    def __init__(self, obj_name, cfg=None) -> None:
        super(ModelGraphObject, self).__init__(obj_name, cfg)
        self.runner = None

    def register(self, backend, cfg, graph=None, create_by_conf=False):
        if 'config' in cfg:
            config = TheoryConfig(self.name, cfg['config'])
            # config.print()
            self.runner = Scheduler(self.name, self.cfg, config, hw_loader)
            self.runner.create_schedule(cfg, graph, create_by_conf)
        else:
            self.runner = Scheduler(self.name, self.cfg)
            self.runner.create_schedule(cfg, graph, create_by_conf)

    def __call__(self):
        return self.runner()


@register_function('exec')
def exec(model_graph):
    res = {}
    for model_name, model in model_graph:
        print(model_name)
        res[model_name] = model()
    return res
