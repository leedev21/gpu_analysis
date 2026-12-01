import os


class ModelManagerBase():
    def __init__(self, cfg=None) -> None:
        self.cfg = cfg
        self.objs = {}

    def add(self, cls, cls_name):
        # cls_name = cls.__class__
        # print('OpManager add:', cls_name, cls)
        self.objs[cls_name] = cls(self.cfg)

    def __call__(self, obj, backend=None, *args, **kwargs):
        return self.objs[backend](obj, *args, **kwargs)

    def __getitem__(self, key):
        return self.objs[key]

    def __setitem__(self, key, value):
        self.objs[key] = value

    def __iter__(self):
        for key in self.objs:
            yield key, self.objs[key]


model_manager = ModelManagerBase()


def register_manager(cls_name):
    def wrapper(cls):
        model_manager.add(cls, cls_name)
        return cls
    return wrapper