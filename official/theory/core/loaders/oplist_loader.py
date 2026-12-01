import os
import json
from theory.core.loaders.bridge import LoaderBase, register_loader
from theory.core.common.op import LaunchOp
from theory.core.utils import collection_path, read_file, Parser


@register_loader('oplist')
class Loader(LoaderBase):

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self.total = 0

    def load(self, backend, cfg):
        path = cfg['path']
        # Auto-detect JSON vs text format
        with open(path, 'r', encoding='utf-8') as f:
            first_char = f.read(1)
        if first_char == '{':
            return self._load_json(path, cfg)
        return self._load_text(path, cfg)

    def _load_text(self, path, cfg):
        data = read_file('', path)
        if data:
            self.total = 0
            for line in data:
                line = line.strip()
                if line.startswith('%'):
                    traced_op = LaunchOp(line, Parser, cfg.get('debug', {}))
                    if traced_op.name not in self.objs:
                        self.objs[traced_op.name] = []
                    self.objs[traced_op.name].append(traced_op)
                    self.total += 1
        return self

    def _load_json(self, path, cfg):
        """Load JSON oplist format (CodeEnv2.5/2.6 traces).

        Each JSON file is ``{ "op_name": [ { "inputs": "(...)", "outputs": "...", ... }, ... ] }``.
        We synthesize the text-format line ``%json% op_name(inputs) -> outputs`` that
        ``LaunchOp.create_by_trace`` expects (it splits on ``%`` then parses ``-> ``).
        """
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.total = 0
        debug = cfg.get('debug', {})
        for op_name in sorted(data.keys()):
            records = data[op_name]
            if not isinstance(records, list):
                records = [records]
            for rec in records:
                if not isinstance(rec, dict):
                    continue
                inputs = rec.get('inputs', '')
                outputs = rec.get('outputs', '')
                # Strip surrounding parens from inputs if present (JSON format may include them)
                if inputs.startswith('(') and inputs.endswith(')'):
                    inputs = inputs[1:-1]
                # Handle empty outputs — use a dummy shape to avoid parse failures
                if not outputs or outputs.strip() == '':
                    outputs = '<1xbf16>'
                # Synthesize text line: %source% op_name(inputs) -> outputs
                line = f'%json% {op_name}({inputs}) -> {outputs}'
                try:
                    traced_op = LaunchOp(line, Parser, debug)
                    if traced_op.name not in self.objs:
                        self.objs[traced_op.name] = []
                    self.objs[traced_op.name].append(traced_op)
                    self.total += 1
                except Exception:
                    pass  # skip unparseable ops
        return self
