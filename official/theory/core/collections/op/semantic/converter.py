"""Semantic model — op analysis document query.

定位: 算子建模分析文档 (NOT 计算引擎)。
- 计算 (flops/io/latency) 由 basic + trace + performance/*.py 负责
- 本模块提供 semantic/*.yaml 的查询接口, 用于:
  1. 查找 op 的分析文档 (formula, bound, latency estimate)
  2. 查找 op 对应的 basic/trace 配置建议
  3. 查找 op 的精度模型 (ULP, risk_ops)
"""

import os
from typing import Any, Dict, List, Optional

from omegaconf import OmegaConf


def _semantic_dir() -> str:
    return os.path.dirname(__file__)


class SemanticModel:
    """Semantic model query interface.

    Loads semantic/*.yaml as analysis documents (1:1 mapping with basic op:: entries).
    Does NOT compute flops/io — that's handled by basic + trace + performance/*.py.
    """

    def __init__(self):
        self.models: Dict[str, dict] = {}
        self._load()

    def _load(self):
        for f in sorted(os.listdir(_semantic_dir())):
            if not f.endswith(".yaml") or f == "README.md":
                continue
            cfg = OmegaConf.to_container(OmegaConf.load(os.path.join(_semantic_dir(), f)), resolve=True)
            if cfg:
                for op_name, model in cfg.items():
                    self.models[op_name] = model

    def get_model(self, op_name: str) -> Optional[dict]:
        """Get the full analysis document for an op."""
        return self.models.get(op_name)

    def get_precision(self, op_name: str) -> Optional[dict]:
        """Get precision model (ULP, risk_ops) for an op."""
        model = self.get_model(op_name)
        return model.get("precision") if model else None

    def get_bound_analysis(self, op_name: str) -> Optional[dict]:
        """Get bound analysis (compute/io/balanced) for an op."""
        model = self.get_model(op_name)
        return model.get("bound_analysis") if model else None

    def get_latency_estimate(self, op_name: str, hw: str = None) -> Optional[dict]:
        """Get latency estimate for an op, optionally filtered by hardware."""
        model = self.get_model(op_name)
        if not model:
            return None
        est = model.get("latency_estimate", {})
        if hw and "hw_estimates" in est:
            return est["hw_estimates"].get(hw)
        return est

    def get_basic_config(self, op_name: str) -> Optional[dict]:
        """Get suggested basic/*.yaml config for an op."""
        model = self.get_model(op_name)
        return model.get("basic_config") if model else None

    def get_trace_config(self, op_name: str) -> Optional[dict]:
        """Get suggested trace/*.yaml config for an op."""
        model = self.get_model(op_name)
        return model.get("trace_config") if model else None

    def get_formula(self, op_name: str) -> Optional[str]:
        """Get mathematical formula for an op."""
        model = self.get_model(op_name)
        return model.get("formula") if model else None

    def list_ops(self) -> List[str]:
        """List all ops with semantic models."""
        return sorted(self.models.keys())

    def find_by_trace_ref(self, trace_op_name: str) -> Optional[str]:
        """Find semantic op name by trace op reference."""
        for op_name, model in self.models.items():
            refs = model.get("trace_refs", [])
            if trace_op_name in refs:
                return op_name
        return None


# Global singleton
semantic_model = SemanticModel()
