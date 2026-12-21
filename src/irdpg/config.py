from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(path: str) -> Dict[str, Any]:
    """Load YAML configuration."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with config_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, dict):
        raise ValueError("配置文件根节点必须是字典")
    return data


def resolve_device(requested: str) -> str:
    """Resolve auto/cuda/cpu without assuming CUDA is available."""
    if requested == "auto":
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    if requested == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("配置要求 CUDA，但当前 PyTorch 未检测到可用 CUDA")
    return requested
