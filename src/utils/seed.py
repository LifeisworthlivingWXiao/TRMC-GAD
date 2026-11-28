"""Deterministic seeding and RNG state capture/restore utilities for TRMC-GAD."""
from __future__ import annotations

import hashlib
import os
import random
from typing import Any, Dict

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - sandbox without torch
    torch = None  # type: ignore[assignment]


def set_global_seed(seed: int, deterministic_torch: bool = True) -> None:
    """Set Python, NumPy, and (if installed) PyTorch RNG seeds."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def derive_seed(base_seed: int, *tags: Any) -> int:
    """Deterministically derive a 32-bit unsigned seed from base_seed and tags."""
    payload = "|".join([str(base_seed)] + [str(t) for t in tags]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


def get_rng_state() -> Dict[str, Any]:
    """Capture full RNG state for exact checkpoint resume."""
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }
    if torch is not None:
        state["torch_cpu"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: Dict[str, Any]) -> None:
    """Restore full RNG state from a checkpoint."""
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if torch is not None:
        if "torch_cpu" in state:
            torch.set_rng_state(state["torch_cpu"])
        if "torch_cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["torch_cuda"])
