"""
Second_Phase.Layla
------------------
Arabic poetry diacritization, arudi phonetic transcription, and 1/0 prosodic
scansion package.

Exports are resolved lazily via PEP 562 `__getattr__` so importing the package
performs zero eager file I/O, avoids loading PyTorch/datasets unnecessarily,
and prevents `runpy` warnings when executing submodules with `python -m`.
"""

import importlib
from typing import Any

_SUBMODULES = {
    "config",
    "rules",
    "data",
    "ml",
    "train",
    "arudi",
    "sequence",
    "evaluation",
    "pipeline",
}

_SYMBOL_MODULES = {
    "ProsodyPipeline": "pipeline",
    "ShatrResult": "pipeline",
    "apply_orthographic_rules": "rules",
    "to_arudi": "arudi",
    "to_sequence": "sequence",
    "shatr_to_sequence": "sequence",
}

__all__ = [
    "config",
    "rules",
    "data",
    "ml",
    "train",
    "arudi",
    "sequence",
    "evaluation",
    "pipeline",
    "ProsodyPipeline",
    "ShatrResult",
    "apply_orthographic_rules",
    "to_arudi",
    "to_sequence",
    "shatr_to_sequence",
]


def __getattr__(name: str) -> Any:
    """Resolve package submodules and exported symbols lazily on attribute access."""
    if name in _SUBMODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    if name in _SYMBOL_MODULES:
        module = importlib.import_module(f"{__name__}.{_SYMBOL_MODULES[name]}")
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include lazily exported symbols in `dir(Second_Phase.Layla)`."""
    return sorted(set(globals()) | set(__all__))
