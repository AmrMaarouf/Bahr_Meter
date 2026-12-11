"""Backward-compatible re-export shim for Second_Phase/ASR/src/Grounding.py."""

if __package__:
    from .src.Grounding import *  # noqa: F401, F403
    from .src.Grounding import _is_missing, _normalize_diac_cluster  # noqa: F401
else:
    from src.Grounding import *  # noqa: F401, F403
    from src.Grounding import _is_missing, _normalize_diac_cluster  # noqa: F401
