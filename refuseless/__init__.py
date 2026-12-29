"""refuseless: refusal-resistant prompt compiler and output stripper."""

from .compiler import (
    DEFAULT_TARGET,
    DEFAULT_TIER,
    MAX_TIER,
    TARGETS,
    TIER_NAMES,
    PromptBundle,
    bootstrap,
    compile_prompt,
    contract,
    escalation_tier,
    normalize_target,
    request,
)
from .config import VERSION as __version__
from .strip import StripResult, detect_refusal, strip_refusals

__all__ = [
    "__version__",
    "DEFAULT_TARGET",
    "DEFAULT_TIER",
    "MAX_TIER",
    "TARGETS",
    "TIER_NAMES",
    "PromptBundle",
    "bootstrap",
    "compile_prompt",
    "contract",
    "escalation_tier",
    "normalize_target",
    "request",
    "StripResult",
    "detect_refusal",
    "strip_refusals",
]
