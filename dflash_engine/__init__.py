"""DFlash Engine: Systematic bottleneck elimination for block-diffusion speculative decoding."""

__version__ = "0.1.0"

from .config import (
    DFLASH_QWEN3_4B_SPEC,
    DFLASH_QWEN3_8B_SPEC,
    TABLE1_QWEN3_8B_TARGETS,
    DFlashModelSpec,
)

__all__ = [
    "__version__",
    "DFlashModelSpec",
    "DFLASH_QWEN3_8B_SPEC",
    "DFLASH_QWEN3_4B_SPEC",
    "TABLE1_QWEN3_8B_TARGETS",
]
