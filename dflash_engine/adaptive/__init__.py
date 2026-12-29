"""Training-free adaptive block sizing & draft-KV retention controllers (DFlash §5.5.4)."""

from .controller import (
    AdaptiveBlockController,
    DraftKVRetentionController,
    EntropyRooflineController,
    EwmaAcceptanceController,
    FixedBlockController,
)
from .cost_model import HARDWARE_PROFILES, HardwareRoofline, RooflineCostModel
from .simulator import SimulationResult, run_adaptive_policy_sweep

__all__ = [
    "AdaptiveBlockController",
    "DraftKVRetentionController",
    "EntropyRooflineController",
    "EwmaAcceptanceController",
    "FixedBlockController",
    "HARDWARE_PROFILES",
    "HardwareRoofline",
    "RooflineCostModel",
    "SimulationResult",
    "run_adaptive_policy_sweep",
]
