"""Scientific experiment tracking for autonomous Scan-to-IFC runs.

This package observes the reconstruction environment; it never decides how a
component is reconstructed. Ablation configurations only remove capabilities
(tools, feedback, persistent memory, guidance text) and are recorded explicitly.
Ground truth never enters this package: independent evaluation lives in
``scanbim.evaluation`` and is executed outside the agent's run.
"""
from .config import PRESETS, load_config, normalize_config  # noqa: F401
from .tracker import active_tracker, tracker_for  # noqa: F401
