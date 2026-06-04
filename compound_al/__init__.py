"""
Compound Active Learning (UA-OST)
One command = one cold-start or one AL iteration (manual lab loop).
"""

__version__ = "1.0.0"

from compound_al.config import Config
from compound_al.active_learning import ActiveLearningController
from compound_al.cold_start import ColdStart
from compound_al.state import ALState
from compound_al.merge import merge_validated_iteration

__all__ = [
    "Config",
    "ActiveLearningController",
    "ColdStart",
    "ALState",
    "merge_validated_iteration",
]
