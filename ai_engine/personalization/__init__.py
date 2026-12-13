"""
Digital Therapeutic Twin / Adaptive Intervention Engine.

Modular personalization layer that sits *beside* the existing RAG pipeline.
It never replaces retrieval, ChromaDB, LangChain, or the configured provider. If anything
in this package fails, callers should fall back to vanilla MindMate.
"""

from .engine import AdaptiveInterventionEngine, StrategyDecision
from .strategies import STRATEGY_IDS, STRATEGIES
from .perception import DeterministicPerception, PerceptionObservation
from .planner import CounterfactualPlanner
from .twin_backend import TwinBackend
from .twin_core import AugmentedKalmanFilter, DigitalTherapeuticTwinCore

__all__ = [
    "AdaptiveInterventionEngine",
    "StrategyDecision",
    "STRATEGIES",
    "STRATEGY_IDS",
    "AugmentedKalmanFilter",
    "CounterfactualPlanner",
    "DeterministicPerception",
    "DigitalTherapeuticTwinCore",
    "PerceptionObservation",
    "TwinBackend",
]
