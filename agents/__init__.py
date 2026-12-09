"""Benchmark agents: H0 Fixed Sim, Random/Active Neural Residual, and Mechanism Discovery."""

from agents.mechanism_discovery import DiscoverySummary, MechanismDiscoveryAgent
from agents.neural_residual import (
    DEFAULT_RESIDUAL_CAP,
    ActiveNeuralResidualAgent,
    BaseAgent,
    BoundedResidualMLP,
    FixedSimulatorAgent,
    RandomNeuralResidualAgent,
    ResidualMLP,
    predict_with_bounded_residual,
    train_bounded_residual,
)

__all__ = [
    "DEFAULT_RESIDUAL_CAP",
    "ActiveNeuralResidualAgent",
    "BaseAgent",
    "BoundedResidualMLP",
    "DiscoverySummary",
    "FixedSimulatorAgent",
    "MechanismDiscoveryAgent",
    "RandomNeuralResidualAgent",
    "ResidualMLP",
    "predict_with_bounded_residual",
    "train_bounded_residual",
]
