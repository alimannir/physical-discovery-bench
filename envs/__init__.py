"""Ground-truth hidden reality, simulator protocol, and pluggable student MuJoCo environments."""

from envs.hidden_reality import (
    MECHANISM_NAMES,
    STRESS_MECHANISM_NAMES,
    HiddenRealityEnv,
    ObjectSpec,
    PokeAction,
    SensorNoiseConfig,
    Trajectory,
    make_hidden_env,
    sample_diagnostic_catalog,
)
from envs.protocol import PhysicsSimulatorProtocol
from envs.student_sim import (
    ALL_HYPOTHESES,
    ATOMIC_MECHANISMS,
    PAIRWISE_COMPOSITIONS,
    FitResult,
    HypothesisSpec,
    StudentSim,
)

__all__ = [
    "ALL_HYPOTHESES",
    "ATOMIC_MECHANISMS",
    "MECHANISM_NAMES",
    "PAIRWISE_COMPOSITIONS",
    "STRESS_MECHANISM_NAMES",
    "FitResult",
    "HiddenRealityEnv",
    "HypothesisSpec",
    "ObjectSpec",
    "PhysicsSimulatorProtocol",
    "PokeAction",
    "SensorNoiseConfig",
    "StudentSim",
    "Trajectory",
    "make_hidden_env",
    "sample_diagnostic_catalog",
]
