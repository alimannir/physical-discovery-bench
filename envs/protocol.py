"""Plug-and-play Simulator Protocol for domain-agnostic physical discovery (MuJoCo, 1-RC Battery, etc.)."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class PhysicsSimulatorProtocol(Protocol):
    """Domain-agnostic interface implemented by StudentSim (MuJoCo) and future domain sims (e.g. 1-RC ECM)."""

    def simulate(
        self,
        spec: Any,
        action: Any,
        hypothesis: Any = ...,
        params: np.ndarray | None = None,
    ) -> Any:
        """Simulate one diagnostic action under a single or composite physical hypothesis."""
        ...

    def evaluate(
        self,
        spec: Any,
        actions: list[Any],
        targets: list[Any],
        hypothesis: Any = ...,
        params: np.ndarray | None = None,
    ) -> float:
        """Compute mean trajectory RMSE across a batch of actions and target observations."""
        ...

    def fit_mechanism(
        self,
        spec: Any,
        hypothesis: Any,
        actions: list[Any],
        targets: list[Any],
        *,
        maxfev: int = 60,
    ) -> Any:
        """Fit a single candidate physical mechanism to observed trajectories."""
        ...

    def fit_composite_mechanism(
        self,
        spec: Any,
        pair: tuple[Any, Any],
        actions: list[Any],
        targets: list[Any],
        *,
        init_p1: np.ndarray | None = None,
        init_p2: np.ndarray | None = None,
        maxfev: int = 80,
    ) -> Any:
        """Jointly fit a pairwise composition (H1 + H2) of physical mechanisms."""
        ...

    @staticmethod
    def num_params(hypothesis: Any) -> int:
        """Return parameter count for a single or composite hypothesis."""
        ...

    @staticmethod
    def default_params(hypothesis: Any) -> np.ndarray:
        """Return canonical non-zero prior parameters for diagnostic probing."""
        ...
