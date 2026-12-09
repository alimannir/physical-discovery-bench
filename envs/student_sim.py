"""Bare-bones uniform Student Simulator (H0) + pluggable atomic & composite modules (H1-H3, H1+H2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize

from envs.hidden_reality import (
    HiddenPhysicsParams,
    ObjectSpec,
    PokeAction,
    Trajectory,
    simulate_poke,
)

HypothesisName = Literal[
    "H0_rigid",
    "H1_off_center_mass",
    "H2_uneven_friction",
    "H3_internal_pendulum",
]

HypothesisSpec = HypothesisName | tuple[HypothesisName, ...]

ALL_HYPOTHESES: tuple[HypothesisName, ...] = (
    "H0_rigid",
    "H1_off_center_mass",
    "H2_uneven_friction",
    "H3_internal_pendulum",
)

ATOMIC_MECHANISMS: tuple[HypothesisName, ...] = (
    "H1_off_center_mass",
    "H2_uneven_friction",
    "H3_internal_pendulum",
)

PAIRWISE_COMPOSITIONS: tuple[tuple[HypothesisName, HypothesisName], ...] = (
    ("H1_off_center_mass", "H2_uneven_friction"),
    ("H1_off_center_mass", "H3_internal_pendulum"),
    ("H2_uneven_friction", "H3_internal_pendulum"),
)

# Weights on [x, y, z, tilt_rad, vx, vy, vz, contact_force] for balanced multi-modal RMSE
STATE_WEIGHTS = np.array([6.0, 6.0, 6.0, 2.0, 1.0, 1.0, 1.0, 0.08], dtype=np.float64)


def normalize_hypothesis(hyp: HypothesisSpec) -> tuple[HypothesisName, ...]:
    """Normalize a single or composite hypothesis into a canonical tuple of atomic names."""
    if isinstance(hyp, str):
        return (hyp,)
    filtered = tuple(h for h in hyp if h != "H0_rigid")
    return filtered if filtered else ("H0_rigid",)


def format_hypothesis(hyp: HypothesisSpec) -> str:
    """Format a single or composite hypothesis as a readable string (e.g. 'H1 + H2')."""
    return " + ".join(normalize_hypothesis(hyp))


def trajectory_rmse(pred: Trajectory, target: Trajectory) -> float:
    """Compute weighted trajectory RMSE across position, tilt, velocity, and contact force."""
    diff = (pred.state_matrix() - target.state_matrix()) * STATE_WEIGHTS
    return float(np.sqrt(np.mean(diff * diff)))


@dataclass(frozen=True)
class FitResult:
    """Result of fitting a single or composite physical mechanism module to observed pokes."""

    hypothesis: tuple[HypothesisName, ...]
    params: np.ndarray
    num_params: int
    train_rmse: float
    bic: float


class StudentSim:
    """Student MuJoCo simulator starting at uniform H0 with pluggable atomic & composite modules."""

    @staticmethod
    def _atomic_num_params(hypothesis: HypothesisName) -> int:
        return {
            "H0_rigid": 0,
            "H1_off_center_mass": 2,
            "H2_uneven_friction": 4,
            "H3_internal_pendulum": 2,
        }[hypothesis]

    @staticmethod
    def _atomic_bounds(spec: ObjectSpec, hypothesis: HypothesisName) -> list[tuple[float, float]]:
        hx, hy, _ = spec.half_extents
        if hypothesis == "H0_rigid":
            return []
        if hypothesis == "H1_off_center_mass":
            return [(-0.72 * hx, 0.72 * hx), (-0.72 * hy, 0.72 * hy)]
        if hypothesis == "H2_uneven_friction":
            return [(-0.35, 0.35), (-0.25, 0.25), (0.04, 0.16), (0.20, 1.20)]
        if hypothesis == "H3_internal_pendulum":
            return [(0.05, 0.65), (0.008, 0.25)]
        raise ValueError(f"Unknown hypothesis: {hypothesis}")

    @classmethod
    def num_params(cls, hypothesis: HypothesisSpec) -> int:
        return sum(cls._atomic_num_params(h) for h in normalize_hypothesis(hypothesis))

    @classmethod
    def bounds_for(cls, spec: ObjectSpec, hypothesis: HypothesisSpec) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for h in normalize_hypothesis(hypothesis):
            out.extend(cls._atomic_bounds(spec, h))
        return out

    @classmethod
    def default_params(cls, hypothesis: HypothesisSpec) -> np.ndarray:
        """Canonical non-zero prior parameters used for diagnostic disagreement probing."""
        parts: list[np.ndarray] = []
        for h in normalize_hypothesis(hypothesis):
            if h == "H0_rigid":
                continue
            elif h == "H1_off_center_mass":
                parts.append(np.array([0.025, 0.025], dtype=np.float64))
            elif h == "H2_uneven_friction":
                parts.append(np.array([0.16, 0.0, 0.09, 0.78], dtype=np.float64))
            elif h == "H3_internal_pendulum":
                parts.append(np.array([0.45, 0.03], dtype=np.float64))
            else:
                raise ValueError(f"Unknown hypothesis: {h}")
        return np.concatenate(parts) if parts else np.array([], dtype=np.float64)

    @classmethod
    def params_to_hidden(
        cls,
        spec: ObjectSpec,
        hypothesis: HypothesisSpec,
        params: np.ndarray,
    ) -> HiddenPhysicsParams:
        """Map a single or composite parameter vector into a merged ``HiddenPhysicsParams``."""
        hx, hy, _ = spec.half_extents
        com_offset = (0.0, 0.0, 0.0)
        use_patch = False
        px, py, hw, mu_p = 0.0, 0.0, 0.08, spec.base_friction
        use_pend = False
        ratio, damping = 0.0, 0.04

        offset = 0
        for h in normalize_hypothesis(hypothesis):
            k = cls._atomic_num_params(h)
            seg = params[offset : offset + k]
            offset += k

            if h == "H0_rigid":
                continue
            elif h == "H1_off_center_mass":
                cx = float(np.clip(seg[0], -0.72 * hx, 0.72 * hx))
                cy = float(np.clip(seg[1], -0.72 * hy, 0.72 * hy))
                com_offset = (cx, cy, 0.0)
            elif h == "H2_uneven_friction":
                use_patch = True
                px = float(np.clip(seg[0], -0.35, 0.35))
                py = float(np.clip(seg[1], -0.25, 0.25))
                hw = float(np.clip(seg[2], 0.04, 0.16))
                mu_p = float(np.clip(seg[3], 0.20, 1.20))
            elif h == "H3_internal_pendulum":
                use_pend = True
                ratio = float(np.clip(seg[0], 0.05, 0.65))
                damping = float(np.clip(seg[1], 0.008, 0.25))
            else:
                raise ValueError(f"Unknown hypothesis: {h}")

        return HiddenPhysicsParams(
            com_offset=com_offset,
            use_friction_patch=use_patch,
            patch_center_x=px,
            patch_center_y=py,
            patch_half_x=hw,
            patch_half_y=0.18,
            patch_friction=mu_p,
            use_internal_pendulum=use_pend,
            internal_mass_ratio=ratio,
            internal_damping=damping,
        )

    def simulate(
        self,
        spec: ObjectSpec,
        action: PokeAction,
        hypothesis: HypothesisSpec = "H0_rigid",
        params: np.ndarray | None = None,
    ) -> Trajectory:
        """Simulate one poke under the selected single or composite hypothesis."""
        p = np.array([], dtype=np.float64) if params is None else params
        hidden = self.params_to_hidden(spec, hypothesis, p)
        return simulate_poke(spec, hidden, action)

    def evaluate(
        self,
        spec: ObjectSpec,
        actions: list[PokeAction],
        targets: list[Trajectory],
        hypothesis: HypothesisSpec = "H0_rigid",
        params: np.ndarray | None = None,
    ) -> float:
        """Return mean weighted trajectory RMSE across a batch of pokes."""
        if not actions:
            return 0.0
        errs = [
            trajectory_rmse(self.simulate(spec, a, hypothesis, params), y)
            for a, y in zip(actions, targets, strict=True)
        ]
        return float(np.mean(errs))

    def fit_mechanism(
        self,
        spec: ObjectSpec,
        hypothesis: HypothesisSpec,
        actions: list[PokeAction],
        targets: list[Trajectory],
        *,
        maxfev: int = 65,
    ) -> FitResult:
        """Fit a single physical mechanism via off-truth coarse grid + multi-start Nelder-Mead."""
        hyp_tuple = normalize_hypothesis(hypothesis)
        if len(hyp_tuple) == 2:
            return self.fit_composite_mechanism(
                spec, (hyp_tuple[0], hyp_tuple[1]), actions, targets, maxfev=maxfev
            )

        h = hyp_tuple[0]
        k = self.num_params(hyp_tuple)
        n_obs = max(1, len(actions) * targets[0].t.shape[0])

        if h == "H0_rigid":
            rmse = self.evaluate(spec, actions, targets, "H0_rigid")
            bic = float(n_obs * np.log(max(rmse * rmse, 1e-12)))
            return FitResult(("H0_rigid",), np.array([], dtype=np.float64), 0, rmse, bic)

        def _loss(x: np.ndarray) -> float:
            return self.evaluate(spec, actions, targets, hyp_tuple, x)

        # Off-truth coarse grid (no grid point coincides with ground truth)
        hx, hy, _ = spec.half_extents
        candidates: list[np.ndarray] = []
        if h == "H1_off_center_mass":
            for cx in (-0.52 * hx, -0.18 * hx, 0.18 * hx, 0.52 * hx):
                for cy in (-0.52 * hy, -0.18 * hy, 0.18 * hy, 0.52 * hy):
                    candidates.append(np.array([cx, cy], dtype=np.float64))
            n_starts = 2
        elif h == "H2_uneven_friction":
            for px in (-0.24, -0.09, 0.09, 0.24):
                for mu_p in (0.58, 0.88):
                    candidates.append(np.array([px, 0.0, 0.08, mu_p], dtype=np.float64))
            n_starts = 2
        else:  # H3_internal_pendulum
            for ratio in (0.18, 0.34, 0.52, 0.62):
                for damp in (0.014, 0.036, 0.072):
                    candidates.append(np.array([ratio, damp], dtype=np.float64))
            n_starts = 3

        bounds = self.bounds_for(spec, hyp_tuple)
        scored = sorted(((float(_loss(c)), c) for c in candidates), key=lambda p: p[0])

        opt_x = scored[0][1]
        opt_rmse = scored[0][0]
        per_start_fev = max(55, maxfev)
        for _, start_x in scored[:n_starts]:
            res = minimize(
                _loss,
                start_x,
                method="Nelder-Mead",
                bounds=bounds,
                options={"maxfev": per_start_fev, "xatol": 1e-3, "fatol": 1e-3},
            )
            if float(res.fun) < opt_rmse:
                opt_rmse = float(res.fun)
                opt_x = np.asarray(res.x, dtype=np.float64)

        bic = float(n_obs * np.log(max(opt_rmse * opt_rmse, 1e-12)) + k * np.log(n_obs))
        return FitResult(hyp_tuple, opt_x, k, opt_rmse, bic)

    def fit_composite_mechanism(
        self,
        spec: ObjectSpec,
        pair: tuple[HypothesisName, HypothesisName],
        actions: list[PokeAction],
        targets: list[Trajectory],
        *,
        init_p1: np.ndarray | None = None,
        init_p2: np.ndarray | None = None,
        maxfev: int = 90,
    ) -> FitResult:
        """Jointly fit a pairwise composition (H1 + H2) warm-started from atomic fits."""
        h1, h2 = pair
        hyp_tuple = (h1, h2)
        k = self.num_params(hyp_tuple)
        n_obs = max(1, len(actions) * targets[0].t.shape[0])

        p1 = init_p1 if init_p1 is not None else self.fit_mechanism(spec, h1, actions, targets, maxfev=45).params
        p2 = init_p2 if init_p2 is not None else self.fit_mechanism(spec, h2, actions, targets, maxfev=45).params
        x0 = np.concatenate([p1, p2]).astype(np.float64)
        bounds = self.bounds_for(spec, hyp_tuple)

        def _loss(x: np.ndarray) -> float:
            return self.evaluate(spec, actions, targets, hyp_tuple, x)

        res = minimize(
            _loss,
            x0,
            method="Nelder-Mead",
            bounds=bounds,
            options={"maxfev": maxfev, "xatol": 2e-3, "fatol": 2e-3},
        )
        opt_x = np.asarray(res.x, dtype=np.float64)
        opt_rmse = float(res.fun)
        bic = float(n_obs * np.log(max(opt_rmse * opt_rmse, 1e-12)) + k * np.log(n_obs))
        return FitResult(hyp_tuple, opt_x, k, opt_rmse, bic)
