"""Generic Advisor Mode: prescribes the highest-disambiguation physical test across competing hypotheses.

Domain-agnostic: works with any simulator conforming to ``PhysicsSimulatorProtocol``
(MuJoCo rigid-body mechanics, 1-RC EV Battery ECM, thermal rigs, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from envs.protocol import PhysicsSimulatorProtocol


@dataclass(frozen=True)
class CandidateHypothesis:
    """A fitted candidate physical theory competing in Advisor Mode."""

    name: str
    hypothesis: Any
    params: np.ndarray
    bic: float | None = None


@dataclass(frozen=True)
class TestProtocol:
    """A safe, human-executable candidate diagnostic test protocol."""

    name: str
    description: str
    control_inputs: Any
    cost_or_duration: float = 1.0
    spec: Any = None


@dataclass(frozen=True)
class ProtocolScore:
    """Audit record for a single candidate test protocol."""

    protocol_name: str
    raw_divergence: float
    cost_or_duration: float
    disambiguation_score: float
    t_peak: float
    peak_channel_idx: int


@dataclass(frozen=True)
class AdvisorPrescription:
    """Actionable surgical test prescription + concrete falsification threshold rule."""

    recommended_protocol_name: str
    instruction: str
    competing_hypotheses: dict[str, dict[str, float]]
    t_peak: float
    decision_channel: str
    decision_unit: str
    decision_threshold: float
    low_hypothesis: str
    high_hypothesis: str
    falsification_rule: str
    disambiguation_score: float
    all_protocol_scores: list[ProtocolScore]

    def evaluate_observation(self, obs_value_at_t_peak: float) -> str:
        """Apply the falsification threshold to a real/held-out measurement at ``t_peak``."""
        if obs_value_at_t_peak < self.decision_threshold:
            return self.low_hypothesis
        return self.high_hypothesis


def select_competing_hypotheses(
    candidates: list[CandidateHypothesis],
    *,
    bic_tie_margin: float = 20.0,
    max_k: int = 3,
) -> list[CandidateHypothesis]:
    """Select top-K competing hypotheses whose held-out BIC is within ``bic_tie_margin`` of best."""
    if len(candidates) <= 2:
        return list(candidates)
    if all(c.bic is not None for c in candidates):
        ranked = sorted(candidates, key=lambda c: float(c.bic or 0.0))
        best_bic = float(ranked[0].bic or 0.0)
        tied = [c for c in ranked if float(c.bic or 0.0) <= best_bic + bic_tie_margin]
        if len(tied) >= 2:
            return tied[:max_k]
        return ranked[:2]
    return list(candidates[:max_k])


def _extract_time_and_state(rollout: Any) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(time_vector, state_matrix_2d)`` from any simulator rollout object."""
    if hasattr(rollout, "state_matrix"):
        mat = np.asarray(rollout.state_matrix(), dtype=np.float64)
    else:
        mat = np.asarray(rollout, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[:, None]

    if hasattr(rollout, "time_s"):
        t = np.asarray(rollout.time_s, dtype=np.float64)
    elif hasattr(rollout, "t"):
        t = np.asarray(rollout.t, dtype=np.float64)
    else:
        t = np.arange(mat.shape[0], dtype=np.float64)
    return t, mat


def prescribe_surgical_test(
    sim: PhysicsSimulatorProtocol,
    candidates: list[CandidateHypothesis],
    protocols: list[TestProtocol],
    *,
    observable_scales: np.ndarray | list[float] | None = None,
    observable_names: list[str] | None = None,
    observable_units: list[str] | None = None,
    cost_weight: float = 0.05,
    bic_tie_margin: float | None = None,
) -> AdvisorPrescription:
    """Select the single test protocol that maximizes weighted pairwise hypothesis divergence.

    Works with any simulator implementing ``PhysicsSimulatorProtocol``. Applies a mild penalty
    for test cost/duration so shorter, cleaner tests win ties, and generates a concrete
    human-readable falsification threshold rule at the peak divergence timestamp ``t_peak``.
    """
    if len(candidates) < 2:
        raise ValueError("Advisor Mode requires at least 2 competing hypotheses.")
    if not protocols:
        raise ValueError("Advisor Mode requires at least 1 candidate TestProtocol.")

    active_candidates = (
        select_competing_hypotheses(candidates, bic_tie_margin=bic_tie_margin)
        if bic_tie_margin is not None
        else list(candidates)
    )

    scores: list[ProtocolScore] = []
    cached_rollouts: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]] = {}

    for proto in protocols:
        rollouts_by_name: dict[str, np.ndarray] = {}
        t_vec: np.ndarray | None = None

        for cand in active_candidates:
            ro = sim.simulate(proto.spec, proto.control_inputs, cand.hypothesis, cand.params)
            t_curr, mat = _extract_time_and_state(ro)
            if t_vec is None:
                t_vec = t_curr
            rollouts_by_name[cand.name] = mat

        assert t_vec is not None
        n_channels = next(iter(rollouts_by_name.values())).shape[1]
        scales = (
            np.ones(n_channels, dtype=np.float64)
            if observable_scales is None
            else np.asarray(observable_scales, dtype=np.float64)
        )
        scales = np.maximum(scales, 1e-8)

        # Pairwise normalized squared divergence across all competing hypotheses
        pair_rmses: list[float] = []
        per_step_channel_div = np.zeros((len(t_vec), n_channels), dtype=np.float64)
        cand_names = [c.name for c in active_candidates]
        n_pairs = 0
        for i in range(len(cand_names)):
            for j in range(i + 1, len(cand_names)):
                diff_norm = (rollouts_by_name[cand_names[i]] - rollouts_by_name[cand_names[j]]) / scales
                pair_rmses.append(float(np.sqrt(np.mean(diff_norm * diff_norm))))
                per_step_channel_div += np.abs(diff_norm)
                n_pairs += 1

        raw_div = float(np.mean(pair_rmses))
        per_step_channel_div /= max(1, n_pairs)

        # Peak divergence timestamp & observable channel
        flat_idx = int(np.argmax(per_step_channel_div))
        t_idx, ch_idx = divmod(flat_idx, n_channels)
        t_peak = float(t_vec[t_idx])

        # Mild cost/duration penalty so shorter, cleaner tests win ties
        disambig_score = float(raw_div / (1.0 + cost_weight * max(0.0, proto.cost_or_duration)))

        scores.append(
            ProtocolScore(
                protocol_name=proto.name,
                raw_divergence=raw_div,
                cost_or_duration=proto.cost_or_duration,
                disambiguation_score=disambig_score,
                t_peak=t_peak,
                peak_channel_idx=ch_idx,
            )
        )
        cached_rollouts[proto.name] = (t_vec, rollouts_by_name)

    scores.sort(key=lambda s: s.disambiguation_score, reverse=True)
    best = scores[0]
    best_proto = next(p for p in protocols if p.name == best.protocol_name)
    t_vec, best_rollouts = cached_rollouts[best.protocol_name]

    t_peak_idx = int(np.argmin(np.abs(t_vec - best.t_peak)))
    n_channels = next(iter(best_rollouts.values())).shape[1]
    ch_names = (
        observable_names
        if observable_names is not None and len(observable_names) == n_channels
        else [f"obs_{k}" for k in range(n_channels)]
    )
    ch_units = (
        observable_units
        if observable_units is not None and len(observable_units) == n_channels
        else ["" for _ in range(n_channels)]
    )

    # Collect predicted observables at t_peak for each competing hypothesis
    competing_obs: dict[str, dict[str, float]] = {}
    for cand in active_candidates:
        mat = best_rollouts[cand.name]
        competing_obs[cand.name] = {
            ch_names[k]: float(mat[t_peak_idx, k]) for k in range(n_channels)
        }

    # Build concrete human-readable falsification threshold rule on the peak-divergence channel
    ch_name = ch_names[best.peak_channel_idx]
    ch_unit = ch_units[best.peak_channel_idx]
    unit_suffix = f" {ch_unit}" if ch_unit else ""

    ordered_at_peak = sorted(
        active_candidates,
        key=lambda c: float(best_rollouts[c.name][t_peak_idx, best.peak_channel_idx]),
    )
    low_c = ordered_at_peak[0]
    high_c = ordered_at_peak[-1]
    v_low = float(best_rollouts[low_c.name][t_peak_idx, best.peak_channel_idx])
    v_high = float(best_rollouts[high_c.name][t_peak_idx, best.peak_channel_idx])
    midpoint = 0.5 * (v_low + v_high)

    falsification_rule = (
        f"At t={best.t_peak:.1f}s: "
        f"if {ch_name} < {midpoint:.3f}{unit_suffix} -> confirms {low_c.name} "
        f"(pred {v_low:.3f}{unit_suffix}) and falsifies {high_c.name}; "
        f"if {ch_name} >= {midpoint:.3f}{unit_suffix} -> confirms {high_c.name} "
        f"(pred {v_high:.3f}{unit_suffix}) and falsifies {low_c.name}."
    )

    return AdvisorPrescription(
        recommended_protocol_name=best_proto.name,
        instruction=best_proto.description,
        competing_hypotheses=competing_obs,
        t_peak=best.t_peak,
        decision_channel=ch_name,
        decision_unit=ch_unit,
        decision_threshold=midpoint,
        low_hypothesis=low_c.name,
        high_hypothesis=high_c.name,
        falsification_rule=falsification_rule,
        disambiguation_score=best.disambiguation_score,
        all_protocol_scores=scores,
    )
