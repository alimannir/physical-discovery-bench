"""Unit tests for generic Advisor Mode (advisor.py) across mock and BatteryECMSim simulators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from advisor import (
    CandidateHypothesis,
    TestProtocol,
    prescribe_surgical_test,
    select_competing_hypotheses,
)
from envs.battery_ecm import BatteryECMSim, BatteryParams, get_safe_advisor_protocols


@dataclass
class _MockRollout:
    t: np.ndarray
    vals: np.ndarray

    def state_matrix(self) -> np.ndarray:
        return self.vals


class _MockLinearSim:
    """Minimal PhysicsSimulatorProtocol mock verifying Advisor Mode is truly domain-agnostic."""

    def simulate(self, spec: object, action: float, hypothesis: str = "H0", params: np.ndarray | None = None) -> _MockRollout:
        t = np.linspace(0.0, 10.0, 21)
        gain = float(params[0]) if params is not None and len(params) > 0 else 0.0
        # action is input amplitude u; H_A scales linearly with u, H_B scales quadratically
        y = (gain * action * t) if hypothesis == "H_linear" else (gain * (action**2) * t)
        return _MockRollout(t=t, vals=y[:, None])

    def evaluate(self, spec: object, actions: list[object], targets: list[object], hypothesis: object = "H0", params: np.ndarray | None = None) -> float:
        return 0.0

    def fit_mechanism(self, spec: object, hypothesis: object, actions: list[object], targets: list[object], *, maxfev: int = 60) -> object:
        return None

    def fit_composite_mechanism(self, spec: object, pair: tuple[object, object], actions: list[object], targets: list[object], *, init_p1: np.ndarray | None = None, init_p2: np.ndarray | None = None, maxfev: int = 80) -> object:
        return None

    @staticmethod
    def num_params(hypothesis: object) -> int:
        return 1

    @staticmethod
    def default_params(hypothesis: object) -> np.ndarray:
        return np.array([1.0])


def test_advisor_is_domain_agnostic_and_picks_high_divergence_protocol() -> None:
    """On a mock simulator, Advisor picks the high-amplitude test over an uninformative u=1 test."""
    sim = _MockLinearSim()
    candidates = [
        CandidateHypothesis("H_linear", "H_linear", np.array([1.0]), bic=100.0),
        CandidateHypothesis("H_quadratic", "H_quadratic", np.array([1.0]), bic=105.0),
    ]
    protocols = [
        TestProtocol("uninformative_u1", "Apply u=1.0 (both predict identical output)", control_inputs=1.0, cost_or_duration=1.0),
        TestProtocol("high_u3_probe", "Apply u=3.0 (strong separation)", control_inputs=3.0, cost_or_duration=1.0),
    ]

    rx = prescribe_surgical_test(
        sim,
        candidates,
        protocols,
        observable_scales=[1.0],
        observable_names=["Y"],
        observable_units=["m"],
    )

    assert rx.recommended_protocol_name == "high_u3_probe"
    assert rx.disambiguation_score > 10.0
    assert rx.all_protocol_scores[-1].protocol_name == "uninformative_u1"
    assert rx.all_protocol_scores[-1].raw_divergence == 0.0
    assert "confirms" in rx.falsification_rule and "falsifies" in rx.falsification_rule


def test_advisor_battery_falsification_rule_identifies_ground_truth_hypothesis() -> None:
    """On BatteryECMSim, the prescribed test & falsification rule accurately separate H1 vs H2."""
    sim = BatteryECMSim(
        base_params=BatteryParams(q_nom_ah=1.86, r0_ohm=0.085, r1_ohm=0.025, c1_f=800.0)
    )
    h1_params = np.array([2600.0], dtype=np.float64)
    h2_params = np.array([0.0030, 0.90, 0.0050], dtype=np.float64)

    candidates = [
        CandidateHypothesis("H1_arrhenius_r0", "H1_arrhenius_r0", h1_params, bic=200.0),
        CandidateHypothesis("H2_sei_degradation", "H2_sei_degradation", h2_params, bic=204.0),
    ]
    protocols = get_safe_advisor_protocols(cycle_idx=80)

    rx = prescribe_surgical_test(
        sim,
        candidates,
        protocols,
        observable_scales=[0.025, 2.0],
        observable_names=["V", "T"],
        observable_units=["V", "°C"],
        cost_weight=0.05,
    )

    # Should NOT pick the weak 5-min 1A baseline over a high-divergence stress protocol
    assert rx.recommended_protocol_name != "short_1A_baseline"
    assert rx.disambiguation_score > 0.5

    # Verify falsification rule identifies the true hypothesis when fed ground-truth rollouts
    best_proto = next(p for p in protocols if p.name == rx.recommended_protocol_name)
    gt_h1 = sim.simulate(None, best_proto.control_inputs, "H1_arrhenius_r0", h1_params)
    gt_h2 = sim.simulate(None, best_proto.control_inputs, "H2_sei_degradation", h2_params)

    t_idx = int(np.argmin(np.abs(gt_h1.time_s - rx.t_peak)))
    ch_idx = 0 if rx.decision_channel == "V" else 1

    obs_h1 = float(gt_h1.state_matrix()[t_idx, ch_idx])
    obs_h2 = float(gt_h2.state_matrix()[t_idx, ch_idx])

    assert rx.evaluate_observation(obs_h1) == "H1_arrhenius_r0"
    assert rx.evaluate_observation(obs_h2) == "H2_sei_degradation"


def test_select_competing_hypotheses_respects_bic_tie_margin() -> None:
    cands = [
        CandidateHypothesis("A", "A", np.array([1.0]), bic=100.0),
        CandidateHypothesis("B", "B", np.array([1.0]), bic=112.0),
        CandidateHypothesis("C", "C", np.array([1.0]), bic=180.0),
    ]
    tied = select_competing_hypotheses(cands, bic_tie_margin=20.0)
    assert [c.name for c in tied] == ["A", "B"]
