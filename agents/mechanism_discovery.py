"""Baseline 4: AI Scientist — Anti-Hallucination, H1+H2 Composition, Bounded Residual & Shake Test."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agents.neural_residual import (
    BaseAgent,
    BoundedResidualMLP,
    ResidualMLP,
    predict_with_bounded_residual,
    predict_with_residual,
    train_bounded_residual,
    train_residual_mlp,
)
from envs.hidden_reality import HiddenRealityEnv, ObjectSpec, PokeAction, Trajectory
from envs.student_sim import (
    ALL_HYPOTHESES,
    ATOMIC_MECHANISMS,
    PAIRWISE_COMPOSITIONS,
    FitResult,
    HypothesisName,
    StudentSim,
    format_hypothesis,
    normalize_hypothesis,
    trajectory_rmse,
)


@dataclass(frozen=True)
class DiscoverySummary:
    """Diagnostic summary logged by the Autonomous Physical Discovery agent."""

    selected_hypothesis: str
    selected_hypotheses: tuple[HypothesisName, ...]
    used_neural_fallback: bool
    bounded_residual_active: bool
    max_residual_magnitude: float
    status_flag: str
    fitted_params: np.ndarray
    h0_val_rmse: float
    selected_val_rmse: float
    shake_test_delta_rmse: float


class MechanismDiscoveryAgent(BaseAgent):
    """Autonomous Physical Discovery: anti-hallucination, H1+H2 composition, and bounded residual."""

    name = "4. AI Scientist (Mechanism Discovery)"

    def __init__(
        self,
        *,
        seed: int = 42,
        sim: StudentSim | None = None,
        composition_trigger_rmse: float = 0.25,
        enable_bounded_residual: bool = True,
    ) -> None:
        self._seed = seed
        self._sim = sim or StudentSim()
        self._composition_trigger_rmse = composition_trigger_rmse
        self._enable_bounded_residual = enable_bounded_residual

        self._selected_hypotheses: tuple[HypothesisName, ...] = ("H0_rigid",)
        self._fitted_params: np.ndarray = np.array([], dtype=np.float64)
        self._fitted_spec_name: str = ""
        self._fallback_mlp: ResidualMLP | None = None
        self._bounded_residual: BoundedResidualMLP | None = None
        self.summary: DiscoverySummary | None = None

    @staticmethod
    def _neutral_transfer_params(
        hypotheses: tuple[HypothesisName, ...],
        source_params: np.ndarray,
    ) -> np.ndarray:
        """Transfer mechanism structure while resetting object-specific spatial parameters."""
        parts: list[np.ndarray] = []
        offset = 0
        for h in hypotheses:
            k = StudentSim.num_params(h)
            seg = source_params[offset : offset + k]
            offset += k
            if h == "H1_off_center_mass":
                parts.append(np.array([0.0, 0.0], dtype=np.float64))
            elif h == "H2_uneven_friction":
                parts.append(np.array([0.0, 0.0, 0.04, 0.20], dtype=np.float64))
            elif h == "H3_internal_pendulum" and len(seg) == 2:
                parts.append(seg.copy())
        return np.concatenate(parts) if parts else np.array([], dtype=np.float64)

    def select_transfer_pokes(
        self,
        spec: ObjectSpec,
        catalog: list[PokeAction],
        *,
        n_pokes: int = 2,
    ) -> list[PokeAction]:
        """Choose ``n_pokes`` diagnostic adaptation pokes tailored to the discovered mechanism(s)."""
        hyps = self._selected_hypotheses
        if self._fallback_mlp is not None or hyps == ("H0_rigid",):
            return super().select_transfer_pokes(spec, catalog, n_pokes=n_pokes)

        # Primary mechanism drives diagnostic poke selection; if composite, cover both kinds
        primary = hyps[0]
        hx, hy, _ = spec.half_extents
        if len(hyps) >= 2:
            candidate_pool = catalog
            probes = [self._sim.default_params(hyps)]
        elif primary == "H1_off_center_mass":
            candidate_pool = [a for a in catalog if a.kind == "high_tip"] or catalog
            probes = [np.array([0.55 * hx, 0.0]), np.array([0.0, 0.55 * hy])]
        elif primary == "H2_uneven_friction":
            candidate_pool = [a for a in catalog if a.kind == "slow_slide"] or catalog
            probes = [
                np.array([0.18, 0.0, 0.09, 0.80]),
                np.array([-0.18, 0.0, 0.09, 0.80]),
            ]
        else:  # H3_internal_pendulum
            candidate_pool = [a for a in catalog if a.kind == "push_and_stop"] or catalog
            probes = [np.array([0.52, 0.02]), np.array([0.30, 0.06])]

        chosen: list[PokeAction] = []
        used_idx: set[int] = set()
        h0_trajs = [self._sim.simulate(spec, a, "H0_rigid") for a in candidate_pool]

        for k in range(min(n_pokes, len(candidate_pool))):
            p_vec = probes[k % len(probes)]
            best_i = -1
            best_diff = -1.0
            for idx, a in enumerate(candidate_pool):
                if idx in used_idx:
                    continue
                t_probe = self._sim.simulate(spec, a, hyps, p_vec)
                diff = trajectory_rmse(t_probe, h0_trajs[idx])
                if diff > best_diff:
                    best_diff = diff
                    best_i = idx
            if best_i >= 0:
                used_idx.add(best_i)
                chosen.append(candidate_pool[best_i])
        return chosen

    def _select_diagnostic_pokes(
        self,
        spec: ObjectSpec,
        catalog: list[PokeAction],
        budget: int,
    ) -> list[PokeAction]:
        """Choose pokes maximizing pairwise disagreement across competing hypotheses H0-H3."""
        prior_trajs: dict[HypothesisName, list[Trajectory]] = {
            h: [
                self._sim.simulate(spec, a, h, self._sim.default_params(h))
                for a in catalog
            ]
            for h in ALL_HYPOTHESES
        }

        scores = np.zeros(len(catalog), dtype=np.float64)
        for idx in range(len(catalog)):
            pair_diffs: list[float] = []
            for i, h_a in enumerate(ALL_HYPOTHESES):
                for h_b in ALL_HYPOTHESES[i + 1 :]:
                    pair_diffs.append(trajectory_rmse(prior_trajs[h_a][idx], prior_trajs[h_b][idx]))
            scores[idx] = float(np.mean(pair_diffs))

        chosen_indices: list[int] = []
        for kind in ("slow_slide", "high_tip", "push_and_stop"):
            kind_ids = [i for i, a in enumerate(catalog) if a.kind == kind]
            kind_ids.sort(key=lambda i: scores[i], reverse=True)
            for idx in kind_ids[:2]:
                if idx not in chosen_indices and len(chosen_indices) < budget:
                    chosen_indices.append(idx)

        remaining = [i for i in np.argsort(-scores) if int(i) not in chosen_indices]
        for idx in remaining:
            if len(chosen_indices) >= budget:
                break
            chosen_indices.append(int(idx))

        return [catalog[i] for i in chosen_indices[:budget]]

    def shake_test(
        self,
        spec: ObjectSpec,
        actions: list[PokeAction],
        *,
        perturbation: float = 0.10,
    ) -> float:
        """Perturb fitted physical parameters by +/-10% to verify non-fragility."""
        if (
            self._fallback_mlp is not None
            or self._selected_hypotheses == ("H0_rigid",)
            or len(self._fitted_params) == 0
        ):
            return 0.0

        base_trajs = [
            self._sim.simulate(spec, a, self._selected_hypotheses, self._fitted_params)
            for a in actions
        ]
        deltas: list[float] = []
        for sign in (-1.0, 1.0):
            p_shaken = self._fitted_params * (1.0 + sign * perturbation)
            for a, b_traj in zip(actions, base_trajs, strict=True):
                s_traj = self._sim.simulate(spec, a, self._selected_hypotheses, p_shaken)
                deltas.append(trajectory_rmse(s_traj, b_traj))
        return float(np.mean(deltas))

    def discover(
        self,
        env: HiddenRealityEnv,
        catalog: list[PokeAction],
        *,
        budget: int = 10,
    ) -> None:
        # 1. Execute diagnostic pokes maximizing inter-hypothesis disagreement
        actions = self._select_diagnostic_pokes(env.spec, catalog, budget=budget)
        targets = [env.step_poke(a, add_noise=True) for a in actions]

        # 2. Balanced held-out validation split across poke kinds/directions
        val_indices = list(range(1, len(actions), 3))
        if not val_indices:
            val_indices = [len(actions) - 1]
        val_set = set(val_indices)
        fit_actions = [a for i, a in enumerate(actions) if i not in val_set]
        fit_targets = [t for i, t in enumerate(targets) if i not in val_set]
        val_actions = [actions[i] for i in val_indices]
        val_targets = [targets[i] for i in val_indices]
        n_val_obs = max(1, len(val_actions) * val_targets[0].t.shape[0])

        h0_val_rmse = self._sim.evaluate(env.spec, val_actions, val_targets, "H0_rigid")
        h0_val_bic = float(n_val_obs * np.log(max(h0_val_rmse**2, 1e-12)))

        # 3. Stage 1 — Fit atomic mechanisms (H1, H2, H3) and score on held-out validation + BIC
        atomic_fits: dict[HypothesisName, FitResult] = {}
        best_hyps: tuple[HypothesisName, ...] = ("H0_rigid",)
        best_val_rmse = h0_val_rmse
        best_val_bic = h0_val_bic

        for hyp in ATOMIC_MECHANISMS:
            fit_res = self._sim.fit_mechanism(env.spec, hyp, fit_actions, fit_targets, maxfev=65)
            atomic_fits[hyp] = fit_res
            val_rmse = self._sim.evaluate(env.spec, val_actions, val_targets, hyp, fit_res.params)
            k = self._sim.num_params(hyp)
            val_bic = float(n_val_obs * np.log(max(val_rmse**2, 1e-12)) + k * np.log(n_val_obs))

            # Anti-hallucination gate: require >=10% held-out RMSE drop AND strong BIC gain
            if val_rmse < 0.90 * h0_val_rmse and val_bic < best_val_bic - 10.0:
                best_hyps = (hyp,)
                best_val_rmse = val_rmse
                best_val_bic = val_bic

        # 4. Stage 2 — Multi-Rule Composition (H1 + H2) if residual remains above threshold
        if best_val_rmse > self._composition_trigger_rmse:
            for pair in PAIRWISE_COMPOSITIONS:
                h1, h2 = pair
                comp_fit = self._sim.fit_composite_mechanism(
                    env.spec,
                    pair,
                    fit_actions,
                    fit_targets,
                    init_p1=atomic_fits[h1].params,
                    init_p2=atomic_fits[h2].params,
                    maxfev=85,
                )
                val_rmse = self._sim.evaluate(
                    env.spec, val_actions, val_targets, pair, comp_fit.params
                )
                k = self._sim.num_params(pair)
                val_bic = float(
                    n_val_obs * np.log(max(val_rmse**2, 1e-12)) + k * np.log(n_val_obs)
                )
                # Promote pair only if it beats the best single rule on BOTH held-out RMSE and BIC
                if val_rmse < 0.90 * best_val_rmse and val_bic < best_val_bic - 10.0:
                    best_hyps = pair
                    best_val_rmse = val_rmse
                    best_val_bic = val_bic

        # 5. Out-of-library vs Pure-Noise Check using held-out Neural Residual
        val_mlp = train_residual_mlp(
            self._sim, env.spec, fit_actions, fit_targets, epochs=110, seed=self._seed
        )
        mlp_val_rmse = float(
            np.mean(
                [
                    trajectory_rmse(
                        predict_with_residual(self._sim, val_mlp, env.spec, a), y
                    )
                    for a, y in zip(val_actions, val_targets, strict=True)
                ]
            )
        )

        # Case A: A physical rule/pair was promoted, but it still loses badly to MLP -> out-of-library
        if best_hyps != ("H0_rigid",) and best_val_rmse > 1.20 * mlp_val_rmse and best_val_rmse > 0.45:
            best_hyps = ("H0_rigid",)

        self._fitted_spec_name = env.spec.name
        self._bounded_residual = None
        max_res_mag = 0.0

        # Case B: Promote winning physical rule (H1 or H1+H2) + optional Stage 3 BoundedResidualMLP
        if best_hyps != ("H0_rigid",):
            if len(best_hyps) == 2:
                h1, h2 = best_hyps
                final_fit = self._sim.fit_composite_mechanism(
                    env.spec,
                    (h1, h2),
                    actions,
                    targets,
                    init_p1=atomic_fits[h1].params,
                    init_p2=atomic_fits[h2].params,
                    maxfev=95,
                )
            else:
                final_fit = self._sim.fit_mechanism(
                    env.spec, best_hyps, actions, targets, maxfev=75
                )

            self._selected_hypotheses = best_hyps
            self._fitted_params = final_fit.params
            self._fallback_mlp = None
            used_fallback = False
            status_flag = f"promoted -> {format_hypothesis(best_hyps)}"

            # Stage 3: Attach BoundedResidualMLP ONLY if it improves held-out error by > 7%
            if self._enable_bounded_residual:
                # Fit on fit split first to validate honestly on val split
                base_fit_params = (
                    atomic_fits[best_hyps[0]].params
                    if len(best_hyps) == 1
                    else self._sim.fit_composite_mechanism(
                        env.spec,
                        (best_hyps[0], best_hyps[1]),
                        fit_actions,
                        fit_targets,
                        init_p1=atomic_fits[best_hyps[0]].params,
                        init_p2=atomic_fits[best_hyps[1]].params,
                        maxfev=65,
                    ).params
                )
                cand_res = train_bounded_residual(
                    self._sim,
                    env.spec,
                    best_hyps,
                    base_fit_params,
                    fit_actions,
                    fit_targets,
                    epochs=100,
                    seed=self._seed,
                )
                res_val_rmse = float(
                    np.mean(
                        [
                            trajectory_rmse(
                                predict_with_bounded_residual(
                                    self._sim, cand_res, env.spec, best_hyps, base_fit_params, a
                                )[0],
                                y,
                            )
                            for a, y in zip(val_actions, val_targets, strict=True)
                        ]
                    )
                )
                if res_val_rmse < 0.93 * best_val_rmse:
                    self._bounded_residual = train_bounded_residual(
                        self._sim,
                        env.spec,
                        best_hyps,
                        self._fitted_params,
                        actions,
                        targets,
                        epochs=120,
                        seed=self._seed + 1,
                    )
                    best_val_rmse = res_val_rmse
                    status_flag += " + bounded_residual"
                    deltas = [
                        predict_with_bounded_residual(
                            self._sim,
                            self._bounded_residual,
                            env.spec,
                            best_hyps,
                            self._fitted_params,
                            a,
                        )[1]
                        for a in val_actions
                    ]
                    max_res_mag = float(max(np.max(np.abs(d)) for d in deltas))

        # Case C: No physical rule won; distinguish genuine out-of-library physics from pure noise
        elif mlp_val_rmse < 0.80 * h0_val_rmse:
            # Genuine unmodeled dynamics (e.g. elastic tether) -> full neural residual fallback
            self._selected_hypotheses = ("H0_rigid",)
            self._fitted_params = np.array([], dtype=np.float64)
            self._fallback_mlp = train_residual_mlp(
                self._sim, env.spec, actions, targets, epochs=140, seed=self._seed
            )
            used_fallback = True
            best_val_rmse = mlp_val_rmse
            status_flag = "unknown_mechanism -> neural_fallback"
        else:
            # Pure sensor noise / bias / drift -> stay strictly at H0_rigid (NO neural residual!)
            self._selected_hypotheses = ("H0_rigid",)
            self._fitted_params = np.array([], dtype=np.float64)
            self._fallback_mlp = None
            used_fallback = False
            best_val_rmse = h0_val_rmse
            status_flag = "pure_noise_rejected -> H0_rigid"

        shake_delta = self.shake_test(env.spec, actions[:4], perturbation=0.10)
        self.summary = DiscoverySummary(
            selected_hypothesis=format_hypothesis(self._selected_hypotheses),
            selected_hypotheses=self._selected_hypotheses,
            used_neural_fallback=used_fallback,
            bounded_residual_active=self._bounded_residual is not None,
            max_residual_magnitude=max_res_mag,
            status_flag=status_flag,
            fitted_params=self._fitted_params.copy(),
            h0_val_rmse=h0_val_rmse,
            selected_val_rmse=best_val_rmse,
            shake_test_delta_rmse=shake_delta,
        )

    def predict(self, spec: ObjectSpec, action: PokeAction) -> Trajectory:
        if self._fallback_mlp is not None:
            return predict_with_residual(self._sim, self._fallback_mlp, spec, action)

        is_same_obj = spec.name == self._fitted_spec_name
        params = (
            self._fitted_params
            if is_same_obj
            else self._neutral_transfer_params(self._selected_hypotheses, self._fitted_params)
        )
        # Apply bounded residual only on the fitted object (zero-safe on unseen transfer objects)
        if self._bounded_residual is not None and is_same_obj:
            traj, _ = predict_with_bounded_residual(
                self._sim,
                self._bounded_residual,
                spec,
                self._selected_hypotheses,
                params,
                action,
            )
            return traj
        return self._sim.simulate(spec, action, self._selected_hypotheses, params)

    def adapt_transfer(
        self,
        spec: ObjectSpec,
        actions: list[PokeAction],
        targets: list[Trajectory],
    ) -> None:
        """Re-fit ONLY the discovered physical mechanism(s) on transfer adaptation pokes."""
        if not actions:
            return
        if self._fallback_mlp is not None:
            self._fallback_mlp = train_residual_mlp(
                self._sim,
                spec,
                actions,
                targets,
                epochs=70,
                lr=3e-3,
                seed=self._seed + 300,
                init_model=self._fallback_mlp,
            )
            return
        if self._selected_hypotheses != ("H0_rigid",):
            hyps = normalize_hypothesis(self._selected_hypotheses)
            refit = self._sim.fit_mechanism(spec, hyps, actions, targets, maxfev=65)
            self._fitted_params = refit.params
            self._fitted_spec_name = spec.name
            self._bounded_residual = None
