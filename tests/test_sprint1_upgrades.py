"""Sprint 1 verification tests: Anti-Hallucination, H1+H2 Composition, and Bounded Residual."""

from __future__ import annotations

import numpy as np
import torch

from agents.mechanism_discovery import MechanismDiscoveryAgent
from agents.neural_residual import (
    DEFAULT_RESIDUAL_CAP,
    BoundedResidualMLP,
    predict_with_bounded_residual,
    train_bounded_residual,
)
from envs.hidden_reality import (
    PokeAction,
    make_hidden_env,
    sample_diagnostic_catalog,
)
from envs.protocol import PhysicsSimulatorProtocol
from envs.student_sim import StudentSim, trajectory_rmse


def test_simulator_protocol_conformance() -> None:
    """StudentSim conforms to the domain-agnostic PhysicsSimulatorProtocol for Sprint 2 reuse."""
    assert isinstance(StudentSim(), PhysicsSimulatorProtocol)


def test_noise_has_per_trial_bias_drift_and_distinct_seeds() -> None:
    """Per-trial bias + linear drift + jitter produce non-zero variance across seeds and trials."""
    action = PokeAction("slow_slide", force_n=2.6, direction_rad=0.0, height_frac=0.20)
    env_a = make_hidden_env("pure_noise_rigid", "discovery", noise_scale=1.0, seed=10)
    env_b = make_hidden_env("pure_noise_rigid", "discovery", noise_scale=1.0, seed=20)

    clean = env_a.step_poke(action, add_noise=False)
    t_a1 = env_a.step_poke(action, add_noise=True)
    t_a2 = env_a.step_poke(action, add_noise=True)
    t_b1 = env_b.step_poke(action, add_noise=True)

    # Distinct across seeds AND distinct across consecutive trials (randomized per-trial bias/drift)
    assert not np.allclose(t_a1.pos, t_b1.pos)
    assert not np.allclose(t_a1.pos, t_a2.pos)

    # Mean error across a trial is non-zero due to constant bias + drift (not just zero-mean jitter)
    mean_err_a1 = float(np.mean(t_a1.pos[:, 0] - clean.pos[:, 0]))
    mean_err_b1 = float(np.mean(t_b1.pos[:, 0] - clean.pos[:, 0]))
    assert abs(mean_err_a1 - mean_err_b1) > 0.0005


def test_anti_hallucination_rejects_pure_noise_bias_and_drift() -> None:
    """On pure uniform H0 with jitter + per-trial bias + drift, agent must stay at H0_rigid."""
    env = make_hidden_env("pure_noise_rigid", "discovery", noise_scale=1.5, seed=42)
    catalog = sample_diagnostic_catalog()
    agent = MechanismDiscoveryAgent(seed=42)

    agent.discover(env, catalog, budget=10)
    assert agent.summary is not None
    assert agent.summary.selected_hypotheses == ("H0_rigid",)
    assert agent.summary.used_neural_fallback is False
    assert agent.summary.bounded_residual_active is False
    assert agent.summary.status_flag == "pure_noise_rejected -> H0_rigid"


def test_multi_rule_composition_h1_plus_h2_recovers_compound_physics() -> None:
    """On compound_mass_friction, single rules leave high error while H1+H2 recovers both."""
    env = make_hidden_env("compound_mass_friction", "discovery", noise_scale=1.0, seed=42)
    gt_env = make_hidden_env("compound_mass_friction", "discovery", noise_scale=0.0, seed=42)
    catalog = sample_diagnostic_catalog()
    sim = StudentSim()

    # Collect 8 noisy pokes covering both high tips and base slides
    pokes = [catalog[0], catalog[1], catalog[2], catalog[8], catalog[9], catalog[10], catalog[16], catalog[17]]
    noisy_targets = [env.step_poke(a, add_noise=True) for a in pokes]
    clean_targets = [gt_env.step_poke(a, add_noise=False) for a in pokes]

    fit_h1 = sim.fit_mechanism(env.spec, "H1_off_center_mass", pokes, noisy_targets, maxfev=55)
    fit_h2 = sim.fit_mechanism(env.spec, "H2_uneven_friction", pokes, noisy_targets, maxfev=55)
    fit_h12 = sim.fit_composite_mechanism(
        env.spec,
        ("H1_off_center_mass", "H2_uneven_friction"),
        pokes,
        noisy_targets,
        init_p1=fit_h1.params,
        init_p2=fit_h2.params,
        maxfev=85,
    )

    rmse_h1 = sim.evaluate(env.spec, pokes, clean_targets, "H1_off_center_mass", fit_h1.params)
    rmse_h2 = sim.evaluate(env.spec, pokes, clean_targets, "H2_uneven_friction", fit_h2.params)
    rmse_h12 = sim.evaluate(
        env.spec, pokes, clean_targets, ("H1_off_center_mass", "H2_uneven_friction"), fit_h12.params
    )

    # Joint H1 + H2 must substantially beat every single atomic rule
    assert rmse_h12 < 0.70 * min(rmse_h1, rmse_h2), (
        f"Expected H1+H2 ({rmse_h12:.4f}) to beat H1 ({rmse_h1:.4f}) and H2 ({rmse_h2:.4f})"
    )

    # End-to-end agent must autonomously promote H1 + H2 composition
    fresh_env = make_hidden_env("compound_mass_friction", "discovery", noise_scale=1.0, seed=42)
    agent = MechanismDiscoveryAgent(seed=42)
    agent.discover(fresh_env, catalog, budget=10)
    assert agent.summary is not None
    assert set(agent.summary.selected_hypotheses) == {
        "H1_off_center_mass",
        "H2_uneven_friction",
    }, f"Expected H1+H2 composition, got {agent.summary.status_flag}"


def test_bounded_residual_respects_cap_zero_gate_and_reduces_error() -> None:
    """BoundedResidualMLP obeys |delta| <= cap, outputs 0.0 when gated off, and reduces residual."""
    cap = DEFAULT_RESIDUAL_CAP
    model = BoundedResidualMLP(cap=cap)

    # 1. Strict magnitude bound even under extreme inputs
    x_extreme = torch.randn(100, 15) * 100.0
    gate_on = torch.ones(100, dtype=torch.float32)
    gate_off = torch.zeros(100, dtype=torch.float32)

    with torch.no_grad():
        out_on = model(x_extreme, gate_on).numpy()
        out_off = model(x_extreme, gate_off).numpy()

    assert np.all(np.abs(out_on) <= cap + 1e-6)
    assert np.all(out_off == 0.0), "Residual must be identically 0.0 outside active regime."

    # 2. Verify it reduces leftover unmodeled error on top of a fitted physical rule
    sim = StudentSim()
    env = make_hidden_env("compound_mass_friction", "discovery", noise_scale=0.5, seed=7)
    gt_env = make_hidden_env("compound_mass_friction", "discovery", noise_scale=0.0, seed=7)
    catalog = sample_diagnostic_catalog()
    train_pokes = [catalog[0], catalog[1], catalog[8], catalog[9]]
    train_targets = [env.step_poke(a, add_noise=True) for a in train_pokes]
    clean_targets = [gt_env.step_poke(a, add_noise=False) for a in train_pokes]

    # Fit only H2 (leaving small unmodeled H1 residual), then attach BoundedResidualMLP
    fit_h2 = sim.fit_mechanism(env.spec, "H2_uneven_friction", train_pokes, train_targets, maxfev=45)
    base_rmse = sim.evaluate(env.spec, train_pokes, clean_targets, "H2_uneven_friction", fit_h2.params)

    res_model = train_bounded_residual(
        sim, env.spec, "H2_uneven_friction", fit_h2.params, train_pokes, train_targets, epochs=120
    )
    patched_errs = []
    for a, y_clean in zip(train_pokes, clean_targets, strict=True):
        pred_traj, delta = predict_with_bounded_residual(
            sim, res_model, env.spec, "H2_uneven_friction", fit_h2.params, a
        )
        assert np.all(np.abs(delta) <= cap + 1e-6)
        patched_errs.append(trajectory_rmse(pred_traj, y_clean))

    assert float(np.mean(patched_errs)) < base_rmse
