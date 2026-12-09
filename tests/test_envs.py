"""Verification tests for physics stability, sensor noise injection, and determinism."""

from __future__ import annotations

import numpy as np
import pytest

from envs.hidden_reality import (
    MECHANISM_NAMES,
    STRESS_MECHANISM_NAMES,
    PokeAction,
    make_hidden_env,
    sample_diagnostic_catalog,
)
from envs.student_sim import StudentSim, trajectory_rmse

ALL_TEST_MECHANISMS = MECHANISM_NAMES + STRESS_MECHANISM_NAMES


@pytest.mark.parametrize("mechanism", ALL_TEST_MECHANISMS)
@pytest.mark.parametrize("variant", ["discovery", "transfer"])
def test_all_six_objects_simulate_cleanly_without_nans_or_explosions(
    mechanism: str,
    variant: str,
) -> None:
    env = make_hidden_env(mechanism, variant, seed=42)  # type: ignore[arg-type]
    catalog = sample_diagnostic_catalog()

    for action in (catalog[0], catalog[8], catalog[16]):
        traj = env.step_poke(action, add_noise=False)
        mat = traj.state_matrix()
        assert mat.shape == (60, 8)
        assert np.all(np.isfinite(mat)), f"NaN/Inf in {mechanism}/{variant}"
        # No physics explosion: object stays within 1.5m of origin and speed < 5 m/s
        assert float(np.max(np.abs(traj.pos))) < 1.5
        assert float(np.max(np.abs(traj.vel))) < 5.0


def test_determinism_and_sensor_noise_injection() -> None:
    action = PokeAction("high_tip", force_n=2.4, direction_rad=0.0, height_frac=0.88)

    env1 = make_hidden_env("off_center_mass", "discovery", seed=123)
    env2 = make_hidden_env("off_center_mass", "discovery", seed=123)
    env3 = make_hidden_env("off_center_mass", "discovery", seed=456)

    t1 = env1.step_poke(action, add_noise=True)
    t2 = env2.step_poke(action, add_noise=True)
    t3 = env3.step_poke(action, add_noise=True)
    np.testing.assert_array_equal(t1.state_matrix(), t2.state_matrix())
    assert not np.allclose(t1.pos, t3.pos), "Different seeds must yield distinct noisy trajectories."

    clean = env1.step_poke(action, add_noise=False)
    assert not np.allclose(t1.pos, clean.pos), "Sensor noise should perturb position observations."
    assert float(np.std(t1.pos - clean.pos)) > 0.002
    assert float(np.std(t1.tilt_rad - clean.tilt_rad)) > 0.015


@pytest.mark.parametrize("mechanism", ALL_TEST_MECHANISMS)
def test_hidden_reality_diverges_from_uniform_h0_student(mechanism: str) -> None:
    """Confirm each deceptive mechanism measurably diverges from bare-bones H0."""
    env = make_hidden_env(mechanism, "discovery", seed=7)  # type: ignore[arg-type]
    student = StudentSim()
    catalog = sample_diagnostic_catalog()

    # Probe with 4 representative actions covering slide, tip, and push-and-stop
    probes = [catalog[0], catalog[1], catalog[8], catalog[17]]
    diffs = [
        trajectory_rmse(
            student.simulate(env.spec, a, "H0_rigid"),
            env.step_poke(a, add_noise=False),
        )
        for a in probes
    ]
    assert max(diffs) > 0.05, f"{mechanism} did not diverge cleanly from H0: {diffs}"
