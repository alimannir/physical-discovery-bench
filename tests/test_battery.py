"""Sprint 2 unit tests: PhysicsSimulatorProtocol, NASA .mat loader, 1-RC ECM, and 3-way benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import savemat

from data.nasa_battery import generate_synthetic_battery_cell, load_nasa_cell
from envs.battery_ecm import BatteryECMSim, BatteryParams, compute_battery_metrics
from envs.protocol import PhysicsSimulatorProtocol
from run_battery_benchmark import BatteryDiscoveryModel, run_battery_benchmark


def test_battery_ecm_conforms_to_simulator_protocol() -> None:
    """BatteryECMSim plugs into the exact same PhysicsSimulatorProtocol as MuJoCo StudentSim."""
    assert isinstance(BatteryECMSim(), PhysicsSimulatorProtocol)


def test_battery_ode_is_numerically_stable_and_physical() -> None:
    cycles = generate_synthetic_battery_cell("SYNTH_TEST", num_cycles=5, noise_scale=0.0, seed=1)
    sim = BatteryECMSim()
    for c in cycles:
        pred = sim.simulate(None, c, "H0_ecm")
        assert np.all(np.isfinite(pred.voltage_v))
        assert np.all(np.isfinite(pred.temperature_c))
        assert 2.0 < float(np.min(pred.voltage_v)) < float(np.max(pred.voltage_v)) < 4.35
        assert 20.0 <= float(np.min(pred.temperature_c)) <= float(np.max(pred.temperature_c)) < 65.0


def test_nasa_mat_loader_parses_matlab_cycle_struct(tmp_path: Path) -> None:
    """Verify load_nasa_cell parses NASA PCoE MATLAB struct layout and computes rest_time_s."""
    t_arr = np.linspace(0.0, 2400.0, 60)
    v_arr = np.linspace(4.15, 2.75, 60)
    i_arr = np.full(60, -2.0)  # NASA stores discharge current as negative
    temp_arr = np.linspace(24.0, 35.0, 60)

    data_dtype = np.dtype(
        [
            ("Time", object),
            ("Voltage_measured", object),
            ("Current_measured", object),
            ("Temperature_measured", object),
            ("Capacity", object),
        ]
    )
    d1 = np.array([(t_arr, v_arr, i_arr, temp_arr, np.array([[1.85]]))], dtype=data_dtype)
    d2 = np.array([(t_arr, v_arr - 0.05, i_arr, temp_arr + 0.5, np.array([[1.80]]))], dtype=data_dtype)

    cyc_dtype = np.dtype([("type", object), ("ambient_temperature", object), ("time", object), ("data", object)])
    cycles_arr = np.array(
        [
            [
                ("discharge", 24.0, np.array([2008, 4, 2, 13, 0, 0.0]), d1),
                ("discharge", 24.0, np.array([2008, 4, 2, 15, 0, 0.0]), d2),
            ]
        ],
        dtype=cyc_dtype,
    )
    root = np.array([(cycles_arr,)], dtype=np.dtype([("cycle", object)]))
    savemat(str(tmp_path / "B0005.mat"), {"B0005": root})

    loaded = load_nasa_cell("B0005", cache_dir=tmp_path, resample_points=50)
    assert len(loaded) == 2
    assert loaded[0].cell_id == "B0005"
    assert loaded[0].source == "nasa_pcoe"
    assert loaded[0].capacity_ah == 1.85
    assert loaded[0].current_a[0] > 0.0  # converted to positive magnitude
    # Second discharge started 2 hours (7200s) after first started (dur 2400s) -> 4800s rest
    assert abs(loaded[1].rest_time_s - 4800.0) < 10.0


def test_discovery_engine_beats_standard_sysid_on_late_life_and_unseen_cell(tmp_path: Path) -> None:
    """End-to-end smoke test on synthetic battery aging: Discovery beats H0 SysID & Pure ML."""
    rows = run_battery_benchmark(
        results_dir=tmp_path,
        synthetic_unit_test=True,
    )
    late_h0 = next(r for r in rows if r["regime"] == "late_life_b0005" and "SysID" in r["baseline"])
    late_ml = next(r for r in rows if r["regime"] == "late_life_b0005" and "Pure ML" in r["baseline"])
    late_ai = next(r for r in rows if r["regime"] == "late_life_b0005" and "Discovery" in r["baseline"])

    assert late_ai["voltage_rmse_v"] < late_h0["voltage_rmse_v"]
    assert late_ai["voltage_rmse_v"] < late_ml["voltage_rmse_v"]
    assert (tmp_path / "battery_benchmark.csv").exists()
    assert (tmp_path / "battery_benchmark.png").exists()
