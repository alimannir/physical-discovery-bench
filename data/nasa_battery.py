"""Loader and downloader for the NASA PCoE Lithium-Ion Battery Aging Dataset (B0005/6/7/18)."""

from __future__ import annotations

import datetime as dt
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

NASA_CELL_IDS: tuple[str, ...] = ("B0005", "B0006", "B0007", "B0018")

# Verified direct raw mirrors for NASA PCoE .mat files
_MIRROR_TEMPLATES: tuple[str, ...] = (
    "https://github.com/anirudhkhatry/SOH-prediction-using-NASA-Dataset/raw/master/{cell}.mat",
    "https://github.com/MullaAhmed/Predicting-RUL-for-EV-Battery/raw/main/{cell}.mat",
)


@dataclass(frozen=True)
class BatteryCycle:
    """Standardized single discharge cycle telemetry for 1-RC ECM + Thermal discovery.

    Attributes:
        cell_id: Battery cell identifier (e.g. ``"B0005"``, ``"B0006"``).
        cycle_idx: 1-based discharge cycle index ``n`` (1, 2, ..., 168).
        time_s: Monotonic elapsed discharge time in seconds, shape ``(T,)``.
        voltage_v: Terminal voltage in Volts, shape ``(T,)``.
        current_a: Discharge current magnitude in Amps (>= 0 during discharge), shape ``(T,)``.
        temperature_c: Cell surface temperature in Celsius, shape ``(T,)``.
        capacity_ah: Measured cycle discharge capacity in Amp-hours (Ah).
        rest_time_s: Idle rest duration since previous cycle in seconds (>= 0).
        t_amb_c: Ambient temperature in Celsius (default 24.0 C for NASA PCoE room-temp cells).
        source: Origin tag (``"nasa_pcoe"`` or ``"synthetic_unit_test"``).
    """

    cell_id: str
    cycle_idx: int
    time_s: np.ndarray
    voltage_v: np.ndarray
    current_a: np.ndarray
    temperature_c: np.ndarray
    capacity_ah: float
    rest_time_s: float
    t_amb_c: float = 24.0
    source: str = "nasa_pcoe"

    @property
    def n_steps(self) -> int:
        return int(len(self.time_s))

    def state_matrix(self) -> np.ndarray:
        """Return (T, 2) observable matrix: ``[voltage_v, temperature_c]``."""
        return np.column_stack([self.voltage_v, self.temperature_c])


def download_nasa_battery(
    cache_dir: Path | str = Path("data/cache"),
    *,
    cells: tuple[str, ...] = ("B0005", "B0006", "B0007", "B0018"),
) -> dict[str, Path]:
    """Download NASA PCoE ``.mat`` files into ``cache_dir`` using verified mirrors."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    for cell in cells:
        dest = cache / f"{cell}.mat"
        if dest.exists() and dest.stat().st_size > 100_000:
            paths[cell] = dest
            continue

        last_err: Exception | None = None
        for tpl in _MIRROR_TEMPLATES:
            url = tpl.format(cell=cell)
            try:
                print(f"[nasa_battery] Downloading {cell}.mat from {url} ...")
                urllib.request.urlretrieve(url, dest)
                if dest.exists() and dest.stat().st_size > 100_000:
                    paths[cell] = dest
                    last_err = None
                    break
            except Exception as exc:
                last_err = exc
                if dest.exists():
                    dest.unlink()

        if cell not in paths:
            raise RuntimeError(
                f"Failed to download {cell}.mat ({last_err}).\n"
                f"Manual fix: download {cell}.mat from NASA PCoE "
                "(https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip) "
                f"or GitHub and place it at: {dest.resolve()}"
            )

    return paths


def _matlab_time_to_datetime(raw_time: np.ndarray) -> dt.datetime | None:
    """Convert NASA MATLAB [Y, M, D, h, m, s] timestamp vector into Python datetime."""
    arr = np.asarray(raw_time).ravel()
    if len(arr) < 6:
        return None
    sec = int(arr[5])
    usec = int(round((float(arr[5]) - sec) * 1e6))
    return dt.datetime(
        int(arr[0]),
        int(arr[1]),
        int(arr[2]),
        int(arr[3]),
        int(arr[4]),
        min(59, max(0, sec)),
        min(999999, max(0, usec)),
    )


def _resample_cycle(
    t: np.ndarray,
    v: np.ndarray,
    i_curr: np.ndarray,
    temp: np.ndarray,
    n_points: int = 120,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Uniformly resample a discharge curve onto ``n_points`` for fast vectorized ODE replay."""
    if len(t) <= n_points:
        return t, v, i_curr, temp
    t_grid = np.linspace(float(t[0]), float(t[-1]), n_points, dtype=np.float64)
    return (
        t_grid,
        np.interp(t_grid, t, v),
        np.interp(t_grid, t, i_curr),
        np.interp(t_grid, t, temp),
    )


def load_nasa_cell(
    cell_id: str,
    cache_dir: Path | str = Path("data/cache"),
    *,
    resample_points: int = 120,
    v_cutoff: float = 2.5,
) -> list[BatteryCycle]:
    """Load all discharge cycles for ``cell_id`` from ``<cache_dir>/<cell_id>.mat``."""
    mat_path = Path(cache_dir) / f"{cell_id}.mat"
    if not mat_path.exists():
        raise FileNotFoundError(
            f"NASA battery file not found: {mat_path}\n"
            f"Run `python -c \"from data.nasa_battery import download_nasa_battery; "
            f"download_nasa_battery()\"` on an online terminal, or drop {cell_id}.mat into "
            f"{Path(cache_dir).resolve()}"
        )

    mat = loadmat(str(mat_path))
    if cell_id not in mat:
        # Fallback: pick first non-dunder key
        keys = [k for k in mat if not k.startswith("__")]
        if not keys:
            raise ValueError(f"No data structs found in {mat_path}")
        root = mat[keys[0]]
    else:
        root = mat[cell_id]

    cycles_raw = root["cycle"][0, 0][0]
    discharge_cycles: list[BatteryCycle] = []
    prev_end_dt: dt.datetime | None = None
    disch_idx = 0

    for entry in cycles_raw:
        c_type = str(entry["type"][0]).strip().lower()
        t_amb = float(np.asarray(entry["ambient_temperature"]).ravel()[0])
        c_dt = _matlab_time_to_datetime(entry["time"])
        data = entry["data"][0, 0]

        if c_type == "discharge":
            disch_idx += 1
            t_raw = np.asarray(data["Time"]).ravel().astype(np.float64)
            v_raw = np.asarray(data["Voltage_measured"]).ravel().astype(np.float64)
            # NASA PCoE records discharge current as negative (~ -2.0 A); store magnitude >= 0
            i_raw = np.abs(np.asarray(data["Current_measured"]).ravel().astype(np.float64))
            temp_raw = np.asarray(data["Temperature_measured"]).ravel().astype(np.float64)
            cap_arr = np.asarray(data["Capacity"]).ravel()
            cap_ah = float(cap_arr[0]) if len(cap_arr) > 0 and np.isfinite(cap_arr[0]) else 0.0

            # Trim post-cutoff relaxation tail (where load drops to ~0 A or V hits cutoff)
            active_mask = (i_raw > 0.25) & (v_raw >= v_cutoff)
            if int(np.sum(active_mask)) < 15:
                if c_dt is not None and len(t_raw) > 0:
                    prev_end_dt = c_dt + dt.timedelta(seconds=float(t_raw[-1]))
                continue

            last_active = int(np.flatnonzero(active_mask)[-1]) + 1
            t_trim = t_raw[:last_active] - t_raw[0]
            v_trim = v_raw[:last_active]
            i_trim = i_raw[:last_active]
            temp_trim = temp_raw[:last_active]

            # Ensure strictly increasing timestamps
            keep = np.concatenate(([True], np.diff(t_trim) > 1e-6))
            t_trim, v_trim, i_trim, temp_trim = (
                t_trim[keep],
                v_trim[keep],
                i_trim[keep],
                temp_trim[keep],
            )
            if cap_ah <= 0.0:
                cap_ah = float(np.trapezoid(i_trim, t_trim) / 3600.0)

            rest_s = 0.0
            if prev_end_dt is not None and c_dt is not None:
                rest_s = max(0.0, (c_dt - prev_end_dt).total_seconds())

            if resample_points > 0:
                t_trim, v_trim, i_trim, temp_trim = _resample_cycle(
                    t_trim, v_trim, i_trim, temp_trim, n_points=resample_points
                )

            discharge_cycles.append(
                BatteryCycle(
                    cell_id=cell_id,
                    cycle_idx=disch_idx,
                    time_s=t_trim,
                    voltage_v=v_trim,
                    current_a=i_trim,
                    temperature_c=temp_trim,
                    capacity_ah=cap_ah,
                    rest_time_s=rest_s,
                    t_amb_c=t_amb,
                    source="nasa_pcoe",
                )
            )

        # Track end timestamp of every cycle (charge/impedance/discharge) for true idle rest time
        if c_dt is not None:
            dur = 0.0
            if "Time" in data.dtype.names:
                t_any = np.asarray(data["Time"]).ravel()
                if len(t_any) > 0:
                    dur = float(t_any[-1])
            prev_end_dt = c_dt + dt.timedelta(seconds=max(0.0, dur))

    if not discharge_cycles:
        raise ValueError(f"No valid discharge cycles extracted from {mat_path}")
    return discharge_cycles


def generate_synthetic_battery_cell(
    cell_id: str = "SYNTH_B0005",
    *,
    num_cycles: int = 160,
    q_nom_ah: float = 1.86,
    r0_ref_ohm: float = 0.085,
    arrhenius_alpha: float = 1800.0,
    sei_kq: float = 0.0022,
    sei_kr: float = 0.0045,
    rest_k: float = 0.018,
    noise_scale: float = 1.0,
    seed: int = 42,
) -> list[BatteryCycle]:
    """Generate a realistic synthetic 18650 Li-ion aging dataset STRICTLY for unit tests."""
    from envs.battery_ecm import BatteryECMSim, BatteryParams

    rng = np.random.default_rng(seed)
    sim = BatteryECMSim()
    true_params = BatteryParams(
        q_nom_ah=q_nom_ah,
        r0_ohm=r0_ref_ohm,
        r1_ohm=0.032,
        c1_f=900.0,
        c_th=48.0,
        h_th=0.042,
        arrhenius_alpha=arrhenius_alpha,
        sei_kq=sei_kq,
        sei_beta=0.92,
        sei_kr=sei_kr,
        rest_k=rest_k,
        rest_tau_s=3600.0,
    )

    cycles: list[BatteryCycle] = []
    for n in range(1, num_cycles + 1):
        # Occasional long idle rests (every ~20 cycles) mimic NASA PCoE weekend/overnight rests
        rest_s = float(rng.uniform(18000.0, 90000.0)) if (n % 20 == 0) else float(rng.uniform(900.0, 3600.0))
        q_eff = true_params.effective_capacity(n, rest_s)
        dur_s = max(1200.0, (q_eff / 2.0) * 3600.0 * 0.94)
        t_grid = np.linspace(0.0, dur_s, 100, dtype=np.float64)
        i_grid = np.full_like(t_grid, 2.0)

        stub = BatteryCycle(
            cell_id=cell_id,
            cycle_idx=n,
            time_s=t_grid,
            voltage_v=np.full_like(t_grid, 3.7),
            current_a=i_grid,
            temperature_c=np.full_like(t_grid, 24.0),
            capacity_ah=q_eff,
            rest_time_s=rest_s,
            t_amb_c=24.0,
            source="synthetic_unit_test",
        )
        v_sim, temp_sim = sim.simulate_params(stub, true_params)

        v_noisy = v_sim + rng.normal(0.0, 0.004 * noise_scale, size=len(t_grid))
        temp_noisy = temp_sim + rng.normal(0.0, 0.08 * noise_scale, size=len(t_grid))

        cycles.append(
            BatteryCycle(
                cell_id=cell_id,
                cycle_idx=n,
                time_s=t_grid,
                voltage_v=v_noisy,
                current_a=i_grid,
                temperature_c=temp_noisy,
                capacity_ah=q_eff,
                rest_time_s=rest_s,
                t_amb_c=24.0,
                source="synthetic_unit_test",
            )
        )
    return cycles
