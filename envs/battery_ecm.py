"""1-RC Battery Equivalent Circuit + Lumped Thermal Simulator implementing PhysicsSimulatorProtocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize

from data.nasa_battery import BatteryCycle

BatteryHypothesisName = Literal[
    "H0_ecm",
    "H1_arrhenius_r0",
    "H2_sei_degradation",
    "H3_rest_regeneration",
]

BatteryHypothesisSpec = BatteryHypothesisName | tuple[BatteryHypothesisName, ...]

BATTERY_ATOMIC_MECHANISMS: tuple[BatteryHypothesisName, ...] = (
    "H1_arrhenius_r0",
    "H2_sei_degradation",
    "H3_rest_regeneration",
)

BATTERY_PAIRWISE_COMPOSITIONS: tuple[tuple[BatteryHypothesisName, BatteryHypothesisName], ...] = (
    ("H1_arrhenius_r0", "H2_sei_degradation"),
    ("H1_arrhenius_r0", "H3_rest_regeneration"),
    ("H2_sei_degradation", "H3_rest_regeneration"),
)


def normalize_battery_hyp(hyp: BatteryHypothesisSpec) -> tuple[BatteryHypothesisName, ...]:
    if isinstance(hyp, str):
        return (hyp,)
    filtered = tuple(h for h in hyp if h != "H0_ecm")
    return filtered if filtered else ("H0_ecm",)


def format_battery_hyp(hyp: BatteryHypothesisSpec) -> str:
    return " + ".join(normalize_battery_hyp(hyp))


def ocv_from_soc(soc: np.ndarray | float) -> np.ndarray | float:
    """Smooth 18650 LiCoO2 Open-Circuit Voltage curve OCV(SOC) in Volts (2.65V -> 4.19V)."""
    s = np.clip(soc, 0.0, 1.0)
    # Realistic 18650 plateau + lower/upper exponential knees
    return (
        3.42
        + 0.72 * s
        - 0.28 * (s**2)
        + 0.33 * (s**3)
        - 0.78 * np.exp(-14.0 * s)
        + 0.04 * np.exp(-20.0 * (1.0 - s))
    )


@dataclass(frozen=True)
class BatteryParams:
    """Full parameter set for the 1-RC ECM + Thermal model and pluggable aging mechanisms."""

    # Base H0_ecm parameters (6)
    q_nom_ah: float = 1.85
    r0_ohm: float = 0.085
    r1_ohm: float = 0.030
    c1_f: float = 850.0
    c_th: float = 48.0
    h_th: float = 0.042
    # H1_arrhenius_r0 (1)
    arrhenius_alpha: float = 0.0  # K (typical 1000-3500 K)
    # H2_sei_degradation (3)
    sei_kq: float = 0.0  # fractional capacity fade coefficient
    sei_beta: float = 0.90  # power-law exponent (0.5 = sqrt(n) diffusion, ~1.0 = linear)
    sei_kr: float = 0.0  # fractional R0 growth per cycle
    # H3_rest_regeneration (2)
    rest_k: float = 0.0  # fractional capacity recovery scale
    rest_tau_s: float = 3600.0  # characteristic rest recovery time constant (s)

    def effective_capacity(self, cycle_idx: int, rest_time_s: float) -> float:
        """Compute effective usable capacity Q(n, t_rest) in Ah."""
        n = max(0, cycle_idx - 1)
        fade = max(0.35, 1.0 - self.sei_kq * (float(n) ** self.sei_beta))
        regen = self.rest_k * np.log1p(max(0.0, rest_time_s) / max(self.rest_tau_s, 60.0))
        return float(max(0.40, self.q_nom_ah * (fade + regen)))

    def effective_r0(self, temp_c: float, cycle_idx: int) -> float:
        """Compute effective internal resistance R0(T, n) in Ohms."""
        n = max(0, cycle_idx - 1)
        t_k = max(250.0, temp_c + 273.15)
        t_ref_k = 24.0 + 273.15
        arrh = float(np.exp(np.clip(self.arrhenius_alpha * (1.0 / t_k - 1.0 / t_ref_k), -2.5, 2.5)))
        sei_growth = 1.0 + self.sei_kr * float(n)
        return float(np.clip(self.r0_ohm * arrh * sei_growth, 0.005, 1.5))


@dataclass(frozen=True)
class BatteryPrediction:
    """Simulated voltage and temperature trajectory for a single discharge cycle."""

    time_s: np.ndarray
    voltage_v: np.ndarray
    temperature_c: np.ndarray
    soc: np.ndarray

    def state_matrix(self) -> np.ndarray:
        return np.column_stack([self.voltage_v, self.temperature_c])


@dataclass(frozen=True)
class BatteryFitResult:
    """Result of fitting H0_ecm or an augmented battery hypothesis."""

    hypothesis: tuple[BatteryHypothesisName, ...]
    params: np.ndarray
    num_params: int
    train_loss: float
    voltage_rmse_v: float
    temp_rmse_c: float
    bic: float


def compute_battery_metrics(
    preds: list[BatteryPrediction],
    targets: list[BatteryCycle],
) -> tuple[float, float, float]:
    """Return ``(combined_loss, voltage_rmse_v, temp_rmse_c)`` across a list of cycles."""
    v_sq: list[np.ndarray] = []
    t_sq: list[np.ndarray] = []
    for p, y in zip(preds, targets, strict=True):
        v_sq.append((p.voltage_v - y.voltage_v) ** 2)
        t_sq.append((p.temperature_c - y.temperature_c) ** 2)
    v_rmse = float(np.sqrt(np.mean(np.concatenate(v_sq))))
    t_rmse = float(np.sqrt(np.mean(np.concatenate(t_sq))))
    # Balanced combined score: 25 mV voltage error <-> 2.0 C thermal error (equal early-cycle weight)
    combined = float(np.sqrt((v_rmse / 0.025) ** 2 + (t_rmse / 2.0) ** 2))
    return combined, v_rmse, t_rmse


class BatteryECMSim:
    """Fast 1-RC Equivalent Circuit + Thermal simulator conforming to PhysicsSimulatorProtocol."""

    def __init__(self, base_params: BatteryParams | None = None) -> None:
        self._base_params = base_params or BatteryParams()
        self._ocv_soc_grid: np.ndarray | None = None
        self._ocv_v_grid: np.ndarray | None = None

    @property
    def base_params(self) -> BatteryParams:
        return self._base_params

    def set_base_params(self, params: BatteryParams) -> None:
        self._base_params = params

    def calibrate_ocv_from_cycle(self, ref_cycle: BatteryCycle, r0_est: float = 0.085) -> None:
        """Calibrate empirical OCV(SOC) lookup curve strictly from a single early cycle (Cycle 1)."""
        dt = np.diff(ref_cycle.time_s, prepend=ref_cycle.time_s[0])
        ah = np.cumsum(ref_cycle.current_a * dt) / 3600.0
        q_ref = max(ref_cycle.capacity_ah, float(ah[-1]) + 1e-4)
        soc = np.clip(1.0 - ah / q_ref, 0.0, 1.0)
        ocv_est = ref_cycle.voltage_v + ref_cycle.current_a * r0_est
        # Sort by ascending SOC for np.interp
        order = np.argsort(soc)
        self._ocv_soc_grid = soc[order]
        self._ocv_v_grid = ocv_est[order]

    def _eval_ocv(self, soc: float) -> float:
        if self._ocv_soc_grid is not None and self._ocv_v_grid is not None:
            return float(np.interp(np.clip(soc, 0.0, 1.0), self._ocv_soc_grid, self._ocv_v_grid))
        return float(ocv_from_soc(soc))

    @staticmethod
    def _mech_num_params(h: BatteryHypothesisName) -> int:
        return {
            "H0_ecm": 0,
            "H1_arrhenius_r0": 1,
            "H2_sei_degradation": 3,
            "H3_rest_regeneration": 2,
        }[h]

    @classmethod
    def num_params(cls, hypothesis: Any) -> int:
        return sum(cls._mech_num_params(h) for h in normalize_battery_hyp(hypothesis))

    @classmethod
    def default_params(cls, hypothesis: Any) -> np.ndarray:
        parts: list[np.ndarray] = []
        for h in normalize_battery_hyp(hypothesis):
            if h == "H0_ecm":
                continue
            elif h == "H1_arrhenius_r0":
                parts.append(np.array([1500.0], dtype=np.float64))
            elif h == "H2_sei_degradation":
                parts.append(np.array([0.0020, 0.90, 0.0040], dtype=np.float64))
            elif h == "H3_rest_regeneration":
                parts.append(np.array([0.015, 3600.0], dtype=np.float64))
            else:
                raise ValueError(f"Unknown battery hypothesis: {h}")
        return np.concatenate(parts) if parts else np.array([], dtype=np.float64)

    @classmethod
    def _bounds_for(cls, hypothesis: BatteryHypothesisSpec) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for h in normalize_battery_hyp(hypothesis):
            if h == "H0_ecm":
                continue
            elif h == "H1_arrhenius_r0":
                out.append((0.0, 5000.0))
            elif h == "H2_sei_degradation":
                out.extend([(0.0, 0.025), (0.35, 1.35), (0.0, 0.030)])
            elif h == "H3_rest_regeneration":
                out.extend([(0.0, 0.08), (300.0, 36000.0)])
        return out

    def params_to_struct(
        self,
        hypothesis: BatteryHypothesisSpec,
        params: np.ndarray | None,
    ) -> BatteryParams:
        """Overlay fitted mechanism parameters onto the base H0_ecm BatteryParams."""
        b = self._base_params
        arrh = 0.0
        sei_kq, sei_beta, sei_kr = 0.0, 0.90, 0.0
        rest_k, rest_tau = 0.0, 3600.0

        p = np.array([], dtype=np.float64) if params is None else params
        offset = 0
        for h in normalize_battery_hyp(hypothesis):
            k = self._mech_num_params(h)
            seg = p[offset : offset + k]
            offset += k
            if h == "H1_arrhenius_r0" and len(seg) == 1:
                arrh = float(np.clip(seg[0], 0.0, 5000.0))
            elif h == "H2_sei_degradation" and len(seg) == 3:
                sei_kq = float(np.clip(seg[0], 0.0, 0.025))
                sei_beta = float(np.clip(seg[1], 0.35, 1.35))
                sei_kr = float(np.clip(seg[2], 0.0, 0.030))
            elif h == "H3_rest_regeneration" and len(seg) == 2:
                rest_k = float(np.clip(seg[0], 0.0, 0.08))
                rest_tau = float(np.clip(seg[1], 300.0, 36000.0))

        return BatteryParams(
            q_nom_ah=b.q_nom_ah,
            r0_ohm=b.r0_ohm,
            r1_ohm=b.r1_ohm,
            c1_f=b.c1_f,
            c_th=b.c_th,
            h_th=b.h_th,
            arrhenius_alpha=arrh,
            sei_kq=sei_kq,
            sei_beta=sei_beta,
            sei_kr=sei_kr,
            rest_k=rest_k,
            rest_tau_s=rest_tau,
        )

    def simulate_params(
        self,
        cycle: BatteryCycle,
        bp: BatteryParams,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Integrate the 1-RC ECM + Lumped Thermal ODE for one discharge cycle."""
        t = cycle.time_s
        i_arr = cycle.current_a
        n_steps = len(t)
        q_eff = bp.effective_capacity(cycle.cycle_idx, cycle.rest_time_s)
        tau_rc = max(1.0, bp.r1_ohm * bp.c1_f)

        v_out = np.zeros(n_steps, dtype=np.float64)
        temp_out = np.zeros(n_steps, dtype=np.float64)

        soc = 1.0
        v_rc = 0.0
        temp_c = float(cycle.temperature_c[0]) if len(cycle.temperature_c) > 0 else cycle.t_amb_c

        for k in range(n_steps):
            ik = float(i_arr[k])
            r0_eff = bp.effective_r0(temp_c, cycle.cycle_idx)
            v_out[k] = self._eval_ocv(soc) - ik * r0_eff - v_rc
            temp_out[k] = temp_c

            if k + 1 < n_steps:
                dt = max(1e-3, float(t[k + 1] - t[k]))
                # Exact exponential integration for V_rc (unconditionally stable for any dt!)
                exp_rc = float(np.exp(-dt / tau_rc))
                v_rc = v_rc * exp_rc + ik * bp.r1_ohm * (1.0 - exp_rc)

                # SOC depletion
                soc = max(0.0, soc - (ik * dt) / (3600.0 * q_eff))

                # Exact exponential integration for lumped thermal ODE: C_th dT/dt = I^2 R0 - h (T - T_amb)
                tau_th = max(1.0, bp.c_th / max(bp.h_th, 1e-4))
                t_eq = cycle.t_amb_c + (ik * ik * r0_eff) / max(bp.h_th, 1e-4)
                exp_th = float(np.exp(-dt / tau_th))
                temp_c = t_eq + (temp_c - t_eq) * exp_th

        return v_out, temp_out

    def simulate(
        self,
        spec: Any,
        action: Any,
        hypothesis: Any = "H0_ecm",
        params: np.ndarray | None = None,
    ) -> BatteryPrediction:
        """Simulate a single ``BatteryCycle`` (passed as ``action``) under ``hypothesis``."""
        cycle: BatteryCycle = action
        bp = self.params_to_struct(hypothesis, params)
        v_out, temp_out = self.simulate_params(cycle, bp)
        q_eff = bp.effective_capacity(cycle.cycle_idx, cycle.rest_time_s)
        dt = np.diff(cycle.time_s, prepend=cycle.time_s[0])
        soc_arr = np.clip(1.0 - np.cumsum(cycle.current_a * dt) / (3600.0 * q_eff), 0.0, 1.0)
        return BatteryPrediction(
            time_s=cycle.time_s,
            voltage_v=v_out,
            temperature_c=temp_out,
            soc=soc_arr,
        )

    def evaluate(
        self,
        spec: Any,
        actions: list[Any],
        targets: list[Any],
        hypothesis: Any = "H0_ecm",
        params: np.ndarray | None = None,
    ) -> float:
        preds = [self.simulate(spec, c, hypothesis, params) for c in actions]
        combined, _, _ = compute_battery_metrics(preds, targets)
        return combined

    def fit_base_h0(
        self,
        cycles: list[BatteryCycle],
        *,
        maxfev: int = 120,
    ) -> BatteryParams:
        """Standard System ID: calibrate Cycle-1 OCV(SOC) & fit constant H0_ecm parameters."""
        # Anchor OCV(SOC) strictly on the earliest training cycle (zero future leakage)
        self.calibrate_ocv_from_cycle(cycles[0], r0_est=0.085)
        q_init = float(np.clip(cycles[0].capacity_ah, 0.8, 3.0))
        x0 = np.array([q_init, 0.085, 0.025, 850.0, 48.0, 0.042], dtype=np.float64)
        bounds = [
            (0.80, 2.80),
            (0.015, 0.40),
            (0.005, 0.25),
            (100.0, 5000.0),
            (15.0, 150.0),
            (0.010, 0.20),
        ]

        def _loss(x: np.ndarray) -> float:
            bp = BatteryParams(
                q_nom_ah=float(x[0]),
                r0_ohm=float(x[1]),
                r1_ohm=float(x[2]),
                c1_f=float(x[3]),
                c_th=float(x[4]),
                h_th=float(x[5]),
            )
            preds = []
            for c in cycles:
                v, temp = self.simulate_params(c, bp)
                preds.append(BatteryPrediction(c.time_s, v, temp, np.zeros_like(v)))
            combined, _, _ = compute_battery_metrics(preds, cycles)
            return combined

        res = minimize(
            _loss,
            x0,
            method="Powell",
            bounds=bounds,
            options={"maxfev": maxfev, "ftol": 1e-3, "xtol": 1e-3},
        )
        opt = BatteryParams(
            q_nom_ah=float(res.x[0]),
            r0_ohm=float(res.x[1]),
            r1_ohm=float(res.x[2]),
            c1_f=float(res.x[3]),
            c_th=float(res.x[4]),
            h_th=float(res.x[5]),
        )
        self._base_params = opt
        return opt

    def fit_mechanism(
        self,
        spec: Any,
        hypothesis: Any,
        actions: list[Any],
        targets: list[Any],
        *,
        maxfev: int = 80,
    ) -> BatteryFitResult:
        """Fit a single or composite battery aging mechanism on top of base H0_ecm."""
        hyp_tuple = normalize_battery_hyp(hypothesis)
        if len(hyp_tuple) == 2:
            return self.fit_composite_mechanism(
                spec, (hyp_tuple[0], hyp_tuple[1]), actions, targets, maxfev=maxfev
            )

        k = self.num_params(hyp_tuple)
        n_obs = max(1, sum(c.n_steps for c in targets))

        if hyp_tuple == ("H0_ecm",):
            preds = [self.simulate(spec, c, "H0_ecm") for c in actions]
            comb, v_rmse, t_rmse = compute_battery_metrics(preds, targets)
            bic = float(n_obs * np.log(max(comb * comb, 1e-12)))
            return BatteryFitResult(hyp_tuple, np.array([], dtype=np.float64), 0, comb, v_rmse, t_rmse, bic)

        x0 = self.default_params(hyp_tuple)
        bounds = self._bounds_for(hyp_tuple)

        def _loss(x: np.ndarray) -> float:
            return self.evaluate(spec, actions, targets, hyp_tuple, x)

        res = minimize(
            _loss,
            x0,
            method="Powell",
            bounds=bounds,
            options={"maxfev": maxfev, "ftol": 1e-3, "xtol": 1e-3},
        )
        opt_x = np.asarray(res.x, dtype=np.float64)
        preds = [self.simulate(spec, c, hyp_tuple, opt_x) for c in actions]
        comb, v_rmse, t_rmse = compute_battery_metrics(preds, targets)
        bic = float(n_obs * np.log(max(comb * comb, 1e-12)) + k * np.log(n_obs))
        return BatteryFitResult(hyp_tuple, opt_x, k, comb, v_rmse, t_rmse, bic)

    def fit_composite_mechanism(
        self,
        spec: Any,
        pair: tuple[Any, Any],
        actions: list[Any],
        targets: list[Any],
        *,
        init_p1: np.ndarray | None = None,
        init_p2: np.ndarray | None = None,
        maxfev: int = 110,
    ) -> BatteryFitResult:
        """Jointly fit a pairwise battery mechanism composition (e.g. H1_arrhenius + H2_sei)."""
        h1, h2 = pair[0], pair[1]
        hyp_tuple = (h1, h2)
        k = self.num_params(hyp_tuple)
        n_obs = max(1, sum(c.n_steps for c in targets))

        p1 = init_p1 if init_p1 is not None else self.default_params(h1)
        p2 = init_p2 if init_p2 is not None else self.default_params(h2)
        x0 = np.concatenate([p1, p2]).astype(np.float64)
        bounds = self._bounds_for(hyp_tuple)

        def _loss(x: np.ndarray) -> float:
            return self.evaluate(spec, actions, targets, hyp_tuple, x)

        res = minimize(
            _loss,
            x0,
            method="Powell",
            bounds=bounds,
            options={"maxfev": maxfev, "ftol": 1e-3, "xtol": 1e-3},
        )
        opt_x = np.asarray(res.x, dtype=np.float64)
        preds = [self.simulate(spec, c, hyp_tuple, opt_x) for c in actions]
        comb, v_rmse, t_rmse = compute_battery_metrics(preds, targets)
        bic = float(n_obs * np.log(max(comb * comb, 1e-12)) + k * np.log(n_obs))
        return BatteryFitResult(hyp_tuple, opt_x, k, comb, v_rmse, t_rmse, bic)


def get_safe_advisor_protocols(
    *,
    cycle_idx: int = 80,
    n_points: int = 120,
) -> list[Any]:
    """Return 5 safe, human-executable 18650 desk-rig diagnostic protocols for Advisor Mode."""
    from advisor import TestProtocol

    def _make_cycle(
        name: str,
        dur_s: float,
        i_profile: np.ndarray,
        rest_s: float,
        t_amb_c: float,
    ) -> BatteryCycle:
        t_grid = np.linspace(0.0, dur_s, len(i_profile), dtype=np.float64)
        return BatteryCycle(
            cell_id=f"PROTOCOL_{name}",
            cycle_idx=cycle_idx,
            time_s=t_grid,
            voltage_v=np.full(len(t_grid), 4.15, dtype=np.float64),
            current_a=i_profile.astype(np.float64),
            temperature_c=np.full(len(t_grid), t_amb_c, dtype=np.float64),
            capacity_ah=1.60,
            rest_time_s=rest_s,
            t_amb_c=t_amb_c,
            source="advisor_protocol",
        )

    # 1. Short 1A baseline (5 min, gentle room temp)
    p1 = TestProtocol(
        name="short_1A_baseline",
        description="Discharge at constant 1.0 A for 5 min at 24°C ambient (30 min prior rest).",
        control_inputs=_make_cycle(
            "short_1A_baseline", 300.0, np.full(n_points, 1.0), rest_s=1800.0, t_amb_c=24.0
        ),
        cost_or_duration=0.5,
    )

    # 2. Rest-then-2A pulse (24h idle rest + 25 min 2.0 A discharge)
    p2 = TestProtocol(
        name="rest_then_2A_pulse",
        description="Rest cell idle for 24 h, then discharge at 2.0 A for 25 min at 24°C ambient.",
        control_inputs=_make_cycle(
            "rest_then_2A_pulse", 1500.0, np.full(n_points, 2.0), rest_s=86400.0, t_amb_c=24.0
        ),
        cost_or_duration=4.0,
    )

    # 3. High-rate 2.5A pulse (25 min @ 2.5 A — strong I^2 R0 self-heating & deep SOC knee)
    p3 = TestProtocol(
        name="high_rate_2_5A_pulse",
        description="Discharge at high-rate 2.5 A for 25 min at 24°C ambient (safe 1.25C desk load).",
        control_inputs=_make_cycle(
            "high_rate_2_5A_pulse", 1500.0, np.full(n_points, 2.5), rest_s=1800.0, t_amb_c=24.0
        ),
        cost_or_duration=1.5,
    )

    # 4. Ambient cool pulse (2.0 A for 25 min at cool 10°C ambient — excites Arrhenius R0(T))
    p4 = TestProtocol(
        name="ambient_cool_pulse",
        description="Pre-cool cell to 10°C ambient, then discharge at 2.0 A for 25 min.",
        control_inputs=_make_cycle(
            "ambient_cool_pulse", 1500.0, np.full(n_points, 2.0), rest_s=1800.0, t_amb_c=10.0
        ),
        cost_or_duration=2.5,
    )

    # 5. Multi-step dynamic load (0.5 A -> 2.5 A -> 0.5 A -> 2.0 A over 20 min)
    step_i = np.concatenate(
        [
            np.full(n_points // 4, 0.5),
            np.full(n_points // 4, 2.5),
            np.full(n_points // 4, 0.5),
            np.full(n_points - 3 * (n_points // 4), 2.0),
        ]
    )
    p5 = TestProtocol(
        name="multi_step_load",
        description="Run stepped load (0.5 A -> 2.5 A -> 0.5 A -> 2.0 A) over 20 min at 24°C.",
        control_inputs=_make_cycle(
            "multi_step_load", 1200.0, step_i, rest_s=1800.0, t_amb_c=24.0
        ),
        cost_or_duration=1.2,
    )

    return [p1, p2, p3, p4, p5]
