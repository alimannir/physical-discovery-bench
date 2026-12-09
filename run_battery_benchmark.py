#!/usr/bin/env python3
"""Sprint 2: 3-Way Real-World EV Battery Discovery & Zero-Shot Transfer Benchmark (NASA PCoE)."""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from agents.neural_residual import BoundedResidualMLP
from data.nasa_battery import (
    BatteryCycle,
    download_nasa_battery,
    generate_synthetic_battery_cell,
    load_nasa_cell,
)
from envs.battery_ecm import (
    BATTERY_ATOMIC_MECHANISMS,
    BATTERY_PAIRWISE_COMPOSITIONS,
    BatteryECMSim,
    BatteryFitResult,
    BatteryHypothesisName,
    BatteryPrediction,
    compute_battery_metrics,
    format_battery_hyp,
)


def _battery_ml_features(cycle: BatteryCycle) -> np.ndarray:
    """Build (T, 7) telemetry feature matrix for Pure ML & BoundedResidualMLP."""
    t = cycle.time_s.astype(np.float32)
    i_curr = cycle.current_a.astype(np.float32)
    dt = np.diff(t, prepend=t[0])
    ah_disch = np.cumsum(i_curr * dt) / 3600.0
    n_col = np.full_like(t, float(cycle.cycle_idx))
    rest_col = np.full_like(t, float(np.log1p(cycle.rest_time_s)))
    amb_col = np.full_like(t, float(cycle.t_amb_c))
    t0_col = np.full_like(t, float(cycle.temperature_c[0]))
    return np.column_stack([t, i_curr, ah_disch, n_col, rest_col, amb_col, t0_col])


class PureMLBatteryModel(nn.Module):
    """Baseline 2: Pure PyTorch MLP predicting [V(t), T(t)] directly from telemetry."""

    def __init__(self, in_dim: int = 7, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )
        self.register_buffer("x_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("x_std", torch.ones(in_dim, dtype=torch.float32))

    def set_norm(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.x_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.x_std.copy_(torch.as_tensor(np.maximum(std, 1e-4), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.x_mean) / self.x_std)

    def fit_cycles(self, cycles: list[BatteryCycle], *, epochs: int = 220, seed: int = 42) -> None:
        torch.manual_seed(seed)
        x_all = np.concatenate([_battery_ml_features(c) for c in cycles], axis=0)
        y_all = np.concatenate([c.state_matrix().astype(np.float32) for c in cycles], axis=0)
        self.set_norm(x_all.mean(axis=0), x_all.std(axis=0))

        x_t = torch.from_numpy(x_all)
        y_t = torch.from_numpy(y_all)
        scale = torch.tensor([0.05, 1.0], dtype=torch.float32)

        opt = torch.optim.AdamW(self.parameters(), lr=5e-3, weight_decay=2e-3)
        self.train()
        for _ in range(epochs):
            opt.zero_grad()
            pred = self.forward(x_t)
            loss = torch.mean(((pred - y_t) / scale) ** 2)
            loss.backward()
            opt.step()
        self.eval()

    def predict_cycle(self, cycle: BatteryCycle) -> BatteryPrediction:
        x_t = torch.from_numpy(_battery_ml_features(cycle))
        with torch.no_grad():
            out = self.forward(x_t).numpy().astype(np.float64)
        return BatteryPrediction(
            time_s=cycle.time_s,
            voltage_v=out[:, 0],
            temperature_c=out[:, 1],
            soc=np.zeros_like(cycle.time_s),
        )


class SysIDResidualBatteryModel:
    """Baseline 3: Standard SysID (H0_ecm) + unbounded PyTorch MLP trained on (reality - H0_ecm)."""

    def __init__(self, sim: BatteryECMSim) -> None:
        self.sim = sim
        self.mlp = PureMLBatteryModel(in_dim=7, hidden_dim=64)

    def fit_cycles(self, cycles: list[BatteryCycle], *, epochs: int = 220, seed: int = 42) -> None:
        torch.manual_seed(seed)
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for c in cycles:
            base = self.sim.simulate(None, c, "H0_ecm")
            xs.append(_battery_ml_features(c))
            ys.append((c.state_matrix() - base.state_matrix()).astype(np.float32))

        x_all = np.concatenate(xs, axis=0)
        y_all = np.concatenate(ys, axis=0)
        self.mlp.set_norm(x_all.mean(axis=0), x_all.std(axis=0))

        x_t = torch.from_numpy(x_all)
        y_t = torch.from_numpy(y_all)
        scale = torch.tensor([0.025, 2.0], dtype=torch.float32)

        opt = torch.optim.AdamW(self.mlp.parameters(), lr=4e-3, weight_decay=2e-3)
        self.mlp.train()
        for _ in range(epochs):
            opt.zero_grad()
            pred = self.mlp(x_t)
            loss = torch.mean(((pred - y_t) / scale) ** 2)
            loss.backward()
            opt.step()
        self.mlp.eval()

    def predict_cycle(self, cycle: BatteryCycle) -> BatteryPrediction:
        base = self.sim.simulate(None, cycle, "H0_ecm")
        x_t = torch.from_numpy(_battery_ml_features(cycle))
        with torch.no_grad():
            delta = self.mlp(x_t).numpy().astype(np.float64)
        return BatteryPrediction(
            time_s=base.time_s,
            voltage_v=base.voltage_v + delta[:, 0],
            temperature_c=base.temperature_c + delta[:, 1],
            soc=base.soc,
        )


@dataclass
class BatteryDiscoveryModel:
    """Baseline 3: 1-RC ECM + Autonomous Mechanism Discovery (H1/H2/H3, H1+H2) + BoundedResidualMLP."""

    sim: BatteryECMSim
    selected_hypotheses: tuple[BatteryHypothesisName, ...] = ("H0_ecm",)
    fitted_params: np.ndarray = None  # type: ignore[assignment]
    bounded_residual: BoundedResidualMLP | None = None
    status_flag: str = "H0_ecm"

    def __post_init__(self) -> None:
        if self.fitted_params is None:
            self.fitted_params = np.array([], dtype=np.float64)

    @staticmethod
    def _residual_cap() -> np.ndarray:
        # Strict 10-15% residual cap: <= 0.12 V voltage, <= 2.0 C temperature
        return np.array([0.12, 2.0], dtype=np.float32)

    def _train_battery_bounded_residual(
        self,
        hyps: tuple[BatteryHypothesisName, ...],
        params: np.ndarray,
        cycles: list[BatteryCycle],
        *,
        epochs: int = 140,
        seed: int = 42,
    ) -> BoundedResidualMLP:
        torch.manual_seed(seed)
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        gs: list[np.ndarray] = []
        for c in cycles:
            base = self.sim.simulate(None, c, hyps, params)
            xs.append(_battery_ml_features(c))
            ys.append((c.state_matrix() - base.state_matrix()).astype(np.float32))
            gs.append((c.current_a > 0.25).astype(np.float32))

        x_all = np.concatenate(xs, axis=0)
        y_all = np.concatenate(ys, axis=0)
        g_all = np.concatenate(gs, axis=0)

        model = BoundedResidualMLP(in_dim=7, hidden_dim=32, out_dim=2, cap=self._residual_cap())
        model.set_norm(x_all.mean(axis=0), x_all.std(axis=0))

        x_t = torch.from_numpy(x_all)
        y_t = torch.from_numpy(y_all)
        g_t = torch.from_numpy(g_all)
        scale = torch.tensor([0.05, 1.0], dtype=torch.float32)

        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=5e-3)
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            pred = model(x_t, g_t)
            loss = torch.mean(((pred - y_t) / scale) ** 2)
            loss.backward()
            opt.step()
        model.eval()
        return model

    def _predict_with_res(
        self,
        hyps: tuple[BatteryHypothesisName, ...],
        params: np.ndarray,
        res_model: BoundedResidualMLP | None,
        cycle: BatteryCycle,
    ) -> BatteryPrediction:
        base = self.sim.simulate(None, cycle, hyps, params)
        if res_model is None:
            return base
        x_t = torch.from_numpy(_battery_ml_features(cycle))
        g_t = torch.from_numpy((cycle.current_a > 0.25).astype(np.float32))
        with torch.no_grad():
            delta = res_model(x_t, g_t).numpy().astype(np.float64)
        return BatteryPrediction(
            time_s=base.time_s,
            voltage_v=base.voltage_v + delta[:, 0],
            temperature_c=base.temperature_c + delta[:, 1],
            soc=base.soc,
        )

    def discover(self, train_cycles: list[BatteryCycle], *, seed: int = 42) -> None:
        """Run chronological early-cycle fit/val split for BIC mechanism selection + Stage 3 residual."""
        # Chronological split: first 70% fit, last 30% held-out validation (tests forward aging!)
        split_idx = max(4, round(len(train_cycles) * 0.70))
        fit_c = train_cycles[:split_idx]
        val_c = train_cycles[split_idx:]
        n_val_obs = max(1, sum(c.n_steps for c in val_c))

        # Fit base H0_ecm strictly on early cycles (Cycles 1..10) so aging drift isn't absorbed into Q0
        self.sim.fit_base_h0(fit_c[: max(3, min(10, len(fit_c)))], maxfev=120)

        h0_val = self.sim.evaluate(None, val_c, val_c, "H0_ecm")
        h0_bic = float(n_val_obs * np.log(max(h0_val**2, 1e-12)))

        # Stage 1: Atomic mechanisms (H1_arrhenius_r0, H2_sei_degradation, H3_rest_regeneration)
        atomic_fits: dict[BatteryHypothesisName, BatteryFitResult] = {}
        best_hyps: tuple[BatteryHypothesisName, ...] = ("H0_ecm",)
        best_val = h0_val
        best_bic = h0_bic

        for hyp in BATTERY_ATOMIC_MECHANISMS:
            fit_res = self.sim.fit_mechanism(None, hyp, fit_c, fit_c, maxfev=80)
            atomic_fits[hyp] = fit_res
            val_loss = self.sim.evaluate(None, val_c, val_c, hyp, fit_res.params)
            k = self.sim.num_params(hyp)
            val_bic = float(n_val_obs * np.log(max(val_loss**2, 1e-12)) + k * np.log(n_val_obs))
            if val_loss < 0.94 * h0_val and val_bic < best_bic - 5.0:
                best_hyps = (hyp,)
                best_val = val_loss
                best_bic = val_bic

        # Stage 2: Pairwise composition (H1+H2, H1+H3, H2+H3) if residual remains meaningful
        if best_val > 0.35:
            for pair in BATTERY_PAIRWISE_COMPOSITIONS:
                h1, h2 = pair
                comp_fit = self.sim.fit_composite_mechanism(
                    None,
                    pair,
                    fit_c,
                    fit_c,
                    init_p1=atomic_fits[h1].params,
                    init_p2=atomic_fits[h2].params,
                    maxfev=110,
                )
                val_loss = self.sim.evaluate(None, val_c, val_c, pair, comp_fit.params)
                k = self.sim.num_params(pair)
                val_bic = float(
                    n_val_obs * np.log(max(val_loss**2, 1e-12)) + k * np.log(n_val_obs)
                )
                if val_loss < 0.94 * best_val and val_bic < best_bic - 5.0:
                    best_hyps = pair
                    best_val = val_loss
                    best_bic = val_bic

        # Refit winning physical hypothesis on all training cycles
        if best_hyps != ("H0_ecm",):
            if len(best_hyps) == 2:
                h1, h2 = best_hyps
                final_fit = self.sim.fit_composite_mechanism(
                    None,
                    (h1, h2),
                    train_cycles,
                    train_cycles,
                    init_p1=atomic_fits[h1].params,
                    init_p2=atomic_fits[h2].params,
                    maxfev=120,
                )
            else:
                final_fit = self.sim.fit_mechanism(
                    None, best_hyps, train_cycles, train_cycles, maxfev=95
                )
            self.selected_hypotheses = best_hyps
            self.fitted_params = final_fit.params
            self.status_flag = f"promoted -> {format_battery_hyp(best_hyps)}"

            # Stage 3: Attach BoundedResidualMLP ONLY if it improves held-out val by > 5%
            base_fit_p = (
                atomic_fits[best_hyps[0]].params
                if len(best_hyps) == 1
                else self.sim.fit_composite_mechanism(
                    None,
                    (best_hyps[0], best_hyps[1]),
                    fit_c,
                    fit_c,
                    init_p1=atomic_fits[best_hyps[0]].params,
                    init_p2=atomic_fits[best_hyps[1]].params,
                    maxfev=80,
                ).params
            )
            cand_res = self._train_battery_bounded_residual(
                best_hyps, base_fit_p, fit_c, epochs=120, seed=seed
            )
            val_preds_res = [
                self._predict_with_res(best_hyps, base_fit_p, cand_res, c) for c in val_c
            ]
            res_val_loss, _, _ = compute_battery_metrics(val_preds_res, val_c)
            if res_val_loss < 0.95 * best_val:
                self.bounded_residual = self._train_battery_bounded_residual(
                    best_hyps, self.fitted_params, train_cycles, epochs=140, seed=seed + 1
                )
                self.status_flag += " + bounded_residual"
        else:
            # Stay strictly at H0_ecm with NO neural residual attached
            self.selected_hypotheses = ("H0_ecm",)
            self.fitted_params = np.array([], dtype=np.float64)
            self.bounded_residual = None
            self.status_flag = "H0_ecm (no extra rule promoted)"

    def predict_cycle(self, cycle: BatteryCycle) -> BatteryPrediction:
        return self._predict_with_res(
            self.selected_hypotheses, self.fitted_params, self.bounded_residual, cycle
        )


def _save_battery_plot(
    sample_late: BatteryCycle,
    late_preds: dict[str, BatteryPrediction],
    sample_cell2: BatteryCycle,
    cell2_preds: dict[str, BatteryPrediction],
    rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0), dpi=150)
    fig.suptitle(
        "Sprint 2: Real-World EV Battery Discovery Benchmark (Trained on B0005 Cycles 1–40)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    styles = {
        "1. Standard SysID (H0_ecm)": ("#64748b", "--", 1.6),
        "2. Pure ML (MLP)": ("#ef4444", ":", 1.5),
        "3. H0_ecm + MLP (SysID + Residual)": ("#f59e0b", "-.", 1.7),
        "4. Discovery Engine (ECM + Rules + Bounded Res)": ("#16a34a", "-", 2.1),
    }

    # Panel A: Late-life B0005 Voltage Curve
    ax1 = axes[0, 0]
    ax1.plot(sample_late.time_s / 60.0, sample_late.voltage_v, color="#0f172a", lw=2.3, label="Actual (GT)")
    for name, (col, ls, lw) in styles.items():
        p = late_preds[name]
        ax1.plot(p.time_s / 60.0, p.voltage_v, color=col, ls=ls, lw=lw, label=name.split("(")[0].strip())
    ax1.set_title(f"A. Late-Life Extrapolation — {sample_late.cell_id} Cycle {sample_late.cycle_idx} Voltage", loc="left")
    ax1.set_xlabel("Discharge Time (min)")
    ax1.set_ylabel("Terminal Voltage (V)")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8)

    # Panel B: Late-life B0005 Temperature Curve
    ax2 = axes[0, 1]
    ax2.plot(sample_late.time_s / 60.0, sample_late.temperature_c, color="#0f172a", lw=2.3, label="Actual (GT)")
    for name, (col, ls, lw) in styles.items():
        p = late_preds[name]
        ax2.plot(p.time_s / 60.0, p.temperature_c, color=col, ls=ls, lw=lw, label=name.split("(")[0].strip())
    ax2.set_title(f"B. Late-Life Extrapolation — {sample_late.cell_id} Cycle {sample_late.cycle_idx} Temperature", loc="left")
    ax2.set_xlabel("Discharge Time (min)")
    ax2.set_ylabel("Cell Temperature (°C)")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8)

    # Panel C: Zero-Shot Unseen Cell Voltage Curve
    ax3 = axes[1, 0]
    ax3.plot(sample_cell2.time_s / 60.0, sample_cell2.voltage_v, color="#0f172a", lw=2.3, label="Actual (GT)")
    for name, (col, ls, lw) in styles.items():
        p = cell2_preds[name]
        ax3.plot(p.time_s / 60.0, p.voltage_v, color=col, ls=ls, lw=lw, label=name.split("(")[0].strip())
    ax3.set_title(f"C. Zero-Shot Unseen Cell — {sample_cell2.cell_id} Cycle {sample_cell2.cycle_idx} Voltage", loc="left")
    ax3.set_xlabel("Discharge Time (min)")
    ax3.set_ylabel("Terminal Voltage (V)")
    ax3.grid(True, ls="--", alpha=0.35)
    ax3.legend(loc="lower left", fontsize=8)

    # Panel D: Voltage RMSE Comparison Bar Chart
    ax4 = axes[1, 1]
    regimes = ["B0005 Late-Life (100-168)", f"Zero-Shot ({sample_cell2.cell_id})"]
    regime_keys = ["late_life_b0005", "zero_shot_unseen_cell"]
    b_names = list(styles.keys())
    x = np.arange(len(regimes))
    w = 0.19
    for idx, b_name in enumerate(b_names):
        col = styles[b_name][0]
        vals = [
            next(r["voltage_rmse_v"] for r in rows if r["regime"] == rk and r["baseline"] == b_name)
            for rk in regime_keys
        ]
        offset = (idx - 1.5) * w
        bars = ax4.bar(x + offset, vals, w, color=col, alpha=0.9, label=b_name.split("(")[0].strip())
        for bar, v in zip(bars, vals, strict=True):
            ax4.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.01,
                f"{v:.3f}V",
                ha="center",
                fontsize=7.5,
                fontweight="bold",
            )
    ax4.set_xticks(x)
    ax4.set_xticklabels(regimes, fontsize=9)
    ax4.set_ylabel("Held-Out Voltage RMSE (V, lower is better)")
    ax4.set_title("D. Held-Out Voltage RMSE Summary", loc="left")
    ax4.grid(True, axis="y", ls="--", alpha=0.35)
    ax4.legend(loc="upper left", fontsize=8)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(output_path)
    plt.close(fig)


def run_battery_benchmark(
    *,
    cache_dir: Path = Path("data/cache"),
    results_dir: Path = Path("results"),
    transfer_cell: str = "B0006",
    synthetic_unit_test: bool = False,
) -> list[dict[str, Any]]:
    t0 = time.perf_counter()

    if synthetic_unit_test:
        c_b0005 = generate_synthetic_battery_cell("SYNTH_B0005", num_cycles=160, seed=42)
        c_transfer = generate_synthetic_battery_cell(
            "SYNTH_B0006",
            num_cycles=140,
            q_nom_ah=1.92,
            r0_ref_ohm=0.088,
            sei_kq=0.0024,
            seed=99,
        )
    else:
        download_nasa_battery(cache_dir, cells=("B0005", transfer_cell))
        c_b0005 = load_nasa_cell("B0005", cache_dir)
        c_transfer = load_nasa_cell(transfer_cell, cache_dir)

    # Strict regime split: Train on early B0005 cycles 1..40
    train_cycles = [c for c in c_b0005 if 1 <= c.cycle_idx <= 40]
    late_cycles = [c for c in c_b0005 if c.cycle_idx >= 100]
    if not late_cycles:
        late_cycles = c_b0005[max(1, len(c_b0005) // 2) :]
    # Subsample evaluation cycles evenly if large to keep plotting/eval crisp
    transfer_cycles = c_transfer[:: max(1, len(c_transfer) // 35)]

    # 1. Baseline 1: Standard System ID (constant H0_ecm fitted on Cycles 1-40)
    sysid_sim = BatteryECMSim()
    sysid_sim.fit_base_h0(train_cycles, maxfev=150)

    # 2. Baseline 2: Pure ML (PyTorch MLP trained on Cycles 1-40)
    ml_model = PureMLBatteryModel()
    ml_model.fit_cycles(train_cycles, epochs=220, seed=42)

    # 3. Baseline 3: H0_ecm + Unbounded MLP Residual (trained on reality - H0_ecm over Cycles 1-40)
    sysid_mlp = SysIDResidualBatteryModel(sim=sysid_sim)
    sysid_mlp.fit_cycles(train_cycles, epochs=220, seed=42)

    # 4. Baseline 4: Our Discovery Engine (H0_ecm + discovered rules + BoundedResidualMLP)
    disc_engine = BatteryDiscoveryModel(sim=BatteryECMSim())
    disc_engine.discover(train_cycles, seed=42)

    predictors = {
        "1. Standard SysID (H0_ecm)": lambda c: sysid_sim.simulate(None, c, "H0_ecm"),
        "2. Pure ML (MLP)": ml_model.predict_cycle,
        "3. H0_ecm + MLP (SysID + Residual)": sysid_mlp.predict_cycle,
        "4. Discovery Engine (ECM + Rules + Bounded Res)": disc_engine.predict_cycle,
    }

    rows: list[dict[str, Any]] = []
    for regime_key, eval_cycles in (
        ("late_life_b0005", late_cycles),
        ("zero_shot_unseen_cell", transfer_cycles),
    ):
        for b_name, fn in predictors.items():
            preds = [fn(c) for c in eval_cycles]
            comb, v_rmse, t_rmse = compute_battery_metrics(preds, eval_cycles)
            rows.append(
                {
                    "regime": regime_key,
                    "source": eval_cycles[0].source,
                    "cell_id": eval_cycles[0].cell_id,
                    "n_eval_cycles": len(eval_cycles),
                    "baseline": b_name,
                    "voltage_rmse_v": v_rmse,
                    "temp_rmse_c": t_rmse,
                    "combined_loss": comb,
                    "discovered_status": disc_engine.status_flag if "Discovery" in b_name else "—",
                }
            )

    # Save CSV
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "battery_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Save Plot (representative late-life cycle + unseen cell late cycle)
    sample_late = late_cycles[len(late_cycles) // 2]
    sample_cell2 = transfer_cycles[min(len(transfer_cycles) - 1, (len(transfer_cycles) * 2) // 3)]
    late_preds = {b: fn(sample_late) for b, fn in predictors.items()}
    cell2_preds = {b: fn(sample_cell2) for b, fn in predictors.items()}

    plot_path = results_dir / "battery_benchmark.png"
    _save_battery_plot(sample_late, late_preds, sample_cell2, cell2_preds, rows, plot_path)

    elapsed = time.perf_counter() - t0
    print(f"\n=== Sprint 2 Battery Benchmark Complete in {elapsed:.1f}s ===")
    print(f"  Data Source       : {c_b0005[0].source}")
    print(f"  Train Cycles      : {c_b0005[0].cell_id} ({len(train_cycles)} cycles: 1–40)")
    print(f"  Discovered Model  : {disc_engine.status_flag}\n")
    print("| Regime | Baseline | Voltage RMSE (V) | Temp RMSE (°C) | Combined Loss |")
    print("| :--- | :--- | :---: | :---: | :---: |")
    for r in rows:
        print(
            f"| `{r['regime']}` ({r['cell_id']}) | {r['baseline']} | "
            f"{r['voltage_rmse_v']:.4f} | {r['temp_rmse_c']:.3f} | {r['combined_loss']:.3f} |"
        )
    print(f"\nSaved CSV   -> {csv_path}")
    print(f"Saved Chart -> {plot_path}\n")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Sprint 2: NASA EV Battery Discovery Benchmark.")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--transfer-cell", type=str, default="B0006")
    parser.add_argument(
        "--synthetic-unit-test",
        action="store_true",
        help="Offline dry-run using synthetic battery data (for unit testing only).",
    )
    args = parser.parse_args()
    run_battery_benchmark(
        cache_dir=args.cache_dir,
        results_dir=args.results_dir,
        transfer_cell=args.transfer_cell,
        synthetic_unit_test=args.synthetic_unit_test,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
