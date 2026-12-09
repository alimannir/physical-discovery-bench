#!/usr/bin/env python3
"""Advisor Mode Demo on real NASA B0005: prescribes the surgical test to disambiguate H1 vs H2."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from advisor import CandidateHypothesis, prescribe_surgical_test
from data.nasa_battery import load_nasa_cell
from envs.battery_ecm import BatteryECMSim, get_safe_advisor_protocols


def run_battery_advisor_demo(
    *,
    cache_dir: Path = Path("data/cache"),
    results_dir: Path = Path("results"),
) -> None:
    cycles = load_nasa_cell("B0005", cache_dir=cache_dir)
    early_cycles = [c for c in cycles if 1 <= c.cycle_idx <= 40]

    # Fit base H0_ecm on early Cycles 1..10, then fit competing H1 (Arrhenius) & H2 (SEI) on 1..40
    sim = BatteryECMSim()
    sim.fit_base_h0(early_cycles[:10], maxfev=120)

    fit_h1 = sim.fit_mechanism(None, "H1_arrhenius_r0", early_cycles, early_cycles, maxfev=80)
    fit_h2 = sim.fit_mechanism(None, "H2_sei_degradation", early_cycles, early_cycles, maxfev=80)

    candidates = [
        CandidateHypothesis(
            name="H1_arrhenius_r0",
            hypothesis="H1_arrhenius_r0",
            params=fit_h1.params,
            bic=fit_h1.bic,
        ),
        CandidateHypothesis(
            name="H2_sei_degradation",
            hypothesis="H2_sei_degradation",
            params=fit_h2.params,
            bic=fit_h2.bic,
        ),
    ]

    protocols = get_safe_advisor_protocols(cycle_idx=80)
    prescription = prescribe_surgical_test(
        sim,
        candidates,
        protocols,
        observable_scales=[0.025, 2.0],
        observable_names=["V", "T"],
        observable_units=["V", "°C"],
        cost_weight=0.05,
    )

    print("\n=== Advisor Mode: Ranked Safe 18650 Diagnostic Protocols (H1 vs H2) ===\n")
    print("| Rank | Protocol | Raw Divergence | Cost/Dur | Disambiguation Score | Peak Time (s) |")
    print("| :---: | :--- | :---: | :---: | :---: | :---: |")
    for rank, s in enumerate(prescription.all_protocol_scores, start=1):
        print(
            f"| {rank} | `{s.protocol_name}` | {s.raw_divergence:.3f} | "
            f"{s.cost_or_duration:.1f} | **{s.disambiguation_score:.3f}** | {s.t_peak:.1f} |"
        )

    print("\n=== Surgical Test Prescription ===")
    print(f"  Recommended Protocol : {prescription.recommended_protocol_name}")
    print(f"  Instruction          : {prescription.instruction}")
    print(f"  Disambiguation Score : {prescription.disambiguation_score:.3f}")
    print(f"  Predictions @ t={prescription.t_peak:.1f}s:")
    for h_name, obs in prescription.competing_hypotheses.items():
        print(f"    - {h_name}: V = {obs['V']:.3f} V, T = {obs['T']:.2f} °C")
    print(f"  Falsification Rule   : {prescription.falsification_rule}\n")

    # Render comparison plot showing where H1 and H2 diverge most on the recommended protocol
    best_proto = next(p for p in protocols if p.name == prescription.recommended_protocol_name)
    pred_h1 = sim.simulate(None, best_proto.control_inputs, "H1_arrhenius_r0", fit_h1.params)
    pred_h2 = sim.simulate(None, best_proto.control_inputs, "H2_sei_degradation", fit_h2.params)

    results_dir.mkdir(parents=True, exist_ok=True)
    plot_path = results_dir / "battery_advisor_prescription.png"

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150)
    fig.suptitle(
        f"Advisor Mode Prescription: `{prescription.recommended_protocol_name}` "
        f"(H1_arrhenius_r0 vs H2_sei_degradation)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    t_min = pred_h1.time_s / 60.0
    t_peak_min = prescription.t_peak / 60.0

    ax1 = axes[0]
    ax1.plot(t_min, pred_h1.voltage_v, color="#2563eb", lw=2.2, label="H1_arrhenius_r0")
    ax1.plot(t_min, pred_h2.voltage_v, color="#16a34a", lw=2.2, ls="--", label="H2_sei_degradation")
    ax1.axvline(t_peak_min, color="#dc2626", ls=":", lw=1.5, label=f"Peak Divergence (t={prescription.t_peak:.0f}s)")
    if prescription.decision_channel == "V":
        ax1.axhline(
            prescription.decision_threshold,
            color="#f59e0b",
            ls="-.",
            lw=1.3,
            label=f"Threshold ({prescription.decision_threshold:.3f} V)",
        )
    ax1.set_title("A. Predicted Terminal Voltage Divergence", loc="left")
    ax1.set_xlabel("Time (min)")
    ax1.set_ylabel("Voltage (V)")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8.5)

    ax2 = axes[1]
    ax2.plot(t_min, pred_h1.temperature_c, color="#2563eb", lw=2.2, label="H1_arrhenius_r0")
    ax2.plot(t_min, pred_h2.temperature_c, color="#16a34a", lw=2.2, ls="--", label="H2_sei_degradation")
    ax2.axvline(t_peak_min, color="#dc2626", ls=":", lw=1.5, label=f"Peak Divergence (t={prescription.t_peak:.0f}s)")
    if prescription.decision_channel == "T":
        ax2.axhline(
            prescription.decision_threshold,
            color="#f59e0b",
            ls="-.",
            lw=1.3,
            label=f"Threshold ({prescription.decision_threshold:.2f} °C)",
        )
    ax2.set_title("B. Predicted Cell Temperature Divergence", loc="left")
    ax2.set_xlabel("Time (min)")
    ax2.set_ylabel("Temperature (°C)")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(plot_path)
    plt.close(fig)
    print(f"Saved Advisor Plot -> {plot_path}\n")


if __name__ == "__main__":
    run_battery_advisor_demo()
