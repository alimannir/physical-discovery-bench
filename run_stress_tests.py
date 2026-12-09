#!/usr/bin/env python3
"""Comprehensive 4-regime CPU stress-test suite for physical-discovery-bench."""

from __future__ import annotations

import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from agents.mechanism_discovery import MechanismDiscoveryAgent
from agents.neural_residual import (
    ActiveNeuralResidualAgent,
    BaseAgent,
    FixedSimulatorAgent,
    RandomNeuralResidualAgent,
)
from envs.hidden_reality import (
    MECHANISM_NAMES,
    MechanismName,
    make_hidden_env,
    sample_diagnostic_catalog,
)
from run_benchmark import _eval_poke_suite, _evaluate_agent

EXPECTED_HYPOTHESIS: dict[MechanismName, str] = {
    "off_center_mass": "H1_off_center_mass",
    "uneven_friction": "H2_uneven_friction",
    "internal_pendulum": "H3_internal_pendulum",
}


def _make_agents(seed: int) -> list[BaseAgent]:
    return [
        FixedSimulatorAgent(),
        RandomNeuralResidualAgent(seed=seed),
        ActiveNeuralResidualAgent(seed=seed),
        MechanismDiscoveryAgent(seed=seed),
    ]


def _run_single_world_all_baselines(
    mechanism: MechanismName,
    *,
    noise_scale: float = 1.0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    torch.set_num_threads(1)
    catalog = sample_diagnostic_catalog()
    eval_pokes = _eval_poke_suite()

    disc_gt_env = make_hidden_env(mechanism, "discovery", noise_scale=0.0, seed=seed)
    disc_targets = [disc_gt_env.step_poke(a, add_noise=False) for a in eval_pokes]

    out: list[dict[str, Any]] = []
    for agent in _make_agents(seed):
        disc_env = make_hidden_env(mechanism, "discovery", noise_scale=noise_scale, seed=seed)
        t0 = time.perf_counter()
        agent.discover(disc_env, catalog, budget=10)
        disc_rmse = _evaluate_agent(agent, disc_env.spec, eval_pokes, disc_targets)
        elapsed = time.perf_counter() - t0

        status = "—"
        if isinstance(agent, MechanismDiscoveryAgent) and agent.summary is not None:
            status = agent.summary.status_flag

        out.append(
            {
                "mechanism": mechanism,
                "baseline": agent.name,
                "noise_scale": noise_scale,
                "seed": seed,
                "discovery_rmse": disc_rmse,
                "compute_s": elapsed,
                "status_flag": status,
            }
        )
    return out


def _noise_worker(args: tuple[MechanismName, float, int]) -> dict[str, Any]:
    """Worker for Test 2: runs AI Scientist + Active+MLP + Fixed H0 on one (mech, noise, seed)."""
    torch.set_num_threads(1)
    mech, noise_scale, seed = args
    catalog = sample_diagnostic_catalog()
    eval_pokes = _eval_poke_suite()

    disc_gt = make_hidden_env(mech, "discovery", noise_scale=0.0, seed=seed)
    disc_targets = [disc_gt.step_poke(a, add_noise=False) for a in eval_pokes]

    trans_gt = make_hidden_env(mech, "transfer", noise_scale=0.0, seed=seed + 10)
    trans_targets = [trans_gt.step_poke(a, add_noise=False) for a in eval_pokes]

    ai = MechanismDiscoveryAgent(seed=seed)
    disc_env = make_hidden_env(mech, "discovery", noise_scale=noise_scale, seed=seed)
    adapt_env = make_hidden_env(mech, "transfer", noise_scale=noise_scale, seed=seed + 20)

    ai.discover(disc_env, catalog, budget=10)
    disc_rmse = _evaluate_agent(ai, disc_env.spec, eval_pokes, disc_targets)
    adapt_actions = ai.select_transfer_pokes(trans_gt.spec, catalog, n_pokes=2)
    adapt_targets = [adapt_env.step_poke(a, add_noise=True) for a in adapt_actions]
    ai.adapt_transfer(trans_gt.spec, adapt_actions, adapt_targets)
    trans2_rmse = _evaluate_agent(ai, trans_gt.spec, eval_pokes, trans_targets)

    recovered = (
        ai.summary is not None
        and not ai.summary.used_neural_fallback
        and EXPECTED_HYPOTHESIS[mech] in ai.summary.selected_hypotheses
    )
    status = ai.summary.status_flag if ai.summary is not None else "none"
    return {
        "mechanism": mech,
        "noise_scale": noise_scale,
        "seed": seed,
        "ai_disc_rmse": disc_rmse,
        "ai_trans2_rmse": trans2_rmse,
        "recovered": int(recovered),
        "status_flag": status,
    }


def _slosh_budget_worker(seed: int) -> list[dict[str, Any]]:
    """Worker for Test 4: evaluate Fixed H0, Active+MLP, and AI Scientist at 0, 2, 4, 6 pokes."""
    torch.set_num_threads(1)
    mech: MechanismName = "internal_pendulum"
    catalog = sample_diagnostic_catalog()
    eval_pokes = _eval_poke_suite()

    trans_gt = make_hidden_env(mech, "transfer", noise_scale=0.0, seed=seed + 10)
    trans_targets = [trans_gt.step_poke(a, add_noise=False) for a in eval_pokes]

    agents: list[BaseAgent] = [
        FixedSimulatorAgent(),
        ActiveNeuralResidualAgent(seed=seed),
        MechanismDiscoveryAgent(seed=seed),
    ]

    # Run 10-poke discovery phase once per agent
    for agent in agents:
        disc_env = make_hidden_env(mech, "discovery", noise_scale=1.0, seed=seed)
        agent.discover(disc_env, catalog, budget=10)

    rows: list[dict[str, Any]] = []
    for agent in agents:
        # 0-poke transfer
        rmse_0 = _evaluate_agent(agent, trans_gt.spec, eval_pokes, trans_targets)
        rows.append(
            {"seed": seed, "baseline": agent.name, "n_pokes": 0, "transfer_rmse": rmse_0}
        )

        # Evaluate 2, 4, 6 adaptation pokes cleanly from a fresh noisy transfer rollout
        all_adapt_actions = agent.select_transfer_pokes(trans_gt.spec, catalog, n_pokes=6)
        adapt_env = make_hidden_env(mech, "transfer", noise_scale=1.0, seed=seed + 50)
        all_adapt_targets = [adapt_env.step_poke(a, add_noise=True) for a in all_adapt_actions]

        for k_pokes in (2, 4, 6):
            # Clone/re-adapt cleanly on the first k_pokes
            if isinstance(agent, MechanismDiscoveryAgent):
                sub_agent = MechanismDiscoveryAgent(seed=seed)
                sub_agent._selected_hypotheses = agent._selected_hypotheses
                sub_agent._fitted_params = agent._fitted_params.copy()
                sub_agent._fitted_spec_name = agent._fitted_spec_name
                sub_agent._fallback_mlp = agent._fallback_mlp
                sub_agent._bounded_residual = agent._bounded_residual
                sub_agent.adapt_transfer(
                    trans_gt.spec, all_adapt_actions[:k_pokes], all_adapt_targets[:k_pokes]
                )
                rmse_k = _evaluate_agent(sub_agent, trans_gt.spec, eval_pokes, trans_targets)
            elif isinstance(agent, ActiveNeuralResidualAgent):
                import copy

                sub_mlp_agent = copy.deepcopy(agent)
                sub_mlp_agent.adapt_transfer(
                    trans_gt.spec, all_adapt_actions[:k_pokes], all_adapt_targets[:k_pokes]
                )
                rmse_k = _evaluate_agent(sub_mlp_agent, trans_gt.spec, eval_pokes, trans_targets)
            else:
                rmse_k = rmse_0

            rows.append(
                {
                    "seed": seed,
                    "baseline": agent.name,
                    "n_pokes": k_pokes,
                    "transfer_rmse": rmse_k,
                }
            )
    return rows


def _save_stress_summary_plot(
    t1_rows: list[dict[str, Any]],
    t2_agg: list[dict[str, Any]],
    t3_rows: list[dict[str, Any]],
    t4_agg: dict[str, list[tuple[int, float, float]]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5), dpi=150)
    fig.suptitle(
        "Physical Discovery Benchmark — 4-Regime Stress-Test Summary (CPU MuJoCo 4.1.0)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    short = {
        "1. Fixed Simulator (H0)": "Fixed H0",
        "2. Random Pokes + Neural Residual": "Random+MLP",
        "3. Active Pokes + Neural Residual": "Active+MLP",
        "4. AI Scientist (Mechanism Discovery)": "AI Scientist",
    }
    colors = ["#64748b", "#ef4444", "#f59e0b", "#16a34a"]

    # Panel 1: Test 1 — Unknown Trick (elastic_tether)
    ax1 = axes[0, 0]
    labels1 = [short[r["baseline"]] for r in t1_rows]
    vals1 = [r["discovery_rmse"] for r in t1_rows]
    bars1 = ax1.bar(labels1, vals1, color=colors, alpha=0.9)
    for b, v in zip(bars1, vals1, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    ai_flag = next(r["status_flag"] for r in t1_rows if "AI Scientist" in r["baseline"])
    ax1.set_title(f"Test 1: Unknown Trick (elastic_tether)\nAI Scientist -> {ai_flag}", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Discovery Held-Out RMSE")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    # Panel 2: Test 2 — Multi-Seed Heavy Noise Mechanism Recovery Rate
    ax2 = axes[0, 1]
    noise_levels = [1.0, 2.0, 3.0]
    x = np.arange(len(noise_levels))
    w = 0.24
    m_colors = ["#2563eb", "#16a34a", "#9333ea"]
    for idx, (mech, col) in enumerate(zip(MECHANISM_NAMES, m_colors, strict=True)):
        rates = [
            next(r["recovery_rate"] * 100.0 for r in t2_agg if r["mechanism"] == mech and r["noise_scale"] == nl)
            for nl in noise_levels
        ]
        bars = ax2.bar(x + (idx - 1) * w, rates, w, label=mech, color=col, alpha=0.88)
        for b, rate in zip(bars, rates, strict=True):
            ax2.text(b.get_x() + b.get_width() / 2, rate + 2.0, f"{rate:.0f}%", ha="center", fontsize=8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["1x Noise", "2x Noise", "3x Noise"])
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Mechanism Recovery Rate (%)")
    ax2.set_title("Test 2: 5-Seed Heavy Noise Robustness (AI Scientist)", fontsize=10, fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=8)

    # Panel 3: Test 3 — Compound Physics (compound_mass_friction)
    ax3 = axes[1, 0]
    labels3 = [short[r["baseline"]] for r in t3_rows]
    vals3 = [r["discovery_rmse"] for r in t3_rows]
    bars3 = ax3.bar(labels3, vals3, color=colors, alpha=0.9)
    for b, v in zip(bars3, vals3, strict=True):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    ai_flag3 = next(r["status_flag"] for r in t3_rows if "AI Scientist" in r["baseline"])
    ax3.set_title(f"Test 3: Compound Physics (Mass + Friction)\nAI Scientist -> {ai_flag3}", fontsize=10, fontweight="bold")
    ax3.set_ylabel("Discovery Held-Out RMSE")
    ax3.grid(True, axis="y", linestyle="--", alpha=0.35)

    # Panel 4: Test 4 — Sloshing Transfer Poke-Budget Curve
    ax4 = axes[1, 1]
    line_styles = {
        "1. Fixed Simulator (H0)": ("#64748b", "--", "o"),
        "3. Active Pokes + Neural Residual": ("#f59e0b", "-.", "s"),
        "4. AI Scientist (Mechanism Discovery)": ("#16a34a", "-", "^"),
    }
    for b_name, pts in t4_agg.items():
        col, ls, mk = line_styles[b_name]
        ks = [p[0] for p in pts]
        means = [p[1] for p in pts]
        stds = [p[2] for p in pts]
        ax4.errorbar(ks, means, yerr=stds, color=col, linestyle=ls, marker=mk, linewidth=2.0, capsize=4, label=short[b_name])
    ax4.set_xticks([0, 2, 4, 6])
    ax4.set_xlabel("Transfer Adaptation Pokes")
    ax4.set_ylabel("Transfer Held-Out RMSE (mean ± std)")
    ax4.set_title("Test 4: Sloshing Transfer Poke-Budget Curve (3 seeds)", fontsize=10, fontweight="bold")
    ax4.grid(True, linestyle="--", alpha=0.35)
    ax4.legend(loc="best", fontsize=8.5)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(output_path)
    plt.close(fig)


def run_all_stress_tests(results_dir: Path = Path("results")) -> None:
    t_start = time.perf_counter()
    max_workers = min(6, os.cpu_count() or 4)
    csv_rows: list[dict[str, Any]] = []

    # --- TEST 1: Unknown Trick (elastic_tether) ---
    t1_rows = _run_single_world_all_baselines("elastic_tether", noise_scale=1.0, seed=42)
    for r in t1_rows:
        csv_rows.append({"test": "test1_unknown_trick", **r})

    # --- TEST 3: Compound Physics (compound_mass_friction) ---
    t3_rows = _run_single_world_all_baselines("compound_mass_friction", noise_scale=1.0, seed=42)
    for r in t3_rows:
        csv_rows.append({"test": "test3_compound_physics", **r})

    # --- TEST 2: Multi-Seed & Heavy Noise Robustness (3 mechs x 3 noise x 5 seeds = 45 jobs) ---
    seeds_t2 = [42, 43, 44, 45, 46]
    noise_levels = [1.0, 2.0, 3.0]
    jobs_t2 = [
        (mech, nl, s) for mech in MECHANISM_NAMES for nl in noise_levels for s in seeds_t2
    ]
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        t2_raw = list(ex.map(_noise_worker, jobs_t2))

    t2_agg: list[dict[str, Any]] = []
    for mech in MECHANISM_NAMES:
        for nl in noise_levels:
            sub = [r for r in t2_raw if r["mechanism"] == mech and r["noise_scale"] == nl]
            disc_m = float(np.mean([r["ai_disc_rmse"] for r in sub]))
            disc_s = float(np.std([r["ai_disc_rmse"] for r in sub]))
            tr_m = float(np.mean([r["ai_trans2_rmse"] for r in sub]))
            tr_s = float(np.std([r["ai_trans2_rmse"] for r in sub]))
            rec_cnt = sum(r["recovered"] for r in sub)
            rec_rate = rec_cnt / len(sub)
            rec_row = {
                "mechanism": mech,
                "noise_scale": nl,
                "disc_mean": disc_m,
                "disc_std": disc_s,
                "trans2_mean": tr_m,
                "trans2_std": tr_s,
                "recovery_count": rec_cnt,
                "total_seeds": len(sub),
                "recovery_rate": rec_rate,
            }
            t2_agg.append(rec_row)
            csv_rows.append(
                {
                    "test": "test2_heavy_noise",
                    "mechanism": mech,
                    "baseline": "4. AI Scientist (Mechanism Discovery)",
                    "noise_scale": nl,
                    "seed": "5-seed-mean",
                    "discovery_rmse": disc_m,
                    "compute_s": 0.0,
                    "status_flag": f"recovery={rec_cnt}/{len(sub)} trans2={tr_m:.4f}±{tr_s:.4f}",
                }
            )

    # --- TEST 4: Sloshing Transfer Poke-Budget Curve (3 seeds x [0, 2, 4, 6] pokes) ---
    seeds_t4 = [42, 43, 44]
    with ProcessPoolExecutor(max_workers=min(3, max_workers)) as ex:
        t4_nested = list(ex.map(_slosh_budget_worker, seeds_t4))
    t4_raw = [row for sub in t4_nested for row in sub]

    t4_baselines = [
        "1. Fixed Simulator (H0)",
        "3. Active Pokes + Neural Residual",
        "4. AI Scientist (Mechanism Discovery)",
    ]
    t4_agg: dict[str, list[tuple[int, float, float]]] = {}
    for b_name in t4_baselines:
        pts: list[tuple[int, float, float]] = []
        for k in (0, 2, 4, 6):
            vals = [r["transfer_rmse"] for r in t4_raw if r["baseline"] == b_name and r["n_pokes"] == k]
            m_val, s_val = float(np.mean(vals)), float(np.std(vals))
            pts.append((k, m_val, s_val))
            csv_rows.append(
                {
                    "test": "test4_slosh_budget",
                    "mechanism": "internal_pendulum",
                    "baseline": b_name,
                    "noise_scale": 1.0,
                    "seed": f"3-seed-k{k}",
                    "discovery_rmse": m_val,
                    "compute_s": 0.0,
                    "status_flag": f"k={k} std={s_val:.4f}",
                }
            )
        t4_agg[b_name] = pts

    # Find exact poke count where AI Scientist overtakes Active + Neural Residual
    overtake_k: int | None = None
    ai_pts = dict((k, m) for k, m, _ in t4_agg["4. AI Scientist (Mechanism Discovery)"])
    act_pts = dict((k, m) for k, m, _ in t4_agg["3. Active Pokes + Neural Residual"])
    for k in (0, 2, 4, 6):
        if ai_pts[k] < act_pts[k]:
            overtake_k = k
            break

    # Save CSV + Summary Plot
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "stress_tests.csv"
    fieldnames = [
        "test",
        "mechanism",
        "baseline",
        "noise_scale",
        "seed",
        "discovery_rmse",
        "compute_s",
        "status_flag",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    plot_path = results_dir / "stress_tests_summary.png"
    _save_stress_summary_plot(t1_rows, t2_agg, t3_rows, t4_agg, plot_path)

    total_s = time.perf_counter() - t_start

    # --- Print Clean Markdown Tables ---
    print(f"\n=== Stress-Test Suite Complete in {total_s:.1f}s (CPU-Only MuJoCo) ===")

    print("\n#### Test 1 — Unknown Trick (`elastic_tether` — Out-of-Library Fallback Safety Net)\n")
    print("| Baseline | Discovery RMSE | Time (s) | Agent Status |")
    print("| :--- | :---: | :---: | :--- |")
    for r in t1_rows:
        print(f"| {r['baseline']} | {r['discovery_rmse']:.4f} | {r['compute_s']:.2f} | `{r['status_flag']}` |")

    print("\n#### Test 2 — Multi-Seed (5 Seeds) & Heavy Noise Robustness (AI Scientist)\n")
    print("| Mechanism | Noise | Discovery RMSE (mean ± std) | Transfer +2 Pokes (mean ± std) | Recovery Rate |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for r in t2_agg:
        print(
            f"| `{r['mechanism']}` | {r['noise_scale']:.1f}× | "
            f"{r['disc_mean']:.4f} ± {r['disc_std']:.4f} | "
            f"{r['trans2_mean']:.4f} ± {r['trans2_std']:.4f} | "
            f"**{r['recovery_count']}/{r['total_seeds']}** |"
        )

    print("\n#### Test 3 — Compound Physics (`compound_mass_friction` — Off-Center Mass + Sticky Patch)\n")
    print("| Baseline | Discovery RMSE | Time (s) | Agent Status |")
    print("| :--- | :---: | :---: | :--- |")
    for r in t3_rows:
        print(f"| {r['baseline']} | {r['discovery_rmse']:.4f} | {r['compute_s']:.2f} | `{r['status_flag']}` |")

    print("\n#### Test 4 — Sloshing (`internal_pendulum`) Transfer Poke-Budget Curve (3 Seeds)\n")
    print("| Baseline | 0 Pokes | 2 Pokes | 4 Pokes | 6 Pokes |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for b_name in t4_baselines:
        cells = [f"{m:.4f} ± {s:.4f}" for _, m, s in t4_agg[b_name]]
        print(f"| {b_name} | {' | '.join(cells)} |")
    overtake_str = f"{overtake_k} pokes" if overtake_k is not None else "Not overtaken by 6 pokes"
    print(f"\n> **AI Scientist overtakes Active + Neural Residual at:** **{overtake_str}**")
    print(f"\nSaved CSV   -> {csv_path}")
    print(f"Saved Chart -> {plot_path}\n")


if __name__ == "__main__":
    run_all_stress_tests()
