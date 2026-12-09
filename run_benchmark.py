#!/usr/bin/env python3
"""Run all 4 baselines across the 3 deceptive physics mechanisms on CPU and export charts/CSV."""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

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
    PokeAction,
    make_hidden_env,
    sample_diagnostic_catalog,
)
from envs.student_sim import trajectory_rmse


def _eval_poke_suite() -> list[PokeAction]:
    """6 held-out evaluation pokes NOT in the 24-poke discovery catalog."""
    return [
        PokeAction("slow_slide", force_n=3.1, direction_rad=0.12, height_frac=0.22, duration_s=0.40),
        PokeAction("slow_slide", force_n=3.6, direction_rad=math.pi - 0.10, height_frac=0.22, duration_s=0.40),
        PokeAction("high_tip", force_n=4.6, direction_rad=0.05, height_frac=0.88, duration_s=0.35),
        PokeAction("high_tip", force_n=5.0, direction_rad=math.pi / 2.0, height_frac=0.88, duration_s=0.36),
        PokeAction("push_and_stop", force_n=3.6, direction_rad=0.20, height_frac=0.48, duration_s=0.30),
        PokeAction("push_and_stop", force_n=4.0, direction_rad=-math.pi / 2.0, height_frac=0.48, duration_s=0.30),
    ]


def _transfer_adaptation_pokes(mechanism: MechanismName) -> list[PokeAction]:
    """2 shared diagnostic pokes given to ALL baselines for 2-poke transfer adaptation."""
    if mechanism == "off_center_mass":
        return [
            PokeAction("high_tip", force_n=2.8, direction_rad=math.pi / 2.0, height_frac=0.88, duration_s=0.34),
            PokeAction("high_tip", force_n=2.8, direction_rad=-math.pi / 2.0, height_frac=0.88, duration_s=0.34),
        ]
    if mechanism == "uneven_friction":
        return [
            PokeAction("slow_slide", force_n=4.0, direction_rad=math.pi, height_frac=0.20, duration_s=0.42),
            PokeAction("slow_slide", force_n=3.6, direction_rad=0.0, height_frac=0.20, duration_s=0.42),
        ]
    return [
        PokeAction("push_and_stop", force_n=4.2, direction_rad=0.0, height_frac=0.45, duration_s=0.30),
        PokeAction("push_and_stop", force_n=3.8, direction_rad=math.pi / 2.0, height_frac=0.45, duration_s=0.30),
    ]


def _evaluate_agent(
    agent: BaseAgent,
    env_spec: Any,
    actions: list[PokeAction],
    clean_targets: list[Any],
) -> float:
    errs = [
        trajectory_rmse(agent.predict(env_spec, a), y)
        for a, y in zip(actions, clean_targets, strict=True)
    ]
    return float(np.mean(errs))


def _save_plots(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    mechanisms = list(MECHANISM_NAMES)
    agent_names = [
        "1. Fixed Simulator (H0)",
        "2. Random Pokes + Neural Residual",
        "3. Active Pokes + Neural Residual",
        "4. AI Scientist (Mechanism Discovery)",
    ]
    short_labels = ["Fixed H0", "Random+MLP", "Active+MLP", "AI Scientist"]
    colors = ["#64748b", "#ef4444", "#f59e0b", "#16a34a"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=150)
    fig.suptitle(
        "Physical Discovery Benchmark: Autonomous Mechanism Discovery vs. Neural Residual Baselines",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    metrics_spec = [
        ("discovery_rmse", "A. Discovery Object (Held-Out RMSE)"),
        ("transfer_0shot_rmse", "B. Unseen Transfer Object (0-Shot RMSE)"),
        ("transfer_2poke_rmse", "C. Unseen Transfer Object (After 2 Pokes)"),
    ]

    x = np.arange(len(mechanisms))
    width = 0.19

    for ax, (metric_key, title) in zip(axes, metrics_spec, strict=True):
        for a_idx, (a_name, lbl, col) in enumerate(
            zip(agent_names, short_labels, colors, strict=True)
        ):
            vals = [
                next(
                    r[metric_key]
                    for r in rows
                    if r["mechanism"] == mech and r["baseline"] == a_name
                )
                for mech in mechanisms
            ]
            offset = (a_idx - 1.5) * width
            bars = ax.bar(x + offset, vals, width, label=lbl, color=col, alpha=0.90)
            for bar, v in zip(bars, vals, strict=True):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.01,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                )
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("_", "\n") for m in mechanisms], fontsize=9)
        ax.set_ylabel("Weighted Trajectory RMSE (lower is better)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        if metric_key == "discovery_rmse":
            ax.legend(loc="upper right", fontsize=8, framealpha=0.92)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(output_path)
    plt.close(fig)


def run_benchmark(*, seed: int = 42, results_dir: Path = Path("results")) -> list[dict[str, Any]]:
    catalog = sample_diagnostic_catalog()
    eval_pokes = _eval_poke_suite()
    rows: list[dict[str, Any]] = []

    for mech in MECHANISM_NAMES:
        # Clean held-out ground truth for Discovery and Unseen Transfer objects
        disc_gt_env = make_hidden_env(mech, "discovery", noise_scale=0.0, seed=seed)
        disc_eval_targets = [disc_gt_env.step_poke(a, add_noise=False) for a in eval_pokes]

        trans_gt_env = make_hidden_env(mech, "transfer", noise_scale=0.0, seed=seed + 10)
        trans_eval_targets = [trans_gt_env.step_poke(a, add_noise=False) for a in eval_pokes]

        agents: list[BaseAgent] = [
            FixedSimulatorAgent(),
            RandomNeuralResidualAgent(seed=seed),
            ActiveNeuralResidualAgent(seed=seed),
            MechanismDiscoveryAgent(seed=seed),
        ]

        for agent in agents:
            # Fresh noisy discovery & transfer envs with identical seeds per baseline
            disc_env = make_hidden_env(mech, "discovery", noise_scale=1.0, seed=seed)
            adapt_env = make_hidden_env(mech, "transfer", noise_scale=1.0, seed=seed + 20)

            t0 = time.perf_counter()
            agent.discover(disc_env, catalog, budget=10)
            disc_rmse = _evaluate_agent(agent, disc_env.spec, eval_pokes, disc_eval_targets)
            trans_0_rmse = _evaluate_agent(agent, trans_gt_env.spec, eval_pokes, trans_eval_targets)

            # Each agent chooses its own 2 adaptation pokes from the catalog (diagnostic for AI Scientist)
            adapt_actions = agent.select_transfer_pokes(trans_gt_env.spec, catalog, n_pokes=2)
            adapt_targets = [adapt_env.step_poke(a, add_noise=True) for a in adapt_actions]
            agent.adapt_transfer(trans_gt_env.spec, adapt_actions, adapt_targets)
            trans_2_rmse = _evaluate_agent(agent, trans_gt_env.spec, eval_pokes, trans_eval_targets)
            elapsed_s = time.perf_counter() - t0

            discovered_hyp = ""
            shake_delta = 0.0
            if isinstance(agent, MechanismDiscoveryAgent) and agent.summary is not None:
                discovered_hyp = (
                    f"{agent.summary.selected_hypothesis}"
                    + (" (fallback)" if agent.summary.used_neural_fallback else "")
                )
                shake_delta = agent.summary.shake_test_delta_rmse

            rows.append(
                {
                    "mechanism": mech,
                    "baseline": agent.name,
                    "discovery_rmse": disc_rmse,
                    "transfer_0shot_rmse": trans_0_rmse,
                    "transfer_2poke_rmse": trans_2_rmse,
                    "compute_s": elapsed_s,
                    "discovered_hypothesis": discovered_hyp,
                    "shake_delta_rmse": shake_delta,
                }
            )

    # Save CSV
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "metrics.csv"
    fieldnames = [
        "mechanism",
        "baseline",
        "discovery_rmse",
        "transfer_0shot_rmse",
        "transfer_2poke_rmse",
        "compute_s",
        "discovered_hypothesis",
        "shake_delta_rmse",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Save summary plot
    plot_path = results_dir / "benchmark_summary.png"
    _save_plots(rows, plot_path)

    # Print clean Markdown table + noise sanity check
    print("\n### Physical Discovery Benchmark Results (CPU-Only MuJoCo)")
    print(
        "_Sanity Check: All agents trained & adapted strictly on **noisy** observations "
        "(noise_scale=1.0, add_noise=True); held-out RMSE is evaluated against clean ground truth._\n"
    )
    print(
        "| Mechanism | Baseline | Discovery RMSE | Transfer 0-Shot | Transfer +2 Pokes | "
        "Time (s) | Discovered Mechanism | Shake +/-10% |"
    )
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |")
    for r in rows:
        hyp = r["discovered_hypothesis"] or "—"
        shake = f"{r['shake_delta_rmse']:.4f}" if r["discovered_hypothesis"] else "—"
        print(
            f"| `{r['mechanism']}` | {r['baseline']} | {r['discovery_rmse']:.4f} | "
            f"{r['transfer_0shot_rmse']:.4f} | {r['transfer_2poke_rmse']:.4f} | "
            f"{r['compute_s']:.2f} | `{hyp}` | {shake} |"
        )
    print(f"\nSaved metrics -> {csv_path}")
    print(f"Saved plots   -> {plot_path}\n")
    return rows


if __name__ == "__main__":
    run_benchmark()
