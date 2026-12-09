# physical-discovery-bench

An open-source, passive-first **physics discovery engine** built around a plug-and-play [`PhysicsSimulatorProtocol`](envs/protocol.py) that identifies missing physical mechanisms from noisy sensor logs without hallucinating false laws. After fitting structural physical rules (including pairwise `H1 + H2` composition), it traps only small unmodeled ripples inside a strictly capped `BoundedResidualMLP`, and uses [`advisor.py`](advisor.py) (**Advisor Mode**) to prescribe the single surgical, safe test needed to separate competing theories when passive logs are ambiguous.

Everything runs **CPU-only** in Python 3.11+ across two domains sharing the same core discovery loop:
- **Sprint 2 (Real-World EV Batteries):** 1-RC Equivalent Circuit + Lumped Thermal Model (`BatteryECMSim`) validated on real **NASA PCoE Lithium-Ion Battery Aging Data** (`B0005` & `B0006`).
- **Sprint 1 (MuJoCo Tabletop Contact Physics):** Deceptive rigid-body environments (`off_center_mass`, `uneven_friction`, `internal_pendulum`, `elastic_tether`, `compound_mass_friction`) with realistic sensor jitter, bias, and drift.

---

## Sprint 2: Real NASA Lithium-Ion Battery Benchmark

Using real discharge cycles from the **NASA PCoE Battery Aging Dataset** (`B0005` and `B0006`, 18650 Li-ion cells), every baseline is trained **strictly on early life** (`B0005` Cycles 1–40) and evaluated zero-shot on two out-of-distribution regimes:
1. **Late-Life Extrapolation (`late_life_b0005`):** `B0005` Cycles 100–168 (69 cycles, 100+ cycles past training).
2. **Zero-Shot Unseen Cell (`zero_shot_unseen_cell`):** `B0006` (42 unseen cycles from a different physical cell).

### 4-Baseline Comparison Table (Real NASA `B0005` / `B0006`)

| Regime | Baseline | Voltage RMSE (V) | Temp RMSE (°C) | Weighted RMSE |
| :--- | :--- | :---: | :---: | :---: |
| **`late_life_b0005`** (`B0005` Cycles 100–168, 69 cycles) | `1. Standard SysID (H0_ecm)` | 0.2086 | 2.573 | 8.441 |
| | `2. Pure ML (MLP)` | 2.4774 | 34.264 | 100.565 |
| | `3. H0_ecm + MLP (SysID + Residual)` | 0.7852 | 4.522 | 31.489 |
| | `4. Discovery Engine` (`H0 + H2_sei_degradation`) | **0.1871** | **2.007** | **7.550** |
| **`zero_shot_unseen_cell`** (`B0006`, 42 cycles) | `1. Standard SysID (H0_ecm)` | 0.2277 | 2.402 | 9.186 |
| | `2. Pure ML (MLP)` | 1.7115 | 22.881 | 69.410 |
| | `3. H0_ecm + MLP (SysID + Residual)` | 0.4374 | 2.683 | 17.549 |
| | `4. Discovery Engine` (`H0 + H2_sei_degradation`) | **0.2104** | **2.107** | **8.483** |

**Why this matters:**
- **Pure ML** collapses outside the training cycle window (`2.48 V` / `34.3 °C` error).
- Even when anchored to a physics baseline, an unbounded residual network (**`H0_ecm + MLP`**) extrapolates poorly 100+ cycles later (`0.785 V` late-life, `0.437 V` on unseen `B0006`).
- **Discovery Engine** identifies the physical degradation mechanism (`H2_sei_degradation` — cumulative SEI capacity fade & internal resistance growth) and achieves the lowest error on **both** voltage and temperature across both held-out regimes.

![Sprint 2 Real-World EV Battery Discovery Benchmark](results/battery_benchmark.png)

Raw metrics: [`results/battery_benchmark.csv`](results/battery_benchmark.csv)

---

## Advisor Mode (`advisor.py`)

When passive historical logs cannot cleanly separate two competing physical theories (e.g., hypotheses within a configurable `bic_tie_margin`), [`advisor.py`](advisor.py) prescribes the **single highest-information, safe, human-executable test** to falsify one of them.

- **Domain-Agnostic:** Works with *any* simulator implementing `PhysicsSimulatorProtocol` — it is not hardcoded to batteries.
- **How it works (`prescribe_surgical_test`):**
  1. Rolls out each candidate safe protocol under every competing hypothesis.
  2. Computes pairwise divergence using the simulator's weighted observable scales (e.g., `25 mV` voltage vs `2.0 °C` temperature for batteries).
  3. Applies a mild test cost/duration penalty so shorter, cleaner tests win ties.
  4. Outputs an `AdvisorPrescription` containing plain-English instructions, predicted observables at peak divergence time `t_peak`, and an exact **falsification threshold rule**.

### Example: Separating `H1_arrhenius_r0` vs `H2_sei_degradation` on Real NASA `B0005`

Running `python run_battery_advisor_demo.py` evaluates 5 safe 18650 desk-rig protocols:

| Rank | Protocol | Raw Divergence | Cost/Dur | Disambiguation Score | Peak Time (s) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | `high_rate_2_5A_pulse` | 0.400 | 1.5 | **0.372** | 1323.5 |
| 2 | `ambient_cool_pulse` | 0.331 | 2.5 | **0.294** | 1500.0 |
| 3 | `rest_then_2A_pulse` | 0.332 | 4.0 | **0.277** | 1500.0 |
| 4 | `multi_step_load` | 0.235 | 1.2 | **0.221** | 1200.0 |
| 5 | `short_1A_baseline` | 0.130 | 0.5 | **0.126** | 300.0 |

**Surgical Test Prescription:**
- **Recommended Protocol:** `high_rate_2_5A_pulse` — *Discharge at high-rate 2.5 A for 25 min at 24°C ambient (safe 1.25C desk load).*
- **Predictions at `t = 1323.5 s`:**
  - `H1_arrhenius_r0`: `V = 3.508 V`, `T = 38.57 °C`
  - `H2_sei_degradation`: `V = 3.492 V`, `T = 39.10 °C`
- **Falsification Rule:**
  > At `t = 1323.5 s`: if `V < 3.500 V` → confirms `H2_sei_degradation` (pred `3.492 V`) and falsifies `H1_arrhenius_r0`; if `V >= 3.500 V` → confirms `H1_arrhenius_r0` (pred `3.508 V`) and falsifies `H2_sei_degradation`.

![Advisor Mode Prescription](results/battery_advisor_prescription.png)

---

## Sprint 1: MuJoCo Tabletop Discovery & Stress Tests

The same discovery engine (`MechanismDiscoveryAgent`) was built and stress-tested on deceptive MuJoCo rigid-body environments (`off_center_mass`, `uneven_friction`, `internal_pendulum`, `elastic_tether`, and `compound_mass_friction`) under realistic sensor noise (Gaussian jitter + per-trial constant bias + slow linear drift):

- **Anti-Hallucination BIC + Validation Gate:** Rejects pure sensor noise, constant bias, and slow linear drift (`pure_noise_rigid` stays at `H0_rigid` without attaching a residual MLP or hallucinating a false physical rule).
- **Multi-Rule Composition (`H1 + H2`) + `BoundedResidualMLP`:** On `compound_mass_friction` (simultaneous off-center CoM and hidden high-friction sticky patch), pairwise composition recovers `H1_off_center_mass + H2_uneven_friction + bounded_residual` (`0.4396` Discovery RMSE), beating `Fixed (H0)` (`0.8257`), `Random + Neural Residual` (`0.5064`), and `Active + Neural Residual` (`0.4469`).
- **Out-of-Library Safety Fallback:** On `elastic_tether` (an invisible spring not in the mechanism library), the agent detects that no structural rule explains the dynamics and falls back safely.

![Sprint 1 MuJoCo Stress Tests Summary](results/stress_tests_summary.png)

---

## Quickstart & Reproduce

```bash
# 1. Install dependencies (Python 3.11+, CPU-only)
uv sync

# 2. Run the full test suite (28 tests: Advisor Mode, Battery ECM, MuJoCo Envs, Sprint 1 Upgrades)
uv run pytest -v

# 3. Run the 4-baseline Real NASA Battery Benchmark (auto-downloads/caches B0005 & B0006)
uv run python run_battery_benchmark.py

# 4. Run the Advisor Mode Demo (H1_arrhenius_r0 vs H2_sei_degradation)
uv run python run_battery_advisor_demo.py

# 5. (Optional) Run Sprint 1 MuJoCo Benchmarks & Stress Tests
uv run python run_benchmark.py
uv run python run_stress_tests.py
```

*(If running inside an already-activated `.venv`, replace `uv run` with `python` / `pytest`.)*

---

## Repository Structure

```text
physical-discovery-bench/
├── advisor.py                     # Domain-agnostic Advisor Mode (prescribe_surgical_test)
├── agents/
│   ├── mechanism_discovery.py     # Core discovery engine (BIC gate, H1+H2 composition, bounded residual)
│   └── neural_residual.py         # Unbounded MLP baselines + strictly capped BoundedResidualMLP
├── data/
│   └── nasa_battery.py            # NASA PCoE B0005/B0006 .mat loader & local cache manager
├── envs/
│   ├── protocol.py                # Plug-and-play PhysicsSimulatorProtocol interface
│   ├── battery_ecm.py             # 1-RC ECM + thermal simulator + safe 18650 advisor protocols
│   ├── hidden_reality.py          # Ground-truth MuJoCo worlds + jitter/bias/drift noise model
│   └── student_sim.py             # Uniform rigid-body MuJoCo simulator + H1/H2/H3 modules
├── run_battery_benchmark.py       # Sprint 2: 4-baseline NASA battery benchmark
├── run_battery_advisor_demo.py    # Sprint 2: Advisor Mode surgical test prescription demo
├── run_benchmark.py               # Sprint 1: MuJoCo 4-baseline benchmark
├── run_stress_tests.py            # Sprint 1: MuJoCo 4-regime stress test suite
├── results/                       # Verified CSVs and publication-ready PNG plots
└── tests/
    ├── test_advisor.py            # Domain-agnostic Advisor Mode & falsification tests
    ├── test_battery.py            # Battery ECM protocol, ODE stability, NASA loader & transfer tests
    ├── test_envs.py               # MuJoCo environment stability & divergence tests
    └── test_sprint1_upgrades.py   # Anti-hallucination, H1+H2 composition & bounded residual tests
```
