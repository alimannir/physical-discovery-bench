# physical-discovery-bench

**Finding the missing physics in real-world data — without guessing or making things up.**

Standard physics simulators break when real hardware behaves differently than expected (like a battery aging or a robot object slipping). Pure AI models can memorize training data, but they fail badly as soon as conditions change.

This open-source, CPU-only engine solves that in three simple steps:
1. **Reads real sensor logs** and figures out which physical rule is missing from the simulator (using a strict check so it ignores normal sensor noise instead of inventing fake rules).
2. **Keeps AI on a short leash** — after fixing the core physics, a tiny capped neural network (`BoundedResidualMLP`) cleans up only the small leftover ripples without ever overriding the physical laws.
3. **Tells you the one test to run next** — when two explanations look equally likely in old data, **Advisor Mode** (`advisor.py`) designs the single safest, quickest real-world test to prove which one is right.

Because the engine uses a plug-and-play simulator interface ([`PhysicsSimulatorProtocol`](envs/protocol.py)), the **exact same code** works on two completely different worlds:
- **Real NASA EV Batteries:** Predicting how real 18650 lithium-ion batteries lose capacity and heat up over time.
- **MuJoCo Robot Contact Physics:** Discovering hidden object weight shifts, sticky surfaces, and sloshing liquids.

---

## 1. Real NASA Battery Benchmark

We tested four approaches on real battery data from NASA (`B0005` and `B0006` lithium-ion cells). Every model was only allowed to see **early battery life** (`B0005` Cycles 1–40). Then we tested how well each model predicted:
1. **Old Age (`late_life_b0005`):** The same battery 100+ cycles later (Cycles 100–168).
2. **A Brand-New Battery (`zero_shot_unseen_cell`):** A completely different cell (`B0006`) it had never seen before.

### Results (Lower Error is Better)

| Test | Approach | Voltage Error (V) | Temperature Error (°C) | Combined Score |
| :--- | :--- | :---: | :---: | :---: |
| **Same Battery, 100+ Cycles Later**<br>(`B0005` Cycles 100–168) | `1. Basic Simulator (H0_ecm)` | 0.2086 | 2.573 | 8.441 |
| | `2. Pure AI (MLP)` | 2.4774 | 34.264 | 100.565 |
| | `3. Basic Simulator + AI (H0 + MLP)` | 0.7852 | 4.522 | 31.489 |
| | `4. Discovery Engine` *(found aging rule)* | **0.1871** | **2.007** | **7.550** |
| **Unseen Battery**<br>(`B0006`, zero-shot) | `1. Basic Simulator (H0_ecm)` | 0.2277 | 2.402 | 9.186 |
| | `2. Pure AI (MLP)` | 1.7115 | 22.881 | 69.410 |
| | `3. Basic Simulator + AI (H0 + MLP)` | 0.4374 | 2.683 | 17.549 |
| | `4. Discovery Engine` *(found aging rule)* | **0.2104** | **2.107** | **8.483** |

### What This Shows
- **Pure AI** completely falls apart once the battery ages (`2.48 V` and `34.3 °C` off).
- **Basic Simulator + AI (`H0 + MLP`)** also drifts badly 100 cycles later (`0.785 V` error) because a standard neural network cannot extrapolate real battery aging.
- **Our Discovery Engine** automatically discovers the real battery aging law (`H2_sei_degradation` — gradual loss of usable capacity and rising internal resistance) and gets the **lowest error on both voltage and temperature** on both old cycles and an unseen battery.

![Real-World EV Battery Discovery Benchmark](results/battery_benchmark.png)

Raw numbers: [`results/battery_benchmark.csv`](results/battery_benchmark.csv)

---

## 2. Advisor Mode (`advisor.py`) — Telling You What Test to Run Next

Sometimes old data isn't enough to tell two theories apart. For example, is a battery losing voltage because of **temperature** (`H1_arrhenius_r0`) or **permanent aging** (`H2_sei_degradation`)?

Instead of guessing or running dozens of slow lab tests, **Advisor Mode** (`advisor.py`) simulates a menu of safe, quick desk tests under both theories, finds the **exact test where the two theories disagree the most**, and gives you a clear pass/fail rule. It works with *any* simulator — not just batteries.

### Example on Real NASA `B0005` Data (`H1` vs `H2`)

Running `python run_battery_advisor_demo.py` scores 5 safe 18650 desk tests:

| Rank | Test Protocol | How Much Theories Disagree | Test Time / Effort | Final Score | Best Time to Check (s) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | `high_rate_2_5A_pulse` | 0.400 | 1.5 | **0.372** | 1323.5 |
| 2 | `ambient_cool_pulse` | 0.331 | 2.5 | **0.294** | 1500.0 |
| 3 | `rest_then_2A_pulse` | 0.332 | 4.0 | **0.277** | 1500.0 |
| 4 | `multi_step_load` | 0.235 | 1.2 | **0.221** | 1200.0 |
| 5 | `short_1A_baseline` | 0.130 | 0.5 | **0.126** | 300.0 |

**What Advisor Mode Tells the Engineer:**
- **Run this test:** `high_rate_2_5A_pulse` — *Discharge the cell at 2.5 A for 25 minutes at room temperature (24 °C).*
- **What each theory predicts at 22 minutes (`t = 1323.5 s`):**
  - Temperature theory (`H1_arrhenius_r0`): `3.508 V`, `38.57 °C`
  - Aging theory (`H2_sei_degradation`): `3.492 V`, `39.10 °C`
- **Simple Pass/Fail Rule:**
  > At `t = 1323.5 s`, if voltage is **below `3.500 V`**, the battery has **permanent aging** (`H2`). If voltage is **`3.500 V` or higher**, it's a **temperature effect** (`H1`).

![Advisor Mode Prescription](results/battery_advisor_prescription.png)

---

## 3. Earlier Benchmark: MuJoCo Robot Tabletop Physics (Sprint 1)

Before testing on NASA batteries, we stress-tested the same discovery engine in MuJoCo on tricky tabletop objects (off-center weights, hidden sticky patches, internal sloshing weights, and an invisible rubber band) with realistic noisy sensors (jitter, constant offset, and slow drift):

- **Doesn't Hallucinate on Noise:** When given a normal block with heavy sensor noise and drift, the engine rejects all candidate rules and stays at the basic simulator instead of making up fake physics.
- **Combines Two Rules at Once (`H1 + H2`):** When an object has *both* an off-center weight *and* a hidden sticky patch (`compound_mass_friction`), the engine discovers both rules together plus a small bounded residual (`0.4396` error), beating the basic simulator (`0.8257`), Random + AI (`0.5064`), and Active + AI (`0.4469`).
- **Safe Fallback for Unknown Physics:** If an object has a completely unknown force (like an invisible elastic tether not in the rule library), the engine recognizes it doesn't know the rule and falls back safely.

![MuJoCo Stress Tests Summary](results/stress_tests_summary.png)

---

## Quickstart (Run It Yourself)

Everything runs on a normal laptop CPU (no GPU needed):

```bash
# 1. Install dependencies (Python 3.11+)
uv sync

# 2. Run all 28 tests (Advisor Mode, NASA Battery, and MuJoCo)
uv run pytest -v

# 3. Run the 4-baseline Real NASA Battery Benchmark (auto-downloads B0005 & B0006)
uv run python run_battery_benchmark.py

# 4. Run Advisor Mode to see the recommended battery test & pass/fail rule
uv run python run_battery_advisor_demo.py

# 5. (Optional) Run the MuJoCo robot benchmarks & stress tests
uv run python run_benchmark.py
uv run python run_stress_tests.py
```

*(If your `.venv` is already active, you can run `pytest -v` and `python ...` directly.)*

---

## Project Layout

```text
physical-discovery-bench/
├── advisor.py                     # Advisor Mode: picks the best test to separate two theories
├── agents/
│   ├── mechanism_discovery.py     # Core discovery loop (noise guard, rule combining, bounded AI)
│   └── neural_residual.py         # Standard AI baselines + strictly capped BoundedResidualMLP
├── data/
│   └── nasa_battery.py            # Downloads & loads real NASA B0005/B0006 battery files
├── envs/
│   ├── protocol.py                # Plug-and-play simulator interface
│   ├── battery_ecm.py             # Battery voltage + heat simulator & safe desk test protocols
│   ├── hidden_reality.py          # MuJoCo ground-truth worlds + realistic sensor noise
│   └── student_sim.py             # Basic MuJoCo simulator + pluggable physics rules
├── run_battery_benchmark.py       # Runs the 4-baseline NASA battery comparison
├── run_battery_advisor_demo.py    # Runs the Advisor Mode battery demo
├── run_benchmark.py               # Runs the MuJoCo 4-baseline benchmark
├── run_stress_tests.py            # Runs the MuJoCo stress tests
├── results/                       # Saved CSV results and charts
└── tests/                         # 28 automated pytest checks
```
