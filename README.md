# EE Sim Lab

**Zero-dependency interactive electrical engineering laboratory in the browser + reproducible Python power-systems & South African microgrid Monte Carlo toolkit.**

Open `index.html` for 8 live, synchronized electrical engineering experiments with zero build step and zero network requests—or install the Python CLI (`pip install -e .`) to run 10 South African 50 Hz engineering simulations, deterministic Monte Carlo resilience studies (LOLP, EENS, Megaflex TOU savings), and one-at-a-time sensitivity analyses.

> **Simulation-only disclaimer:** EE Sim Lab is strictly an educational and research simulation toolkit. It provides no instructions for energized circuits or real electrical installations, and its South African grid/tariff outputs are synthetic engineering projections rather than field-metered utility bills.

---

## Visual Preview

| Desktop View | Mobile View |
|---|---|
| ![EE Sim Lab Desktop](docs/after-desktop-2026-12-23.jpg) | ![EE Sim Lab Mobile](docs/after-phone-2026-12-23.jpg) |

---

## Quick Start (Under 2 Minutes)

### 1. Browser Lab (0 dependencies, instant)
Open `index.html` directly in any modern browser.
- Share exact states via URL hash, e.g. `index.html#line?P=90&len=150&Qc=60`.
- Export any experiment's time-series directly via **Save data (CSV)**.

### 2. Python Toolkit & CLI (Python 3.10+, lightweight `numpy` for SPWM FFT)
```bash
# Install in editable mode
python -m pip install -e .

# List and run all 10 South African 50 Hz engineering simulations
ee-sim-lab list
ee-sim-lab run --all

# Run a reproducible 500-trial Monte Carlo Solar + BESS resilience study (Stage 4 load-shedding)
ee-sim-lab monte-carlo --trials 500 --seed 42 --pv-kw 8 --bess-kwh 15 --stage 4

# Rank design leverage via One-at-a-Time (OAT) sensitivity tornado analysis
ee-sim-lab sensitivity --trials 200 --seed 42 --stage 6

# Run the combined Python + Node.js verification benchmark
ee-sim-lab benchmark
```

### 3. Verify All Physics Models (Node.js 18+ & Python 3.10+)
```bash
npm test                                              # 46 published checks + 192 settings + 96 clearing-time + fault tests
python -W error -m unittest discover -s tests -v      # Package, Monte Carlo invariants & CLI tests
python -W error -m unittest discover -s titan_sims -v # All 10 TITAN Python simulations + CSP dashboard
```

---

## What's Included

### Browser Lab (8 Synchronized Experiments in `lab-physics.js`)
1. **RLC Circuit** — Second-order step response, damping ratio, overshoot, and resonant behaviour.
2. **DC-DC Converter** — Buck, boost, and buck-boost topologies across continuous and discontinuous conduction modes (CCM/DCM).
3. **Harmonics** — Square-wave, 6-pulse, and 12-pulse rectifier distortion (THD) with 5th/7th filtering.
4. **Induction Motor Starting** — Equivalent-circuit line current, starting & breakdown torque, deep-bar rotor effects.
5. **Transmission Line** — Lossy/lossless load flow, surge impedance / short-circuit power limit, shunt capacitor compensation.
6. **Generator Stability** — Swing equation, equal-area criterion, critical clearing angle & sub-millisecond critical clearing time solver.
7. **Grid Frequency** — Primary droop + reheat steam turbine nadir and settled frequency response (50 Hz).
8. **Solar House in a Power Cut** — 24-hour PV + battery dispatch under load-shedding with strict energy balance.

### Python Simulation & Research Suite (`src/ee_sim_lab/` + `titan_sims/`)
- **10 Validated SA 50 Hz Models:** Solar+BESS Stage 4/6 dispatch, grid frequency stability, buck-boost inverter, LiFePO4 battery degradation, transformer thermal IEEE C57.91, induction motor VFD, Eskom Megaflex TOU peak shaving, harmonic THD filter, IDMT overcurrent protection relay, and NERSA power-factor correction.
- **Deterministic Monte Carlo Engine (`ee_sim_lab.monte_carlo`):** Evaluates Loss-of-Load Probability (`LOLP` + 95% CI), Expected Energy Not Served (`EENS` P5/P50/P95), grid independence, and Megaflex daily ZAR savings with `< 1e-9 kWh` energy-conservation residual.
- **Sensitivity Tornado (`ee_sim_lab.run_sensitivity_analysis`):** Quantifies which parameter (PV size, BESS capacity, battery SoH, or load-shedding stage) drives the largest resilience swing.

---

## Published Reference Verification

Every browser physics model is checked automatically in `tests/check_published.js` (`46/46` passing). We explicitly record whether each primary source was opened:

| Experiment | Checked against | Source opened? |
|---|---|---|
| Generator stability | NPTEL, IIT Kanpur, ch. 9, ex. 9.3 & 9.4 (`1.5486 rad`, `0.253 s`) | Yes ([page](https://archive.nptel.ac.in/content/storage2/courses/108104051/chapter_9/9_4a.html)) |
| Motor starting | A. Stolp, Univ. of Utah, ECE 3600 (`59.91 A`, `332 N·m`, `1,605 N·m`) | Yes ([notes](https://my.ece.utah.edu/~ece3600/Notes_Ind_mot_Ex.pdf)) |
| Harmonics | Square wave `48.34%` THD; 6-pulse `31.08%`, 12-pulse `15.22%` + 100k-harmonic sum | Square wave [yes](https://en.wikipedia.org/wiki/Total_harmonic_distortion); others from memory |
| Power line | `Pmax = 0.5 × S_sc` + independent iterative load flow + energy balance | Search extract of [NPTEL mod. 6](https://archive.nptel.ac.in/content/storage2/courses/108107028/module6/lecture10/lecture10.pdf) |
| Solar & battery | Hand calculation + energy balance (`< 1e-13 kWh`) + SA nine-province range (`1,437–1,821 kWh/kWp/yr`) | Search extract only; full paper not opened |
| DC-DC Converter | Independent 20 ns switched-circuit time-stepping + Hart ch. 6 examples | Book not opened |
| Grid frequency | Independent RK2 step-by-step solver + closed-form droop (Anderson & Mirheydar, IEEE 1990 form) | Paper not opened |
| RLC | Independent RK2 solver + `16.3%` / `52.7%` second-order overshoot tables | Textbook figure from memory |

---

## Documentation & Governance

- [Architecture](docs/ARCHITECTURE.md)
- [Contributing Guide](CONTRIBUTING.md)
- [Security & Engineering Safety Policy](SECURITY.md)
- [Changelog](CHANGELOG.md)
- License: [MIT](LICENSE) (Font: Libre Franklin under SIL Open Font License in `fonts/OFL-LibreFranklin.txt`)
