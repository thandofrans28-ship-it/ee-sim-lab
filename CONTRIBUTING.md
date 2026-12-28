# Contributing to EE Sim Lab

Thank you for helping make electrical engineering simulation transparent, fast, and reproducible!

## Core Engineering Principles

1. **Minimal dependencies:** The browser lab (`lab-physics.js`, `lab.js`, `lab.css`) uses zero external runtime dependencies. The Python package uses stdlib-first design (only `numpy` is required, for the 400 kHz SPWM FFT in `03_buck_boost_inverter.py`).
2. **Physics separated from UI:** All mathematical models live in `lab-physics.js` (browser) or `src/ee_sim_lab/` & `titan_sims/` (Python). Never mix DOM rendering into physics solvers.
3. **Every model needs an independent check:** Any new simulation or formula change must be validated against either a cited textbook/IEEE/NPTEL reference (mark honestly whether the primary source was opened) or an independent numerical solver (e.g., time-stepped RK2/switched model + energy conservation residual).
4. **Honest disclaimers:** Clearly distinguish simulated projections from real-world metered data.

## Local Setup (under 2 minutes)

```bash
# 1. Run all browser physics verification suites (Node.js 18+)
npm test

# 2. Install the Python package in editable mode (Python 3.10+)
python -m pip install -e .

# 3. Run all Python unit & scientific-invariant tests
python -m unittest discover -s tests -v
python -m unittest discover -s titan_sims -v

# 4. Run the combined reproducible benchmark
ee-sim-lab benchmark
```

## Pull Request Checklist

- [ ] All Node.js suites pass (`npm test`)
- [ ] All Python tests pass (`unittest discover -s tests` and `titan_sims`)
- [ ] Any new formula includes a validation test and source citation
- [ ] No external runtime dependencies added
- [ ] No secrets, large binaries, or generated cache files committed
