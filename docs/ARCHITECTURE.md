# Architecture

EE Sim Lab is structured around two strictly decoupled, zero-dependency layers: an interactive browser laboratory and a reproducible Python simulation & Monte Carlo toolkit.

```text
ee-sim-lab/
├── index.html                   # Single-page browser entry (no build step, offline-capable)
├── lab-physics.js               # Pure mathematical & electrical models (no DOM, Node-testable)
├── lab.js                       # Canvas/SVG device rendering, sliders, URL state, CSV export
├── lab.css                      # Layout & visual styling (Libre Franklin SIL OFL font)
├── tests/
│   ├── check_published.js       # 46 checks against NPTEL, Utah ECE 3600, Saadat, Hart & RK2/switched solvers
│   ├── check_modules.js         # 192 parameter sweep checks across all 8 browser experiments
│   ├── check_clearing_time.js   # 96 swing-equation critical clearing time cases (< 2 ms median)
│   ├── check_faults.js          # Regression tests for previously fixed model bugs
│   ├── test_ee_sim_lab.py       # Python package, Monte Carlo invariant & CLI tests
│   └── browser/                 # Optional Playwright interactive control & screenshot harnesses
├── titan_sims/
│   ├── 01_solar_bess_microgrid.py ... 10_power_factor_correction.py
│   ├── run_all_and_validate.py  # Batch validator + CSP-protected HTML summary generator
│   └── test_titan_sims.py       # Unit tests for all 10 Python simulations
├── src/ee_sim_lab/
│   ├── registry.py              # Programmatic discovery & execution of numbered simulations
│   ├── monte_carlo.py           # Seeded Monte Carlo & OAT sensitivity engine (LOLP, EENS, ZAR savings)
│   ├── benchmark.py             # Cross-runtime (Python + Node.js) timing & invariant runner
│   └── cli.py                   # `ee-sim-lab` command-line entrypoint
└── docs/
    ├── ARCHITECTURE.md          # This document
    └── after-desktop-2026-12-23.jpg / after-phone-2026-12-23.jpg
```

## Design Invariants

1. **Deterministic & Offline-First:** Every solver runs deterministically with zero network requests and zero third-party runtime dependencies.
2. **Physics/UI Separation:** `lab-physics.js` exports pure functions that run identically in Node.js CI and in the browser.
3. **Conservation & Convergence Checks:** Every energy-storage and transmission-line model explicitly checks energy balance residuals (`< 1e-9 kWh` in Python Monte Carlo; `< 1e-6 kWh` in browser solar day).
4. **Honest Provenance:** Published reference checks explicitly distinguish primary sources that were opened and verified from textbook figures recalled from memory or search extracts.
