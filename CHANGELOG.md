# Changelog

All notable changes to EE Sim Lab are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.0.0] - 2026-12-28

### Added
- Installable zero-dependency Python package (`pyproject.toml`, `src/ee_sim_lab/`) with `ee-sim-lab` CLI (`list`, `run`, `monte-carlo`, `sensitivity`, `benchmark`).
- Reproducible Monte Carlo & One-at-a-Time (OAT) Sensitivity Analysis engine (`ee_sim_lab.monte_carlo`) for South African Solar + BESS microgrid resilience under Eskom load-shedding stages 0–8, reporting LOLP (with 95% CI), EENS (P5/P50/P95), grid independence, daily Megaflex TOU savings, and strict energy-conservation residuals (`< 1e-9 kWh`).
- Cross-runtime benchmark runner (`ee-sim-lab benchmark`) executing both Python simulations and Node.js physics verification suites with wall-clock timing.
- Scientific-invariant unit test suite (`tests/test_ee_sim_lab.py`) verifying determinism, energy conservation, percentile ordering, monotonicity, and CLI behaviour.
- Open-source onboarding & governance suite: `LICENSE` (MIT), `SECURITY.md`, `CONTRIBUTING.md`, `docs/ARCHITECTURE.md`, `package.json`, GitHub Actions CI (`.github/workflows/ci.yml`), and Issue/PR templates.

### Fixed
- `titan_sims/test_titan_sims.py` now resolves `run_all_and_validate` cleanly regardless of working directory.
