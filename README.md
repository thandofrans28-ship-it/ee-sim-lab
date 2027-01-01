# EE Sim Lab

**Open-source, independently cross-validated Electrical Engineering Simulation, South African Energy Intelligence, Battery Electrochemistry & Power-Systems Research Laboratory.**

`ee-sim-lab` unifies **zero-dependency interactive browser engineering labs** (open locally with zero build step) with **45+ pure-Python & SciPy scientific modules** covering polar AC Newton-Raphson power flow (IEEE 14/30/33-bus), unbalanced 3-phase solar hosting capacity, leakage-verified multi-city solar forecasting with finite-sample conformal intervals, HiGHS LP/MILP/Two-Stage Stochastic MPC battery dispatch, and PyBaMM lithium-ion degradation physics.

> **Simulation-only disclaimer:** EE Sim Lab is strictly an educational and scientific research simulation toolkit. It provides no instructions for energized circuits or field installations, and its tariff/reliability outputs are engineering models rather than metered utility bills.

---

## Independent Cross-Validation Highlights (Verified on Ubuntu CI)

Every flagship numerical module is checked against independent analytical theorems or established open-source engineering references (GitHub Actions Ubuntu CI Runs `52468101042`, `52474571937`, `52579190945`, `52721307349`):

| Engineering Domain | `ee-sim-lab` Module | Independent Reference | Verified Result |
| :--- | :--- | :--- | :--- |
| **IEEE 33-Bus Radial AC PF** | `ee_sim_lab.ieee_33bus` | `pandapower 3.5.6` (`case33bw`) | **`max \|ΔV\| = 4.82 × 10⁻⁷ pu`**, loss `202.6771 kW` (`Δ = 0.000013 kW`), collapse margin **`+262.2%`** (`3.622×`) |
| **LV Hosting Capacity (4 Feeders)** | `ee_sim_lab.hosting_capacity` | `pandapower 3.5.6` | **`max \|ΔV\| = 0.000000 pu`**; 150-trial 3ph imbalance cuts HC `-50.3%` to `-55.0%` |
| **20-Year SA Climate Atlas (876,600h)** | `ee_sim_lab.annual_twin` | 5 SA Climate Zones × `2005–2024` ERA5 + `pvlib 0.16.2` | `100` city-years (`0` missing hours): Upington (`1,703.6 h/yr`, `54 h` range) edges Johannesburg (`1,709.0 h/yr`, `151 h` range); coastal Durban/East London average `+220–240 h/yr` higher LOLE; ERA5/NASA alignment **`r = 0.979–0.991`** |
| **SA Solar Forecasting (30 City-Yrs)** | `ee_sim_lab.forecasting_lab` | 10 SA Cities × `2022–2024` (`263,040h` ERA5) | **9/9 causal models** pass multi-probe + final-index `n-1` 24h-lead leakage checks; astronomical Haurwitz clear-sky `smart_persistence_astro` beats `persistence_24h` in **`10/10` cities** (`p < 10⁻⁶`); 80-run hour-conditioned conformal daytime coverage **`77.3%–80.6%`** (Ridge `79.4%–80.6%`; CQR `77.2%–79.5%`); Holm-Bonferroni pairwise DM verified |
| **Energy Optimisation (LP / MILP / MPC)** | `ee_sim_lab.lp_dispatch` | `SciPy HiGHS` LP & MILP | Power balance err **`≤ 1.2 × 10⁻¹⁴ kW`**; `Perfect 24h MPC ≥ Perfect LP` in 3/3 cities; MILP + PV curtailment + wear `R0.25/kWh` (> `R0.146` break-even) cuts negative-tariff charge `29.0 → 19.0 kWh`; **Stochastic MILP** enforces `0.0 kW` simultaneous ch/dis under `-R1.50/kWh`; `Rule-Based TOU` beats all forecast MPCs in 3/3 cities |
| **Battery Electrochemistry & Thermal DFN** | `scripts/olympus_infinity_remote_suite.py` | `PyBaMM 26.12.1.0` (`Chen2020`, `OKane2022`) | Gate C `5.0089 Ah` (`100.2%`), DFN mesh conv **`0.095 mAh`**, SEI Arrhenius `0.069% → 0.166%` (`15→40°C`), 30d calendar (`0.248% → 0.422%`), isothermal coupled U-curve (25c: `0.311% / 0.310% / 0.396%`, `0.0 Ah/cycle` plating @ `40°C`), **non-isothermal lumped thermal DFN (15c: `+17.9 K` cold self-heating at `15°C`, `LAM_neg = 0.0187%` [15c] vs `0.0853%` [25c isothermal], monotonic `0.213% < 0.236% < 0.309%`)** |
| **Browser Physics Engine** | `lab-physics.js` | NPTEL, Utah ECE 3600, Hart, RK2 | **`46/46`** published browser checks + **`131`** Python unit tests + **`12/12`** Playwright QA + clean-venv `pip install` PASS |

---

## Interactive Browser Laboratories & Visual Demonstrations

Open any HTML file directly in a modern browser (zero server or bundler required; verified across desktop `1440×900`, tablet `768×1024`, and mobile `390×844` on headless Playwright Chromium):

| Laboratory | File | What You Can Explore |
| :--- | :--- | :--- |
| **Core 8-Experiment EE Lab** | `index.html` | RLC step response, DC-DC CCM/DCM, harmonics THD, induction motor torque, transmission line load flow, swing equation CCT, 50 Hz grid droop, solar house |
| **Olympus Research Explorer** | `forecast_and_pybamm_lab.html` | 10-city SA forecasting & conformal atlas, Stochastic MPC × wear matrix, PyBaMM `OKane2022` thermal/DoD ageing, IEEE 33-bus voltage collapse |
| **50-City SA Energy Atlas** | `atlas_explorer.html` | Interactive provincial solar reliability, LOLE, and 50-city historical ERA5 comparison across all 9 South African provinces |
| **Battery Dispatch & Wear Lab** | `dispatch_lab.html` | Interactive Megaflex TOU wear-cost break-even and forecast-capture sensitivity |
| **Mainswitch Solar Advisor** | `mainswitch_solar_advisor.html` | Residential IBT vs Eskom Megaflex solar + BESS configuration trade-off explorer |

| 3-Phase Unbalance (NRS 048) | Volt-VAr vs Volt-Watt Curtailment |
| :---: | :---: |
| ![3-Phase Unbalance](docs/3phase_unbalance_nrs048.gif) | ![Volt-VAr vs Volt-Watt](docs/volt_var_vs_volt_watt_curtailment.gif) |

---

## Quick Start (Under 2 Minutes)

```bash
# 1. Clean installation (Python 3.10+)
python -m pip install -e .
# Optional full scientific extras (HiGHS LP/MILP, GBR ML, pandapower, PyBaMM):
python -m pip install scipy scikit-learn pandapower pvlib pybamm

# 2. Run CLI simulations, Monte Carlo resilience & sensitivity
ee-sim-lab list
ee-sim-lab run --all
ee-sim-lab monte-carlo --trials 500 --seed 42 --pv-kw 8 --bess-kwh 15 --stage 4
ee-sim-lab sensitivity --trials 200 --seed 42 --stage 6

# 3. Verify all physics & scientific invariant suites
npm test
python -W error -m unittest discover -s tests -v
```

### Python Research API Examples

```python
from ee_sim_lab.ieee_33bus import solve_ieee_33bus_summary, find_ieee_33bus_collapse_load_factor
from ee_sim_lab.forecasting_lab import forecast_walk_forward_ridge, evaluate_forecast
from ee_sim_lab.lp_dispatch import LPDispatchConfig, eskom_seasonal_megaflex_tariffs, solve_milp_optimal_dispatch

# 1. IEEE 33-Bus Baran & Wu (1989) AC Newton-Raphson & static collapse margin
res33 = solve_ieee_33bus_summary(variant="baran_wu_1989")
print(f"V_min = {res33['min_voltage_pu']} pu @ Bus {res33['min_voltage_bus']}, Losses = {res33['total_active_loss_kw']} kW")
print("Collapse margin:", find_ieee_33bus_collapse_load_factor(variant="baran_wu_1989"))
```

---

## Scientific Findings & Documented Limitations

1. **Forecasting RMSE ≠ Economic Optimality & Rule-Based TOU Finding:** Across Johannesburg and Durban (2024 seasonal Megaflex + stochastic residential load), the lowest-RMSE forecaster (`walk_forward_ridge`) did **not** minimize realized MPC lifecycle cost (`smart_persistence_astro` won deterministic MPC in JHB at `R5,990.19` ahead of `ma_7d` `R5,994.32`; `walk_forward_gbr` won in Durban). **Two-Stage Stochastic MPC** over CQR P10/P50/P90 forecasts beat all 9 deterministic MPCs in Johannesburg (`R5,887.10` vs `R5,990.19`, saving `R103/yr`), while trailing Ridge by `R11/yr` in Cape Town and GBR in Durban. Most strikingly, a simple closed-loop off-peak pre-charging controller (**`Rule-Based TOU`**) outperformed **all** deterministic and stochastic forecast MPCs in **3/3 cities** — by `R199–R588/yr` vs Stochastic EV MPC and `R302–R468/yr` vs the best deterministic forecast MPC in each city — by hedging asymmetric `R7.10/kWh` winter peak-import penalties.
2. **Electrochemical Parameter Non-Interchangeability:** `PyBaMM`'s `Chen2020` parameter set has `SEI growth activation energy = 0.0 J/mol`, producing thermally flat solvent-diffusion SEI fade (`15–40°C`). Using `OKane2022` (`E_a = 38.0 kJ/mol`) recovers both monotonic Arrhenius SEI ageing (`0.069% → 0.166%`) and the coupled U-shaped thermal degradation minimum at `25°C` (`0.312% @ 15°C` plating/cracking vs `0.310% @ 25°C` vs `0.396% @ 40°C` SEI).
3. **Documented Limitations:** Forecasting uses ERA5 horizontal GHI without tilted plane-of-array (POA) transposition or NWP cloud forecasts; PyBaMM experiments cover 25–50 cycles and 30-day storage (short-horizon mechanistic validation, not extrapolated linearly to multi-year knee points); municipal tariff schedules are parameterized research baselines.

---

## Research Studies

- [Rooftop PV + battery hosting capacity on an Eastern Cape LV feeder](studies/sa-feeder-hosting-capacity/) — simulated CIGRE LV benchmark in `pandapower` with East London 2024 ERA5 irradiance (Open-Meteo). All results are simulated, not measured.

---

## Citation, Architecture & Governance

If you use `ee-sim-lab` in coursework or reproducible research, please cite via [`CITATION.cff`](CITATION.cff) (or `.zenodo.json`).

- [Architecture](docs/ARCHITECTURE.md) · [Tutorials](docs/) (`TUTORIAL_IEEE_POWER_FLOW.md`, `TUTORIAL_DC_OPF_AND_LMPS.md`, `TUTORIAL_CONTROL_AND_EMS.md`, `TUTORIAL_POWER_ELECTRONICS_AND_DSP.md`, `TUTORIAL_SA_DIGITAL_TWIN.md`)
- [Contributing Guide](CONTRIBUTING.md) · [Security Policy](SECURITY.md) · [Changelog](CHANGELOG.md)
- Licence: [MIT](LICENSE) (Font: Libre Franklin under SIL OFL in `fonts/OFL-LibreFranklin.txt`)
