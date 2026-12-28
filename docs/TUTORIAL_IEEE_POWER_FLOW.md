# Tutorial: IEEE 5/9/14-Bus AC/DC Power Flow & Grid Stability in `ee-sim-lab`

This reproducible 2-minute tutorial demonstrates zero-dependency AC Newton-Raphson,
Fast Decoupled Load Flow (XB), voltage stability PV curves, and 50 Hz swing-equation
frequency response.

## 1. Run IEEE 9-Bus WSCC Differential Validation (NR vs FDLF)

```python
from ee_sim_lab.ieee_power_flow import solve_ac_newton_raphson
from ee_sim_lab.grid_dynamics import ieee_9bus_wscc, solve_fast_decoupled_xb

buses, branches = ieee_9bus_wscc()
nr = solve_ac_newton_raphson(buses, branches, tol=1e-10)
fdlf = solve_fast_decoupled_xb(buses, branches, tol=1e-8)

print("NR converged:", nr["converged"], "Total losses (p.u.):", nr["total_losses_pu"])
print("Max |V_NR - V_FDLF|:", max(abs(a - b) for a, b in zip(nr["vm_pu"], fdlf["vm_pu"])))
```

## 2. Trace South African 50 Hz Frequency Nadir Under Low vs High Inertia

```python
from ee_sim_lab.grid_dynamics import simulate_frequency_response

high_h = simulate_frequency_response(delta_p_pu=0.05, inertia_h_s=4.5)
low_h = simulate_frequency_response(delta_p_pu=0.05, inertia_h_s=2.0)
print("H=4.5s nadir:", high_h["nadir_hz"], "Hz | RoCoF:", high_h["max_rocof_hz_per_s"], "Hz/s")
print("H=2.0s nadir:", low_h["nadir_hz"], "Hz | RoCoF:", low_h["max_rocof_hz_per_s"], "Hz/s")
```

## 3. Verify IEEE 519-2022 PCC Voltage Harmonic Compliance

```python
from ee_sim_lab.grid_dynamics import evaluate_ieee519_pcc_compliance

print("400 V LV (limit 8%):", evaluate_ieee519_pcc_compliance(0.4, 100.0, {5: 6.0}))
print("11 kV MV (limit 5%):", evaluate_ieee519_pcc_compliance(11.0, 100.0, {5: 6.0}))
```
