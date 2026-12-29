# Tutorial: Closed-Loop PID Control, SCADA State Estimation & Economic Dispatch

This tutorial demonstrates three core Electrical Engineering modules in `ee-sim-lab` that run with **zero external dependencies** in pure Python 3.10+.

## 1. Closed-Loop PID Control & Bode Stability Margins

```python
from ee_sim_lab.pid_control import (
    PIDGains,
    SecondOrderPlant,
    compute_bode_margins,
    simulate_pid_step,
    ziegler_nichols_ultimate,
)

plant = SecondOrderPlant(gain=1.0, wn=2.0, zeta=0.7)
gains = PIDGains(kp=2.5, ki=3.0, kd=0.5, u_min=-2.0, u_max=2.0)

_, _, _, metrics = simulate_pid_step(plant, gains, setpoint=1.0, t_end=12.0)
margins = compute_bode_margins(plant, gains)

print(f"Rise time: {metrics.rise_time_s:.3f}s, Overshoot: {metrics.overshoot_pct:.2f}%")
print(f"Steady-state error: {metrics.steady_state_error:.6f}, Phase margin: {margins.phase_margin_deg:.1f} deg")
```

## 2. SCADA EMS Weighted Least Squares (WLS) State Estimation

Detect gross telemetry errors using the Largest Normalized Residual ($r_{N,\max}$) test on a 3-bus looped network:

```python
from ee_sim_lab.state_estimation import Branch, Measurement, solve_dc_wls_state_estimation

branches = [Branch(0, 1, 0.1), Branch(0, 2, 0.2), Branch(1, 2, 0.25)]
measurements = [
    Measurement("P01", "flow", 0, 1, 0.50, 0.01),
    Measurement("P02", "flow", 0, 2, 0.40, 0.01),
    Measurement("P12_BAD", "flow", 1, 2, 0.37, 0.01),  # +0.25 pu gross error
    Measurement("P0", "injection", 0, None, 0.90, 0.01),
    Measurement("P1", "injection", 1, None, -0.38, 0.01),
    Measurement("P2", "injection", 2, None, -0.52, 0.01),
]
est = solve_dc_wls_state_estimation(3, branches, measurements)
print(f"Bad data suspected: {est.bad_data_suspected}, suspect={measurements[est.largest_nr_index].label} (r_N={est.largest_nr_value:.2f})")
```

## 3. Thermal Economic Dispatch with Kron Transmission Losses

```python
from ee_sim_lab.economic_dispatch import ThermalUnit, solve_economic_dispatch

fleet = [
    ThermalUnit("Remote_Coal", a=300.0, b=6.0, c=0.005, p_min_mw=50.0, p_max_mw=400.0, b_loss_per_mw=0.0002),
    ThermalUnit("Local_Gas", a=300.0, b=6.0, c=0.005, p_min_mw=50.0, p_max_mw=400.0, b_loss_per_mw=0.0),
]
res = solve_economic_dispatch(fleet, demand_mw=300.0)
print(f"Lambda={res.lambda_marginal:.3f}/MWh, Losses={res.total_losses_mw:.2f} MW, Dispatch={res.dispatch_mw}")
```
