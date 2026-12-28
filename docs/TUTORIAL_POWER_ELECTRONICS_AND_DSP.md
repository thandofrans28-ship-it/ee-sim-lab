# Tutorial: Power Electronics, Machines, Control, RLC, DFT & Markets in `ee-sim-lab`

All modules below use pure Python standard library math with zero external dependencies.

## 1. Buck & Boost DC-DC Converters (CCM & Inductor ESR Efficiency)

```python
from ee_sim_lab.power_electronics import buck_converter_steady_state, boost_converter_steady_state

print("48V->24V Buck:", buck_converter_steady_state(48.0, 0.5, 10.0, 470e-6, 100e-6, 50e3, r_l_ohm=0.1))
print("12V->24V Boost:", boost_converter_steady_state(12.0, 0.5, 24.0, 220e-6, 220e-6, 50e3, r_l_ohm=0.2))
```

## 2. 400 V 50 Hz 3-Phase Induction Motor Torque-Slip Curve

```python
from ee_sim_lab.power_electronics import induction_motor_torque_slip

for slip in (0.02, 0.05, 0.20, 1.0):
    res = induction_motor_torque_slip(400.0, 50.0, 4, 0.641, 1.106, 0.332, 0.464, 26.3, slip)
    print(f"s={slip:.2f} | rpm={res['n_rotor_rpm']} | T={res['torque_nm']} Nm (Tmax={res['breakdown_torque_nm']} Nm)")
```

## 3. AC RLC Resonance, DFT Parseval Check & Merit-Order SMP Market Clearing

```python
import math
from ee_sim_lab.circuits_dsp_markets import (
    GeneratorBid, dft_spectrum, merit_order_market_clearing, rlc_series_analysis,
)

# 50 Hz Series RLC Resonance
val = 1.0 / (2.0 * math.pi * 50.0)
print("RLC @ 50 Hz:", rlc_series_analysis(10.0, val, val, 50.0))

# Exact DFT with Parseval Energy Check
sr, n = 800.0, 64
sig = [2.0 * math.sin(2.0 * math.pi * 50.0 * i / sr) for i in range(n)]
print("DFT:", dft_spectrum(sig, sr))

# Merit-Order Market Clearing
bids = [GeneratorBid("SolarPV", 500, 0), GeneratorBid("CoalBase", 1500, 650), GeneratorBid("OCGT", 600, 5800)]
print("Market Clearing @ 1800 MW:", merit_order_market_clearing(bids, 1800.0))
```
