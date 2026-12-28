# Tutorial: Simplified South African Energy Digital Twin in `ee-sim-lab`

> **Model Scope Disclaimer:** `ee_sim_lab.sa_digital_twin` is a simplified, reproducible
> 2-zone educational and research model using public aggregate assumptions. It is **not**
> an operational Eskom/NTCSA SCADA or grid dispatch model and uses zero confidential data.

## 1. Compare Coal EAF Scenarios (55% vs 70%)

```python
from ee_sim_lab.sa_digital_twin import SAGridScenario, simulate_sa_24h_dispatch

for eaf in (0.55, 0.62, 0.70):
    res = simulate_sa_24h_dispatch(SAGridScenario(name=f"EAF_{int(eaf*100)}", coal_eaf=eaf))
    print(
        f"{res['scenario']}: RE={res['re_share_pct']}% | OCGT={res['ocgt_mwh']} MWh | "
        f"Unserved={res['unserved_mwh']} MWh (Max Stage {res['implied_max_stage']})"
    )
```

## 2. Quantify Northern Cape Corridor Transmission Congestion

```python
tight = simulate_sa_24h_dispatch(
    SAGridScenario(name="Tight_Corridor", solar_pv_installed_mw=12000.0, corridor_limit_mw=4000.0)
)
wide = simulate_sa_24h_dispatch(
    SAGridScenario(name="Wide_Corridor", solar_pv_installed_mw=12000.0, corridor_limit_mw=15000.0)
)
print("Tight corridor curtailed RE (MWh):", tight["curtailed_re_mwh"])
print("Wide corridor curtailed RE (MWh): ", wide["curtailed_re_mwh"])
```

## 3. Evaluate Utility-Scale BESS Peak Shaving

```python
no_bess = simulate_sa_24h_dispatch(SAGridScenario("No_BESS", coal_eaf=0.56, bess_power_mw=0, bess_energy_mwh=0))
bess = simulate_sa_24h_dispatch(SAGridScenario("With_BESS", coal_eaf=0.56, bess_power_mw=2500, bess_energy_mwh=10000))
print("OCGT + Unserved without BESS (MWh):", no_bess["ocgt_mwh"] + no_bess["unserved_mwh"])
print("OCGT + Unserved with BESS (MWh):   ", bess["ocgt_mwh"] + bess["unserved_mwh"])
```
