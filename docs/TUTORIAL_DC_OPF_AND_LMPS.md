# Tutorial: Congested DC Optimal Power Flow (DC-OPF) & Locational Marginal Prices

This tutorial demonstrates how transmission thermal congestion separates Locational
Marginal Prices (LMPs) and generates congestion rent ($\mu_{12} \cdot F_{12}^{\max}$)
on a 3-bus meshed network.

```python
from ee_sim_lab.optimal_power_flow import ThreeBusOPFSpec, solve_three_bus_dc_opf

uncongested = solve_three_bus_dc_opf(ThreeBusOPFSpec(demand_bus3_mw=180.0, f12_max_mw=100.0))
congested = solve_three_bus_dc_opf(ThreeBusOPFSpec(demand_bus3_mw=180.0, f12_max_mw=40.0))

print("Uncongested:", uncongested["p1_mw"], "MW /", uncongested["p2_mw"], "MW | LMP3:", uncongested["lmp_bus3_zar_per_mwh"])
print("Congested:  ", congested["p1_mw"], "MW /", congested["p2_mw"], "MW | LMP3:", congested["lmp_bus3_zar_per_mwh"], "| Rent: R", congested["congestion_rent_zar"])
```
