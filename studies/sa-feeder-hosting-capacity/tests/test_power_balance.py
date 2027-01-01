"""Verification Test 2: Global active power balance and physical monotonicity on CIGRE LV."""

from sa_feeder_hc.irradiance import compute_clearsky_day, compute_pv_ac_per_kwp
from sa_feeder_hc.simulation import simulate_feeder_day


def test_global_power_balance_every_hour():
    cs = compute_clearsky_day("2024-12-21")
    pv = compute_pv_ac_per_kwp(cs)["p_ac_kw_per_kwp"].to_numpy()
    res = simulate_feeder_day(pv, pv_penetration_pct=80.0, bess_kwh_per_kwp=2.0, inverter_pf=0.95)
    assert float(res.hourly["balance_err_mw"].max()) < 1e-6


def test_pv_raises_midday_voltage_and_bess_reduces_it():
    cs = compute_clearsky_day("2024-12-21")
    pv = compute_pv_ac_per_kwp(cs)["p_ac_kw_per_kwp"].to_numpy()

    r0 = simulate_feeder_day(pv, pv_penetration_pct=0.0, bess_kwh_per_kwp=0.0)
    r100 = simulate_feeder_day(pv, pv_penetration_pct=100.0, bess_kwh_per_kwp=0.0)
    r100_b2 = simulate_feeder_day(pv, pv_penetration_pct=100.0, bess_kwh_per_kwp=2.0)
    r100_pf95 = simulate_feeder_day(pv, pv_penetration_pct=100.0, bess_kwh_per_kwp=0.0, inverter_pf=0.95)

    assert r100.v_max_pu > r0.v_max_pu
    assert r100_b2.v_max_pu < r100.v_max_pu
    assert r100_b2.max_reverse_flow_kw < r100.max_reverse_flow_kw
    assert r100_pf95.v_max_pu < r100.v_max_pu
