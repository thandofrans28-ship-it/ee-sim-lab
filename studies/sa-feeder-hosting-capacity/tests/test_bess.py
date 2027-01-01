"""Verification Test 3: BESS energy conservation, SoC bounds, and zero-capacity identity."""

import numpy as np
from sa_feeder_hc.bess import BessParams, simulate_bess_day


def test_bess_energy_conservation_and_soc_bounds():
    pv = np.array([0, 0, 0, 0, 0, 0, 0.5, 2, 4, 6, 8, 9, 9.5, 9, 7, 5, 2, 0.3, 0, 0, 0, 0, 0, 0], dtype=float)
    load = np.array([1.2] * 6 + [2.5, 2.5, 1.5, 1.2, 1.0, 1.0, 1.0, 1.0, 1.2, 1.5, 2.0, 3.5, 4.5, 5.0, 4.5, 3.5, 2.5, 1.5], dtype=float)
    params = BessParams(energy_kwh=15.0, c_rate=0.5, eta_ch=0.95, eta_dis=0.95, soc_min=0.10, soc_max=0.90, soc_init=0.25)

    out = simulate_bess_day(pv, load, params)
    assert np.all(out["soc"] >= params.soc_min - 1e-12)
    assert np.all(out["soc"] <= params.soc_max + 1e-12)
    assert np.all(out["p_ch_kw"] <= params.p_max_kw + 1e-12)
    assert np.all(out["p_dis_kw"] <= params.p_max_kw + 1e-12)

    delta_stored = (out["soc_end"][0] - params.soc_init) * params.energy_kwh
    rhs = params.eta_ch * out["p_ch_kw"].sum() - out["p_dis_kw"].sum() / params.eta_dis
    assert abs(delta_stored - rhs) < 1e-9


def test_zero_bess_returns_zero_power():
    pv = np.ones(24) * 5.0
    load = np.ones(24) * 2.0
    out = simulate_bess_day(pv, load, BessParams(energy_kwh=0.0))
    assert np.allclose(out["p_bess_net_kw"], 0.0)
