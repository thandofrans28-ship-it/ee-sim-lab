"""Verification Test 1: Compare pandapower AC load flow against exact analytical 2-bus solution."""

import math
import pandapower as pp


def exact_two_bus_voltage_pu(v_slack_kv: float, r_ohm: float, x_ohm: float, p_inj_mw: float, q_inj_mvar: float) -> float:
    """Exact analytical receiving-end voltage magnitude (p.u.) for a lossless-shunt 2-bus feeder."""
    v0 = v_slack_kv
    b = -(v0**2 + 2.0 * (r_ohm * p_inj_mw + x_ohm * q_inj_mvar))
    c = (r_ohm**2 + x_ohm**2) * (p_inj_mw**2 + q_inj_mvar**2)
    disc = b**2 - 4.0 * c
    assert disc >= 0.0
    v1_sq = (-b + math.sqrt(disc)) / 2.0
    return math.sqrt(v1_sq) / v0


def test_two_bus_pv_voltage_rise_and_losses_match_analytical():
    """Verify pandapower NR AC power flow matches closed-form 2-bus voltage & I^2R losses to <1e-8."""
    v_nom_kv = 0.4
    r_ohm = 0.12
    x_ohm = 0.03
    p_inj_mw = 0.060
    q_inj_mvar = -0.015

    net = pp.create_empty_network(f_hz=50.0)
    b0 = pp.create_bus(net, vn_kv=v_nom_kv)
    b1 = pp.create_bus(net, vn_kv=v_nom_kv)
    pp.create_ext_grid(net, bus=b0, vm_pu=1.0)
    pp.create_line_from_parameters(
        net,
        from_bus=b0,
        to_bus=b1,
        length_km=1.0,
        r_ohm_per_km=r_ohm,
        x_ohm_per_km=x_ohm,
        c_nf_per_km=0.0,
        max_i_ka=0.5,
    )
    pp.create_sgen(net, bus=b1, p_mw=p_inj_mw, q_mvar=q_inj_mvar)
    pp.runpp(net, algorithm="nr", numba=False)

    v1_pp = float(net.res_bus.at[b1, "vm_pu"])
    v1_exact = exact_two_bus_voltage_pu(v_nom_kv, r_ohm, x_ohm, p_inj_mw, q_inj_mvar)
    assert abs(v1_pp - v1_exact) < 1e-8

    v1_kv = v1_exact * v_nom_kv
    p_loss_exact_mw = r_ohm * (p_inj_mw**2 + q_inj_mvar**2) / (v1_kv**2)
    p_loss_pp_mw = float(net.res_line.at[0, "pl_mw"])
    assert abs(p_loss_pp_mw - p_loss_exact_mw) < 1e-9

    dv_lin = (r_ohm * p_inj_mw + x_ohm * q_inj_mvar) / (v_nom_kv**2)
    assert abs((1.0 + dv_lin) - v1_exact) < 0.005
