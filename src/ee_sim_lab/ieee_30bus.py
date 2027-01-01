"""IEEE 30-Bus Transmission Benchmark Network (100 MVA base) for ee-sim-lab.

Standard IEEE 30-bus test case (standard data with off-nominal transformer taps
0.978, 0.969, 0.932, 0.968 and bus shunts 19 MVAr at bus 10 and 4.3 MVAr at bus 24)
solved via pure-Python polar AC Newton-Raphson and DC linearized power flow.
"""

from __future__ import annotations

from ee_sim_lab.ieee_power_flow import BranchSpec, BusSpec


def ieee_30bus_benchmark() -> tuple[list[BusSpec], list[BranchSpec]]:
    """Return (buses, branches) for the standard 30-bus, 41-branch IEEE test system."""
    buses = [
        BusSpec(0, "Bus 1 Slack", "SLACK", v_pu=1.060, angle_rad=0.0),
        BusSpec(1, "Bus 2 Gen", "PV", v_pu=1.045, p_gen_pu=0.40, p_load_pu=0.217, q_load_pu=0.127),
        BusSpec(2, "Bus 3", "PQ", p_load_pu=0.024, q_load_pu=0.012),
        BusSpec(3, "Bus 4", "PQ", p_load_pu=0.076, q_load_pu=0.016),
        BusSpec(4, "Bus 5 Gen", "PV", v_pu=1.010, p_load_pu=0.942, q_load_pu=0.190),
        BusSpec(5, "Bus 6", "PQ"),
        BusSpec(6, "Bus 7", "PQ", p_load_pu=0.228, q_load_pu=0.109),
        BusSpec(7, "Bus 8 Gen", "PV", v_pu=1.010, p_load_pu=0.300, q_load_pu=0.300),
        BusSpec(8, "Bus 9", "PQ"),
        BusSpec(9, "Bus 10", "PQ", p_load_pu=0.058, q_load_pu=0.020, b_shunt_pu=0.19),
        BusSpec(10, "Bus 11 Gen", "PV", v_pu=1.082),
        BusSpec(11, "Bus 12", "PQ", p_load_pu=0.112, q_load_pu=0.075),
        BusSpec(12, "Bus 13 Gen", "PV", v_pu=1.071),
        BusSpec(13, "Bus 14", "PQ", p_load_pu=0.062, q_load_pu=0.016),
        BusSpec(14, "Bus 15", "PQ", p_load_pu=0.082, q_load_pu=0.025),
        BusSpec(15, "Bus 16", "PQ", p_load_pu=0.035, q_load_pu=0.018),
        BusSpec(16, "Bus 17", "PQ", p_load_pu=0.090, q_load_pu=0.058),
        BusSpec(17, "Bus 18", "PQ", p_load_pu=0.032, q_load_pu=0.009),
        BusSpec(18, "Bus 19", "PQ", p_load_pu=0.095, q_load_pu=0.034),
        BusSpec(19, "Bus 20", "PQ", p_load_pu=0.022, q_load_pu=0.007),
        BusSpec(20, "Bus 21", "PQ", p_load_pu=0.175, q_load_pu=0.112),
        BusSpec(21, "Bus 22", "PQ"),
        BusSpec(22, "Bus 23", "PQ", p_load_pu=0.032, q_load_pu=0.016),
        BusSpec(23, "Bus 24", "PQ", p_load_pu=0.087, q_load_pu=0.067, b_shunt_pu=0.043),
        BusSpec(24, "Bus 25", "PQ"),
        BusSpec(25, "Bus 26", "PQ", p_load_pu=0.035, q_load_pu=0.023),
        BusSpec(26, "Bus 27", "PQ"),
        BusSpec(27, "Bus 28", "PQ"),
        BusSpec(28, "Bus 29", "PQ", p_load_pu=0.024, q_load_pu=0.009),
        BusSpec(29, "Bus 30", "PQ", p_load_pu=0.106, q_load_pu=0.019),
    ]
    branches = [
        BranchSpec(0, 1, 0.0192, 0.0575, 0.0528),
        BranchSpec(0, 2, 0.0452, 0.1652, 0.0408),
        BranchSpec(1, 3, 0.0570, 0.1737, 0.0368),
        BranchSpec(2, 3, 0.0132, 0.0379, 0.0084),
        BranchSpec(1, 4, 0.0472, 0.1983, 0.0418),
        BranchSpec(1, 5, 0.0581, 0.1763, 0.0374),
        BranchSpec(3, 5, 0.0119, 0.0414, 0.0090),
        BranchSpec(4, 6, 0.0460, 0.1160, 0.0204),
        BranchSpec(5, 6, 0.0267, 0.0820, 0.0170),
        BranchSpec(5, 7, 0.0120, 0.0420, 0.0090),
        BranchSpec(5, 8, 0.0000, 0.2080, 0.0000, tap=0.978),
        BranchSpec(5, 9, 0.0000, 0.5560, 0.0000, tap=0.969),
        BranchSpec(8, 10, 0.0000, 0.2080, 0.0000),
        BranchSpec(8, 9, 0.0000, 0.1100, 0.0000),
        BranchSpec(3, 11, 0.0000, 0.2560, 0.0000, tap=0.932),
        BranchSpec(11, 12, 0.0000, 0.1400, 0.0000),
        BranchSpec(11, 13, 0.1231, 0.2559, 0.0000),
        BranchSpec(11, 14, 0.0662, 0.1304, 0.0000),
        BranchSpec(11, 15, 0.0945, 0.1987, 0.0000),
        BranchSpec(13, 14, 0.2210, 0.1997, 0.0000),
        BranchSpec(15, 16, 0.0524, 0.1923, 0.0000),
        BranchSpec(14, 17, 0.1073, 0.2185, 0.0000),
        BranchSpec(17, 18, 0.0639, 0.1292, 0.0000),
        BranchSpec(18, 19, 0.0340, 0.0680, 0.0000),
        BranchSpec(9, 19, 0.0936, 0.2090, 0.0000),
        BranchSpec(9, 16, 0.0324, 0.0845, 0.0000),
        BranchSpec(9, 20, 0.0348, 0.0749, 0.0000),
        BranchSpec(9, 21, 0.0727, 0.1499, 0.0000),
        BranchSpec(20, 21, 0.0116, 0.0236, 0.0000),
        BranchSpec(14, 22, 0.1000, 0.2020, 0.0000),
        BranchSpec(21, 23, 0.1150, 0.1790, 0.0000),
        BranchSpec(22, 23, 0.1320, 0.2700, 0.0000),
        BranchSpec(23, 24, 0.1885, 0.3292, 0.0000),
        BranchSpec(24, 25, 0.2544, 0.3800, 0.0000),
        BranchSpec(24, 26, 0.1093, 0.2087, 0.0000),
        BranchSpec(27, 26, 0.0000, 0.3960, 0.0000, tap=0.968),
        BranchSpec(26, 28, 0.2198, 0.4153, 0.0000),
        BranchSpec(26, 29, 0.3202, 0.6027, 0.0000),
        BranchSpec(28, 29, 0.2399, 0.4533, 0.0000),
        BranchSpec(7, 27, 0.0636, 0.2000, 0.0428),
        BranchSpec(5, 27, 0.0169, 0.0599, 0.0130),
    ]
    return buses, branches
