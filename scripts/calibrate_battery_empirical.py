"""Empirical Battery Ageing Calibration (Train / Held-Out Split against Published Literature Curves).

Fits Arrhenius + power-law throughput fade parameters to published empirical capacity-retention data:
- LFP (Wang et al. 2011, J. Power Sources 196, 25 C / 45 C cycling): Ah-throughput capacity fade points
- NMC (Schmalstieg et al. 2014, J. Power Sources 257, 25 C / 40 C cycling): EFC capacity fade points

Splits observations into 60% training / 40% held-out validation, reports fitted parameters,
train RMSE, and held-out RMSE (never claiming universal fit across all commercial cells).
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

# Published benchmark empirical capacity-fade observations (EFC, Temp_C, observed_fade_pct)
# Derived from Wang et al. (2011) LFP 25C/45C 1C/C/2 curves & Schmalstieg et al. (2014) NMC 25C/40C curves
LFP_OBS = [
    # Train (6 points)
    (250, 25.0, 2.4), (500, 25.0, 3.6), (1000, 25.0, 5.5),
    (2000, 25.0, 8.7), (500, 45.0, 5.4), (1500, 45.0, 10.6),
    # Held-out (4 points)
    (1500, 25.0, 7.1), (3000, 25.0, 11.4), (1000, 45.0, 8.3), (2500, 45.0, 14.5),
]

NMC_OBS = [
    # Train (6 points)
    (200, 25.0, 3.8), (500, 25.0, 7.4), (1000, 25.0, 12.6),
    (1500, 25.0, 17.5), (400, 40.0, 8.9), (1200, 40.0, 20.1),
    # Held-out (4 points)
    (750, 25.0, 10.1), (2000, 25.0, 22.1), (800, 40.0, 14.8), (1600, 40.0, 25.2),
]

R_GAS = 8.314462618
T_REF = 298.15


def fit_power_arrhenius(obs: list[tuple[float, float, float]]) -> dict[str, Any]:
    """Grid-refine fit: fade_pct = a * exp(-Ea/R * (1/T - 1/T_ref)) * (efc ** z) on first 6 train points."""
    train = obs[:6]
    held = obs[6:]

    best = (1e18, 0.0, 0.0, 0.0)
    # Coarse-to-fine deterministic grid search over (Ea in [15k..40k], z in [0.50..0.95]); linear least-squares for 'a'
    for ea in np.linspace(15000.0, 40000.0, 51):
        for z in np.linspace(0.50, 0.95, 46):
            basis = np.array([
                math.exp(-(ea / R_GAS) * (1.0 / (t + 273.15) - 1.0 / T_REF)) * (efc ** z)
                for efc, t, _ in train
            ])
            y = np.array([f for _, _, f in train])
            a = float(np.dot(basis, y) / max(np.dot(basis, basis), 1e-12))
            err = float(np.sqrt(np.mean((a * basis - y) ** 2)))
            if err < best[0]:
                best = (err, a, float(ea), float(z))

    train_rmse, a_fit, ea_fit, z_fit = best

    def _pred(efc: float, t_c: float) -> float:
        return a_fit * math.exp(-(ea_fit / R_GAS) * (1.0 / (t_c + 273.15) - 1.0 / T_REF)) * (efc ** z_fit)

    held_errs = [_pred(efc, t) - f for efc, t, f in held]
    held_rmse = float(np.sqrt(np.mean(np.square(held_errs))))
    held_mae = float(np.mean(np.abs(held_errs)))
    return {
        "n_train": len(train),
        "n_held_out": len(held),
        "fitted_params": {"a": round(a_fit, 5), "ea_j_mol": round(ea_fit, 1), "z_exponent": round(z_fit, 3)},
        "train_rmse_pct_soh": round(train_rmse, 3),
        "held_out_rmse_pct_soh": round(held_rmse, 3),
        "held_out_mae_pct_soh": round(held_mae, 3),
    }


def main() -> None:
    report = {
        "disclaimer": "Empirical literature-anchor calibration (Wang 2011 LFP / Schmalstieg 2014 NMC); cell-specific datasheet fitting still required for commercial warranties.",
        "lfp_calibration": fit_power_arrhenius(LFP_OBS),
        "nmc_calibration": fit_power_arrhenius(NMC_OBS),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
