"""ee_sim_lab: Reproducible Electrical Engineering & South African Power-Systems Simulation Toolkit."""

from __future__ import annotations

__version__ = "1.0.0"

from ee_sim_lab.monte_carlo import (
    MonteCarloConfig,
    run_convergence_study,
    run_monte_carlo_microgrid,
    run_sensitivity_analysis,
)
from ee_sim_lab.registry import (
    list_simulations,
    run_all_simulations,
    run_simulation,
)

__all__ = [
    "__version__",
    "MonteCarloConfig",
    "list_simulations",
    "run_all_simulations",
    "run_convergence_study",
    "run_monte_carlo_microgrid",
    "run_sensitivity_analysis",
    "run_simulation",
]
