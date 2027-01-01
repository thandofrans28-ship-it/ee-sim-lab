"""Publication-quality Matplotlib figures for Project Hyperion #1."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .network import V_MAX_NRS048_PU, V_MAX_PLANNING_PU, V_MIN_NRS048_PU

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.3,
    }
)


def plot_irradiance_overview(
    annual_pv: pd.DataFrame,
    peak_day_pv: pd.DataFrame,
    clearsky_pv: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))

    monthly_ghi = annual_pv["ghi"].resample("ME").sum() / 1000.0
    monthly_yield = annual_pv["p_ac_kw_per_kwp"].resample("ME").sum()
    months = [d.strftime("%b") for d in monthly_ghi.index]
    x = np.arange(len(months))
    w = 0.38
    ax1.bar(x - w / 2, monthly_ghi.values, width=w, color="#f59e0b", label="GHI (kWh/m²)")
    ax1.bar(x + w / 2, monthly_yield.values, width=w, color="#2563eb", label="PV AC yield (kWh/kWp)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(months)
    ax1.set_ylabel("Monthly total (kWh/m² or kWh/kWp)")
    ax1.set_title("East London 2024 Monthly Solar Resource (Open-Meteo)")
    ax1.legend()

    hrs = np.arange(24)
    ax2.plot(hrs, clearsky_pv["poa_global"].values, "--", color="#dc2626", lw=2, label="Clear-sky Dec 21 POA (pvlib)")
    ax2.plot(hrs, peak_day_pv["poa_global"].values, "-", color="#2563eb", lw=2, label="2024 Peak-GHI Day POA (Open-Meteo)")
    ax2.set_xlabel("Hour of day (SAST, UTC+2)")
    ax2.set_ylabel("Plane-of-Array Irradiance (W/m²)")
    ax2.set_xlim(0, 23)
    ax2.set_title("Peak Summer Diurnal POA Irradiance (33° N-facing)")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_voltage_vs_penetration(sweep_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    colors = {0.0: "#dc2626", 1.0: "#d97706", 2.0: "#2563eb", 3.0: "#059669"}

    for ax, pf, title in [
        (ax1, 1.0, "Unity Inverter Power Factor (PF = 1.00)"),
        (ax2, 0.95, "Inductive Q-Absorption (PF = 0.95)"),
    ]:
        for bess in [0.0, 1.0, 2.0, 3.0]:
            sub = sweep_df[
                (sweep_df["inverter_pf"] == pf) & (sweep_df["bess_kwh_per_kwp"] == bess)
            ].sort_values("pv_penetration_pct")
            ax.plot(
                sub["pv_penetration_pct"],
                sub["v_max_pu"],
                marker="o",
                ms=4,
                lw=2,
                color=colors[bess],
                label=f"BESS {bess:.0f} kWh/kWp",
            )
        ax.axhline(V_MAX_NRS048_PU, color="#991b1b", ls="--", lw=1.4, label="NRS 048-2 Max (1.10 p.u.)")
        ax.axhline(V_MAX_PLANNING_PU, color="#6b7280", ls=":", lw=1.4, label="Planning Margin (1.05 p.u.)")
        ax.set_xlabel("PV Penetration (% of 500 kVA Trafo R0-R1)")
        ax.set_title(title)
        ax.legend(loc="upper left")

    ax1.set_ylabel("Maximum LV Bus Voltage V_max (p.u.)")
    fig.suptitle("CIGRE LV Residential Feeder: Peak Voltage Rise vs PV Penetration & BESS", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_losses_and_trafo(sweep_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    colors = {0.0: "#dc2626", 1.0: "#d97706", 2.0: "#2563eb", 3.0: "#059669"}
    sub_pf = sweep_df[sweep_df["inverter_pf"] == 1.0]

    for bess in [0.0, 1.0, 2.0, 3.0]:
        sub = sub_pf[sub_pf["bess_kwh_per_kwp"] == bess].sort_values("pv_penetration_pct")
        ax1.plot(
            sub["pv_penetration_pct"],
            sub["total_res_loss_kwh"],
            marker="o",
            ms=4,
            lw=2,
            color=colors[bess],
            label=f"BESS {bess:.0f} kWh/kWp",
        )
        ax2.plot(
            sub["pv_penetration_pct"],
            sub["max_trafo_loading_pct"],
            marker="s",
            ms=4,
            lw=2,
            color=colors[bess],
            label=f"BESS {bess:.0f} kWh/kWp",
        )

    ax1.set_xlabel("PV Penetration (% of 500 kVA Trafo)")
    ax1.set_ylabel("Daily Residential Feeder Losses (kWh/day)")
    ax1.set_title("Feeder Active Power Losses (Lines + Trafo R0-R1)")
    ax1.legend()

    ax2.axhline(100.0, color="#991b1b", ls="--", lw=1.4, label="Thermal Rating (100%)")
    ax2.set_xlabel("PV Penetration (% of 500 kVA Trafo)")
    ax2.set_ylabel("Peak Transformer Loading (%)")
    ax2.set_title("Trafo R0-R1 Peak Loading vs PV Penetration")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_diurnal_comparison(
    res_base: pd.DataFrame,
    res_pv_only: pd.DataFrame,
    res_pv_bess: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    hrs = res_base["hour"]

    ax1.plot(hrs, res_base["v_tail_r18_pu"], "-", lw=2, color="#374151", label="0% PV (Baseline)")
    ax1.plot(hrs, res_pv_only["v_tail_r18_pu"], "-", lw=2, color="#dc2626", label="100% PV (500 kWp), No BESS")
    ax1.plot(hrs, res_pv_bess["v_tail_r18_pu"], "-", lw=2, color="#059669", label="100% PV + 2 kWh/kWp BESS")
    ax1.axhline(V_MAX_PLANNING_PU, color="#6b7280", ls=":", lw=1.3, label="1.05 p.u. margin")
    ax1.axhline(V_MIN_NRS048_PU, color="#991b1b", ls="--", lw=1.3, label="0.90 p.u. NRS 048-2 min")
    ax1.set_xlabel("Hour of day (SAST)")
    ax1.set_ylabel("Tail Bus R18 Voltage (p.u.)")
    ax1.set_title("Diurnal Voltage Profile at Feeder Tail (Bus R18)")
    ax1.set_xlim(0, 23)
    ax1.legend(loc="lower left", fontsize=8)

    ax2.plot(hrs, res_base["trafo_p_hv_kw"], "-", lw=2, color="#374151", label="0% PV (Baseline)")
    ax2.plot(hrs, res_pv_only["trafo_p_hv_kw"], "-", lw=2, color="#dc2626", label="100% PV, No BESS")
    ax2.plot(hrs, res_pv_bess["trafo_p_hv_kw"], "-", lw=2, color="#059669", label="100% PV + 2 kWh/kWp BESS")
    ax2.axhline(0.0, color="#111827", ls="-", lw=1.0)
    ax2.set_xlabel("Hour of day (SAST)")
    ax2.set_ylabel("Trafo R0-R1 Net Import (+kW) / Reverse Flow (-kW)")
    ax2.set_title("MV/LV Transformer Power Flow (Peak Summer Day)")
    ax2.set_xlim(0, 23)
    ax2.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
