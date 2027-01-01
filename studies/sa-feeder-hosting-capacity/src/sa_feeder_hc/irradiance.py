"""East London, Eastern Cape solar irradiance and PV yield modeling using pvlib.

Coordinates: East London, Eastern Cape, South Africa (-33.0153 S, 27.9116 E, elev. 43 m).
Primary weather source: Open-Meteo Historical Weather API (2024 ERA5/reanalysis hourly data,
8,784 hours, Africa/Johannesburg UTC+2), saved locally for offline reproducibility.
Secondary / clear-sky baseline: pvlib Ineichen clear-sky model.

Note on PVGIS: The JRC PVGIS TMY API (re.jrc.ec.europa.eu) returned a scheduled maintenance
notice ("temporarily unavailable until 4 January") when queried on 1 January 2027.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pvlib

EAST_LONDON_LAT = -33.0153
EAST_LONDON_LON = 27.9116
EAST_LONDON_ALT_M = 43.0
EAST_LONDON_TZ = "Africa/Johannesburg"

# North-facing (azimuth=0 in pvlib: N=0, E=90, S=180, W=270), latitude tilt
DEFAULT_TILT_DEG = 33.0
DEFAULT_AZIMUTH_DEG = 0.0
DEFAULT_ALBEDO = 0.20


def load_open_meteo_east_london(json_path: str | Path) -> pd.DataFrame:
    """Load East London 2024 hourly Open-Meteo weather JSON into a tz-aware DataFrame.

    Returns columns: ghi (W/m2), dni (W/m2), dhi (W/m2), temp_air (degC), wind_speed (m/s).
    """
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    hourly = raw["hourly"]
    times = pd.to_datetime(hourly["time"]).tz_localize(EAST_LONDON_TZ)
    df = pd.DataFrame(
        {
            "ghi": pd.Series(hourly["shortwave_radiation"], dtype=float).fillna(0.0).clip(lower=0.0).to_numpy(),
            "dni": pd.Series(hourly["direct_normal_irradiance"], dtype=float).fillna(0.0).clip(lower=0.0).to_numpy(),
            "dhi": pd.Series(hourly["diffuse_radiation"], dtype=float).fillna(0.0).clip(lower=0.0).to_numpy(),
            "temp_air": pd.Series(hourly["temperature_2m"], dtype=float).ffill().bfill().to_numpy(),
            "wind_speed": pd.Series(hourly["wind_speed_10m"], dtype=float).ffill().bfill().clip(lower=0.0).to_numpy() / 3.6,
        },
        index=times,
    )
    return df


def compute_clearsky_day(date_str: str = "2024-12-21") -> pd.DataFrame:
    """Compute 24-hour Ineichen clear-sky irradiance for East London on a given date (SAST)."""
    times = pd.date_range(
        f"{date_str} 00:00",
        periods=24,
        freq="1h",
        tz=EAST_LONDON_TZ,
    )
    loc = pvlib.location.Location(
        latitude=EAST_LONDON_LAT,
        longitude=EAST_LONDON_LON,
        tz=EAST_LONDON_TZ,
        altitude=EAST_LONDON_ALT_M,
        name="East London",
    )
    cs = loc.get_clearsky(times, model="ineichen")
    cs["temp_air"] = 25.0 + 4.0 * np.sin(np.pi * (np.arange(24) - 8.0) / 12.0)
    cs["wind_speed"] = 3.0
    return cs[["ghi", "dni", "dhi", "temp_air", "wind_speed"]]


def compute_pv_ac_per_kwp(
    weather: pd.DataFrame,
    tilt_deg: float = DEFAULT_TILT_DEG,
    azimuth_deg: float = DEFAULT_AZIMUTH_DEG,
    albedo: float = DEFAULT_ALBEDO,
    gamma_pdc: float = -0.004,
    inverter_eta_nom: float = 0.96,
    system_losses: float = 0.08,
) -> pd.DataFrame:
    """Convert hourly GHI/DNI/DHI + weather into AC output in kW per kWp installed DC.

    Uses pvlib solar position, isotropic sky POA transposition, Faiman cell temperature,
    and PVWatts DC + inverter efficiency with derating losses (soiling, wiring, mismatch).
    """
    loc = pvlib.location.Location(
        latitude=EAST_LONDON_LAT,
        longitude=EAST_LONDON_LON,
        tz=EAST_LONDON_TZ,
        altitude=EAST_LONDON_ALT_M,
    )
    # Shift by +30 min for midpoint solar position of hourly-averaged irradiance
    mid_times = weather.index + pd.Timedelta(minutes=30)
    solpos = loc.get_solarposition(mid_times)
    solpos.index = weather.index

    poa = pvlib.irradiance.get_total_irradiance(
        surface_tilt=tilt_deg,
        surface_azimuth=azimuth_deg,
        solar_zenith=solpos["apparent_zenith"],
        solar_azimuth=solpos["azimuth"],
        dni=weather["dni"],
        ghi=weather["ghi"],
        dhi=weather["dhi"],
        albedo=albedo,
        model="isotropic",
    )
    poa_global = poa["poa_global"].fillna(0.0).clip(lower=0.0)

    # Faiman cell temperature model (degC)
    temp_cell = pvlib.temperature.faiman(
        poa_global=poa_global,
        temp_air=weather["temp_air"],
        wind_speed=weather["wind_speed"],
    )

    # PVWatts DC output per 1.0 kWp STC (1000 W/m2, 25 degC)
    p_dc_kw = pvlib.pvsystem.pvwatts_dc(
        effective_irradiance=poa_global,
        temp_cell=temp_cell,
        pdc0=1.0,
        gamma_pdc=gamma_pdc,
        temp_ref=25.0,
    ).clip(lower=0.0)

    # Apply system derating (wiring, soiling, mismatch) and inverter efficiency + 1.0 kW AC clip
    p_ac_kw = (p_dc_kw * (1.0 - system_losses) * inverter_eta_nom).clip(lower=0.0, upper=1.0)
    # Zero out when sun is below horizon
    p_ac_kw = p_ac_kw.where(solpos["apparent_elevation"] > 0.0, 0.0)

    return pd.DataFrame(
        {
            "ghi": weather["ghi"],
            "poa_global": poa_global,
            "temp_cell": temp_cell,
            "p_ac_kw_per_kwp": p_ac_kw,
        },
        index=weather.index,
    )
