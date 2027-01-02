"""Verification Test 4: East London solar irradiance & pvlib clear-sky sanity checks."""

from pathlib import Path
from sa_feeder_hc.irradiance import (
    compute_clearsky_day,
    compute_pv_ac_per_kwp,
    load_open_meteo_east_london,
)


def test_clearsky_east_london_night_zero_and_summer_peak():
    cs = compute_clearsky_day("2024-12-21")
    pv = compute_pv_ac_per_kwp(cs)
    assert float(pv["p_ac_kw_per_kwp"].iloc[0]) == 0.0
    assert float(pv["p_ac_kw_per_kwp"].iloc[1]) == 0.0
    peak = float(pv["p_ac_kw_per_kwp"].max())
    assert 0.65 <= peak <= 1.0


def test_open_meteo_east_london_2024_dataset():
    data_path = Path(__file__).resolve().parents[1] / "data" / "east_london_2024_open_meteo.json"
    df = load_open_meteo_east_london(data_path)
    assert len(df) == 8784
    annual_ghi = float(df["ghi"].sum() / 1000.0)
    assert 1500.0 <= annual_ghi <= 2100.0
