"""Tests for CalculationsMajorTom (transform/majortom.py) — pure MODIS
sinusoidal-projection math: lat/lon <-> sinusoidal <-> tile (h, v) <-> pixel.
"""
import math

from modis_majortom.transform.majortom import CalculationsMajorTom


def test_pixel_size_from_nominal_resolution():
    """Actual MODIS pixel size derives from pixels-per-tile, not the nominal label."""
    calc_250 = CalculationsMajorTom(pixel_size=250)
    calc_500 = CalculationsMajorTom(pixel_size=500)
    calc_1000 = CalculationsMajorTom(pixel_size=1000)

    assert math.isclose(calc_250.PIXEL_SIZE, 1111950 / 4800, rel_tol=1e-9)
    assert math.isclose(calc_500.PIXEL_SIZE, 1111950 / 2400, rel_tol=1e-9)
    assert math.isclose(calc_1000.PIXEL_SIZE, 1111950 / 1200, rel_tol=1e-9)


def test_latlon_to_sinu_at_origin():
    """(lat=0, lon=0) maps to the sinusoidal projection origin (0, 0)."""
    calc = CalculationsMajorTom()
    x, y = calc.latlon_to_sinu(0.0, 0.0)
    assert math.isclose(x, 0.0, abs_tol=1e-6)
    assert math.isclose(y, 0.0, abs_tol=1e-6)


def test_tile_origin_h0v0():
    """Tile (0, 0) origin is the top-left corner of the sinusoidal grid."""
    calc = CalculationsMajorTom()
    x0, y0 = calc.tile_origin(0, 0)
    assert math.isclose(x0, -20015109, rel_tol=1e-9)
    assert math.isclose(y0, 10007555, rel_tol=1e-9)


def test_global_pixel_matches_tile_pixel():
    """xy_to_global_pixel equals the tile-based pixel offset by the tile position."""
    calc = CalculationsMajorTom(pixel_size=250)
    for lat, lon in [(38.1, 21.6), (-37.4, -72.6), (16.6, -94.3), (0.5, 0.5)]:
        x, y = calc.latlon_to_sinu(lat, lon)
        h, v = calc.sinu_to_tile(x, y)
        row, col = calc.xy_to_pixel(x, y, h, v)
        g_row, g_col = calc.xy_to_global_pixel(x, y)
        assert (g_row, g_col) == (v * 4800 + row, h * 4800 + col)


def test_global_pixel_roundtrip_non_modis_resolution():
    """For a non-MODIS pixel size (VIIRS 375 m) a pixel's corner maps back to that pixel."""
    calc = CalculationsMajorTom(pixel_size=375)
    assert calc.PIXEL_SIZE == 375.0
    x, y = calc.latlon_to_sinu(37.73, 20.79)
    row, col = calc.xy_to_global_pixel(x, y)
    x0, y0 = calc.global_pixel_to_xy(row, col)
    assert x0 <= x < x0 + 375 and y0 - 375 < y <= y0
