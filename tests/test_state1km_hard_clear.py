import numpy as np
import pytest

from modis_majortom.eo_data.modis import MODISQCMask


def _reference_clear(qa, nobs):
    """Copy of modis_s2.qa.state_clear from the s2-resolution project."""
    qa = qa.astype(np.uint32)
    clear = (qa != 65535) & (nobs > 0) & ((qa & 3) == 0)
    clear &= ((qa >> 8) & 3) == 0
    for bit in (2, 10, 12, 13, 15):
        clear &= ((qa >> bit) & 1) == 0
    return clear


def test_hard_clear_matches_reference_on_all_words():
    qa = np.arange(65536, dtype=np.uint16)
    nobs = np.ones_like(qa)
    nobs[::7] = 0
    mask = MODISQCMask.state_1km_cloud_mask(qa, algorithm="hard_clear", num_observations=nobs)
    np.testing.assert_array_equal(mask, ~_reference_clear(qa, nobs))


def test_hard_clear_without_obs_and_aerosol_not_filtered():
    qa = np.array([0, 0b11 << 6, 0b11, 1 << 9, 1 << 13, 65535], np.uint16)
    mask = MODISQCMask.state_1km_cloud_mask(qa, algorithm="hard_clear")
    np.testing.assert_array_equal(mask, [False, False, True, True, True, True])


def test_hard_clear_rejects_lossy_input():
    with pytest.raises(ValueError):
        MODISQCMask.state_1km_cloud_mask(np.array([0.0]), algorithm="hard_clear")
