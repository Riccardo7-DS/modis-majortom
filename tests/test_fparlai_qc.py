import numpy as np

from modis_majortom.transform.dataset import (
    FPARLAI_SCF_BACKUP_GEOMETRY,
    FPARLAI_SCF_BACKUP_OTHER,
    FPARLAI_SCF_MAIN,
    FPARLAI_SCF_MAIN_SATURATED,
    _fparlai_qc_bad,
    fparlai_qc_fields,
)


def _qc(modland=0, sensor=0, dead=0, cloud=0, scf=0):
    return np.uint8(modland | sensor << 1 | dead << 2 | cloud << 3 | scf << 5)


def test_fields_decode_every_bit_group():
    qc = np.array([_qc(1, 1, 1, 0b10, 0b011)], np.uint8)
    f = fparlai_qc_fields(qc)
    assert (f["modland"][0], f["sensor"][0], f["dead_detector"][0], f["cloud_state"][0], f["scf"][0]) == (1, 1, 1, 2, 3)


def test_saturated_main_retrieval_is_kept():
    # The pre-2026-12-21 decode read bit 5 (SCF low bit) as cloud and dropped these high-LAI pixels.
    assert not _fparlai_qc_bad(np.array([_qc(scf=FPARLAI_SCF_MAIN_SATURATED)]))[0]
    assert not _fparlai_qc_bad(np.array([_qc(scf=FPARLAI_SCF_MAIN, sensor=1)]))[0]


def test_backup_and_cloudy_are_excluded():
    bad = _fparlai_qc_bad(np.array([
        _qc(modland=1, scf=FPARLAI_SCF_BACKUP_GEOMETRY),
        _qc(modland=1, scf=FPARLAI_SCF_BACKUP_OTHER),
        _qc(cloud=0b01),   # significant clouds: kept by the old decode
        _qc(cloud=0b10),   # mixed
        _qc(cloud=0b11),   # not set
    ], np.uint8))
    assert bad.all()


def test_all_words_match_the_rule():
    qc = np.arange(256, dtype=np.uint8)
    expected = ((qc & 1) != 0) | (((qc >> 3) & 3) != 0)
    np.testing.assert_array_equal(_fparlai_qc_bad(qc), expected)
