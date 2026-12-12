"""Envelope-dip repair: undetected cloud runs are bridged, real drops are kept."""
import unittest

import numpy as np

from modis_majortom.transform.ndvi_whittaker import WhittakerPipeline, _fit_envelope
from modis_majortom.transform.whittaker_features import envelope_dip

try:
    import modape.whittaker  # noqa: F401
    HAVE_MODAPE = True
except ImportError:
    HAVE_MODAPE = False


@unittest.skipUnless(HAVE_MODAPE, "modape not installed")
class DipRepairTests(unittest.TestCase):
    T = 92

    def _fit(self, y: np.ndarray, dip_repair: float | None) -> np.ndarray:
        w = np.ones(self.T)
        return np.asarray(_fit_envelope(y.astype(np.float64), w, WhittakerPipeline._LLAS, 0.99,
                                        dip_repair=dip_repair))

    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        t = np.arange(self.T)
        self.truth = 0.55 + 0.1 * np.sin(2 * np.pi * t / 120)
        self.noise = rng.normal(0, 0.015, self.T)

    def test_undetected_cloud_run_is_bridged(self) -> None:
        y = self.truth + self.noise
        # 3 weeks of cloud flagged as clear: the single-pass envelope (λ ≥ 10) bridges runs
        # up to ~2 weeks on its own but sags into longer ones.
        y[40:61] = 0.25 + self.noise[40:61]
        before = self._fit(y, None)
        after = self._fit(y, 0.10)
        self.assertGreater(float(envelope_dip(before).max()), 0.10)
        self.assertLess(float(np.abs(after[40:61] - self.truth[40:61]).max()), 0.03)
        # Away from the run the repair must not make things worse (the upper envelope sits
        # ~3σ above the truth by design, so compare against the single-pass error).
        outside = np.r_[0:40, 61:self.T]
        err = lambda z: float(np.abs(z[outside] - self.truth[outside]).max())  # noqa: E731
        self.assertLessEqual(err(after), err(before) + 0.01)

    def test_harvest_is_kept(self) -> None:
        y = np.where(np.arange(self.T) < 46, 0.70, 0.20) + self.noise
        before = self._fit(y, None)
        after = self._fit(y, 0.10)
        np.testing.assert_allclose(after, before, atol=1e-6)
        self.assertLess(float(after[60:].mean()), 0.3)


if __name__ == "__main__":
    unittest.main()
