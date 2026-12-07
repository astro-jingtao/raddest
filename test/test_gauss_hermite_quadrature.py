import numpy as np
import pytest

from raddest.gauss_hermite_quadrature import GaussHermiteQuadrature


class TestGaussHermiteQuadrature:
    def test_1d(self):
        ghq = GaussHermiteQuadrature(dim=1, nodes=10)
        assert ghq.X.shape == (10,)
        assert ghq.W.shape == (10,)
        assert np.sum(ghq.W) == pytest.approx(np.sqrt(np.pi), rel=1e-10)

    def test_2d(self):
        ghq = GaussHermiteQuadrature(dim=2, nodes=5)
        assert ghq.X.shape == (25, 2)
        assert ghq.W.shape == (25,)
        assert np.sum(ghq.W) == pytest.approx(np.pi, rel=1e-10)
