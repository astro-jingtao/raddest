import numpy as np
import pytest

from raddest.interpolator import MyPchipInterpolator


class TestMyPchipInterpolator:
    def test_constructor_is_a_broken_stub(self):
        # __init__ calls get_inverse_coefficients_breakpoints, which does not
        # exist anywhere: the class cannot be instantiated as shipped.
        with pytest.raises(AttributeError):
            MyPchipInterpolator(coefficients=None, breakpoints=None)

    def test_from_params_is_a_broken_stub(self):
        # from_params unpacks a literal Ellipsis: it cannot run as shipped.
        with pytest.raises(TypeError):
            MyPchipInterpolator.from_params([1, 2, 3])

    def test_from_data_also_hits_broken_constructor(self):
        x = np.linspace(0, 10, 11)
        y = np.exp(0.3 * x)
        with pytest.raises(AttributeError):
            MyPchipInterpolator.from_data(x, y)
