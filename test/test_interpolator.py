from interpax import PchipInterpolator, PPoly
import numpy as np
import pytest

from raddest.interpolator import MyPchipInterpolator


def _start(interp, xx):
    """The inverse's Hermite start alone (no Newton refinement)."""
    return np.asarray(
        PPoly(c=interp.inv_coefficients, x=interp.inv_breakpoints)(interp.transform(xx))
    )


def _monotone_data():
    x = np.linspace(0.0, 10.0, 11)
    y = np.exp(0.3 * x)
    return x, y


class TestMyPchipInterpolator:
    def test_from_data_undoes_itself_to_the_interpolants_accuracy(self):
        x, y = _monotone_data()
        interp = MyPchipInterpolator.from_data(x, y)
        # exact at the knots
        back_knots = np.asarray(interp.inverse_transform(interp.transform(x)))
        np.testing.assert_allclose(back_knots, x, rtol=0, atol=1e-9)
        # to roundoff between them: the Hermite start of the inverse errs by
        # up to a few 1e-3 there (fourth order in the piece width), and two
        # Newton steps on the forward polynomial take that to float32 roundoff
        xx = np.linspace(0.5, 9.5, 197)
        start = _start(interp, xx)
        assert 2e-2 > np.max(np.abs(start - xx)) > 1e-4
        back = np.asarray(interp.inverse_transform(interp.transform(xx)))
        assert np.max(np.abs(back - xx)) < 1e-4
        # reverse round-trip: transform(inverse_transform(yy)) == yy
        yy_knots = np.asarray(interp.transform(interp.inverse_transform(y)))
        np.testing.assert_allclose(yy_knots, y, rtol=1e-6, atol=1e-6)
        yy = np.linspace(float(y.min()), float(y.max()), 197)
        forward_back = np.asarray(interp.transform(interp.inverse_transform(yy)))
        np.testing.assert_allclose(forward_back, yy, rtol=1e-5, atol=1e-5)

    def test_transform_is_pchip_and_diff_its_derivative(self):
        x, y = _monotone_data()
        interp = MyPchipInterpolator.from_data(x, y)
        ref = PchipInterpolator(x, y)
        xx = np.linspace(0, 10, 41)
        np.testing.assert_allclose(np.asarray(interp.transform(xx)), np.asarray(ref(xx)), rtol=1e-6)
        np.testing.assert_allclose(
            np.asarray(interp.diff(xx)), np.asarray(ref.derivative()(xx)), rtol=1e-6
        )
        np.testing.assert_allclose(np.asarray(interp.transform(x)), y, rtol=1e-6)

    def test_decreasing_data(self):
        x = np.linspace(0.0, 4.0, 9)
        y = np.exp(-x)
        interp = MyPchipInterpolator.from_data(x, y)
        # the inverse's breakpoints are increasing whatever the forward's direction
        assert np.all(np.diff(interp.inv_breakpoints) > 0)
        np.testing.assert_allclose(interp.inv_breakpoints, y[::-1], rtol=1e-6)
        xx = np.linspace(0.1, 3.9, 77)
        assert np.max(np.abs(_start(interp, xx) - xx)) > 1e-4
        back = np.asarray(interp.inverse_transform(interp.transform(xx)))
        assert np.max(np.abs(back - xx)) < 1e-4
        yy = np.linspace(float(y.min()), float(y.max()), 77)
        forward_back = np.asarray(interp.transform(interp.inverse_transform(yy)))
        np.testing.assert_allclose(forward_back, yy, rtol=1e-5, atol=1e-5)

    def test_a_polynomial_without_an_inverse_is_refused(self):
        # decreasing, then increasing data
        x = np.linspace(0.0, 4.0, 9)
        y = x**2 - 4 * x + 2
        with pytest.raises(ValueError, match="not strictly monotone"):
            MyPchipInterpolator.from_data(x, y)
        # positive slopes at both knots of a piece are not enough: this cubic
        # dips inside the piece (its derivative's vertex sits inside)
        c = np.array([[2.0], [-3.0], [1.0], [0.0]])
        with pytest.raises(ValueError, match="not strictly monotone"):
            MyPchipInterpolator(c, [0.0, 1.0])

    def test_from_params(self):
        x, y = _monotone_data()
        interp = MyPchipInterpolator.from_data(x, y)
        params = np.concatenate(
            [np.asarray(interp.coefficients).T.ravel(), np.asarray(interp.breakpoints)]
        )
        again = MyPchipInterpolator.from_params(params)
        np.testing.assert_allclose(np.asarray(again.coefficients), np.asarray(interp.coefficients))
        np.testing.assert_allclose(
            np.asarray(again.inv_coefficients), np.asarray(interp.inv_coefficients)
        )
        np.testing.assert_allclose(
            np.asarray(again.inv_breakpoints), np.asarray(interp.inv_breakpoints)
        )
        with pytest.raises(ValueError, match="fit no such layout"):
            MyPchipInterpolator.from_params([1, 2, 3])
        with pytest.raises(ValueError, match="fit no such layout"):
            MyPchipInterpolator.from_params(np.zeros(5 * 3 + 2))

    def test_shapes_are_checked(self):
        with pytest.raises(ValueError, match="cubic PPoly"):
            MyPchipInterpolator(None, None)
        with pytest.raises(ValueError, match="cubic PPoly"):
            MyPchipInterpolator(np.zeros((3, 2)), np.zeros(3))
        with pytest.raises(ValueError, match="cubic PPoly"):
            MyPchipInterpolator(np.zeros((4, 2)), [0.0, 2.0, 1.0])
