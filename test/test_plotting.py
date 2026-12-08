"""The diagnostic plot of the precheck's variance condition."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from raddest.plotting import _local_linear, _nearest_bandwidth, plot_variance_check
from raddest.precheck import PrecheckReport, check_obs_err


def _good_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(1, 3, size=n)
    x_err = rng.uniform(0.05, 0.15, size=n)
    return rng.normal(x, x_err), x_err


def _overestimated_data(factor, n=2000, seed=1):
    """x barely varies within an x_err bin, and the reported errors are
    ``factor`` times the ones that produced the values."""
    rng = np.random.default_rng(seed)
    e_true = rng.uniform(0.05, 0.15, size=n)
    x = 2 + 0.03 * rng.normal(size=n) + 0.5 * (e_true - 0.1)
    return rng.normal(x, e_true), e_true * factor


def _labeled_lines(ax):
    return {line.get_label(): line for line in ax.get_lines()}


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


class TestLocalLinear:
    def test_reproduces_a_line_and_tracks_a_curve(self):
        rng = np.random.default_rng(0)
        e = rng.uniform(0, 1, 2000)
        grid = np.linspace(0.1, 0.9, 30)
        np.testing.assert_allclose(_local_linear(e, 3 + 2 * e, grid, 0.05), 3 + 2 * grid, atol=1e-8)
        curve = _local_linear(e, e**2, grid, 0.02)
        np.testing.assert_allclose(curve, grid**2, atol=3e-3)
        # one width per grid point is accepted too
        np.testing.assert_allclose(_local_linear(e, e**2, grid, np.full(grid.size, 0.02)), curve)

    def test_flat_weights_fall_back_to_the_mean(self):
        # a bandwidth far beyond the data range: the local fit is the plain mean
        y = np.array([1.0, 2.0, 6.0])
        np.testing.assert_allclose(
            _local_linear(np.array([0.0, 1.0, 2.0]), y, np.array([1.0]), 1e6), 3.0
        )

    def test_nearest_bandwidth_holds_k_points(self):
        rng = np.random.default_rng(0)
        e = np.r_[rng.uniform(0, 1, 1000), rng.uniform(5, 6, 1000), np.full(3, 0.5)]
        grid = np.array([0.5, 2.0, 5.5])
        width = _nearest_bandwidth(e, grid, 100)
        assert all(np.sum(np.abs(e - g) <= w) >= 100 for g, w in zip(grid, width))
        # the window widens where the data thin out: two dense ends, a gap
        assert width[1] > 5 * width[0]
        assert width[0] == pytest.approx(width[2], rel=0.5)
        # the three errors that equal the first grid point are ties, not neighbours
        assert width[0] == _nearest_bandwidth(e[:2000], grid, 100)[0]
        # more neighbours than points: the farthest point bounds the window
        big = _nearest_bandwidth(e, grid, 5000)
        assert np.all(big == np.abs(e - grid[:, None]).max(axis=1))
        with pytest.raises(ValueError, match="every error is the same value"):
            _nearest_bandwidth(np.full(10, 0.2), np.array([0.2]), 5)


class TestPlotVarianceCheck:
    def test_curve_line_and_bins_on_good_data(self):
        x_obs, x_err = _good_data()
        ax = plot_variance_check(x_obs, x_err)
        lines = _labeled_lines(ax)
        assert set(lines) == {
            "rms error",
            "std(x_obs | x_err), kernel estimate",
            "bin rms error",
            "bin scatter",
        }
        line, curve = lines["rms error"], lines["std(x_obs | x_err), kernel estimate"]
        # the identity line, and a curve of 200 points above it: the latent
        # spread of x adds to the noise
        np.testing.assert_allclose(line.get_ydata(), line.get_xdata())
        assert curve.get_xdata().size == 200
        assert np.all(curve.get_ydata()[10:-10] > line.get_ydata()[10:-10])
        n_bins = len(check_obs_err(x_obs, x_err).variance_bins)
        assert lines["bin scatter"].get_xdata().size == n_bins
        assert ax.get_xlabel() == "x_err"
        assert "flagged bin" not in lines

    def test_flagged_bins_are_marked(self):
        x_obs, x_err = _overestimated_data(4.0)
        report = check_obs_err(x_obs, x_err)
        flagged = [b for b in report.variance_bins if b.p < 0.01 / len(report.variance_bins)]
        ax = plot_variance_check(x_obs, x_err, report)
        lines = _labeled_lines(ax)
        marked = lines["flagged bin"]
        assert marked.get_xdata().size == len(flagged) == len(report.variance_bins)
        assert marked.get_color() == "C3"
        assert lines["bin scatter"].get_xdata().size == 0
        # the curve dives below the error line somewhere: the scatter is a
        # quarter of the declared error
        curve = lines["std(x_obs | x_err), kernel estimate"].get_ydata()
        assert curve.min() < lines["rms error"].get_ydata().min()

    def test_log_axes(self):
        rng = np.random.default_rng(0)
        n = 20000
        x = 10 ** rng.uniform(0, 3, n)
        x_err = 0.1 * x * (1 + rng.uniform(-0.05, 0.05, n))
        x_obs = rng.normal(x, np.where(x_err < 0.5, x_err / 2, x_err))
        ax = plot_variance_check(x_obs, x_err, log_scale=True)
        assert ax.get_xscale() == "log"
        assert ax.get_yscale() == "log"
        lines = _labeled_lines(ax)
        np.testing.assert_allclose(lines["rms error"].get_ydata(), lines["rms error"].get_xdata())
        assert "flagged bin" in lines
        # the flagged bins sit at the low end of the error range
        assert np.max(lines["flagged bin"].get_xdata()) <= 0.5
        # and so does the dip of the curve: below the error line at its start
        curve = lines["std(x_obs | x_err), kernel estimate"]
        assert curve.get_ydata()[0] < 0.8 * lines["rms error"].get_ydata()[0]
        # and rides on the line above 0.6, to the estimate's few percent
        tail = 0.95 * lines["rms error"].get_ydata()[-20:]
        assert np.all(curve.get_ydata()[-20:] > tail)

    def test_own_axes_and_report(self):
        x_obs, x_err = _good_data()
        _, ax = plt.subplots()
        report = check_obs_err(x_obs, x_err, n_bins=5)
        assert plot_variance_check(x_obs, x_err, report, ax=ax, bandwidth=0.01, n_grid=40) is ax
        lines = _labeled_lines(ax)
        assert lines["bin scatter"].get_xdata().size == 5
        assert lines["std(x_obs | x_err), kernel estimate"].get_xdata().size == 40

    def test_unusable_points_are_left_out(self):
        x_obs, x_err = _good_data()
        report = check_obs_err(x_obs, x_err)
        dirty_obs = np.r_[x_obs, np.nan, np.inf, 50.0]
        dirty_err = np.r_[x_err, 0.1, 0.1, 0.0]
        ax = plot_variance_check(dirty_obs, dirty_err)
        assert ax is not None
        assert [f.code for f in check_obs_err(dirty_obs, dirty_err).findings] == [
            "non_finite",
            "non_positive_error",
        ]
        clean = plot_variance_check(x_obs, x_err)
        np.testing.assert_allclose(
            _labeled_lines(ax)["std(x_obs | x_err), kernel estimate"].get_ydata(),
            _labeled_lines(clean)["std(x_obs | x_err), kernel estimate"].get_ydata(),
        )
        assert len(report.variance_bins) == len(check_obs_err(dirty_obs, dirty_err).variance_bins)

    def test_custom_style_kwargs_legend_and_labels(self):
        x_obs, x_err = _overestimated_data(4.0)
        report = check_obs_err(x_obs, x_err)
        ax = plot_variance_check(
            x_obs,
            x_err,
            report,
            curve_kwargs={"c": "navy", "lw": 2.5, "label": "kernel"},
            ref_kwargs={"ls": ":", "color": "black", "label": "ref"},
            bin_err_kwargs={"marker": "+", "ms": 7, "color": "0.2", "label": "err"},
            bin_scatter_kwargs={"marker": "s", "color": "green", "label": "ok"},
            flagged_kwargs={"marker": "^", "color": "magenta", "ms": 8, "label": "bad"},
            legend_kwargs={"loc": "lower right", "frameon": False},
            xlabel="error",
            ylabel="sigma",
        )
        lines = _labeled_lines(ax)
        assert lines["kernel"].get_color() == "navy"
        assert lines["kernel"].get_linewidth() == 2.5
        assert lines["ref"].get_linestyle() == ":"
        assert lines["ref"].get_color() == "black"
        assert lines["err"].get_marker() == "+"
        assert lines["err"].get_markersize() == 7
        assert lines["ok"].get_marker() == "s"
        assert lines["bad"].get_marker() == "^"
        assert lines["bad"].get_color() == "magenta"
        assert ax.get_xlabel() == "error"
        assert ax.get_ylabel() == "sigma"
        leg = ax.get_legend()
        assert leg is not None
        assert not leg.get_frame_on()

        # legend=False and xlabel=None / ylabel=None leave legend absent and labels untouched
        _, ax2 = plt.subplots()
        ax2.set_xlabel("custom_x")
        ax2.set_ylabel("custom_y")
        plot_variance_check(x_obs, x_err, report, ax=ax2, legend=False, xlabel=None, ylabel=None)
        assert ax2.get_legend() is None
        assert ax2.get_xlabel() == "custom_x"
        assert ax2.get_ylabel() == "custom_y"

    def test_a_single_distinct_error_needs_a_bandwidth(self):
        x_err = np.full(100, 0.2)
        rng = np.random.default_rng(0)
        x_obs = rng.normal(2.0, 0.3, 100)
        with pytest.raises(ValueError, match="every error is the same value"):
            plot_variance_check(x_obs, x_err)
        # with a width given, the column is constant and so is the curve
        ax = plot_variance_check(x_obs, x_err, bandwidth=0.05)
        curve = _labeled_lines(ax)["std(x_obs | x_err), kernel estimate"]
        np.testing.assert_allclose(curve.get_ydata(), 0.3, atol=0.02)

    def test_bin_centers_linear_and_log(self):
        x_err = np.r_[np.full(50, 0.2), np.full(50, 0.5)]
        rng = np.random.default_rng(0)
        x_obs = rng.normal(2.0, 0.8, 100)
        # the quantile edges fall at 0.2, 0.35 and 0.5: two bins, both passing
        ax = plot_variance_check(x_obs, x_err)
        np.testing.assert_allclose(_labeled_lines(ax)["bin scatter"].get_xdata(), [0.275, 0.425])
        ax = plot_variance_check(x_obs, x_err, log_scale=True)
        np.testing.assert_allclose(
            _labeled_lines(ax)["bin scatter"].get_xdata(), np.sqrt([0.2 * 0.35, 0.35 * 0.5])
        )
        # one bin, unbounded above: plotted at its lower edge
        report = check_obs_err(x_obs, x_err, n_bins=1)
        assert report.variance_bins[0].x_err_high == np.inf
        ax = plot_variance_check(x_obs, x_err, report)
        assert _labeled_lines(ax)["bin scatter"].get_xdata().tolist() == [0.2]

    def test_a_report_without_bins_draws_the_curve_alone(self):
        # a report whose variance table is empty (a check on very few points)
        # adds no bin marks to the picture
        x_obs, x_err = _good_data(n=60)
        ax = plot_variance_check(
            x_obs, x_err, PrecheckReport([], [], None), bandwidth=0.02, n_grid=40
        )
        assert set(_labeled_lines(ax)) == {"std(x_obs | x_err), kernel estimate", "rms error"}
        assert _labeled_lines(ax)["std(x_obs | x_err), kernel estimate"].get_xdata().size == 40
