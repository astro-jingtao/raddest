"""The precheck of an observed (value, error) pair: the structural checks,
the variance condition no flow can make up for, and its place in
``FlowVI.fit``."""

import warnings

import numpy as np
import pytest

from raddest.api.flowvi import FlowVI
from raddest.precheck import (
    PRECHECK_ACTIONS,
    PrecheckFinding,
    PrecheckReport,
    check_obs_err,
    run_precheck,
)
from raddest.transfer import NegLogPlus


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


def _codes(report):
    return [f.code for f in report.findings]


class TestVarianceCheck:
    def test_good_data_pass(self):
        report = check_obs_err(*_good_data())
        assert report.ok()
        assert report.variance_p_global > 0.5
        assert all(b.p > 0.5 for b in report.variance_bins)
        assert report.summary() != ""

    def test_overestimated_errors_are_flagged_per_bin(self):
        report = check_obs_err(*_overestimated_data(4.0))
        assert _codes(report) == ["variance_too_small"]
        assert report.findings[0].severity == "error"
        assert "Var(x_obs | x_err) >= E[x_err^2]" in report.findings[0].message
        assert report.variance_p_global < 1e-30
        flagged = [b for b in report.variance_bins if b.p < 0.01 / len(report.variance_bins)]
        assert len(flagged) == len(report.variance_bins)
        # the bins are equal-count and cover the x_err range
        counts = {b.n for b in report.variance_bins}
        assert max(counts) - min(counts) <= 1
        assert report.variance_bins[0].x_err_low == pytest.approx(0.2, abs=0.01)

    def test_mild_overestimate_is_flagged(self):
        assert _codes(check_obs_err(*_overestimated_data(1.5))) == ["variance_too_small"]

    def test_correct_errors_pass(self):
        assert check_obs_err(*_overestimated_data(1.0)).ok()

    def test_a_narrow_x_spread_with_correct_errors_passes(self):
        # the test is one-sided: a small scatter is only impossible below
        # the errors, and here the errors produced it
        rng = np.random.default_rng(3)
        e = rng.uniform(0.05, 0.15, size=2000)
        x = 2 + 0.02 * rng.normal(size=2000)
        report = check_obs_err(rng.normal(x, e), e)
        assert report.ok()
        assert report.variance_p_global > 0.01

    def test_bin_count_and_alpha_knobs(self):
        x_obs, x_err = _overestimated_data(4.0)
        assert len(check_obs_err(x_obs, x_err, n_bins=5).variance_bins) == 5
        # a tiny level leaves the per-bin (error) findings silent, but the
        # global statistic still carries the warning
        report = check_obs_err(x_obs, x_err, alpha=1e-300)
        assert [(f.code, f.severity) for f in report.findings] == [
            ("variance_too_small", "warning")
        ]

    def test_discrete_error_column(self):
        # ties leave bins empty: the surviving bins still carry the test
        rng = np.random.default_rng(4)
        e = np.repeat([0.05, 0.1, 0.15], 200)
        x = 2 + 0.02 * rng.normal(size=600)
        report = check_obs_err(rng.normal(x, e), e * 4)
        assert _codes(report) == ["variance_too_small"]
        assert len(report.variance_bins) == 3


class TestStructuralChecks:
    def test_non_finite_and_non_positive_errors(self):
        x_obs, x_err = _good_data()
        x_err = x_err.copy()
        x_err[:5] = -0.1
        x_err[5:10] = 0.0
        x_err[10:15] = np.nan
        report = check_obs_err(x_obs, x_err)
        assert "non_finite" in _codes(report)
        assert "non_positive_error" in _codes(report)
        assert "10 errors are zero or negative" in report.findings[1].message

    def test_too_few_points(self):
        x_obs, x_err = _good_data(n=20)
        assert _codes(check_obs_err(x_obs, x_err)) == ["too_few_points"]

    def test_degenerate_error_column(self):
        x_obs, x_err = _good_data()
        report = check_obs_err(x_obs, np.full_like(x_err, 0.1))
        assert _codes(report) == ["degenerate_error"]

    def test_declared_ranges(self):
        x_obs, x_err = _good_data()
        report = check_obs_err(x_obs, x_err, x_err_min=0, x_err_max=0.1)
        assert _codes(report) == ["out_of_range"]
        assert "x_err points outside" in report.findings[0].message
        report = check_obs_err(x_obs, x_err, x_min=0, x_max=3)
        assert "x_obs points outside" in report.findings[0].message
        assert check_obs_err(x_obs, x_err, x_min=-np.inf, x_max=np.inf).ok()

    def test_duplicate_rows(self):
        x_obs, x_err = _good_data()
        report = check_obs_err(np.repeat(x_obs[:10], 10), np.repeat(x_err[:10], 10))
        assert "duplicates" in _codes(report)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="equal length"):
            check_obs_err(np.ones(10), np.ones(11))
        with pytest.raises(ValueError, match="1-D"):
            check_obs_err(np.ones((10, 2)), np.ones((10, 2)))

    def test_one_usable_point_has_no_variance_table(self):
        report = check_obs_err([2.0], [0.1])
        assert _codes(report) == ["too_few_points", "degenerate_error"]
        assert report.variance_bins == []
        assert report.variance_p_global is None
        assert "x_err bin" not in report.summary()

    def test_bins_holding_a_single_point_are_dropped(self):
        # three points in three requested bins: no bin keeps two points, so
        # there is no table and no global p-value
        x_obs, x_err = _good_data(n=3)
        report = check_obs_err(x_obs, x_err, n_bins=3)
        assert report.variance_bins == []
        assert report.variance_p_global is None


class TestVarianceBinCount:
    """The default bin count of the variance check: one bin per 50 points,
    with no upper limit."""

    def test_default_is_one_bin_per_fifty_points(self):
        for n in (30, 100, 1999, 2000, 5000):
            report = check_obs_err(*_good_data(n=n))
            assert len(report.variance_bins) == max(1, n // 50)
            # every bin carries the same count, give or take a point
            counts = {b.n for b in report.variance_bins}
            assert max(counts) - min(counts) <= 1

    def test_narrow_bins_see_a_low_end_deficit_that_a_wide_bin_masks(self):
        # x_err tracks x over two decades. In one of 20 equal-count bins the
        # latent spread of x is far larger than the errors, and the null's
        # Var(x | bin) = 0 leaves the test no power there: errors
        # overestimated twofold below x_err = 0.5 pass unnoticed. With one
        # bin per 50 points a bin spans so little of x that the deficit shows,
        # and the flagged bins name the x_err range at fault.
        rng = np.random.default_rng(0)
        n = 100000
        x = rng.uniform(1, 100, n)
        x_err = 0.1 * x * (1 + rng.uniform(-0.05, 0.05, n))
        x_obs = rng.normal(x, np.where(x_err < 0.5, x_err / 2, x_err))
        assert check_obs_err(x_obs, x_err, n_bins=20).ok()
        report = check_obs_err(x_obs, x_err)
        assert _codes(report) == ["variance_too_small"]
        assert report.findings[0].severity == "error"
        flagged = [b for b in report.variance_bins if b.p < 0.01 / len(report.variance_bins)]
        assert flagged
        # the flagged bins lie in the affected range, and only there
        assert max(b.x_err_high for b in flagged) <= 0.5
        assert min(b.x_err_low for b in flagged) < 0.15


class TestReportText:
    def test_summary_without_and_with_the_variance_table(self):
        bare = PrecheckReport([PrecheckFinding("code", "severity", "message")], [], None)
        assert bare.summary() == "[severity] code: message"
        bins = check_obs_err(*_good_data(n=100), n_bins=2).variance_bins
        assert len(bins) == 2
        # a table without a global p-value: the rows alone
        assert "global p" not in PrecheckReport([], bins, None).summary()
        assert "x_err bin" in PrecheckReport([], bins, None).summary()
        assert "global p (sum over bins): 0.5" in PrecheckReport([], bins, 0.5).summary()


class TestRunPrecheck:
    def test_warn_raise_and_pass(self):
        good = _good_data()
        bad = _overestimated_data(4.0)
        assert run_precheck(*good, action="warn").ok()
        with pytest.warns(UserWarning, match="variance_too_small"):
            report = run_precheck(*bad, action="warn")
        assert not report.ok()
        with pytest.raises(ValueError, match=r"FlowVI\.fit precheck:"):
            run_precheck(*bad, action="raise")
        with pytest.raises(ValueError, match="precheck_action"):
            run_precheck(*good, action="ignore")
        assert PRECHECK_ACTIONS == ("warn", "raise")


class TestFlowVIFitPrecheck:
    def _flow(self):
        return FlowVI(
            x_min=0,
            x_max=5,
            x_err_min=0,
            x_err_max=0.6,
            transfer=NegLogPlus(),
            transfer_params=[2.0, 0.1],
        )

    def test_raise_stops_before_training(self, monkeypatch):
        trained = []
        monkeypatch.setattr(
            "raddest.api.flowvi.nf_fit_general",
            lambda *a, **k: trained.append(1) or (None, [], None),
        )
        x_obs, x_err = _overestimated_data(4.0)
        with pytest.raises(ValueError, match="variance_too_small"):
            self._flow().fit(x_obs, x_err, precheck_action="raise", seed=0)
        assert not trained

    def test_default_warns_and_fits(self, monkeypatch):
        trained = []
        monkeypatch.setattr(
            "raddest.api.flowvi.nf_fit_general",
            lambda *a, **k: trained.append(1) or (None, [], None),
        )
        x_obs, x_err = _overestimated_data(4.0)
        with pytest.warns(UserWarning, match="FlowVI.fit precheck"):
            self._flow().fit(x_obs, x_err, seed=0)
        assert trained

    def test_precheck_off_and_good_data_silent(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            "raddest.api.flowvi.run_precheck", lambda *a, **k: calls.append(k) or None
        )
        monkeypatch.setattr("raddest.api.flowvi.nf_fit_general", lambda *a, **k: (None, [], None))
        x_obs, x_err = _overestimated_data(4.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self._flow().fit(x_obs, x_err, precheck=False, seed=0)
        assert not calls
        # the declared ranges reach the check
        self._flow().fit(x_obs, x_err, seed=0)
        assert calls[0]["x_err_max"] == 0.6
