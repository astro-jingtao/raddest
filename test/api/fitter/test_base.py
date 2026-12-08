from conftest import TRUE_PARAMS
import numpy as np
import pytest

from raddest.api.fitter import LogLinearEnergyGrad, LogLinearEnergyPT, LogLinearKS, RegressorBase
from raddest.api.fitter.base import ConfidenceSet, _confidence_set, _same


class TestRegressorBaseBranches:
    def test_no_generator_cond_raises(self, session_flows):
        xflow, yflow = session_flows
        base = RegressorBase(xflow, yflow)
        with pytest.raises(ValueError, match="No conditional generator"):
            base.sample((1.0, 0.0, 0.1), N=10)

    def test_energy_test_m_too_large_warns(self, ml_regressor, obs_data, capsys):
        x_obs, _, y_obs, _ = obs_data
        np.random.seed(4)
        # ten permutations cannot resolve the overfit flag's level: the
        # two-tailed test says so next to the printed M warning
        with pytest.warns(UserWarning, match="permutations=10 cannot raise the overfit flag"):
            _E, _p, _overfit = ml_regressor.energy_test(
                (2.0, 0.5, 0.1), x_obs, y_obs, N=100, M=10**6, permutations=10
            )
        assert "Warning" in capsys.readouterr().out

    def test_qmc_bounds_length_mismatch(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data
        with pytest.raises(ValueError, match="same length"):
            ml_regressor.get_posterior_qmc(
                x_obs, x_err, y_obs, y_err, l_bounds=[1.5, 2.5], u_bounds=[0.0, 1.0, 2.0]
            )


@pytest.mark.slow
class TestRegressorSeed:
    """The regressor's seed is drawn at construction and is the default of
    its tools' per-call ``seed``."""

    def test_unseeded_regressors_draw_a_seed_at_construction(self, fitted_regressors):
        regressor_pt, *_ = fitted_regressors
        for cls in (LogLinearEnergyPT, LogLinearEnergyGrad, LogLinearKS):
            a = cls(regressor_pt.xflow, regressor_pt.yflow)
            b = cls(regressor_pt.xflow, regressor_pt.yflow)
            assert isinstance(a.seed, int)
            assert a.seed != b.seed
        assert isinstance(LogLinearEnergyPT(None, None, seed=np.random.default_rng(3)).seed, int)

    def test_sample_and_tests_default_to_the_regressor_seed(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        params = (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"])
        a = regressor_pt.sample(params, N=50)
        np.testing.assert_array_equal(a[0], regressor_pt.sample(params, N=50)[0])
        assert not np.array_equal(a[0], regressor_pt.sample(params, N=50, seed=1)[0])
        other = LogLinearEnergyPT(regressor_pt.xflow, regressor_pt.yflow, permutations=20)
        assert not np.array_equal(other.sample(params, N=50)[0], a[0])
        # the tests: the statistic (a continuous quantity) repeats under the
        # default and moves under another seed
        kw = {"N": 100, "M": 100, "permutations": 20}
        E_a, p_a, _ = regressor_pt.energy_test(params, x_obs, y_obs, **kw)
        E_b, p_b, _ = regressor_pt.energy_test(params, x_obs, y_obs, **kw)
        assert E_a == E_b
        assert p_a == p_b
        E_c, _, _ = regressor_pt.energy_test(params, x_obs, y_obs, seed=1, **kw)
        assert E_c != E_a
        D_a, _ = regressor_pt.ks_test(params, x_obs, y_obs, N=100, M=100)
        D_b, _ = regressor_pt.ks_test(params, x_obs, y_obs, N=100, M=100)
        assert D_a == D_b
        D_c, _ = regressor_pt.ks_test(params, x_obs, y_obs, N=100, M=100, seed=1)
        assert D_c != D_a


class TestSame:
    def test_entries_compare_by_type(self):
        assert _same(None, None)
        assert not _same(None, 1)
        assert not _same(1, None)
        assert _same({"n": 1, "s": (1.0, 2.0)}, {"n": 1, "s": (1.0, 2.0)})
        assert not _same({"n": 1}, {"n": 2})
        assert not _same({"n": 1}, {"m": 1})
        assert _same([1, 2], (1, 2))
        assert not _same([1, 2], [1, 3])
        assert _same(3, 3)
        assert not _same(3, 4)


class TestConfidenceSet:
    @staticmethod
    def _set(res_arr, box, edge_margin=None, alpha=0.05) -> ConfidenceSet:
        if edge_margin is None:
            edge_margin = np.zeros(len(box))
        return _confidence_set(res_arr, box, alpha=alpha, edge_margin=edge_margin)

    def test_an_empty_set_has_no_projections(self):
        # every p-value at the permutation floor: nothing is a member, so no
        # axis has an extent, nothing is censored, and the set says it is empty
        axis = np.linspace(0.0, 1.0, 3)
        res_arr = np.array([[a, b, 1.0, 1 / 201] for a in axis for b in axis])
        cs = self._set(res_arr, [(0.0, 1.0), (0.0, 1.0)])
        assert cs.empty
        assert not cs.member.any()
        assert np.isnan(cs.lower).all()
        assert np.isnan(cs.upper).all()
        assert not cs.censored.any()

    def test_grid_projections_and_censoring(self):
        axis = np.linspace(0.0, 1.0, 5)
        res_arr = np.array(
            [[a, b, 1.0, float(0.25 <= a <= 0.75 and b >= 0.25)] for a in axis for b in axis]
        )
        cs = self._set(res_arr, [(0.0, 1.0), (0.0, 1.0)])
        np.testing.assert_array_equal(cs.member, res_arr[:, 3] > 0.05)
        np.testing.assert_allclose(cs.lower, [0.25, 0.25])
        np.testing.assert_allclose(cs.upper, [0.75, 1.0])
        # the set reaches the last value of axis 1 and no end of axis 0
        np.testing.assert_array_equal(cs.censored, [False, True])
        np.testing.assert_array_equal(cs.params, res_arr[:, :2])
        np.testing.assert_array_equal(cs.stat, res_arr[:, 2])

    def test_point_set_projections_and_censoring(self):
        # a member in the outermost cell of the box — within one cell width
        # (the box's width over n_points) of its edge — censors the axis
        box = [(0.0, 1.0), (0.0, 2.0)]
        margin = [0.25, 0.5]
        points = np.array([[0.05, 0.2], [0.5, 1.0], [0.9, 1.9], [0.4, 0.1], [0.95, 0.9]])
        p = np.array([1.0, 1.0, 1.0, 0.001, 0.001])
        res_arr = np.column_stack([points, np.ones(5), p])
        cs = self._set(res_arr, box, edge_margin=margin)
        np.testing.assert_array_equal(cs.member, [True, True, True, False, False])
        np.testing.assert_allclose(cs.lower, [0.05, 0.2])
        np.testing.assert_allclose(cs.upper, [0.9, 1.9])
        np.testing.assert_array_equal(cs.censored, [True, True])
        # one member in the middle of the box: nothing censored
        cs = self._set(res_arr[[1]], box, edge_margin=margin)
        np.testing.assert_allclose(cs.lower, [0.5, 1.0])
        np.testing.assert_allclose(cs.upper, [0.5, 1.0])
        np.testing.assert_array_equal(cs.censored, [False, False])
