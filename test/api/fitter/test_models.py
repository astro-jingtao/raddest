import os

from conftest import TRUE_PARAMS, _grad_parts
import jax.numpy as jnp
import numpy as np
import pytest

from raddest.api.fitter import (
    LinearKS,
    LinearML,
    LogLinearEnergyGrad,
    LogLinearEnergyPT,
    LogLinearKS,
    LogLinearML,
    LogLinearStudentTML,
    PiecewiseLogLinearML,
    PiecewiseLogLinearStudentTML,
    RegressorSearch,
    SaturatedLogLinearML,
)
from raddest.reg import energy


@pytest.mark.slow
class TestLogLinearMLFit:
    def test_fit_recovers_params(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data

        params_ml, params_std, cov = ml_regressor.fit(
            x_obs, x_err, y_obs, y_err, params_0=jnp.asarray([1.5, 0.0, 0.2]), n_step=3000
        )

        assert params_ml.shape == (3,)
        assert params_std.shape == (3,)
        assert cov.shape == (3, 3)
        assert abs(float(params_ml[0]) - TRUE_PARAMS["k"]) < 0.5
        assert np.all(np.asarray(params_std) >= 0)

    def test_log_likelihood_and_posterior(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data

        ll = ml_regressor.log_likelihood(x_obs, x_err, y_obs, y_err, jnp.asarray([2.0, 0.5, 0.1]))
        assert ll.shape == (1,)
        assert jnp.all(jnp.isfinite(ll))

        lp = ml_regressor.log_posterior(x_obs, x_err, y_obs, y_err, jnp.asarray([2.0, 0.5, 0.1]))
        assert lp.shape == (1,)

        # invalid scatter is excluded by the prior
        lp_bad = ml_regressor.log_posterior(
            x_obs, x_err, y_obs, y_err, jnp.asarray([2.0, 0.5, -0.1])
        )
        assert float(lp_bad[0]) == -jnp.inf

    def test_get_cov(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data
        cov = ml_regressor.get_cov(
            x_obs, x_err, y_obs, y_err, params=jnp.asarray([2.0, 0.5, 0.1]), check="skip"
        )
        assert cov.shape == (3, 3)

    def test_get_ext_data_int_methods(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data
        for int_method in ["ghq", "qmc", "inter_grid"]:
            x_ext, y_ext, w = ml_regressor.get_ext_data(
                x_obs, x_err, y_obs, y_err, n=5, int_method=int_method
            )
            assert x_ext.shape == y_ext.shape == w.shape

    def test_sample_and_tests(self, ml_regressor, obs_data):
        x_obs, _, y_obs, _ = obs_data
        np.random.seed(2)

        out = ml_regressor.sample((TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]), N=300)
        assert len(out) == 6
        assert all(np.asarray(o).shape == (300,) for o in out)

        _D, p = ml_regressor.ks_test(
            (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]),
            x_obs,
            y_obs,
            N=300,
            M=100,
            K=1,
        )
        assert 0 <= p <= 1

        D_lst, p_lst = ml_regressor.ks_test(
            (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]),
            x_obs,
            y_obs,
            N=300,
            M=100,
            K=2,
        )
        assert len(D_lst) == len(p_lst) == 2

        # default M (= number of observed points)
        _D, _p = ml_regressor.ks_test(
            (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]), x_obs, y_obs, N=200
        )
        _E, _p, _overfit = ml_regressor.energy_test(
            (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]),
            x_obs,
            y_obs,
            N=200,
            permutations=50,
        )

        E, p, overfit = ml_regressor.energy_test(
            (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]),
            x_obs,
            y_obs,
            N=200,
            M=100,
            K=1,
            permutations=50,
        )
        assert E >= 0
        assert 0 < p <= 1
        assert isinstance(overfit, bool)

        E_lst, p_lst, overfit_lst = ml_regressor.energy_test(
            (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]),
            x_obs,
            y_obs,
            N=200,
            M=100,
            K=2,
            permutations=50,
        )
        assert len(E_lst) == len(p_lst) == len(overfit_lst) == 2

        _E1, p1 = ml_regressor.energy_test(
            (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]),
            x_obs,
            y_obs,
            N=200,
            M=100,
            permutations=50,
            two_tailed=False,
        )
        assert 0 < p1 <= 1

    def test_seed_makes_sample_and_tests_reproducible(self, ml_regressor, obs_data):
        x_obs, _, y_obs, _ = obs_data
        params = (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"])

        a = ml_regressor.sample(params, N=100, seed=1)
        b = ml_regressor.sample(params, N=100, seed=1)
        c = ml_regressor.sample(params, N=100, seed=2)
        for u, v in zip(a, b):
            np.testing.assert_array_equal(u, v)
        assert not np.array_equal(np.asarray(a[0]), np.asarray(c[0]))

        assert ml_regressor.ks_test(params, x_obs, y_obs, N=150, M=100, K=2, seed=5) == (
            ml_regressor.ks_test(params, x_obs, y_obs, N=150, M=100, K=2, seed=5)
        )
        assert ml_regressor.energy_test(
            params, x_obs, y_obs, N=150, M=100, K=2, permutations=50, seed=5
        ) == ml_regressor.energy_test(
            params, x_obs, y_obs, N=150, M=100, K=2, permutations=50, seed=5
        )

    def test_ks_test_m_too_large_warns(self, ml_regressor, obs_data, capsys):
        x_obs, _, y_obs, _ = obs_data
        np.random.seed(3)
        _D, _p = ml_regressor.ks_test((2.0, 0.5, 0.1), x_obs, y_obs, N=200, M=10**6)
        assert "Warning" in capsys.readouterr().out

    def test_get_posterior_qmc(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data
        params_points, weight = ml_regressor.get_posterior_qmc(
            x_obs, x_err, y_obs, y_err, l_bounds=[1.5, 0.0, 0.05], u_bounds=[2.5, 1.0, 0.2], m=4
        )
        assert params_points.shape == (16, 3)
        assert weight.shape == (16,)
        assert bool(jnp.all(weight >= 0))

    def test_get_posterior_mcmc(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data
        nwalkers = 6
        initial_state = jnp.asarray(
            np.random.default_rng(0).normal([2.0, 0.5, 0.1], 0.05, size=(nwalkers, 3))
        )
        sampler = ml_regressor.get_posterior_mcmc(
            x_obs, x_err, y_obs, y_err, ndim=3, initial_state=initial_state, nsteps=20
        )
        assert sampler.get_chain().shape == (20, nwalkers, 3)


@pytest.mark.slow
class TestOtherMLRegressors:
    def test_linear_ml_moves_and_stays_finite(self, session_flows, obs_data):
        xflow, yflow = session_flows
        x_obs, x_err, y_obs, y_err = obs_data
        regressor = LinearML(xflow, yflow)
        params_ml, _std, _cov = regressor.fit(
            x_obs, x_err, y_obs, y_err, params_0=jnp.asarray([1.5, 0.5, 0.2]), n_step=3000
        )
        assert jnp.all(jnp.isfinite(params_ml))
        assert float(jnp.max(jnp.abs(params_ml - jnp.asarray([1.5, 0.5, 0.2])))) > 0

    def test_saturated_log_linear_ml(self, session_flows, obs_data):
        xflow, yflow = session_flows
        x_obs, x_err, y_obs, y_err = obs_data
        regressor = SaturatedLogLinearML(xflow, yflow, width=0.1)
        params_ml, _std, _cov = regressor.fit(
            x_obs,
            x_err,
            y_obs,
            y_err,
            params_0=jnp.asarray([2.0, 0.0, -0.5, 0.5, -2.0, 2.0, 0.2]),
            n_step=1500,
        )
        assert jnp.all(jnp.isfinite(params_ml))

    def test_piecewise_log_linear_ml(self, session_flows, obs_data):
        xflow, yflow = session_flows
        x_obs, x_err, y_obs, y_err = obs_data
        regressor = PiecewiseLogLinearML(xflow, yflow, n_piece=2, width=0.05)
        params_ml, _std, _cov = regressor.fit(
            x_obs,
            x_err,
            y_obs,
            y_err,
            params_0=jnp.asarray([0.5, 0.0, 2.0, 2.0, 0.5, 0.2]),
            n_step=1500,
        )
        assert jnp.all(jnp.isfinite(params_ml))
        assert float(params_ml[-1]) > 0  # scatter stays positive

        k_lst, _b_lst, _x_lst, _sig = regressor.to_each_piece_params(np.asarray(params_ml))
        assert len(k_lst) == 2

    def test_piecewise_log_linear_ml_with_constraint(self, session_flows, obs_data):
        xflow, yflow = session_flows
        x_obs, x_err, y_obs, y_err = obs_data
        A_eq = jnp.asarray([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0]])
        b_eq = jnp.asarray([4.0])
        regressor = PiecewiseLogLinearML(xflow, yflow, n_piece=2, width=0.05, A_eq=A_eq, b_eq=b_eq)
        params_ml, _std, _cov = regressor.fit(
            x_obs,
            x_err,
            y_obs,
            y_err,
            params_0=jnp.asarray([0.5, 0.0, 2.0, 2.0, 0.5, 0.2]),
            n_step=200,
        )
        np.testing.assert_allclose(
            np.asarray(params_ml)[2] + np.asarray(params_ml)[3], 4.0, rtol=1e-4
        )

    def test_loglinear_student_t_ml(self, session_flows, obs_data):
        xflow, yflow = session_flows
        x_obs, x_err, y_obs, y_err = obs_data
        regressor = LogLinearStudentTML(xflow, yflow)
        params_ml, _std, _cov = regressor.fit(
            x_obs, x_err, y_obs, y_err, params_0=jnp.asarray([1.5, 0.0, 10.0, 0.2]), n_step=1500
        )
        assert jnp.all(jnp.isfinite(params_ml))

    def test_piecewise_student_t_ml(self, session_flows, obs_data):
        xflow, yflow = session_flows
        x_obs, x_err, y_obs, y_err = obs_data
        regressor = PiecewiseLogLinearStudentTML(xflow, yflow, n_piece=2, width=0.05, seed=0)
        params_ml, _std, _cov = regressor.fit(
            x_obs,
            x_err,
            y_obs,
            y_err,
            params_0=jnp.asarray([0.5, 0.0, 2.0, 2.0, 0.5, 10.0, 0.2]),
            n_step=1500,
        )
        assert jnp.all(jnp.isfinite(params_ml))
        # the layout is the piecewise one, then (df, sig), both positive
        assert float(params_ml[-1]) > 0
        assert float(params_ml[-2]) > 0
        k_lst, _b_lst, _x_lst, sig, df = regressor.to_each_piece_params(np.asarray(params_ml))
        assert len(k_lst) == 2
        assert sig > 0
        assert df > 0
        assert sig == pytest.approx(float(params_ml[-1]))
        assert df == pytest.approx(float(params_ml[-2]))

    def test_piecewise_student_t_ml_with_constraint(self, session_flows, obs_data):
        # the hyperplane spans the whole vector: df and sig have columns too
        xflow, yflow = session_flows
        x_obs, x_err, y_obs, y_err = obs_data
        A_eq = jnp.asarray([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
        b_eq = jnp.asarray([4.0])
        regressor = PiecewiseLogLinearStudentTML(
            xflow, yflow, n_piece=2, width=0.05, A_eq=A_eq, b_eq=b_eq
        )
        params_ml, _std, _cov = regressor.fit(
            x_obs,
            x_err,
            y_obs,
            y_err,
            params_0=jnp.asarray([0.5, 0.0, 2.0, 2.0, 0.5, 10.0, 0.2]),
            n_step=200,
        )
        np.testing.assert_allclose(
            np.asarray(params_ml)[2] + np.asarray(params_ml)[3], 4.0, rtol=1e-4
        )
        with pytest.raises(ValueError, match="b_eq should be None"):
            PiecewiseLogLinearStudentTML(xflow, yflow, n_piece=2, b_eq=b_eq)

    def test_piecewise_student_t_generator_without_a_seed(self, session_flows):
        # without an rng the scatter draws from scipy's global generator
        xflow, yflow = session_flows
        regressor = PiecewiseLogLinearStudentTML(xflow, yflow, n_piece=2, width=0.05)
        y_pred, _y_err_pred, y_obs_pred = regressor.generator_cond(
            np.linspace(1.0, 2.0, 20),
            np.linspace(1.0, 10.0, 30),
            np.full(30, 0.1),
            (0.5, 0.0, 2.0, 2.0, 0.5, 10.0, 0.1),
        )
        assert y_pred.shape == (20,)
        assert np.isfinite(y_obs_pred).all()


@pytest.mark.slow
class TestLogLinearKSFit:
    def test_fit_with_refine(self, session_flows, obs_data):
        xflow, yflow = session_flows
        x_obs, _, y_obs, _ = obs_data
        regressor = LogLinearKS(xflow, yflow)

        params_mean, _params_std, res_arr = regressor.fit(
            x_obs,
            y_obs,
            params_list=[
                np.linspace(1.5, 2.5, 3),
                np.linspace(0.0, 1.0, 3),
                np.linspace(0.05, 0.15, 2),
            ],
            N=200,
            num_process=2,
            max_i=1,
            verbose=True,
            n_grid=3,
            n_grid_refine=3,
        )

        assert res_arr.shape[1] == 5
        assert abs(params_mean[0] - TRUE_PARAMS["k"]) < 0.8

    def test_unknown_gen_new_box_rejected(self, session_flows):
        xflow, yflow = session_flows
        with pytest.raises(ValueError, match="Unknown gen_new_box"):
            RegressorSearch(
                xflow,
                yflow,
                lambda x, p: x,
                parser=lambda r, i: r,
                print_mean_std=lambda a, b: None,
                gen_new_box="bogus",
            )


class TestScatterAndPriorBodies:
    def test_sample_calls_scatters(self, session_flows, obs_data):
        xflow, yflow = session_flows
        _x_obs, _, _y_obs, _ = obs_data
        np.random.seed(5)
        out = SaturatedLogLinearML(xflow, yflow, width=0.1).sample(
            (2.0, 0.0, -0.5, 0.5, -2.0, 2.0, 0.1), N=50
        )
        assert np.asarray(out[1]).shape == (50,)

        np.random.seed(6)
        out = PiecewiseLogLinearML(xflow, yflow, n_piece=2).sample(
            (0.5, 0.0, 2.0, 2.0, 0.5, 0.1), N=50
        )
        assert np.asarray(out[1]).shape == (50,)

        np.random.seed(7)
        out = LogLinearStudentTML(xflow, yflow).sample((2.0, 0.5, 10.0, 0.1), N=50)
        assert np.asarray(out[1]).shape == (50,)

        np.random.seed(8)
        out = LinearML(xflow, yflow).sample((2.0, 1.0, 0.1), N=50)
        assert np.asarray(out[1]).shape == (50,)

        # the student-t piecewise scatter draws from the seed it is given
        piece_t = PiecewiseLogLinearStudentTML(xflow, yflow, n_piece=2, width=0.05)
        params_t = (0.5, 0.0, 2.0, 2.0, 0.5, 10.0, 0.1)
        a = piece_t.sample(params_t, N=50, seed=1)
        b = piece_t.sample(params_t, N=50, seed=1)
        c = piece_t.sample(params_t, N=50, seed=2)
        assert np.asarray(a[1]).shape == (50,)
        np.testing.assert_array_equal(np.asarray(a[1]), np.asarray(b[1]))
        assert not np.array_equal(np.asarray(a[1]), np.asarray(c[1]))

    def test_log_priors_evaluate(self, session_flows, obs_data):
        xflow, yflow = session_flows
        x_obs, x_err, y_obs, y_err = obs_data

        lp = SaturatedLogLinearML(xflow, yflow, width=0.1).log_posterior(
            x_obs, x_err, y_obs, y_err, jnp.asarray([2.0, 0.0, -0.5, 0.5, -2.0, 2.0, 0.1])
        )
        assert jnp.all(jnp.isfinite(lp))

        lp = PiecewiseLogLinearML(xflow, yflow, n_piece=2).log_posterior(
            x_obs, x_err, y_obs, y_err, jnp.asarray([0.5, 0.0, 2.0, 2.0, 0.5, 0.1])
        )
        assert jnp.all(jnp.isfinite(lp))

        lp = LogLinearStudentTML(xflow, yflow).log_posterior(
            x_obs, x_err, y_obs, y_err, jnp.asarray([2.0, 0.5, 10.0, 0.1])
        )
        assert jnp.all(jnp.isfinite(lp))

        lp = LinearML(xflow, yflow).log_posterior(
            x_obs, x_err, y_obs, y_err, jnp.asarray([2.0, 1.0, 0.1])
        )
        assert jnp.all(jnp.isfinite(lp))

        piece_t = PiecewiseLogLinearStudentTML(xflow, yflow, n_piece=2, width=0.05)
        lp = piece_t.log_posterior(
            x_obs, x_err, y_obs, y_err, jnp.asarray([0.5, 0.0, 2.0, 2.0, 0.5, 10.0, 0.1])
        )
        assert jnp.all(jnp.isfinite(lp))
        # the prior excludes a non-positive df and a non-positive spacing
        for bad in ([0.5, 0.0, 2.0, 2.0, 0.5, -1.0, 0.1], [0.5, 0.0, 2.0, 2.0, -0.5, 10.0, 0.1]):
            lp_bad = piece_t.log_posterior(x_obs, x_err, y_obs, y_err, jnp.asarray(bad))
            assert float(lp_bad[0]) == -jnp.inf

        # SaturatedLogLinearML prior flags a bad configuration (x0 > x1)
        lp_bad = SaturatedLogLinearML(xflow, yflow, width=0.1).log_posterior(
            x_obs, x_err, y_obs, y_err, jnp.asarray([2.0, 0.0, 0.5, -0.5, -2.0, 2.0, 0.1])
        )
        assert float(lp_bad[0]) == -jnp.inf


class TestCustomLogPrior:
    """A ``log_prior`` given at construction replaces the family's default
    prior in the log posterior."""

    @pytest.mark.parametrize(
        ("cls", "kwargs", "params"),
        [
            (LogLinearML, {}, [2.0, 0.5, 0.1]),
            (SaturatedLogLinearML, {"width": 0.1}, [2.0, 0.0, -0.5, 0.5, -2.0, 2.0, 0.1]),
            (PiecewiseLogLinearML, {"n_piece": 2}, [0.5, 0.0, 2.0, 2.0, 0.5, 0.1]),
            (LogLinearStudentTML, {}, [2.0, 0.5, 10.0, 0.1]),
            (PiecewiseLogLinearStudentTML, {"n_piece": 2}, [0.5, 0.0, 2.0, 2.0, 0.5, 10.0, 0.1]),
        ],
        ids=["loglinear", "saturated", "piecewise", "student_t", "piecewise_student_t"],
    )
    def test_the_log_posterior_adds_the_given_prior(
        self, cls, kwargs, params, session_flows, obs_data
    ):
        xflow, yflow = session_flows
        x_obs, x_err, y_obs, y_err = obs_data

        def log_prior(params):
            return jnp.asarray(-1.5)

        regressor = cls(xflow, yflow, log_prior=log_prior, **kwargs)
        params = jnp.asarray(params)
        lp = regressor.log_posterior(x_obs, x_err, y_obs, y_err, params)
        ll = regressor.log_likelihood(x_obs, x_err, y_obs, y_err, params)
        # the total log-likelihood, plus the prior
        assert float(lp[0]) == pytest.approx(float(ll[0]) - 1.5, rel=1e-6)


@pytest.mark.slow
class TestLinearKS:
    def test_init_and_ranges(self, session_flows, obs_data):
        xflow, yflow = session_flows
        regressor = LinearKS(xflow, yflow)
        kwargs = regressor._set_gen_new_box_kwargs(None)
        assert len(kwargs["range_par"]) == 3
        refine_kwargs = regressor._set_gen_new_box_refine_kwargs(None)
        assert len(refine_kwargs["range_par"]) == 3


@pytest.mark.slow
class TestLogLinearEnergyPT:
    def test_fit_recovers_params(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors

        params_list = [
            np.linspace(1.0, 3.0, 4),
            np.linspace(-0.5, 1.5, 4),
            np.linspace(0.05, 0.2, 3),
        ]

        params_mean, params_std, res_arr = regressor_pt.fit(
            x_obs,
            y_obs,
            params_list=params_list,
            N=300,
            num_process=2,
            max_i=1,
            refine=False,
        )

        assert res_arr.shape[1] == 5
        assert np.all(params_std >= 0)
        assert abs(params_mean[0] - TRUE_PARAMS["k"]) < 0.6
        assert abs(params_mean[1] - TRUE_PARAMS["b"]) < 0.6
        assert abs(params_mean[2] - TRUE_PARAMS["sig"]) < 0.15

    def test_energy_test_prefers_true_params(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        np.random.seed(1)

        _, p_good, overfit_good = regressor_pt.energy_test(
            (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]),
            x_obs,
            y_obs,
            N=300,
            M=300,
            permutations=100,
        )
        _, p_bad, overfit_bad = regressor_pt.energy_test(
            (4.0, 2.0, 0.4), x_obs, y_obs, N=300, M=300, permutations=100
        )

        assert p_good > p_bad
        assert isinstance(overfit_good, bool)
        assert isinstance(overfit_bad, bool)
        assert overfit_bad is False

    def test_energy_test_scale_forwarded(self, fitted_regressors):
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        params = (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"])
        kw = {"N": 200, "M": 200, "permutations": 50, "seed": 2}
        E, p, _ = regressor_pt.energy_test(params, x_obs, y_obs, **kw)
        E_unit, p_unit, _ = regressor_pt.energy_test(params, x_obs, y_obs, scale=[1.0, 1.0], **kw)
        assert E_unit == pytest.approx(E)
        assert p_unit == p
        E_scaled, p_scaled, _ = regressor_pt.energy_test(
            params, x_obs, y_obs, scale=[1.0, 4.0], **kw
        )
        assert E_scaled != pytest.approx(E, rel=1e-3)
        assert 0 < p_scaled <= 1
        E_uv, p_uv, _ = regressor_pt.energy_test(params, x_obs, y_obs, scale="unit_variance", **kw)
        assert E_uv != pytest.approx(E, rel=1e-3)
        assert 0 < p_uv <= 1

    def test_grad_fit_reproducible_under_the_constructor_seed(self, fitted_regressors):
        regressor_grad, x_obs, y_obs, xflow, yflow = _grad_parts(fitted_regressors)
        kw = {"N": 200, "n_step": 300, "check_per_step": 100}

        p_a, h_a = regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **kw)
        p_b, h_b = LogLinearEnergyGrad(xflow, yflow, seed=0).fit(
            x_obs, y_obs, [1.5, 0.0, 0.2], **kw
        )
        p_c, _ = LogLinearEnergyGrad(xflow, yflow, seed=1).fit(x_obs, y_obs, [1.5, 0.0, 0.2], **kw)
        np.testing.assert_array_equal(p_a, p_b)
        np.testing.assert_array_equal(h_a, h_b)
        assert not np.allclose(p_a, p_c)

        p_d, h_d = regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], n_seeds=2, **kw)
        assert p_d.shape == (3,)
        assert len(h_d) == len(h_a)
        with pytest.raises(ValueError, match="n_seeds"):
            regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], n_seeds=0, **kw)
        # the seed is a constructor argument only
        with pytest.raises(TypeError, match="seed"):
            regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], seed=0, **kw)
        with pytest.raises(TypeError, match="seed"):
            regressor_grad.covariance(x_obs, y_obs, p_a, N=200, seed=0)
        with pytest.raises(TypeError, match="seed"):
            regressor_grad.bootstrap(x_obs, y_obs, p_a, B=2, N=100, n_step=100, seed=0)

    def test_unseeded_regressor_draws_one_seed_at_construction(self, fitted_regressors):
        _, _, _, x_obs, _, y_obs, _ = fitted_regressors
        xflow, yflow = _grad_parts(fitted_regressors)[3:]
        kw = {"N": 200, "n_step": 300, "check_per_step": 100}
        # no seed given: one is drawn at construction and recorded, so the
        # regressor repeats its fit and a second unseeded regressor differs
        regressor = LogLinearEnergyGrad(xflow, yflow)
        assert isinstance(regressor.seed, int)
        p_a, _ = regressor.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **kw)
        p_b, _ = regressor.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **kw)
        np.testing.assert_array_equal(p_a, p_b)
        other = LogLinearEnergyGrad(xflow, yflow)
        assert other.seed != regressor.seed
        p_c, _ = other.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **kw)
        assert not np.allclose(p_a, p_c)
        # the recorded seed reproduces the fit and its sandwich on a seeded
        # regressor; another seed gives another design
        seeded = LogLinearEnergyGrad(xflow, yflow, seed=regressor.seed)
        p_a2, _ = seeded.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **kw)
        np.testing.assert_array_equal(p_a2, p_a)
        sw_default = regressor.covariance(x_obs, y_obs, p_a, N=200)
        np.testing.assert_array_equal(
            sw_default.cov, seeded.covariance(x_obs, y_obs, p_a, N=200).cov
        )
        # the other regressor was fitted to its own estimate: the sandwich is
        # asked for at p_a on purpose, so the design check is skipped
        other_sw = other.covariance(x_obs, y_obs, p_a, N=200, check="skip")
        assert not np.allclose(other_sw.cov, sw_default.cov)
        # a Generator is consumed for one int seed; the recorded seed
        # reproduces that fit
        from_gen = LogLinearEnergyGrad(xflow, yflow, seed=np.random.default_rng(5))
        assert isinstance(from_gen.seed, int)
        p_g, _ = from_gen.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **kw)
        p_g2, _ = LogLinearEnergyGrad(xflow, yflow, seed=from_gen.seed).fit(
            x_obs, y_obs, [1.5, 0.0, 0.2], **kw
        )
        np.testing.assert_array_equal(p_g2, p_g)
        # the fit takes no seed: the constructor's is the only entrance
        with pytest.raises(TypeError, match="seed"):
            regressor.fit(x_obs, y_obs, [1.5, 0.0, 0.2], seed=1, **kw)

    def test_energy_test_weights_stay_one_tailed(self, fitted_regressors, monkeypatch):
        # the grid compare calls energy_test without the two-tailed option
        regressor_pt, _, _, x_obs, _, y_obs, _ = fitted_regressors
        calls = []
        real_energy_test = energy.energy_test

        def spy(x, y, **kwargs):
            calls.append(kwargs)
            return real_energy_test(x, y, **kwargs)

        monkeypatch.setattr(energy, "energy_test", spy)
        np.random.seed(3)
        stat, p = regressor_pt.compare_constructor(
            regressor_pt.generator_cond,
            np.linspace(1, 3, 50),
            np.linspace(1, 3, 50),
            np.linspace(5, 40, 100),
            np.full(100, 0.5),
            x_obs=x_obs,
            y_obs=y_obs,
        )(TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"])
        assert len(calls) == 1
        assert "two_tailed" not in calls[0]
        assert isinstance(stat, float)
        assert isinstance(p, float)


@pytest.mark.slow
class TestLogLinearEnergyPTJaxBackend:
    def test_fit_recovers_params(self, fitted_regressors):
        _, regressor_pt_jax, _, x_obs, _, y_obs, _ = fitted_regressors

        params_list = [
            np.linspace(1.0, 3.0, 4),
            np.linspace(-0.5, 1.5, 4),
            np.linspace(0.05, 0.2, 3),
        ]

        params_mean, params_std, res_arr = regressor_pt_jax.fit(
            x_obs,
            y_obs,
            params_list=params_list,
            N=300,
            num_process=1,
            max_i=1,
            refine=False,
        )

        assert res_arr.shape[1] == 5
        assert np.all(params_std >= 0)
        assert abs(params_mean[0] - TRUE_PARAMS["k"]) < 0.6
        assert abs(params_mean[1] - TRUE_PARAMS["b"]) < 0.6
        assert abs(params_mean[2] - TRUE_PARAMS["sig"]) < 0.15

    def test_invalid_backend_and_chunk_combination(self, fitted_regressors):
        regressor_pt, *_ = fitted_regressors
        xflow, yflow = regressor_pt.xflow, regressor_pt.yflow
        with pytest.raises(ValueError, match="must be 'numpy' or 'jax'"):
            LogLinearEnergyPT(xflow, yflow, backend="gpu")
        with pytest.raises(ValueError, match="numpy backend"):
            LogLinearEnergyPT(xflow, yflow, chunk_size=50, chunk_iter=5, backend="jax")

    def test_fit_starts_no_worker_process(self, fitted_regressors, monkeypatch):
        # the whole grid runs in this process: nothing may fork
        _, regressor_pt_jax, _, x_obs, _, y_obs, _ = fitted_regressors

        def no_fork():
            raise AssertionError("the jax search backend forked a worker process")

        # raising=False: os.fork does not exist on Windows, where nothing forks
        monkeypatch.setattr(os, "fork", no_fork, raising=False)
        params_mean, _, res_arr = regressor_pt_jax.fit(
            x_obs,
            y_obs,
            params_list=[[1.5, 2.5], [0.0, 1.0], [0.05, 0.2]],
            N=200,
            max_i=1,
            refine=False,
        )
        assert res_arr.shape[1] == 5
        assert res_arr.shape[0] > 0
        assert np.all(np.isfinite(params_mean))
