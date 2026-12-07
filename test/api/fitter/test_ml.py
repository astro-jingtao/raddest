import warnings

import emcee
import jax.numpy as jnp
import numpy as np
import pytest

from raddest.api.fitter import LogLinearML
from raddest.tools import data_hash


@pytest.mark.slow
class TestMLSeeds:
    def test_design_and_fit_reproducible_under_seed(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data
        params = jnp.asarray([2.0, 0.5, 0.1])
        # the integration design rests on a KDE sample drawn from the
        # regressor's seed by default: two default calls are identical, the
        # same per-call seed gives the same likelihood, another differs
        ll_a = ml_regressor.log_likelihood(x_obs, x_err, y_obs, y_err, params, seed=1)
        ll_b = ml_regressor.log_likelihood(x_obs, x_err, y_obs, y_err, params, seed=1)
        assert float(ll_a[0]) == float(ll_b[0])
        ll_default = ml_regressor.log_likelihood(x_obs, x_err, y_obs, y_err, params)
        ll_default_again = ml_regressor.log_likelihood(x_obs, x_err, y_obs, y_err, params)
        assert float(ll_default[0]) == float(ll_default_again[0])
        assert float(ll_default[0]) != float(ll_a[0])
        ll_c = ml_regressor.log_likelihood(x_obs, x_err, y_obs, y_err, params, seed=2)
        assert float(ll_c[0]) != float(ll_a[0])
        # two regressors built without a seed drew different ones
        other = LogLinearML(ml_regressor.xflow, ml_regressor.yflow)
        assert isinstance(other.seed, int)
        assert other.seed != ml_regressor.seed
        assert float(other.log_likelihood(x_obs, x_err, y_obs, y_err, params)[0]) != float(
            ll_default[0]
        )
        # a seeded regressor's default design is the per-call seed's
        seeded = LogLinearML(ml_regressor.xflow, ml_regressor.yflow, seed=1)
        assert float(seeded.log_likelihood(x_obs, x_err, y_obs, y_err, params)[0]) == float(ll_a[0])

        fit_a = ml_regressor.fit(x_obs, x_err, y_obs, y_err, params_0=params, n_step=200, seed=1)
        fit_b = ml_regressor.fit(x_obs, x_err, y_obs, y_err, params_0=params, n_step=200, seed=1)
        for arr_a, arr_b in zip(fit_a, fit_b):
            np.testing.assert_array_equal(np.asarray(arr_a), np.asarray(arr_b))
        # the covariance comes from the design the trainer ran on
        cov_design = ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, fit_a[0], n=21, seed=1)
        np.testing.assert_allclose(np.asarray(fit_a[2]), np.asarray(cov_design), rtol=1e-6)

    def test_fit_record_and_get_cov_check(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data
        params = jnp.asarray([2.0, 0.5, 0.1])
        fit_a = ml_regressor.fit(
            x_obs, x_err, y_obs, y_err, params_0=params, n_step=200, n=15, seed=1
        )
        rec = ml_regressor.fit_record_
        np.testing.assert_allclose(rec.params, np.asarray(fit_a[0]))
        assert rec.design["n"] == 15
        assert rec.design["seed"] == 1
        assert rec.data_hash == data_hash(x_obs, x_err, y_obs, y_err)
        # the fit's design at the estimate: no warning; last_fit reproduces it
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cov_design = ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, fit_a[0], n=15, seed=1)
            cov_whole = ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, last_fit=True)
        np.testing.assert_allclose(np.asarray(fit_a[2]), np.asarray(cov_design), rtol=1e-6)
        np.testing.assert_array_equal(np.asarray(cov_whole), np.asarray(cov_design))
        with pytest.raises(ValueError, match="leave these arguments"):
            ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, fit_a[0], last_fit=True)
        with pytest.raises(ValueError, match="leave these arguments"):
            ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, last_fit=True, n=15)
        # another n, another point, other data, another seed: each is reported
        with pytest.warns(UserWarning, match=r"n=21 \(fit: 15\)"):
            ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, fit_a[0], seed=1)
        with pytest.warns(UserWarning, match="params="):
            ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, params, n=15, seed=1)
        with pytest.warns(UserWarning, match="the data differ"):
            ml_regressor.get_cov(x_obs, x_err, y_obs + 1e-6, y_err, fit_a[0], n=15, seed=1)
        with pytest.warns(UserWarning, match="seed="):
            ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, fit_a[0], n=15, seed=2)
        with pytest.raises(ValueError, match="last fit's design"):
            ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, fit_a[0], seed=1, check="raise")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, params, check="skip")
        with pytest.raises(ValueError, match="check must be"):
            ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, params, check="ignore")
        # params are needed unless the last fit's are taken
        with pytest.raises(ValueError, match="get_cov needs params"):
            ml_regressor.get_cov(x_obs, x_err, y_obs, y_err)
        # a seed given as None is the regressor's: the default design
        np.testing.assert_array_equal(
            np.asarray(
                ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, params, seed=None, check="skip")
            ),
            np.asarray(ml_regressor.get_cov(x_obs, x_err, y_obs, y_err, params, check="skip")),
        )

    def test_mcmc_takes_sampler_keywords_and_a_sampler(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data
        nwalkers = 6
        chain_kw = {
            "ndim": 3,
            "initial_state": jnp.asarray(
                np.random.default_rng(0).normal([2.0, 0.5, 0.1], 0.05, size=(nwalkers, 3))
            ),
            "nsteps": 20,
        }
        plain = ml_regressor.get_posterior_mcmc(x_obs, x_err, y_obs, y_err, seed=1, **chain_kw)
        # the sampler keywords reach the sampler: another move, another chain
        explicit = ml_regressor.get_posterior_mcmc(
            x_obs,
            x_err,
            y_obs,
            y_err,
            seed=1,
            sampler_kwargs={"moves": [(emcee.moves.DEMove(), 1.0)]},
            run_mcmc_kwargs={"progress": False},
            **chain_kw,
        )
        assert explicit.get_chain().shape == plain.get_chain().shape
        assert np.all(np.isfinite(explicit.get_chain()))
        assert not np.array_equal(explicit.get_chain(), plain.get_chain())

        # a sampler of the caller's keeps its own log probability and comes back
        def log_prob(theta):
            return -0.5 * np.sum((np.asarray(theta) - [2.0, 0.5, 0.1]) ** 2, axis=-1)

        own = emcee.EnsembleSampler(nwalkers, 3, log_prob, vectorize=True)
        returned = ml_regressor.get_posterior_mcmc(
            x_obs, x_err, y_obs, y_err, sampler=own, **chain_kw
        )
        assert returned is own
        assert own.get_chain().shape == (20, nwalkers, 3)

    def test_posterior_tools_reproducible_under_seed(self, ml_regressor, obs_data):
        x_obs, x_err, y_obs, y_err = obs_data
        kw = {"l_bounds": [1.5, 0.0, 0.05], "u_bounds": [2.5, 1.0, 0.2], "m": 3}
        grid_a, w_a = ml_regressor.get_posterior_qmc(x_obs, x_err, y_obs, y_err, seed=1, **kw)
        grid_b, w_b = ml_regressor.get_posterior_qmc(x_obs, x_err, y_obs, y_err, seed=1, **kw)
        np.testing.assert_array_equal(grid_a, grid_b)
        np.testing.assert_array_equal(np.asarray(w_a), np.asarray(w_b))
        grid_c, _ = ml_regressor.get_posterior_qmc(x_obs, x_err, y_obs, y_err, seed=2, **kw)
        assert not np.array_equal(grid_a, grid_c)

        nwalkers = 6
        initial_state = jnp.asarray(
            np.random.default_rng(0).normal([2.0, 0.5, 0.1], 0.05, size=(nwalkers, 3))
        )
        kw = {"ndim": 3, "initial_state": initial_state, "nsteps": 20}
        chain_a = ml_regressor.get_posterior_mcmc(x_obs, x_err, y_obs, y_err, seed=1, **kw)
        chain_b = ml_regressor.get_posterior_mcmc(x_obs, x_err, y_obs, y_err, seed=1, **kw)
        np.testing.assert_array_equal(chain_a.get_chain(), chain_b.get_chain())
        chain_c = ml_regressor.get_posterior_mcmc(x_obs, x_err, y_obs, y_err, seed=2, **kw)
        assert not np.array_equal(chain_a.get_chain(), chain_c.get_chain())
