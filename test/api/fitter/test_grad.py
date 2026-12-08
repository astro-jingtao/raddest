import warnings

from conftest import TRUE_PARAMS
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from raddest.api.fitter import LogLinearEnergyGrad, RegressorEnergyGrad
from raddest.api.fitter.grad import _bounds_arrays, _check_start, _clip_to_bounds
from raddest.tools import data_hash


@pytest.mark.slow
class TestEnergyGradVerbose:
    def test_verbose_and_converged(self, session_flows, obs_data, capsys):
        xflow, yflow = session_flows
        x_obs, _, y_obs, _ = obs_data
        regressor = LogLinearEnergyGrad(xflow, yflow)

        # lr = 0 keeps params fixed, so the convergence check fires
        params_hat, loss_history = regressor.fit(
            x_obs,
            y_obs,
            jnp.asarray([1.5, 0.0, 0.2]),
            N=100,
            lr=0.0,
            n_step=1000,
            check_per_step=100,
            verbose=True,
        )
        assert "converged" in capsys.readouterr().out
        assert params_hat.shape == (3,)
        assert len(loss_history) >= 2


@pytest.mark.slow
class TestLogLinearEnergyGrad:
    def test_fit_decreases_loss_and_moves_toward_truth(self, fitted_regressors):
        _, _, regressor_grad, x_obs, _, y_obs, _ = fitted_regressors

        params_0 = jnp.asarray([1.5, 0.0, 0.2], dtype=jnp.float32)
        params_hat, loss_history = regressor_grad.fit(
            x_obs, y_obs, params_0, N=300, lr=5e-2, n_step=2000, check_per_step=100
        )

        assert loss_history[-1] < loss_history[0]

        d0 = np.linalg.norm(
            np.asarray(params_0) - [TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]]
        )
        d1 = np.linalg.norm(params_hat - [TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"]])
        assert d1 < d0


class TestRegressorEnergyGradValidation:
    def test_missing_jax_func_raises(self):
        with pytest.raises(TypeError):
            RegressorEnergyGrad(None, None, func_x2y=lambda x, p: x)

    def test_n_eps_is_validated_and_stored(self):
        reg = RegressorEnergyGrad(
            None,
            None,
            func_x2y=lambda x, p: x,
            func_x2y_jax=lambda x, p, eps: x + p[0] * eps[0] + p[1] * eps[1],
            n_eps=2,
        )
        assert reg.n_eps == 2
        with pytest.raises(ValueError, match="n_eps"):
            RegressorEnergyGrad(
                None, None, func_x2y=lambda x, p: x, func_x2y_jax=lambda x, p, eps: x, n_eps=0
            )


class TestEnergyGradCovariance:
    def test_reproducible_parts_and_n_seeds(self, fitted_regressors):
        _, _, regressor_grad, x_obs, _, y_obs, _ = fitted_regressors
        kw = {"N": 150, "n_step": 200, "check_per_step": 100}
        theta, _ = regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **kw)
        sw = regressor_grad.covariance(x_obs, y_obs, theta, N=150)
        assert sw.cov.shape == (3, 3)
        np.testing.assert_allclose(sw.cov, sw.data + sw.simulation, rtol=1e-6)
        assert np.all(np.linalg.eigvalsh(sw.cov) >= -1e-12)
        assert np.all(np.diag(sw.data) > 0)
        assert np.all(np.diag(sw.simulation) > 0)
        np.testing.assert_allclose(sw.std, np.sqrt(np.diag(sw.cov)))
        again = regressor_grad.covariance(x_obs, y_obs, theta, N=150)
        np.testing.assert_allclose(again.cov, sw.cov, rtol=1e-5)
        with pytest.raises(ValueError, match="n_seeds"):
            regressor_grad.covariance(x_obs, y_obs, theta, n_seeds=0)
        # two averaged designs run through the same assembly: the first design
        # is the n_seeds=1 one (child 0 of the seed), the second is new, and the
        # simulation part is the sum of both designs' score covariances over
        # 4 N (one design of 2 N points)
        sw2 = regressor_grad.covariance(x_obs, y_obs, theta, N=150, n_seeds=2, check="skip")
        np.testing.assert_allclose(sw2.cov, sw2.data + sw2.simulation, rtol=1e-6)
        losses = regressor_grad._build_losses(
            x_obs,
            y_obs,
            N=150,
            seed=0,
            n_seeds=2,
            scale=None,
            x_range=None,
            x_err_range=None,
            y_range=None,
            y_err_range=None,
        )
        p32 = jnp.asarray(theta, dtype=jnp.float32)
        sim_pieces = [loss.scores(p32)[1] for loss in losses]
        h_inv = np.linalg.inv(np.mean([loss.hessian(p32) for loss in losses], axis=0))
        expected_sim = (
            h_inv @ (sum(np.cov(b, rowvar=False, ddof=1) / len(b) for b in sim_pieces) / 4) @ h_inv
        )
        np.testing.assert_allclose(sw2.simulation, expected_sim, rtol=1e-5)

    def test_at_n_seeds_rescales_the_simulation_part(self, fitted_regressors):
        _, _, regressor_grad, x_obs, _, y_obs, _ = fitted_regressors
        kw = {"N": 150, "n_step": 200, "check_per_step": 100}
        theta, _ = regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **kw)
        sw = regressor_grad.covariance(x_obs, y_obs, theta, N=150)
        assert sw.n_seeds == 1
        # the data part stays, the simulation part divides by the number of designs
        for n_seeds in (1, 2, 5):
            at = sw.at_n_seeds(n_seeds)
            assert at.n_seeds == n_seeds
            np.testing.assert_array_equal(at.data, sw.data)
            np.testing.assert_allclose(at.simulation, sw.simulation / n_seeds, rtol=1e-7)
            np.testing.assert_allclose(at.cov, at.data + at.simulation, rtol=1e-6)
            np.testing.assert_allclose(
                at.std, np.sqrt(np.diag(sw.data) + np.diag(sw.simulation) / n_seeds), rtol=1e-6
            )
        np.testing.assert_array_equal(sw.at_n_seeds(1).cov, sw.cov)
        # the count is the base: from a sandwich evaluated on two designs the
        # method scales relative to those two, and K = 2 returns the sandwich
        sw2 = regressor_grad.covariance(x_obs, y_obs, theta, N=150, n_seeds=2, check="skip")
        assert sw2.n_seeds == 2
        np.testing.assert_allclose(sw2.at_n_seeds(2).cov, sw2.cov, rtol=1e-12)
        np.testing.assert_allclose(sw2.at_n_seeds(4).simulation, sw2.simulation / 2, rtol=1e-12)
        # the closed form's agreement with the exact K-design evaluation is a
        # measurement of the design noise (within 10% at N = 2000, 31% at this
        # mock's N = 150, platform-dependent in sigma), not a test fixture
        with pytest.raises(ValueError, match="n_seeds"):
            sw.at_n_seeds(0)


class TestEnergyGradScale:
    KW = {"N": 150, "n_step": 300, "check_per_step": 100}
    P0 = [1.5, 0.0, 0.2]

    def test_unit_scale_is_the_identity_and_a_common_factor_changes_nothing(
        self, fitted_regressors
    ):
        _, _, reg, x_obs, _, y_obs, _ = fitted_regressors
        theta, history = reg.fit(x_obs, y_obs, self.P0, **self.KW)
        assert reg.fit_record_.design["scale"] is None
        theta_ones, history_ones = reg.fit(x_obs, y_obs, self.P0, scale=[1, 1], **self.KW)
        np.testing.assert_array_equal(theta_ones, theta)
        np.testing.assert_array_equal(history_ones, history)
        np.testing.assert_array_equal(reg.fit_record_.design["scale"], [1.0, 1.0])

        theta_c, history_c = reg.fit(x_obs, y_obs, self.P0, scale=[2.5, 2.5], **self.KW)
        np.testing.assert_allclose(theta_c, theta, rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(history_c[0], 2.5 * history[0], rtol=1e-5)
        # the sandwich is invariant too; the two fits end at estimates that
        # differ by float32 rounding of the optimization path, and the
        # sandwich's small entries are sensitive to a 1e-6 shift of the point
        # the first sandwich is taken at the scale of the first fit, not the
        # last one's: the design check is skipped on purpose
        cov = reg.covariance(x_obs, y_obs, theta, N=150, scale=[1, 1], check="skip")
        cov_c = reg.covariance(x_obs, y_obs, theta_c, N=150, scale=[2.5, 2.5])
        np.testing.assert_allclose(cov_c.std, cov.std, rtol=0.03)

    def test_covariance_and_bootstrap_take_the_scale_explicitly(self, fitted_regressors):
        # the fit's scale is recorded but not reused: the default is no
        # scaling, so the estimator's own sandwich asks for its scale
        _, _, reg, x_obs, _, y_obs, _ = fitted_regressors
        theta, _ = reg.fit(x_obs, y_obs, self.P0, scale=[1, 3], **self.KW)
        np.testing.assert_array_equal(reg.fit_record_.design["scale"], [1.0, 3.0])
        cov_default = reg.covariance(x_obs, y_obs, theta, N=150, check="skip")
        cov_unscaled = reg.covariance(x_obs, y_obs, theta, N=150, scale=[1, 1], check="skip")
        cov_scaled = reg.covariance(x_obs, y_obs, theta, N=150, scale=[1, 3])
        np.testing.assert_allclose(cov_default.cov, cov_unscaled.cov, rtol=1e-5)
        assert not np.allclose(cov_scaled.cov, cov_default.cov, rtol=1e-3)
        # passing the recorded scale back, or asking for the fit's whole
        # design, gives the fitted estimator's sandwich
        np.testing.assert_array_equal(
            reg.covariance(x_obs, y_obs, theta, N=150, scale=reg.fit_record_.design["scale"]).cov,
            cov_scaled.cov,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            np.testing.assert_array_equal(
                reg.covariance(x_obs, y_obs, last_fit=True).cov, cov_scaled.cov
            )

        # the refits here use other settings than the fit on purpose, so the
        # design check is skipped
        boot_kw = {"B": 2, "N": 100, "n_step": 100, "check_per_step": 100, "check": "skip"}
        boot_default = reg.bootstrap(x_obs, y_obs, theta, **boot_kw)
        boot_unscaled = reg.bootstrap(x_obs, y_obs, theta, scale=[1, 1], **boot_kw)
        boot_scaled = reg.bootstrap(x_obs, y_obs, theta, scale=[1, 3], **boot_kw)
        np.testing.assert_array_equal(boot_default.params, boot_unscaled.params)
        assert not np.array_equal(boot_scaled.params, boot_default.params)

    def test_preset_refused_on_the_loss(self, fitted_regressors):
        _, _, reg, x_obs, _, y_obs, _ = fitted_regressors
        with pytest.raises(TypeError, match="unit_variance"):
            reg.fit(x_obs, y_obs, self.P0, scale="unit_variance", N=100, n_step=100)


class TestEnergyGradFitRecord:
    """``fit`` records what it did; ``covariance`` and ``bootstrap`` check
    their arguments against it, or take it wholesale with ``last_fit=True``."""

    KW = {"N": 150, "n_step": 200, "check_per_step": 100, "scale": [1, 3]}

    def test_fit_records_data_params_and_design(self, fitted_regressors):
        _, _, reg, x_obs, _, y_obs, _ = fitted_regressors
        theta, _ = reg.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **self.KW)
        rec = reg.fit_record_
        np.testing.assert_array_equal(rec.params, theta)
        assert rec.data_hash == data_hash(x_obs, y_obs)
        assert rec.data_hash != data_hash(x_obs, y_obs + 1e-9)
        assert rec.design["N"] == 150
        assert rec.design["n_seeds"] == 1
        np.testing.assert_array_equal(rec.design["scale"], [1.0, 3.0])
        assert rec.design["x_range"] == (reg.xflow.x_min, reg.xflow.x_max)
        assert rec.optimizer is None
        assert rec.optimizer_kwargs["n_step"] == 200

    def test_last_fit_takes_the_whole_design(self, fitted_regressors):
        _, _, reg, x_obs, _, y_obs, _ = fitted_regressors
        theta, _ = reg.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **self.KW)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            explicit = reg.covariance(x_obs, y_obs, theta, N=150, scale=[1, 3])
            whole = reg.covariance(x_obs, y_obs, last_fit=True)
            again = reg.covariance(x_obs, y_obs, last_fit=True)
        np.testing.assert_array_equal(whole.cov, explicit.cov)
        np.testing.assert_array_equal(again.cov, explicit.cov)
        with pytest.raises(ValueError, match="leave these arguments"):
            reg.covariance(x_obs, y_obs, last_fit=True, N=150)
        with pytest.raises(ValueError, match="leave these arguments"):
            reg.covariance(x_obs, y_obs, theta, last_fit=True)
        fresh = LogLinearEnergyGrad(reg.xflow, reg.yflow)
        with pytest.raises(ValueError, match="previous fit"):
            fresh.covariance(x_obs, y_obs, last_fit=True)
        # the bootstrap refits with the fit's design, scale and optimizer settings
        boot_kw = {"B": 2}
        whole_boot = reg.bootstrap(x_obs, y_obs, last_fit=True, **boot_kw)
        explicit_boot = reg.bootstrap(
            x_obs, y_obs, theta, N=150, n_step=200, scale=[1, 3], **boot_kw
        )
        np.testing.assert_array_equal(whole_boot.params, explicit_boot.params)
        with pytest.raises(ValueError, match="leave these arguments"):
            reg.bootstrap(x_obs, y_obs, last_fit=True, lr=1e-3, **boot_kw)

    def test_mismatches_are_reported(self, fitted_regressors):
        _, _, reg, x_obs, _, y_obs, _ = fitted_regressors
        theta, _ = reg.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **self.KW)
        # the fit's design at the estimate: no warning (params to rounding)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            reg.covariance(x_obs, y_obs, theta, N=150, scale=[1, 3])
            reg.covariance(x_obs, y_obs, theta + 1e-9, N=150, scale=[1, 3])
        with pytest.warns(UserWarning, match=r"N=1000 \(fit: 150\)"):
            reg.covariance(x_obs, y_obs, theta, scale=[1, 3])
        with pytest.warns(UserWarning, match="scale=None \\(fit: "):
            reg.covariance(x_obs, y_obs, theta, N=150)
        with pytest.warns(UserWarning, match="params="):
            reg.covariance(x_obs, y_obs, [2.5, 0.0, 0.2], N=150, scale=[1, 3])
        with pytest.warns(UserWarning, match="the data differ"):
            reg.covariance(x_obs, y_obs + 1e-6, theta, N=150, scale=[1, 3])
        with pytest.warns(UserWarning, match="x_range="):
            reg.covariance(x_obs, y_obs, theta, N=150, scale=[1, 3], x_range=(1.0, 2.0))
        # several differences are listed in one warning
        with pytest.warns(UserWarning, match="last fit's design") as record:
            reg.covariance(x_obs, y_obs, theta)
        assert len(record) == 1
        assert "N=1000" in str(record[0].message)
        assert "scale=None" in str(record[0].message)
        with pytest.raises(ValueError, match="last fit's design"):
            reg.covariance(x_obs, y_obs, theta, check="raise")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            reg.covariance(x_obs, y_obs, theta, check="skip")
        with pytest.raises(ValueError, match="check must be"):
            reg.covariance(x_obs, y_obs, theta, check="ignore")
        with pytest.raises(ValueError, match="needs params"):
            reg.covariance(x_obs, y_obs)
        # before any fit there is nothing to compare against
        fresh = LogLinearEnergyGrad(reg.xflow, reg.yflow)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fresh.covariance(x_obs, y_obs, theta, N=50)

    def test_bootstrap_checks_the_optimizer_settings(self, fitted_regressors):
        _, _, reg, x_obs, _, y_obs, _ = fitted_regressors
        theta, _ = reg.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **self.KW)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            reg.bootstrap(x_obs, y_obs, theta, B=2, N=150, n_step=200, scale=[1, 3])
        with pytest.warns(UserWarning, match=r"n_step=10000 \(fit: 200\)"):
            reg.bootstrap(x_obs, y_obs, theta, B=2, N=150, scale=[1, 3])
        with pytest.warns(UserWarning, match="optimizer="):
            reg.bootstrap(
                x_obs,
                y_obs,
                theta,
                B=2,
                N=150,
                n_step=200,
                scale=[1, 3],
                optimizer=optax.adam(1e-2),
            )
        with pytest.raises(ValueError, match="last fit's design"):
            reg.bootstrap(x_obs, y_obs, theta, B=2, N=150, scale=[1, 3], check="raise")


class TestEnergyGradBootstrap:
    def test_pairs_and_parametric(self, fitted_regressors, capsys):
        _, _, regressor_grad, x_obs, _, y_obs, _ = fitted_regressors
        theta, _ = regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], N=100, n_step=300)
        kw = {"B": 3, "N": 100, "n_step": 500, "check": "skip"}
        res = regressor_grad.bootstrap(x_obs, y_obs, theta, **kw)
        assert res.params.shape == (3, 3)
        assert res.std.shape == (3,)
        assert np.all(res.std > 0)
        assert np.all(res.ci_lower < theta)
        assert np.all(res.ci_upper > theta)
        # a pairs resample keeps about 63% of the points distinct
        assert np.all((res.n_unique > 0.5 * len(x_obs)) & (res.n_unique < len(x_obs)))
        assert res.method == "pairs"
        # the replicates follow the regressor's seed: the same regressor
        # (or one built with the same seed) repeats them, another seed differs
        again = regressor_grad.bootstrap(x_obs, y_obs, theta, **kw)
        np.testing.assert_array_equal(res.params, again.params)
        same = LogLinearEnergyGrad(regressor_grad.xflow, regressor_grad.yflow, seed=0)
        np.testing.assert_array_equal(same.bootstrap(x_obs, y_obs, theta, **kw).params, res.params)
        other = LogLinearEnergyGrad(regressor_grad.xflow, regressor_grad.yflow, seed=7)
        assert not np.array_equal(other.bootstrap(x_obs, y_obs, theta, **kw).params, res.params)
        # an unseeded regressor drew its seed at construction: it repeats its
        # replicates, and another unseeded regressor differs
        unseeded = LogLinearEnergyGrad(regressor_grad.xflow, regressor_grad.yflow)
        first = unseeded.bootstrap(x_obs, y_obs, theta, **kw)
        second = unseeded.bootstrap(x_obs, y_obs, theta, **kw)
        np.testing.assert_array_equal(first.params, second.params)
        another = LogLinearEnergyGrad(regressor_grad.xflow, regressor_grad.yflow)
        assert not np.array_equal(another.bootstrap(x_obs, y_obs, theta, **kw).params, first.params)
        res_par = regressor_grad.bootstrap(x_obs, y_obs, theta, method="parametric", **kw)
        assert res_par.method == "parametric"
        assert np.all(res_par.n_unique == len(x_obs))
        assert not np.array_equal(res_par.params, res.params)
        with pytest.raises(ValueError, match="method"):
            regressor_grad.bootstrap(x_obs, y_obs, theta, method="wild", **kw)
        with pytest.raises(ValueError, match="B must"):
            regressor_grad.bootstrap(x_obs, y_obs, theta, **{**kw, "B": 1})
        with pytest.raises(ValueError, match="alpha"):
            regressor_grad.bootstrap(x_obs, y_obs, theta, alpha=1.0, **kw)
        # params are needed unless the last fit's are taken
        with pytest.raises(ValueError, match="bootstrap needs params"):
            regressor_grad.bootstrap(x_obs, y_obs, None, **kw)
        # verbose reports each replicate as it lands and changes nothing else
        res_verbose = regressor_grad.bootstrap(x_obs, y_obs, theta, **{**kw, "verbose": True})
        assert "bootstrap 3/3:" in capsys.readouterr().out
        np.testing.assert_array_equal(res_verbose.params, res.params)

    def test_pairs_mean_is_the_design_averaged_estimate(self, fitted_regressors):
        _, _, regressor_grad, x_obs, _, y_obs, _ = fitted_regressors
        kw = {"B": 4, "N": 100, "n_step": 300, "check": "skip"}
        theta, _ = regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], N=100, n_step=300)
        res = regressor_grad.bootstrap(x_obs, y_obs, theta, **kw)
        # the replicate mean, and its standard error: the sandwich's data part
        # and the replicate std over sqrt(B) in quadrature
        sandwich = regressor_grad.covariance(x_obs, y_obs, theta, N=100, check="skip")
        np.testing.assert_allclose(res.mean, res.params.mean(axis=0), rtol=1e-12)
        np.testing.assert_allclose(
            res.mean_std, np.sqrt(np.diag(sandwich.data) + res.std**2 / 4), rtol=1e-6
        )
        # the data part alone is the B -> infinity limit
        assert np.all(res.mean_std > np.sqrt(np.diag(sandwich.data)))
        # last_fit=True is the same bootstrap, mean included
        from_record = regressor_grad.bootstrap(x_obs, y_obs, last_fit=True, B=4)
        np.testing.assert_array_equal(from_record.params, res.params)
        np.testing.assert_allclose(from_record.mean_std, res.mean_std, rtol=1e-12)
        # at n_seeds=K the replicates are K-design refits and the data part is
        # the K-design sandwich's
        res2 = regressor_grad.bootstrap(x_obs, y_obs, theta, n_seeds=2, **kw)
        sandwich2 = regressor_grad.covariance(x_obs, y_obs, theta, N=100, n_seeds=2, check="skip")
        np.testing.assert_allclose(res2.mean, res2.params.mean(axis=0), rtol=1e-12)
        np.testing.assert_allclose(
            res2.mean_std, np.sqrt(np.diag(sandwich2.data) + res2.std**2 / 4), rtol=1e-6
        )
        # the parametric replicates are centred on the estimate: no design average
        res_par = regressor_grad.bootstrap(x_obs, y_obs, theta, method="parametric", **kw)
        assert res_par.mean is None
        assert res_par.mean_std is None


class _FreeLogLinearEnergyGrad(LogLinearEnergyGrad):
    """The log-linear gradient model without the sigma bound."""

    lower_bounds = None


class TestLowerBounds:
    """A parameter's declared lower bound and its projection in the fit."""

    BOUNDS = (None, None, 0.0)

    def test_helpers(self):
        bounds = _bounds_arrays(self.BOUNDS, jnp.zeros(0).dtype)
        below = jnp.asarray([1.5, -0.2, -0.1])
        np.testing.assert_allclose(np.asarray(_clip_to_bounds(below, bounds)), [1.5, -0.2, 0.0])
        with pytest.raises(ValueError, match=r"parameter\(s\) \[2\] start below \[0\.0\]"):
            _check_start(below, bounds)
        # the bound itself is a feasible start, and an unbounded tuple clips nothing
        _check_start(jnp.asarray([1.5, -0.2, 0.0]), bounds)
        free = _bounds_arrays((None, None, None), jnp.zeros(0).dtype)
        np.testing.assert_array_equal(np.asarray(_clip_to_bounds(below, free)), below)

    def test_the_log_linear_gradient_model_bounds_sigma(self):
        assert LogLinearEnergyGrad.lower_bounds == (None, None, 0.0)
        assert RegressorEnergyGrad.lower_bounds is None

    def test_a_start_below_the_bound_raises(self, fitted_regressors):
        _, _, regressor_grad, x_obs, _, y_obs, _ = fitted_regressors
        with pytest.raises(ValueError, match="params_0 must not start below the lower bounds"):
            regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, -0.1], N=50)

    def test_the_interior_fit_is_bitwise_the_free_one(self, fitted_regressors):
        _, _, regressor_grad, x_obs, _, y_obs, _ = fitted_regressors
        free = _FreeLogLinearEnergyGrad(
            regressor_grad.xflow, regressor_grad.yflow, seed=regressor_grad.seed
        )
        kw = {"N": 150, "n_step": 200, "check_per_step": 100}
        theta, history = regressor_grad.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **kw)
        theta_free, history_free = free.fit(x_obs, y_obs, [1.5, 0.0, 0.2], **kw)
        assert theta[2] > 0
        np.testing.assert_array_equal(theta, theta_free)
        np.testing.assert_array_equal(history, history_free)

    def test_an_estimate_pushed_below_zero_stays_on_zero(self, fitted_regressors):
        _, _, regressor_grad, x_obs, _, y_obs, _ = fitted_regressors

        # LogLinearEnergyGrad's sigma >= 0 bound clamps updates pushed below 0
        # while the unbounded subclass crosses below 0
        push_neg = optax.GradientTransformation(
            lambda p: (),
            lambda g, s, p=None: (jnp.asarray([0.0, 0.0, -0.1], dtype=g.dtype), s),
        )
        bounded = LogLinearEnergyGrad(regressor_grad.xflow, regressor_grad.yflow, seed=0)
        free = _FreeLogLinearEnergyGrad(regressor_grad.xflow, regressor_grad.yflow, seed=0)
        theta_s, _ = bounded.fit(
            x_obs, y_obs, [2.0, 0.5, 0.05], N=50, n_step=5, check_per_step=5, optimizer=push_neg
        )
        theta_free_s, _ = free.fit(
            x_obs, y_obs, [2.0, 0.5, 0.05], N=50, n_step=5, check_per_step=5, optimizer=push_neg
        )
        assert theta_s[2] == pytest.approx(0.0, abs=1e-7)
        assert theta_free_s[2] < 0
        np.testing.assert_allclose(theta_s[:2], theta_free_s[:2], atol=1e-6)

        # Under real optax.adam gradients on obs_data (true b = 0.5), a lower
        # bound above the optimum (b >= 0.8) holds the iterate on the bound
        # while the free fit moves strictly below it
        class _BoundedIntercept(LogLinearEnergyGrad):
            lower_bounds = (None, 0.8, 0.0)

        kw = {"N": 200, "n_step": 300, "check_per_step": 100}
        bounded_b = _BoundedIntercept(regressor_grad.xflow, regressor_grad.yflow, seed=0)
        theta_b, _ = bounded_b.fit(x_obs, y_obs, [1.5, 1.0, 0.2], **kw)
        theta_free_b, _ = free.fit(x_obs, y_obs, [1.5, 1.0, 0.2], **kw)
        assert theta_b[1] == pytest.approx(0.8, abs=1e-7)
        assert theta_free_b[1] < 0.8

        # a fit that starts on the bound is allowed
        theta_in, _ = bounded.fit(x_obs, y_obs, [1.5, 0.0, 0.0], **kw)
        assert np.all(np.isfinite(theta_in))
