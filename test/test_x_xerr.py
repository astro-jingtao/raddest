import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
import pytest
from pzflow import Flow
from pzflow.bijectors import Chain, RollingSplineCoupling

from raddest.api.flowvi import FlowVI
from raddest.reg.mock import gen_xy_obs_prepare
from raddest.transfer import NegLogPlus, XShiftNegLogPlus
from raddest.x_xerr import (
    construct_nf_fit_func,
    construct_x_xerr_w,
    find_uv_bounds,
    flow_params_init,
    gen_xobs_trans,
    gen_xobs_trans_log_rotation,
    gen_xobs_trans_neglogplus,
    gen_xobs_trans_neglogplus_xshift,
    gen_xobs_trans_xshift_neglogplus,
    nf_fit_frame,
    nf_fit_general,
    nf_fit_trans_log_rotation,
    nf_fit_trans_neglogplus,
)

RNG = np.random.default_rng(0)


def make_data(n=300):
    x = RNG.uniform(1, 3, size=n)
    x_err = RNG.uniform(0.05, 0.15, size=n)
    x_obs = RNG.normal(x, x_err)
    return x_obs, x_err


@pytest.mark.slow
class TestNfFitVariants:
    def test_neglogplus_roundtrip(self):
        x_obs, x_err = make_data()
        flow, _loss, params = nf_fit_trans_neglogplus(
            x_obs,
            x_err,
            optimizer=optax.adam(1e-2),
            n_pre=5,
            n_train=5,
            n_node=5,
            verbose=False,
            early_stop=False,
        )
        _x_gen, _x_err_gen, x_obs_gen = gen_xobs_trans_neglogplus(
            flow, 100, x_min=0.5, x_max=3.5, x_err_min=0.0, x_err_max=0.5, transfer_params=params
        )
        assert np.asarray(x_obs_gen).shape == (100,)

    def test_log_rotation_roundtrip(self):
        x_obs, x_err = make_data()
        flow, _loss, params = nf_fit_trans_log_rotation(
            x_obs,
            x_err,
            theta=0.1,
            optimizer=optax.adam(1e-2),
            n_pre=5,
            n_train=5,
            n_node=5,
            verbose=False,
            early_stop=False,
        )
        _x_gen, _x_err_gen, x_obs_gen = gen_xobs_trans_log_rotation(
            flow, 100, x_min=0.5, x_max=3.5, x_err_min=0.0, x_err_max=0.5, transfer_params=params
        )
        assert np.asarray(x_obs_gen).shape == (100,)


class TestGenXobsTransWrappers:
    def test_no_transfer(self):
        x_obs, x_err = make_data()
        flow_vi = FlowVI(x_min=0, x_max=4, x_err_min=0, x_err_max=0.5)
        flow_vi.fit(x_obs, x_err, n_pre=5, n_train=5, n_node=5, early_stop=False, seed=0)
        _x_gen, _x_err_gen, x_obs_gen = gen_xobs_trans(
            flow_vi.flow, 50, x_min=0.5, x_max=3.5, x_err_min=0.0, x_err_max=0.5, return_numpy=True
        )
        assert np.asarray(x_obs_gen).shape == (50,)

    def test_xshift_variants_with_zero_shift(self):
        x_obs, x_err = make_data()
        flow, _loss, params = nf_fit_trans_neglogplus(
            x_obs, x_err, optimizer=optax.adam(1e-2), n_pre=5, n_train=5, n_node=5, early_stop=False
        )
        # shift = 0 reduces both xshift variants to plain NegLogPlus
        p3 = [float(params[0]), float(params[1]), 0.0]
        out1 = gen_xobs_trans_neglogplus_xshift(
            flow, 50, x_min=0.5, x_max=3.5, x_err_min=0.0, x_err_max=0.5, transfer_params=p3
        )
        out2 = gen_xobs_trans_xshift_neglogplus(
            flow, 50, x_min=0.5, x_max=3.5, x_err_min=0.0, x_err_max=0.5, transfer_params=p3
        )
        for out in (out1, out2):
            assert np.asarray(out[2]).shape == (50,)


class _FixedSampleFlow:
    """A flow stand-in whose ``sample`` returns fixed (x_obs, x_err) columns."""

    def __init__(self, x: np.ndarray, x_err: np.ndarray) -> None:
        self._samples = pd.DataFrame({"x_obs": x, "x_err": x_err})

    def sample(self, n, seed=None) -> pd.DataFrame:
        return self._samples.iloc[:n]


class TestGenXobsTransRangeBoundary:
    """The configured range is closed: a sample exactly on a bound is kept."""

    def test_samples_on_the_bounds_are_kept(self):
        # four rows exactly on a bound (x_min, x_max, x_err_min, x_err_max),
        # then four just outside the same bounds
        x = np.array([0.5, 3.5, 2.0, 2.0, 0.5 - 1e-9, 3.5 + 1e-9, 2.0, 2.0])
        x_err = np.array([0.2, 0.2, 0.1, 0.4, 0.2, 0.2, 0.1 - 1e-9, 0.4 + 1e-9])
        x_gen, x_err_gen, x_obs_gen = gen_xobs_trans(
            _FixedSampleFlow(x, x_err),
            8,
            x_min=0.5,
            x_max=3.5,
            x_err_min=0.1,
            x_err_max=0.4,
            return_numpy=True,
            seed=0,
        )
        assert x_gen.tolist() == [0.5, 3.5, 2.0, 2.0]
        assert x_err_gen.tolist() == [0.2, 0.2, 0.1, 0.4]
        assert x_obs_gen.shape == (4,)
        assert np.all(x_obs_gen != x_gen)


@pytest.mark.slow
class TestGenXobsTransOnShort:
    """on_short: fewer than N of the 2N drawn samples inside the range."""

    @staticmethod
    def _narrow_x_max(xflow, q=0.2) -> float:
        # a bound at a low quantile of the flow's x leaves about q * 2N < N samples
        x_gen = xflow.sample(20000, return_numpy=True)[0]
        return float(np.quantile(x_gen, q))

    def test_truncate_is_the_default(self, session_flows):
        xflow, _ = session_flows
        x_max = self._narrow_x_max(xflow)
        x, x_err, x_obs = xflow.sample(200, x_max=x_max, return_numpy=True)
        assert 0 < len(x) < 200
        assert len(x) == len(x_err) == len(x_obs)

    def test_raise_mode(self, session_flows):
        xflow, _ = session_flows
        x_max = self._narrow_x_max(xflow)
        with pytest.raises(ValueError, match="lie inside the range"):
            xflow.sample(200, x_max=x_max, return_numpy=True, on_short="raise")
        x, _, _ = xflow.sample(200, return_numpy=True, on_short="raise")
        assert len(x) == 200

    def test_invalid_mode(self, session_flows):
        xflow, _ = session_flows
        with pytest.raises(ValueError, match="on_short"):
            xflow.sample(50, on_short="warn")

    def test_wrappers_and_prepare_forward_the_mode(self, session_flows):
        xflow, yflow = session_flows
        x_max = self._narrow_x_max(xflow)
        with pytest.raises(ValueError, match="lie inside the range"):
            gen_xobs_trans_neglogplus(
                xflow.flow,
                100,
                x_min=0.5,
                x_max=x_max,
                x_err_min=0,
                x_err_max=0.5,
                transfer_params=xflow.transfer_params,
                on_short="raise",
            )
        ranges = {
            "x_range": (0.5, x_max),
            "x_err_range": (0, 0.5),
            "y_range": (1.0, 45.0),
            "y_err_range": (0, 3.0),
        }
        with pytest.raises(ValueError, match="lie inside the range"):
            gen_xy_obs_prepare(xflow.flow, yflow.flow, n=100, on_short="raise", **ranges)
        out = gen_xy_obs_prepare(
            xflow.flow,
            yflow.flow,
            n=100,
            x_transfer=xflow.transfer,
            x_transfer_params=xflow.transfer_params,
            y_transfer=yflow.transfer,
            y_transfer_params=yflow.transfer_params,
            return_numpy=True,
            **ranges,
        )
        assert len(out[0]) < 100


class TestFlowVIFitOptions:
    def test_skip_fitting_if_init_good(self):
        x_obs, x_err = make_data(200)
        flow_vi = FlowVI(x_min=0, x_max=4, x_err_min=0, x_err_max=0.5)
        flow_vi.fit(
            x_obs,
            x_err,
            n_pre=5,
            n_train=5,
            n_node=5,
            early_stop=False,
            skip_fitting_if_init_good=True,
            init_good_threshold=-1.0,
            verbose=True,
            seed=0,
        )
        assert flow_vi.fitted
        assert flow_vi.loss == []

    def test_skip_fitting_check_runs_but_continues(self, capsys):
        x_obs, x_err = make_data(200)
        flow_vi = FlowVI(x_min=0, x_max=4, x_err_min=0, x_err_max=0.5)
        flow_vi.fit(
            x_obs,
            x_err,
            n_pre=5,
            n_train=5,
            n_node=5,
            early_stop=False,
            skip_fitting_if_init_good=True,
            init_good_threshold=0.99,
            verbose=True,
            seed=0,
        )
        assert flow_vi.fitted
        assert "KS test p-value" in capsys.readouterr().out

    def test_skip_fitting_check_is_silent_when_not_verbose(self, capsys):
        x_obs, x_err = make_data(200)
        flow_vi = FlowVI(x_min=0, x_max=4, x_err_min=0, x_err_max=0.5)
        flow_vi.fit(
            x_obs,
            x_err,
            n_pre=5,
            n_train=3,
            n_node=5,
            early_stop=False,
            skip_fitting_if_init_good=True,
            seed=0,
        )
        assert flow_vi.fitted
        assert capsys.readouterr().out == ""

    def test_early_stop_stuck(self):
        x_obs, x_err = make_data(200)
        flow_vi = FlowVI(x_min=0, x_max=4, x_err_min=0, x_err_max=0.5)
        flow_vi.fit(
            x_obs,
            x_err,
            n_pre=5,
            n_train=50,
            n_node=5,
            check_per_step=1,
            early_stop=True,
            max_stuck=1,
            stuck_frac=1e-9,
            verbose=False,
            seed=0,
        )
        assert flow_vi.fitted

    def test_re_estimate_transfer_params(self):
        x_obs, x_err = make_data(200)
        flow_vi = FlowVI(
            x_min=0,
            x_max=4,
            x_err_min=0,
            x_err_max=0.5,
            transfer=NegLogPlus(),
            transfer_params=None,
        )
        flow_vi.fit(
            x_obs,
            x_err,
            n_pre=5,
            n_train=5,
            n_node=5,
            early_stop=False,
            re_estimate_transer_params=True,
            seed=0,
        )
        assert len(flow_vi.transfer_params) == 2

    def test_re_estimate_without_estimator_raises(self):
        x_obs, x_err = make_data(200)
        flow_vi = FlowVI(
            x_min=0,
            x_max=4,
            x_err_min=0,
            x_err_max=0.5,
            transfer=XShiftNegLogPlus(),
            transfer_params=[1.0, 0.1, 0.5],
        )
        with pytest.raises(ValueError, match="parameter estimator"):
            flow_vi.fit(x_obs, x_err, n_pre=0, n_train=0, n_node=3, re_estimate_transer_params=True)

    def test_derive_uv_bounds(self):
        x_obs, x_err = make_data(200)
        flow_vi = FlowVI(x_min=0, x_max=4, x_err_min=0, x_err_max=0.5)
        flow_vi.fit(
            x_obs,
            x_err,
            n_pre=5,
            n_train=5,
            n_node=5,
            early_stop=False,
            derive_uv_bounds=True,
            seed=0,
        )
        assert flow_vi.fitted


class TestFindUVBounds:
    def test_chain_without_bounds_raises(self):
        flow = Flow(["x_obs", "x_err"], bijector=Chain(RollingSplineCoupling(2)))
        with pytest.raises(ValueError, match="Cannot find bounds"):
            construct_nf_fit_func(optax.adam(1e-3), flow)

    def test_flow_without_bounds_raises_at_fit(self):

        x_obs, x_err = make_data(100)
        flow = Flow(["x_obs", "x_err"], bijector=Chain(RollingSplineCoupling(2)))
        with pytest.raises(ValueError, match="does not have bounds"):
            nf_fit_general(
                x_obs,
                x_err,
                optimizer=optax.adam(1e-2),
                flow=flow,
                n_pre=0,
                n_train=1,
                n_node=3,
                early_stop=False,
            )

    def test_a_flow_without_a_bijector_has_no_bounds(self):
        # a flow that was given no bijector carries no bijector info at all
        flow = Flow(["x_obs", "x_err"])
        assert flow._bijector_info is None
        assert find_uv_bounds(None) is None

    def test_a_built_flow_without_pretraining_or_bounds_raises_at_init(self):
        # n_pre=0 leaves a flow built here without a bijector: the caller
        # gets the message naming the two ways out, not a TypeError
        x_obs, x_err = make_data(100)
        with pytest.raises(ValueError, match="try to set n_pre > 0"):
            flow_params_init(x_obs, x_err, x_min=0, x_max=4, x_err_min=0, x_err_max=0.5, n_pre=0)


class TestNfFitFrame:
    """The training loop's bookkeeping on scripted losses: the check
    classification (worse, close, better), the stuck counter, and the best
    parameters it returns."""

    @staticmethod
    def _frame(losses, *, early_stop=True, max_stuck=2) -> tuple:
        # one check per step; the "parameters" count the steps, so the
        # returned best tells which check it was taken at
        scripted = iter(np.asarray(losses, dtype=float))
        opt = optax.adam(1e-3)

        def log_likelihood(params, u_ext, v_ext, w):
            return jnp.asarray(next(scripted))

        def update_params(params, opt_state, u_ext, v_ext, w):
            return params + 1, opt_state

        return nf_fit_frame(
            None,
            None,
            None,
            jnp.zeros(3),
            opt,
            update_params=update_params,
            log_likelihood=log_likelihood,
            n_train=len(losses),
            check_per_step=1,
            early_stop=early_stop,
            max_stuck=max_stuck,
        )

    def test_worse_checks_stop_the_run_and_the_best_is_kept(self):
        params_best, loss = self._frame([1.0, 2.0, 3.0, 4.0, 5.0], max_stuck=2)
        # the first loss is the best; the next two are worse, the third
        # worse one is one past max_stuck and stops before it is recorded
        assert loss == [1.0, 2.0, 3.0]
        # the parameters as they were at the first check, after one update
        np.testing.assert_array_equal(params_best, np.ones(3))

    def test_without_early_stop_every_check_runs(self):
        params_best, loss = self._frame([1.0, 3.0, 0.5, 9.0, 9.0], early_stop=False)
        assert loss == [1.0, 3.0, 0.5, 9.0, 9.0]
        # the best (0.5) was seen at the third check, after three updates
        np.testing.assert_array_equal(params_best, np.full(3, 3.0))


class TestConstructXXerrWMethods:
    def test_inter_grid(self):
        x_ext, _x_err_ext, _w = construct_x_xerr_w(
            jnp.asarray([1.0, 2.0]), jnp.asarray([0.1, 0.2]), n_node=6, int_method="inter_grid"
        )
        assert x_ext.shape == (2, 6)


class TestFlowParamsInitRange:
    def test_empty_in_range_set_names_the_cause(self, monkeypatch):
        x_obs, x_err = make_data(50)

        def far_out_of_range(x_obs, x_err, **kwargs):
            return np.full_like(x_obs, 1e4), np.full_like(x_err, 1e4)

        monkeypatch.setattr("raddest.x_xerr.shrink_data", far_out_of_range)
        with pytest.raises(ValueError, match=r"none of the 50 shrunken points.*'poisson' guess"):
            flow_params_init(
                x_obs,
                x_err,
                x_min=0,
                x_max=4,
                x_err_min=0,
                x_err_max=0.5,
                guess_method="poisson",
                n_pre=2,
            )


class TestFlowVIFitSeed:
    def test_seed_reaches_the_flow_fit(self, monkeypatch):
        x_obs, x_err = make_data(50)
        seen = {}

        def fake_nf_fit_general(x_obs, x_err, **kwargs):
            seen.update(kwargs)
            return "flow", [], None

        monkeypatch.setattr("raddest.api.flowvi.nf_fit_general", fake_nf_fit_general)
        flow_vi = FlowVI(x_min=0, x_max=4, x_err_min=0, x_err_max=0.5)
        flow_vi.fit(x_obs, x_err, seed=7)
        assert seen["seed"] == 7
        flow_vi.fit(x_obs, x_err)
        assert seen["seed"] is None

    @pytest.mark.slow
    def test_fit_reproducible_under_seed(self):
        # its own generator: make_data's module-level one has been advanced
        # by every earlier test, and on some datasets the poisson guess leaves
        # no shrunken point in range
        rng = np.random.default_rng(11)
        x = rng.uniform(1, 3, size=200)
        x_err = rng.uniform(0.05, 0.15, size=200)
        data = (rng.normal(x, x_err), x_err)

        def fit(seed):
            _flow, params = flow_params_init(
                *data,
                x_min=0,
                x_max=4,
                x_err_min=0,
                x_err_max=0.5,
                guess_method="poisson",
                n_pre=2,
                seed=seed,
            )
            return [np.asarray(leaf) for leaf in jax.tree_util.tree_leaves(params)]

        a = fit(1)
        b = fit(1)
        for arr_a, arr_b in zip(a, b):
            np.testing.assert_array_equal(arr_a, arr_b)
        c = fit(2)
        assert any(not np.array_equal(arr_a, arr_c) for arr_a, arr_c in zip(a, c))


class TestXXErrExtras:
    def test_construct_x_xerr_w_invalid_method(self):
        with pytest.raises(ValueError, match="Invalid integration method"):
            construct_x_xerr_w(jnp.array([1.0, 2.0]), jnp.array([0.1, 0.1]), int_method="bogus")
