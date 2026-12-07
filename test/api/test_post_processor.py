# pylint:disable=wrong-import-position


import jax.numpy as jnp
import numpy as np
import pytest

from raddest.api.flowvi import FlowVI
from raddest.api.post_processor import get_shift, post_shift
from raddest.transfer import NegLogPlus

avoid_heavy = False


@pytest.mark.slow
@pytest.mark.skipif(avoid_heavy, reason="avoid heavy tests")
class TestPostShift:
    def test_post_shift(self):

        rng = np.random.default_rng(0)
        x = rng.uniform(1, 3, size=10000)
        x_err = rng.uniform(0.1, 0.5, size=10000) + x * 0.6
        x_obs = rng.normal(x, x_err)

        x_err = jnp.asarray(x_err)
        x_obs = jnp.asarray(x_obs)
        x_obs_shift = x_obs + 0.5

        flow_vi = FlowVI(
            x_min=0,
            x_max=x_obs.max(),
            x_err_min=0,
            x_err_max=x_err.max() * 1.2,
            transfer=NegLogPlus(),
            transfer_params=[np.median(x_obs), np.median(x_err)],
        )

        # the errors reach 0.6 x + 0.5 against x >= 1, so about a tenth of
        # the values fall below the declared x_min = 0: the fit's precheck
        # reports exactly those points and the fit goes on
        with pytest.warns(UserWarning, match="x_obs points outside the declared range") as record:
            flow_vi.fit(
                x_obs,
                x_err,
                n_pre=100,
                n_train=1000,
                n_node=21,
                verbose=False,
                x_min=0,
                x_max=x_obs.max(),
                x_err_min=0,
                x_err_max=x_err.max() * 1.2,
                check_per_step=10,
                early_stop=True,
                max_stuck=5,
                stuck_frac=0.01,
                seed=0,
            )
        n_below = int(np.sum(np.asarray(x_obs) < 0))
        assert f"[warning] out_of_range: {n_below} x_obs points outside" in str(record[0].message)

        _, p_old = flow_vi.ks_test(x_obs_shift, x_err, N=10000)

        flow_vi_new = post_shift(x_obs_shift, x_err, flow_vi, shift_method="median")

        _, p_new = flow_vi_new.ks_test(x_obs_shift, x_err, N=10000)

        assert p_new > p_old

        assert jnp.isclose(
            flow_vi_new.log_likelihood(1, 1),
            flow_vi.log_likelihood(1 + flow_vi_new.transfer_params[0], 1),
        )


class TestGetShift:
    DATA = (np.array([1.0, 2.0, 2.0, 3.0, 10.0]), np.array([2.0, 3.0, 3.0, 4.0, 11.0]))

    def test_median_and_mean(self):
        x_obs, x_gen = self.DATA
        assert get_shift(x_obs, x_gen, "median") == pytest.approx(1.0)
        assert get_shift(x_obs, x_gen, "mean") == pytest.approx(
            float(np.mean(x_gen) - np.mean(x_obs))
        )

    def test_unknown_method_raises(self):
        x_obs, x_gen = self.DATA
        with pytest.raises(ValueError, match="Unknown shift method"):
            get_shift(x_obs, x_gen, "nope")

    def test_histogram(self):
        x_obs, x_gen = self.DATA
        shift = get_shift(x_obs, x_gen, "histogram")
        assert np.isfinite(shift)
