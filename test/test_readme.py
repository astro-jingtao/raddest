"""The README's Usage examples run as written.

The python blocks of the Usage section are executed verbatim, in order, in
one namespace that holds the mock data a new user starts from; each block's
result is snapshotted before the next block runs (later blocks reuse names).
"""

from pathlib import Path
import re

import numpy as np
import pytest

README = Path(__file__).resolve().parents[1] / "README.md"


def usage_blocks():
    text = README.read_text()
    usage = text[text.index("## Usage\n") : text.index("### Documentation\n")]
    return re.findall(r"```python\n(.*?)```", usage, flags=re.DOTALL)


@pytest.mark.slow
class TestReadmeUsage:
    def test_the_three_examples_run_as_written(self):
        k, b, sig = 1.3, 0.1, 0.2
        rng = np.random.default_rng(0)
        n = 400
        x = rng.uniform(1.0, 10.0, size=n)
        y = 10 ** (k * np.log10(x) + b + rng.normal(0, sig, size=n))
        x_err = rng.uniform(0.1, 0.3, size=n)
        y_err = rng.uniform(0.1, 0.3, size=n)
        namespace = {
            "x_obs": rng.normal(x, x_err),
            "x_err": x_err,
            "y_obs": rng.normal(y, y_err),
            "y_err": y_err,
        }
        blocks = usage_blocks()
        assert len(blocks) == 3

        # 1. the maximum-likelihood fit
        exec(blocks[0], namespace)
        params, params_std, cov = namespace["params"], namespace["params_std"], namespace["cov"]
        assert params.shape == params_std.shape == (3,)
        assert cov.shape == (3, 3)
        assert np.all(np.isfinite(params_std))
        assert abs(params[0] - k) < 0.15
        assert abs(params[1] - b) < 0.1
        assert 0 < params[2] < 0.4

        # 2. the energy-distance gradient fit with its covariance and bootstrap
        exec(blocks[1], namespace)
        params_hat, sandwich, boot = (
            namespace["params_hat"],
            namespace["sandwich"],
            namespace["boot"],
        )
        assert np.all(np.isfinite(params_hat))
        assert sandwich.cov.shape == (3, 3)
        assert np.all(sandwich.std > 0)
        assert boot.params.shape == (50, 3)
        assert np.all(np.isfinite(boot.params))
        assert boot.mean is not None
        assert np.all(np.isfinite(boot.mean))
        assert np.all(boot.mean_std > 0)

        # 3. the KS grid search with its confidence set
        exec(blocks[2], namespace)
        params_mean, params_std, res_arr, cs = (
            namespace["params_mean"],
            namespace["params_std"],
            namespace["res_arr"],
            namespace["cs"],
        )
        assert params_mean.shape == params_std.shape == (3,)
        assert np.all(np.isfinite(params_std))
        assert res_arr.shape[1] == 5
        assert np.all((res_arr[:, 4] >= 0) & (res_arr[:, 4] <= 1))
        assert abs(params_mean[0] - k) < 0.4
        assert abs(params_mean[1] - b) < 0.3
        assert 0 < params_mean[2] < 0.5
        assert cs.params.shape == (11 * 11 * 6, 3)
        assert np.array_equal(cs.member, cs.p > 0.05)
        assert cs.p.min() >= 1 / 201
        assert not cs.empty
        assert np.all(cs.lower <= cs.upper)
