# raddest 

The JAX-based Python implementation of the raddest (Regression for Astronomical Data with realistic Distributions, Errors and non-lineariTy) algorithm.

## Installation

`raddest` needs Python 3.9 or newer (`python<3.9` is not supported, `optax` requires it). Create an environment, install JAX (0.4.27 or newer) for your hardware following [its instructions](https://jax.readthedocs.io/en/latest/installation.html) (the GPU version is recommended), then install `raddest`:

```bash
conda create -n raddest python=3.9 ipykernel
conda activate raddest
pip install git+https://github.com/astro-jingtao/raddest.git
```

The two-sample KS test needs [ndtest](https://github.com/astro-jingtao/ndtest?tab=readme-ov-file#installation), which is not on PyPI (a [gitee mirror](https://gitee.com/the-wind-is-still-like-snow/ndtest#installation) exists for users who have trouble with GitHub). `matplotlib` is installed with `raddest`; `ipykernel` is for the example notebooks. If you find an issue with a Python version above 3.9, please report it in an issue.

## Usage

Every regressor needs two flows, one per variable, each a `FlowVI` fitted to that variable's values and errors; a log-linear fit `y = 10^(k log10 x + b + sig eps)` with errors on both axes is then three calls:

```python
from raddest.api.flowvi import FlowVI
from raddest.api.fitter import LogLinearML
from raddest.transfer import NegLogPlus

xflow = FlowVI(
    x_min=0, x_max=x_obs.max(), x_err_min=0, x_err_max=x_err.max() * 1.2, transfer=NegLogPlus()
)
xflow.fit(x_obs, x_err, seed=0)
yflow = FlowVI(
    x_min=0, x_max=y_obs.max(), x_err_min=0, x_err_max=y_err.max() * 1.2, transfer=NegLogPlus()
)
yflow.fit(y_obs, y_err, seed=0)

regressor = LogLinearML(xflow, yflow, seed=0)
params, params_std, cov = regressor.fit(x_obs, x_err, y_obs, y_err, params_0=[1.0, 0.0, 0.1])
```

`x_obs`, `x_err`, `y_obs`, `y_err` are the observed values and their errors (arrays of equal length); `params` is `(k, b, sig)`. `FlowVI.fit` checks the data first and warns when the flow cannot describe them ([docs/usage.md](docs/usage.md)). The energy-distance gradient fitter estimates the same model without a likelihood, from `(x_obs, y_obs)` alone; its uncertainty is one more call each:

```python
import numpy as np
from raddest.api.fitter import LogLinearEnergyGrad

regressor = LogLinearEnergyGrad(xflow, yflow, seed=0)
params_hat, loss_history = regressor.fit(x_obs, y_obs, np.array([1.0, 0.0, 0.1]), N=1000)
sandwich = regressor.covariance(x_obs, y_obs, last_fit=True)  # the covariance matrix
boot = regressor.bootstrap(x_obs, y_obs, last_fit=True, B=50)  # replicates and interval
```

The KS grid search zooms a grid of synthetic samples weighted by the p-value of a two-sample KS test against the data, and inverts that test for a joint confidence set:

```python
from raddest.api.fitter import LogLinearKS

regressor = LogLinearKS(xflow, yflow, seed=0)
params_mean, params_std, res_arr = regressor.fit(
    x_obs,
    y_obs,
    params_list=[np.linspace(0.5, 1.5, 7), np.linspace(-0.1, 0.3, 7), np.linspace(0.1, 0.3, 5)],
)  # the p-weighted mean and width of the final grid (the width is not an interval), and every (k, b, sig, D, p)
params_list = [
    np.linspace(params_mean[0] - 0.5, params_mean[0] + 0.5, 11),
    np.linspace(params_mean[1] - 0.4, params_mean[1] + 0.4, 11),
    np.linspace(params_mean[2] - 0.1, params_mean[2] + 0.1, 6),
]
cs = regressor.confidence_set(
    x_obs, y_obs, params_list, permutations=200
)  # the exact 95% set {theta : p(theta) > 0.05}; cs.lower / cs.upper project it on the axes
```

`example/` has a notebook for every method (`fit_loglinear.ipynb` and `fit_loglinear_energy.ipynb` run the three above; they need `corner`, `pip install corner`).

### Documentation

- [docs/usage.md](docs/usage.md) — start here: the flows every method shares, the likelihood fit, and the map of the three families.
- [docs/energy_usage.md](docs/energy_usage.md) — the energy-distance methods: the p-value-weighted grid search, the gradient fit, their uncertainties and their goodness-of-fit test.
- [docs/ks_usage.md](docs/ks_usage.md) — the KS grid: the zoom-in, the two backends, `ks_test`, and what the KS statistic sees.
- [docs/test_inversion.md](docs/test_inversion.md) — the confidence sets both grid families obtain by inverting their test, and how to read them.
- [docs/regressors.md](docs/regressors.md) — the regressor classes and how fit strategy and model family compose.
- [docs/energy_theory.md](docs/energy_theory.md) — the derivations behind the energy machinery, each with its measured validity.

## Development

- Tests: `pytest -q` from the repo root; select the GPU with `--cuda-device=<id>` (default `0`) when device 0 is busy.
- Notebooks: `*.ipynb` are normalized on `git add` by [nbstripout](https://github.com/kynan/nbstripout) — code and outputs are kept, metadata and execution counts are stripped. One-time setup after cloning:

```bash
pip install nbstripout
nbstripout --install
git config filter.nbstripout.clean "$(python -c 'import sys; print(sys.executable)') -m nbstripout --keep-output"
```

## Claude skill

The package ships a Claude Agent Skill (`raddest-regression`) that guides an agent through choosing and running the fitting methods. After installing `raddest`, print the installed skills root and the deployment guide with:

```bash
python -m raddest.skills
```

See the printed `SKILL-DEPLOY.md` for how to link the skill into Claude Code.

## Citation

If you use `raddest` in your research, please cite the following paper:

```
@ARTICLE{2024arXiv241108747J,
       author = {{Jing}, Tao and {Li}, Cheng},
        title = "{Regression for Astronomical Data with Realistic Distributions, Errors and Non-linearity}",
      journal = {arXiv e-prints},
     keywords = {Astrophysics - Instrumentation and Methods for Astrophysics, Astrophysics - Astrophysics of Galaxies},
         year = 2024,
        month = nov,
          eid = {arXiv:2411.08747},
        pages = {arXiv:2411.08747},
          doi = {10.48550/arXiv.2411.08747},
archivePrefix = {arXiv},
       eprint = {2411.08747},
 primaryClass = {astro-ph.IM},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2024arXiv241108747J},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```

## Acknowledge

The implementation of multivariate Gauss Hermite quadrature is taken from https://github.com/arjungecon/QmUaArNkTet/blob/main/Final%20Assignment/PyCode/Code/ExpectationMultivariateNormal.py.

The energy-distance fitting methods (`raddest.reg.energy` and the `*Energy*` regressors) use the two-sample energy test as implemented in [pted](https://github.com/ConnorStoneAstro/pted) 1.4.1 (`pted.pted`, including its chunked mode `pted_chunk_numpy`) as their reference implementation.

Tao Jing thanks Ce Sui, Kai Wang, Kangning Diao, Yangyao Chen, and Zechang Sun for various fruitful discussions about this project.

Tao Jing thanks Ce Sui, Junkai Zhang, and Qinglin Ma for early test of this package.
