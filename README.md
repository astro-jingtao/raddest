# raddest 

The JAX-based Python implementation of the raddest (Regression for Astronomical Data with realistic Distributions, Errors and non-lineariTy) algorithm.

## Installation

It is recommended to use a Python virtual environment to install and run `raddest`. First, create a virtual environment:

```bash
conda create -n raddest python=3.9 matplotlib ipykernel
conda activate raddest
```

The `python==3.9` is the development version of `raddest`, and the `python>3.9` should also work. If you find any issues with higher versions, please let me know by raising an issue.

The `python<3.9` is not supported due to the requirement of `optax`.

`matplotlib` and `ipykernel` are used for running the jupyter notebook example.

Install the `JAX` package following the instructions on the [official website](https://jax.readthedocs.io/en/latest/installation.html). Choose CPU or GPU version based on your hardware, the GPU version is recommended (if your machine supports it) for faster computation.

Then, install `raddest` using pip:

```bash
pip install git+https://github.com/astro-jingtao/raddest.git
```

Another package `ndtest` is required for using the `raddest` package. Install it following the instructions in [astro-jingtao/ndtest](https://github.com/astro-jingtao/ndtest?tab=readme-ov-file#installation) (or [its gitee mirror](https://gitee.com/the-wind-is-still-like-snow/ndtest#installation) for the user have trouble with using github).


Now. `raddest` should be ready to use.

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

`x_obs`, `x_err`, `y_obs`, `y_err` are the observed values and their errors (arrays of equal length); `params` is `(k, b, sig)`. `FlowVI.fit` checks the data first — finite values, positive errors, and errors no larger than the scatter of the values they should explain — and warns when the flow cannot describe them ([docs/usage.md](docs/usage.md)). The energy-distance gradient fitter estimates the same model without a likelihood — only `(x_obs, y_obs)` — and its uncertainty is one more call each:

```python
import numpy as np
from raddest.api.fitter import LogLinearEnergyGrad

regressor = LogLinearEnergyGrad(xflow, yflow, seed=0)
params_hat, loss_history = regressor.fit(x_obs, y_obs, np.array([1.0, 0.0, 0.1]), N=1000)
sandwich = regressor.covariance(
    x_obs, y_obs, last_fit=True
)  # the covariance, in a data and a simulation part
boot = regressor.bootstrap(
    x_obs, y_obs, last_fit=True, B=50
)  # the replicates, the normal interval, boot.mean and boot.mean_std
```

The KS grid search estimates it by zooming a grid of synthetic samples weighted by the p-value of a two-sample KS test against the data, and inverts that test for a joint confidence set:

```python
from raddest.api.fitter import LogLinearKS

regressor = LogLinearKS(xflow, yflow, seed=0)
params_mean, params_std, res_arr = regressor.fit(
    x_obs,
    y_obs,
    params_list=[np.linspace(0.5, 1.5, 7), np.linspace(-0.1, 0.3, 7), np.linspace(0.1, 0.3, 5)],
)  # the p-weighted mean of the final grid, its p-weighted width (not a confidence interval), and every point's (k, b, sig, D, p)
params_list = [
    np.linspace(params_mean[0] - 0.5, params_mean[0] + 0.5, 11),
    np.linspace(params_mean[1] - 0.4, params_mean[1] + 0.4, 11),
    np.linspace(params_mean[2] - 0.1, params_mean[2] + 0.1, 6),
]
cs = regressor.confidence_set(
    x_obs, y_obs, params_list, permutations=200
)  # the exact 95% set {theta : p(theta) > 0.05}; cs.lower / cs.upper are its axis projections, cs.censored the axes where the grid was too narrow
```

`example/` has a notebook for every method; `fit_loglinear.ipynb` and `fit_loglinear_energy.ipynb` run the three above end to end (they need `corner`, `pip install corner`).

### Documentation

- [docs/usage.md](docs/usage.md) — start here: the flows every method shares (ranges, the data precheck, goodness of fit of a flow, the training knobs), the likelihood fit with its covariance and posteriors, and the map of the three families.
- [docs/ks_usage.md](docs/ks_usage.md) — the KS grid: the zoom-in and its early stop, the numpy and jax backends and why the jax one is fast, the QMC noise option, `ks_test`, and what the KS statistic does and does not see.
- [docs/energy_usage.md](docs/energy_usage.md) — the energy-distance machinery in use: the p-value-weighted grid search with its two backends, the gradient fit's seed, variance and design, the three uncertainty methods, the goodness-of-fit test and the closed-form null.
- [docs/regressors.md](docs/regressors.md) — the regressor classes and how the fit-strategy and model-family axes compose.
- [docs/test_inversion.md](docs/test_inversion.md) — the confidence sets both grid families produce by inverting their two-sample test: the principle, the energy and KS implementations and their backends, what the set does and does not mean, the power of the two statistics against the three parameter shifts, and the width against `N`.
- [docs/energy_theory.md](docs/energy_theory.md) — the derivations behind the energy machinery: the generator, the energy distance with its permutation test and null, the sandwich covariance and the bootstrap, each with its measured validity.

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
