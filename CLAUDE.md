# raddest

reGression for Astronomical data with Realistic Distributions, Errors and Non-linearity.

## Changelog

- Always maintain `CHANGELOG.md` in sync with the changes being made: every commit that adds, changes, fixes, or removes user-facing behavior (API, CLI, examples, packaging) adds its entry to the `[unreleased]` section in the same commit — never batch changelog updates for later.
- Release flow: versions are cut by tagging (`v<version>` annotated tags), not by version-bump commits alone. A release commit moves the accumulated `[unreleased]` entries into a `## <version> - <date>` section, bumps `version` in `setup.py`, and the tag points at that commit.

## Development

- Environment: conda env `raddest` (`conda run -n raddest ...`); `ruff` and `pytest` live there, not on PATH.
- Test suite: `conda run -n raddest python -m pytest -q` from the repo root (full run ~10 min). Tests select the GPU with `--cuda-device=<id>` (default `0`, comma list allowed) — pick a free one with `nvidia-smi`.
- GPU determinism: flow fits are not bitwise reproducible across processes on a GPU — XLA's compile-time autotuner can pick different kernels in different processes, so a flow fitted in one process differs from the same fit in the next (parameters by about 1–3%, the parity-test inputs by about one numpy noise seed). Two seeded fits in one process are identical, and seeded CPU fits are identical across processes; an unseeded `FlowVI.fit` (the default, `seed=None`) differs from any other fit because its pre-training batches and its flow initialization are fresh. `XLA_FLAGS=--xla_gpu_autotune_level=0` restores cross-process reproducibility of seeded fits at the test suite's scale at no measurable cost (verified on its fixture flows, `n_train=50`); the test suite sets it by default (`test/conftest.py`, via `setdefault`, so an exported `XLA_FLAGS` wins) and fits its fixture flows with `seed=0`. Set the flag yourself when a comparison outside the suite needs identical flows. At the example notebooks' scale (the default training on 10000 points) seeded flow fits still differ across processes with the flag — three processes gave three different flows, and a seed-0 gradient fit on them `k` = 1.254–1.259 — while repeated fits within one process are identical; a notebook's output is self-consistent within its run, and a comparison across processes at that scale is not bitwise.
- GPU toolchain: jax 0.4.30 takes `ptxas` from the pip package `nvidia-cuda-nvcc-cu12` and ignores any other CUDA on `PATH` or in `XLA_FLAGS`. The env pins that package to `12.4.131`, the CUDA version of the system driver (550.54.15); a newer ptxas makes XLA warn that the driver is older than ptxas and disables parallel compilation. After a jax reinstall, re-pin with `pip install nvidia-cuda-nvcc-cu12==12.4.131`.
- Notebooks: `*.ipynb` are filtered by nbstripout on `git add` (keep code + outputs, strip metadata/execution counts). One-time setup after cloning: `nbstripout --install` and `git config filter.nbstripout.clean "$(which python) -m nbstripout --keep-output"`.
