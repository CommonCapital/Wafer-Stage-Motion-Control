# Contributing

Thanks for your interest. Bug reports, control or modelling corrections, new
validation cases, new plants, controllers or trajectories and documentation fixes are
all welcome.

## Development setup

You need Python ≥ 3.11. Everything is pure Python (NumPy/SciPy, python-control for
cross-checks). The lithography digital twin is optional.

```bash
git clone https://github.com/CommonCapital/Wafer-Stage-Motion-Control.git
cd Wafer-Stage-Motion-Control
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev,twin]"         # twin pulls the Computational Lithography Simulator from GitHub
```

## Before you open a pull request

```bash
ruff check . && ruff format --check .        # lint and formatting
pytest                                        # models, controllers, simulation, CLI, AppTest
waferstage validate                           # 19 analytic / python-control checks
playwright install chromium && pytest -m e2e  # browser end-to-end tests
```

## Ground rules

- **Physics first.** Every new plant, controller or trajectory needs a test against
  an analytic result, an exact identity or an independent method (python-control,
  `solve_ivp`), not only a regression snapshot.
- **Linear models match the code.** A controller's `linear_ss()` must reproduce its
  time-domain `compute()` exactly; margins and closed-loop poles depend on it.
- **Design on the nominal model.** Controllers never see the true plant; robustness is
  measured by running them on perturbed plants.
- **Honest numbers.** Report worst cases and failures (instability, saturation,
  missed targets) as well as medians; compare controllers on the same trials.
- **Units.** SI inside the library (metres, newtons, seconds); nanometres only in
  displays.
- **Reproducibility.** Experiments write their configuration, versions and git commit
  (see `waferstage.io.run_metadata`); random draws are seeded.
- Keep pull requests focused, and add a line to `CHANGELOG.md` under "Unreleased".

## Reporting bugs

[Open an issue](https://github.com/CommonCapital/Wafer-Stage-Motion-Control/issues/new/choose) with the config or code that reproduces the
problem, what you expected (ideally with a formula or reference), and what you got.

By contributing you agree that your contributions are licensed under the MIT License
and that you will follow the [Code of Conduct](CODE_OF_CONDUCT.md).
