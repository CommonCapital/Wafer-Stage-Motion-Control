PY ?= python

.PHONY: install build test e2e lint format validate demo app results studies montecarlo figures notebook

install:      ## editable install with dev tools and the lithography twin
	$(PY) -m pip install -e ".[dev,twin]"

build:        ## wheel + sdist into dist/
	$(PY) -m pip wheel --no-deps -w dist .

lint:         ## ruff lint + format check
	ruff check . && ruff format --check .

format:
	ruff format . && ruff check . --fix

test:         ## models, controllers, simulation, robustness, CLI and Streamlit (AppTest)
	$(PY) -m pytest -q

e2e:          ## browser end-to-end tests (needs: playwright install chromium)
	$(PY) -m pytest -m e2e -q

validate:     ## 19-check validation suite
	$(PY) -m waferstage validate

demo:         ## manual benchmark: 1 mm step, PD / PID / LQI -> results/benchmark_step/
	$(PY) -m waferstage compare --config configs/benchmark_step.yaml

app:          ## interactive front end
	streamlit run app/streamlit_app.py

studies:      ## every README table (~10 s)
	$(PY) experiments/run_studies.py

montecarlo:   ## 100-trial Monte Carlo, rigid and flexible (~35 s)
	$(PY) -m waferstage montecarlo --config configs/montecarlo.yaml
	$(PY) -m waferstage montecarlo --config configs/montecarlo_flexible.yaml

results: studies montecarlo  ## all configs + studies (~1 min)
	$(PY) -m waferstage compare --config configs/benchmark_step.yaml
	$(PY) -m waferstage compare --config configs/tracking.yaml
	$(PY) -m waferstage compare --config configs/flexible.yaml
	$(PY) -m waferstage compare --config configs/two_axis.yaml
	$(PY) -m waferstage twin --config configs/twin.yaml

figures:      ## README figures -> docs/images/
	$(PY) docs/make_figures.py

notebook:     ## execute the walkthrough notebook in place
	jupyter nbconvert --to notebook --execute --inplace notebooks/stage_walkthrough.ipynb
