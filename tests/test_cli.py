"""CLI, configuration files, provenance and outputs."""

import json
from pathlib import Path

import pytest

from waferstage.cli import main
from waferstage.io import load_config, load_h5, run_metadata

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs").glob("*.yaml"))

SMALL = """
name: tiny
plant: {type: rigid, m: 5, b: 20}
controller: {name: PD+FF, f_n: 20, zeta: 0.8}
reference: {type: quintic, L: 1e-3, T: 0.04}
sim: {Ts: 1e-4, t_end: 0.06, u_max: 50}
compare: {controllers: [PD, PD+FF], baseline: PD}
montecarlo: {n: 3, seed: 1, controllers: [PD, PD+FF], sweeps: {delay: [0, 2]}}
twin: {controllers: [PD+FF], v_scan: [0.2], jitter_nm: [0, 10]}
"""


@pytest.fixture
def cfg_file(tmp_path):
    p = tmp_path / "tiny.yaml"
    p.write_text(SMALL)
    return p


@pytest.mark.parametrize("path", CONFIGS, ids=[p.stem for p in CONFIGS])
def test_shipped_configs_parse(path):
    from waferstage.model import nominal_and_true
    from waferstage.runner import references

    cfg = load_config(path)
    assert isinstance(cfg["name"], str)
    if "plant" in cfg:
        P, _ = nominal_and_true(cfg)
        references(cfg, P)
    sim = cfg.get("sim", {})
    for k in ("Ts", "t_end", "u_max"):
        if k in sim:
            assert isinstance(sim[k], float)


def test_numbers_in_exponent_notation_are_floats(cfg_file):
    assert load_config(cfg_file)["reference"]["L"] == 1e-3


def test_simulate(tmp_path, cfg_file, capsys):
    assert main(["simulate", "--config", str(cfg_file), "--out", str(tmp_path / "s")]) == 0
    out = capsys.readouterr().out
    assert "rms_error_move" in out
    d = load_h5(tmp_path / "s" / "trace.h5")
    assert d["y"].shape == (601, 1)
    s = json.loads((tmp_path / "s" / "summary.json").read_text())
    assert s["metrics"]["controller"] == "PD+FF"
    assert s["metadata"]["config"]["name"] == "tiny"
    assert (tmp_path / "s" / "response.png").stat().st_size > 10_000


def test_compare(tmp_path, cfg_file, capsys):
    assert main(["compare", "--config", str(cfg_file), "--out", str(tmp_path / "c")]) == 0
    assert "baseline: PD" in capsys.readouterr().out
    rows = (tmp_path / "c" / "comparison.csv").read_text().splitlines()
    assert len(rows) == 3
    for f in ("comparison.png", "loops.png"):
        assert (tmp_path / "c" / f).exists()


def test_montecarlo(tmp_path, cfg_file):
    assert (
        main(
            ["montecarlo", "--config", str(cfg_file), "--out", str(tmp_path / "m"), "--trials", "2"]
        )
        == 0
    )
    trials = (tmp_path / "m" / "trials.csv").read_text().splitlines()
    assert len(trials) == 1 + 2 * 2
    assert (tmp_path / "m" / "sweeps.csv").exists()
    assert (tmp_path / "m" / "montecarlo.png").exists()


def test_twin(tmp_path, cfg_file):
    assert (
        main(["twin", "--config", str(cfg_file), "--out", str(tmp_path / "t"), "--no-plots"]) == 0
    )
    assert (tmp_path / "t" / "scan.csv").exists()


def test_validate_and_info(capsys):
    assert main(["validate"]) == 0
    assert "checks passed" in capsys.readouterr().out
    assert main(["info"]) == 0
    assert "numpy" in capsys.readouterr().out


def test_metadata():
    md = run_metadata({"a": 1}, seed=3)
    assert md["seed"] == 3 and md["config"] == {"a": 1}
    assert "control" in md["versions"]


def test_bad_inputs():
    from waferstage.model import make_controller, make_plant, make_reference

    with pytest.raises(ValueError):
        make_controller("PIDD", None)
    with pytest.raises(ValueError):
        make_plant({"type": "tri_mass"})
    with pytest.raises(ValueError):
        make_reference({"type": "spiral"})
