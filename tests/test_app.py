"""Front-end tests with Streamlit's AppTest (runs the script headlessly)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture
def at():
    a = AppTest.from_file(APP, default_timeout=180)
    a.run()
    assert not a.exception
    return a


SIGNATURE = {  # a column that identifies each table
    "step_table": (
        "saturated",
        lambda df: not any(c.startswith("RMS improvement") for c in df.columns),
    ),
    "trk_table": ("saturated", lambda df: any(c.startswith("RMS improvement") for c in df.columns)),
    "margin_table": ("closed loop stable", None),
    "mc_table": ("stable_fraction", None),
    "val_table": ("status", None),
}


def _table(at, key):
    col, pred = SIGNATURE[key]
    for d in at.dataframe:
        df = d.value
        if col in df.columns and (pred is None or pred(df)):
            return df
    raise AssertionError(f"table {key} not found")


def test_default_page_runs(at):
    assert not at.error
    assert len(at.tabs) == 8
    step = _table(at, "step_table")
    assert list(step["controller"]) == ["PD", "PID", "LQI"]
    assert (step["saturated"] == "yes").all()  # Kp * 1 mm > 50 N
    assert float(step.loc[step.controller == "PD", "overshoot [%]"].iloc[0]) < 5


def test_feedforward_meets_improvement_target(at):
    trk = _table(at, "trk_table")
    col = [c for c in trk.columns if c.startswith("RMS improvement")][0]
    ff = float(trk.loc[trk.controller == "PD+FF", col].iloc[0])
    assert ff > 99.0
    assert any("target ≥ 30 % met" in str(m.delta) for m in at.metric)


def test_flexible_plant_needs_notch(at):
    at.radio(key="plant").set_value("two_mass").run()
    assert at.checkbox(key="notch").value  # the notch is on by default for the flexible stage
    m = _table(at, "margin_table")
    assert (m["closed loop stable"] == "yes").all()
    at.checkbox(key="notch").uncheck().run()
    m = _table(at, "margin_table")
    assert m.loc[m.controller == "PD", "closed loop stable"].iloc[0] == "NO"
    assert any("unstable" in w.value for w in at.warning)


def test_small_step_without_saturation(at):
    at.slider(key="step_L").set_value(0.05).run()
    step = _table(at, "step_table")
    assert (step["saturated"] == "no").all()


def test_monte_carlo_button(at):
    at.slider(key="mc_n").set_value(5).run()
    at.button(key="mc_run").click().run()
    agg = _table(at, "mc_table")
    assert len(agg) == 3 and (agg["stable_fraction"] == 1.0).all()


def test_two_axis_decoupling(at):
    def peak_y():
        return next(m.value for m in at.metric if m.label == "peak error y")

    with_dec = peak_y()
    at.checkbox(key="ax_dec").uncheck().run()
    assert "µm" in peak_y() and "µm" not in with_dec


def test_twin_and_validation(at):
    at.button(key="tw_run").click().run()
    labels = [m.label for m in at.metric]
    assert "MSD x (blur)" in labels
    at.button(key="val_run").click().run()
    v = _table(at, "val_table")
    assert (v["status"] == "PASS").all()
