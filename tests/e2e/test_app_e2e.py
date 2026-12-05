"""Browser end-to-end tests of the Streamlit front end (Playwright).

These start the real app server, open it in a browser and use it the way a person
would: read the page, pick a preset, press buttons, switch tabs.

Run:  pytest -m e2e                            (Chromium from `playwright install`)
      pytest -m e2e --browser-channel chrome   (a local Google Chrome)
Set SAVE_SCREENSHOTS=docs/images to refresh the README screenshots.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("playwright")
from playwright.sync_api import Page, expect  # noqa: E402

pytestmark = pytest.mark.e2e
ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = Path(__file__).parent / "artifacts"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def app_url():
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(ROOT / "app" / "streamlit_app.py"),
            "--server.headless",
            "true",
            "--server.port",
            str(port),
            "--server.address",
            "127.0.0.1",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            urllib.request.urlopen(url + "/_stcore/health", timeout=1)
            break
        except OSError:
            time.sleep(0.5)
    else:
        proc.kill()
        raise RuntimeError("Streamlit server did not start")
    yield url
    proc.terminate()
    proc.wait(timeout=10)


def _shot(page: Page, name: str) -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(ARTIFACTS / f"{name}.png"), full_page=True)
    target = os.environ.get("SAVE_SCREENSHOTS")
    if target:
        (ROOT / target).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(ROOT / target / f"app_{name}.png"), full_page=False)


def _wait_idle(page: Page) -> None:
    """Wait until Streamlit has finished rerunning the script."""
    page.wait_for_timeout(300)
    expect(page.get_by_test_id("stStatusWidget")).to_have_count(0, timeout=120_000)


def _select(page: Page, label: str, option: str) -> None:
    box = page.get_by_role("combobox", name=label)
    box.scroll_into_view_if_needed()
    box.click()
    page.keyboard.type(option)
    page.get_by_role("option", name=option, exact=True).click()
    _wait_idle(page)


def _tab(page: Page, name: str) -> None:
    page.get_by_role("tab", name=name).click()
    _wait_idle(page)


@pytest.fixture
def app(page: Page, app_url: str) -> Page:
    page.set_viewport_size({"width": 1500, "height": 950})
    page.goto(app_url)
    expect(page.get_by_role("heading", name="Wafer-stage motion control")).to_be_visible(
        timeout=60_000
    )
    _wait_idle(page)
    return page


def test_step_benchmark_saturates(app: Page):
    expect(app.get_by_text("The manual's benchmark", exact=False)).to_be_visible()
    expect(app.get_by_text("against a ±50 N limit", exact=False)).to_be_visible(timeout=60_000)
    expect(app.locator("[data-testid='stImage'], img").first).to_be_visible()
    _shot(app, "step")


def test_feedforward_target_met(app: Page):
    _tab(app, "Tracking & feedforward")
    expect(app.get_by_text("target ≥ 30 % met", exact=False)).to_be_visible(timeout=60_000)
    _shot(app, "tracking")


def test_flexible_stage_and_notch(app: Page):
    app.get_by_text("flexible (two-mass)").click()
    _wait_idle(app)
    _tab(app, "Flexible mode & loop shape")
    expect(app.get_by_text("Resonance 177.9 Hz", exact=False)).to_be_visible(timeout=60_000)
    _shot(app, "flexible")
    app.get_by_text("notch at the resonance (PID loops)").click()
    _wait_idle(app)
    expect(app.get_by_text("the non-collocated loop is unstable", exact=False)).to_be_visible(
        timeout=60_000
    )


def test_monte_carlo(app: Page):
    _tab(app, "Robustness")
    app.get_by_role("button", name="Run Monte Carlo").click()
    _wait_idle(app)
    expect(app.get_by_text("pass = stable, overshoot < 5 %", exact=False)).to_be_visible(
        timeout=120_000
    )
    _shot(app, "montecarlo")


def test_two_axis_tab(app: Page):
    _tab(app, "Two axes")
    expect(app.get_by_text("peak error y")).to_be_visible(timeout=60_000)
    _shot(app, "two_axis")


def test_litho_twin(app: Page):
    _tab(app, "Litho twin")
    app.get_by_role("button", name="Expose").click()
    _wait_idle(app)
    expect(app.get_by_text("MSD x (blur)")).to_be_visible(timeout=120_000)
    _shot(app, "twin")


def test_validation_and_theory(app: Page):
    _tab(app, "Validation")
    app.get_by_role("button", name="Run the validation suite").click()
    _wait_idle(app)
    expect(app.get_by_text("checks passed")).to_be_visible(timeout=120_000)
    expect(app.get_by_text("FAIL", exact=True)).to_have_count(0)
    _shot(app, "validation")
    _tab(app, "Theory")
    expect(app.locator(".katex").first).to_be_visible()
    _shot(app, "theory")
