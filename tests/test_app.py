"""Headless Streamlit tests: every page renders without an exception."""
import os

import pytest
from streamlit.testing.v1 import AppTest

TIMEOUT = 420
APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "app.py")


def _run(page: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, at.exception
    if page != at.sidebar.radio[0].value:
        at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception
    return at


def test_overview_renders():
    at = _run("Overview")
    assert any("Twin Builder" in m.value for m in at.markdown)


def test_describe_renders_and_parses_the_default_description():
    at = _run("Describe the line")
    assert at.text_area[0].value
    assert at.dataframe, "the parsed spec table should be shown"


def test_describe_reports_a_parse_error():
    at = _run("Describe the line")
    at.text_area[0].set_value("!!! ???").run()
    assert not at.exception
    assert at.error, "an unparseable description should surface an error"


def test_describe_shows_the_still_unknown_parameters():
    at = _run("Describe the line")
    assert any("cannot be simulated yet" in m.value for m in at.markdown)


def test_event_log_page_renders():
    at = _run("The event log")
    assert at.dataframe
    assert any("events recorded" in m.value for m in at.markdown)


def test_event_log_responds_to_a_shorter_recording():
    at = _run("The event log")
    at.select_slider[0].set_value(2).run()
    assert not at.exception, at.exception


def test_discover_page_shows_fitted_parameters():
    at = _run("Discover and calibrate")
    assert len(at.dataframe) >= 3
    assert any("fitted from the same log" in m.value for m in at.markdown)


def test_verify_page_accepts_the_calibrated_twin():
    at = _run("Verify")
    assert any("ACCEPTED" in m.value for m in at.markdown)


def test_verify_page_rejects_text_parameters():
    at = _run("Verify")
    at.radio[0].set_value("parameters taken from the description instead").run()
    assert not at.exception, at.exception
    assert any("REJECTED" in m.value for m in at.markdown)


def test_verify_page_rejects_an_injected_error():
    at = _run("Verify")
    at.radio[0].set_value(
        "the calibrated twin with one injected proposer error").run()
    assert not at.exception, at.exception
    at.selectbox[0].set_value("mtbf_mttr_swapped").run()
    assert not at.exception, at.exception
    assert any("REJECTED" in m.value for m in at.markdown)


def test_method_page_states_the_limitations():
    at = _run("Method and sources")
    text = " ".join(m.value for m in at.markdown)
    assert "No live language model was ever called" in text
    assert "illustrative" in text


def test_every_page_renders_without_exception():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    for page in at.sidebar.radio[0].options:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"{page}: {at.exception}"
