"""The experiment harness: helpers, and that the pipeline runs end to end.

The full studies take minutes, so they are not run here; what is tested is that
each stage composes and that the written results are well formed.
"""
import csv
import os

import pytest

import experiments as X
from spec import reference_line


def test_write_refuses_an_empty_table(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "RESULTS_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="empty"):
        X._write("nothing.csv", [])


def test_write_unions_the_keys_of_every_row(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "RESULTS_DIR", str(tmp_path))
    path = X._write("rows.csv", [{"a": 1}, {"b": 2}])
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["a"] == "1" and rows[0]["b"] == ""
    assert rows[1]["b"] == "2"


def test_fmt_blanks_missing_and_nan_values():
    assert X._fmt(None) == ""
    assert X._fmt(float("nan")) == ""
    assert X._fmt(1.23456, 2) == 1.23
    assert X._fmt("text") == "text"


def test_kpi_errors_are_signed_relative_differences():
    out = X.kpi_errors({"throughput_per_hr": 11.0, "avg_wip": 5.0,
                        "avg_flow_time_min": 20.0},
                       {"throughput_per_hr": 10.0, "avg_wip": 5.0,
                        "avg_flow_time_min": 25.0})
    assert out["throughput_per_hr_err_pct"] == pytest.approx(10.0)
    assert out["avg_wip_err_pct"] == pytest.approx(0.0)
    assert out["avg_flow_time_min_err_pct"] == pytest.approx(-20.0)


def test_make_log_covers_warmup_plus_the_requested_days():
    log = X.make_log(reference_line(), 2, seed=11)
    assert log.horizon == pytest.approx(X.WARMUP + 2 * 1440.0, rel=0.01)


def test_build_twin_produces_a_complete_spec():
    log = X.make_log(reference_line(), 20, seed=11)
    structure, fitted, reports = X.build_twin(log)
    assert not structure.is_complete()
    assert fitted.is_complete()
    assert len(reports) == len(reference_line().stations)


def test_fill_guess_uses_the_text_where_it_has_a_number():
    from parser import parse
    parsed = parse(X.DESCRIPTION)
    filled = X._fill_guess(parsed.spec, parsed.text_parameters)
    assert filled.is_complete()
    cutting = next(s for s in filled.stations if s.name == "Cutting")
    assert cutting.mean_time == parsed.text_parameters["Cutting"]["mean_time"]
    assert cutting.cv == X.GUESS["cv"]
    inspection = next(s for s in filled.stations if s.name == "Inspection")
    assert inspection.mtbf is None      # reliable stations get no invented MTBF


def test_the_description_parses_to_the_reference_topology():
    from discover import compare_structure
    from parser import parse
    parsed = parse(X.DESCRIPTION)
    diff = compare_structure(reference_line(), parsed.spec, include_buffers=False)
    assert diff["exact"], diff["differences"]


@pytest.mark.parametrize("name", [
    "e0_invariants.csv", "e1_recovery.csv", "e2_overall.csv", "e2_by_class.csv",
    "e3_provenance.csv", "e4_identifiability.csv"])
def test_published_results_are_present_and_parse(name):
    path = os.path.join("results", name)
    if not os.path.exists(path):
        pytest.skip("results not generated; run experiments.py")
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows and all(rows[0].keys())


def test_the_published_clean_twin_passed_the_checker():
    """Guards the headline: a catch rate only means something if the correct
    twin raises nothing."""
    path = os.path.join("results", "e2_overall.csv")
    if not os.path.exists(path):
        pytest.skip("results not generated; run experiments.py")
    with open(path, newline="", encoding="utf-8") as fh:
        row = next(csv.DictReader(fh))
    assert int(row["clean_twin_errors"]) == 0
    assert int(row["clean_twin_warnings"]) == 0
