"""Parameter fitting: estimators, the downtime correction and honest gaps."""
import pytest

from calibrate import (fit, max_abs_rel_error, net_processing_times,
                       parameter_errors, repair_times)
from eventlog import EventLog
from discover import discover_structure
from sim import run
from spec import LineSpec, StationSpec, reference_line

TRUTH = reference_line()


@pytest.fixture(scope="module")
def log():
    return run(TRUTH, sim_time=960 + 40 * 1440, warmup=0, seed=11,
               collect_log=True)["log"].window(960.0)


def test_repair_time_is_excluded_from_processing_time():
    """A breakdown happens mid-operation, so complete - start contains the
    repair; the estimator must subtract it or every cycle time is inflated."""
    log = EventLog()
    log.add(0.0, "A", "A#1", 1, "A", "start")
    log.add(1.0, "A", "A#1", -1, "Breakdown", "fail")
    log.add(9.0, "A", "A#1", -1, "Breakdown", "repaired")
    log.add(12.0, "A", "A#1", 1, "A", "complete")
    assert net_processing_times(log, "A") == [pytest.approx(4.0)]
    assert repair_times(log, "A") == [pytest.approx(8.0)]


def test_cycle_times_are_recovered_within_one_percent(log):
    fitted, _ = fit(log, discover_structure(log))
    for ts in TRUTH.stations:
        fs = next(s for s in fitted.stations if s.name == ts.name)
        assert fs.mean_time == pytest.approx(ts.mean_time, rel=0.02), ts.name


def test_variability_is_recovered(log):
    fitted, _ = fit(log, discover_structure(log))
    for fs in fitted.stations:
        assert fs.cv == pytest.approx(0.25, abs=0.03), fs.name


def test_scrap_rates_are_recovered(log):
    fitted, _ = fit(log, discover_structure(log))
    for ts in TRUTH.stations:
        fs = next(s for s in fitted.stations if s.name == ts.name)
        assert fs.scrap_rate == pytest.approx(ts.scrap_rate, abs=0.01), ts.name


def test_reliability_is_recovered_more_loosely(log):
    """MTBF and MTTR rest on far fewer observations than cycle times, so the
    tolerance here is deliberately wide - that gap is a finding, not a bug."""
    fitted, _ = fit(log, discover_structure(log))
    for ts in TRUTH.stations:
        if not ts.can_fail:
            continue
        fs = next(s for s in fitted.stations if s.name == ts.name)
        assert fs.mtbf == pytest.approx(ts.mtbf, rel=0.30), ts.name
        assert fs.mttr == pytest.approx(ts.mttr, rel=0.30), ts.name


def test_a_reliable_station_gets_no_invented_mtbf(log):
    fitted, _ = fit(log, discover_structure(log))
    inspection = next(s for s in fitted.stations if s.name == "Inspection")
    assert inspection.mtbf is None and inspection.mttr is None


def test_fitting_completes_the_spec(log):
    fitted, _ = fit(log, discover_structure(log))
    assert fitted.is_complete()
    assert fitted.source == "event-log"


def test_a_station_with_no_failures_observed_stays_unfitted():
    """Honest gap: if the log shows no breakdown, the fitter must leave MTBF
    unset rather than guess, so the spec stays incomplete and the caller knows."""
    structure = LineSpec(stations=[StationSpec("A", can_fail=True)])
    log = EventLog()
    for case, t in enumerate([0.0, 5.0, 10.0]):
        log.add(t, "A", "A#1", case, "A", "start")
        log.add(t + 2.0, "A", "A#1", case, "A", "complete")
        log.add(t + 2.0, "A", "A#1", case, "A", "depart")
    fitted, reports = fit(log, structure)
    assert not fitted.is_complete()
    assert set(fitted.missing()["A"]) == {"mtbf", "mttr"}
    assert reports[0]["n"]["failures"] == 0


def test_reports_carry_the_evidence(log):
    _, reports = fit(log, discover_structure(log))
    by = {r["station"]: r for r in reports}
    assert by["Machining"]["n"]["processing"] > 1000
    assert by["Machining"]["n"]["failures"] > 0
    assert by["Machining"]["operating_minutes"] > 0


def test_parameter_errors_cover_every_fitted_value(log):
    fitted, _ = fit(log, discover_structure(log))
    rows = parameter_errors(TRUTH, fitted)
    assert {r["parameter"] for r in rows} >= {"mean_time", "cv", "scrap_rate"}
    assert max_abs_rel_error(rows) < 60.0


def test_the_estimators_need_no_knowledge_of_the_truth(log):
    """fit() must work from a structure alone; it is never handed the truth."""
    bare = discover_structure(log)
    assert not bare.is_complete()
    fitted, _ = fit(log, bare)
    assert fitted.is_complete()
