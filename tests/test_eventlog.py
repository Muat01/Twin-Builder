"""The event log: schema, windowing, CSV round-trip and measured KPIs."""
import os
import tempfile

import pytest

from eventlog import EventLog, intervals, observed_kpis, summary_rows
from sim import run
from spec import reference_line


def _log() -> EventLog:
    log = EventLog()
    log.add(0.0, "A", "A#1", 1, "A", "start")
    log.add(2.0, "A", "A#1", 1, "A", "complete")
    log.add(2.0, "A", "A#1", 1, "A", "depart")
    log.add(2.0, "B", "B#1", 1, "B", "start")
    log.add(5.0, "B", "B#1", 1, "B", "complete")
    log.add(5.0, "B", "B#1", 1, "B", "depart")
    return log


def test_unknown_event_kind_is_rejected():
    with pytest.raises(ValueError, match="unknown event kind"):
        EventLog().add(0.0, "A", "A#1", 1, "A", "exploded")


def test_stations_follow_first_appearance():
    assert _log().stations() == ["A", "B"]


def test_machines_are_listed_per_station():
    assert _log().machines("A") == ["A#1"]


def test_window_filters_by_time():
    assert len(_log().window(2.0, 5.0)) == 3


def test_csv_round_trip_preserves_every_event():
    log = run(reference_line(), sim_time=3000, warmup=0, seed=5,
              collect_log=True)["log"]
    path = os.path.join(tempfile.gettempdir(), "twinbuilder_test_log.csv")
    try:
        log.to_csv(path)
        again = EventLog.from_csv(path)
        assert len(again) == len(log)
        a, b = log.events[10], again.events[10]
        assert (a.station, a.machine, a.case, a.event) == \
               (b.station, b.machine, b.case, b.event)
        assert a.time == pytest.approx(b.time, abs=1e-6)
    finally:
        if os.path.exists(path):
            os.remove(path)


def test_a_log_missing_a_column_is_rejected():
    path = os.path.join(tempfile.gettempdir(), "twinbuilder_bad_log.csv")
    try:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("time,station\n1.0,A\n")
        with pytest.raises(ValueError, match="missing column"):
            EventLog.from_csv(path)
    finally:
        if os.path.exists(path):
            os.remove(path)


def test_intervals_pair_starts_with_completes():
    iv = intervals(_log(), "A", "A#1")
    assert iv == [(0.0, 2.0, 1)]


def test_observed_kpis_on_an_empty_window():
    k = observed_kpis(EventLog(), warmup=0.0)
    assert k["good_parts"] == 0 and k["throughput_per_hr"] == 0.0


def test_summary_rows_count_each_event_kind():
    log = run(reference_line(), sim_time=6000, warmup=0, seed=5,
              collect_log=True)["log"]
    rows = {r["station"]: r for r in summary_rows(log)}
    assert rows["Machining"]["machines"] == 2
    assert rows["Inspection"]["failures"] == 0
    assert rows["Cutting"]["starts"] >= rows["Cutting"]["completes"]


def test_flow_time_ignores_parts_that_straddle_the_window():
    """A part that started before the window opened has no start inside it, so
    it must not be counted with a truncated flow time."""
    res = run(reference_line(), sim_time=20000, warmup=0, seed=6,
              collect_log=True)
    full = observed_kpis(res["log"], warmup=2000.0)
    assert full["avg_flow_time_min"] > 0
    assert full["avg_flow_time_min"] < 2000.0
