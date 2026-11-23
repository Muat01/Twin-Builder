"""Structure discovery, including the censoring traps a windowed log sets."""
import pytest

from discover import (blocked_spans, blocking_observed, buffer_estimate,
                      compare_structure, directly_follows, discover_structure,
                      discovery_report, station_order)
from eventlog import EventLog
from sim import run
from spec import LineSpec, StationSpec, reference_line

TRUTH = reference_line()


@pytest.fixture(scope="module")
def log():
    return run(TRUTH, sim_time=960 + 20 * 1440, warmup=0, seed=11,
               collect_log=True)["log"]


def test_station_order_is_recovered(log):
    assert station_order(log) == TRUTH.station_names()


def test_directly_follows_is_a_chain(log):
    dfg = directly_follows(log)
    pairs = {(a, b) for (a, b) in dfg if dfg[(a, b)] > 10}
    assert pairs == {("Cutting", "Machining"), ("Machining", "Assembly"),
                     ("Assembly", "Inspection")}


def test_machine_counts_and_failures_are_recovered(log):
    found = discover_structure(log)
    by_name = {s.name: s for s in found.stations}
    assert by_name["Machining"].machines == 2
    assert by_name["Cutting"].machines == 1
    assert by_name["Inspection"].can_fail is False
    assert by_name["Machining"].can_fail is True


def test_topology_matches_the_truth_exactly(log):
    diff = compare_structure(TRUTH, discover_structure(log), include_buffers=False)
    assert diff["exact"], diff["differences"]


def test_a_buffer_seen_full_is_identified_exactly(log):
    size, identified = buffer_estimate(log, "Cutting", "Machining")
    assert identified is True
    assert size == 5


def test_a_buffer_never_filled_is_only_a_lower_bound(log):
    size, identified = buffer_estimate(log, "Assembly", "Inspection")
    assert identified is False
    assert size <= 5


def test_buffer_estimate_survives_a_left_censored_window(log):
    """Parts already waiting when the window opens have no departure inside it.
    Counting raw +1/-1 deltas would drive the counter negative and hide the
    peak, so the estimate must be computed from matched residencies."""
    windowed = log.window(960.0)
    size, identified = buffer_estimate(windowed, "Cutting", "Machining")
    assert identified is True
    assert size == 5


def test_blocking_ignores_scrapped_parts():
    """A scrapped part completes but never departs. Pairing completes with
    departs in order would align a completion with a later part's departure and
    invent blocked time."""
    log = EventLog()
    for t, ev in [(0.0, "start"), (2.0, "complete"), (2.0, "scrap")]:
        log.add(t, "A", "A#1", 1, "A", ev)
    for t, ev in [(2.0, "start"), (4.0, "complete"), (4.0, "depart")]:
        log.add(t, "A", "A#1", 2, "A", ev)
    assert blocking_observed(log, "A") is False
    assert blocked_spans(log, "A") == [(2, 0.0)]


def test_blocking_is_detected_when_it_happens():
    log = EventLog()
    log.add(0.0, "A", "A#1", 1, "A", "start")
    log.add(2.0, "A", "A#1", 1, "A", "complete")
    log.add(7.0, "A", "A#1", 1, "A", "depart")
    assert blocking_observed(log, "A") is True


def test_discovery_report_covers_every_station(log):
    rows = discovery_report(log)
    assert [r["station"] for r in rows] == TRUTH.station_names()
    assert all(r["buffer_estimate"] >= 1 for r in rows)


def test_compare_structure_separates_buffers_from_topology():
    found = LineSpec(stations=[
        StationSpec(s.name, machines=s.machines, buffer_size=99,
                    can_fail=s.can_fail) for s in TRUTH.stations])
    diff = compare_structure(TRUTH, found)
    assert diff["topology_differences"] == []
    assert len(diff["buffer_differences"]) == 4
    assert compare_structure(TRUTH, found, include_buffers=False)["exact"]


def test_a_log_with_no_part_events_is_rejected():
    log = EventLog()
    log.add(1.0, "A", "A#1", -1, "Breakdown", "fail")
    with pytest.raises(ValueError, match="no part events"):
        discover_structure(log)


def test_a_single_station_line_is_handled():
    spec = LineSpec(stations=[StationSpec("Only", mean_time=1.0, cv=0.2,
                                          scrap_rate=0.0)])
    log = run(spec, sim_time=2000, warmup=0, seed=1, collect_log=True)["log"]
    assert discover_structure(log).station_names() == ["Only"]
