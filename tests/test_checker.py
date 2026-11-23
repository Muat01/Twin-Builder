"""The checker: no false alarms on a good twin, and what each tier catches."""
from dataclasses import replace

import pytest

from calibrate import fit
from checker import (Report, check_against_log, check_invariants, check_static,
                     check_structure_against_log, verify)
from discover import discover_structure
from llm import ERROR_CLASSES, inject
from sim import run
from spec import LineSpec, StationSpec, reference_line

TRUTH = reference_line()
WARMUP = 960.0


@pytest.fixture(scope="module")
def log():
    return run(TRUTH, sim_time=WARMUP + 20 * 1440, warmup=0, seed=11,
               collect_log=True)["log"]


@pytest.fixture(scope="module")
def twin(log):
    fitted, _ = fit(log.window(WARMUP), discover_structure(log))
    return fitted


def test_the_ground_truth_raises_nothing(log):
    report = verify(TRUTH, log, warmup=WARMUP)
    assert report.findings == [], [str(f) for f in report.findings]


def test_the_calibrated_twin_passes(twin, log):
    """If a correct twin were flagged, every catch rate would be meaningless."""
    report = verify(twin, log, warmup=WARMUP)
    assert report.passed()
    assert not report.flagged(), [str(f) for f in report.findings]


def test_static_tier_catches_a_negative_cycle_time():
    bad = replace(TRUTH, stations=[replace(TRUTH.stations[0], mean_time=-1.0)]
                  + list(TRUTH.stations[1:]))
    codes = [f.code for f in check_static(bad)]
    assert "OUT_OF_RANGE" in codes


def test_static_tier_catches_a_probability_given_as_a_percentage():
    bad = replace(TRUTH, stations=[replace(TRUTH.stations[0], scrap_rate=2.0)]
                  + list(TRUTH.stations[1:]))
    assert "OUT_OF_RANGE" in [f.code for f in check_static(bad)]


def test_static_tier_warns_on_a_suspect_unit():
    bad = replace(TRUTH, stations=[replace(TRUTH.stations[0], mean_time=120.0)]
                  + list(TRUTH.stations[1:]))
    findings = check_static(bad)
    assert "UNIT_SUSPECT" in [f.code for f in findings]
    assert all(f.severity == "warning" for f in findings)


def test_static_tier_catches_duplicate_names():
    bad = replace(TRUTH, stations=[replace(s, name="Same") for s in TRUTH.stations])
    assert "DUP_NAME" in [f.code for f in check_static(bad)]


def test_static_tier_catches_a_failing_station_without_an_mtbf():
    bad = replace(TRUTH, stations=[replace(TRUTH.stations[0], mtbf=None)]
                  + list(TRUTH.stations[1:]))
    assert "MISSING_MTBF" in [f.code for f in check_static(bad)]


def test_invariants_pass_on_the_truth():
    assert check_invariants(TRUTH) == []


def test_invariants_reject_an_incomplete_spec():
    findings = check_invariants(TRUTH.structure_only())
    assert [f.code for f in findings] == ["INCOMPLETE"]


def test_structural_cross_check_catches_a_swapped_order(twin, log):
    sts = list(twin.stations)
    sts[0], sts[1] = sts[1], sts[0]
    codes = [f.code for f in check_structure_against_log(replace(twin, stations=sts), log)]
    assert "WRONG_ORDER" in codes


def test_structural_cross_check_catches_an_invented_station(twin, log):
    extra = replace(twin, stations=list(twin.stations)
                    + [StationSpec("Deburring", mean_time=1.0, cv=0.2, scrap_rate=0.0)])
    assert "UNKNOWN_STATION" in [f.code for f in check_structure_against_log(extra, log)]


def test_structural_cross_check_catches_a_dropped_station(twin, log):
    fewer = replace(twin, stations=list(twin.stations)[:-1])
    assert "MISSING_STATION" in [f.code for f in check_structure_against_log(fewer, log)]


def test_structural_cross_check_catches_a_wrong_machine_count(twin, log):
    sts = [replace(s, machines=1) if s.name == "Machining" else s
           for s in twin.stations]
    codes = [f.code for f in check_structure_against_log(replace(twin, stations=sts), log)]
    assert "WRONG_MACHINE_COUNT" in codes


def test_empirical_tier_catches_a_doubled_cycle_time(twin, log):
    sts = [replace(s, mean_time=s.mean_time * 2) if s.name == "Machining" else s
           for s in twin.stations]
    findings = check_against_log(replace(twin, stations=sts), log, warmup=WARMUP)
    assert "KPI_MISMATCH" in [f.code for f in findings]


def test_tier_one_alone_misses_a_structural_error(twin, log):
    """The project's central claim: cheap static checks are not enough."""
    sts = list(twin.stations)
    sts[0], sts[1] = sts[1], sts[0]
    swapped = replace(twin, stations=sts)
    assert check_static(swapped) == []
    assert verify(swapped, log, warmup=WARMUP).flagged()


def test_every_error_class_can_be_injected_and_judged(twin, log):
    for kind in ERROR_CLASSES:
        mutated, note = inject(twin, kind, seed=0)
        assert note
        report = verify(mutated, log, warmup=WARMUP)
        assert isinstance(report, Report)


def test_report_helpers():
    r = verify(TRUTH.structure_only(), None)
    assert not r.passed()
    assert r.errors and r.codes()
    assert all(set(row) >= {"tier", "severity", "code"} for row in r.to_rows())
