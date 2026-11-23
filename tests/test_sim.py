"""The engine: conservation, time accounting, Little's law and the levers."""
from dataclasses import replace

import pytest

from eventlog import observed_kpis
from sim import mean_kpis, run, run_replications
from spec import LineSpec, StationSpec, reference_line


def _simple(**kw) -> LineSpec:
    base = dict(mean_time=2.0, cv=0.25, scrap_rate=0.0)
    base.update(kw)
    return LineSpec(stations=[StationSpec("A", **base),
                              StationSpec("B", **base)])


def test_time_accounting_sums_to_one_hundred_percent():
    res = run(reference_line(), sim_time=4800, warmup=480, seed=2)
    for name, st in res["stations"].items():
        total = sum(st[f"{k}_pct"] for k in ("busy", "blocked", "starved", "down"))
        assert total == pytest.approx(100.0, abs=1e-9), name


def test_littles_law_holds():
    res = run(reference_line(), sim_time=48000, warmup=960, seed=3)
    little = res["throughput_per_hr"] / 60.0 * res["avg_flow_time_min"]
    assert little == pytest.approx(res["avg_wip"], rel=0.1)


def test_parts_are_conserved():
    res = run(reference_line(), sim_time=48000, warmup=960, seed=4,
              collect_log=True)
    log = res["log"].window(960.0)
    departs = sum(1 for e in log if e.event == "depart" and e.station == "Inspection")
    scraps = sum(1 for e in log if e.event == "scrap")
    assert departs == res["good_parts"]
    assert scraps == res["scrapped_parts"]


def test_throughput_respects_the_capacity_bound():
    spec = reference_line()
    kpis = mean_kpis(run_replications(spec, [11, 12, 13, 14, 15],
                                      sim_time=48000, warmup=960))
    assert kpis["throughput_per_hr"] <= spec.capacity_bound_per_hour() * 1.05


def test_cv_zero_is_deterministic_and_does_not_crash():
    """A zero coefficient of variation would divide by zero in the gamma
    sampler; it must degrade to a fixed processing time."""
    res = run(_simple(cv=0.0), sim_time=2400, warmup=240, seed=7)
    assert res["throughput_per_hr"] == pytest.approx(30.0, rel=0.02)


def test_a_slower_station_lowers_throughput():
    fast = run(_simple(mean_time=2.0), sim_time=12000, warmup=960, seed=8)
    slow = run(_simple(mean_time=4.0), sim_time=12000, warmup=960, seed=8)
    assert slow["throughput_per_hr"] < fast["throughput_per_hr"] * 0.6


def test_more_machines_at_the_bottleneck_raises_throughput():
    base = reference_line()
    faster = LineSpec(stations=[
        s if s.name != "Machining" else replace(s, machines=3)
        for s in base.stations])
    a = mean_kpis(run_replications(base, [21, 22, 23], sim_time=24000, warmup=960))
    b = mean_kpis(run_replications(faster, [21, 22, 23], sim_time=24000, warmup=960))
    assert b["throughput_per_hr"] > a["throughput_per_hr"] * 1.05


def test_breakdowns_reduce_throughput():
    reliable = _simple()
    unreliable = LineSpec(stations=[
        StationSpec("A", mean_time=2.0, cv=0.25, scrap_rate=0.0, can_fail=True,
                    mtbf=60.0, mttr=20.0),
        StationSpec("B", mean_time=2.0, cv=0.25, scrap_rate=0.0)])
    a = run(reliable, sim_time=24000, warmup=960, seed=9)
    b = run(unreliable, sim_time=24000, warmup=960, seed=9)
    assert b["throughput_per_hr"] < a["throughput_per_hr"] * 0.85


def test_scrap_reduces_good_output():
    clean = run(_simple(scrap_rate=0.0), sim_time=24000, warmup=960, seed=10)
    lossy = run(_simple(scrap_rate=0.2), sim_time=24000, warmup=960, seed=10)
    assert lossy["throughput_per_hr"] < clean["throughput_per_hr"]


def test_same_seed_reproduces_the_run():
    a = run(reference_line(), sim_time=9600, warmup=960, seed=42)
    b = run(reference_line(), sim_time=9600, warmup=960, seed=42)
    assert a["throughput_per_hr"] == b["throughput_per_hr"]


def test_different_seeds_differ():
    a = run(reference_line(), sim_time=9600, warmup=960, seed=1)
    b = run(reference_line(), sim_time=9600, warmup=960, seed=2)
    assert a["throughput_per_hr"] != b["throughput_per_hr"]


def test_an_incomplete_spec_cannot_be_simulated():
    with pytest.raises(ValueError, match="unfitted parameters"):
        run(reference_line().structure_only())


def test_warmup_must_be_shorter_than_the_run():
    with pytest.raises(ValueError, match="greater than warmup"):
        run(reference_line(), sim_time=100, warmup=100)


def test_log_kpis_agree_with_the_models_own_accounting():
    """The event log must be a faithful record: KPIs recomputed from it alone
    have to match what the simulator counted internally."""
    res = run(reference_line(), sim_time=48000, warmup=960, seed=6,
              collect_log=True)
    obs = observed_kpis(res["log"], warmup=960.0, end=48000.0)
    assert obs["throughput_per_hr"] == pytest.approx(res["throughput_per_hr"], rel=0.01)
    assert obs["avg_flow_time_min"] == pytest.approx(res["avg_flow_time_min"], rel=0.02)
    assert obs["avg_wip"] == pytest.approx(res["avg_wip"], rel=0.05)
