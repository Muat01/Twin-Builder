"""
Twin Builder - the independent checker.

The checker is written against the SPEC and the LOG, never against the proposer.
It does not know whether a spec came from a text description, a language model
or the calibrator, and it has no access to the ground truth.  That is what makes
its verdict worth anything.

Three tiers, deliberately separated because they catch different things:

TIER 1  static       Schema and plausibility of the IR alone.  No simulation.
                     Catches impossible numbers and unit mistakes instantly and
                     for free.
TIER 2  invariants   Run the twin briefly and test identities that must hold for
                     ANY correct model: per-station time accounting sums to
                     100%, parts are conserved, Little's law holds, throughput
                     respects the analytic capacity bound.  Catches a broken
                     ENGINE, not a wrong spec.
TIER 3  empirical    Compare the twin's KPIs with the KPIs measured from the
                     event log.  This is the only tier that can catch a spec
                     which is internally consistent but simply wrong - a swapped
                     station order, a missing station, a plausible-looking
                     processing time that is off by a factor of 60.

The split is the project's central empirical claim: tiers 1 and 2 are cheap and
catch a minority of realistic proposer errors; you need the log to catch the
rest.  ``experiments.py`` measures the proportions instead of asserting them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

from eventlog import EventLog, observed_kpis
from spec import LIMITS, LineSpec

# A spec whose KPIs land inside these relative tolerances of the observed log is
# accepted by tier 3.  They are loose enough to absorb simulation noise at the
# replication counts used here and tight enough to catch real mistakes; the
# experiment reports the catch rate that follows from them.
TOL = {"throughput_per_hr": 0.05, "avg_wip": 0.25, "avg_flow_time_min": 0.25}


@dataclass
class Finding:
    tier: int
    severity: str          # "error" | "warning"
    code: str
    message: str
    station: Optional[str] = None

    def __str__(self) -> str:
        where = f" [{self.station}]" if self.station else ""
        return f"T{self.tier} {self.severity.upper()} {self.code}{where}: {self.message}"


@dataclass
class Report:
    findings: List[Finding]

    @property
    def errors(self) -> List[Finding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> List[Finding]:
        return [f for f in self.findings if f.severity == "warning"]

    def flagged(self, tiers: Optional[List[int]] = None) -> bool:
        """True if anything at all was raised (in the given tiers)."""
        return any(f for f in self.findings if tiers is None or f.tier in tiers)

    def passed(self) -> bool:
        return not self.errors

    def codes(self, tiers: Optional[List[int]] = None) -> List[str]:
        return [f.code for f in self.findings if tiers is None or f.tier in tiers]

    def to_rows(self) -> List[Dict[str, object]]:
        return [{"tier": f.tier, "severity": f.severity, "code": f.code,
                 "station": f.station or "", "message": f.message}
                for f in self.findings]


# ─── Tier 1: static ────────────────────────────────────────────────────────
def check_static(spec: LineSpec) -> List[Finding]:
    out: List[Finding] = []
    names = spec.station_names()

    if not spec.stations:
        out.append(Finding(1, "error", "EMPTY", "the spec has no stations"))
        return out
    if len(set(names)) != len(names):
        dupes = sorted({n for n in names if names.count(n) > 1})
        out.append(Finding(1, "error", "DUP_NAME",
                           f"duplicate station name(s): {dupes}"))
    for s in spec.stations:
        if not s.name or not s.name.strip():
            out.append(Finding(1, "error", "NO_NAME", "a station has an empty name"))

        for f in ("machines", "buffer_size", "mean_time", "cv", "mtbf", "mttr",
                  "scrap_rate"):
            v = getattr(s, f)
            if v is None:
                continue
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                out.append(Finding(1, "error", "NOT_FINITE",
                                   f"{f} is {v}", s.name))
                continue
            lo, hi = LIMITS[f]
            if v < lo or v > hi:
                out.append(Finding(1, "error", "OUT_OF_RANGE",
                                   f"{f} = {v} is outside the plausible range "
                                   f"[{lo}, {hi}]", s.name))

        if s.can_fail and s.mtbf is None:
            out.append(Finding(1, "error", "MISSING_MTBF",
                               "the station is marked as breaking down but has "
                               "no MTBF", s.name))
        if not s.can_fail and s.mtbf is not None:
            out.append(Finding(1, "warning", "UNUSED_MTBF",
                               "an MTBF is given but the station is marked as "
                               "never failing, so it will be ignored", s.name))
        if s.mtbf is not None and s.mttr is not None and s.mttr > s.mtbf:
            avail = 100.0 * s.mtbf / (s.mtbf + s.mttr)
            out.append(Finding(1, "warning", "MTBF_MTTR_SUSPECT",
                               f"MTTR {s.mttr:g} exceeds MTBF {s.mtbf:g}, which "
                               f"implies {avail:.1f}% availability - the two may "
                               f"be swapped", s.name))
        if s.mean_time is not None and s.mean_time > 60.0:
            out.append(Finding(1, "warning", "UNIT_SUSPECT",
                               f"mean_time = {s.mean_time:g} {spec.time_unit}s per "
                               f"part is very long; check whether seconds were "
                               f"read as {spec.time_unit}s", s.name))
        if s.scrap_rate is not None and s.scrap_rate > 0.5:
            out.append(Finding(1, "warning", "SCRAP_SUSPECT",
                               f"scrap_rate = {s.scrap_rate:g} means over half of "
                               f"all parts are scrapped; check whether a "
                               f"percentage was read as a probability", s.name))
    return out


# ─── Tier 2: model invariants ──────────────────────────────────────────────
#: ``MTBF/(MTBF + MTTR)`` is an EXPECTED availability, so the capacity bound it
#: produces is an expectation rather than a hard ceiling: on a line whose
#: bottleneck is nearly saturated the realised throughput fluctuates across it.
#: The bound is therefore compared against the mean of several replications and
#: with this margin, which keeps the check able to catch a twin that outruns its
#: own capacity by a wide margin without firing on sampling noise.
CAPACITY_MARGIN = 0.05


def check_invariants(spec: LineSpec, sim_time: float = 4800.0,
                     warmup: float = 480.0, seed: int = 101,
                     capacity_seeds: int = 5) -> List[Finding]:
    """Identities that any correct run must satisfy. Imported lazily so that the
    static tier stays usable without SimPy installed."""
    from sim import mean_kpis, run, run_replications

    out: List[Finding] = []
    if not spec.is_complete():
        out.append(Finding(2, "error", "INCOMPLETE",
                           "parameters are still unfitted: "
                           + "; ".join(f"{k}: {', '.join(v)}"
                                       for k, v in spec.missing().items())))
        return out
    try:
        res = run(spec, sim_time=sim_time, warmup=warmup, seed=seed)
    except Exception as exc:                       # pragma: no cover - defensive
        return [Finding(2, "error", "RUN_FAILED", f"the twin did not run: {exc}")]

    for name, st in res["stations"].items():
        total = sum(st[f"{k}_pct"] for k in ("busy", "blocked", "starved", "down"))
        if abs(total - 100.0) > 1e-6:
            out.append(Finding(2, "error", "TIME_ACCOUNTING",
                               f"machine states sum to {total:.6f}%, not 100%",
                               name))

    if res["good_parts"] == 0:
        out.append(Finding(2, "error", "NO_OUTPUT",
                           "the twin produced no good parts in the test run"))
        return out

    tp, wip, flow = (res["throughput_per_hr"], res["avg_wip"],
                     res["avg_flow_time_min"])
    if not math.isnan(flow) and wip > 0:
        little = tp / 60.0 * flow
        err = abs(little - wip) / wip
        if err > 0.15:
            out.append(Finding(2, "error", "LITTLE_LAW",
                               f"Little's law is violated: throughput x flow time "
                               f"= {little:.2f} parts but average WIP = {wip:.2f} "
                               f"({100 * err:.1f}% apart)"))

    bound = spec.capacity_bound_per_hour()
    if bound is not None and bound > 0:
        seeds = [seed + 1000 + i for i in range(max(1, capacity_seeds))]
        tp_mean = mean_kpis(run_replications(spec, seeds, sim_time=sim_time,
                                             warmup=warmup))["throughput_per_hr"]
        if tp_mean > bound * (1.0 + CAPACITY_MARGIN):
            out.append(Finding(2, "error", "ABOVE_CAPACITY",
                               f"mean throughput {tp_mean:.2f}/h over "
                               f"{len(seeds)} replications exceeds the analytic "
                               f"capacity bound {bound:.2f}/h by more than "
                               f"{100 * CAPACITY_MARGIN:.0f}%"))
    return out


# ─── Tier 3: empirical, against the event log ──────────────────────────────
def check_against_log(spec: LineSpec, log: EventLog, warmup: float = 960.0,
                      seeds: Optional[List[int]] = None) -> List[Finding]:
    """Does the twin reproduce what the log actually recorded?"""
    from sim import mean_kpis, run_replications

    out: List[Finding] = []
    if not spec.is_complete():
        return [Finding(3, "error", "INCOMPLETE",
                        "an incomplete spec cannot be compared with the log")]

    obs = observed_kpis(log, warmup=warmup)
    if obs["good_parts"] == 0:
        return [Finding(3, "warning", "LOG_EMPTY",
                        "the log window contains no completed parts")]

    seeds = seeds or [201, 202, 203, 204, 205]
    horizon = max(log.horizon, warmup + 1440.0)
    try:
        sim = mean_kpis(run_replications(spec, seeds, sim_time=horizon,
                                         warmup=warmup))
    except Exception as exc:                       # pragma: no cover - defensive
        return [Finding(3, "error", "RUN_FAILED", f"the twin did not run: {exc}")]

    labels = {"throughput_per_hr": "throughput (parts/h)",
              "avg_wip": "average WIP (parts)",
              "avg_flow_time_min": "average flow time (min)"}
    for key, tol in TOL.items():
        o, s = obs[key], sim[key]
        if o is None or s is None or math.isnan(o) or math.isnan(s) or o == 0:
            continue
        rel = abs(s - o) / abs(o)
        if rel > tol:
            out.append(Finding(3, "error", "KPI_MISMATCH",
                               f"{labels[key]}: twin {s:.2f} vs log {o:.2f} "
                               f"({100 * rel:.1f}% apart, tolerance "
                               f"{100 * tol:.0f}%)"))
    return out


def check_structure_against_log(spec: LineSpec, log: EventLog) -> List[Finding]:
    """Cheap structural cross-check: do the station names and visit order in the
    spec match what the log shows?  Catches swapped, missing and invented
    stations without running anything."""
    from discover import station_order

    out: List[Finding] = []
    seen = station_order(log)
    if not seen:
        return out
    proposed = spec.station_names()
    if set(proposed) != set(seen):
        extra = sorted(set(proposed) - set(seen))
        absent = sorted(set(seen) - set(proposed))
        if extra:
            out.append(Finding(3, "error", "UNKNOWN_STATION",
                               f"the spec names station(s) the log never shows: "
                               f"{extra}"))
        if absent:
            out.append(Finding(3, "error", "MISSING_STATION",
                               f"the log shows station(s) the spec omits: "
                               f"{absent}"))
    elif proposed != seen:
        out.append(Finding(3, "error", "WRONG_ORDER",
                           f"the spec visits {proposed} but the log shows {seen}"))

    for s in spec.stations:
        machines = len([m for m in log.machines(s.name) if m])
        if machines and s.machines != machines:
            out.append(Finding(3, "error", "WRONG_MACHINE_COUNT",
                               f"the spec says {s.machines} machine(s) but the "
                               f"log shows {machines}", s.name))
    return out


# ─── Orchestration ─────────────────────────────────────────────────────────
def verify(spec: LineSpec, log: Optional[EventLog] = None,
           warmup: float = 960.0, tiers: Optional[List[int]] = None) -> Report:
    """Run the requested tiers (1, 2, 3; default all that are possible)."""
    tiers = tiers or ([1, 2, 3] if log is not None else [1, 2])
    findings: List[Finding] = []
    if 1 in tiers:
        findings += check_static(spec)
    # A spec that is already impossible is not worth simulating.
    if any(f.severity == "error" for f in findings):
        return Report(findings)
    if 3 in tiers and log is not None:
        findings += check_structure_against_log(spec, log)
    if 2 in tiers:
        findings += check_invariants(spec)
    if 3 in tiers and log is not None and not any(
            f.code in ("UNKNOWN_STATION", "MISSING_STATION") for f in findings):
        findings += check_against_log(spec, log, warmup=warmup)
    return Report(findings)
