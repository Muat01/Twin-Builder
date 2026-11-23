"""
Twin Builder - PARAMETER fitting from an event log.

Every estimator here is a closed-form statistic of the log, so the result is
reproducible and auditable; nothing is guessed and nothing comes from a language
model.  Each estimate is returned with the number of observations behind it, so
the app and the README can show how much evidence supports it.

Estimators
----------
mean_time, cv   Processing time per part is ``complete - start`` MINUS any
                repair time that overlaps that interval (a breakdown happens
                mid-operation, so the raw span would be inflated).  Gamma
                parameters follow by the method of moments: mean and
                cv = sd / mean.
mtbf            Total OPERATING time of the station's machines divided by the
                number of failures.  Operating time is the sum of the net
                processing times above - exactly the clock the simulator uses to
                count down to the next failure.
mttr            Mean of ``repaired - fail``.
scrap_rate      scraps / completes at the station.

Limitations that are honest and deliberate:
* MTBF/MTTR need failures to be observed at all; with a short log a reliable
  station yields no estimate and the fitter says so instead of inventing one.
* ``cv`` is estimated from the sample standard deviation, so it is biased low on
  very small samples.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

from eventlog import EventLog, intervals
from spec import LineSpec, PARAMETER_FIELDS


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _down_intervals(log: EventLog, station: str, machine: str
                    ) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    open_t: Optional[float] = None
    for e in log:
        if e.station != station or e.machine != machine:
            continue
        if e.event == "fail":
            open_t = e.time
        elif e.event == "repaired" and open_t is not None:
            out.append((open_t, e.time))
            open_t = None
    return out


def net_processing_times(log: EventLog, station: str) -> List[float]:
    """Processing durations at a station, with overlapping repair time removed."""
    out: List[float] = []
    for machine in log.machines(station):
        if not machine:
            continue
        downs = _down_intervals(log, station, machine)
        for t0, t1, _case in intervals(log, station, machine, "start", "complete"):
            span = t1 - t0
            for d0, d1 in downs:
                if d1 < t0:
                    continue
                if d0 > t1:
                    break
                span -= _overlap(t0, t1, d0, d1)
            if span > 0:
                out.append(span)
    return out


def repair_times(log: EventLog, station: str) -> List[float]:
    out: List[float] = []
    for machine in log.machines(station):
        if not machine:
            continue
        out.extend(d1 - d0 for d0, d1 in _down_intervals(log, station, machine))
    return out


def _mean_sd(xs: Sequence[float]) -> Tuple[float, float]:
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(xs) / n
    if n < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(max(var, 0.0))


def fit_station(log: EventLog, station: str) -> Dict[str, object]:
    """Fit one station and report the evidence behind every number."""
    proc = net_processing_times(log, station)
    reps = repair_times(log, station)
    completes = sum(1 for e in log if e.station == station and e.event == "complete")
    scraps = sum(1 for e in log if e.station == station and e.event == "scrap")
    failures = sum(1 for e in log if e.station == station and e.event == "fail")

    mean_t, sd_t = _mean_sd(proc)
    operating = sum(proc)

    est: Dict[str, Optional[float]] = {
        "mean_time": mean_t if proc else None,
        "cv": (sd_t / mean_t) if (proc and mean_t > 0) else None,
        "scrap_rate": (scraps / completes) if completes else None,
        "mtbf": (operating / failures) if failures else None,
        "mttr": (sum(reps) / len(reps)) if reps else None,
    }
    return {
        "station": station,
        "estimates": est,
        "n": {"processing": len(proc), "completes": completes,
              "scraps": scraps, "failures": failures, "repairs": len(reps)},
        "operating_minutes": operating,
    }


def fit(log: EventLog, structure: LineSpec) -> Tuple[LineSpec, List[Dict[str, object]]]:
    """Fill the parameter slots of ``structure`` from ``log``.

    Returns the completed spec and a per-station report.  Stations whose
    parameters cannot be estimated are left as ``None`` so that
    ``LineSpec.is_complete()`` stays false and the caller must deal with it.
    """
    reports = [fit_station(log, s.name) for s in structure.stations]
    params: Dict[str, Dict[str, float]] = {}
    for r in reports:
        params[str(r["station"])] = {
            k: v for k, v in r["estimates"].items()           # type: ignore[union-attr]
            if k in PARAMETER_FIELDS and v is not None
        }
    fitted = replace(structure.with_parameters(params), source="event-log")
    return fitted, reports


def parameter_errors(truth: LineSpec, fitted: LineSpec) -> List[Dict[str, object]]:
    """Signed relative error of every fitted parameter against the ground truth.

    ``scrap_rate`` is compared in absolute terms as well, because a relative
    error on a 0.005 probability is misleading on its own.
    """
    rows: List[Dict[str, object]] = []
    for ts in truth.stations:
        fs = next((s for s in fitted.stations if s.name == ts.name), None)
        for f in PARAMETER_FIELDS:
            tv = getattr(ts, f)
            fv = getattr(fs, f) if fs is not None else None
            if tv is None and fv is None:
                continue
            rel = None
            if tv not in (None, 0) and fv is not None:
                rel = 100.0 * (fv - tv) / tv
            rows.append({
                "station": ts.name,
                "parameter": f,
                "truth": tv,
                "fitted": fv,
                "abs_error": (fv - tv) if (tv is not None and fv is not None) else None,
                "rel_error_pct": rel,
            })
    return rows


def max_abs_rel_error(rows: List[Dict[str, object]]) -> float:
    vals = [abs(float(r["rel_error_pct"])) for r in rows
            if r.get("rel_error_pct") is not None]
    return max(vals) if vals else float("nan")
