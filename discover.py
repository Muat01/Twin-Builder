"""
Twin Builder - STRUCTURE discovery from an event log.

This stage answers the structural questions only: how many stations are there,
in what order do parts visit them, how many machines does each station run,
which stations break down, and how large are the buffers between them.  It
never estimates a processing time - that is ``calibrate.py``'s job.

Keeping the two apart is the point of the project: a text description (or a
language model) is a reasonable source for structure and a bad source for
parameters, so each is taken from where it is trustworthy.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from eventlog import EventLog
from spec import LineSpec, StationSpec


def directly_follows(log: EventLog) -> Dict[Tuple[str, str], int]:
    """Counts of station A -> station B hand-overs, per part."""
    seq: Dict[int, List[str]] = {}
    for e in log:
        if e.case < 0:
            continue
        if e.event == "start":
            seq.setdefault(e.case, [])
            if not seq[e.case] or seq[e.case][-1] != e.station:
                seq[e.case].append(e.station)
    dfg: Dict[Tuple[str, str], int] = {}
    for path in seq.values():
        for a, b in zip(path, path[1:]):
            dfg[(a, b)] = dfg.get((a, b), 0) + 1
    return dfg


def station_order(log: EventLog) -> List[str]:
    """Recover the visit order of a serial line from the directly-follows graph.

    The line is serial, so the graph is a chain: the start is the station that
    is never a successor, and each next station is the most frequent successor.
    Falls back to first-appearance order if the graph is not a clean chain.
    """
    names = log.stations()
    if len(names) <= 1:
        return names
    dfg = directly_follows(log)
    if not dfg:
        return names

    successors = {b for (_, b) in dfg}
    heads = [n for n in names if n not in successors]
    cur = heads[0] if heads else names[0]

    order, seen = [cur], {cur}
    while True:
        cands = [(c, b) for (a, b), c in dfg.items() if a == cur and b not in seen]
        if not cands:
            break
        cands.sort(reverse=True)
        cur = cands[0][1]
        order.append(cur)
        seen.add(cur)
    for n in names:                      # keep anything the chain walk missed
        if n not in seen:
            order.append(n)
    return order


def blocked_spans(log: EventLog, station: str) -> List[Tuple[int, float]]:
    """``(case, blocked_minutes)`` for every part completed at ``station``.

    Completions are matched to departures BY PART, never by order: a scrapped
    part emits ``complete`` but no ``depart``, so order-pairing would silently
    align a completion with a later part's departure and invent blocked time.
    """
    completed: Dict[int, float] = {}
    departed: Dict[int, float] = {}
    for e in log:
        if e.case < 0 or e.station != station:
            continue
        if e.event == "complete":
            completed.setdefault(e.case, e.time)
        elif e.event == "depart":
            departed.setdefault(e.case, e.time)
    return [(c, departed[c] - t) for c, t in completed.items() if c in departed]


def blocking_observed(log: EventLog, station: str, tol: float = 1e-9) -> bool:
    """True if ``station`` was ever held up waiting for the next buffer."""
    return any(d > tol for _c, d in blocked_spans(log, station))


def buffer_estimate(log: EventLog, upstream: str, downstream: str
                    ) -> Tuple[int, bool]:
    """Estimate the capacity of the buffer between two stations.

    A part occupies the buffer from the moment it departs ``upstream`` until it
    starts at ``downstream``.  The maximum observed content is always a lower
    bound on the capacity, and it is EXACT whenever upstream blocking was
    observed, because a machine can only block when the next buffer is full.

    Returns (estimate, identified).
    """
    # Occupancy is measured as explicit per-part residency intervals
    # [departed upstream, started downstream).  Parts missing either endpoint are
    # dropped, which is how the left/right censoring of a windowed log must be
    # handled: counting raw +1/-1 deltas would start the counter below zero for
    # every part already waiting when the window opened, and would hide the
    # peak.  Zero-length residencies are handovers at the same instant, not
    # occupancy, so they are excluded too.
    departed: Dict[int, float] = {}
    started: Dict[int, float] = {}
    for e in log:
        if e.case < 0:
            continue
        if e.event == "depart" and e.station == upstream:
            departed.setdefault(e.case, e.time)
        elif e.event == "start" and e.station == downstream:
            started.setdefault(e.case, e.time)

    deltas: List[Tuple[float, int]] = []
    for case, t_in in departed.items():
        t_out = started.get(case)
        if t_out is None or t_out - t_in <= 1e-9:
            continue
        deltas.append((t_in, +1))
        deltas.append((t_out, -1))
    # A slot is freed before it is refilled, so at equal timestamps the part
    # starting downstream (-1) is applied before the part arriving (+1);
    # otherwise a hand-over at one instant would read as capacity + 1.
    deltas.sort(key=lambda x: (x[0], x[1]))
    content = peak = 0
    for _, d in deltas:
        content += d
        peak = max(peak, content)

    return max(peak, 1), blocking_observed(log, upstream)


def discover_structure(log: EventLog, name: str = "discovered line") -> LineSpec:
    """Build a parameter-free :class:`LineSpec` from the log."""
    order = station_order(log)
    if not order:
        raise ValueError("the event log contains no part events")

    failures = {st: sum(1 for e in log if e.station == st and e.event == "fail")
                for st in order}

    stations: List[StationSpec] = []
    for i, st in enumerate(order):
        machines = len([m for m in log.machines(st) if m]) or 1
        if i == 0:
            # The first buffer is fed by an unlimited source, so the log cannot
            # identify its capacity; it also cannot constrain throughput.
            buf = 5
        else:
            buf, _ = buffer_estimate(log, order[i - 1], st)
        stations.append(StationSpec(name=st, machines=machines, buffer_size=buf,
                                    can_fail=failures[st] > 0))
    return LineSpec(stations=stations, name=name, source="event-log")


def discovery_report(log: EventLog) -> List[Dict[str, object]]:
    """Per-station discovery evidence, for display and for the README."""
    order = station_order(log)
    rows = []
    for i, st in enumerate(order):
        if i == 0:
            buf, identified = 5, False
        else:
            buf, identified = buffer_estimate(log, order[i - 1], st)
        rows.append({
            "position": i + 1,
            "station": st,
            "machines": len([m for m in log.machines(st) if m]),
            "buffer_estimate": buf,
            "buffer_identified": identified,
            "failures_seen": sum(1 for e in log if e.station == st and e.event == "fail"),
        })
    return rows


def compare_structure(truth: LineSpec, found: LineSpec,
                      include_buffers: bool = True) -> Dict[str, object]:
    """Structural diff used by the experiments.

    Buffer capacities are also reported on their own, because they are only
    CONDITIONALLY identifiable: a buffer that never fills leaves no trace of its
    true size in the log (see ``buffer_estimate``).  Scoring buffers alongside
    the station order would conflate "the method got it wrong" with "the data
    cannot say".  ``include_buffers=False`` scores only the facts a log can
    always pin down: the visit order, the machine counts and which stations
    break down.
    """
    t_names, f_names = truth.station_names(), found.station_names()
    topology: List[str] = []
    buffers: List[str] = []
    if t_names != f_names:
        topology.append(f"station order {f_names} != {t_names}")
    for tn in t_names:
        ts = next(s for s in truth.stations if s.name == tn)
        fs = next((s for s in found.stations if s.name == tn), None)
        if fs is None:
            topology.append(f"{tn}: missing")
            continue
        if ts.machines != fs.machines:
            topology.append(f"{tn}: machines {fs.machines} != {ts.machines}")
        if ts.can_fail != fs.can_fail:
            topology.append(f"{tn}: can_fail {fs.can_fail} != {ts.can_fail}")
        if ts.buffer_size != fs.buffer_size:
            buffers.append(f"{tn}: buffer {fs.buffer_size} != {ts.buffer_size}")
    diffs = topology + buffers if include_buffers else topology
    return {"exact": not diffs, "n_differences": len(diffs), "differences": diffs,
            "topology_differences": topology, "buffer_differences": buffers}
