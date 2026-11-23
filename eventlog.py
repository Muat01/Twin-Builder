"""
Twin Builder - the event log.

The log is the only channel through which the twin is allowed to learn about the
real system.  It is deliberately shaped like what an MES actually records: one
row per state change, with a timestamp, the station, the machine, the part and
the kind of event.  Nothing in it states a processing time, an MTBF or a scrap
rate - those have to be inferred (see ``calibrate.py``).

Columns
-------
time      float   minutes since the start of recording
station   str     station name
machine   str     resource id, e.g. "Machining#2"
case      int     part id; -1 for machine-level events
activity  str     station name for part events, "Breakdown" for machine events
event     str     start | complete | scrap | depart | fail | repaired

Event semantics
---------------
start     a machine begins processing a part
complete  processing has finished (this interval may CONTAIN repair time)
scrap     the completed part was scrapped and left the line here
depart    the part left this station into the next buffer (or out of the line);
          ``depart - complete`` is blocked time
fail      the machine broke down mid-operation
repaired  the machine is operating again
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

FIELDS = ("time", "station", "machine", "case", "activity", "event")
PART_EVENTS = ("start", "complete", "scrap", "depart")
MACHINE_EVENTS = ("fail", "repaired")


@dataclass
class Event:
    time: float
    station: str
    machine: str
    case: int
    activity: str
    event: str


class EventLog:
    """An ordered list of events, with CSV round-tripping."""

    def __init__(self, events: Optional[Iterable[Event]] = None):
        self.events: List[Event] = list(events or [])

    # -- building ----------------------------------------------------------
    def add(self, time: float, station: str, machine: str, case: int,
            activity: str, event: str) -> None:
        if event not in PART_EVENTS + MACHINE_EVENTS:
            raise ValueError(f"unknown event kind: {event!r}")
        self.events.append(Event(float(time), station, machine, int(case),
                                 activity, event))

    def __len__(self) -> int:
        return len(self.events)

    def __iter__(self):
        return iter(self.events)

    # -- views -------------------------------------------------------------
    @property
    def horizon(self) -> float:
        return max((e.time for e in self.events), default=0.0)

    def stations(self) -> List[str]:
        """Station names in order of first appearance."""
        seen: List[str] = []
        for e in self.events:
            if e.event in PART_EVENTS and e.station not in seen:
                seen.append(e.station)
        return seen

    def machines(self, station: Optional[str] = None) -> List[str]:
        seen: List[str] = []
        for e in self.events:
            if station is not None and e.station != station:
                continue
            if e.machine and e.machine not in seen:
                seen.append(e.machine)
        return sorted(seen)

    def window(self, start: float, end: Optional[float] = None) -> "EventLog":
        """Events in [start, end).  Used to apply a warm-up or to cut the log
        down to N days of observation."""
        return EventLog(e for e in self.events
                        if e.time >= start and (end is None or e.time < end))

    def slice_days(self, days: float, minutes_per_day: float = 1440.0,
                   warmup: float = 0.0) -> "EventLog":
        return self.window(warmup, warmup + days * minutes_per_day)

    # -- persistence -------------------------------------------------------
    def to_csv(self, path: str) -> None:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(FIELDS)
            for e in self.events:
                w.writerow([f"{e.time:.6f}", e.station, e.machine, e.case,
                            e.activity, e.event])

    @staticmethod
    def from_csv(path: str) -> "EventLog":
        log = EventLog()
        with open(path, newline="", encoding="utf-8") as fh:
            r = csv.DictReader(fh)
            missing = set(FIELDS) - set(r.fieldnames or [])
            if missing:
                raise ValueError(f"event log is missing column(s): {sorted(missing)}")
            for row in r:
                log.add(float(row["time"]), row["station"], row["machine"],
                        int(row["case"]), row["activity"], row["event"])
        log.events.sort(key=lambda e: e.time)
        return log


# ─── KPIs measured from the log alone ──────────────────────────────────────
def observed_kpis(log: EventLog, warmup: float = 0.0,
                  end: Optional[float] = None) -> Dict[str, float]:
    """KPIs computed from the log only - the "measured reality" the checker
    compares a twin against.  No model assumptions are used.

    ``throughput_per_hr`` counts parts departing the LAST station; flow time is
    measured for parts whose first start and final departure both fall inside
    the window, so partially observed parts do not bias it downward.
    """
    evs = [e for e in log.events if e.time >= warmup and (end is None or e.time < end)]
    if not evs:
        return {"throughput_per_hr": 0.0, "good_parts": 0, "scrapped_parts": 0,
                "avg_flow_time_min": float("nan"), "avg_wip": 0.0,
                "observed_minutes": 0.0}
    t0 = warmup
    t1 = end if end is not None else max(e.time for e in evs)
    window = max(t1 - t0, 1e-9)

    order = log.stations()
    last = order[-1] if order else None

    good = sum(1 for e in evs if e.event == "depart" and e.station == last)
    scrapped = sum(1 for e in evs if e.event == "scrap")

    first_start: Dict[int, float] = {}
    last_depart: Dict[int, float] = {}
    for e in evs:
        if e.case < 0:
            continue
        if e.event == "start" and e.case not in first_start:
            first_start[e.case] = e.time
        if e.event == "depart" and e.station == last:
            last_depart[e.case] = e.time
    flows = [last_depart[c] - first_start[c] for c in last_depart
             if c in first_start and last_depart[c] >= first_start[c]]

    # Average WIP by Little's law complement: time-weighted count of parts that
    # have started but not yet left (departed from the last station or scrapped).
    leave: Dict[int, float] = dict(last_depart)
    for e in evs:
        if e.event == "scrap" and e.case >= 0:
            leave.setdefault(e.case, e.time)
    area = 0.0
    for c, t_in in first_start.items():
        t_out = leave.get(c, t1)
        area += max(0.0, min(t_out, t1) - max(t_in, t0))
    avg_wip = area / window

    return {
        "throughput_per_hr": good / window * 60.0,
        "good_parts": good,
        "scrapped_parts": scrapped,
        "avg_flow_time_min": (sum(flows) / len(flows)) if flows else float("nan"),
        "avg_wip": avg_wip,
        "observed_minutes": window,
    }


def summary_rows(log: EventLog) -> List[Dict[str, object]]:
    """Per-station event counts, for display."""
    rows = []
    for st in log.stations():
        rows.append({
            "station": st,
            "machines": len([m for m in log.machines(st) if m]),
            "starts": sum(1 for e in log if e.station == st and e.event == "start"),
            "completes": sum(1 for e in log if e.station == st and e.event == "complete"),
            "scraps": sum(1 for e in log if e.station == st and e.event == "scrap"),
            "failures": sum(1 for e in log if e.station == st and e.event == "fail"),
        })
    return rows


def intervals(log: EventLog, station: str, machine: str,
              a: str = "start", b: str = "complete") -> List[Sequence[float]]:
    """Pair up ``a`` and ``b`` events of one machine into (t_a, t_b, case)
    intervals.  Events are matched in order, which is correct because a machine
    processes one part at a time."""
    open_evs: List[Event] = []
    out: List[Sequence[float]] = []
    for e in log:
        if e.station != station or e.machine != machine:
            continue
        if e.event == a:
            open_evs.append(e)
        elif e.event == b and open_evs:
            s = open_evs.pop(0)
            out.append((s.time, e.time, s.case))
    return out
