"""
Twin Builder - the executable twin.

One component type (a serial station) implemented once, so that every spec the
proposer can produce has verified semantics:

* Parts flow through the stations in order.  Each station has a finite input
  buffer and ``machines`` parallel identical machines.
* When the next buffer is full the machine is BLOCKED; when its own buffer is
  empty it is STARVED.
* Processing time ~ Gamma(mean, cv).  ``cv == 0`` is deterministic.
* A machine fails after Exp(MTBF) of OPERATING time and is repaired in
  Exp(MTTR).
* A processed part is scrapped with probability ``scrap_rate``.
* Raw material is unlimited, so throughput is set by the bottleneck, breakdowns
  and blocking/starving.

Besides KPIs the simulator can emit an EVENT LOG - the same kind of log an MES
would produce - which is what the discovery and calibration stages consume.
Time unit: minutes.
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional

import simpy

from eventlog import EventLog
from spec import LineSpec, StationSpec

STATES = ("busy", "blocked", "starved", "down")


class Part:
    __slots__ = ("pid", "t_start")

    def __init__(self, pid: int):
        self.pid = pid
        self.t_start: Optional[float] = None


class _Station:
    def __init__(self, env: simpy.Environment, cfg: StationSpec, index: int,
                 line: "_Line"):
        self.env, self.cfg, self.index, self.line = env, cfg, index, line
        self.inbuf = simpy.Store(env, capacity=max(1, cfg.buffer_size))
        self.outbuf: Optional[simpy.Store] = None
        self.time: Dict[str, float] = {s: 0.0 for s in STATES}
        self.failures = 0
        self.processed = 0
        self.scrapped = 0
        for m in range(cfg.machines):
            env.process(self._machine(f"{cfg.name}#{m + 1}"))

    # -- helpers -----------------------------------------------------------
    def _acc(self, state: str, t0: float, t1: float) -> None:
        t0 = max(t0, self.line.warmup)
        if t1 > t0:
            self.time[state] += t1 - t0

    def _processing_time(self) -> float:
        cv = float(self.cfg.cv or 0.0)
        mean = float(self.cfg.mean_time)
        if cv <= 0.0:                      # deterministic; gamma would divide by 0
            return mean
        shape = 1.0 / (cv * cv)
        return self.line.rng.gammavariate(shape, mean / shape)

    def _time_to_failure(self) -> Optional[float]:
        if not self.cfg.can_fail or not self.cfg.mtbf:
            return None
        return self.line.rng.expovariate(1.0 / self.cfg.mtbf)

    # -- machine process ---------------------------------------------------
    def _machine(self, mid: str):
        env, rng, cfg, log = self.env, self.line.rng, self.cfg, self.line.log
        ttf = self._time_to_failure()
        while True:
            t0 = env.now
            part = yield self.inbuf.get()
            self._acc("starved", t0, env.now)

            if self.index == 0:
                part.t_start = env.now
                self.line.wip += 1
                self.line.started += 1

            if log is not None:
                log.add(env.now, cfg.name, mid, part.pid, cfg.name, "start")

            remaining = self._processing_time()
            while remaining > 0:
                if ttf is not None and ttf <= remaining:
                    t0 = env.now
                    yield env.timeout(ttf)
                    self._acc("busy", t0, env.now)
                    remaining -= ttf
                    if log is not None:
                        log.add(env.now, cfg.name, mid, -1, "Breakdown", "fail")
                    repair = rng.expovariate(1.0 / cfg.mttr) if (cfg.mttr or 0) > 0 else 0.0
                    t0 = env.now
                    yield env.timeout(repair)
                    self._acc("down", t0, env.now)
                    if log is not None:
                        log.add(env.now, cfg.name, mid, -1, "Breakdown", "repaired")
                    if env.now >= self.line.warmup:
                        self.failures += 1
                    ttf = self._time_to_failure()
                else:
                    t0 = env.now
                    yield env.timeout(remaining)
                    self._acc("busy", t0, env.now)
                    if ttf is not None:
                        ttf -= remaining
                    remaining = 0.0

            if env.now >= self.line.warmup:
                self.processed += 1
            if log is not None:
                log.add(env.now, cfg.name, mid, part.pid, cfg.name, "complete")

            if rng.random() < float(cfg.scrap_rate or 0.0):
                self.line.wip -= 1
                if env.now >= self.line.warmup:
                    self.line.scrapped += 1
                    self.scrapped += 1
                if log is not None:
                    log.add(env.now, cfg.name, mid, part.pid, cfg.name, "scrap")
                continue

            if self.outbuf is None:
                self.line.record_exit(part)
                if log is not None:
                    log.add(env.now, cfg.name, mid, part.pid, cfg.name, "depart")
            else:
                t0 = env.now
                yield self.outbuf.put(part)
                self._acc("blocked", t0, env.now)
                if log is not None:
                    log.add(env.now, cfg.name, mid, part.pid, cfg.name, "depart")


class _Line:
    def __init__(self, env: simpy.Environment, spec: LineSpec, warmup: float,
                 seed: int, log: Optional[EventLog]):
        self.env, self.warmup, self.log = env, warmup, log
        self.rng = random.Random(seed)
        self.wip = 0
        self.good = 0
        self.scrapped = 0
        self.started = 0
        self.flow_times: List[float] = []
        self.wip_samples: List[float] = []

        self.stations = [_Station(env, c, i, self) for i, c in enumerate(spec.stations)]
        for a, b in zip(self.stations, self.stations[1:]):
            a.outbuf = b.inbuf

        env.process(self._source())
        env.process(self._wip_monitor())

    def _source(self):
        pid = 0
        first = self.stations[0].inbuf
        while True:
            yield first.put(Part(pid))
            pid += 1

    def _wip_monitor(self):
        while True:
            yield self.env.timeout(1.0)
            if self.env.now >= self.warmup:
                self.wip_samples.append(self.wip)

    def record_exit(self, part: Part) -> None:
        self.wip -= 1
        if self.env.now >= self.warmup:
            self.good += 1
            self.flow_times.append(self.env.now - part.t_start)


# ─── Public API ────────────────────────────────────────────────────────────
def run(spec: LineSpec, sim_time: float = 9600.0, warmup: float = 960.0,
        seed: int = 1, collect_log: bool = False) -> dict:
    """Run one replication of ``spec``.

    Returns a dict of KPIs; when ``collect_log`` is true the key ``"log"``
    holds an :class:`EventLog` covering the WHOLE run (warm-up included, so the
    consumer chooses its own warm-up).
    """
    missing = spec.missing()
    if missing:
        raise ValueError(
            "cannot simulate an incomplete spec; unfitted parameters: "
            + ", ".join(f"{k}: {', '.join(v)}" for k, v in missing.items()))
    if sim_time <= warmup:
        raise ValueError("sim_time must be greater than warmup")

    env = simpy.Environment()
    log = EventLog() if collect_log else None
    line = _Line(env, spec, warmup, seed, log)
    env.run(until=sim_time)

    window = sim_time - warmup
    out = {
        "throughput_per_hr": line.good / window * 60.0,
        "good_parts": line.good,
        "scrapped_parts": line.scrapped,
        "started_parts": line.started,
        "avg_wip": (sum(line.wip_samples) / len(line.wip_samples)) if line.wip_samples else 0.0,
        "avg_flow_time_min": (sum(line.flow_times) / len(line.flow_times))
                             if line.flow_times else float("nan"),
        "sim_time": sim_time,
        "warmup": warmup,
        "seed": seed,
        "stations": {},
    }
    for st in line.stations:
        total = sum(st.time.values()) or 1.0
        out["stations"][st.cfg.name] = {
            **{f"{k}_pct": 100.0 * v / total for k, v in st.time.items()},
            "failures": st.failures,
            "processed": st.processed,
            "scrapped": st.scrapped,
        }
    if log is not None:
        out["log"] = log
    return out


def run_replications(spec: LineSpec, seeds: List[int], sim_time: float = 9600.0,
                     warmup: float = 960.0) -> List[dict]:
    return [run(spec, sim_time=sim_time, warmup=warmup, seed=s) for s in seeds]


def mean_kpis(results: List[dict]) -> Dict[str, float]:
    """Average the scalar KPIs of several replications."""
    keys = ("throughput_per_hr", "avg_wip", "avg_flow_time_min",
            "good_parts", "scrapped_parts")
    n = len(results)
    if n == 0:
        raise ValueError("no results to average")
    return {k: sum(r[k] for r in results) / n for k in keys}
