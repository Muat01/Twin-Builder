"""
Twin Builder - the intermediate representation (IR) of a production line twin.

Design rule (orthogonalisation)
-------------------------------
A twin is described by TWO separable parts:

1. STRUCTURE - how many stations, in which order, how many machines each, how
   big the buffers are, which stations can break down.  This is what a text
   description (or a language model) can plausibly supply.
2. PARAMETERS - mean processing time, its coefficient of variation, MTBF, MTTR
   and scrap rate.  These are numbers that must be FITTED to observed data;
   a text description almost never contains them reliably.

The IR therefore allows every parameter to be ``None`` ("unknown, to be
fitted").  ``LineSpec.is_complete()`` reports whether a spec can be simulated.

The IR is deliberately NOT free-form simulation code.  It is an interconnection
of one pre-validated library component (``StationSpec``, a serial station with a
finite input buffer, parallel identical machines, breakdowns and scrap) whose
semantics are implemented once in ``sim.py`` and tested once in
``tests/test_sim.py``.  A proposer - rule-based or LLM - can only choose
components and fill slots; it can never inject behaviour.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional

# Plausibility envelope used by the static checker.  These are deliberately wide:
# they are meant to catch unit mistakes and nonsense, not to encode a "right"
# answer.
LIMITS: Dict[str, tuple] = {
    "machines": (1, 20),
    "buffer_size": (0, 500),
    "mean_time": (0.01, 600.0),      # minutes per part
    "cv": (0.0, 3.0),                # 0 is allowed (deterministic)
    "mtbf": (1.0, 1_000_000.0),      # minutes of OPERATING time
    "mttr": (0.0, 10_000.0),         # minutes
    "scrap_rate": (0.0, 1.0),        # probability
}

PARAMETER_FIELDS = ("mean_time", "cv", "mtbf", "mttr", "scrap_rate")
STRUCTURE_FIELDS = ("name", "machines", "buffer_size", "can_fail")


@dataclass(frozen=True)
class StationSpec:
    """One serial station: the only component type in the library.

    ``mtbf is None`` together with ``can_fail is False`` means the station never
    breaks down.  ``can_fail is True`` with ``mtbf is None`` means "this station
    does break down, but we do not know the rate yet" - a structure/parameter
    split that the calibrator fills in.
    """

    name: str
    machines: int = 1
    buffer_size: int = 5
    can_fail: bool = False
    mean_time: Optional[float] = None
    cv: Optional[float] = None
    mtbf: Optional[float] = None
    mttr: Optional[float] = None
    scrap_rate: Optional[float] = None

    # -- introspection -----------------------------------------------------
    def missing(self) -> List[str]:
        """Parameter slots that still have to be fitted before simulating."""
        out = []
        for f in ("mean_time", "cv", "scrap_rate"):
            if getattr(self, f) is None:
                out.append(f)
        if self.can_fail:
            for f in ("mtbf", "mttr"):
                if getattr(self, f) is None:
                    out.append(f)
        return out

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "name": self.name,
            "machines": self.machines,
            "buffer_size": self.buffer_size,
            "can_fail": self.can_fail,
        }
        for f in PARAMETER_FIELDS:
            v = getattr(self, f)
            if v is not None:
                d[f] = v
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "StationSpec":
        if not isinstance(d, dict):
            raise TypeError(f"station must be an object, got {type(d).__name__}")
        unknown = set(d) - set(STRUCTURE_FIELDS) - set(PARAMETER_FIELDS)
        if unknown:
            raise ValueError(f"unknown station field(s): {sorted(unknown)}")
        if "name" not in d:
            raise ValueError("station is missing 'name'")
        return StationSpec(
            name=str(d["name"]),
            machines=int(d.get("machines", 1)),
            buffer_size=int(d.get("buffer_size", 5)),
            can_fail=bool(d.get("can_fail", d.get("mtbf") is not None)),
            mean_time=_opt_float(d.get("mean_time")),
            cv=_opt_float(d.get("cv")),
            mtbf=_opt_float(d.get("mtbf")),
            mttr=_opt_float(d.get("mttr")),
            scrap_rate=_opt_float(d.get("scrap_rate")),
        )


@dataclass(frozen=True)
class LineSpec:
    """A serial line: an ordered interconnection of stations."""

    stations: List[StationSpec] = field(default_factory=list)
    name: str = "line"
    time_unit: str = "minute"
    source: str = "unspecified"   # provenance: "text", "llm", "event-log", ...

    # -- introspection -----------------------------------------------------
    def station_names(self) -> List[str]:
        return [s.name for s in self.stations]

    def missing(self) -> Dict[str, List[str]]:
        return {s.name: m for s in self.stations if (m := s.missing())}

    def is_complete(self) -> bool:
        return not self.missing()

    def structure_only(self) -> "LineSpec":
        """Drop every fitted parameter, keep the structure. Used to prove that
        structure alone is not enough."""
        return replace(
            self,
            stations=[
                StationSpec(name=s.name, machines=s.machines,
                            buffer_size=s.buffer_size, can_fail=s.can_fail)
                for s in self.stations
            ],
        )

    def with_parameters(self, params: Dict[str, Dict[str, float]]) -> "LineSpec":
        """Return a copy whose parameter slots are filled from ``params``
        (station name -> {field: value}).  Structure is untouched."""
        out = []
        for s in self.stations:
            p = {k: v for k, v in params.get(s.name, {}).items()
                 if k in PARAMETER_FIELDS and v is not None}
            out.append(replace(s, **p))
        return replace(self, stations=out)

    def bottleneck(self) -> Optional[str]:
        """Station with the lowest effective capacity (parts/min), or None if
        processing times are unknown."""
        best, best_rate = None, None
        for s in self.stations:
            if s.mean_time is None or s.mean_time <= 0:
                return None
            rate = s.machines / s.mean_time
            if s.can_fail and s.mtbf and s.mttr is not None and (s.mtbf + s.mttr) > 0:
                rate *= s.mtbf / (s.mtbf + s.mttr)
            if best_rate is None or rate < best_rate:
                best, best_rate = s.name, rate
        return best

    def capacity_bound_per_hour(self) -> Optional[float]:
        """Upper bound on good parts/hour: the slowest station's availability-
        and yield-adjusted rate.  Used by the checker, never by the model."""
        rates = []
        yield_after = 1.0
        for s in reversed(self.stations):
            if s.mean_time is None or s.mean_time <= 0 or s.scrap_rate is None:
                return None
            yield_after *= (1.0 - s.scrap_rate)
            rate = 60.0 * s.machines / s.mean_time
            if s.can_fail and s.mtbf and s.mttr is not None and (s.mtbf + s.mttr) > 0:
                rate *= s.mtbf / (s.mtbf + s.mttr)
            rates.append(rate * yield_after)
        return min(rates) if rates else None

    # -- serialisation -----------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "time_unit": self.time_unit,
            "source": self.source,
            "stations": [s.to_dict() for s in self.stations],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "LineSpec":
        if not isinstance(d, dict):
            raise TypeError(f"spec must be an object, got {type(d).__name__}")
        unknown = set(d) - {"name", "time_unit", "source", "stations"}
        if unknown:
            raise ValueError(f"unknown spec field(s): {sorted(unknown)}")
        raw = d.get("stations")
        if not isinstance(raw, list):
            raise ValueError("spec is missing a 'stations' list")
        return LineSpec(
            stations=[StationSpec.from_dict(s) for s in raw],
            name=str(d.get("name", "line")),
            time_unit=str(d.get("time_unit", "minute")),
            source=str(d.get("source", "unspecified")),
        )

    @staticmethod
    def from_json(text: str) -> "LineSpec":
        return LineSpec.from_dict(json.loads(text))


def _opt_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, bool):
        raise TypeError("expected a number, got a boolean")
    return float(v)


# ─── Reference line (the ground truth of the recovery experiment) ───────────
def reference_line() -> LineSpec:
    """The 4-station line from `production-line-simulation-simpy`.

    This is the GROUND TRUTH used throughout: Twin Builder never sees these
    numbers, it only sees an event log generated from them, and is judged on how
    well it recovers them.  The values are illustrative, not measured in a real
    factory.
    """
    return LineSpec(
        name="reference 4-station line",
        source="ground-truth",
        stations=[
            StationSpec("Cutting",    machines=1, buffer_size=5, can_fail=True,
                        mean_time=2.0, cv=0.25, mtbf=400.0, mttr=10.0, scrap_rate=0.005),
            StationSpec("Machining",  machines=2, buffer_size=5, can_fail=True,
                        mean_time=6.0, cv=0.25, mtbf=180.0, mttr=25.0, scrap_rate=0.02),
            StationSpec("Assembly",   machines=1, buffer_size=5, can_fail=True,
                        mean_time=2.6, cv=0.25, mtbf=300.0, mttr=12.0, scrap_rate=0.01),
            StationSpec("Inspection", machines=1, buffer_size=5, can_fail=False,
                        mean_time=2.2, cv=0.25, scrap_rate=0.03),
        ],
    )
