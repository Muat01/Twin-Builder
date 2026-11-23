"""
Twin Builder - the optional language-model proposer, and the error injector used
to measure the checker.

Two separate things live here.

1. ``LLMProposer`` turns a description into a spec by asking an
   OpenAI-compatible chat endpoint for the IR as JSON.  It is optional: the
   project works end to end with the rule-based parser and no network.  The
   model is confined to filling the fields of a pre-validated component library;
   it never emits simulation code, so a hallucination can only ever be a wrong
   NUMBER or a wrong STRUCTURE - never wrong behaviour.  Everything it returns
   goes through ``LineSpec.from_dict`` (which rejects unknown fields) and then
   through the checker.

   HONEST LIMITATION: in this repository the proposer has only ever been
   exercised against a stubbed transport in ``tests/test_llm.py``.  No live model
   was called, so the repository reports no accuracy figures for any real LLM.

2. ``inject`` deliberately corrupts a correct spec in ways that proposers - human
   or model - actually get wrong.  This is how the checker is measured without
   needing a live model: the error classes are fixed and known, so the catch
   rate of each checker tier is a reproducible number rather than an anecdote.
"""
from __future__ import annotations

import json
import os
import random
import urllib.error
import urllib.request
from dataclasses import replace
from typing import Callable, Dict, List, Optional, Tuple

from spec import LineSpec, StationSpec

# ─── 1. the optional LLM proposer ──────────────────────────────────────────
SCHEMA_PROMPT = """\
You convert a description of a production line into JSON.

Return ONLY a JSON object with this shape:
{"name": str, "time_unit": "minute", "stations": [
  {"name": str, "machines": int, "buffer_size": int, "can_fail": bool}
]}

Rules:
- "stations" must be in the order parts visit them.
- "machines" is the number of identical parallel machines at that station.
- "buffer_size" is the capacity of that station's INPUT buffer, in parts.
- "can_fail" is true only if the description says the station breaks down.
- Describe STRUCTURE ONLY. Do not output processing times, MTBF, MTTR or scrap
  rates: those are measured from data, not read from text.
- No prose, no code fences, no explanation.
"""


class LLMUnavailable(RuntimeError):
    """Raised when no endpoint is configured or the endpoint cannot be reached."""


class LLMProposer:
    """Minimal OpenAI-compatible chat client (stdlib only).

    Configuration comes from the environment so no secret is ever stored in the
    repository: ``LLM_API_KEY``, ``LLM_BASE_URL`` (default
    ``https://api.openai.com/v1``) and ``LLM_MODEL``.
    """

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None,
                 model: Optional[str] = None, timeout: float = 60.0,
                 transport: Optional[Callable[[str, dict, dict], dict]] = None):
        self.api_key = api_key or os.environ.get("LLM_API_KEY")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL")
                         or "https://api.openai.com/v1").rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL") or "gpt-4o-mini"
        self.timeout = timeout
        # ``self._http`` is a bound method, so a fresh object is created on every
        # attribute access; comparing transports by identity would always report
        # "a custom transport is installed". Record the fact explicitly instead.
        self._uses_http = transport is None
        self._transport = transport or self._http

    @property
    def available(self) -> bool:
        """True when a call can actually be made: either a key is configured for
        the real endpoint, or a test transport has been injected."""
        return bool(self.api_key) or not self._uses_http

    # -- transport ---------------------------------------------------------
    def _http(self, url: str, payload: dict, headers: dict) -> dict:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise LLMUnavailable(f"could not reach {self.base_url}: {exc}") from exc

    # -- use ---------------------------------------------------------------
    def propose(self, description: str, name: str = "proposed line") -> LineSpec:
        """Ask the model for a STRUCTURE spec. Raises on anything unusable."""
        if not self.available:
            raise LLMUnavailable(
                "no LLM endpoint configured; set LLM_API_KEY (and optionally "
                "LLM_BASE_URL and LLM_MODEL), or use the built-in parser")
        data = self._transport(
            f"{self.base_url}/chat/completions",
            {"model": self.model, "temperature": 0,
             "messages": [{"role": "system", "content": SCHEMA_PROMPT},
                          {"role": "user", "content": description}]},
            {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMUnavailable(f"unexpected response shape: {exc}") from exc
        return parse_llm_json(content, name=name)


def parse_llm_json(content: str, name: str = "proposed line") -> LineSpec:
    """Turn a model's reply into a spec, tolerating code fences but nothing else.

    Any unknown field, wrong type or stray parameter is a hard error: the IR is
    the contract, and silently dropping what the model said would hide exactly
    the mistakes the checker exists to surface.
    """
    text = content.strip()
    if text.startswith("```"):
        text = text.split("```")[1] if text.count("```") >= 2 else text[3:]
        if text.lstrip().lower().startswith("json"):
            text = text.lstrip()[4:]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise LLMUnavailable("the reply contained no JSON object")
    try:
        raw = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise LLMUnavailable(f"the reply was not valid JSON: {exc}") from exc
    spec = LineSpec.from_dict(raw)
    return replace(spec, name=spec.name or name, source="llm")


# ─── 2. the error injector ─────────────────────────────────────────────────
def _set(spec: LineSpec, index: int, **kw) -> LineSpec:
    sts = list(spec.stations)
    sts[index] = replace(sts[index], **kw)
    return replace(spec, stations=sts)


def _pick(spec: LineSpec, rng: random.Random,
          predicate: Optional[Callable[[StationSpec], bool]] = None) -> int:
    idx = [i for i, s in enumerate(spec.stations)
           if predicate is None or predicate(s)]
    if not idx:
        raise ValueError("no station in this spec can carry that error")
    return rng.choice(idx)


def _order_swap(spec: LineSpec, rng: random.Random) -> Tuple[LineSpec, str]:
    if len(spec.stations) < 2:
        raise ValueError("need at least two stations")
    i = rng.randrange(len(spec.stations) - 1)
    sts = list(spec.stations)
    sts[i], sts[i + 1] = sts[i + 1], sts[i]
    return replace(spec, stations=sts), f"swapped {sts[i + 1].name} and {sts[i].name}"


def _station_dropped(spec: LineSpec, rng: random.Random) -> Tuple[LineSpec, str]:
    if len(spec.stations) < 2:
        raise ValueError("need at least two stations")
    i = rng.randrange(len(spec.stations))
    sts = list(spec.stations)
    gone = sts.pop(i)
    return replace(spec, stations=sts), f"dropped {gone.name}"


def _station_invented(spec: LineSpec, rng: random.Random) -> Tuple[LineSpec, str]:
    i = rng.randrange(len(spec.stations) + 1)
    model = spec.stations[min(i, len(spec.stations) - 1)]
    new = StationSpec(name="Deburring", machines=1, buffer_size=model.buffer_size,
                      can_fail=False, mean_time=model.mean_time,
                      cv=model.cv, scrap_rate=0.0)
    sts = list(spec.stations)
    sts.insert(i, new)
    return replace(spec, stations=sts), f"invented a 'Deburring' station at position {i + 1}"


def _machine_count(spec: LineSpec, rng: random.Random) -> Tuple[LineSpec, str]:
    i = _pick(spec, rng)
    old = spec.stations[i].machines
    new = 1 if old > 1 else 2
    return _set(spec, i, machines=new), f"{spec.stations[i].name}: machines {old} -> {new}"


def _buffer_size(spec: LineSpec, rng: random.Random) -> Tuple[LineSpec, str]:
    i = _pick(spec, rng)
    old = spec.stations[i].buffer_size
    return _set(spec, i, buffer_size=old * 10), \
        f"{spec.stations[i].name}: buffer {old} -> {old * 10}"


def _unit_seconds_as_minutes(spec: LineSpec, rng: random.Random) -> Tuple[LineSpec, str]:
    i = _pick(spec, rng, lambda s: s.mean_time is not None)
    old = spec.stations[i].mean_time
    return _set(spec, i, mean_time=old * 60.0), \
        f"{spec.stations[i].name}: mean_time {old:g} -> {old * 60:g} (seconds read as minutes)"


def _unit_minutes_as_seconds(spec: LineSpec, rng: random.Random) -> Tuple[LineSpec, str]:
    i = _pick(spec, rng, lambda s: s.mean_time is not None)
    old = spec.stations[i].mean_time
    return _set(spec, i, mean_time=old / 60.0), \
        f"{spec.stations[i].name}: mean_time {old:g} -> {old / 60:g} (minutes read as seconds)"


def _mean_time_doubled(spec: LineSpec, rng: random.Random) -> Tuple[LineSpec, str]:
    i = _pick(spec, rng, lambda s: s.mean_time is not None)
    old = spec.stations[i].mean_time
    return _set(spec, i, mean_time=old * 2.0), \
        f"{spec.stations[i].name}: mean_time {old:g} -> {old * 2:g}"


def _cv_zero(spec: LineSpec, rng: random.Random) -> Tuple[LineSpec, str]:
    i = _pick(spec, rng, lambda s: s.cv is not None)
    return _set(spec, i, cv=0.0), f"{spec.stations[i].name}: cv -> 0 (deterministic)"


def _cv_negative(spec: LineSpec, rng: random.Random) -> Tuple[LineSpec, str]:
    i = _pick(spec, rng, lambda s: s.cv is not None)
    return _set(spec, i, cv=-0.25), f"{spec.stations[i].name}: cv -> -0.25"


def _scrap_percent(spec: LineSpec, rng: random.Random) -> Tuple[LineSpec, str]:
    i = _pick(spec, rng, lambda s: s.scrap_rate is not None)
    old = spec.stations[i].scrap_rate
    return _set(spec, i, scrap_rate=old * 100.0), \
        f"{spec.stations[i].name}: scrap_rate {old:g} -> {old * 100:g} (percent as probability)"


def _mtbf_mttr_swapped(spec: LineSpec, rng: random.Random) -> Tuple[LineSpec, str]:
    i = _pick(spec, rng, lambda s: s.mtbf is not None and s.mttr is not None)
    s = spec.stations[i]
    return _set(spec, i, mtbf=s.mttr, mttr=s.mtbf), f"{s.name}: MTBF and MTTR swapped"


def _negative_time(spec: LineSpec, rng: random.Random) -> Tuple[LineSpec, str]:
    i = _pick(spec, rng, lambda s: s.mean_time is not None)
    return _set(spec, i, mean_time=-2.0), f"{spec.stations[i].name}: mean_time -> -2"


def _duplicate_name(spec: LineSpec, rng: random.Random) -> Tuple[LineSpec, str]:
    if len(spec.stations) < 2:
        raise ValueError("need at least two stations")
    i = rng.randrange(1, len(spec.stations))
    return _set(spec, i, name=spec.stations[0].name), \
        f"station {i + 1} renamed to '{spec.stations[0].name}' (duplicate)"


#: Error classes, grouped by what a proposer got wrong.  "structural" errors are
#: about the shape of the line, "parametric" ones about its numbers.
ERROR_CLASSES: Dict[str, Dict[str, object]] = {
    "order_swap":              {"kind": "structural", "fn": _order_swap},
    "station_dropped":         {"kind": "structural", "fn": _station_dropped},
    "station_invented":        {"kind": "structural", "fn": _station_invented},
    "machine_count":           {"kind": "structural", "fn": _machine_count},
    "buffer_size":             {"kind": "structural", "fn": _buffer_size},
    "duplicate_name":          {"kind": "structural", "fn": _duplicate_name},
    "unit_seconds_as_minutes": {"kind": "parametric", "fn": _unit_seconds_as_minutes},
    "unit_minutes_as_seconds": {"kind": "parametric", "fn": _unit_minutes_as_seconds},
    "mean_time_doubled":       {"kind": "parametric", "fn": _mean_time_doubled},
    "cv_zero":                 {"kind": "parametric", "fn": _cv_zero},
    "cv_negative":             {"kind": "parametric", "fn": _cv_negative},
    "scrap_percent":           {"kind": "parametric", "fn": _scrap_percent},
    "mtbf_mttr_swapped":       {"kind": "parametric", "fn": _mtbf_mttr_swapped},
    "negative_time":           {"kind": "parametric", "fn": _negative_time},
}


def inject(spec: LineSpec, kind: str, seed: int = 0) -> Tuple[LineSpec, str]:
    """Return a corrupted copy of ``spec`` and a one-line description of what
    was changed.  Deterministic for a given ``seed``."""
    if kind not in ERROR_CLASSES:
        raise KeyError(f"unknown error class {kind!r}; known: "
                       f"{sorted(ERROR_CLASSES)}")
    fn: Callable[[LineSpec, random.Random], Tuple[LineSpec, str]] = \
        ERROR_CLASSES[kind]["fn"]                      # type: ignore[assignment]
    mutated, note = fn(spec, random.Random(seed))
    return replace(mutated, source=f"injected:{kind}"), note


def error_class_names(kind: Optional[str] = None) -> List[str]:
    return sorted(k for k, v in ERROR_CLASSES.items()
                  if kind is None or v["kind"] == kind)
