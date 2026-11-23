"""
Twin Builder - the offline proposer: plain text -> structure spec.

This is the built-in alternative to a language model, and it runs with no
network and no API key.  It recognises a documented, deliberately narrow set of
phrasings; anything it cannot parse it leaves unset rather than guessing, so the
checker and the calibrator can see the gap.

Recognised phrasings
--------------------
Sequence     "cutting -> machining -> assembly"; "stations in series: cutting,
             then machining, then assembly"; a numbered or comma list
Machines     "with two machines", "3 parallel machines", "machines: 2"
Buffers      "buffers hold five parts", "buffer of 10", "buffer size 5"
Breakdowns   "machining breaks down", "inspection never fails", "cutting and
             assembly are subject to breakdowns", "the others break down"
Parameters   "takes 6 minutes", "about 150 seconds per part", "2% scrap"

Known limits (by design, not by accident)
-----------------------------------------
* Serial lines only: no routing, rework loops or parallel branches.
* Station qualifiers are taken from the sequence clause and from any later
  sentence that mentions exactly one station, so "machining and assembly each
  have two machines" assigns nothing and is reported as a note.
* Numbers found in the text are recorded in ``ParseResult.text_parameters`` and
  NOT put into the spec.  A description is a reliable source for structure and
  an unreliable source for numbers; ``experiments.py`` measures what trusting
  them costs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from spec import LineSpec, StationSpec

NUMBER_WORDS: Dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "a": 1, "an": 1, "single": 1, "no": 0,
}

_NUM = r"(\d+(?:\.\d+)?|" + "|".join(NUMBER_WORDS) + r")"
_ARROW = re.compile(r"->|-->|→|=>")
_LIST_SPLIT = re.compile(r"\bthen\b|;|,|\band\s+finally\b", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_QUALIFIER = re.compile(
    r"\b(with|which|that|has|have|having|uses|using|runs|takes|needs|about|"
    r"around|approximately|where|at|is|are|of)\b", re.I)
_NOISE = re.compile(
    r"^(the|a|an|and|finally|first|next|lastly|after\s+that|followed\s+by|"
    r"station|stations|step|steps|stage|stages)\b", re.I)
_STATION_WORDS = re.compile(
    r"\b(station|stations|step|steps|stage|stages|operation|operations)\b", re.I)
_NO_FAIL = re.compile(
    r"(never\s+(?:fail|fails|break|breaks|breaks?\s*down)|"
    r"does\s+not\s+(?:fail|break)|do\s+not\s+(?:fail|break)|"
    r"no\s+breakdowns?|not\s+subject\s+to\s+breakdowns?|"
    r"is\s+reliable|are\s+reliable|without\s+breakdowns?)", re.I)
_FAIL = re.compile(
    r"(breaks?\s*down|break\s+down|broke\s+down|fails?\b|failures?|"
    r"breakdowns?|unreliable|subject\s+to\s+breakdowns?|mtbf)", re.I)
_OTHERS = re.compile(r"\b(the\s+)?(others?|rest|remaining|remainder)\b", re.I)


@dataclass
class ParseResult:
    spec: LineSpec
    text_parameters: Dict[str, Dict[str, float]] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def structure_only(self) -> LineSpec:
        return self.spec.structure_only()

    def with_text_parameters(self) -> LineSpec:
        """The spec with whatever numbers the text supplied - on purpose a bad
        idea, kept so the experiment can measure how bad."""
        return self.spec.with_parameters(self.text_parameters)


# ─── small helpers ─────────────────────────────────────────────────────────
def _to_number(token: str) -> Optional[float]:
    t = token.strip().lower()
    if t in NUMBER_WORDS:
        return float(NUMBER_WORDS[t])
    try:
        return float(t)
    except ValueError:
        return None


def _find(pattern: str, text: str) -> Optional[float]:
    m = re.search(pattern, text, re.I)
    return _to_number(m.group(1)) if m else None


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENTENCE.split(text.strip()) if s.strip()]


def _clean_name(raw: str) -> str:
    s = raw.split(".")[0]                             # names never span sentences
    s = s.strip().strip(":;,()[]")
    s = re.sub(r"^\d+[.)]\s*", "", s)
    while True:
        new = _NOISE.sub("", s).strip()
        if new == s:
            break
        s = new
    s = _QUALIFIER.split(s)[0]
    s = _STATION_WORDS.sub("", s)
    s = re.sub(r"\s+", " ", s).strip(" .:;,-!?")
    # A station name has to be a word: punctuation or bare digits are noise.
    if len(s) < 2 or not re.search(r"[A-Za-z]", s):
        return ""
    return " ".join(w if w.isupper() else w.capitalize() for w in s.split())


def _sequence_clause(text: str) -> str:
    """The part of the text that states the station sequence."""
    sents = _sentences(text)
    for s in sents:
        if _ARROW.search(s):
            return s
    for s in sents:
        m = re.search(r"\b(?:in\s+series|in\s+order|sequence|line|flow|route|"
                      r"stations?|steps?|stages?)\b[^:]*:", s, re.I)
        if m:
            return s[m.end():]
    return sents[0] if sents else text


def _sequence_names(text: str) -> List[str]:
    clause = _sequence_clause(text)
    chunks = (_ARROW.split(clause) if _ARROW.search(clause)
              else _LIST_SPLIT.split(clause))
    out: List[str] = []
    for c in chunks:
        n = _clean_name(c)
        if n and n.lower() not in ("each", "every", "all", "both"):
            out.append(n)
    return out


def _station_segment(text: str, station: str, others: List[str]) -> str:
    """Text that describes one station: its slice of the sequence clause, plus
    any later sentence that mentions this station and no other."""
    pieces: List[str] = []
    clause = _sequence_clause(text)
    m = re.search(re.escape(station), clause, re.I)
    if m:
        rest = clause[m.end():]
        cut = _ARROW.search(rest) or _LIST_SPLIT.search(rest)
        pieces.append(station + rest[:cut.start() if cut else len(rest)])

    for sent in _sentences(text):
        if sent == clause or not re.search(re.escape(station), sent, re.I):
            continue
        if any(o != station and re.search(re.escape(o), sent, re.I) for o in others):
            continue
        pieces.append(sent)
    return " || ".join(pieces) if pieces else station


# ─── the parser ────────────────────────────────────────────────────────────
def parse(text: str, name: str = "described line") -> ParseResult:
    """Parse a description into a structure spec plus any numbers it mentions."""
    if not text or not text.strip():
        raise ValueError("the description is empty")

    notes: List[str] = []
    names = _sequence_names(text)
    if not names:
        raise ValueError(
            "no station sequence found; write the stations as 'A -> B -> C' or "
            "'stations in series: A, then B, then C'")

    seen, uniq = set(), []
    for n in names:
        key = n.lower()
        if key in seen:
            notes.append(f"'{n}' was mentioned more than once; kept once")
            continue
        seen.add(key)
        uniq.append(n)
    names = uniq

    default_buffer = _find(rf"buffers?\s+(?:of|hold|holds|size|capacity|are)?\s*"
                           rf"(?:up\s+to\s+)?{_NUM}", text)
    if default_buffer is None:
        default_buffer = _find(rf"{_NUM}\s*-?\s*part\s+buffers?", text)
    if default_buffer is None:
        default_buffer = 5.0
        notes.append("no buffer size stated; assumed 5 parts per buffer")

    mentions_failure = bool(_FAIL.search(text) or _NO_FAIL.search(text))
    if not mentions_failure:
        notes.append("the description says nothing about breakdowns; assumed none")

    segments = {n: _station_segment(text, n, names) for n in names}
    fail_flags: Dict[str, Optional[bool]] = {}
    for n in names:
        seg = segments[n]
        if _NO_FAIL.search(seg):
            fail_flags[n] = False
        elif _FAIL.search(seg):
            fail_flags[n] = True
        else:
            fail_flags[n] = _failure_from_lists(text, n, names)

    others_rule = _others_failure_rule(text, names)
    if others_rule is not None:
        unresolved = [n for n in names if fail_flags[n] is None]
        for n in unresolved:
            fail_flags[n] = others_rule
        if unresolved:
            notes.append(
                f"'the others' was read as {'breaking down' if others_rule else 'reliable'}"
                f" and applied to: {', '.join(unresolved)}")

    stations: List[StationSpec] = []
    text_params: Dict[str, Dict[str, float]] = {}
    for n in names:
        seg = segments[n]
        machines = _find(rf"{_NUM}\s+(?:\w+\s+){{0,2}}?(?:parallel\s+)?"
                         rf"(?:machines?|cells?|units?|robots?|presses|lathes|"
                         rf"spindles?|operators?)", seg)
        if machines is None:
            machines = _find(rf"(?:machines?|units?)\s*[:=]\s*{_NUM}", seg)
        buf = _find(rf"buffer\s*(?:of|size|capacity)?\s*[:=]?\s*{_NUM}", seg)

        stations.append(StationSpec(
            name=n,
            machines=int(machines) if machines and machines >= 1 else 1,
            buffer_size=int(buf if buf is not None else default_buffer),
            can_fail=bool(fail_flags[n]),
        ))

        p: Dict[str, float] = {}
        t = _find(rf"{_NUM}\s*(?:minutes?|mins?)\b", seg)
        if t is None:
            secs = _find(rf"{_NUM}\s*(?:seconds?|secs?)\b", seg)
            if secs is not None:
                t = secs / 60.0
                notes.append(f"{n}: a time given in seconds was converted to minutes")
        if t is not None:
            p["mean_time"] = t
        sc = _find(rf"{_NUM}\s*%\s*(?:scrap|reject|defect|loss)", seg)
        if sc is None:
            sc = _find(rf"(?:scrap|reject|defect)\w*\s*(?:rate)?\s*"
                       rf"(?:of|is|=|at)?\s*{_NUM}\s*%", seg)
        if sc is not None:
            p["scrap_rate"] = sc / 100.0
        if p:
            text_params[n] = p

    for st_name, vals in _shared_sentence_parameters(text, names).items():
        for key, val in vals.items():
            text_params.setdefault(st_name, {}).setdefault(key, val)

    if text_params:
        notes.append(
            f"the description supplied {sum(len(v) for v in text_params.values())} "
            "parameter value(s); they are recorded but not put into the spec - "
            "fit them from the event log instead")

    return ParseResult(spec=LineSpec(stations=stations, name=name, source="text"),
                       text_parameters=text_params, notes=notes)


def _shared_sentence_parameters(text: str, names: List[str]
                                ) -> Dict[str, Dict[str, float]]:
    """Read a sentence that gives numbers for several stations at once, such as
    "cutting takes 2 minutes, machining 6 minutes and inspection 2 minutes".

    Such a sentence is excluded from the per-station segments (it mentions more
    than one station, so it would leak), but it is a common way to write cycle
    times down, so it gets its own pass: each station claims the slice of the
    sentence from its own name up to the next station's name.
    """
    found: Dict[str, Dict[str, float]] = {}
    for sent in _sentences(text):
        hits = []
        for n in names:
            m = re.search(re.escape(n), sent, re.I)
            if m:
                hits.append((m.start(), n))
        if len(hits) < 2:
            continue                      # single-station sentences: already done
        hits.sort()
        for i, (pos, n) in enumerate(hits):
            end = hits[i + 1][0] if i + 1 < len(hits) else len(sent)
            slice_ = sent[pos:end]
            p: Dict[str, float] = {}
            t = _find(rf"{_NUM}\s*(?:minutes?|mins?)\b", slice_)
            if t is None:
                secs = _find(rf"{_NUM}\s*(?:seconds?|secs?)\b", slice_)
                if secs is not None:
                    t = secs / 60.0
            if t is not None:
                p["mean_time"] = t
            sc = _find(rf"{_NUM}\s*%\s*(?:scrap|reject|defect|loss)", slice_)
            if sc is None:
                sc = _find(rf"(?:scrap|reject|defect)\w*\s*(?:rate)?\s*"
                           rf"(?:of|is|=|at)?\s*{_NUM}\s*%", slice_)
            if sc is not None:
                p["scrap_rate"] = sc / 100.0
            if p:
                found.setdefault(n, {}).update(p)
    return found


def _failure_from_lists(text: str, station: str, names: List[str]) -> Optional[bool]:
    """Resolve 'cutting, machining and assembly break down' - a sentence that
    names several stations at once."""
    for sent in _sentences(text):
        for clause in re.split(r";|\bbut\b|\bwhile\b|\bwhereas\b", sent, flags=re.I):
            if not re.search(re.escape(station), clause, re.I):
                continue
            named = [n for n in names if re.search(re.escape(n), clause, re.I)]
            if len(named) < 2:
                continue
            if _NO_FAIL.search(clause):
                return False
            if _FAIL.search(clause):
                return True
    return None


def _others_failure_rule(text: str, names: List[str]) -> Optional[bool]:
    """Read 'the others break down' / 'the rest are reliable'."""
    for sent in _sentences(text):
        for clause in re.split(r";|,", sent):
            if not _OTHERS.search(clause):
                continue
            if any(re.search(re.escape(n), clause, re.I) for n in names):
                continue
            if _NO_FAIL.search(clause):
                return False
            if _FAIL.search(clause):
                return True
    return None
