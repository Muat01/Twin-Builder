# Twin Builder

[![tests](https://github.com/Muat01/Twin-Builder/actions/workflows/tests.yml/badge.svg)](https://github.com/Muat01/Twin-Builder/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C98A.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-6FA8FF.svg)](https://www.python.org/)

**A description proposes the structure of a production line, an event log fits its
numbers, and an independent checker decides whether the resulting digital twin
may be trusted.**

![pipeline](docs/pipeline.png)

## The problem

Almost every portfolio simulation, mine included, carries the same footnote:
*parameters are illustrative*. The model runs, the charts look convincing, and
nothing in the repository says whether the line it describes behaves like
anything real. A twin whose numbers were chosen by its author can only
illustrate.

The obvious fix is to ask a language model to build the model instead. That
moves the problem rather than solving it: a model is a confident source of
plausible numbers, and a wrong number in a simulation is invisible - the run
still completes and still produces a chart.

Twin Builder separates the two halves of a twin and takes each from where it is
trustworthy:

| | comes from | why |
|---|---|---|
| **Structure** - stations, order, machine counts, which break down | a text description or an LLM | a person can describe a line reliably |
| **Parameters** - cycle time, variability, MTBF, MTTR, scrap | fitted from a recorded event log | text is a poor source for numbers |
| **The verdict** - is this twin usable? | an independent three-tier checker | the proposer cannot grade itself |

The proposer may only fill slots in a pre-validated component library, so a
hallucination can be a wrong number or a wrong shape, never wrong behaviour.
That follows the recommendation in the current LLM-assisted digital-twin
modelling literature: separate structural modelling from parameter fitting, and
restrict the intermediate representation to interconnections of validated
components rather than free-form simulation code.

## What the experiments found

All data is simulated. The "real factory" is a four-station line whose
parameters are illustrative; the twin never sees them, only an event log
generated from them.

### 1. Where parameters come from decides whether the twin is right

![provenance](docs/e3_provenance.png)

Same line, same structure, four sources of parameters:

| parameters from | throughput error | WIP error | checker verdict |
|---|---|---|---|
| the description, with reliability guessed | **+8.05%** | **+15.68%** | rejected |
| fitted from 1 day of log | +4.31% | +1.31% | accepted |
| fitted from 20 days of log | **-0.15%** | -0.10% | accepted |
| description structure + fitted parameters | -0.21% | +0.07% | accepted |

The description was a fair one: it named every station, the machine counts, the
buffer sizes, which stations break down, and the cycle times rounded to the
nearest minute. It still put throughput 8% out and WIP 16% out, because text
almost never carries variability or reliability, and those were guessed. Fitting
the same structure to twenty days of log closes the gap to a fraction of a
percent - and the checker rejected the guessed version on its own, without
being told which arm it was looking at.

### 2. Cycle times are easy to recover; reliability is not

![recovery](docs/e1_parameter_recovery.png)

Mean absolute error of each fitted parameter, over 5 independent factories per
log length:

| days of log | cycle time | cv | scrap rate | MTBF | MTTR | topology exact |
|---|---|---|---|---|---|---|
| 1 | 0.94% | 3.82% | 46.94% | 45.82% | 35.99% | 4/5 |
| 2 | 0.56% | 2.08% | 30.43% | 47.58% | 28.92% | 5/5 |
| 5 | 0.46% | 1.30% | 19.43% | 34.42% | 24.22% | 5/5 |
| 10 | 0.28% | 0.99% | 15.82% | 10.59% | 14.26% | 5/5 |
| 20 | 0.24% | 0.79% | 8.06% | 6.26% | 11.11% | 5/5 |
| 40 | 0.12% | 0.56% | 6.45% | 4.47% | 4.49% | 5/5 |

A single day of production pins cycle times to within 1%, because every part
contributes an observation. The same day leaves MTBF 46% out, because a reliable
station fails only a handful of times - and in one of the five one-day runs a
failing station was never seen to fail at all, so the fitter refused to estimate
its MTBF rather than invent one. **Reliability parameters need roughly twenty
times more observation than cycle times.** That is a planning number for anyone
who intends to build a twin from MES data.

Throughput error of the finished twin falls from -1.64% at one day to +0.11% at
forty.

### 3. Static checks catch a minority; you need the log for the rest

![catch rate](docs/e2_catch_rate.png)

Fourteen classes of proposer mistake - the ones humans and language models
actually make - were injected into a correct twin, five variants each:

| | result |
|---|---|
| injected errors | 70 |
| caught by tier 1 alone (static plausibility) | 29 (**41%**) |
| caught by all three tiers | 61 (**87%**) |
| false alarms on the correct twin | **0 errors, 0 warnings** |

Tier 1 is free and instant, and it catches every impossible number: a negative
cycle time, a scrap rate of 2.0, a cv of -0.25, MTBF and MTTR swapped. It
catches **none** of the structural mistakes - a swapped station order, a dropped
station, an invented station, a wrong machine count - because every one of them
produces a perfectly plausible spec. Those need the event log.

### 4. Every error that slipped through was harmless

![damage vs catch](docs/e2_damage_vs_catch.png)

The catch rate on its own would be a misleading score, so each injected error
was also scored by how far it moved the twin's throughput:

- of the **32** injected errors that moved throughput by more than 5%, the
  checker caught **32**;
- the worst error that slipped through moved throughput by **0.46%**;
- the three classes it misses are a changed buffer that never fills, a unit
  error on a non-bottleneck station, and a cv set to zero - all of them
  invisible in the KPIs by construction.

The one that deserves naming is `cv_zero`: setting a coefficient of variation to
zero is caught 0% of the time and costs 0.34% of throughput. It is also the bug
that crashed the gamma sampler in an earlier project of mine, which is why the
engine now treats it as a deterministic time and the test suite pins that.

### 5. What a log cannot tell you, and whether it matters

![buffers](docs/e4_buffers.png)

A buffer's capacity is only identifiable if the buffer was ever **seen full**: a
machine can block only when the next buffer is full, so an observed block reads
the capacity off exactly. Two of the four buffers were identified exactly; the
other two never filled, so the log gives a lower bound and the twin says so.

Correcting both unidentified buffers to their true values moved throughput from
-0.15% to -0.21% - no improvement. A buffer that never fills does not constrain
the line, which is exactly why the log cannot see it. **The facts the data
cannot supply turned out to be the facts the twin does not need.**

## What the twin is allowed to see

![event log](docs/event_log_timeline.png)

Two hours of the raw event log: one row per machine, processing in emerald and
a sixteen-minute breakdown on the second machining spindle in red. Nowhere does
the log state a cycle time, an MTBF or a scrap rate - those are inferred. Note
that the breakdown sits *inside* a part's processing interval, which is why the
calibrator subtracts overlapping downtime before estimating a cycle time, and
why the stations downstream sit idle for the following minutes.

## How the checker works

The checker is written against the spec and the log. It never sees the proposer
and never sees the ground truth.

| tier | input | catches | cost |
|---|---|---|---|
| **1 static** | the spec alone | impossible values, unit mistakes, a failing station with no MTBF, duplicate names | instant |
| **2 invariants** | a short run | time accounting ≠ 100%, parts not conserved, Little's law violated, throughput above the analytic capacity bound | seconds |
| **3 empirical** | the spec and the log | wrong visit order, missing or invented stations, wrong machine counts, KPIs that disagree with what was recorded | a few runs |

Tier 2 earns its place by testing the engine rather than the spec, and it is
where a subtle false alarm appeared during development: `MTBF/(MTBF+MTTR)` is an
*expected* availability, so on a saturated line the realised throughput
fluctuates across the analytic bound. The check now averages replications and
allows a stated margin, and `results/e0_invariants.csv` records that both the
ground truth and the log-built twin pass it cleanly.

## Honest limitations

- **No live language model was ever called.** The optional LLM client is
  exercised only against a stubbed transport in the tests, so this repository
  reports no accuracy figure for any real model. The checker's catch rates come
  from a fixed, published catalogue of injected error classes instead - which is
  reproducible, where a figure from one model on one day would not be.
- **All data is simulated.** The reference line's parameters are illustrative.
  What is demonstrated is that the *method* recovers a known system from its
  log, not that any real factory behaves this way.
- **Serial lines only.** No routing, rework loops, shared maintenance crews,
  setups or shift patterns.
- **The parser is deliberately narrow.** It recognises a documented set of
  phrasings and leaves anything else unset rather than guessing.
- The calibrator's `cv` comes from a sample standard deviation and is biased low
  on small samples; MTTR is biased low by repairs that the observation window
  cuts short. Both show up in the one- and two-day rows of the recovery table.
- The first buffer is fed by an unlimited source, so it is unidentifiable by
  construction and is excluded from the structural score.

## Getting started

```bash
git clone https://github.com/Muat01/Twin-Builder.git
cd twin-builder
pip install -r requirements.txt

streamlit run app.py        # the six-page app
python experiments.py       # regenerates results/*.csv  (~4 min)
python make_docs.py         # regenerates docs/*.png
pytest -q                   # 157 tests
```

The app has six pages: describe a line in English and watch it become a spec;
look at the event log it would produce; rebuild the line from that log alone;
and put either the calibrated twin, the description-based twin, or a
deliberately corrupted twin in front of the checker and read its verdict.

To try the optional LLM proposer, set `LLM_API_KEY` (and optionally
`LLM_BASE_URL`, `LLM_MODEL`) before starting the app. It is untested against any
live endpoint.

## Project structure

```
spec.py          the intermediate representation: structure and parameter slots
parser.py        offline proposer - plain text to a structure spec
llm.py           optional LLM proposer, plus the injected error catalogue
sim.py           the SimPy engine; emits the event log
eventlog.py      the log schema, CSV round-trip, and KPIs measured from it
discover.py      structure discovery: order, machines, breakdowns, buffers
calibrate.py     parameter fitting, with the evidence behind each estimate
checker.py       the three-tier independent checker
experiments.py   the five studies; writes results/*.csv
charts.py        figure builders      theme.py  MH Emerald & Gold tokens
ui.py            Streamlit components make_docs.py  exports docs/*.png
app.py           the six-page app
tests/           157 tests across 11 files, including headless app tests
```

## Tests

157 tests, run in CI on every push.

| file | covers |
|---|---|
| `test_spec.py` (17) | IR round-trip, rejection of unknown and invented fields, the structure/parameter split |
| `test_sim.py` (14) | time accounting to 1e-9, Little's law, part conservation, every lever, the `cv=0` guard |
| `test_eventlog.py` (10) | schema, windowing, CSV round-trip, log KPIs matching the engine's own accounting |
| `test_discover.py` (13) | order recovery, exact buffer identification, and the two censoring traps below |
| `test_calibrate.py` (11) | the downtime correction, recovery tolerances, and refusing to invent an MTBF |
| `test_checker.py` (17) | no false alarms on a correct twin; what each tier catches |
| `test_parser.py` (17) | documented phrasings, no cross-station leakage, numbers recorded but not trusted |
| `test_llm.py` (15) | stubbed transport, code fences, hallucinated fields rejected, every error class |
| `test_charts.py` (16) | figures build from the real result rows; no duplicate Plotly keyword |
| `test_experiments.py` (15) | harness helpers; published results parse and the clean twin passed |
| `test_app.py` (12) | all six pages headless, including the accept and reject verdicts |

Three real bugs were found by these tests while building, and each now has a
test of its own:

1. An empty `EventLog` was **falsy** (it defines `__len__`), so `if log:` silently
   disabled logging everywhere.
2. Buffer occupancy computed from raw `+1/-1` deltas went **negative** on a
   windowed log - every part already waiting when the window opened had no
   arrival inside it - which hid the peak and under-reported capacity by exactly
   the number of parts in flight.
3. Blocked time computed by pairing completions with departures **in order**
   invented blocking, because a scrapped part completes but never departs.
   Pairing by part fixed it.

A fourth was found by `test_llm.py`: `self._transport is not self._http` compares
two freshly bound method objects and is always true, so the client reported
itself available with no key configured.

## Possible extensions

- Feed the health index from `asset-health-digital-twin` into the fitted
  reliability parameters instead of a constant MTBF.
- Non-serial topologies: routing, rework loops, assembly trees.
- Confidence intervals on every fitted parameter, and a required-observation
  calculator derived from the recovery curves.
- Re-fit continuously from a live log and alert when the twin drifts from the
  plant - the checker's tier 3 is already the drift detector.
- An object-centric log (parts *and* machines as first-class objects) to carry
  shared crews and tooling.

## Author

**Muatasem Hadi** - MEng Industrial Engineering, Telkom University, Bandung.
[GitHub](https://github.com/Muat01) · [LinkedIn](https://linkedin.com/in/muatasem-hadi)

Part of a portfolio on using data, simulation and software to improve
manufacturing. This project continues `production-line-simulation-simpy` (the
station component and the reference line) and `production-scheduling-copilot`
(the proposer / solver / checker split).

MIT licensed. All data simulated.
