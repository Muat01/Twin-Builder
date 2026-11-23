"""
Twin Builder - Streamlit app.

Six pages that walk the same pipeline the experiments measure: describe a line,
record it, rebuild it from the recording, and let an independent checker decide
whether the rebuilt twin may be trusted.

Everything here is simulated. The "real factory" is the reference line in
``spec.py``, whose parameters are illustrative.
"""
from __future__ import annotations

import json
from dataclasses import replace
from typing import Dict, List

import pandas as pd
import streamlit as st

import charts
import theme
import ui
from calibrate import fit, parameter_errors
from checker import verify
from discover import discover_structure, discovery_report
from eventlog import observed_kpis, summary_rows
from experiments import WARMUP, GUESS, DESCRIPTION, make_log
from llm import ERROR_CLASSES, LLMProposer, LLMUnavailable, inject
from parser import parse
from sim import mean_kpis, run, run_replications
from spec import LineSpec, StationSpec, reference_line

st.set_page_config(page_title="Twin Builder", page_icon="=",
                   layout="wide", initial_sidebar_state="expanded")

PAGES = ["Overview", "Describe the line", "The event log",
         "Discover and calibrate", "Verify", "Method and sources"]
EVAL_SEEDS = [301, 302, 303, 304, 305]


# ─── cached work ───────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def cached_log(days: int, seed: int):
    return make_log(reference_line(), days, seed)


@st.cache_data(show_spinner=False)
def cached_truth_kpis() -> Dict[str, float]:
    return mean_kpis(run_replications(reference_line(), EVAL_SEEDS,
                                      sim_time=WARMUP + 20 * 1440.0,
                                      warmup=WARMUP))


@st.cache_data(show_spinner=False)
def cached_twin(days: int, seed: int):
    log = cached_log(days, seed)
    structure = discover_structure(log, name=f"twin from {days}d")
    fitted, reports = fit(log.window(WARMUP), structure)
    return structure, fitted, reports


@st.cache_data(show_spinner=False)
def cached_kpis(spec_json: str) -> Dict[str, float]:
    spec = LineSpec.from_json(spec_json)
    return mean_kpis(run_replications(spec, EVAL_SEEDS,
                                      sim_time=WARMUP + 20 * 1440.0,
                                      warmup=WARMUP))


def spec_table(spec: LineSpec) -> pd.DataFrame:
    rows = []
    for i, s in enumerate(spec.stations, 1):
        rows.append({
            "#": i, "station": s.name, "machines": s.machines,
            "buffer": s.buffer_size, "breaks down": "yes" if s.can_fail else "no",
            "cycle time (min)": None if s.mean_time is None else round(s.mean_time, 3),
            "cv": None if s.cv is None else round(s.cv, 3),
            "MTBF (min)": None if s.mtbf is None else round(s.mtbf, 1),
            "MTTR (min)": None if s.mttr is None else round(s.mttr, 1),
            "scrap": None if s.scrap_rate is None else round(s.scrap_rate, 4),
        })
    return pd.DataFrame(rows)


def kpi_cards(kpis: Dict[str, float], ref: Dict[str, float] | None = None) -> None:
    def delta(key: str) -> str:
        if not ref or not ref.get(key):
            return ""
        return f"{100 * (kpis[key] - ref[key]) / ref[key]:+.2f}% vs the real line"
    ui.kpi_row([
        {"label": "throughput", "value": f"{kpis['throughput_per_hr']:.2f}/h",
         "note": delta("throughput_per_hr"), "tone": "good"},
        {"label": "average WIP", "value": f"{kpis['avg_wip']:.2f}",
         "note": delta("avg_wip"), "tone": "neutral"},
        {"label": "flow time", "value": f"{kpis['avg_flow_time_min']:.1f} min",
         "note": delta("avg_flow_time_min"), "tone": "neutral"},
    ])


# ─── pages ────────────────────────────────────────────────────────────────
def page_overview() -> None:
    ui.masthead("Twin Builder",
                "A description proposes the structure, an event log fits the "
                "numbers, an independent checker decides whether to trust the twin")
    ui.simulated_badge()
    st.plotly_chart(charts.pipeline_diagram(), use_container_width=True)

    ui.section("The gap this closes",
               "A simulation whose parameters were chosen by its author can only "
               "ever illustrate. These are measured, and the measurement is checked.")
    st.markdown(
        "A digital twin has two halves that come from different places. Its "
        "**structure** - which stations exist, in what order, how many machines, "
        "which ones break down - is something a person or a language model can "
        "describe reliably. Its **parameters** - cycle time, variability, MTBF, "
        "MTTR, scrap - are numbers, and text is a poor source for numbers.\n\n"
        "Twin Builder keeps the two apart on purpose: the proposer may only fill "
        "slots in a pre-validated component library, the calibrator fits every "
        "number from a recorded event log, and a checker that has seen neither "
        "the proposer nor the ground truth decides whether the result holds up.")

    try:
        e3 = pd.read_csv("results/e3_provenance.csv")
        ui.section("What the experiments found",
                   "Same line, same structure, four sources of parameters.")
        st.plotly_chart(charts.provenance(e3.to_dict("records")),
                        use_container_width=True)
        ui.insight(
            "Parameters written into the model from a description put throughput "
            f"{abs(float(e3.iloc[0]['throughput_err_pct'])):.0f}% below the real "
            "line. Fitting the same structure to twenty days of event log brings "
            "it to within a fraction of a percent. That difference is the whole "
            "argument for building twins from data.")
    except FileNotFoundError:
        ui.card("Results not generated yet",
                "Run <code>python experiments.py</code> to produce results/*.csv, "
                "then reload this page.", "warning")


def page_describe() -> None:
    ui.masthead("Describe the line", "The proposer may choose components, never behaviour")
    ui.section("1. Write the line in plain English")
    text = st.text_area("Description", value=DESCRIPTION, height=130,
                        label_visibility="collapsed")

    use_llm = st.checkbox(
        "Use a language model instead of the built-in parser "
        "(needs LLM_API_KEY; untested against a live model in this repository)",
        value=False)

    if not text.strip():
        st.info("Write a description to continue.")
        return

    spec = None
    notes: List[str] = []
    params: Dict[str, Dict[str, float]] = {}
    if use_llm:
        try:
            spec = LLMProposer().propose(text)
            notes = ["the structure came from a language model and has not been "
                     "checked yet"]
        except LLMUnavailable as exc:
            st.error(f"{exc}")
            return
    else:
        try:
            result = parse(text)
        except ValueError as exc:
            st.error(str(exc))
            return
        spec, notes, params = result.spec, result.notes, result.text_parameters

    ui.section("2. The intermediate representation",
               "Structure only. No behaviour, no simulation code, no parameters.")
    st.dataframe(spec_table(spec), use_container_width=True, hide_index=True)
    with st.expander("The spec as JSON"):
        st.code(spec.to_json(), language="json")

    for n in notes:
        ui.card("Parser note", n, "warning")

    if params:
        ui.section("3. Numbers the text mentioned",
                   "Recorded, deliberately not written into the spec.")
        st.dataframe(pd.DataFrame(
            [{"station": k, **{kk: round(vv, 4) for kk, vv in v.items()}}
             for k, v in params.items()]),
            use_container_width=True, hide_index=True)
        ui.insight(
            "These are the numbers a reader would copy into a model. The "
            "Verify page shows what the checker makes of a twin built on them.",
            "warning")

    missing = spec.missing()
    ui.card(
        "Still unknown",
        "This spec cannot be simulated yet: "
        + "; ".join(f"<b>{k}</b> needs {', '.join(v)}" for k, v in missing.items())
        + ". The next two pages fit them from a recording.",
        "warning") if missing else ui.card("Complete", "Every slot is filled.", "good")
    st.session_state["described_spec"] = spec.to_json()


def page_event_log() -> None:
    ui.masthead("The event log", "What an MES records, and all the twin is allowed to see")
    ui.simulated_badge("Generated by the reference line, not a real factory")

    col1, col2 = st.columns([1, 1])
    days = col1.select_slider("Days of production recorded",
                              options=[1, 2, 5, 10, 20, 40], value=20)
    seed = col2.number_input("Factory seed", min_value=1, max_value=999,
                             value=11, step=1)
    log = cached_log(int(days), int(seed))

    obs = observed_kpis(log, warmup=WARMUP)
    ui.section("Measured straight from the log",
               "No model is involved in these four numbers.")
    ui.kpi_row([
        {"label": "events recorded", "value": f"{len(log):,}", "tone": "neutral"},
        {"label": "good parts", "value": f"{int(obs['good_parts']):,}", "tone": "good"},
        {"label": "throughput", "value": f"{obs['throughput_per_hr']:.2f}/h",
         "tone": "good"},
        {"label": "flow time", "value": f"{obs['avg_flow_time_min']:.1f} min",
         "tone": "neutral"},
    ])

    ui.section("A two-hour slice")
    st.plotly_chart(charts.log_timeline(log, start=WARMUP + 140.0, minutes=120.0),
                    use_container_width=True)
    ui.caption("Processing in emerald, breakdown and repair in red. The gaps are "
               "starving and blocking - the log never states which, and the "
               "calibrator does not need it to.")

    ui.section("Per-station counts")
    st.dataframe(pd.DataFrame(summary_rows(log)), use_container_width=True,
                 hide_index=True)

    with st.expander("The first 40 rows, exactly as written to CSV"):
        st.dataframe(pd.DataFrame(
            [{"time": round(e.time, 3), "station": e.station, "machine": e.machine,
              "case": e.case, "activity": e.activity, "event": e.event}
             for e in list(log)[:40]]), use_container_width=True, hide_index=True)
    st.session_state["log_days"] = int(days)
    st.session_state["log_seed"] = int(seed)


def page_discover() -> None:
    ui.masthead("Discover and calibrate", "Structure from the log, then every number fitted")
    days = st.session_state.get("log_days", 20)
    seed = st.session_state.get("log_seed", 11)
    st.caption(f"Using the {days}-day log from factory seed {seed} "
               "(change it on the event log page).")
    log = cached_log(days, seed)
    structure, fitted, reports = cached_twin(days, seed)

    ui.section("1. Structure recovered from the log",
               "Visit order, machine counts and breakdowns are read off the log; "
               "buffer capacity only when the buffer was seen full.")
    rep = pd.DataFrame(discovery_report(log))
    rep["buffer_identified"] = rep["buffer_identified"].map(
        {True: "identified exactly", False: "lower bound only"})
    st.dataframe(rep, use_container_width=True, hide_index=True)

    ui.section("2. Parameters fitted from the same log")
    rows = []
    for r in reports:
        est = r["estimates"]
        rows.append({
            "station": r["station"],
            "cycle time (min)": None if est["mean_time"] is None else round(est["mean_time"], 3),
            "cv": None if est["cv"] is None else round(est["cv"], 3),
            "MTBF (min)": None if est["mtbf"] is None else round(est["mtbf"], 1),
            "MTTR (min)": None if est["mttr"] is None else round(est["mttr"], 1),
            "scrap": None if est["scrap_rate"] is None else round(est["scrap_rate"], 4),
            "parts observed": r["n"]["processing"],
            "failures observed": r["n"]["failures"],
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    ui.caption("The last two columns are the evidence behind the estimate. A "
               "station with few observed failures has an MTBF you should not "
               "lean on.")

    if not fitted.is_complete():
        ui.card("Not enough evidence",
                "Some parameters could not be estimated from this log: "
                + "; ".join(f"<b>{k}</b>: {', '.join(v)}"
                            for k, v in fitted.missing().items())
                + ". Record more days.", "critical")
        return

    ui.section("3. How close did it get?",
               "Comparable only because the data is simulated and the truth is known.")
    truth = reference_line()
    err = pd.DataFrame(parameter_errors(truth, fitted))
    err = err[err["rel_error_pct"].notna()]
    err["rel_error_pct"] = err["rel_error_pct"].astype(float).round(2)
    err["truth"] = err["truth"].astype(float).round(4)
    err["fitted"] = err["fitted"].astype(float).round(4)
    st.dataframe(err[["station", "parameter", "truth", "fitted", "rel_error_pct"]],
                 use_container_width=True, hide_index=True)

    kpi_cards(cached_kpis(fitted.to_json()), cached_truth_kpis())
    st.session_state["twin_spec"] = fitted.to_json()


def page_verify() -> None:
    ui.masthead("Verify", "The checker sees the spec and the log, never the proposer "
                          "and never the truth")
    days = st.session_state.get("log_days", 20)
    seed = st.session_state.get("log_seed", 11)
    log = cached_log(days, seed)
    _, fitted, _ = cached_twin(days, seed)

    ui.section("Choose what to put in front of the checker")
    choice = st.radio(
        "Candidate twin", [
            "the calibrated twin (fitted from the log)",
            "parameters taken from the description instead",
            "the calibrated twin with one injected proposer error",
        ], label_visibility="collapsed")

    spec = fitted
    note = ""
    if choice.startswith("parameters taken"):
        parsed = parse(DESCRIPTION)
        spec = replace(parsed.spec, stations=[
            replace(s,
                    mean_time=parsed.text_parameters.get(s.name, {}).get(
                        "mean_time", GUESS["mean_time"]),
                    cv=GUESS["cv"],
                    scrap_rate=parsed.text_parameters.get(s.name, {}).get(
                        "scrap_rate", GUESS["scrap_rate"]),
                    mtbf=GUESS["mtbf"] if s.can_fail else None,
                    mttr=GUESS["mttr"] if s.can_fail else None)
            for s in parsed.spec.stations], source="text+guess")
        note = ("Cycle times as written in the description; variability and "
                "reliability from a standing guess, the way an illustrative "
                "model is usually built.")
    elif choice.startswith("the calibrated twin with one"):
        col1, col2 = st.columns([2, 1])
        kind = col1.selectbox("Error class", sorted(ERROR_CLASSES),
                              format_func=lambda k: k.replace("_", " "))
        iseed = col2.number_input("Variant", 0, 4, 0, 1)
        try:
            spec, note = inject(fitted, kind, seed=int(iseed))
        except ValueError as exc:
            st.warning(str(exc))
            return

    if note:
        ui.card("Candidate", note, "warning")
    st.dataframe(spec_table(spec), use_container_width=True, hide_index=True)

    report = verify(spec, log, warmup=WARMUP)
    ui.section("Verdict")
    ui.verdict(report.passed(), len(report.errors), len(report.warnings))
    ui.finding_list(report.to_rows())

    if spec.is_complete():
        try:
            kpi_cards(cached_kpis(spec.to_json()), cached_truth_kpis())
            ui.caption("The comparison with the real line is shown here only "
                       "because this is simulated data. The checker itself never "
                       "sees it.")
        except Exception as exc:                        # pragma: no cover
            st.warning(f"This candidate cannot be simulated: {exc}")


def page_method() -> None:
    ui.masthead("Method and sources", "What was done, and what was not")
    ui.section("Protocol")
    st.markdown(
        "- The ground truth is the four-station line in `spec.py`. Its parameters "
        "are **illustrative**, not measured in a real factory.\n"
        "- A 'recording' is one simulation run with a warm-up of "
        f"{int(WARMUP)} minutes; the twin only ever sees the event log.\n"
        "- Every KPI comparison averages 20 seeds over 20 simulated days.\n"
        "- Recovery is measured over 5 independent ground-truth runs per log length.\n"
        "- The checker has no access to the ground truth, and the error classes "
        "are fixed before measuring, so the catch rate is reproducible.")

    ui.section("What is not claimed")
    st.markdown(
        "- **No live language model was ever called.** The LLM client is exercised "
        "only against a stubbed transport in the tests, so this repository "
        "reports no accuracy figure for any real model. The catch rates come "
        "from a fixed catalogue of injected errors instead.\n"
        "- Serial lines only: no routing, rework loops, shared crews or setups.\n"
        "- The parser recognises a documented set of phrasings and leaves "
        "anything else unset rather than guessing.\n"
        "- A buffer that never fills cannot be recovered from a log at all; the "
        "estimate is reported as a lower bound and the experiments measure "
        "whether that matters.")

    ui.section("Where the pieces come from")
    st.markdown(
        "The station component and the four-station reference line continue "
        "`production-line-simulation-simpy`; the three-part split - a proposer "
        "that suggests, a solver that executes and an independent checker that "
        "verifies - continues `production-scheduling-copilot`. The separation of "
        "structural modelling from parameter fitting, and the restriction of the "
        "model to an interconnection of pre-validated library components, follow "
        "the recommendations in the LLM-assisted digital-twin modelling "
        "literature (ACM SIGSIM PADS 2026; SNE 36(1) 2026).")

    ui.section("Reproducing the numbers")
    st.code("pip install -r requirements.txt\n"
            "python experiments.py      # writes results/*.csv\n"
            "python make_docs.py        # writes docs/*.png\n"
            "pytest -q", language="bash")


def main() -> None:
    ui.inject_css()
    with st.sidebar:
        st.markdown(
            f"<div style=\"font-family:{theme.FONT_MONO};font-size:11px;"
            f"letter-spacing:0.16em;color:{theme.GOLD};font-weight:600;"
            "margin-bottom:6px;\">TWIN BUILDER</div>", unsafe_allow_html=True)
        page = st.radio("Pages", PAGES, label_visibility="collapsed")
        st.markdown("---")
        st.markdown(
            f"<div style=\"font-size:12px;color:{theme.DARK['ink_muted']};"
            "line-height:1.6;\">Muatasem Hadi<br>Industrial engineering portfolio"
            "<br>All data simulated</div>", unsafe_allow_html=True)

    {"Overview": page_overview,
     "Describe the line": page_describe,
     "The event log": page_event_log,
     "Discover and calibrate": page_discover,
     "Verify": page_verify,
     "Method and sources": page_method}[page]()


if __name__ == "__main__":
    main()
