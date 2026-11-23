"""
Twin Builder - figure builders.

Every figure is built from the CSVs in ``results/`` or from live objects, never
from numbers typed in by hand, so the app and the README always show the same
thing the experiments produced.

Conventions (from the dataviz method):
* categorical hues in the fixed order of ``theme.series`` - a series keeps its
  colour wherever it appears;
* one y-axis per chart, never two scales;
* a legend whenever there are two or more series, with direct labels where they
  fit, so identity is never carried by colour alone;
* thin marks, recessive grid, values in the mono face.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import plotly.graph_objects as go

import theme
from eventlog import EventLog

PARAM_LABELS = {
    "mean_time": "cycle time",
    "cv": "variability (cv)",
    "scrap_rate": "scrap rate",
    "mtbf": "MTBF",
    "mttr": "MTTR",
}


def _num(v, default=float("nan")) -> float:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


# ─── E1: recovery ──────────────────────────────────────────────────────────
def parameter_recovery(rows: Sequence[Dict[str, object]], dark: bool = True) -> go.Figure:
    """How the error of each fitted parameter falls as the log gets longer.

    A log scale on y is deliberate: the errors span two orders of magnitude, and
    the point of the chart is that cycle times and reliability live in different
    bands.
    """
    days = [_num(r["days"]) for r in rows]
    cols = theme.series(dark)
    t = theme.tokens(dark)
    fig = go.Figure()
    ends: List[tuple] = []
    lo, hi = float("inf"), 0.0
    for i, (key, label) in enumerate(PARAM_LABELS.items()):
        ys = [_num(r.get(f"{key}_mean_abs_err_pct")) for r in rows]
        if all(math.isnan(y) for y in ys):
            continue
        finite = [y for y in ys if not math.isnan(y) and y > 0]
        if finite:
            lo, hi = min(lo, min(finite)), max(hi, max(finite))
        fig.add_trace(go.Scatter(
            x=days, y=ys, name=label, mode="lines+markers",
            line={"color": cols[i % len(cols)], "width": 2},
            marker={"size": 8, "color": cols[i % len(cols)],
                    "line": {"width": 2, "color": t["surface"]}},
            hovertemplate=f"{label}<br>%{{x}} days of log<br>"
                          "mean absolute error %{y:.2f}%<extra></extra>"))
        if not math.isnan(ys[-1]) and ys[-1] > 0:
            ends.append((math.log10(ys[-1]), label))

    # On a log axis an annotation's y is given in LOG units, not data units;
    # passing the raw value would place the label orders of magnitude away and
    # drag the autorange with it. Labels closer than this are also pushed apart
    # so that two converged series stay readable.
    ends.sort()
    gap = 0.12
    for j in range(1, len(ends)):
        if ends[j][0] - ends[j - 1][0] < gap:
            ends[j] = (ends[j - 1][0] + gap, ends[j][1])
    for y_log, label in ends:
        fig.add_annotation(x=days[-1], y=y_log, text=f"  {label}",
                           xanchor="left", showarrow=False,
                           font={"color": t["ink_soft"], "size": 11})

    fig.update_layout(**theme.plotly_layout(
        dark, height=430,
        title={"text": "Fitted parameters converge at very different speeds"},
        xaxis={"title": {"text": "days of event log observed"},
               "tickmode": "array", "tickvals": days},
        yaxis={"title": {"text": "mean absolute error (%)"}, "type": "log",
               "range": [math.log10(lo) - 0.25, math.log10(hi) + 0.25]},
        margin={"r": 170}))
    return fig


def kpi_error_vs_log(rows: Sequence[Dict[str, object]], dark: bool = True) -> go.Figure:
    """Twin-vs-truth throughput error against log length, with the spread."""
    days = [str(int(_num(r["days"]))) for r in rows]
    mean = [_num(r.get("throughput_err_pct_mean")) for r in rows]
    worst = [_num(r.get("throughput_err_pct_absmax")) for r in rows]
    t = theme.tokens(dark)
    cols = theme.series(dark)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=days, y=worst, name="worst single run (absolute)",
        marker={"color": cols[2], "line": {"width": 2, "color": t["surface"]}},
        hovertemplate="%{x} days<br>worst run %{y:.2f}%<extra></extra>"))
    fig.add_trace(go.Bar(
        x=days, y=[abs(m) for m in mean], name="mean across 5 runs (absolute)",
        marker={"color": cols[0], "line": {"width": 2, "color": t["surface"]}},
        hovertemplate="%{x} days<br>mean %{y:.2f}%<extra></extra>"))
    fig.update_layout(**theme.plotly_layout(
        dark, height=400,
        title={"text": "Throughput error of the log-built twin"},
        xaxis={"title": {"text": "days of event log observed"}},
        yaxis={"title": {"text": "absolute throughput error (%)"}},
        barmode="group", bargap=0.3, bargroupgap=0.08))
    return fig


# ─── E2: the checker ───────────────────────────────────────────────────────
def catch_rate_by_class(rows: Sequence[Dict[str, object]],
                        dark: bool = True) -> go.Figure:
    """Static checks versus all tiers, per error class, ordered by how much
    damage the class does."""
    data = sorted(rows, key=lambda r: _num(r.get("throughput_damage_pct_mean"), -1.0))
    names = [str(r["error_class"]).replace("_", " ") for r in data]
    t1 = [_num(r.get("tier1_catch_pct")) for r in data]
    allt = [_num(r.get("all_tiers_catch_pct")) for r in data]
    t = theme.tokens(dark)
    cols = theme.series(dark)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=names, x=allt, orientation="h", name="all three tiers",
        marker={"color": cols[0], "line": {"width": 2, "color": t["surface"]}},
        # A class caught 0% of the time draws no bar, so the value is written
        # out: an absent bar must not read as absent data.
        text=[f"{v:.0f}%" for v in allt], textposition="outside",
        textfont={"family": theme.FONT_MONO, "size": 11, "color": t["ink_soft"]},
        cliponaxis=False,
        hovertemplate="%{y}<br>all tiers caught %{x:.0f}%<extra></extra>"))
    fig.add_trace(go.Bar(
        y=names, x=t1, orientation="h", name="tier 1 only (static checks)",
        marker={"color": cols[1], "line": {"width": 2, "color": t["surface"]}},
        hovertemplate="%{y}<br>tier 1 caught %{x:.0f}%<extra></extra>"))
    fig.update_layout(**theme.plotly_layout(
        dark, height=560,
        title={"text": "Static checks alone miss most structural mistakes"},
        xaxis={"title": {"text": "errors caught (%)"}, "range": [0, 118]},
        yaxis={"title": {"text": ""}, "automargin": True},
        barmode="group", bargap=0.25, bargroupgap=0.08,
        margin={"l": 170}))
    return fig


def damage_vs_catch(rows: Sequence[Dict[str, object]], dark: bool = True) -> go.Figure:
    """Each injected error placed by how much it moves throughput and whether the
    checker caught it.  The claim to read off this chart is that the misses sit
    on the left: they are the errors that do not matter."""
    t = theme.tokens(dark)
    caught_x, caught_y, caught_text = [], [], []
    missed_x, missed_y, missed_text = [], [], []
    for r in rows:
        d = _num(r.get("throughput_err_pct"))
        if math.isnan(d):
            continue
        label = str(r["error_class"]).replace("_", " ")
        x = max(abs(d), 0.01)
        if str(r.get("all_tiers_flagged")).lower() in ("true", "1"):
            caught_x.append(x)
            caught_y.append(label)
            caught_text.append(str(r.get("change", "")))
        else:
            missed_x.append(x)
            missed_y.append(label)
            missed_text.append(str(r.get("change", "")))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=caught_x, y=caught_y, mode="markers", name="caught",
        marker={"size": 11, "color": theme.accent("emerald", dark), "symbol": "circle",
                "line": {"width": 2, "color": t["surface"]}},
        customdata=caught_text,
        hovertemplate="caught<br>%{customdata}<br>throughput off by "
                      "%{x:.2f}%<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=missed_x, y=missed_y, mode="markers", name="missed",
        marker={"size": 13, "color": theme.accent("critical", dark), "symbol": "x",
                "line": {"width": 2, "color": t["surface"]}},
        customdata=missed_text,
        hovertemplate="missed<br>%{customdata}<br>throughput off by "
                      "%{x:.2f}%<extra></extra>"))
    fig.add_vline(x=5.0, line={"color": t["ink_muted"], "width": 1, "dash": "dot"})
    fig.add_annotation(x=math.log10(5.0), y=1.02, yref="paper", text="5% error",
                       showarrow=False, xanchor="left",
                       font={"color": t["ink_muted"], "size": 11})
    fig.update_layout(**theme.plotly_layout(
        dark, height=520,
        title={"text": "Every error the checker missed was harmless"},
        xaxis={"title": {"text": "absolute throughput error of the corrupted twin (%)"},
               "type": "log"},
        yaxis={"title": {"text": ""}, "automargin": True},
        margin={"l": 170}))
    return fig


# ─── E3: provenance ───────────────────────────────────────────────────────
def provenance(rows: Sequence[Dict[str, object]], dark: bool = True) -> go.Figure:
    """The headline chart: the same structure, four sources of parameters."""
    labels = [str(r["arm"]) for r in rows]
    vals = [_num(r.get("throughput_err_pct")) for r in rows]
    cols = theme.series(dark)
    t = theme.tokens(dark)
    fig = go.Figure()
    for i, (lab, v) in enumerate(zip(labels, vals)):
        fig.add_trace(go.Bar(
            y=[lab], x=[v], orientation="h", name=lab, showlegend=False,
            marker={"color": cols[i % len(cols)],
                    "line": {"width": 2, "color": t["surface"]}},
            text=[f"{v:+.2f}%"], textposition="outside",
            textfont={"family": theme.FONT_MONO, "size": 12, "color": t["ink"]},
            hovertemplate=f"{lab}<br>throughput error %{{x:+.2f}}%<extra></extra>"))
    span = max((abs(v) for v in vals if not math.isnan(v)), default=1.0)
    fig.update_layout(**theme.plotly_layout(
        dark, height=360, legend=False,
        title={"text": "Where the parameters come from decides whether the twin is right"},
        xaxis={"title": {"text": "throughput error vs the real line (%)"},
               "range": [-span * 1.35, span * 0.6]},
        yaxis={"title": {"text": ""}, "automargin": True},
        bargap=0.45, margin={"l": 230}))
    fig.add_vline(x=0.0, line={"color": t["ink_muted"], "width": 1})
    return fig


# ─── E4: identifiability ──────────────────────────────────────────────────
def buffer_identifiability(rows: Sequence[Dict[str, object]],
                           dark: bool = True) -> go.Figure:
    names = [str(r["station"]) for r in rows]
    truth = [_num(r.get("buffer_truth")) for r in rows]
    found = [_num(r.get("buffer_found")) for r in rows]
    ident = [str(r.get("buffer_identified")).lower() in ("true", "1") for r in rows]
    t = theme.tokens(dark)
    cols = theme.series(dark)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=names, y=truth, name="true capacity",
        marker={"color": cols[1], "line": {"width": 2, "color": t["surface"]}},
        hovertemplate="%{x}<br>true capacity %{y:.0f}<extra></extra>"))
    fig.add_trace(go.Bar(
        x=names, y=found, name="recovered from the log",
        marker={"color": cols[0], "line": {"width": 2, "color": t["surface"]}},
        hovertemplate="%{x}<br>recovered %{y:.0f}<extra></extra>"))
    for n, f, ok in zip(names, found, ident):
        fig.add_annotation(x=n, y=f, yshift=16,
                           text="identified" if ok else "lower bound",
                           showarrow=False,
                           font={"color": theme.accent("emerald" if ok else "gold", dark),
                                 "size": 11})
    fig.update_layout(**theme.plotly_layout(
        dark, height=400,
        title={"text": "A buffer is only identifiable if it was seen full"},
        xaxis={"title": {"text": ""}},
        yaxis={"title": {"text": "buffer capacity (parts)"}},
        barmode="group", bargap=0.35, bargroupgap=0.08))
    return fig


# ─── the event log itself ─────────────────────────────────────────────────
def log_timeline(log: EventLog, start: float, minutes: float = 120.0,
                 dark: bool = True) -> go.Figure:
    """A slice of the raw event log as a machine timeline: what the twin reads.

    Processing is emerald; a breakdown is the reserved critical colour and is
    always labelled in the legend; blocked time is gold.
    """
    end = start + minutes
    win = log.window(start, end)
    # Order the lanes by position in the line, not alphabetically, and reverse
    # them: Plotly draws the first category at the bottom, so the first station
    # has to come last to appear at the top.
    order = {name: i for i, name in enumerate(log.stations())}
    machines = sorted({(e.station, e.machine) for e in win if e.machine},
                      key=lambda sm: (order.get(sm[0], 99), sm[1]), reverse=True)
    machines = [m for _station, m in machines]
    t = theme.tokens(dark)
    fig = go.Figure()
    seen: set = set()
    proc_bars: List[tuple] = []
    down_bars: List[tuple] = []

    def bar(y: str, x0: float, x1: float, label: str, color: str, text: str) -> None:
        # A breakdown happens INSIDE a start..complete interval, so the
        # processing bar covers the same minutes. Collect first and emit the
        # downtime traces last, or the later processing bar hides the red one.
        (down_bars if color == theme.accent("critical", dark)
         else proc_bars).append((y, x0, x1, label, color, text))

    for m in machines:
        station = next((e.station for e in win if e.machine == m), "")
        opens: Dict[str, float] = {}
        for e in win:
            if e.machine != m:
                continue
            if e.event == "start":
                opens["proc"] = e.time
            elif e.event == "complete" and "proc" in opens:
                bar(m, opens.pop("proc"), e.time, "processing",
                    theme.accent("emerald", dark),
                    f"{station} {m}<br>processing part {e.case}")
            elif e.event == "fail":
                opens["down"] = e.time
            elif e.event == "repaired" and "down" in opens:
                d0 = opens.pop("down")
                bar(m, d0, e.time, "breakdown and repair",
                    theme.accent("critical", dark),
                    f"{station} {m}<br>down {e.time - d0:.1f} min")

    for y, x0, x1, label, color, text in proc_bars + down_bars:
        fig.add_trace(go.Bar(
            y=[y], x=[max(x1 - x0, 0.0)], base=[x0], orientation="h",
            name=label, legendgroup=label, showlegend=label not in seen,
            marker={"color": color, "line": {"width": 1, "color": t["surface"]}},
            width=0.55, hovertemplate=f"{text}<extra></extra>"))
        seen.add(label)

    fig.update_layout(**theme.plotly_layout(
        dark, height=90 + 48 * max(len(machines), 1),
        title={"text": f"Event log, minutes {start:.0f} to {end:.0f}"},
        xaxis={"title": {"text": "minutes"}, "range": [start, end]},
        yaxis={"title": {"text": ""}, "automargin": True},
        barmode="overlay"))
    return fig


def station_states(result: Dict[str, object], dark: bool = True) -> go.Figure:
    """Machine-state split per station: where the capacity goes."""
    stations = list(result["stations"].keys())            # type: ignore[index]
    cols = theme.series(dark)
    t = theme.tokens(dark)
    order = [("busy_pct", "processing", theme.accent("emerald", dark)),
             ("blocked_pct", "blocked", cols[2]),
             ("starved_pct", "starved", cols[1]),
             ("down_pct", "down", theme.accent("critical", dark))]
    fig = go.Figure()
    for key, label, colour in order:
        fig.add_trace(go.Bar(
            x=stations,
            y=[result["stations"][s][key] for s in stations],   # type: ignore[index]
            name=label,
            marker={"color": colour, "line": {"width": 2, "color": t["surface"]}},
            hovertemplate="%{x}<br>" + label + " %{y:.1f}%<extra></extra>"))
    fig.update_layout(**theme.plotly_layout(
        dark, height=400, title={"text": "Machine state by station"},
        xaxis={"title": {"text": ""}},
        yaxis={"title": {"text": "share of machine time (%)"}, "range": [0, 100]},
        barmode="stack", bargap=0.35))
    return fig


def pipeline_diagram(dark: bool = True) -> go.Figure:
    """The architecture in one figure: who proposes, who executes, who verifies."""
    t = theme.tokens(dark)
    boxes = [
        (0.02, "Description\nor LLM", "proposes", theme.accent("steel", dark)),
        (0.26, "Structure\nspec (IR)", "stations, machines,\nbuffers", t["ink_muted"]),
        (0.50, "Event log\n+ calibration", "fits the numbers", theme.accent("gold", dark)),
        (0.74, "Twin\n(SimPy)", "executes", theme.accent("emerald", dark)),
    ]
    fig = go.Figure()
    for x, title, sub, colour in boxes:
        fig.add_shape(type="rect", x0=x, x1=x + 0.20, y0=0.46, y1=0.80,
                      line={"color": colour, "width": 2},
                      fillcolor=t["surface2"], layer="below")
        fig.add_annotation(x=x + 0.10, y=0.70, text=f"<b>{title}</b>",
                           showarrow=False, align="center",
                           font={"color": t["ink"], "size": 13})
        fig.add_annotation(x=x + 0.10, y=0.545, text=sub, showarrow=False,
                           align="center",
                           font={"color": t["ink_muted"], "size": 10})
        if x < 0.70:
            fig.add_annotation(x=x + 0.23, y=0.63, ax=x + 0.205, ay=0.63,
                               xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=2, arrowsize=1.2,
                               arrowwidth=2, arrowcolor=t["line"], text="")

    fig.add_shape(type="rect", x0=0.02, x1=0.94, y0=0.12, y1=0.34,
                  line={"color": theme.accent("critical", dark), "width": 2},
                  fillcolor="rgba(0,0,0,0)", layer="below")
    fig.add_annotation(
        x=0.48, y=0.27, showarrow=False,
        text="<b>Checker</b>  -  tier 1 static  |  tier 2 model invariants  |  "
             "tier 3 against the event log",
        font={"color": t["ink"], "size": 12})
    fig.add_annotation(
        x=0.48, y=0.17, showarrow=False,
        text="independent of the proposer, with no access to the ground truth",
        font={"color": t["ink_muted"], "size": 10})

    fig.update_layout(**theme.plotly_layout(
        dark, height=300, legend=False,
        title={"text": "The proposer suggests, the simulator executes, the checker verifies"},
        xaxis={"visible": False, "range": [0, 1]},
        yaxis={"visible": False, "range": [0.05, 0.9]},
        margin={"l": 20, "r": 20, "t": 60, "b": 20}))
    return fig
