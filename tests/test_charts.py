"""Figures: they build from the real result rows, and carry brand colours."""
import csv
import os

import pytest

import charts
import theme
from experiments import WARMUP, make_log
from sim import run
from spec import reference_line

RESULTS = "results"


def _rows(name):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        pytest.skip(f"{name} not generated; run experiments.py")
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_palette_order_is_fixed_and_full():
    assert len(theme.series(True)) == 5 and len(theme.series(False)) == 5
    assert theme.series(True)[0] == "#16A673"


def test_merge_is_deep_and_right_biased():
    out = theme.merge({"xaxis": {"a": 1, "b": 2}}, {"xaxis": {"b": 3}})
    assert out == {"xaxis": {"a": 1, "b": 3}}


def test_layout_never_passes_a_duplicate_keyword():
    """Plotly raises if update_layout receives the same keyword twice, so the
    layout must come out of a single merged dict."""
    layout = theme.plotly_layout(True, height=300, xaxis={"title": {"text": "x"}})
    assert layout["height"] == 300
    assert layout["xaxis"]["title"]["text"] == "x"
    assert layout["xaxis"]["gridcolor"] == theme.DARK["grid"]


def test_pipeline_diagram_builds():
    fig = charts.pipeline_diagram()
    assert len(fig.layout.shapes) >= 5
    assert fig.layout.height


def test_parameter_recovery_has_one_series_per_parameter():
    fig = charts.parameter_recovery(_rows("e1_recovery.csv"))
    names = {t.name for t in fig.data}
    assert {"cycle time", "MTBF", "MTTR"} <= names
    assert fig.layout.yaxis.type == "log"


def test_kpi_error_chart_builds():
    fig = charts.kpi_error_vs_log(_rows("e1_recovery.csv"))
    assert len(fig.data) == 2 and fig.layout.barmode == "group"


def test_catch_rate_chart_has_both_tiers():
    fig = charts.catch_rate_by_class(_rows("e2_by_class.csv"))
    assert {t.name for t in fig.data} == {"all three tiers",
                                          "tier 1 only (static checks)"}


def test_damage_chart_separates_caught_from_missed():
    fig = charts.damage_vs_catch(_rows("e2_proposer_errors.csv"))
    assert {t.name for t in fig.data} == {"caught", "missed"}
    caught = next(t for t in fig.data if t.name == "caught")
    assert len(caught.x) > 0


def test_provenance_chart_labels_every_arm():
    rows = _rows("e3_provenance.csv")
    fig = charts.provenance(rows)
    assert len(fig.data) == len(rows)
    assert fig.layout.showlegend is False      # one bar per arm, labelled directly


def test_buffer_chart_marks_identifiability():
    fig = charts.buffer_identifiability(_rows("e4_identifiability.csv"))
    texts = {a.text for a in fig.layout.annotations}
    assert "identified" in texts and "lower bound" in texts


def test_log_timeline_builds_from_a_real_log():
    log = make_log(reference_line(), 2, seed=11)
    fig = charts.log_timeline(log, start=WARMUP + 100.0, minutes=90.0)
    assert len(fig.data) > 0
    assert fig.layout.xaxis.range == (WARMUP + 100.0, WARMUP + 190.0)


def test_log_timeline_legend_names_each_state_once():
    log = make_log(reference_line(), 2, seed=11)
    fig = charts.log_timeline(log, start=WARMUP + 100.0, minutes=200.0)
    shown = [t.name for t in fig.data if t.showlegend]
    assert len(shown) == len(set(shown))


def test_station_states_stack_to_one_hundred():
    res = run(reference_line(), sim_time=4800, warmup=480, seed=1)
    fig = charts.station_states(res)
    assert fig.layout.barmode == "stack"
    totals = [sum(t.y[i] for t in fig.data) for i in range(len(fig.data[0].x))]
    assert all(abs(v - 100.0) < 1e-6 for v in totals)


def test_light_mode_uses_the_print_palette():
    fig = charts.provenance(_rows("e3_provenance.csv"), dark=False)
    assert fig.layout.paper_bgcolor == theme.LIGHT["surface"]


def test_timeline_lanes_follow_the_line_order():
    log = make_log(reference_line(), 2, seed=11)
    fig = charts.log_timeline(log, start=1100.0, minutes=120.0)
    lanes = []
    for t in fig.data:
        if t.y[0] not in lanes:
            lanes.append(t.y[0])
    # Plotly draws the first category at the bottom, so the first station's
    # machine must be the LAST lane emitted.
    assert lanes[-1].startswith("Cutting")
    assert lanes[0].startswith("Inspection")


def test_a_breakdown_is_drawn_on_top_of_the_processing_bar():
    """The repair happens inside a start..complete interval, so the red bar is
    only visible if it is emitted after the green one."""
    log = make_log(reference_line(), 2, seed=11)
    fig = charts.log_timeline(log, start=1100.0, minutes=120.0)
    kinds = [t.name for t in fig.data]
    assert "breakdown and repair" in kinds
    assert kinds.index("breakdown and repair") > kinds.index("processing")
    assert max(i for i, k in enumerate(kinds) if k == "processing") < \
        min(i for i, k in enumerate(kinds) if k == "breakdown and repair")
