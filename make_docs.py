"""
Twin Builder - export the README figures from the experiment results.

Run ``python experiments.py`` first; this script reads only ``results/*.csv``
(plus one live simulation for the timeline and state figures) so no figure can
show a number the experiments did not produce.

Plotly >= 6 needs a browser to export images, so the pinned versions in
``requirements.txt`` are plotly 5.24.1 with kaleido 0.2.1.
"""
from __future__ import annotations

import csv
import os
from typing import Dict, List

import charts
from experiments import WARMUP, build_twin, make_log
from spec import reference_line

RESULTS = "results"
DOCS = "docs"
SCALE = 2


def read_csv(name: str) -> List[Dict[str, object]]:
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found - run 'python experiments.py' first")
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save(fig, name: str, width: int = 1100) -> str:
    os.makedirs(DOCS, exist_ok=True)
    path = os.path.join(DOCS, name)
    fig.write_image(path, width=width, height=fig.layout.height or 420,
                    scale=SCALE)
    print(f"  wrote {path}")
    return path


def main() -> None:
    os.makedirs(DOCS, exist_ok=True)
    print("exporting figures")

    save(charts.pipeline_diagram(), "pipeline.png", width=1200)

    e1 = read_csv("e1_recovery.csv")
    save(charts.parameter_recovery(e1), "e1_parameter_recovery.png")
    save(charts.kpi_error_vs_log(e1), "e1_throughput_error.png")

    e2c = read_csv("e2_by_class.csv")
    save(charts.catch_rate_by_class(e2c), "e2_catch_rate.png")
    e2 = read_csv("e2_proposer_errors.csv")
    save(charts.damage_vs_catch(e2), "e2_damage_vs_catch.png")

    e3 = read_csv("e3_provenance.csv")
    save(charts.provenance(e3), "e3_provenance.png", width=1150)

    e4 = read_csv("e4_identifiability.csv")
    save(charts.buffer_identifiability(e4), "e4_buffers.png")

    truth = reference_line()
    log = make_log(truth, 20, seed=11)
    save(charts.log_timeline(log, start=1100.0, minutes=120.0),
         "event_log_timeline.png")

    from sim import run
    _, twin, _ = build_twin(log)
    res = run(twin, sim_time=WARMUP + 20 * 1440.0, warmup=WARMUP, seed=301)
    save(charts.station_states(res), "station_states.png")

    print("done")


if __name__ == "__main__":
    main()
