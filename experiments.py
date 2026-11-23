"""
Twin Builder - the experiments.

Four studies, all of them answering questions the project exists to answer.
Every number written to ``results/`` comes from running the code in this
repository; nothing is quoted from elsewhere and nothing is hand-edited.

E1  recovery      How close does a twin built only from an event log get to the
                  system that produced the log, and how much log does it need?
E2  proposer      Of the mistakes a proposer (human or language model) actually
                  makes, how many does each checker tier catch, and how much
                  damage do the ones that slip through do?
E3  provenance    What does it cost to take parameters from a description
                  instead of fitting them from data?  This is the question the
                  earlier portfolio projects left open.
E4  identifiability  Which structural facts can a log NOT pin down, and does it
                  matter for the twin's answers?

All data is simulated.  The "ground truth" is the reference line in ``spec.py``,
whose parameters are illustrative, not measured in a real factory.
"""
from __future__ import annotations

import csv
import math
import os
import statistics
from dataclasses import replace
from typing import Dict, List, Optional, Sequence

from calibrate import fit, parameter_errors
from checker import check_against_log, check_invariants, check_static, verify
from discover import compare_structure, discover_structure, discovery_report
from eventlog import observed_kpis
from llm import ERROR_CLASSES, inject
from parser import parse
from sim import mean_kpis, run, run_replications
from spec import LineSpec, StationSpec, reference_line

MIN_PER_DAY = 1440.0
RESULTS_DIR = "results"

# Evaluation protocol, fixed up front so the numbers are not tuned after the
# fact.
WARMUP = 960.0                      # minutes of warm-up, both for logs and runs
EVAL_SEEDS = list(range(301, 321))  # 20 seeds for every KPI comparison
EVAL_TIME = WARMUP + 20 * MIN_PER_DAY
TRUTH_SEEDS = [11, 12, 13, 14, 15]  # 5 independent "real factories"
LOG_DAYS = [1, 2, 5, 10, 20, 40]

DESCRIPTION = (
    "The line has four stations in series: cutting, then machining with two "
    "machines, then assembly, then inspection. Buffers hold five parts. "
    "Cutting takes about 2 minutes, machining 6 minutes, assembly 3 minutes "
    "and inspection 2 minutes per part. Cutting, machining and assembly break "
    "down; inspection never fails."
)

# What a modeller writes down when the description is silent: a plausible guess
# at variability and reliability.  Used only by E3, to represent the "parameters
# are illustrative" state of the earlier projects.
GUESS = {"cv": 0.25, "scrap_rate": 0.01, "mtbf": 300.0, "mttr": 15.0,
         "mean_time": 5.0}


# ─── helpers ───────────────────────────────────────────────────────────────
def _write(name: str, rows: Sequence[Dict[str, object]]) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name)
    if not rows:
        raise ValueError(f"refusing to write an empty {name}")
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    return path


def _fmt(v: Optional[float], nd: int = 4) -> object:
    if v is None:
        return ""
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        return round(v, nd)
    return v


def truth_kpis(spec: LineSpec) -> Dict[str, float]:
    """The KPIs of the ground-truth line, averaged over the evaluation seeds."""
    return mean_kpis(run_replications(spec, EVAL_SEEDS, sim_time=EVAL_TIME,
                                      warmup=WARMUP))


def twin_kpis(spec: LineSpec) -> Dict[str, float]:
    return mean_kpis(run_replications(spec, EVAL_SEEDS, sim_time=EVAL_TIME,
                                      warmup=WARMUP))


def kpi_errors(twin: Dict[str, float], truth: Dict[str, float]) -> Dict[str, float]:
    out = {}
    for k in ("throughput_per_hr", "avg_wip", "avg_flow_time_min"):
        t, r = twin[k], truth[k]
        out[f"{k}_twin"] = t
        out[f"{k}_truth"] = r
        out[f"{k}_err_pct"] = (100.0 * (t - r) / r) if r else float("nan")
    return out


def make_log(spec: LineSpec, days: float, seed: int):
    """One "factory recording": a log covering warm-up plus ``days`` days."""
    res = run(spec, sim_time=WARMUP + days * MIN_PER_DAY, warmup=0.0, seed=seed,
              collect_log=True)
    return res["log"]


def build_twin(log, name: str = "twin"):
    """The full pipeline: discover structure, then fit parameters."""
    structure = discover_structure(log, name=name)
    fitted, reports = fit(log.window(WARMUP), structure)
    return structure, fitted, reports


# ─── E1: how well does a log-built twin recover the real line? ─────────────
def e1_recovery(verbose: bool = True) -> Dict[str, List[Dict[str, object]]]:
    truth = reference_line()
    ref = truth_kpis(truth)
    if verbose:
        print(f"E1  ground truth: {ref['throughput_per_hr']:.3f} parts/h, "
              f"WIP {ref['avg_wip']:.2f}, flow {ref['avg_flow_time_min']:.1f} min")

    summary: List[Dict[str, object]] = []
    per_param: List[Dict[str, object]] = []

    for days in LOG_DAYS:
        struct_exact = 0
        buffers_exact = 0
        buffers_identified = 0
        buffers_identified_correct = 0
        max_errs: List[float] = []
        groups: Dict[str, List[float]] = {"mean_time": [], "cv": [],
                                          "scrap_rate": [], "mtbf": [], "mttr": []}
        tp_errs, wip_errs, flow_errs = [], [], []
        complete = 0

        for seed in TRUTH_SEEDS:
            log = make_log(truth, days, seed)
            structure, fitted, _ = build_twin(log, name=f"twin {days}d s{seed}")

            # Topology (visit order, machine counts, which stations fail) is
            # always identifiable from a log, so it is scored strictly. Buffer
            # capacities are scored separately: a buffer that never fills cannot
            # be read off a log at all, and the first buffer is fed by an
            # unlimited source, so neither is a failure of the method.
            diff = compare_structure(truth, structure, include_buffers=False)
            if diff["exact"]:
                struct_exact += 1
            if not compare_structure(truth, structure)["buffer_differences"]:
                buffers_exact += 1
            for rep_row in discovery_report(log):
                if not rep_row["buffer_identified"]:
                    continue
                buffers_identified += 1
                true_buf = next(s.buffer_size for s in truth.stations
                                if s.name == rep_row["station"])
                if rep_row["buffer_estimate"] == true_buf:
                    buffers_identified_correct += 1

            if not fitted.is_complete():
                per_param.append({"days": days, "seed": seed,
                                  "note": "incomplete: " + "; ".join(
                                      f"{k}: {','.join(v)}"
                                      for k, v in fitted.missing().items())})
                continue
            complete += 1

            rows = parameter_errors(truth, fitted)
            for r in rows:
                if r["rel_error_pct"] is None:
                    continue
                groups[str(r["parameter"])].append(abs(float(r["rel_error_pct"])))
                per_param.append({"days": days, "seed": seed,
                                  "station": r["station"], "parameter": r["parameter"],
                                  "truth": _fmt(r["truth"]), "fitted": _fmt(r["fitted"]),
                                  "rel_error_pct": _fmt(r["rel_error_pct"], 2)})
            max_errs.append(max(
                (abs(float(r["rel_error_pct"])) for r in rows
                 if r["rel_error_pct"] is not None), default=float("nan")))

            k = kpi_errors(twin_kpis(fitted), ref)
            tp_errs.append(k["throughput_per_hr_err_pct"])
            wip_errs.append(k["avg_wip_err_pct"])
            flow_errs.append(k["avg_flow_time_min_err_pct"])

        row: Dict[str, object] = {
            "days": days,
            "runs": len(TRUTH_SEEDS),
            "topology_exact": struct_exact,
            "all_buffers_exact": buffers_exact,
            "buffers_identified": buffers_identified,
            "buffers_identified_correct": buffers_identified_correct,
            "parameters_complete": complete,
        }
        for g, vals in groups.items():
            row[f"{g}_mean_abs_err_pct"] = _fmt(
                statistics.fmean(vals) if vals else None, 2)
        row["worst_param_err_pct"] = _fmt(
            statistics.fmean(max_errs) if max_errs else None, 2)
        for label, vals in (("throughput", tp_errs), ("wip", wip_errs),
                            ("flow_time", flow_errs)):
            row[f"{label}_err_pct_mean"] = _fmt(
                statistics.fmean(vals) if vals else None, 2)
            row[f"{label}_err_pct_absmax"] = _fmt(
                max((abs(v) for v in vals), default=None), 2)
        summary.append(row)
        if verbose:
            print(f"    {days:>3}d  topology {struct_exact}/{len(TRUTH_SEEDS)} exact "
                  f"| buffers identified {buffers_identified_correct}/{buffers_identified} right "
                  f"| cycle time {row['mean_time_mean_abs_err_pct']}% "
                  f"| MTBF {row['mtbf_mean_abs_err_pct']}% "
                  f"| throughput {row['throughput_err_pct_mean']}%")

    _write("e1_recovery.csv", summary)
    _write("e1_parameters.csv", per_param)
    return {"summary": summary, "parameters": per_param}


# ─── E2: what does the checker catch? ──────────────────────────────────────
def e2_proposer_errors(verbose: bool = True) -> List[Dict[str, object]]:
    truth = reference_line()
    ref = truth_kpis(truth)
    log = make_log(truth, 20, seed=11)
    base_structure, base_twin, _ = build_twin(log, name="calibrated twin")

    # Sanity: the uncorrupted twin must pass, or a catch rate means nothing.
    clean = verify(base_twin, log, warmup=WARMUP)
    rows: List[Dict[str, object]] = []
    if verbose:
        print(f"E2  clean twin: {len(clean.errors)} error(s), "
              f"{len(clean.warnings)} warning(s)")

    for name, meta in ERROR_CLASSES.items():
        for seed in range(5):
            try:
                mutated, note = inject(base_twin, name, seed=seed)
            except ValueError:
                continue

            t1 = check_static(mutated)
            t1_flag = bool(t1)
            t1_err = any(f.severity == "error" for f in t1)

            full = verify(mutated, log, warmup=WARMUP)
            all_flag = full.flagged()
            codes = ";".join(sorted(set(full.codes())))

            # Damage: how wrong are the twin's answers if the error is missed?
            tp_err: Optional[float] = None
            runnable = True
            try:
                if mutated.is_complete():
                    tp_err = kpi_errors(twin_kpis(mutated), ref)["throughput_per_hr_err_pct"]
                else:
                    runnable = False
            except Exception:
                runnable = False

            rows.append({
                "error_class": name,
                "kind": meta["kind"],
                "seed": seed,
                "change": note,
                "tier1_flagged": t1_flag,
                "tier1_error": t1_err,
                "all_tiers_flagged": all_flag,
                "codes": codes,
                "runnable": runnable,
                "throughput_err_pct": _fmt(tp_err, 2),
            })

    _write("e2_proposer_errors.csv", rows)

    by_class: List[Dict[str, object]] = []
    for name, meta in ERROR_CLASSES.items():
        sub = [r for r in rows if r["error_class"] == name]
        if not sub:
            continue
        dmg = [abs(float(r["throughput_err_pct"])) for r in sub
               if r["throughput_err_pct"] != ""]
        by_class.append({
            "error_class": name,
            "kind": meta["kind"],
            "cases": len(sub),
            "tier1_catch_pct": _fmt(100.0 * sum(bool(r["tier1_flagged"]) for r in sub) / len(sub), 1),
            "all_tiers_catch_pct": _fmt(100.0 * sum(bool(r["all_tiers_flagged"]) for r in sub) / len(sub), 1),
            "unrunnable_cases": sum(not r["runnable"] for r in sub),
            "throughput_damage_pct_mean": _fmt(statistics.fmean(dmg) if dmg else None, 2),
        })
    _write("e2_by_class.csv", by_class)

    n = len(rows)
    t1 = sum(bool(r["tier1_flagged"]) for r in rows)
    allt = sum(bool(r["all_tiers_flagged"]) for r in rows)
    missed = [r for r in rows if not r["all_tiers_flagged"]]
    if verbose:
        print(f"    {n} injected errors: tier 1 caught {t1} ({100 * t1 / n:.0f}%), "
              f"all tiers caught {allt} ({100 * allt / n:.0f}%)")
        for r in missed:
            print(f"      missed: {r['error_class']} ({r['change']}), "
                  f"throughput off by {r['throughput_err_pct']}%")

    # The catch rate alone is not the interesting number: an error that slips
    # through only matters if it moves the twin's answers.  These two aggregates
    # are what the README quotes.
    def _dmg(r: Dict[str, object]) -> Optional[float]:
        v = r["throughput_err_pct"]
        return abs(float(v)) if v != "" else None

    missed_dmg = [d for d in (_dmg(r) for r in missed) if d is not None]
    harmful = [r for r in rows if (d := _dmg(r)) is not None and d > 5.0]
    harmful_caught = sum(bool(r["all_tiers_flagged"]) for r in harmful)

    _write("e2_overall.csv", [{
        "injected": n,
        "tier1_caught": t1,
        "tier1_catch_pct": _fmt(100.0 * t1 / n, 1),
        "all_tiers_caught": allt,
        "all_tiers_catch_pct": _fmt(100.0 * allt / n, 1),
        "missed": len(missed),
        "missed_classes": ";".join(sorted({str(r["error_class"]) for r in missed})),
        "missed_max_damage_pct": _fmt(max(missed_dmg) if missed_dmg else None, 2),
        "missed_mean_damage_pct": _fmt(
            statistics.fmean(missed_dmg) if missed_dmg else None, 2),
        "cases_damage_over_5pct": len(harmful),
        "caught_of_damage_over_5pct": harmful_caught,
        "catch_pct_damage_over_5pct": _fmt(
            100.0 * harmful_caught / len(harmful) if harmful else None, 1),
        "clean_twin_errors": len(clean.errors),
        "clean_twin_warnings": len(clean.warnings),
    }])
    if verbose:
        print(f"    of the {len(harmful)} injected errors that move throughput by "
              f"more than 5%, the checker caught {harmful_caught}")
        if missed_dmg:
            print(f"    worst throughput error among the misses: "
                  f"{max(missed_dmg):.2f}%")
    return rows


# ─── E3: text parameters vs fitted parameters ──────────────────────────────
def _fill_guess(spec: LineSpec, text_params: Dict[str, Dict[str, float]]) -> LineSpec:
    """Structure from text; cycle times from text where stated, everything else
    from a modeller's standing guess."""
    sts: List[StationSpec] = []
    for s in spec.stations:
        p = text_params.get(s.name, {})
        sts.append(replace(
            s,
            mean_time=p.get("mean_time", GUESS["mean_time"]),
            cv=p.get("cv", GUESS["cv"]),
            scrap_rate=p.get("scrap_rate", GUESS["scrap_rate"]),
            mtbf=(p.get("mtbf", GUESS["mtbf"]) if s.can_fail else None),
            mttr=(p.get("mttr", GUESS["mttr"]) if s.can_fail else None),
        ))
    return replace(spec, stations=sts, source="text+guess")


def e3_provenance(verbose: bool = True) -> List[Dict[str, object]]:
    truth = reference_line()
    ref = truth_kpis(truth)
    parsed = parse(DESCRIPTION, name="described line")

    arms: List[Dict[str, object]] = []

    def record(label: str, spec: LineSpec, note: str) -> None:
        k = kpi_errors(twin_kpis(spec), ref)
        rep = verify(spec, log20, warmup=WARMUP)
        arms.append({
            "arm": label,
            "parameter_source": note,
            "throughput_twin": _fmt(k["throughput_per_hr_twin"], 3),
            "throughput_truth": _fmt(k["throughput_per_hr_truth"], 3),
            "throughput_err_pct": _fmt(k["throughput_per_hr_err_pct"], 2),
            "wip_err_pct": _fmt(k["avg_wip_err_pct"], 2),
            "flow_err_pct": _fmt(k["avg_flow_time_min_err_pct"], 2),
            "checker_errors": len(rep.errors),
            "checker_codes": ";".join(sorted(set(rep.codes()))),
        })
        if verbose:
            print(f"    {label:<34} throughput {k['throughput_per_hr_err_pct']:+7.2f}%  "
                  f"WIP {k['avg_wip_err_pct']:+8.2f}%  "
                  f"checker errors {len(rep.errors)}")

    log20 = make_log(truth, 20, seed=11)
    log1 = make_log(truth, 1, seed=11)

    if verbose:
        print("E3  structure comes from the description in every arm; only the "
              "parameters differ")

    record("text + standing guess", _fill_guess(parsed.spec, parsed.text_parameters),
           "cycle times as written in the text, variability and reliability guessed")

    _, twin1, _ = build_twin(log1, name="twin 1d")
    if twin1.is_complete():
        record("fitted from 1 day of log", twin1, "all parameters fitted from the log")
    _, twin20, _ = build_twin(log20, name="twin 20d")
    record("fitted from 20 days of log", twin20, "all parameters fitted from the log")

    # Structure from the text, parameters fitted from the log: the recommended
    # combination, each source used where it is trustworthy.
    hybrid_struct = parsed.spec
    fitted_hybrid, _ = fit(log20.window(WARMUP), hybrid_struct)
    if fitted_hybrid.is_complete():
        record("text structure + fitted parameters", fitted_hybrid,
               "structure from the text, parameters fitted from 20 days of log")

    _write("e3_provenance.csv", arms)
    return arms


# ─── E4: what a log cannot tell you ────────────────────────────────────────
def e4_identifiability(verbose: bool = True) -> List[Dict[str, object]]:
    truth = reference_line()
    ref = truth_kpis(truth)
    log = make_log(truth, 20, seed=11)

    rows: List[Dict[str, object]] = []
    for r in discovery_report(log):
        st = next(s for s in truth.stations if s.name == r["station"])
        rows.append({
            "station": r["station"],
            "position": r["position"],
            "machines_truth": st.machines,
            "machines_found": r["machines"],
            "buffer_truth": st.buffer_size,
            "buffer_found": r["buffer_estimate"],
            "buffer_identified": r["buffer_identified"],
            "note": ("exact: upstream blocking was observed, so the buffer was "
                     "seen full" if r["buffer_identified"] else
                     "lower bound only: this buffer never filled in the log"),
        })

    # Does the unidentified buffer matter?  Build the log-derived twin and then
    # correct only that one buffer; if the KPIs barely move, the missing fact is
    # not a problem for the twin's answers.
    _, twin, _ = build_twin(log, name="twin")
    k_twin = kpi_errors(twin_kpis(twin), ref)
    corrected = replace(twin, stations=[
        replace(s, buffer_size=next(t.buffer_size for t in truth.stations
                                    if t.name == s.name))
        for s in twin.stations])
    k_corr = kpi_errors(twin_kpis(corrected), ref)

    impact = [{
        "variant": "twin as discovered",
        "throughput_err_pct": _fmt(k_twin["throughput_per_hr_err_pct"], 2),
        "wip_err_pct": _fmt(k_twin["avg_wip_err_pct"], 2),
        "flow_err_pct": _fmt(k_twin["avg_flow_time_min_err_pct"], 2),
    }, {
        "variant": "twin with all buffers corrected to the truth",
        "throughput_err_pct": _fmt(k_corr["throughput_per_hr_err_pct"], 2),
        "wip_err_pct": _fmt(k_corr["avg_wip_err_pct"], 2),
        "flow_err_pct": _fmt(k_corr["avg_flow_time_min_err_pct"], 2),
    }]

    _write("e4_identifiability.csv", rows)
    _write("e4_buffer_impact.csv", impact)
    if verbose:
        print("E4  buffers identified exactly: "
              f"{sum(bool(r['buffer_identified']) for r in rows)}/{len(rows)}")
        for r in impact:
            print(f"    {r['variant']:<44} throughput err {r['throughput_err_pct']}%")
    return rows


# ─── E0: the engine's own invariants ───────────────────────────────────────
def e0_invariants(verbose: bool = True) -> List[Dict[str, object]]:
    """Tier 2 on the ground truth and on the log-built twin: evidence that the
    engine, not just the pipeline, is sound."""
    truth = reference_line()
    log = make_log(truth, 20, seed=11)
    _, twin, _ = build_twin(log)
    rows = []
    for label, spec in (("ground truth", truth), ("log-built twin", twin)):
        findings = check_invariants(spec)
        rows.append({
            "spec": label,
            "invariant_errors": sum(f.severity == "error" for f in findings),
            "codes": ";".join(sorted({f.code for f in findings})) or "none",
        })
    _write("e0_invariants.csv", rows)
    if verbose:
        for r in rows:
            print(f"E0  {r['spec']:<16} invariant errors: {r['invariant_errors']}")
    return rows


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    e0_invariants()
    print()
    e1_recovery()
    print()
    e2_proposer_errors()
    print()
    e3_provenance()
    print()
    e4_identifiability()
    print(f"\nresults written to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
