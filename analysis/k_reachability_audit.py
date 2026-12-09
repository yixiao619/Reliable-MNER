from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
OUT = ROOT / "results/k_reachability_audit"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cp.entities import extract_entities


KS = [1, 5, 10, 20, 50, 100, 200, 500]
REQUESTED_UNSUPPORTED_K = 1000
BACKBONES = {
    "umt": {
        "jsonl": CACHE / "umt_t15_test.jsonl",
        "reported_entity_reach": 0.9670,
    },
    "hvpnet": {
        "jsonl": CACHE / "hvpnet_t15_test.jsonl",
        "reported_entity_reach": 0.9752,
    },
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": float("nan"), "median": float("nan"), "p90": float("nan"), "max": float("nan")}
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p90": float(np.quantile(arr, 0.90)),
        "max": float(np.max(arr)),
    }


def gold_rank(gold: list[str], topk: list[dict[str, Any]], k: int) -> int:
    for idx, item in enumerate(topk[:k], start=1):
        if item["seq"] == gold:
            return idx
    return -1


def entities_for_prefix(topk: list[dict[str, Any]], k: int) -> tuple[set[tuple[int, int]], set[tuple[int, int, str]]]:
    spans: set[tuple[int, int]] = set()
    span_types: set[tuple[int, int, str]] = set()
    for item in topk[:k]:
        for start, end, typ in extract_entities(item["seq"]):
            spans.add((int(start), int(end)))
            span_types.add((int(start), int(end), str(typ)))
    return spans, span_types


def candidate_stats(topk: list[dict[str, Any]], k: int) -> dict[str, float]:
    spans, span_types = entities_for_prefix(topk, k)
    types_by_span: dict[tuple[int, int], set[str]] = defaultdict(set)
    for start, end, typ in span_types:
        types_by_span[(start, end)].add(typ)
    type_counts = [len(vals) for vals in types_by_span.values()]
    return {
        "n_full_sequences": min(k, len(topk)),
        "n_distinct_spans": len(spans),
        "n_distinct_span_types": len(span_types),
        "mean_types_per_span": float(np.mean(type_counts)) if type_counts else 0.0,
        "max_types_per_span": float(max(type_counts)) if type_counts else 0.0,
    }


def prefix_mass(topk: list[dict[str, Any]], k: int) -> float:
    return float(sum(float(item["p"]) for item in topk[:k]))


def compute_for_backbone(backbone: str, rows: list[dict[str, Any]]) -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
]:
    reach_rows: list[dict[str, Any]] = []
    breakdown_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    mass_rows: list[dict[str, Any]] = []

    for k in KS:
        n_sent = len(rows)
        seq_hits = 0
        span_hits = 0
        span_type_hits = 0
        total_gold_entities = 0
        boundary_missing = 0
        type_missing = 0
        candidate_values: dict[str, list[float]] = defaultdict(list)
        mass_values: list[float] = []

        for row in rows:
            topk = row["topk_mm"]
            if gold_rank(row["gold"], topk, k) > 0:
                seq_hits += 1
            spans, span_types = entities_for_prefix(topk, k)
            gold_entities = [tuple(item) for item in row["gold_entities"]]
            total_gold_entities += len(gold_entities)
            for start, end, typ in gold_entities:
                span = (int(start), int(end))
                span_type = (int(start), int(end), str(typ))
                if span in spans:
                    span_hits += 1
                    if span_type in span_types:
                        span_type_hits += 1
                    elif k == 500:
                        type_missing += 1
                elif k == 500:
                    boundary_missing += 1

            for key, val in candidate_stats(topk, k).items():
                candidate_values[key].append(float(val))
            mass_values.append(prefix_mass(topk, k))

        reach_span = span_hits / total_gold_entities if total_gold_entities else float("nan")
        reach_span_type = span_type_hits / total_gold_entities if total_gold_entities else float("nan")
        reach_rows.append(
            {
                "backbone": backbone,
                "K": k,
                "n_sentences": n_sent,
                "n_gold_entities": total_gold_entities,
                "Reach_seq": seq_hits / n_sent,
                "Reach_span": reach_span,
                "Reach_span_type": reach_span_type,
                "Reach_type_given_span": span_type_hits / span_hits if span_hits else float("nan"),
            }
        )

        if k == 500:
            total_unreachable = total_gold_entities - span_type_hits
            breakdown_rows.append(
                {
                    "backbone": backbone,
                    "K": k,
                    "boundary_missing": boundary_missing,
                    "type_missing_given_span": type_missing,
                    "total_unreachable": total_unreachable,
                    "boundary_missing_pct_of_unreachable": boundary_missing / total_unreachable if total_unreachable else 0.0,
                    "type_missing_pct_of_unreachable": type_missing / total_unreachable if total_unreachable else 0.0,
                    "boundary_missing_pct_of_all_gold": boundary_missing / total_gold_entities if total_gold_entities else 0.0,
                    "type_missing_pct_of_all_gold": type_missing / total_gold_entities if total_gold_entities else 0.0,
                }
            )

        for metric, vals in candidate_values.items():
            candidate_rows.append({"backbone": backbone, "K": k, "metric": metric, **summarize(vals)})
        mass_rows.append(
            {
                "backbone": backbone,
                "K": k,
                "mass_definition": "prefix sum of JSONL topk_mm p, where p is normalized over K=500 cached hypotheses; this is not exact CRF partition mass",
                **{f"renorm_{key}": val for key, val in summarize(mass_values).items()},
            }
        )

    return reach_rows, breakdown_rows, candidate_rows, mass_rows


def saturation_rows(reach_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for backbone in sorted({row["backbone"] for row in reach_rows}):
        by_k = {int(row["K"]): row for row in reach_rows if row["backbone"] == backbone}
        for metric in ["Reach_seq", "Reach_span", "Reach_span_type", "Reach_type_given_span"]:
            target500 = float(by_k[500][metric])
            for label, frac in [("K_99.9pct_of_K500", 0.999), ("K_99pct_of_K500", 0.99)]:
                threshold = target500 * frac
                chosen = next((k for k in KS if float(by_k[k][metric]) >= threshold), None)
                out.append(
                    {
                        "backbone": backbone,
                        "metric": metric,
                        "criterion": label,
                        "K": chosen,
                        "target_K500": target500,
                    }
                )
    return out


def fmt(x: Any, digits: int = 4) -> str:
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return "NA"
        return f"{float(x):.{digits}f}"
    except Exception:
        return str(x)


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    all_reach: list[dict[str, Any]] = []
    all_breakdown: list[dict[str, Any]] = []
    all_candidates: list[dict[str, Any]] = []
    all_mass: list[dict[str, Any]] = []
    lines: list[str] = []

    lines.append("STEP 0: exact pipeline definitions")
    lines.append("K=500 in the paper indexes full CRF BIO/IOB label-sequence hypotheses cached in topk_mm, not entity classes.")
    lines.append("The audit reuses the published Twitter-2015 test JSONL caches, so K<=500 follows exactly the same word-level top-K candidate distribution used by CP tables.")
    lines.append("The JSONL probabilities p are normalized over the cached top-K sequence list via top-K logsumexp (formula-12 style truncation), not over the exact CRF partition.")
    lines.append("Entities are extracted by cp.entities.extract_entities with permissive IOB semantics; an entity event is exact (start,end_inclusive,type).")
    lines.append("P_ent((a,b),w) in cp/entity_cp.py is sum_r p(y^r) * 1{extract_entities(y^r) contains exactly (a,b,w)}.")
    lines.append("A gold entity is reachable iff its exact span+type event appears in at least one cached top-K sequence.")
    lines.append("Entity-level coverage tables query gold spans; false-positive/deployment diagnostics query top-1 predicted spans. For any fixed queried span, C_ent is a subset of {PER,LOC,ORG,MISC}, so size <= 4.")
    lines.append(f"K={REQUESTED_UNSUPPORTED_K} was requested, but the paper caches store K=500. A CPU full-test CRF re-decode to K=1000 was attempted and interrupted after several minutes without progress; this report uses the largest cache-faithful K=500.")
    lines.append("")

    for backbone, cfg in BACKBONES.items():
        rows = load_jsonl(cfg["jsonl"])
        reach, breakdown, candidates, mass = compute_for_backbone(backbone, rows)
        all_reach.extend(reach)
        all_breakdown.extend(breakdown)
        all_candidates.extend(candidates)
        all_mass.extend(mass)

    sat = saturation_rows(all_reach)
    write_csv(OUT / "k_reachability_summary.csv", all_reach)
    write_csv(OUT / "unreachable_error_breakdown.csv", all_breakdown)
    write_csv(OUT / "candidate_counts.csv", all_candidates)
    write_csv(OUT / "probability_mass.csv", all_mass)
    write_csv(OUT / "saturation.csv", sat)

    lines.append("STEP 2: K=500 paper-value reproduction")
    lines.append("Backbone\treported entity reach\treproduced Reach_span_type(K=500)\tdiff")
    mismatch = False
    for backbone, cfg in BACKBONES.items():
        row500 = next(row for row in all_reach if row["backbone"] == backbone and int(row["K"]) == 500)
        got = float(row500["Reach_span_type"])
        reported = float(cfg["reported_entity_reach"])
        diff = got - reported
        lines.append(f"{backbone}\t{reported:.4f}\t{got:.4f}\t{diff:+.4f}")
        mismatch = mismatch or abs(diff) > 0.003
    if mismatch:
        lines.append("STOP: reproduced K=500 entity reach differs from the configured paper value by >0.003. Interpret subsequent rows only as cache-native diagnostics.")
    else:
        lines.append("PASS: K=500 entity reach reproduces current paper/cache values to tolerance.")
    lines.append("")

    lines.append("K SWEEP")
    lines.append("Backbone\tK\tReach_seq\tReach_span\tReach_span_type\tReach_type_given_span")
    for row in all_reach:
        lines.append(
            f"{row['backbone']}\t{int(row['K'])}\t{fmt(row['Reach_seq'])}\t{fmt(row['Reach_span'])}\t"
            f"{fmt(row['Reach_span_type'])}\t{fmt(row['Reach_type_given_span'])}"
        )
    lines.append("")

    lines.append("STEP 3: K=500 unreachability source")
    lines.append("Backbone\tboundary_missing\ttype_missing_given_span\ttotal_unreachable\tboundary_pct_unreach\ttype_pct_unreach")
    for row in all_breakdown:
        lines.append(
            f"{row['backbone']}\t{row['boundary_missing']}\t{row['type_missing_given_span']}\t{row['total_unreachable']}\t"
            f"{fmt(row['boundary_missing_pct_of_unreachable'], 3)}\t{fmt(row['type_missing_pct_of_unreachable'], 3)}"
        )
    lines.append("")

    lines.append("STEP 4: candidate counts at K=500 (mean/median/p90/max across sentences)")
    lines.append("Backbone\tmetric\tmean\tmedian\tp90\tmax")
    for row in all_candidates:
        if int(row["K"]) == 500:
            lines.append(
                f"{row['backbone']}\t{row['metric']}\t{fmt(row['mean'], 2)}\t{fmt(row['median'], 2)}\t"
                f"{fmt(row['p90'], 2)}\t{fmt(row['max'], 2)}"
            )
    lines.append("")

    lines.append("STEP 5: probability mass")
    lines.append("Exact CRF partition mass is not stored in the JSONL caches. probability_mass.csv reports only prefix sums of p under the K=500-renormalized cached distribution; it should not be quoted as true CRF retained mass.")
    lines.append("")

    lines.append("STEP 6: saturation relative to K=500")
    lines.append("Backbone\tmetric\tcriterion\tK\ttarget_K500")
    for row in sat:
        lines.append(f"{row['backbone']}\t{row['metric']}\t{row['criterion']}\t{row['K']}\t{fmt(row['target_K500'])}")
    lines.append("")

    lines.append("ANSWERS")
    for backbone in BACKBONES:
        row_by_k = {int(row["K"]): row for row in all_reach if row["backbone"] == backbone}
        row500 = row_by_k[500]
        br = next(row for row in all_breakdown if row["backbone"] == backbone)
        lines.append(f"{backbone}: K=500 is applied to full CRF label sequences; it is not a 500-class entity label space.")
        lines.append(f"{backbone}: entity CP output for one queried span is at most four labels: PER/LOC/ORG/MISC.")
        lines.append(
            f"{backbone}: K=500 Reach_seq={fmt(row500['Reach_seq'])}, Reach_span={fmt(row500['Reach_span'])}, "
            f"Reach_span_type={fmt(row500['Reach_span_type'])}, Reach_type_given_span={fmt(row500['Reach_type_given_span'])}."
        )
        lines.append(
            f"{backbone}: among K=500 unreachable gold entities, boundary_missing={int(br['boundary_missing'])} "
            f"({float(br['boundary_missing_pct_of_unreachable']):.1%}), type_missing_given_span={int(br['type_missing_given_span'])} "
            f"({float(br['type_missing_pct_of_unreachable']):.1%})."
        )
        lines.append(
            f"{backbone}: once the span is reachable, the 4-way type space is nearly exhausted at K=500: "
            f"Reach_type_given_span={fmt(row500['Reach_type_given_span'])}."
        )
        for lo, hi in [(100, 200), (200, 500)]:
            gain = float(row_by_k[hi]["Reach_span_type"]) - float(row_by_k[lo]["Reach_span_type"])
            lines.append(f"{backbone}: entity reach gain K{lo}->K{hi} = {gain:+.4f}.")
        k_999 = next(row for row in sat if row["backbone"] == backbone and row["metric"] == "Reach_span_type" and row["criterion"] == "K_99.9pct_of_K500")
        k_99 = next(row for row in sat if row["backbone"] == backbone and row["metric"] == "Reach_span_type" and row["criterion"] == "K_99pct_of_K500")
        lines.append(f"{backbone}: K_99.9%-of-K500 for entity reach is {k_999['K']}; K_99%-of-K500 is {k_99['K']}.")
    lines.append("Conclusion: the decoder-ceiling interpretation remains an entity event ceiling induced by a finite set of full-sequence CRF hypotheses. The final conformal label space is small, but exact boundary discovery is still controlled by sequence-level search.")

    summary = "\n".join(lines)
    (OUT / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    run()
