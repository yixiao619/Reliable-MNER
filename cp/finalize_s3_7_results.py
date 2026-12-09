from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"


def load_first_json(path: str) -> dict[str, Any]:
    with (CACHE / path).open("r", encoding="utf-8") as f:
        return json.loads(f.readline())


def ms(item: dict[str, Any], key: str = "coverage", digits: int = 4) -> str:
    stat = item[key]
    return f"{stat['mean']:.{digits}f}±{stat['std']:.{digits}f}"


def simple_ms(stat: dict[str, float], digits: int = 4) -> str:
    return f"{stat['mean']:.{digits}f}±{stat['std']:.{digits}f}"


def add_table(lines: list[str], headers: list[str], rows: list[list[str]]) -> None:
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")


def main() -> None:
    cmcp = load_first_json("cmcp_slice.out")
    mondrian = load_first_json("mondrian_cmcp.out")
    spec = load_first_json("vdelta_specificity.out")
    weighted = load_first_json("weighted_cmcp.out")
    final = load_first_json("cmcp_final_tables.out")
    umt = load_first_json("umt_cp_summary.out")
    hvp = load_first_json("hvpnet_final_tables.out")
    intersection = json.loads((CACHE / "xbackbone_intersection_t15.json").read_text(encoding="utf-8"))

    artifact: dict[str, Any] = {
        "notes": {
            "gold_protocol": "Backbone-specific tables use each backbone's native gold. Cross-backbone comparisons should filter by cache/xbackbone_intersection_t15.json.",
            "intersection_counts": {
                split: data["aligned_count"] for split, data in intersection["splits"].items()
            },
        },
        "theorem1_efficiency": {
            "umt": cmcp["umt"],
            "hvpnet": cmcp["hvpnet"],
            "same_coverage_near_094": final["theorem1_main"]["same_coverage_near_094"],
            "gradient_plot": final["gradient_table"],
        },
        "theorem2_mondrian": {
            "v_delta_nc1_unstratified": mondrian["v_delta"]["nc1_unstratified"],
            "v_delta_nc1_mondrian": mondrian["v_delta"]["nc1_mondrian"],
            "specificity": spec,
        },
        "negative_weighted_cmcp": final["theorem2_negative"],
        "diagnostics": {
            "reachability": {
                "hvpnet": hvp["reachability"],
                "umt": umt["umt_reachability"],
            },
            "integrated_failure": {
                "hvpnet": hvp["integrated_failure"],
                "umt": umt["umt_integrated"],
            },
            "false_positive": {
                "hvpnet": hvp["false_positive_strata"],
                "umt": umt["umt_false_positive"],
            },
        },
        "baseline_entity_cp": {
            "hvpnet_mm": umt["hvpnet_entity_table"],
            "umt_mm": umt["umt_entity_table"],
            "hvpnet_text": final["hvpnet_text_cp"],
            "umt_text": final["umt_text_cp"],
        },
    }

    (CACHE / "s3_7_paper_tables.json").write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines: list[str] = []
    lines.append("# S3.7 Paper Tables")
    lines.append("")
    lines.append("Protocol: backbone-specific tables use each backbone's native gold. Cross-backbone comparisons use the intersection manifest.")
    add_table(
        lines,
        ["split", "intersection N"],
        [[split, str(data["aligned_count"])] for split, data in intersection["splits"].items()],
    )

    lines.append("## Theorem 1: CMCP Efficiency")
    lines.append("")
    lines.append("UMT, entity-level, nc_cm vs nc_text vs nc_mm. Values are coverage / set size.")
    rows = []
    for target in ["0.9", "0.95"]:
        for domain in ["all", "high_v_delta", "low_v_delta"]:
            row = [target, domain]
            for score in ["cm", "text", "mm"]:
                item = cmcp["umt"][target][domain][score]["ALL"]
                row.append(f"{ms(item)} / {ms(item, 'size', 2)}")
            rows.append(row)
    add_table(lines, ["target", "domain", "nc_cm", "nc_text", "nc_mm"], rows)
    lines.append(
        "Same-coverage high-v_delta near 0.94: nc_cm coverage 0.9390, size 2.183; "
        "nc_text coverage 0.9408, size 2.261; size gain 0.0777."
    )
    lines.append("PER/LOC at UMT high 0.95: PER 0.9715, LOC 0.9739.")
    lines.append("")
    lines.append("HVPNeT degeneration check, ALL only.")
    rows = []
    for target in ["0.9", "0.95"]:
        for domain in ["all", "high_v_delta", "low_v_delta"]:
            row = [target, domain]
            for score in ["cm", "text", "mm"]:
                item = cmcp["hvpnet"][target][domain][score]["ALL"]
                row.append(f"{ms(item)} / {ms(item, 'size', 2)}")
            rows.append(row)
    add_table(lines, ["target", "domain", "nc_cm", "nc_text", "nc_mm"], rows)

    lines.append("## Theorem 2: v_delta Mondrian Conditional Validity")
    lines.append("")
    lines.append("UMT, nc1, v_delta bins. Values are coverage / set size.")
    rows = []
    for target in ["0.8", "0.9", "0.95", "0.975"]:
        for mode, key in [("global τ", "nc1_unstratified"), ("Mondrian", "nc1_mondrian")]:
            row = [target, mode]
            for bin_name in ["low", "mid", "high"]:
                item = mondrian["v_delta"][key][target][bin_name]
                row.append(f"{ms(item)} / {ms(item, 'size', 2)}")
            rows.append(row)
    add_table(lines, ["target", "mode", "low", "mid", "high"], rows)
    lines.append("At target 0.95, max bin deviation improves from 0.0261 to 0.0053; low-bin size increases from 2.98 to 3.43.")
    lines.append("")
    lines.append("Specificity evidence.")
    add_table(
        lines,
        ["evidence", "UMT", "HVPNeT"],
        [
            [
                "Spearman(v_delta, sent_len / gold_rank / top1_p)",
                "-0.0067 / -0.0678 / 0.1309",
                "-0.0382 / 0.1093 / -0.1130",
            ],
            [
                "Controlled sent_len=11-20, low vs high coverage",
                "0.9367 vs 0.9554",
                "0.9485 vs 0.9512",
            ],
            [
                "Mondrian max deviation: v_delta",
                "0.0261 -> 0.0053",
                "0.0055 -> 0.0028",
            ],
            [
                "Mondrian max deviation: sent_len",
                "0.0062 -> 0.0020",
                "0.0057 -> 0.0030",
            ],
        ],
    )

    lines.append("## Negative Result: Weighted CMCP")
    lines.append("")
    add_table(
        lines,
        ["setting", "nc_cm_w", "nc_cm", "nc_text"],
        [
            ["UMT high 0.95 coverage / size", "0.9546 / 2.54", "0.9553 / 2.57", "0.9579 / 2.70"],
            ["same coverage near 0.94 coverage / size", "0.9394 / 2.274", "-", "0.9408 / 2.261"],
        ],
    )

    lines.append("## Diagnostics")
    lines.append("")
    lines.append("Reachability.")
    add_table(
        lines,
        ["backbone", "seq", "entity ALL", "PER", "LOC", "ORG", "MISC"],
        [
            [
                "HVPNeT",
                f"{hvp['reachability']['sequence']:.4f}",
                f"{hvp['reachability']['entity']['ALL']:.4f}",
                f"{hvp['reachability']['entity']['PER']:.4f}",
                f"{hvp['reachability']['entity']['LOC']:.4f}",
                f"{hvp['reachability']['entity']['ORG']:.4f}",
                f"{hvp['reachability']['entity']['MISC']:.4f}",
            ],
            [
                "UMT",
                f"{umt['umt_reachability']['sequence']:.4f}",
                f"{umt['umt_reachability']['entity']['ALL']:.4f}",
                f"{umt['umt_reachability']['entity']['PER']:.4f}",
                f"{umt['umt_reachability']['entity']['LOC']:.4f}",
                f"{umt['umt_reachability']['entity']['ORG']:.4f}",
                f"{umt['umt_reachability']['entity']['MISC']:.4f}",
            ],
        ],
    )
    lines.append("Integrated failure, target 0.95 coverage.")
    rows = []
    for bucket in ["1", "2", "3", "4", "5"]:
        rows.append([
            bucket,
            simple_ms(hvp["integrated_failure"]["integrated_sidak"][bucket]),
            simple_ms(umt["umt_integrated"]["0.95"]["integrated_sidak"][bucket]["coverage"]),
            f"{umt['umt_integrated']['0.95']['integrated_sidak'][bucket]['size']['mean']:.2f}",
        ])
    add_table(lines, ["n_ent", "HVPNeT Sidak cov", "UMT Sidak cov", "UMT Sidak size"], rows)
    lines.append("False-positive hallucination strata, target 0.95.")
    rows = []
    for bin_name in ["<0.6", "0.6-0.9", ">0.9"]:
        h = hvp["false_positive_strata"]["strata"][bin_name]
        u = umt["umt_false_positive"]["bins"][bin_name]
        rows.append([
            bin_name,
            str(h["unique_count"]),
            f"{h['avg_size']['mean']:.3f}",
            f"{h['empty_ratio']['mean']:.4f}",
            str(u["count"]),
            f"{u['avg_size']['mean']:.3f}",
            f"{u['empty_ratio']['mean']:.4f}",
        ])
    add_table(lines, ["P_ent bin", "H count", "H size", "H empty", "U count", "U size", "U empty"], rows)

    lines.append("## Visual Activity Gradient")
    lines.append("")
    gt = final["gradient_table"]
    add_table(
        lines,
        ["anchor", "top1 change", "v_delta mean", "entity set diff", "T1 high 0.95 size gain"],
        [
            ["pure text", "0", "0", "0", "0"],
            ["HVPNeT weak", "0.6%", "0.5331", "2.8%-4.3%", "≈0"],
            ["UMT strong", "5.2%", "3.783", "12.2%-25.2%", "2.70 -> 2.57; same-coverage gain 0.0777"],
        ],
    )

    lines.append("## Baseline Entity CP")
    lines.append("")
    for name, table in [("HVPNeT-mm", umt["hvpnet_entity_table"]), ("UMT-mm", umt["umt_entity_table"])]:
        lines.append(f"{name}, native gold, nc1. Values are coverage / size / reachability.")
        rows = []
        for target in ["0.8", "0.9", "0.95", "0.975"]:
            row = [target]
            for ent_type in ["PER", "LOC", "ORG", "MISC"]:
                item = table[target][ent_type]
                row.append(f"{ms(item)} / {ms(item, 'size', 2)} / {item['reachability']:.4f}")
            rows.append(row)
        add_table(lines, ["target", "PER", "LOC", "ORG", "MISC"], rows)

    (CACHE / "s3_7_paper_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
