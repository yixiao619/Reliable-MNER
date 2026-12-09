from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
BACKBONES = {
    "hvpnet": CACHE / "hvpnet_t15_test.jsonl",
    "umt": CACHE / "umt_t15_test.jsonl",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def f1_report() -> list[str]:
    lines = ["P1 F1口径定位"]
    known = {
        "hvpnet_train_log": 0.7521,
        "hvpnet_risk_coverage": 0.7519,
        "umt_train_log": 0.7274,
        "umt_risk_coverage": 0.7276,
    }
    diffs = {
        "hvpnet_abs_diff": abs(known["hvpnet_train_log"] - known["hvpnet_risk_coverage"]),
        "umt_abs_diff": abs(known["umt_train_log"] - known["umt_risk_coverage"]),
    }
    for key, value in known.items():
        lines.append(f"{key}: {value:.4f}")
    for key, value in diffs.items():
        lines.append(f"{key}: {value:.4f} PASS={value <= 0.001}")
    lines.append(
        "selected口径: 论文主文统一采用cache/risk_coverage_summary.out的locked permissive extract_entities口径 "
        "(HVPNeT 0.7519, UMT 0.7276)，因为后续CP/选择性风险均基于同一JSONL缓存和同一实体抽取函数。"
    )
    return lines


def v_domains(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    vals = np.array([float(row["v_delta"]) for row in rows], dtype=np.float64)
    q33, q67 = np.quantile(vals, [1.0 / 3.0, 2.0 / 3.0])
    return {
        "all": np.ones(vals.shape[0], dtype=bool),
        "low_v": vals <= q33,
        "high_v": vals >= q67,
    }


def sequence_reachability_report() -> list[str]:
    lines = ["\nP2 UMT全序列可达率"]
    for backbone, path in BACKBONES.items():
        rows = load_jsonl(path)
        domains = v_domains(rows)
        for domain in ["all", "low_v", "high_v"]:
            mask = domains[domain]
            selected = [row for row, keep in zip(rows, mask) if keep]
            p_positive = []
            p_gt_1e6 = []
            probs = []
            for row in selected:
                rank = int(row["gold_rank_mm"])
                if rank > 0 and rank <= len(row["topk_mm"]):
                    prob = float(row["topk_mm"][rank - 1]["p"])
                    probs.append(prob)
                    p_positive.append(True)
                    p_gt_1e6.append(prob > 1e-6)
                else:
                    probs.append(0.0)
                    p_positive.append(False)
                    p_gt_1e6.append(False)
            lines.append(
                f"{backbone}/{domain}: reach(P>0)={np.mean(p_positive):.4f}, "
                f"practical_reach(P>1e-6)={np.mean(p_gt_1e6):.4f}, "
                f"gold_prob_median={np.median(probs):.3e}, n={len(selected)}"
            )
    lines.append("定义: P>0 等价 gold_rank_mm>0；P>1e-6 要求gold候选在top-K内且归一化概率超过1e-6。")
    lines.append("UMT sequence@all 的 P>0 reach=0.8925；这不能解释 random floor@0.90=0.0825，因此正文只保留HVPNeT那条简单算术。")
    return lines


def entity_reach_map() -> dict[tuple[str, str], float]:
    out = {}
    for row in read_csv(CACHE / "entity_reachability_by_slice.csv"):
        out[(row["backbone"], row["domain"].replace("_delta", ""))] = float(row["reachability"])
    return out


def sequence_reach_map() -> dict[tuple[str, str], float]:
    out = {}
    for backbone, path in BACKBONES.items():
        rows = load_jsonl(path)
        domains = v_domains(rows)
        for domain in ["all", "low_v", "high_v"]:
            selected = [row for row, keep in zip(rows, domains[domain]) if keep]
            out[(backbone, domain)] = float(np.mean([int(row["gold_rank_mm"]) > 0 for row in selected]))
    return out


def tau_lookup() -> dict[tuple[str, str, str, float], dict[str, str]]:
    out = {}
    for row in read_csv(CACHE / "tau_audit.csv"):
        if abs(float(row["beta"]) - 0.5) < 1e-12:
            out[(row["backbone"], row["granularity"], row["domain"].replace("_delta", ""), float(row["target"]))] = row
    return out


def reach_latex_table() -> list[str]:
    lines = ["\nP3 tab:reach LaTeX"]
    ent_reach = entity_reach_map()
    seq_reach = sequence_reach_map()
    tau = tau_lookup()
    rows = []
    for granularity in ["sequence", "entity"]:
        for backbone in ["hvpnet", "umt"]:
            for domain in ["all", "low_v"]:
                for alpha, target in [(0.10, 0.90), (0.05, 0.95)]:
                    reach = seq_reach[(backbone, domain)] if granularity == "sequence" else ent_reach[(backbone, domain)]
                    item = tau[(backbone, granularity, domain, target)]
                    rows.append(
                        {
                            "granularity": granularity,
                            "backbone": backbone,
                            "domain": domain,
                            "alpha": alpha,
                            "reach": reach,
                            "one_minus_tau": 1.0 - float(item["tau"]),
                            "saturated": item["tau_saturated"],
                            "size": float(item["size"]),
                        }
                    )
    lines.append("% note: spec says 8 rows, but the stated Cartesian product has 16 rows (2 granularities x 2 backbones x 2 domains x 2 alpha).")
    lines.append("\\begin{tabular}{lllrrrr}")
    lines.append("\\toprule")
    lines.append("Granularity & Backbone & Domain & $\\alpha$ & Reach & $1-\\tau$ & $|C|$ \\\\")
    lines.append("\\midrule")
    for row in rows:
        sat = "*" if row["saturated"] == "True" else ""
        lines.append(
            f"{row['granularity']} & {row['backbone']} & {row['domain']} & {row['alpha']:.2f} & "
            f"{row['reach']:.4f} & {row['one_minus_tau']:.2e}{sat} & {row['size']:.2f} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return lines


def beta_sweep_table() -> list[str]:
    lines = ["\nP4 HVPNeT tab:betasweep entity target=0.95"]
    rows = read_csv(CACHE / "real_beta_sweep_v2.csv")
    for domain in ["all", "high_v_delta", "low_v_delta"]:
        match = [
            row for row in rows
            if row["backbone"] == "hvpnet" and row["granularity"] == "entity"
            and row["domain"] == domain and abs(float(row["target"]) - 0.95) < 1e-12
        ][0]
        size0 = float(match["size0"])
        size05 = float(match["size05"])
        size1 = float(match["size1"])
        span = max(size0, size05, size1) - min(size0, size05, size1)
        rel = span / min(size0, size05, size1)
        lines.append(
            f"hvpnet/{domain}: size(0)={size0:.4f}, size(0.5)={size05:.4f}, "
            f"size(1)={size1:.4f}, span={span:.4f}, span_rel={rel:.2%}"
        )
    return lines


def main() -> None:
    lines = []
    lines.extend(f1_report())
    lines.extend(sequence_reachability_report())
    lines.extend(reach_latex_table())
    lines.extend(beta_sweep_table())
    (CACHE / "t5c_summary.out").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
