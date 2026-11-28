"""Round 5B master comparison table: per-seed AUROC/AP, mean±sd, paired deltas.

Reads only existing per-seed metric files (no reruns) and writes
``outputs/mvp_v2.2/round5/round5_master_comparison.csv`` plus a markdown twin.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import pandas as pd

BRANCH = Path(__file__).resolve().parents[1]
OUT = BRANCH / "outputs/mvp_v2.2/round5"
COHORTS = ("uniform", "source_matched", "dual_matched", "dual_matched_novel")
VARIANTS = [
    ("E1a_pair_history", "e01a_pair_history"),
    ("E1b_topology", "e01b_topology"),
    ("E1a+b_fusion", "e01a_plus_b"),
    ("E00_control", "e00_control"),
    ("E02_uniform_only", "e02_uniform_only"),
    ("E03_matched_only", "e03_matched_only"),
    ("E04a_no_direct_prefix", "e04_no_direct_prefix"),
    ("E04b_no_all_explicit", "e04b_no_all_explicit"),
    ("E05_no_conditioned", "e05_no_conditioned_attention"),
    ("R1_novel_stratified", "r1_novel_stratified"),
    ("R1_no_conditioned", "r1_no_conditioned"),
    ("R2_familiarity_dropout", "r2_familiarity_dropout"),
]


def load(variant: str) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    for path in sorted((OUT / variant).glob("seed*/" + f"{variant}_metrics.json")):
        seed = int(path.parent.name.replace("seed", ""))
        rows[seed] = json.loads(path.read_text(encoding="utf-8"))["metrics"]
    return rows


def paired(left: dict[int, dict], right: dict[int, dict], cohort: str) -> tuple[float, float, int]:
    common = sorted(set(left) & set(right))
    if len(common) < 2:
        return float("nan"), float("nan"), len(common)
    diffs = [left[s][cohort]["auroc"] - right[s][cohort]["auroc"] for s in common]
    return statistics.fmean(diffs), statistics.stdev(diffs), len(common)


def main() -> None:
    control = load("e00_control")
    records, summary = [], []
    for label, variant in VARIANTS:
        data = load(variant)
        if not data:
            continue
        for seed, metrics in sorted(data.items()):
            for cohort in COHORTS:
                item = metrics.get(cohort, {})
                records.append({"variant": label, "seed": seed, "cohort": cohort,
                                "auroc": item.get("auroc"), "ap": item.get("ap"),
                                "rows": item.get("rows"), "positives": item.get("positives"),
                                "coverage": item.get("coverage")})
        for cohort in COHORTS:
            aucs = [m[cohort]["auroc"] for m in data.values() if m.get(cohort, {}).get("auroc") is not None]
            aps = [m[cohort]["ap"] for m in data.values() if m.get(cohort, {}).get("ap") is not None]
            delta, delta_sd, pairs = paired(data, control, cohort) if variant != "e00_control" else (0.0, 0.0, len(data))
            summary.append({"variant": label, "cohort": cohort, "seeds": len(data),
                            "auroc_mean": statistics.fmean(aucs) if aucs else None,
                            "auroc_sd": statistics.stdev(aucs) if len(aucs) > 1 else None,
                            "ap_mean": statistics.fmean(aps) if aps else None,
                            "ap_sd": statistics.stdev(aps) if len(aps) > 1 else None,
                            "delta_vs_e00": delta, "delta_sd": delta_sd, "paired_seeds": pairs})
    frame = pd.DataFrame(summary)
    frame.to_csv(OUT / "round5_master_comparison.csv", index=False)
    pd.DataFrame(records).to_csv(OUT / "round5_master_per_seed.csv", index=False)
    markdown = ["| variant | cohort | seeds | AUROC mean±sd | AP mean±sd | Δ vs E00 (paired) |",
                "|---|---|---:|---|---|---|"]
    for row in frame.itertuples():
        markdown.append(
            f"| {row.variant} | {row.cohort} | {row.seeds} | "
            f"{row.auroc_mean:.4f}±{0 if row.auroc_sd is None else row.auroc_sd:.4f} | "
            f"{row.ap_mean:.4f}±{0 if row.ap_sd is None else row.ap_sd:.4f} | "
            f"{row.delta_vs_e00:+.4f}±{0 if row.delta_sd != row.delta_sd else row.delta_sd:.4f} |")
    (OUT / "round5_master_comparison.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print("\n".join(markdown))


if __name__ == "__main__":
    main()
