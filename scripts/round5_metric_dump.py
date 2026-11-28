"""Dump round5 AUROC/AP for variants across seeds plus 3-seed means (read-only helper)."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs" / "mvp_v2.2" / "round5"
COHORTS = ("uniform", "source_matched", "dual_matched", "dual_matched_novel")


def rows(variant: str) -> list[tuple[str, dict]]:
    out = []
    for path in sorted(BASE.glob(f"{variant}/seed*/{variant}_metrics.json")):
        seed = path.parent.name.replace("seed", "")
        data = json.loads(path.read_text(encoding="utf-8"))["metrics"]
        out.append((seed, {c: {"auroc": data.get(c, {}).get("auroc"), "ap": data.get(c, {}).get("ap")} for c in COHORTS}))
    return out


def dump(variant: str) -> None:
    for seed, metrics in rows(variant):
        line = " | ".join(
            f"{c}: {m['auroc']:.4f}/{m['ap']:.4f}" if m["auroc"] is not None else f"{c}: NA/NA"
            for c, m in metrics.items()
        )
        print(f"{variant} seed{seed}  {line}")
    acc = [r[1] for r in rows(variant)]
    if len(acc) > 1:
        means = {}
        for c in COHORTS:
            aucs = [m[c]["auroc"] for m in acc if m[c]["auroc"] is not None]
            aps = [m[c]["ap"] for m in acc if m[c]["ap"] is not None]
            means[c] = (statistics.fmean(aucs) if aucs else None, statistics.fmean(aps) if aps else None)
        line = " | ".join(
            f"{c}: {v[0]:.4f}/{v[1]:.4f}" if v[0] is not None else f"{c}: NA/NA"
            for c, v in means.items()
        )
        print(f"{variant} MEAN(n={len(acc)})  {line}")


if __name__ == "__main__":
    for variant in sys.argv[1:]:
        dump(variant)
