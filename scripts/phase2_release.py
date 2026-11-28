"""Release requires complete isolated validation and a common, frozen model matrix."""
from __future__ import annotations

import yaml
from scripts.phase2a_source import PROJECT, ROOT, load_json
from scripts.evaluate_cp02 import sha256


def val_release(records, ledger):
    cfg = yaml.safe_load((PROJECT / "configs/phase2_datasets.yaml").read_text(encoding="utf-8-sig"))
    global_gates = cfg["global_protocol"]["val_release_gates"]
    problems = []
    if any(x["status"] != "DONE" for x in ledger["tasks"].values()):
        problems.append("At least one validation job has no completed receipt")
    receipt = ROOT / "pytest_receipt.json"
    pytest_ok = False
    if receipt.is_file():
        test = load_json(receipt)
        from scripts.phase2_verify_release import snapshot, freeze_audit
        pytest_ok = (test["exit_code"] == 0 and test["passed"] > 0 and not test["skips"] and
                      test["log_sha256"] == sha256(PROJECT / test["log"]) and
                      test["source_files_sha256"] == snapshot() and
                      test["gate_b_readonly_audit"] == freeze_audit())
    if not pytest_ok:
        problems.append("Missing full pytest success receipt for the running source revision")
    for item in records:
        if item["model"] in ("ARES","GeneralDyG","SLADE","RustGraph-Causal","causal-CLDG","TADDY") and not item.get("isolation"):
            problems.append(f"{item['task']}/{item['model']} lacks proven isolation")
    for track in cfg["primary_tracks"]:
        required = {**global_gates, **cfg["datasets"][track].get("val_release_gates", {})}
        item = next((r for r in records if r["task"] == track and r["model"] == "M4"), None)
        if item is None:
            problems.append(f"{track} is missing M4")
            continue
        for variant, metrics in item["metrics"].items():
            if variant == "source_matched_paired":
                continue
            if metrics["auroc"] <= required["min_val_auroc"]:
                problems.append(f"{track}/{variant} AUROC={metrics['auroc']:.6f} below the approved release rule")
            if (metrics["temporal_coverage"] or 0) < required["min_val_temporal_coverage"]:
                problems.append(f"{track}/{variant} temporal coverage below the approved release rule")
        if (item["train_temporal_mad"] or 0) <= required["min_train_temporal_mad"]:
            problems.append(f"{track} temporal score MAD below the approved release rule")
    # Full model comparison is released only after the latest resource patch
    # has an instrumented receipt, including explicit hardware-unavailable states.
    resource_patch = ROOT / "resource_measurement_receipt.json"
    if not resource_patch.is_file() or not load_json(resource_patch).get("complete"):
        problems.append("Full resource telemetry requires the independent measurement pass")
    temporal = ROOT / "uci_edge_temporal_objective_diagnostic.json"
    if not temporal.is_file() or not load_json(temporal).get("gradient_objective_active"):
        problems.append("UCI edge temporal InfoNCE is inactive in v1.3 because the edge runner does not pass historical negatives")
    return {"passed": not problems, "reasons": problems, "test_labels_opened": False}
