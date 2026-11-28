"""Bind the latest full test log and source snapshot to a read-only Gate B audit."""
from __future__ import annotations

import re
import subprocess
import sys

from scripts.evaluate_cp02 import sha256, verify_frozen_run
from scripts.phase2a_source import PROJECT, V1_BASE, V1_PROJECT, V2_ROOT, load_json
from src.utils.atomic_state import write_json


def snapshot():
    paths = sorted({p for sub in ("src","scripts","tests","configs","paper") for p in (PROJECT/sub).rglob("*")
                    if p.is_file() and p.suffix in (".py",".yaml",".yml",".tex",".bib") and "__pycache__" not in p.parts})
    paths.extend(PROJECT / name for name in ("TRMC_GAD_MASTER_GUIDE.md", "V1_3_READONLY.json"))
    return {p.relative_to(PROJECT).as_posix():sha256(p) for p in paths}


def freeze_audit():
    gate = V1_BASE / "gate_b"
    freeze = load_json(gate/"score_freeze.json")
    failure = load_json(gate/"evaluation_failure.json")
    files = {name:sha256(gate/name) for name in ("score_freeze.json","approved_plan.json",
             "evaluation_started.json","evaluation.log","evaluation_failure.json")}
    if files["approved_plan.json"] != freeze["plan_sha256"] or files["approved_plan.json"] != failure["plan_sha256"]:
        raise ValueError("Gate B plan no longer matches its frozen receipt")
    if files["evaluation_started.json"] != failure["evaluation_started_sha256"] or files["evaluation.log"] != failure["evaluation_log_sha256"]:
        raise ValueError("Gate B evaluation ledger/log hash mismatch")
    for run, stamps in freeze["runs"].items():
        verify_frozen_run(gate/"isolated_runs"/run,run.split("_")[-2],stamps)
    wiki = gate/"wikipedia_authorized_evaluation"
    for name in ("started.json","test_summary.json"):
        files[f"wikipedia_authorized_evaluation/{name}"] = sha256(wiki/name)
    return {"verified_runs":len(freeze["runs"]),"files_sha256":files}


def verify_archive():
    snapshot = load_json(PROJECT / "V1_3_READONLY.json")
    sources = snapshot["source_snapshot"]
    for file, expected in sources.items():
        if sha256(V1_PROJECT / file) != expected:
            raise ValueError(f"Archived v1.3 code changed: {file}")
    gate = freeze_audit()
    if gate != snapshot["gate_b_readonly_audit"]:
        raise ValueError("Gate B hashes differ from the initial v2.0 audit")
    paper = sha256(V1_PROJECT / "paper" / "main.pdf")
    if paper != load_json(V1_BASE / "paper_assets" / "compile_receipt.json")["pdf_sha256"]:
        raise ValueError("Archived paper differs from its original compiler receipt")
    for path in (V1_BASE, PROJECT / "outputs/mvp_v1.3", V2_ROOT):
        if (path / "phase2_formal/test_evaluation_started.json").exists():
            raise ValueError("Unexpected Phase-2 test evaluation ledger")
    return {"original_snapshot_entries": len(sources), "original_paper_sha256": paper,
            "gate_b": gate, "phase2_test_ledger_exists": False}


def run():
    before = snapshot()
    audit = verify_archive()
    V2_ROOT.mkdir(exist_ok=True, parents=True)
    log = V2_ROOT / "pytest.log"
    with log.open("wb") as handle:
        process = subprocess.run([sys.executable, "-X", "utf8", "-m", "pytest", "--basetemp=.pytest_tmp",
                                  "-q", "tests", "--tb=short"], stdout=handle, stderr=subprocess.STDOUT, cwd=PROJECT)
    log_text = log.read_text(encoding="utf-8", errors="replace")
    counts = re.findall(r"(\d+) passed", log_text)
    skips = sum(map(int, re.findall(r"(\d+) skipped", log_text)))
    failures = sum(map(int, re.findall(r"(\d+) failed", log_text)))
    if snapshot() != before or verify_archive() != audit:
        raise ValueError("Code or archived artifacts changed during regression")
    checked = {
        "exit_code": process.returncode, "passed": int(counts[-1]) if counts else 0,
        "failed": failures, "skips": skips,
        "log": log.relative_to(PROJECT).as_posix(), "log_sha256": sha256(log),
        "source_files_sha256": before, "archive": audit,
    }
    registry = V2_ROOT / "metrics_registry.json"
    if registry.is_file():
        checked["validation_registry_sha256"] = sha256(registry)
    compilation = V2_ROOT / "paper_assets/compile_receipt.json"
    if compilation.is_file():
        paper = load_json(compilation)
        manuscript = PROJECT / paper.get("pdf", "paper/main.pdf")
        if sha256(manuscript) != paper["pdf_sha256"]:
            raise ValueError("Manuscript hash differs from its compile receipt")
        checked["v2_manuscript"] = manuscript.relative_to(PROJECT).as_posix()
        checked["v2_manuscript_sha256"] = paper["pdf_sha256"]
    write_json(V2_ROOT / "pytest_receipt.json", checked)
    print(log_text, end="")
    if process.returncode or skips or not checked["passed"]:
        raise SystemExit(process.returncode or 1)


if __name__=="__main__":
    raise SystemExit(run())
