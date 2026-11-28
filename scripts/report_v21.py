"""Evaluate exact fusion changes on frozen validation channels and new UCI runs."""
import pandas as pd

from scripts.report_v2_validation import LockedValidation, TRACKS, locked_scores, paired_delta
from scripts.phase2a_evaluation import evaluate
from scripts.phase2a_source import V1_PROJECT, V2_ROOT, load_json
from scripts.evaluate_cp02 import sha256
from src.models.reliability import fuse_scores_availability
from src.utils.atomic_state import write_json

def decouple(data):
    result, _ = fuse_scores_availability(
        *(data[k].to_numpy() for k in ("qS","qA","qT","aS","aA","aT","r_it")),
        use_reliability=False,
    )
    return data.assign(final_score=result)

def main():
    old = V1_PROJECT / "branches/v2.0/outputs/mvp_v2.0/metrics_registry.json"
    original = load_json(old)
    context = LockedValidation()
    uci = TRACKS[-1][0]
    records = [r for r in original["records"] if r["version"] == "reference"
               or (r["model"] == "M3" and (r["version"] == "v2.0") == (r["task"] == uci))]
    references = {}
    for row in original["records"]:
        if row.get("reliability") != "q75":
            continue
        task, epochs = row["task"], row["epochs"]
        scores = locked_scores(V1_PROJECT / row["scores"], row["scores_sha256"])
        references[task, epochs] = scores
        records.append(row)
        changed = decouple(scores)
        metrics = context.edge(changed) if task == uci else evaluate(changed, context.source_tasks(task))
        records.append(dict(task=task, epochs=epochs, model="M4-Decoupled", metrics=metrics,
                            source_scores_sha256=row["scores_sha256"]))
    intervals = {}
    for epochs in (1, 3):
        job = V2_ROOT / "runs" / uci / f"Structural_Q75_e{epochs}"
        path = job / "run/scores.parquet"
        receipt = load_json(path.with_name("completion.json"))
        assert set(load_json(job / "isolation.json").values()) == {"access_denied"}
        assert sha256(path.with_name("last.pt")) == receipt["files_sha256"]["last.pt"]
        scores = locked_scores(path, receipt["scores_sha256"])
        for method, data in (("Structure Q75", scores), ("Structure Decoupled", decouple(scores))):
            records.append(dict(task=uci,epochs=epochs,model=method,metrics=context.edge(data),
                                scores_sha256=receipt["scores_sha256"]))
            intervals[f"{method} e{epochs}"] = paired_delta(context, references[uci, 1], data)
    labels = [label for _,_,label in TRACKS]
    methods = {}
    for r in records:
        name = r["model"]
        if name == "M4":
            name = "M4-Q75"
        if r["task"] == uci and name in ("M3","M4-Q75","M4-Decoupled","Structure Q75","Structure Decoupled"):
            name += f" e{r['epochs']}"
        methods.setdefault(name,{})
        for task, key, label in TRACKS:
            if task == r["task"]:
                methods[name][label] = r["metrics"][key]
    lines = ["| 方法 | " + " | ".join(labels) + " |", "|---|" + "---:|"*5]
    for name, cells in methods.items():
        vals = [f"{cells[l]['auroc']:.4f} / {cells[l]['ap']:.6f}" if l in cells else "—" for l in labels]
        lines.append("| " + " | ".join([name,*vals]) + " |")
    print("\n".join(lines))
    (V2_ROOT/"validation_comparison.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    write_json(V2_ROOT/"v21_validation.json",dict(source_registry_sha256=sha256(old),records=records,
               structural_dual_delta_intervals=intervals))
    print(intervals)

if __name__ == "__main__":
    main()
