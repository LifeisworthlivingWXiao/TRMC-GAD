"""Build the manuscript's evidence registry, render tables, and audit exact provenance."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import math
from pathlib import Path
import re
import statistics

from scripts.evaluate_cp02 import sha256
from scripts.phase2a_baselines import BASELINES, TRACKS
from scripts.phase2a_source import PROJECT, MODES, V1_BASE, V1_PROJECT, V2_ROOT, load_json
from scripts.report_v2_validation import REGISTRY as V2_REGISTRY, TRACKS as VAL_COHORTS, row_label
from src.utils.atomic_state import write_json

ROOT = V1_BASE / "phase2_val_ablation"
ASSETS = V2_ROOT / "paper_assets"
TABLES = ASSETS / "tables"
NUMBERS = ASSETS / "numbers_registry.json"
PAPER = PROJECT / "paper"
VARIANTS = (
    (TRACKS[0], "test", "Reddit"),
    (TRACKS[1], "test", "Bitcoin-OTC"),
    (TRACKS[2], "test_uniform", "UCI uniform"),
    (TRACKS[2], "test_source_matched", "UCI matched"),
    (TRACKS[2], "test_dual_matched", "UCI dual"),
)
FORMAL_MODELS = ("causal_frequency", *BASELINES, "M4")
SCALARS = ("auroc","ap","warm_auroc","cold_auroc","recall_at_5pct","fpr_at_tpr90")
COSTS = ("epoch_seconds","seconds","peak_vram_allocated_gib","peak_vram_reserved_gib",
         "nvidia_smi_process_vram_gib","peak_ram_gib","inference_events_per_second")


def build_payload():
    sources = {}

    def attach(path):
        relative = path.relative_to(V1_PROJECT).as_posix()
        sources[relative] = sha256(path)
        return load_json(path)

    source_reg = ROOT / "val_results_registry.json"
    val = attach(source_reg) if source_reg.is_file() else []
    checked = []
    for row in val:
        if row.get("scores"):
            scorefile = V1_PROJECT / row["scores"]
            if sha256(scorefile) != row["scores_sha256"]:
                raise ValueError(f"Source scores changed: {scorefile}")
            name = "causal_frequency" if row["model"]=="因果频次" else row["model"]
            rowfile = ROOT / row["task"] / "seed42" / name / "metrics.json"
            if rowfile.is_file():
                actual = attach(rowfile)
                if row != actual:
                    raise ValueError(f"Registry disagrees with independent validation receipt: {rowfile}")
        checked.append(row)

    facts = {}
    wiki = attach(V1_BASE / "gate_b/wikipedia_authorized_evaluation/test_summary.json")
    for mode, values in wiki.items():
        for metric, value in zip(("AUROC","AP","Recall","FPR"),(values[1],values[0],values[2],values[3])):
            facts[f"Wiki{mode}{metric}"] = value
    mooc = attach(V1_BASE / "gate_b/mooc_real_schema_diagnostic.json")
    facts.update(MOOCDuplicate=mooc["duplicate_ids"], MOOCMissing=mooc["missing_score_ids"])
    cold = attach(V1_BASE / "phase2_preparation/elliptic_history_diagnosis.json")
    facts.update(EllipticFirst=100*cold["prior_zero"]/cold["test"],
                 EllipticCoverage=100*cold["prior_two_or_more"]/cold["test"])
    btc = attach(V1_BASE / "phase2_smoke/bitcoin_otc_pair_v1/bitcoin_otc_injected.json")
    facts["BtcPairCoverage"] = 100*btc["coverage"]
    shortcut = attach(ROOT / "uci_shortcut_diagnosis.json")
    for variant, title in [("real","Real"),("uniform","Uniform"),("source_matched","Matched"),("anchor_real","Anchors")]:
        row = shortcut["groups"][variant]
        facts[f"UCI{title}N"] = row["rows"]
        for key, label in [("source_prior_events","SourceCount"),("destination_prior_events","DestinationCount"),
                           ("source_gap_seconds","SourceGap"),("destination_gap_seconds","DestinationGap")]:
            facts[f"UCI{title}{label}"] = row["medians"][key]
    for row in checked:
        if row["model"] in ("因果频次","M3","M4"):
            title = {TRACKS[0]:"Reddit",TRACKS[1]:"Bitcoin",TRACKS[2]:"UCI"}[row["task"]]
            role = {"因果频次":"Frequency","M3":"M3","M4":"M4"}[row["model"]]
            for group, metrics in row["metrics"].items():
                subgroup = {"val":"", "uniform":"Uniform", "source_matched":"Matched",
                            "source_matched_paired":"Paired"}[group]
                for metric, label in [("auroc","AUC"),("ap","AP"),("temporal_coverage","Coverage")]:
                    if metrics.get(metric) is not None:
                        facts[title+role+subgroup+label] = metrics[metric]
    dual_file = ROOT / "uci_dual_matched_comparison.json"
    if dual_file.is_file():
        dual = attach(dual_file)
        facts["UCIDualPairs"] = dual["common_anchors"]
        for cohort, name in (("source_matched","RetainedSourceMatched"),("dual_matched","DualMatched")):
            measures = dual["comparison_on_same_anchors"][cohort]
            facts["UCI"+name+"AUC"] = measures["auroc"]
            facts["UCI"+name+"AP"] = measures["ap"]
    sens_files = sorted((V2_ROOT / "sensitivity").glob("*/metrics.json"))
    sensitivity = [attach(path) for path in sens_files]
    for row in sensitivity:
        if sha256(PROJECT / row["scores"]) != row["scores_sha256"]:
            raise ValueError("Sensitivity source scores changed")
    v2 = attach(V2_REGISTRY)
    if v2["split"] != "validation":
        raise ValueError("Unexpected outcomes in verification draft")
    for row in v2["records"]:
        for key, hash_key in (("scores", "scores_sha256"), ("dual_scores", "dual_scores_sha256")):
            if key in row and sha256(V1_PROJECT / row[key]) != row[hash_key]:
                raise ValueError(f"V2 verification score fingerprint mismatch: {row[key]}")
    available = [r for r in v2["records"] if r["version"] == "v2.0"
                 and r["model"] == "M4" and r["reliability"] == "q75"]
    for row in available:
        if row["task"] == TRACKS[2]:
            title = "UCIVtwoDualOne" if row["epochs"] == 1 else "UCIVtwoDualThree"
            for metric, suffix in (("auroc", "AUC"), ("ap", "AP")):
                facts[title+suffix] = row["metrics"]["dual_matched_paired"][metric]
    formal = V2_ROOT / "phase2_formal"
    rows = []
    if (formal / "test_metrics.json").is_file():
        test = attach(formal / "test_metrics.json")
        if (test["ledger_sha256"] != sha256(formal / "test_evaluation_started.json") or
                test["plan_sha256"] != sha256(formal / "plan.json")):
            raise ValueError("Formal evaluation has no matching one-time ledger")
        rows = test["rows"]
    return {"sources_sha256": sources, "facts": facts, "validation": checked,
            "formal_test": rows, "sensitivity": sensitivity, "v2_validation": v2}



def latex_cell(value):
    if value is None:
        return r"\Pending"
    if isinstance(value, int):
        return str(value)
    return str(round(float(value),6))


def aggregated(registry):
    groups = defaultdict(list)
    for row in registry["formal_test"]:
        for variant, metrics in row["metrics"].items():
            groups[row["task"],variant,row["model"]].append(({**metrics,**{k:row.get(k) for k in COSTS}},row["seed"]))
    for task, variant, label in VARIANTS:
        for method in dict.fromkeys((*FORMAL_MODELS,*MODES)):
            records = groups[task,variant,method]
            seeds = {seed for _,seed in records}
            complete = (seeds == {None} and len(records)==1) if method=="causal_frequency" else (
                seeds == set(range(42,47)) and len(records)==5
            )
            row = {"task":task,"variant":variant,"cohort":label,"model":method,"runs":len(records)}
            for metric in (*SCALARS,*COSTS):
                values = [r[metric] for r,_ in records if r.get(metric) is not None]
                usable = complete and len(values)==len(records)
                row[metric+"_mean"] = statistics.mean(values) if usable else None
                row[metric+"_sd"] = statistics.stdev(values) if usable and len(values)>1 else None
            yield row


def csv_rows(path, items):
    if not items:
        raise ValueError("Table must have declared rows")
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        w = csv.DictWriter(stream,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(({k:"TBD" if v is None else v for k,v in row.items()} for row in items))


def table_tex(rows, keys):
    def entry(row,key):
        center,spread = (row[key+s] for s in ("_mean","_sd"))
        mean = latex_cell(center)
        return mean if spread is None else mean + r" $\pm$ " + latex_cell(spread)
    header = {"auroc":"AUROC","ap":"AP","warm_auroc":"Warm","cold_auroc":"Cold",
              "recall_at_5pct":r"Recall@5\%","fpr_at_tpr90":r"FPR@TPR90","epoch_seconds":"Epoch (s)",
              "peak_vram_allocated_gib":"VRAM"}
    row_end = " " + chr(92) * 2
    lines = [r"\begin{tabular}{ll"+"r"*len(keys)+"}",r"\toprule",
             "Cohort & Method & "+" & ".join(header[k] for k in keys)+row_end,r"\midrule"]
    for row in rows:
        model = {"causal_frequency":"Causal frequency", "M4":"M4-Decoupled"}.get(row["model"], row["model"])
        lines.append(" & ".join((row["cohort"],model,*(entry(row,k) for k in keys)))+row_end)
    return "\n".join([*lines,r"\bottomrule",r"\end{tabular}",""])


def validation_table(registry):
    order = ("M3 v1.3", "M4 v1.3", "M3 v2.0 (1 ep)", "M4 v2.0 unscaled (1 ep)",
             "M4 v2.0 q75 (1 ep)", "M3 v2.0 (3 ep)", "M4 v2.0 unscaled (3 ep)",
             "M4 v2.0 q75 (3 ep)")
    labels = ("Reddit", "Bitcoin-OTC", "UCI Uniform", "UCI Source", "UCI Dual")
    records = {(r["task"], row_label(r)): r["metrics"] for r in registry["v2_validation"]["records"]}
    row_end = " " + chr(92) * 2
    out = [r"\begin{tabular}{lrrrrr}", r"\toprule", "Method & " + " & ".join(labels) + row_end, r"\midrule"]
    rows = []
    for name in order:
        row = {"method": name}
        cells = []
        for (task, variant, _), label in zip(VAL_COHORTS, labels):
            result = records.get((task, name), {}).get(variant)
            auc, ap = (result["auroc"], result["ap"]) if result else (None, None)
            row.update({label+" AUROC": auc, label+" AP": ap})
            cells.append(f"{auc:.4f} / {ap:.5f}" if result else "---")
        rows.append(row)
        out.append(" & ".join((name, *cells)) + row_end)
    csv_rows(TABLES/"tab_v2_validation.csv", rows)
    return "\n".join([*out, r"\bottomrule", r"\end{tabular}", ""])


def render(registry):
    TABLES.mkdir(parents=True,exist_ok=True)
    rows = list(aggregated(registry))
    comparisons = [r for r in rows if r["model"] in FORMAL_MODELS]
    ablations = [r for r in rows if r["model"] in MODES]
    outputs = {}
    for name,data,keys in [
        ("tab_sota_comparison",comparisons,("auroc","ap","recall_at_5pct","fpr_at_tpr90","epoch_seconds","peak_vram_allocated_gib")),
        ("tab_ablation",ablations,("auroc","warm_auroc","cold_auroc","ap")),
    ]:
        csv_rows(TABLES/(name+".csv"),data)
        outputs[TABLES/(name+".tex")] = table_tex(data,keys)
    outputs[TABLES/"tab_v2_validation.tex"] = validation_table(registry)
    sensitivity = []
    for row in registry["sensitivity"]:
        for group, metrics in row["metrics"].items():
            sensitivity.append({"group":row["family"],"setting":row["setting"],"ratio":row["ratio"],
                                "variant":group,"auroc":metrics.get("auroc"),"ap":metrics.get("ap")})
    if not sensitivity:
        sensitivity = [{"group":family,"setting":label,"ratio":ratio,"variant":None,"auroc":None,"ap":None}
                       for family,label,config,ratio in __import__("scripts.phase2_sensitivity",fromlist=["designs"]).designs()]
    csv_rows(TABLES/"tab_sensitivity.csv",sensitivity)
    write_json(TABLES/"tab_sensitivity.json",sensitivity)
    outputs[TABLES/"facts.tex"] = "".join(
        r"\expandafter\def\csname fact@"+key+r"\endcsname{"+latex_cell(value)+"}\n"
        for key,value in sorted(registry["facts"].items())
    )
    for path, body in outputs.items():
        path.write_text(body,encoding="utf8")
    return outputs


def build_registry():
    ASSETS.mkdir(exist_ok=True,parents=True)
    registry = build_payload()
    write_json(NUMBERS,registry)
    render(registry)
    return registry


def audit():
    registry = load_json(NUMBERS)
    if registry != build_payload():
        raise ValueError("numbers_registry.json does not match source receipts")
    for path in (PAPER/"main.tex",*sorted((PAPER/"sections").glob("*.tex"))):
        body = path.read_text(encoding="utf-8-sig")
        for macro in re.findall(r"\\Fact\{([A-Za-z0-9_]+)\}", body):
            if macro not in registry["facts"]:
                raise ValueError(f"Unknown evidence key {macro} in {path.name}")
        # Empirical quantities in prose are referenced with Fact or generated
        # tables. Permit canonical method IDs, math notation and TeX layout.
        stripped = re.sub(r"\$[^$]*\$|\\\[[\s\S]*?\\\]|\{[^{}]*\}|%[^\n]*","",body)
        if re.search(r"(?<![A-Za-z_])\d+\.\d+",stripped):
            raise ValueError(f"Raw empirical decimal in {path.name}")
    tex = {p:p.read_bytes() for p in TABLES.glob("*.tex")}
    csvs = {p:p.read_bytes() for p in TABLES.glob("*.csv")}
    render(registry)
    if any(p.read_bytes()!=body for p,body in {**tex,**csvs}.items()):
        raise ValueError("Stored table bytes differ from the registry rendering")
    write_json(ASSETS/"numerical_audit.json",{"status":"PASS","registry_sha256":sha256(NUMBERS),
                      "rendered_tables":len(tex)+len(csvs),"source_receipts":len(registry["sources_sha256"]),
                      "audited_display_error":0,"formal_test_records":len(registry["formal_test"])})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    if not args.check:
        build_registry()
    audit()
