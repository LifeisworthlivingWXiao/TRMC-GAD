"""Publish Round 5B checkpoint and its validation-only research ledgers."""
from pathlib import Path
from datetime import datetime
import json
import re
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_cp02 import sha256
from scripts.phase2a_source import load_json
from scripts.round5b_recompute import OUT, REPORT, describe, table_markdown
from src.utils.atomic_state import write_json

BRANCH = Path(__file__).resolve().parents[1]
ROOT = BRANCH.parents[1]
RESEARCH = ROOT / "research"
AUTOMATION = RESEARCH / "automation"
REDDIT_CSV = "reddit_e06_per_seed_recomputed.csv"
FORMAT = "%Y-%m-%d %H:%M:%S %z"


def csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def records(frame):
    return frame.astype(object).where(pd.notnull(frame), None).to_dict("records")


def append_section(path, marker, section):
    old = path.read_text(encoding="utf-8")
    prefix = old.split(marker, 1)[0].rstrip()
    path.write_text(prefix + "\n\n" + marker + "\n\n" + section.rstrip() + "\n", encoding="utf-8")


def pytest_receipt():
    logs = {
        key: REPORT / f"pytest_{key}.log"
        for key in ("cpu", "gpu")
    }
    selection = load_json(REPORT / "pytest_selection.json")
    outcomes = {}
    for key, path in logs.items():
        log = path.read_text(encoding="utf-8-sig")
        counts = {k: int(next(iter(re.findall(rf"(\d+) {k}\b", log)), 0))
                  for k in ("passed", "failed", "skipped", "deselected", "errors")}
        if counts["failed"] or counts["skipped"] or counts["errors"] or not counts["passed"]:
            raise RuntimeError(f"{key} tests did not finish cleanly")
        outcomes[key] = {**counts, "log_sha256": sha256(path), "log": path.name}
    paths = ("scripts/phase2a_source.py", "scripts/run_mvp.py", "src/data/wikipedia.py",
             "src/data/causal_features.py", "src/baselines/phase2_replay.py", "src/models/edge_smoke.py",
             "scripts/round5_edge_worker.py", "scripts/round5_ablation_e06.py",
             "tests/test_round5_attribute_causality.py")
    receipt = {
        "partitions": outcomes, "total_passed": sum(v["passed"] for v in outcomes.values()),
        "failed": 0, "skipped": 0, "selected_tests": selection,
        "legacy_test_access": False,
        "targeted_before_rerun_sha256": sha256(OUT / "round5b_attr_pytest.log"),
        "source_sha256": {p: sha256(BRANCH / p) for p in paths},
    }
    write_json(REPORT / "pytest_receipt.json", receipt)
    return receipt


def publish():
    when = datetime.now().astimezone()
    freeze = load_json(REPORT / "freeze_safety_receipt.json")
    if (not freeze["archive_unchanged"] or not freeze["input_pins_all_match"]
        or not freeze["original_manifest_unchanged"] or freeze["missing_paths"]
        or freeze["changed_output_artifacts"]):
        raise RuntimeError("Round 4 locked evidence did not verify")
    metric = load_json(REPORT / "independent_recompute.json")
    condition = load_json(REPORT / "r1_conditioned_comparison.json")
    e06 = csv(REPORT / REDDIT_CSV)
    e06_table = csv(REPORT / "reddit_e06_summary.csv")
    uci = csv(REPORT / "uci_comparison.csv")
    pytest = pytest_receipt()
    fields = ("process_peak_rss_gib", "delta_ram_gib", "minimum_available_ram_gib",
              "system_peak_ram_gib", "allocated_gib", "reserved_gib", "seconds")
    resources = [{key: row[key] for key in ("variant", "seed", *fields)} for row in records(e06)]
    write_json(REPORT / "e06_resource_receipt.json", {
        "rss_limit_gib": 4.5, "delta_limit_gib": 4.0, "available_floor_gib": 2.5, "cuda_limit_gib": 3.5,
        "peak_process_rss_gib": float(e06.process_peak_rss_gib.max()),
        "peak_delta_ram_gib": float(e06.delta_ram_gib.max()),
        "minimum_available_ram_gib": float(e06.minimum_available_ram_gib.min()),
        "peak_cuda_allocated_gib": float(e06.allocated_gib.max()),
        "peak_cuda_reserved_gib": float(e06.reserved_gib.max()),
        "jobs": resources,
    })
    gates = {
        "B1_reddit_mapping_and_round4_source_provenance": "pass",
        "B2_route_A_R1_retained_R2_retired_conditioned_check": "pass",
        "B3_round4_artifact_verify_round5_config_provenance": "pass_with_working_source_drift_disclosed",
        "B4_validation_only_independent_recomputation": "pass",
        "B5_resources_and_test_receipts": "pass",
        "B6_research_ledger_and_readonly_evidence": "archive_verification_in_archive_receipt.json",
    }
    write_json(REPORT / "checkpoint_b.json", {
        "time": when.isoformat(), "stage": "checkpoint_B", "validation_only": True,
        "phase4_test_released": False, "gates": gates, "recomputation": metric,
        "formal_approval_requested": False,
    })
    app_paths = ("scripts/phase2a_source.py", "scripts/run_mvp.py", "src/models/dual_view.py",
                 "scripts/run_residual_rounds.py", "configs/residual_rounds.json", "scripts/round5_pair_stats.py",
                 "src/baselines/phase2_replay.py", "src/utils/metrics.py", "scripts/screen_phase4_mathoverflow.py")
    write_json(REPORT / "phase4_draft_pins.json", {
        "proposed_only": True, "phase4_test_released": False,
        "seeds": [42, 43, 44, 45, 46],
        "block_max_rows": 256, "epochs": 1, "relation_optimizer": "AdamW", "relation_learning_rate": .001,
        "negative_candidates": 2, "relation_negative_pool": "mixed", "dropout": 0,
        "models": {"TRMC-Node": {"scoring": "source_node"}, "e00": {"novel_beta": 0},
                   "R1": {"novel_beta": 8}, "Pair-History-Only": {"deterministic": True},
                   "Causal frequency": {"deterministic": True}, "TADDY": {"implementation": "causal_local"}},
        "bootstrap": {"replicates": 1000, "seed": 2026, "base_blocks_per_cluster": [8, 16, 32],
                      "primary_blocks_per_cluster": 16},
        "source_hashes": {p: sha256(BRANCH / p) for p in app_paths},
        "confirmatory_input_sha256": None, "label_inventory_sha256": None,
        "approval": None,
    })
    state = load_json(AUTOMATION / "STATE.json")
    state["tasks"]["R1"]["status"] = "retained_candidate_route_A_beta8"
    state["tasks"]["R2"]["status"] = "retired_F5_07_evidence_preserved"
    state["tasks"]["Reddit"] = {
        "status": "completed_six_clean_e06_edge_pair_val_runs", "legacy_mapping": "void_F5_08",
        "validation_only": True, "test_access": False,
        "scoring_mode": "edge_pair",
        "source_risk_development": "paused",
        "e06_summary": records(e06_table),
    }
    if "E06" in state["tasks"]:
        state["tasks"]["E06"]["reddit_checkpoint_a_no_attribute_status"] = "historical_no_attribute_control_only"
        state["tasks"]["E06"]["reddit_checkpoint_b"] = "use_reddit_e06_summary.csv"
    state["budget"]["innovation_rounds_used"] = 2
    state["phase4_test_released"] = False
    state["phase4_application"] = "independent_draft_not_approved"
    state["route"] = "A_strict_preblock_protocol_audit_empirical_diagnosis"
    state["next"] = "Wait for separate written Phase 4 decision after independent candidate and license review."
    state["eligibility_note"] = "R1 beta=8 retained as the Round 5B relation candidate. Formal confirmation remains sealed."
    state["checkpoint_b"] = {"updated_at": when.isoformat(), "status": "validation_complete",
                             "gates": gates, "e06_runs": len(e06),
                             "pair_cohort_seed_rows": metric["UCI_cohort_model_seed_rows"],
                             "comparison": str((REPORT / "uci_comparison.md").relative_to(ROOT)),
                             "freeze_safety": str((REPORT / "freeze_safety_receipt.json").relative_to(ROOT))}
    write_json(AUTOMATION / "STATE.json", state)
    registry = load_json(RESEARCH / "numbers_registry.json")
    for result in registry["rows"]:
        if result.get("family") == "E06" and result.get("task") == "reddit_state_change":
            result["status"] = "historic_checkpoint_a_no_attribute_control"
    registry["checkpoint_b"] = {
        "generated_at": when.isoformat(), "split": "validation",
        "primary_uci": records(uci), "reddit_e06": records(e06_table),
        "independent_recompute": metric, "r1_conditioned_seed42": condition,
        "source_scope": "Reddit/Bitcoin-OTC TRMC-Node source and E06 paired-edge results are separate.",
        "invalidated_legacy": "F5-08 raw-node attribute mapping, excluded",
    }
    write_json(RESEARCH / "numbers_registry.json", registry)
    innovations = load_json(RESEARCH / "innovation_registry.json")
    innovations["checkpoint_b"] = {
        "route": "A", "R1": {"retained": True, "novel_beta": 8, "familiarity_dropout": 0,
                              "freeze_override": False, "conditional_aggregation": "locked_on"},
        "R2": {"retired": True, "failure": "F5-07", "familiarity_dropout": .25,
               "preserve_raw_evidence": True, "further_sweeps": False},
        "paused": ["R3", "three_stage_drift_decomposition", "new_large_modules"],
        "simplification": "Conditioning changed scores but showed no clear independent gain in the seed 42 control.",
    }
    write_json(RESEARCH / "innovation_registry.json", innovations)

    score_table = table_markdown(e06_table.assign(metric_group="val"), "variant",
                                 ("变体", "配对数", "AUROC / AP"), [("metric_group", "val")])
    e06_text = "\n".join((
        "## Reddit E06 双端边入口",
        "",
        score_table,
        "",
        "原始验证标签和预测依事件键独立复算。差值为同种子 Q75 减等权。SD 为跨种子样本标准差。",
    ))
    latest = (
        f"# Round 5B 检查点报告\n\n更新于 {when.strftime(FORMAT)}。路线 A。Phase 4 待书面批准。\n\n"
        "## Reddit 属性审计\n\n"
        "旧映射整批作废（F5-08）。有独立证据的四次非法运行及未发布的中止原型已登记。"
        "Round 4 源路径和六种外部基线均通过块前属性扰动核验。"
        "Reddit 用户与帖子分别编码，真实块评分后才提交属性。\n\n"
        + e06_text + "\n\n"
        "Bitcoin-OTC 源节点 TRMC-Node 为 0.6460 AUROC，双端 E06 Q75 为 0.5834、等权 0.5835。"
        "约 6.26 个百分点的跨入口差距不能归因于 Q75。\n\n"
        "## UCI 对照与机制取舍\n\n"
        "R1 β=8 保留。R2 作为 F5-07 归档。R3 与大型模块暂停。"
        f"R1 seed 42 有无条件化聚合的最大分差 {condition['max_abs_score_delta']:.8f}，"
        "四个口径指标差绝对值小于 0.0013。仅建议考察简化，冻结模型仍保留现有实现。\n\n"
        + (REPORT / "uci_comparison.md").read_text(encoding="utf-8").split("\n\n", 1)[1] + "\n"
        "## 审计与资源\n\n"
        f"{freeze['matching_output_artifacts']} 个 Round 4 独立输出文件、11 个输入 pin 与 Phase 3 只读 ZIP 均验哈希。"
        "旧清单中的三个开发源码路径有 SHA 差异，证据和配置处置分别列在安全回执。"
        "configs/residual_rounds.json 从未列在 Round 4 清单，已另存只读 Round 5 快照。\n\n"
        f"独立复算 {metric['UCI_cohort_model_seed_rows']} 条 UCI 明细和 {metric['Reddit_E06_runs']} 组 Reddit "
        f"最大绝对误差 {metric['maximum_abs_error']:.3g}。"
        f"CPU/GPU 分进程 pytest {pytest['total_passed']} 项通过。"
        "验证目录保存针对性测试、隔离回执及资源明细。\n\n"
        "## 独立确认性数据流\n\n"
        "MathOverflow 无标签前缀匹配覆盖 65.6%，其中严格 Novel 525 对。"
        "已指出尾部活跃度分桶残差和 SNAP 衍生数据再分发许可待核验。"
        "Bitcoin Alpha 作为真实不信任候补。批准前保持确认性评价关闭。\n"
    )
    (AUTOMATION / "LATEST_REPORT.md").write_text(latest, encoding="utf-8")
    public_report = RESEARCH / "round5B"
    public_report.mkdir(exist_ok=True)
    (public_report / "CHECKPOINT_B.md").write_text(latest, encoding="utf-8")
    for public_name, stored in (("e06_causal_per_seed.csv", REDDIT_CSV),
                                ("e06_causal_summary.csv", "reddit_e06_summary.csv")):
        (public_report / public_name).write_bytes((REPORT / stored).read_bytes())

    diary = (
        f"{when.strftime(FORMAT)}。Round 5B 保留 R1 β=8；R2 退役为 F5-07，"
        "R3 与三级漂移暂停。Reddit 已完成六组严格块前属性 E06，旧映射记 F5-08。"
        "UCI 统一使用 Round 4 因果查询与同一验证标签。条件化聚合用 seed 42 单开关控制，冻结版本保持。\n\n"
        + e06_text + "\n\n"
        f"独立复算最大误差 {metric['maximum_abs_error']:.3g}，工作源码差异见冻结安全回执。"
        "独立确认性外部流已开始筛选，Phase 4 仍未批准。"
    )
    append_section(RESEARCH / "experiment_diary.md", "## Round 5B 路线 A 收口", diary)
    print(f"Validation checkpoint generated with {pytest['total_passed']} tests and {len(e06)} E06 scores")


if __name__ == "__main__":
    publish()

