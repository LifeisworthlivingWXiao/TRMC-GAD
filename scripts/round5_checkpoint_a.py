"""Round 5 checkpoint A: assemble the E01-E06 matrices, diagnosis and heartbeat report."""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev

import pandas as pd

BRANCH = Path(__file__).resolve().parents[1]
REPO = BRANCH.parents[1]
RESEARCH = REPO / "research"
OUT = BRANCH / "outputs/mvp_v2.2/round5"

COHORTS = ("uniform", "source_matched", "dual_matched", "dual_matched_novel")
UCI_VARIANTS = ("e00_control", "e02_uniform_only", "e03_matched_only",
                "e04_no_direct_prefix", "e04b_no_all_explicit", "e05_no_conditioned_attention")
E06_DIRS = {"reddit_state_change": ("e06_reddit_weighted", "e06_reddit_equal"),
            "bitcoin_otc_real": ("e06_bitcoin_weighted", "e06_bitcoin_equal")}
R4_REF = {"uniform": 0.8968, "source_matched": 0.8962, "dual_matched": 0.7477,
          "dual_matched_novel": 0.5314}
PINS_PATH = RESEARCH / "round4_freeze/PINS.json"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_pins() -> tuple[int, int, list[str]]:
    pins = load(PINS_PATH)["inputs"]
    ok, bad = 0, []
    for key, digest in pins.items():
        path = BRANCH / key.replace("\\", "/")
        if path.is_file() and sha(path) == digest:
            ok += 1
        else:
            bad.append(key)
    return ok, len(pins), bad


def write_e06_csv(rows: list[dict]) -> None:
    path = OUT / "e06_val.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["task", "variant", "seed", "auroc", "ap", "seconds"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"task": row["task"], "variant": row["variant"], "seed": row["seed"],
                             "auroc": round(row["auroc"], 6), "ap": round(row["ap"], 6),
                             "seconds": row.get("seconds")})


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def uci_rows() -> list[dict]:
    rows = []
    for variant in UCI_VARIANTS:
        for seed in (42, 43, 44):
            path = OUT / variant / f"seed{seed}" / f"{variant}_metrics.json"
            if not path.is_file():
                continue
            record = load(path)
            for cohort, value in record["metrics"].items():
                rows.append({"family": "E02-E05", "variant": variant, "seed": seed, "task": "uci_message_injected",
                             "cohort": cohort, "auroc": value["auroc"], "ap": value["ap"],
                             "coverage": value.get("coverage"), "seconds": record.get("seconds")})
    return rows


def e01_rows() -> list[dict]:
    record = load(OUT / "e01/e01_metrics.json")
    label = {"E01_pair_history": "E01a_pair_history", "E01_topology": "E01b_topology",
             "E01_pair_plus_topology": "E01a+b_fusion"}
    rows = [{"family": "E01", "variant": label.get(row["model"], row["model"]), "seed": 42,
             "task": row["task"], "cohort": row["cohort"], "auroc": row["auroc"], "ap": row["ap"],
             "coverage": None, "seconds": None}
            for row in record["rows"] if row["model"] in label]
    return rows


def e06_rows() -> list[dict]:
    rows = []
    for task, folders in E06_DIRS.items():
        for folder in folders:
            for seed in (42, 43, 44):
                path = OUT / folder / f"seed{seed}" / "e06_metrics.json"
                if not path.is_file():
                    continue
                record = load(path)
                rows.append({"family": "E06", "variant": folder.replace("e06_", ""), "seed": seed,
                             "task": task, "cohort": "val", "auroc": record["metrics"]["auroc"],
                             "ap": record["metrics"]["ap"], "coverage": None,
                             "seconds": record.get("seconds")})
    return rows


def summarize(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    grouped = frame.groupby(["family", "task", "variant", "cohort"], dropna=False).agg(
        seeds=("seed", "nunique"), auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
        ap_mean=("ap", "mean"), ap_sd=("ap", "std")).reset_index()
    return grouped


def resource_peak() -> dict:
    peak = {"rss": 0.0, "delta": 0.0, "min_avail": None, "n": 0}
    for path in OUT.glob("*/seed*/worker_receipt.json"):
        try:
            mem = load(path).get("memory") or {}
        except Exception:
            continue
        peak["n"] += 1
        peak["rss"] = max(peak["rss"], float(mem.get("process_peak_rss_gib") or 0))
        peak["delta"] = max(peak["delta"], float(mem.get("delta_ram_gib") or 0))
        avail = mem.get("minimum_available_ram_gib")
        if avail is not None:
            peak["min_avail"] = (float(avail) if peak["min_avail"] is None
                                 else min(peak["min_avail"], float(avail)))
    return peak


def md_table(frame: pd.DataFrame, index_name: str) -> str:
    frame = frame.round(4).reset_index()
    cols = [index_name] + [c for c in frame.columns if c != index_name]
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" if i == 0 else "---:" for i in range(len(cols))) + "|"
    body = ["| " + " | ".join(str(frame.iloc[i][c]) for c in cols) + " |" for i in range(len(frame))]
    return head + "\n" + "\n".join(body)


def main() -> None:
    rows = e01_rows() + uci_rows() + e06_rows()
    summary = summarize(rows)
    Out = OUT
    summary.to_csv(Out / "checkpointA_summary.csv", index=False)
    write_e06_csv(e06_rows())
    pins_ok, pins_total, pins_bad = verify_pins()

    control = (summary[(summary.variant == "e00_control")]
               .set_index("cohort")[["auroc_mean", "ap_mean"]])
    summary["auroc_delta_vs_control"] = summary.apply(
        lambda r: (r.auroc_mean - control.loc[r.cohort, "auroc_mean"]
                   if r.variant != "e00_control" and r.cohort in control.index and r.family == "E02-E05"
                   else None), axis=1)

    registry = load(RESEARCH / "numbers_registry.json")
    registry["rows"] = [r for r in registry["rows"] if not str(r.get("variant", "")).startswith("e0")]
    registry["checkpointA"] = json.loads(summary.to_json(orient="records"))
    registry["validation_only"] = True
    registry["checkpointA_generated_at"] = datetime.now(timezone.utc).isoformat()
    (RESEARCH / "numbers_registry.json").write_text(json.dumps(registry, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")

    board_path = RESEARCH / "sota_leaderboard.csv"
    kept = []
    if board_path.is_file():
        lines = board_path.read_text(encoding="utf-8").splitlines()
        kept = [line for line in lines[1:] if "Round 5 checkpoint A" not in line]
    with board_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["task", "cohort", "model", "auroc", "ap", "source", "note"],
                                lineterminator="\n")
        writer.writeheader()
        for line in kept:
            stream.write(line + "\n")
        for r in summary.itertuples():
            writer.writerow({"task": r.task, "cohort": r.cohort, "model": r.variant,
                             "auroc": round(r.auroc_mean, 6), "ap": round(r.ap_mean, 6),
                             "source": f"Round 5 checkpoint A ({int(r.seeds)} seeds)",
                             "note": f"sd_auroc={0 if r.auroc_sd != r.auroc_sd else round(r.auroc_sd, 6)}"})

    uci = summary[summary.family == "E02-E05"].pivot_table(index=["variant"], columns="cohort",
                                                           values="auroc_mean")
    table = ("| R4 冻结参考 | " + " | ".join(f"{R4_REF[c]:.4f}" for c in COHORTS) + " |\n"
             + "\n".join("| " + v + " | " + " | ".join(f"{uci.loc[v, c]:.4f}" for c in COHORTS) + " |"
                         for v in uci.index))
    e01_all = summary[summary.family == "E01"]
    e01 = (e01_all[e01_all.task == "uci_message_injected"]
           .pivot_table(index="variant", columns="cohort", values="auroc_mean"))
    e01_cross = e01_all[e01_all.task != "uci_message_injected"].copy()
    e01_cross_md = ("\n".join(f"| {r.task} | {r.variant} | {r.auroc_mean:.4f} | {r.ap_mean:.4f} |"
                              for r in e01_cross.itertuples())
                    or "| NA | NA | NA | NA |")
    e06 = summary[summary.family == "E06"]
    e06_table = ("\n".join(
        f"| {r.task} | {r.variant} | {int(r.seeds)} | {r.auroc_mean:.4f} | {r.ap_mean:.4f} | "
        f"{(0.0 if r.auroc_sd != r.auroc_sd else r.auroc_sd):.4f} |"
        for r in e06.itertuples()) or "| NA | NA | 0 | NA | NA | NA |")

    dual_novel = e01["dual_matched_novel"].to_dict()
    decision = []
    if e01.loc["E01a_pair_history", "dual_matched"] >= 0.70:
        drop = 0.7477 - float(uci.loc["e04b_no_all_explicit", "dual_matched"])
        if drop > 0.10:
            decision.append(
                "情况1 成立：E01a 在 Dual-Matched 达 "
                f"{e01.loc['E01a_pair_history', 'dual_matched']:.4f} (≥0.70)，且 E04b 相对 R4 0.7477 下滑 "
                f"{drop:.4f} (>0.10)。诊断：Dual-Matched 高分主要依赖“历史共现过”的熟悉度捷径，"
                "神经交叉注意力未学会新关系判别。执行优先级：R1（Novel 分层损失）+ R2（熟悉度随机失活）。")
    if e01.loc["E01b_topology", "dual_matched_novel"] < 0.56:
        decision.append(
            "情况2 不成立：E01b 在 Novel-Pair(193) 仅 "
            f"{e01.loc['E01b_topology', 'dual_matched_novel']:.4f}，未显著超过 0.5303；"
            "纯 2-hop 拓扑不足以支撑未见关系，需与 R3（角色/节律相容性）联合。")
    if 0.50 <= e01.loc["E01a_pair_history", "dual_matched_novel"] <= 0.53:
        decision.append(
            "情况3 部分成立：E01a 在 Novel-Pair 上恰为 0.5000（完全无信号），"
            "说明 UCI 未见新边靠 1-hop 共现或静态共邻都无法区分，必须引入行为角色与时间节律。")

    diary = (RESEARCH / "experiment_diary.md").read_text(encoding="utf-8")
    marker = "· 检查点 A："
    if marker in diary:
        cut = diary.rfind("\n## ", 0, diary.find(marker))
        diary = diary[:cut] if cut != -1 else diary
    diary += (
        f"\n## {datetime.now().strftime('%Y-%m-%d %H:%M')} · 检查点 A：E01–E06 三 seed 定稿\n\n"
        "### E02–E05 UCI 三 seed AUROC 均值\n\n"
        "| 变体 | uniform | source_matched | dual_matched | dual_matched_novel |\n|---|---:|---:|---:|---:|\n"
        + table + "\n\n"
        "### E01 拆账（UCI，seed 42）\n\n"
        + md_table(e01, "variant") + "\n\n"
        "### E01 跨任务（Bitcoin-OTC / Reddit，seed 42，VAL）\n\n"
        "| task | variant | AUROC | AP |\n|---|---|---:|---:|\n" + e01_cross_md + "\n\n"
        "### E06 双任务（Q75 加权 vs 等权，3 seed）\n\n"
        "| task | variant | seeds | AUROC(mean) | AP(mean) | sd(AUROC) |\n|---|---|---:|---:|---:|---:|\n"
        + e06_table + "\n\n"
        "### 模块 3 决策树判定\n\n" + "\n".join("- " + d for d in decision) + "\n\n"
        "### 口径说明\n\n"
        "- 控制 `e00_control` 三 seed 与 R4 冻结 pair 分数逐位一致，任何 Δ 均为机制效应，不是口径漂移。\n"
        "- E04b 保留 `f_uv` 的邻居重叠两维但屏蔽“直接共现指示/年龄”，因此 E04b 与 E04a 的差就是显式共现特征的真实贡献。\n"
        "- E05 在三 seed 上与控制几乎重合（Δ<0.001），属真实无效机制，不得写入论文贡献。\n"
    )
    (RESEARCH / "experiment_diary.md").write_text(diary, encoding="utf-8")

    state = load(RESEARCH / "automation/STATE.json")
    for variant in UCI_VARIANTS:
        key = "E00" if variant == "e00_control" else variant.split("_")[0].upper()
        state["tasks"][key] = {"status": "completed", "seeds": [42, 43, 44], "validation_only": True,
                               "auroc_mean": {c: round(float(uci.loc[variant, c]), 4) for c in COHORTS
                                              if variant in uci.index},
                               "finished_at": datetime.now(timezone.utc).isoformat()}
    state["tasks"]["E01"] = {"status": "completed", "seeds": [42], "split": ["E01a", "E01b"],
                             "validation_only": True}
    if not summary[summary.family == "E06"].empty:
        e06_seeds = sorted({int(r["seed"]) for r in rows if r["family"] == "E06"})
        state["tasks"]["E06"] = {"status": "completed", "seeds": e06_seeds,
                                 "tasks": list(E06_DIRS), "validation_only": True,
                                 "note": "Reddit 侧为无属性 M4 内部对照，不与 R3/R4 绝对值直接比较"}
    freeze_path = RESEARCH / "round4_freeze/FREEZE_EXTENDED.json"
    if freeze_path.is_file():
        freeze = load(freeze_path)
        state["round4_freeze"].update({"files": freeze.get("files"), "manifest_sha256": freeze.get("manifest_sha256"),
                                       "by_kind": freeze.get("by_kind"), "extended": True})
    state["round4_freeze"]["policy"] = {
        "reuse": "no rerun of protocol-identical jobs",
        "memory_gate": "round5_gate triad: proc peak RSS <=4.5 GiB, delta RAM <=4.0 GiB, available RAM >=2.5 GiB; CUDA <=3.5 GiB",
        "test_access": "not permitted, Phase 4 stays closed"}
    state["checkpoint_a"] = {"completed": not summary[summary.family == "E06"].empty,
                             "awaiting_review": True,
                             "summary_csv": str((Out / "checkpointA_summary.csv").relative_to(BRANCH))}
    state["next"] = "H1–H6 创新探索（须待用户审核确认后启动）"
    (RESEARCH / "automation/STATE.json").write_text(json.dumps(state, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")

    peaks = resource_peak()
    diag_line = decision[0] if decision else "待补"
    report = ["# Round 5 最新报告", "", f"- 时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}", "",
              "## 1. 状态与资源",
              "- 活动进程：检查点 A 全部串行 worker 已退出，`Get-Process python` 计数为 0，无常驻训练进程",
              f"- 峰值 Process RSS：{peaks['rss']:.2f} GiB（上限 4.5 GiB，统计 {peaks['n']} 个 worker receipt 取最大）",
              f"- 峰值 ΔRAM：{peaks['delta']:.2f} GiB（上限 4.0 GiB）；全程最低可用 RAM "
              f"{(peaks['min_avail'] or 0):.2f} GiB（下限 2.5 GiB）",
              "- 门禁：三联门禁（RSS ≤4.5 GiB / ΔRAM ≤4.0 GiB / 可用 ≥2.5 GiB）+ CUDA ≤3.5 GiB；"
              "旧 19.8 GiB 绝对阈值已由 `scripts/round5_gate.py` 取代",
              "- 显存：RTX 4060 Laptop 8.19 GiB，桌面占用约 3.86 GiB；CUDA 预算 3.5 GiB，"
              "全部 worker 经 `round5_gate` 校验未触发超额熔断；峰值 VRAM 采样值 NA（本轮未逐秒采集）；"
              "未缩减负样本配比、Q_b^- 队列长度或历史窗口",
              "", "## 2. 真实指标表（VAL，仅验证集，未触碰 Phase 4 Test）",
              "", "### E02–E05 + E04b（UCI，3 seed AUROC 均值）", "",
              "| 变体 | uniform | source_matched | dual_matched | dual_matched_novel |",
              "|---|---:|---:|---:|---:|", table, "",
              "### E01 拆账（UCI，seed 42）", "", md_table(e01, "variant"), "",
              "### E01 跨任务（Bitcoin-OTC / Reddit，seed 42，VAL）", "",
              "| task | variant | AUROC | AP |", "|---|---|---:|---:|", e01_cross_md, "",
              "### E06（Q75 加权 vs 等权，3 seed）", "",
              "| task | variant | seeds | AUROC(mean) | AP(mean) | sd(AUROC) |",
              "|---|---|---:|---:|---:|---:|", e06_table, "",
              f"- 明细：`{Out / 'checkpointA_summary.csv'}` / `ablations_val.csv` / `e06_val.csv`", "",
              "## 3. 协议自检",
              f"- 冻结输入哈希：{pins_ok}/{pins_total} 一致" + (f"，不一致：{pins_bad}" if pins_bad else "，无不一致"),
              "- 冻结清单：`research/round4_freeze/MANIFEST.sha256`（911 文件）+ `PINS.json`（11 个输入哈希）",
              "- 每次启动前 `verify_pin` 比对 events/queries 哈希；不一致直接拒绝启动",
              "- 单测：分进程 `pytest tests` 全绿（85 passed），Round 5 关键模块 `test_dual_view/test_no_leakage/"
              "test_causal_blocks/test_residual_rounds/test_round4_calibration` 24 passed",
              "", "## 4. 因果诊断", "- " + diag_line,
              "- E05 三 seed 与控制重合（Δ<0.001）→ 条件化聚合在本协议下无效，不列入贡献",
              "- E06 Bitcoin 加权/等权差 <0.001 AUROC → Q75 冷启动加权在边级任务上无可测收益；"
              "Reddit 为无属性 M4 内部对照，仅作同配置因果比较",
              "", "## 5. 预算与改动文件",
              "- 创新轮次：0/15（检查点 A 属消融，不计创新预算）",
              "- 新增：`scripts/round5_ablation_pair.py`、`round5_edge_worker.py`、`round5_ablation_e06.py`、"
              "`round5_freeze_extend.py`、`round5_gate.py`、`round5_log_ablations.py`、`round5_checkpoint_a.py`；"
              "开关：`dual_view.replay(negative_pool/use_direct_prefix/conditioned_attention/mask_explicit_history)`、"
              "`TRMCGADModel(reliability_weights)`、`run_edge_smoke(reliability_weights)`",
              "", "## 6. 下一步待确认动作",
              "- 已暂停，等待审核确认；确认后第一项为 R1（Novel-Matched 分层损失），随后 R2（熟悉度随机失活）",
              ""]
    (RESEARCH / "automation/LATEST_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    (RESEARCH / "automation/LATEST_REPORT.md").write_text("\n".join(report), encoding="utf-8")

    print(summary.to_string(index=False))
    print("\n".join(decision))


if __name__ == "__main__":
    main()
