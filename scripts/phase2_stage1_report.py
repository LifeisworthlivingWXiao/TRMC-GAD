"""Report baseline fidelity, activity matching and hardware receipts without changing scores."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.evaluate_cp02 import sha256
from scripts.phase2a_evaluation import validation_context
from scripts.phase2a_report import write_tables
from scripts.phase2a_source import PROJECT, ROOT, load_json
from scripts.phase2a_dual_matched import CSV
from scripts.phase2a_uci import MATCHED, load_queries
from src.utils.atomic_state import write_json

FIDELITY = (
    ("ARES","GraphSAGE 编码、重建目标及 node/edge 半空间树",
     "固定训练参考窗、历史有界均值聚合与双线性稀疏重建。省略原版的带标签阈值与流动树窗口。",
     "GraphSAGE + HST 机制适配，非原实验管线。 [作者实现](https://github.com/AnomalyRecognitionModelForEdgeStreams/ARES)"),
    ("GeneralDyG","时序 ego tokens、节点与边交替更新及注意力",
     "用固定扇出和一层注意力代替作者模型的完整 TensGNN 与深层 Transformer。原 BCE 的异常目标改为拓扑自监督负边。",
     "骨架适配，训练目标和模型容量修改。 [原论文](https://arxiv.org/abs/2412.16447)"),
    ("SLADE","时序记忆对比和从历史邻居再生节点状态",
     "使用有界 GRU 历史重放与轻量注意力。UCI 取两端节点分平均。",
     "保留两项任务，非作者的持久 TGN/TGAT 实现。 [原论文](https://arxiv.org/abs/2402.11933)"),
    ("RustGraph-Causal","历史图 GRU、相邻历史视图对比与稀疏边重建",
     "取消未来视图、全图稠密重建以及依赖原评估标签的选择。未复现原标签纠正器与完整生成分支。",
     "部分机制因果适配。 [作者实现](https://github.com/aubreygjh/RustGraph)"),
    ("causal-CLDG","共享 GraphSAGE 和多跨度视图身份对比",
     "用截止前嵌套邻居视图代替全时域采样。异常分基于跨视图距离，UCI 取两端平均。",
     "净室实现，保留多视图对比任务。 [作者实现](https://github.com/yimingxu24/CLDG)"),
    ("TADDY","边中心时序邻域编码、Transformer 与自监督负采样",
     "以历史近邻排名、方向和时间差代替全图扩散与原多跳位置编码。评分严格先于真实提交。",
     "保留主要判别骨架，采样与编码有改动。 [原论文](https://arxiv.org/abs/2106.09876)"),
)


def bounded_weights(records):
    result = {}
    for p in records:
        if p["model"] != "M4":
            continue
        task = p["task"]
        context = validation_context(task,outcomes=False)
        keys,n,_,source,destination=context
        val=keys.iloc[n:]
        predictions=pd.read_parquet(PROJECT/p["scores"],columns=["event_id","aS","aA","aT","r_it"]).set_index("event_id").loc[val.event_id]
        all_channels=(predictions[["aS","aA","aT"]]>0).all(axis=1).to_numpy()
        warm=(val.user_id.map(source).fillna(0).to_numpy()>=2)&(val.item_id.map(destination).fillna(0).to_numpy()>=2)
        r=predictions.r_it.to_numpy()[all_channels & warm].astype(float)
        weight=r/(2+r)
        result[task]={"n":len(weight),"temporal_share_mean":float(np.mean(weight)),
                      "temporal_share_median":float(np.median(weight)),
                      "equal_weight_reference":1/3,"scores_sha256":p["scores_sha256"]}
    write_json(ROOT/"reliability_weight_diagnostic.json",result)
    return result


def dual_diagnostics(records):
    stage=ROOT/"uci_dual_matched"
    p=stage/"metrics.json"
    if not p.is_file():
        return None
    audit=load_json(ROOT/"uci_dual_matched_diagnosis.json")
    q=load_queries(CSV)
    matched=load_queries(MATCHED).set_index("anchor_event_id").loc[q.anchor_event_id]
    uci=next(x for x in records if x["task"]=="uci_message_injected" and x["model"]=="M4")
    original=pd.read_parquet(PROJECT/uci["scores"],columns=["event_id","final_score"]).set_index("event_id").final_score
    dual=pd.read_parquet(stage/"scores.parquet",columns=["event_id","final_score"]).set_index("event_id").final_score
    a,b = (pred.loc[q.anchor_event_id].to_numpy() for pred in (original,dual))
    if not np.allclose(a,b,atol=1e-6,rtol=1e-6):
        raise ValueError("The real anchors changed under Dual-Matched replay")
    y=np.r_[np.zeros(len(q),dtype=int),np.ones(len(q),dtype=int)]
    runs={}
    for rule,scores,fakes in [("source_matched",original,matched.event_id),("dual_matched",dual,q.event_id)]:
        values=np.r_[scores.loc[q.anchor_event_id],scores.loc[fakes]]
        runs[rule]={"auroc":roc_auc_score(y,values),"ap":average_precision_score(y,values),
                    "pair_rank_accuracy":float(np.mean((values[len(q):]>values[:len(q)])+0.5*(values[len(q):]==values[:len(q)])))}
    output={"common_anchors":len(q),"diagnosis":audit,"comparison_on_same_anchors":runs,
            "source_score_freeze":uci["scores_sha256"],"dual_score_freeze":load_json(p)["scores_sha256"]}
    write_json(ROOT/"uci_dual_matched_comparison.json",output)
    return output


def refresh():
    records=write_tables()
    weight=bounded_weights(records)
    dual=dual_diagnostics(records)
    extra=["","## 基线忠实度与改动","","六项都属于本地论文机制因果适配。计算预算、任务边界和评价在本项目锁定。源节点轨的边分类器用源端最后一个历史目标作为代理。","","| 方法 | 保留机制 | 主要改动 | 忠实度 |","|---|---|---|---|"]
    extra.extend("| "+" | ".join(entry)+" |" for entry in FIDELITY)
    extra += ["","## 资源复核","", "GPU 为 PyTorch 同进程 allocated / reserved 峰值，RAM 为系统采样峰值。nvidia-smi 在本机 WDDM 下对进程显存返回 N/A。源节点 M4 的 epoch 计时含当轮无标签验证损失回放，推理吞吐量按固定评分重复数计算；外部适配和边级模型单 epoch 表项为训练回放时间。","",
              "| 任务 | 模型 | allocated GiB | reserved GiB | nvidia-smi 进程 GiB | RAM GiB | 秒/epoch | 验证 events/s | 原分数最大差 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for p in sorted((ROOT/"resources").glob("*/*/measurement.json")):
        r=load_json(p)
        fields=("peak_vram_allocated_gib","peak_vram_reserved_gib","nvidia_smi_process_vram_gib",
                "peak_ram_gib","epoch_seconds","inference_events_per_second","replay_max_abs_diff")
        extra.append("| "+" | ".join([r["task"],r["model"],*[f"{r[z]:.6g}" if r[z] is not None else "N/A (WDDM)" if z=="nvidia_smi_process_vram_gib" else "【待补】" for z in fields]])+" |")
    for row in records:
        if row["model"]=="因果频次" and row.get("inference_events_per_second") is not None:
            extra.append(f"| {row['task']} | 因果频次 | 0 | 0 | CPU-only | {row['peak_ram_gib']:.6g} | 无训练 | {row['inference_events_per_second']:.6g} | — |")
    extra += ["", "因果频次基线的计时包括因果历史回放，无训练 epoch。", "",
              "## M4 的时序权重诊断","", "以下仅统计验证段两端均为 warm 且三通道均可用的真实事件。按原融合器计算时序权重。", ""]
    for task,r in weight.items():
        extra.append(f"- {task}，{r['n']} 条。时序权重均值 {r['temporal_share_mean']:.2%}，中位数 {r['temporal_share_median']:.2%}，等权项 {r['equal_weight_reference']:.2%}。")
    if dual:
        a,b=(dual["comparison_on_same_anchors"][key] for key in ("source_matched","dual_matched"))
        extra.extend(["","## 宿端活跃度诊断","",
                       f"同一批 {dual['common_anchors']} 个合法锚点上，M4 从 Source-Matched 的 AUROC/AP {a['auroc']:.6f}/{a['ap']:.6f} 降至 Dual-Matched 的 {b['auroc']:.6f}/{b['ap']:.6f}。粗粒度分桶仍允许桶内差异，且已有边排除规则仍保留。"])
    audit = ROOT / "uci_edge_temporal_objective_diagnostic.json"
    if audit.is_file():
        extra.extend(["","## 边级时序训练核验","",
                      "UCI v1.3 边级运行入口未传入历史负队列，时序 InfoNCE 返回零。M3 与 M4 冻结原始通道逐元素相同，保留其排名作为 v1.3 结果。此路径不能检验时序对比学习增益。",
                      "证据见 uci_edge_temporal_objective_diagnostic.json。"])
    file=ROOT/"baseline_comparison.md"
    with file.open("a",encoding="utf8") as stream:
        stream.write("\n"+"\n".join(extra)+"\n")


if __name__=="__main__":
    refresh()
