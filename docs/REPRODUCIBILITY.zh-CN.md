# 中文复现手册

[返回项目首页](../README.md)

## 环境和快速路径

- 基础演示支持 CPU，用 Python 3.11、PyTorch 2.4.1 和 PyG 2.6.1。
- 正式 MathOverflow 的随机模型运行使用 Windows 11、Python 3.11.15、PyTorch 2.4.1+cu124、PyG 2.6.1、CUDA BF16。发布前缀检查使用 NumPy 2.2.6、pandas 2.2.3 和 PyArrow 26.0.1。
- Windows 上按 README 建好虚拟环境后，若要走 GPU 路径，把 CPU 的 Torch 安装命令换成下方命令。用符合驱动要求的 PyTorch 构建，并检查 BF16。

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt torch-geometric==2.6.1
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

- 免下载的端到端例子 `python -m scripts.demo_temporal --model R1 --out demo_output/r1`。新目录承载这次运行的输出。CPU 源模型模块和正式 GPU 模型模块使用同一份关系头。
- 数据量较小的图可能没有可用的匹配候选。先核对节点是否拥有块前历史、真实和候选是否落在同一活跃度/时间桶、训练与评价段是否都非空。
- 对已有实验使用独立的输出目录。首次复现从新检出目录运行。

## MathOverflow 开发前缀复现

```powershell
.\.venv\Scripts\python.exe -m scripts.phase4_mathoverflow_dry_run --prepare
.\.venv\Scripts\python.exe -m scripts.phase4_mathoverflow_dry_run --models SimpleCount Pair-History-Only
.\.venv\Scripts\python.exe -m scripts.phase4_mathoverflow_dry_run --models e00 R1 Uniform-Only Matched-Only TADDY
```

第一条命令从官方压缩源的固定物理行前缀读取，逐行解压限制，校验前缀哈希和时间范围，滤掉自环，再按时间排序与切分。第二条运行两个确定性统计参照。第三条在 CUDA BF16 下顺序运行五个随机模型，固定开发种子为 42。回执位于 `outputs/mvp_v2.2/round5/phase4_preapproval/<model>/`，其中 `development_metrics.json` 是各口径指标，`profile.json` 是资源监控，`worker.log` 是过程日志。匹配统计写入 `matcher_diagnostics.json`。

### 候选与主终点

1. 保留观测事件的原始行号作为键，按时间戳和事件键稳定排序。时间块不跨分段、不拆开同时间戳，超大的同时间戳组保持原子性。
2. 只从块前已出现节点挑候选。Uniform 允许替换两端，Source-Matched 固定源端，Dual-Matched 再要求目的端历史活跃度与距上次互动时间相近。
3. MathOverflow 固定匹配器扩展长尾时间桶至 7/30/90/180/365 天，始终保留时间桶与平滑间隔比上限 2。候选不足时仅放宽活跃度桶距离，按 0、1、2 逐级尝试；仍无候选则记为未匹配。
4. Strict Dual-Novel 同时要求真实锚配对、替换配对均在块前双向未见。在**历史足够长但关系尚未出现**这一对照中，事件级阳性来自构造候选，阴性来自对应的观测互动。
5. 独立确认实验固定种子 `42–46`、一轮训练，R1 对 e00 的配对 ΔAP 是唯一主终点。共享时间块集群 Bootstrap 主尺度 16 块，8/32 块作敏感性检验，1,000 次抽样。每次共享同一批重采样块和种子配对，保持同一真实锚与候选同进同出。完整配置见[冻结配置](../results/mathoverflow/approved_phase4_config.json)。

正式编排由 [phase4_confirmatory.py](../scripts/phase4_confirmatory.py) 保留。它依赖原运行的审批回执、固定工作树与 Windows AppContainer 隔离，并执行一次性封存检查。公开仓库内可运行的入口是 CPU 演示和上述真实开发前缀。正式阶段的原始评分、逐事件配对键和运行私有账本保存在受控归档。

### 从公开证据核对正式结果

| 步骤 | 文件 |
|---|---|
| 固定数据版本和输入键 | [入口清单](../results/mathoverflow/input_manifest.json) |
| 确认模型、评价窗口和候选配置 | [冻结配置](../results/mathoverflow/approved_phase4_config.json)、[匹配器](../src/data/phase4_mathoverflow_matcher.py) |
| 查每个模型、每个种子的 AUROC / AP | [逐种子指标](../results/mathoverflow/per_seed_metrics.csv) |
| 查询分层覆盖、样本正例率和匹配均衡 | [匹配回执](../results/mathoverflow/official_matching.json)、[协变量平衡](../results/mathoverflow/covariate_balance.csv) |
| 算模型均值和标准差、检查主终点 CI | [聚合结果](../results/mathoverflow/paper_summary.csv)、[集群 Bootstrap 对比](../results/mathoverflow/bootstrap_contrasts.csv) |
| 核对独立复算范围 | [复算器源码](../scripts/phase4_confirmatory_metrics.py)、[复算回执](../results/mathoverflow/independent_recomputation.json) |

公开汇总足以核对逐种子均值、标准差与报告中的置信区间。逐事件重新计算需要固定的原始评分和配对清单。完整的中文开发对照见 [UCI 消融](../results/development/uci_comparison.md) 和 [Bitcoin-OTC 评分入口对照](../results/development/source_and_bitcoin_e06_summary.csv)。

## 源码导览

| 关注点 | 入口 |
|---|---|
| 时间分块、顺序与状态接口 | [base_temporal.py](../src/data/base_temporal.py)、[phase2_replay.py](../src/baselines/phase2_replay.py) |
| 源节点属性提交、可靠性和多通道异常分 | [causal_features.py](../src/data/causal_features.py)、[trmc_gad.py](../src/models/trmc_gad.py)、[reliability.py](../src/models/reliability.py)、[run_mvp.py](../scripts/run_mvp.py) |
| e00 / R1 关系头、训练样本、打分和回放 | [dual_view.py](../src/models/dual_view.py) 中的 `MixedPairHead`、`PairPrefix`、`novel_matched_alternatives` 与 `replay` |
| UCI 严格块前修正版开发验证 | [repair_round4_validation.py](../scripts/repair_round4_validation.py)、[causal_val_alignment.py](../scripts/causal_val_alignment.py) |
| 开发阶段 R1 / e00 与采样消融 | [round5_ablation_pair.py](../scripts/round5_ablation_pair.py)、[round5b_recompute.py](../scripts/round5b_recompute.py) |
| Phase 4 严格匹配与独立统计 | [phase4_mathoverflow_matcher.py](../src/data/phase4_mathoverflow_matcher.py)、[phase4_confirmatory_metrics.py](../scripts/phase4_confirmatory_metrics.py)、[confirmatory_bootstrap.py](../src/utils/confirmatory_bootstrap.py) |

Reddit 与 Bitcoin-OTC 的源节点评分使用历史属性重构和历史行为证据。双端边入口 E06 用于受控消融，结果单列。历史 UCI 配置和部分旧脚本有全时段排除候选的设置，当前证据使用严格块前修复版。Wikipedia、MOOC 与 Elliptic++ 是前期研究轨道，相关加载器保留以便追溯。开发阶段很多脚本读取固定实验清单与阶段性文件，当前版本应从表中给出的公开入口开始。

## 对照模型与署名

当前源码中的 ARES、GeneralDyG、SLADE、RustGraph-Causal、causal-CLDG 和 TADDY 是以论文机制为参考的本地因果协议适配，统一在更新状态前评分。作者仓库以外的第三方源码没有复制进发布树。MathOverflow 正式表的外部神经对照为本地因果 TADDY。

| 对照 | 本地适配 | 原始参考 |
|---|---|---|
| ARES | 有界历史 GraphSAGE、稀疏重构、半空间树 | [作者项目](https://github.com/AnomalyRecognitionModelForEdgeStreams/ARES) |
| GeneralDyG | 有界时序邻域与注意力，自监督拓扑负例 | [原论文](https://arxiv.org/abs/2412.16447) |
| SLADE | 有界历史记忆对比和邻域状态再生 | [原论文](https://arxiv.org/abs/2402.11933) |
| RustGraph-Causal | 稀疏历史图与相邻历史视图对比 | [作者项目](https://github.com/aubreygjh/RustGraph) |
| causal-CLDG | 截止前嵌套邻域和多跨度身份对比 | [作者项目](https://github.com/yimingxu24/CLDG) |
| TADDY | 边中心编码、历史近邻排名、时间差与 Transformer | [原论文](https://arxiv.org/abs/2106.09876) |

数据发布者提供的数据、论文和官方实现各自适用原始条款。请从 [JODIE](https://snap.stanford.edu/jodie/)、[Bitcoin-OTC](https://snap.stanford.edu/data/soc-sign-bitcoin-otc.html)、[UCI Message](https://snap.stanford.edu/data/CollegeMsg.html) 和 [MathOverflow](https://snap.stanford.edu/data/sx-mathoverflow.html) 下载并按官方说明引用。

## 可公开直接运行的测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q --basetemp=.pytest_tmp tests/test_phase4_mathoverflow_lock.py tests/test_phase4_review_controls.py tests/test_round5_novel_stratified.py tests/test_round5_attribute_causality.py tests/test_baselines_protocol_compliance.py tests/test_metrics.py tests/test_dual_view.py tests/test_causal_blocks.py tests/test_v2_edge_temporal.py -k "not test_uci_matched_query_anchors and not test_uci_dual_matched_endpoint_buckets_are_legal"
```

其余历史测试覆盖更多阶段，其中部分需要原数据、历史匹配工件、阶段清单或 CUDA。在验证协议时，先检查编译、训练、评分、指标和无未来污染，再查固定实验回执。
