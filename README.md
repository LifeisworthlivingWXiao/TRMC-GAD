# TRMC-GAD｜动态图异常检测与可复现评测

TRMC-GAD 研究一条交互在**发生前可见的历史**中有多反常。仓库包含模型、数据处理、评测协议、对照基线、消融实验、单元测试和逐种子汇总结果。先跑 CPU 示例，只需 Python 环境，无需下载数据。

## 为什么要检测动态图中的异常？

社区互动、信任评价和消息往来都是带时间戳的事件。一条静态边只能说明两端发生过联系，无法区分它是在持续互动中出现，还是发生在长期沉寂之后。给事件打风险分，可以把有限的人工复核集中到分数较高的事件。研究上的关键是判断模型是否学到了行为或关系规律，还是单靠“这个用户很少发消息”就能识别实验构造的负例。

这里的“因果”指**评分只能依赖时间上已经可得的信息**。模型输出是排序分数，可用于筛查假设，真实损害和行为者意图需要另外的证据。

## 数据集与异常含义

| 数据集 | 交互是什么 | 实验中的异常正例 | 模型凭什么打分 | 实验地位 |
|---|---|---|---|---|
| [Reddit / JODIE](https://snap.stanford.edu/jodie/) | 用户、帖子与时间，672,447 次互动 | 发布者提供的用户状态变化标签为 1，被封禁账户的最后一条互动在 JODIE 中标为 1 | TRMC-Node 从用户过去的互动节奏、邻域和可用属性构建表示，用历史模式的偏离程度排序。当前事件的结果标签与未提交的属性均隔离 | 开发验证 |
| [Bitcoin-OTC / SNAP](https://snap.stanford.edu/data/soc-sign-bitcoin-otc.html) | 用户对另一用户的带时间戳信任评级，35,592 条 | 评分小于 0 的互动，语义为负向信任或不信任 | TRMC-Node 只依据评级发生前的交互行为估计源节点风险。评分数值只送评价器 | 开发验证 |
| [UCI Message / SNAP](https://snap.stanford.edu/data/CollegeMsg.html) | 校园社交网络私信，59,835 条 | 从历史可见节点构造的替换关系。真实私信作为观测参照 | TRMC-Rel / R1 比较双方的邻居、接触次序、共同邻居、历史配对和近期互动。分层匹配提高候选的区分难度 | 开发验证 |
| [MathOverflow / SNAP](https://snap.stanford.edu/data/sx-mathoverflow.html) | 问答和评论中的用户互动，原始 506,550 条 | 匹配得到的未观测候选关系。Strict Dual-Novel 还要求真实配对和候选配对在块前均双向未见 | 两边既无配对熟悉度差异，又有相近的历史活跃度，模型需要利用两端历史及相对结构来排序 | 外部独立确认 |

Reddit 的标签不提供具体内容或违规类型。Bitcoin-OTC 的负评分也不能用于断言欺诈。UCI 和 MathOverflow 的正例由协议构造，不能据此推断某条真实消息或问答互动是恶意的。配对组中每对含一个构造候选和一个观测事件，所以 50% 是该评测口径的正例率。

## 方法思路与贡献

```mermaid
flowchart LR
    A["已提交的真实历史"] --> B["块开始时冻结历史视图"]
    B --> C["源节点风险 TRMC-Node"]
    B --> D["双端兼容性 TRMC-Rel / R1"]
    E["当前真实交互与评测候选"] --> C
    E --> D
    C --> F["按 event_id 输出异常分"]
    D --> F
    F --> G["评价器核对标签或配对键"]
    F --> H["只提交真实事件"]
    H --> A
```

1. **块前评分与延迟提交。** 同时间戳事件不拆开，通常每块最多 256 条。评分读取的是块开始时已经提交的历史。同一块内的其他边、未来边和构造候选都不能更新当前评分状态。这个顺序也适用于节点属性和用于匹配的统计量。
2. **按异常对象分开评分。** [源节点入口](scripts/phase2a_source.py)回答“发起者当前状态有多反常”。[关系入口](src/models/dual_view.py)回答“这两端在此时建立联系有多反常”。关系头结合局部历史消息、端点活跃度、历史接触与共同邻居等特征，先计算兼容性 logit，再用 $\operatorname{softplus}(-\mathrm{logit})$ 变成越大越异常的分数。
3. **R1 面向新关系的分层训练。** e00（TRMC-Rel）从历史可见节点采均匀负例和匹配负例。R1 使用相同关系头，并为真实和替换配对都未见过的匹配样本增加相对排序损失，正式配置为 $eta=8$。例如用户 A 过去从未联系 B、C，仅用“是否联系过”无法区分 A–B 与 A–C，训练信号就要求关系头结合各自的历史邻域和时间信息。
4. **把潜在捷径纳入评测。** Uniform 从已见节点构造候选，Source-Matched 固定源节点，Dual-Matched 在此基础上对候选目的端的活跃度与最近互动间隔做匹配。Strict Dual-Novel 再去掉已有配对熟悉度带来的差异。[匹配器实现](src/data/phase4_mathoverflow_matcher.py)和[协议说明](docs/REPRODUCIBILITY.zh-CN.md)提供候选筛选、扩展时间分桶与放宽规则。

## 运行方法

### 1. 安装

需要 Python 3.11。以下使用独立的虚拟环境。GPU 复现见[环境与命令](docs/REPRODUCIBILITY.zh-CN.md)。

```powershell
git clone https://github.com/LifeisworthlivingWXiao/TRMC-GAD.git
cd TRMC-GAD
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt torch-geometric==2.6.1
```

Linux 或 macOS 使用 `python3.11 -m venv .venv` 创建环境，后续把 `.\.venv\Scripts\python.exe` 换成 `.venv/bin/python`。macOS 安装 PyTorch 时使用默认 PyPI 索引。

### 2. 在 CPU 上跑通训练、评分与评价

```powershell
.\.venv\Scripts\python.exe -m scripts.demo_temporal --model R1 --out demo_output/r1
.\.venv\Scripts\python.exe -m scripts.demo_temporal --model e00 --out demo_output/e00
```

每条命令生成 `scores.csv` 与 `metrics.json`。前者是 `event_id,final_score`，后者包含训练样本数、负例采样统计、各匹配口径的 AUROC、AP 和有效样本对数。如果某口径没有有效样本对，指标为 `null`。合成示例用于检查安装、训练和数据流。

### 3. 换成自己的无标签交互 CSV

首行为 `event_id,user_id,item_id,timestamp`，四列为整数。`event_id` 唯一且在 `[0,1000000)`，`timestamp` 使用 UTC Unix 秒。源与目的 ID 在同一编号空间。时间切分点由 `--train-before` 指定，严格早于该点的事件用于训练；同时间戳保留在同一个分段。

```powershell
.\.venv\Scripts\python.exe -m scripts.demo_temporal --input data/my_events.csv --train-before 1704067200 --model R1 --out demo_output/my_graph
```

示例自动筛除自环，按时间与事件键稳定排序，构造评测候选，训练后以块前状态回放。自己的数据需要足够多的已见端点和合法候选。需要原论文证据口径时，使用下面的固定开发前缀和正式回执。

### 4. MathOverflow 实数开发前缀

用官方快照的固定前缀练习复现。准备步骤逐行限制解压范围并核验 SHA-256，只接受 2015-07-15 UTC 之前的指定开发记录。随后可以先跑无 GPU 要求的 SimpleCount，再用支持 BF16 的 NVIDIA GPU 跑 R1。

```powershell
.\.venv\Scripts\python.exe -m scripts.phase4_mathoverflow_dry_run --prepare
.\.venv\Scripts\python.exe -m scripts.phase4_mathoverflow_dry_run --models SimpleCount
.\.venv\Scripts\python.exe -m scripts.phase4_mathoverflow_dry_run --models R1
```

输出进入 `outputs/mvp_v2.2/round5/phase4_preapproval/`。这里复跑的是开发前缀，正式结果见以下汇总。完整命令、模型清单、输出版式、代码入口和历史实验说明都在[复现手册](docs/REPRODUCIBILITY.zh-CN.md)。

## 独立确认性实验

MathOverflow 在 2015-07-15 UTC 起的切分上执行一次冻结评估。Strict Dual-Novel 主终点共 729 对。以下神经模型为 5 个种子的均值 ± 样本标准差。

| 模型 | AUROC | AP |
|---|---:|---:|
| e00 / TRMC-Rel | 0.650471 ± 0.002375 | 0.620230 ± 0.003276 |
| R1 | 0.681379 ± 0.005332 | 0.663060 ± 0.008077 |
| Matched-Only | 0.687000 ± 0.007238 | 0.667732 ± 0.009262 |
| TADDY（本地因果适配） | 0.536091 ± 0.004208 | 0.519133 ± 0.002947 |

预注册的 R1 相对 e00 的配对 **ΔAP 为 +4.28 个百分点**，共享时间块 Bootstrap 95% CI 为 **[+2.76, +5.54] 个百分点**。Matched-Only 在这个子集仍有更高的 AP 点估计，R1 在 Uniform 和 Source-Matched 的 AP 低于 e00。结果支持新关系子集上的增益，并呈现不同候选协议之间的权衡。

- [正式结果全表](results/mathoverflow/paper_summary.md) · [逐种子结果](results/mathoverflow/per_seed_metrics.csv) · [配对 Bootstrap](results/mathoverflow/bootstrap_contrasts.csv)
- [匹配诊断](results/mathoverflow/official_matching.json) · [原始快照与输入哈希](results/mathoverflow/input_manifest.json) · [独立复算回执](results/mathoverflow/independent_recomputation.json)
- [UCI 开发消融](results/development/uci_comparison.md) · [Reddit E06 受控对照](results/development/reddit_e06_summary.csv) · [源节点结果与 Bitcoin-OTC E06](results/development/source_and_bitcoin_e06_summary.csv)

## 代码、权重与数据

- 模型定义、训练和评分实现、对照基线以及独立复算实现可在仓库中查看。外部模型对照是[本地同协议适配实现](docs/REPRODUCIBILITY.zh-CN.md)，对应作者实现见各论文与链接。
- Phase 4 正式运行保存了预测和回执，未生成可直接加载的模型权重文件。公开训练入口可生成新的评分。
- 数据请从上表官方来源获取，遵守各自许可和署名条件。仓库公开汇总指标、逐种子指标与输入指纹。发布包保留合成夹具，不包含原始或派生事件表、历史封存测试工件、私有工作区和凭据。

项目自有代码采用 [MIT](LICENSE) 许可。引用本仓库时请注明版本或 Git commit，数据与对照模型分别引用其原始发布者。

维护者 GitHub [LifeisworthlivingWXiao](https://github.com/LifeisworthlivingWXiao)
