# GFormer 移植说明

本项目将作者发布代码的核心架构和联合目标接入 ReChorus。实验属于课程数据上的 CPU 适配复现，不能视为原论文数值的逐项复现。

## 来源

- ReChorus 2.0：THUwangcy/ReChorus，提交 `c164ec4303cc20ddcfbd1b57de366a481811d1e5`，MIT 许可证见 `ReChorus/LICENSE`。
- GFormer：HKUDS/GFormer，提交 `b2b7bafc30bb5ae592f839e9cd61a5609f83c0ad`，Apache-2.0 许可证见 `third_party/GFormer-LICENSE.txt`。
- `gformer_core.py` 从作者 `GFormer-main/Model.py` 改写，并在文件头注明来源和改动。
- LightGCN、BUIR、BaseReader、BaseRunner、GeneralModel 等来自 ReChorus；未把上游实现标作原创。

## 模块与训练目标

`GFormer.py` 继承 `GeneralModel`，保留 `BaseReader` 和框架 Dataset/评估接口。
核心模块包括 GTLayer、PNNLayer、LocalGraph、RandomMaskSubgraphs 和 LightGCN 传播。
`CourseRunner.py` 继承 `BaseRunner`，使三模型共享完整训练交互上的一次全批量更新预算。

训练损失按作者 Main.py 的计算定义：

1. 推荐正项：`-mean(dot(user, positive_item))`。
2. 依据分支 BPR：`mean(softplus(-(dot(rationale_user,rationale_item)-dot(rationale_user,negative_item))))`。
3. 用户和物品各自的 `logsumexp` 均匀性项，乘 `ssl_weight`。
4. 用户到所有物品的交叉 `logsumexp` 项。
5. 依据/补集的逐元素乘积 `logsumexp`，乘 `independence_weight`。此项与作者 `contrastNCE` 的实际代码一致，不能误写成标准 InfoNCE。
6. network 参数平方和正则，乘 `gformer_reg`；优化器另使用统一的 `weight_decay=l2`。

`log(exp(x).sum())` 改为稳定的 `logsumexp`，BPR 使用稳定 `softplus`；没有省掉多项损失后冒充完整 GFormer。

## 有意的适配与偏差

| 项目 | 作者实现 | 本项目 |
|---|---|---|
| 数据与评价 | Yelp/Ifashion/LastFM、作者原切分与指标 | ReChorus 的 Amazon/MovieLens；固定候选 HR/NDCG |
| ID | 0 起点真实节点 | 1 起点，保留框架占位 ID 0，构图/采样/评分排除占位 |
| 设备 | 多处硬编码 CUDA | 使用统一 CPU device；图张量注册为 buffer |
| 批次 | minibatch，每批更新 | 每轮全部训练正交互参与，单次优化器更新；最多 60 轮，早停 15 轮 |
| 图刷新 | fixSteps 周期 | 每次全批量更新刷新采样图和 anchor；不跨更新复用随机图 |
| 维度 | 默认 32 | 三个模型统一 16；GFormer 4 heads、2 层 GCN、8 anchors |
| 自监督 anchors | 当前批节点/所有候选 | 最多 256 个随机查询节点，分母仍包括全部真实节点；是控制内存的 Monte Carlo 近似 |
| 最短路 | NetworkX BFS | SciPy unweighted shortest_path，保持 reciprocal(distance+1) 语义，每轮重新选 anchor |
| PNN own-feature | repeat/reshape 会错配节点 | 改为每个节点自身特征，并代数分解线性变换，避免 N×A×2D 中间张量 |
| 图掩码 | 有向边分别抽样 | 沿用作者代码的边抽样语义，非强制对称化；原始训练图检查为对称 |
| 位置线性层 | 部分定义但未在 forward 中使用 | 保留以使核心代码可追踪，不声称所有定义层均参与前向 |
| 模型挑选 | 作者示例按测试 Recall 报最好轮次 | 只用 dev NDCG@20 选轮次，训练完成后再测 test |

主实验没有进行大规模超参数搜索。lr=.01、维度16、优化器/更新上限为事先统一设置，结果只适用于此预算，不能据此宣称模型达到原论文最优性能。三模型相同轮次并不表示相同计算时间或相同损失函数。

## 数据边界

所有图、anchor 距离和训练负采样仅依赖训练集。验证/测试正例不用于图构造；训练负例允许成为未知的 holdout 正例，符合框架 train-only 负采样语义。
训练负例按 seed/epoch 的独立随机流生成，GFormer 与 LightGCN 的同一 seed/epoch 使用相同负例。BUIR 目标仅使用正例，仍保留其 EMA 更新。

Amazon 原候选列表的重复负例原样保留，不在模型之间改变。MovieLens 依据框架官方 notebook 的核心流程：评分>=4，迭代5-core，全局日期跨度80%/90%阈值，过滤未见用户/物品，99个无重复负例。
相对 notebook，固定 UTC 日界，独立负采样算法及仅导出 general 模型使用的列；不保证逐行等同 notebook。来源、划分统计和 SHA-256 见 data_audit.json。

## 验证

`python -m unittest discover -s tests -v` 验证 train-only 图/占位、位置代数分解、注意力/位置梯度、保存加载预测一致性、指标排名及消融分支。
每次训练保存 `history.json`、`train.log`、dev 选出的 `best.pt` 和 `result.json`。
这些检查支持实现的工程正确性，不足以证明与论文全部公式完全等价；报告对所有已知差异明确标注。
