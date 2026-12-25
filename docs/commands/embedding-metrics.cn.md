# otuformer embedding metrics

[English](embedding-metrics.md) | [中文](embedding-metrics.cn.md)

## 目的

`pretrain`、`finetune` 与 `extract` 以相同字段名计算嵌入质量指标。本文定义这些共享指标、
各自的不可用条件、写入位置，以及定义发生过哪些变化。

各受影响命令各自记录自己的 flag 与默认值；本文只做链接，不重复这些内容。

## 适用命令

| 命令 | 指标写入位置 | 文档 |
|---|---|---|
| `otuformer pretrain` | `logs/metrics.pretrain.csv` | [pretrain](pretrain.cn.md) |
| `otuformer finetune` | `logs/metrics.finetune.csv` | [finetune](finetune.cn.md) |
| `otuformer extract` | 输出目录下的 `metrics.csv` | [extract](extract.cn.md) |
| `otuformer cluster` | `UPGMA/metrics.csv`（分区与树指标，不使用下方共享字段） | [cluster](cluster.cn.md) |

## 指标

- `Linear_Probing_Acc` 为普通 CV 准确率；`Linear_Probing_Balanced_Acc` 为同一 CV 过程的
  类别均衡准确率。
- 保留历史字段 `kNN_Acc_k1`、`kNN_Acc_k5`、`kNN_Acc_k20`。
- `mAP` 只对非查询样本排序，并排除没有非自身相关项的查询。`Recall@k` 刻意保留全部查询
  （含单例标签）作为分母；两者的单例查询口径不同，用于保持历史可比性。
- `Silhouette_Score` 是相对真实标签的余弦轮廓系数。

## 可用性规则

- kNN 与线性探测共用同一个显式打乱的
  `StratifiedKFold(shuffle=True, random_state=42)`；折数为 `min(5, 最小类别样本数)`，
  两类数据不再被强制为两折。某类只有 1 个样本时，所有 CV 指标不可用。
- 请求的 `k` 超过最小训练折（`Recall@k` 为 `n_samples - 1`）时按不可用处理，不再静默改名。
- 无法计算的指标写为空 CSV 字段，绘图时表现为断点而非 0。当归一化后的不同嵌入数少于
  类别数时，聚类指标按不可用处理，不再伪造单一簇。

## CSV 字段

`extract` 在 `--label-csv` 至少包含两个类别时写入 `metrics.csv`。三者对嵌入指标使用相同的字段名：
`kNN_Acc_k1`、`kNN_Acc_k5`、`kNN_Acc_k20`、`Linear_Probing_Acc`、
`Linear_Probing_Balanced_Acc`、`mAP`、`Recall@k`、`Silhouette_Score`。
`pretrain` 与 `finetune` 还在 `metrics.<task>.csv` 的每个评估行追加完成 epoch 的训练摘要：`total_epochs`、更新数、`train_loss`、耗时及语义化优化器分组学习率列（单组为 `lr`，权重衰减分组为 `decay_lr`/`no_decay_lr`，finetune 按布局为 `backbone_lr`/`head_lr`/`projector_lr`/`prototype_lr`/`readout_lr`）。只在成功的评估保存时写行（默认每 10 个 epoch 及最后 epoch）；嵌入评估与训练摘要在同一行，不再写每轮占位行，也不为这两个 final/latest 训练器写 monitor/best 列。在已有输出目录重新生成曲线时，会保留 `metrics.<task>.csv` 里先前合并行与当前调用 epoch 历史；若早先调用使用了 `--disable-embedding-metrics`，这些 epoch 没有持久化的完整 epoch CSV 历史，也不会用采样即时行伪造。

`cluster` 也会写入 `metrics.csv`，但它是另一种产物：每个 cutoff 一行，包含分区质量列与树级的 `monophyly_proportion`；后者在固定的输出 UPGMA 树上计算，详见 [cluster](cluster.cn.md)。它不使用上面的共享嵌入指标字段名。

## 版本注记

- **v0.7.1** — CV 折选择、子采样顺序、`mAP` 自包含与不可用值处理均已改变，因此旧值不可直接
  比较。字段名与历史行仍可读取；`--resume` 的 v0.7.0 `metrics.pretrain.csv` /
  `metrics.finetune.csv` 会就地补一列空的 `Linear_Probing_Balanced_Acc`。
