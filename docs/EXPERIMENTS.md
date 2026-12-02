# 实验口径与结果来源

## 原版复现

作者发布的 ISCX 数据经原始预处理后包含 2,200 条训练会话和 500 条测试会话，程序按六类应用计算准确率。固定作者的 App-Net 检查点，只训练 Securitas 防御策略。CPU 版运行 8 轮，批大小 128，种子 2023。无防御准确率为 78.80%，第 8 轮为 41.60%，估计额外带宽为 5.6330%。第 4 轮为 40.20%，该轮权重被用于后续探索性对照。作者脚本按照发布测试集筛选逐轮最低准确率，后续实验以预先指定的轮次作为主要对照。

## 模板与位置对照

| 文件 | 方法和口径 |
| --- | --- |
| [`author_cpu_8_epochs.csv`](../reported_results/author_cpu_8_epochs.csv) | 原版 CPU 训练的逐轮准确率与模拟开销。 |
| [`size_router_5_seeds.csv`](../reported_results/size_router_5_seeds.csv) | 固定 App-Net 对照原短轮策略、全局模板、首包大小分组和首包大小加方向。 |
| [`position_windows_5_seeds.csv`](../reported_results/position_windows_5_seeds.csv) | 借鉴 RLpatch 的位置选择，比较首包分组、位置优先和位置打乱。 |
| [`robustness_validation.csv`](../reported_results/robustness_validation.csv) | 前段填充、模板混用、动作抖动等候选的验证数据。 |
| [`robustness_test_500_sessions.csv`](../reported_results/robustness_test_500_sessions.csv) | 公开测试集上的三种子对照。 |
| [`robustness_test_406_unique_sessions.csv`](../reported_results/robustness_test_406_unique_sessions.csv) | 去掉 93 条跨训练集完全匹配的会话和 1 条测试集内部完全重复的会话后的三种子结果。 |

`accuracy` 和 `*_accuracy` 是 0–1 范围的准确率。`overhead` 是模拟额外字节除以原始字节。`seed` 对应同一批会话上的模拟随机种子。固定 App-Net 使用作者模型，随机森林和梯度提升树在相应防御流量上重新训练。

## 当前可验证的结论

- **位置优先**的主要收益体现在固定 App-Net 上。精确去重后固定 App-Net 准确率为 22.17%，估计带宽为 5.39%。重训随机森林准确率为 67.00%，原短轮策略为 65.02%。
- **前 24 个动作**保留为低带宽对照。精确去重后估计带宽为 2.55%，重训随机森林准确率为 63.38%，固定 App-Net 准确率为 44.09%。该设置受 FRONT 启发，仍使用 Securitas 的分片与注入模拟。
- **后续复核**固定预算和长训检查点，分别比较固定和重训后的分类器。随机种子只改变模拟过程，独立采集的数据仍然需要验证。公开仓库提供的是已核对的本机结果，租卡作业的最终权重和数据以相应运行记录为准。
