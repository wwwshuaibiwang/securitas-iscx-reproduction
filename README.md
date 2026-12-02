# Securitas ISCX Reproduction

Securitas（NSDI 2026）的 **ISCX 应用流量分类离线复现**，以及分组、位置优先和前段填充的算力与效果对照。本项目包含复现代码和筛选后的实验指标。数据、权重与原始实现从论文作者的仓库获取。

## 安装

建议使用 Python 3.10–3.12。GPU 路径需要支持 `torch.cuda` 的 PyTorch，CPU 路径可用 CPU 版 PyTorch。CUDA 版本按租卡平台的镜像和驱动选择。本地 CPU 基线使用 PyTorch 2.5.1，ModelArts GPU 启动环境使用 PyTorch 2.1.0。

```bash
python -m pip install -r requirements.txt
git clone https://github.com/xgr19/Securitas.git upstream/Securitas-main
git -C upstream/Securitas-main checkout --detach 8abb07184976e2c923d5e44c3001880300d8aa29
```

脚本从 `upstream/Securitas-main/web_securitas_training/` 读取作者的 `data/iscx_session.pkl`、`models/APP_net.pth` 和训练模块。也可以解压同一提交的官方归档到上述目录。使用作者提供的可信文件。

## 运行

### 对照论文图 25 和改进策略

```bash
python -u run_iscx_paper_study.py position-paired --seed 19 --tag h800-position-500
```

只训练公开版和首包分组＋位置优先训练版，各用批大小 256 跑 500 轮。两组逐轮记录损失、准确率和带宽。位置优先训练版将已选窗口规则用于训练和评估，并按每条流量的损失更新策略。历史对照、输出文件和论文条件见 [复现条件](docs/PAPER_REPRODUCTION.md)。

### GitHub 下载后运行完整对照

```bash
python -u run_h800_from_github.py
```

入口要求已安装 PyTorch 和 curl。它安装其余 Python 依赖，从作者仓库按固定提交下载所需的七个文件并校验 SHA-256，再执行两组完整的 CPU 方法对照。两组分别使用种子 2023 和 19 的第 500 轮策略导出的动作。每份 JSON 保存八种起始状态各自的动作序列，并记录原检查点的 SHA-256。输出位于 `results/v100-*-s2023-suite/summary.csv` 和 `results/v100-*-s19-suite/summary.csv`。

### CPU 基线试跑

```bash
python -u run_author_iscx.py --name cpu-smoke --epochs 8 --batch-size 128
```

### CUDA 基线

```bash
python -u run_author_gpu.py --name gpu-smoke --epochs 8 --seed 2023
python -u run_author_gpu.py --name gpu-author-s2023 --epochs 500 --seed 2023
```

CUDA 默认批大小 256，学习率 0.001。500 轮会保存第 8、100、200、400、500 轮的策略权重。`training/results.txt` 记录发布测试集上的准确率与模拟额外带宽，`run.json` 保存配置。

### 多进程运行

双卡 ModelArts 环境可用 `python -u run_modelarts_v100.py full`，每张卡各跑一个不同种子。单张 H800 可以先测单进程和双进程的总吞吐，再决定是否并行。

```bash
python -u run_h800_suite.py benchmark
python -u run_h800_suite.py train --jobs auto --seeds 47 83
```

### 完整方法对照

已有长训权重时可以直接在 CPU 上运行：

```bash
python -u run_h800_suite.py compare --anchor results/gpu-author-s2023/training/epoch-0500.pth
```

这条命令在验证集上筛选固定模板、首包分组、位置优先、前段填充、模板混用和动作抖动，再在精确去重后的测试子集上评估。主要输出为 `results/h800-suite/summary.csv`。用 `--tag` 给重复运行命名，避免覆盖已有记录。

## 已核对的指标

在 406 条精确去重的 ISCX 会话上，下表是三个模拟种子的均值。类别识别准确率越低，表示所列评估器越难正确识别。带宽为离线模拟估值。

| 防御方法 | 固定 App-Net | 重训随机森林 | 重训梯度提升树 | 额外带宽 |
| --- | ---: | ---: | ---: | ---: |
| 原版短轮策略 | 41.79% | 65.02% | 66.75% | 5.95% |
| 首包分组＋位置优先 | 22.17% | 67.00% | 68.47% | 5.39% |
| 前 24 个动作 | 44.09% | 63.38% | 66.58% | 2.55% |

完整口径和逐种子结果见 [实验说明](docs/EXPERIMENTS.md) 与 [`reported_results/`](reported_results/)。这些是在固定 App-Net 和 ISCX 应用分类上的探索性结果。原始测试集与训练集存在完全匹配的轨迹，去重仅排除完全匹配。论文的原生网站指纹与交换机实验需要独立的评估流程。GPU 长训入口和已核对的 CPU 结果分别记录。

## 引用

- [Securitas，Xie 等，NSDI 2026](https://www.usenix.org/conference/nsdi26/presentation/xie-guorui) · [作者仓库](https://github.com/xgr19/Securitas)
- [FRONT 与 GLUE，Gong 与 Wang，USENIX Security 2020](https://www.usenix.org/conference/usenixsecurity20/presentation/gong)
- [RLpatch，Chen 等，IEEE TNSM 2025](https://doi.org/10.1109/TNSM.2025.3602964)
- [FRUGAL，Wang 等，NDSS 2026](https://www.ndss-symposium.org/ndss-paper/cease-at-the-ultimate-goodness-towards-efficient-website-fingerprinting-defense-via-iterative-mutual-information-minimization/)
