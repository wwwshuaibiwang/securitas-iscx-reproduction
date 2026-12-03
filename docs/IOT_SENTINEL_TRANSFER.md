# 用 IoT Sentinel 测试已经训练好的防御

这个实验把已训练的 ISCX 防御策略直接用到带标签的 IoT 设备初始化抓包，比较跨数据集迁移效果。IoT Sentinel 是额外的公开验证集。Securitas 论文中的 IoT 实验使用 HomeMole，两个数据集对应不同的测试条件。

## 服务器运行

```bash
git pull --ff-only
python -u run_iot_sentinel_transfer.py
```

脚本下载约 29 MB 的固定版本公开镜像，校验 SHA-256，并从仓库载入已归档的两份 H800 第 500 轮权重和冻结位置模板。已有数据可用 `--archive /path/to/captures_IoT_Sentinel.zip` 指定。不同版本会记录实际校验值。重复运行可用 `--tag iot-sentinel-transfer-02`。需要已有的 PyTorch、NumPy、scikit-learn 和 curl。评估在 CPU 完成。

## 数据和口径

- 数据来源为 Aalto University 的 IoT Sentinel 采集，DOI 10.24342/285a9b06-de31-4d8b-88e9-5bdba46cc161。 [官方发布](https://research.aalto.fi/en/datasets/iot-devices-captures/) · [固定镜像](https://github.com/andypitcher/IoT_Sentinel/tree/0ab9dc0447166a63cfd0c774b9ee7880198c395f/captures_IoT_Sentinel)
- 从设备的 STA 抓包中提取前 256 个可用 IPv4 TCP／UDP 包。方向按设备 MAC 判断，长度使用含传输层头部的 IPv4 载荷字节数。保留至少 8 个可用包的抓包，以大小和方向序列去重，排除跨标签完全相同的序列。按设备目录作为分类标签，划分独立抓包用于训练和测试。
- 用干净训练抓包拟合固定随机森林评估器，比较无防御、原版冻结权重、旧冻结位置模板、联合训练版冻结权重。除无防御外，各方法用相同的三个模拟种子。识别准确率的单位是抓包。带宽是公开模拟器估算值。
- `results/iot-sentinel-transfer-01/summary.csv` 保存均值，`per_seed.csv` 保存每次模拟，`capture_split.csv` 保存样本划分。`run.json` 保存输入校验值、首包各组样本数和评估设置。如果首包几乎都落入一个组，应按规则在该数据上的实际覆盖解读结果。

HomeMole 官方发布路径为作者链接的 Google Drive。CW100 公开档案使用 Tor cell 表示。两者应在确认实际数据和预处理口径后追加实验。 [HomeMole 发布](https://github.com/DongShuaike/iot-traffic-dataset) · [CW100 发布](https://tor-wf-dl.distrinet-research.be/)

## 首次验证

实际归档解析出 455 个可用抓包，覆盖 27 个设备目录。其中 341 个用于拟合固定评估器，114 个用于测试。计算所有防御方案在相同三种模拟随机种子下的均值。

| 方法 | 设备识别准确率 | 平衡准确率 | 估算额外带宽 |
| --- | ---: | ---: | ---: |
| 无防御 | 85.96% | 88.15% | 0.00% |
| 作者公开版冻结策略 | 70.47% | 72.10% | 13.54% |
| 旧冻结位置模板 | 72.22% | 73.58% | 11.88% |
| 联合训练版冻结策略 | 72.51% | 73.83% | 13.07% |

这一轮原版降低设备识别准确率最多。旧位置模板的额外带宽最低。ISCX 阈值 32、40 字节划出的三个组，分别只收到 9、1、104 个测试抓包，所以应谨慎解读位置规则在其他设备数据上的迁移收益。
