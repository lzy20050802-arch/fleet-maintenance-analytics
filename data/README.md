# 数据目录

将 Component X 数据集 v2 的原始 CSV 放入 `data/raw/`。保留原始文件名，按训练、验证、测试分区分别处理。

- `train_operational_readouts.csv`、`train_specifications.csv`、`train_tte.csv`
- `validation_operational_readouts.csv`、`validation_specifications.csv`、`validation_labels.csv`
- `test_operational_readouts.csv`、`test_specifications.csv`、`test_labels.csv`

测试标签仅在模型与策略锁定后用于最终评估。数据表关联和口径见 [数据字典](../docs/数据字典.md)。

## 来源与许可

Component X 数据集 v2，Scania CV AB。作者 Tony Lindgren、Olof Steinert、Oskar Andersson Reyna、Zahra Kharazian、Sindri Magnússon。

来源 [数据集页面](https://researchdata.se/en/catalogue/dataset/2024-34/2)，[DOI](https://doi.org/10.5878/jvb5-d390)。许可 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。转换及衍生数据由本项目处理，原始数据保持不变。

## 本次数据核对

本次运行从官方服务获取 6 张规格、事件与标签小表，运行大表使用 [Kaggle 镜像](https://www.kaggle.com/datasets/tapanbatla/scania-component-x-dataset-2025) 的压缩包。已核对压缩包 CRC、6 张小表字节、训练文件官方分块及读数与车辆数量。未对三张大表做官方全文件逐字节比对。项目的 [SHA-256 清单](../docs/data.sha256) 基于本次实际输入生成，复现脚本默认走官方源。
