# 数据、模型和软件声明

本项目的原创代码采用 [MIT 许可证](LICENSE)。数据文件及其节选、包含车队数据的衍生结果和模型单独说明，不把代码许可延伸到第三方材料。依赖库由 pip 安装，各自保留原有许可。

**数据来源**　Scania CV AB，Tony Lindgren、Olof Steinert、Oskar Andersson Reyna、Zahra Kharazian、Sindri Magnússon，SCANIA Component X Dataset v2，[数据集 DOI](https://doi.org/10.5878/jvb5-d390)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。下载与核对方式见 [数据目录](data/README.md)。

**再加工内容**　examples/predict.json 节选了验证集 5 辆匿名车辆的可见读数，转换为 JSON 并将规格类别转为数字，去除标签。results、reports 中的数据表和评估结果源于清洗、时间截面抽取、聚合、预测和离线排程。models/v1.txt 与 models/v1.json 是本项目训练的模型和校准参数。本地发布包中的上述数据节选、衍生数据和已训练参数按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供，重用时请保留数据来源并说明所做修改。工单资源约束、技师和自定义排程示例系模拟。项目未获数据提供方背书。

**使用限制**　这是研究和软件演示。模型不能代替维修诊断或安全检查。排程依赖匿名变量、模拟工时和假设代价，真实运营前需进行本地验证。API 默认仅供本机使用，无认证与 TLS。请勿将内部工单、客户标识或业务密钥放进公开仓库。

