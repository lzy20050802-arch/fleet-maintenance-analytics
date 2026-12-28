# FleetCare · 车队预测性维护与检修调度

[![GitHub Actions](https://github.com/lzy20050802-arch/fleet-maintenance-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/lzy20050802-arch/fleet-maintenance-analytics/actions/workflows/ci.yml) · [下载发行包](https://github.com/lzy20050802-arch/fleet-maintenance-analytics/releases/latest)

**从 1,516,819 条车辆读数到一张五日工单表。** 用 Scania 匿名工业数据研究三个问题：哪些车辆值得优先检查，有限名额能覆盖多少紧急车，现有技师和备件能否完成这些任务。

[English](README.en.md) · [离线首页](index.html) · [接入自己的工单](docs/接入指南.md) · [API](docs/API.md) · [部署与复现](docs/部署与复现.md) · [变更记录](CHANGELOG.md)

> **4.0.0 研究版**　内含冻结的模型、评估结果及离线页面。解压后直接打开 `index.html`，无需 Python 或外部数据。托管平台若只显示 HTML 源码，请将完整仓库下载到本机后打开。

## 三条体验路径

| 目标 | 入口 | 你可以做什么 |
|---|---|---|
| 评估模型 | [容量实验](reports/检修评审.html) · [模型对比](reports/第二阶段对比.html) | 调整名额，比较紧急命中、误报和名单变化 |
| 评审排程 | [五日排程](reports/五日检修排程.html) · [基准工单](results/v3/test/work_orders.csv) | 切换 11 种资源情景和 3 种策略，按工位查看每日任务 |
| 接入业务 | [工单样例](examples/work_orders.csv) · [车间配置](examples/workshop.json) · [原始读数示例](examples/predict.json) | 上传自己的预测与工单，或从原始读数调用接口 |

## 快速开始

推荐 Python 3.13。以下命令在解压目录运行，Linux 或 macOS 请把解释器路径换成 `.venv/bin/python`。这些演示不需要重新训练。

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python pipeline.py check
.venv\Scripts\python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

Windows 完成安装后可双击 **启动看板.cmd**、**自定义排程.cmd** 或 **启动接口.cmd**。看板包含风险排序、模型质量、单车解释、版本对比、工位排程、工单导入和批次监测。单车原始趋势需本地运行读数 Parquet。

在新终端试排 28 辆示例车。默认安排 15 辆，剩余 13 辆附未排原因。选择一个新的输出目录以免覆盖原结果。

```powershell
.venv\Scripts\python schedule.py --orders examples/work_orders.csv --config examples/workshop.json --out output/demo
```

启动 API 后浏览 [交互文档](http://127.0.0.1:8000/docs)，另开终端运行 `.venv\Scripts\python api_demo.py`。示例依次调用预测、排程、监测与运行记录查询。服务使用 SQLite 保存摘要，不保存请求中的车辆明细。仅限本机使用，无身份认证或 TLS。

## 核心结果与决策

测试批次含 5,045 辆车，其中 101 辆位于维修前最近 12 个相对时间单位。各车只有一个可见截面。主实验限定 50 个名额。

| 策略 | 命中紧急车 | 名单精确率 | 紧急车覆盖率 |
|---|---:|---:|---:|
| 随机抽查，期望 | 1.00 | 2.0% | 0.99% |
| 逻辑回归 | 2 | 4% | 1.98% |
| 二分类 LightGBM 基线 | 5 | 10% | 4.95% |
| V1 五分类紧急风险 | 7 | 14% | 6.93% |
| V1 预期代价降幅 | 8 | 16% | 7.92% |
| V2 二分类紧急风险 | 7 | 14% | 6.93% |

**模型选择**　V2 的平均精确率从 0.0570 提高至 0.0757，但前 50 名的命中差 95% 配对重抽区间为 −6 至 5 辆。V2 复用了 V1 测试批次。保留 V1 为默认模型，V2 用于研究对比。即使表现最好的名单也漏掉了 93 辆紧急车，不能单凭该模型决定是否停运。

**资源选择**　基准排程在 5 个模拟工作日内安排 44 辆车，使用 111 个工时。增加 10 件 A 类备件后可安排 50 辆。30 次重新分配工单类型的测试中，每次都能多排车辆，但只有 13 次多命中紧急车。求解最优指给定假设下的预期目标最优，无法保证实际损失下降。

**监测**　测试批次的风险分布 PSI 约为 0.110，未超过演示阈值 0.2。模型预测紧急总量约 130.85 辆，高于实际 101 辆。监测页同时展示分布变化和有标签时的校准表现。

## 工程结构

```mermaid
flowchart LR
  A[运行读数与规格] --> B[DuckDB 时间窗口]
  B --> C[按车分组训练与校准]
  C --> D[LightGBM 原生模型]
  D --> E[FastAPI 预测]
  E --> F[风险与代价排序]
  F --> G[HiGHS 多日排程]
  H[工时、技能、库存、预算] --> G
  G --> I[工单与未排原因]
  E --> J[批次监测]
  J --> K[SQLite 运行摘要]
```

| 模块 | 实现与研究材料 |
|---|---|
| 数据与统计 | [质量审计](reports/数据质量.md) · [生存分析](reports/随访分析.md) · [字段口径](docs/数据字典.md) · [历史窗口](sql/history.sql) |
| V1 风险与决策 | [方法](docs/建模方法.md) · [决策简报](reports/检修决策简报.md) · [容量曲线数据](results/test_capacity.csv) |
| V2 模型研究 | [六组实验](results/v2/screen.csv) · [模型复盘](reports/第二阶段模型复盘.md) · [配对区间](results/v2/intervals.csv) |
| V3 运筹优化 | [模型推导](docs/排程模型.md) · [调度复盘](reports/第三阶段排程复盘.md) · [敏感性分析](results/v3/test/sensitivity.csv) |
| V4 服务与验收 | [接口契约](docs/API.md) · [模型一致性](results/portable_check.csv) · [监测结果](results/monitor.json) · [自动化测试](tests/) |

## 复现与贡献

- `python pipeline.py check` 验证当前版本，包含本机 HTTP 服务测试。
- `python pipeline.py replay` 用已发布的预测重新运行排程和敏感性分析，再验收。
- `python pipeline.py full` 在全新目录下载或校验原始数据，从头训练并复现整个流程。需要 curl，详见 [数据来源与许可](data/README.md) 和 [部署指南](docs/部署与复现.md)。
- `docker compose up --build --wait` 启动 API 与看板。本机分别访问 8000、8501 端口。容器与原生环境的验证范围见 [验收记录](reports/发布验收.md)。
- `python package_release.py` 按 [文件清单](release-files.txt) 生成 ZIP 和 SHA-256。发布前请复核清单内文件没有混入自有数据。参阅 [贡献指南](CONTRIBUTING.md)。

## 证据边界与许可

数据共 33,641 辆车。维修或更换记录不能直接解释为道路故障。数据中的相对时间与排程中的模拟工作日没有换算关系。车间技能、库存、支出和每日折现均为情景假设。项目为 AI 辅助开发的本地研究应用，尚无现场试点或收益验证。

原创代码采用 [MIT](LICENSE)。Scania Component X v2 来源、署名、CC BY 4.0 及衍生材料范围见 [声明](NOTICE.md)。发布包包含少量公开示例、冻结输出与原生推理模型，不含完整原始数据、训练缓存、用户数据库或虚拟环境。
