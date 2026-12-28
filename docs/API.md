# 本地 API 使用说明

服务版本 4.0.0，接口路径使用 /v1。模型标识、传感器和规格字段及模型校验值可通过 /v1/schema 查询。

## 启动

在项目根目录安装依赖并准备本机可信的 models/v1.json、models/v1.txt 及 results/validation.csv。模型文件须与元数据的 SHA-256 和特征顺序匹配。

```powershell
.venv\Scripts\python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

浏览 http://127.0.0.1:8000/docs 可查看交互文档。另可访问 /openapi.json 获取接口定义。

本地预测示例使用项目内的 JSON。PowerShell 中将整个 @文件名参数放在引号内，避免被当作语法解析。

```powershell
curl.exe -H "Content-Type:application/json" --data-binary "@examples/predict.json" http://127.0.0.1:8000/v1/predict
```

## 接口

| 方法与路径 | 输入与输出 |
|---|---|
| GET /health | 返回状态、服务版本和模型名，同时检查 SQLite 可读性。 |
| GET /v1/schema | 返回 model、sensors、specs、sha256。 |
| POST /v1/predict | 接收 vehicles 数组，返回 run_id 和 predictions。 |
| POST /v1/schedule | 接收 orders 和 config，返回 run_id、summary、work_orders、unassigned、daily。 |
| POST /v1/monitor | 接收 observations 数组，返回 run_id、车辆数、漂移指标和可选表现指标。 |
| GET /v1/runs | 按最近写入顺序返回 items，limit 默认 20，范围 1–100。 |
| GET /v1/runs/{run_id} | 返回单次运行的编号、时间、类型和摘要。 |

### 预测

所有接口的 vehicle_id 须为小于 10¹⁸ 的正整数。每辆车提供唯一的 vehicle_id、specs 和 readings。specs 必须包含 Spec_0 至 Spec_7，值为 0–100000 的整数。每条读数包含非负 time_step 和 /v1/schema 列出的全部传感器字段。传感器可为有限数值或 null，每行至少有一个传感器非空。同车时间戳不得重复。

每批 1–500 辆，总读数不超过 5000 条。请提交截至评分时点的完整历史。服务取每车最新截面，返回 n_obs、time_step、missing、p0–p4、risk 和 review。risk 为 p3+p4，读数少于 3 条或缺失比例超过 30% 时 review 为 true。字段名及示例结构见 examples/predict.json。

### 排程

每批提交 1–20,000 条工单。将 examples/workshop.json 的完整对象放入 config 字段，与 orders 数组并列。orders 中每项包含 vehicle_id、job（A、B 或 C）及 p0 至 p4。概率须非负、有限且合计为 1，车辆不可重复。车间配置包含班次、技师、工位、库存、预算和工单资源需求。支持 1–14 天，名额最多 500。响应提供排入工单、未排入原因及每日汇总。工单类型与资源参数需由业务方核实。

### 监测

observations 每批 1–20,000 辆，每车一条，包含 vehicle_id、正整数 n_obs、非负 time_step、0–1 范围的 missing 和 risk。可选 label 为 0–4 的真实等级。提供标签时须全批完整。以验证集为参照计算各字段 PSI，批次少于 200 时标记 small_batch，其他批次 PSI 不低于 0.2 时标记 review。带标签时另返回紧急车辆数、预测风险总和、前 50 名命中数、AP 和 Brier 分数。不足 50 辆时统计全批命中。批次中全是紧急车或全是非紧急车时，AP 返回 null。监测不会重新训练模型。

## 存储与运行限制

默认数据库为 runtime/fleetcare.sqlite3，可通过环境变量 FLEETCARE_DB 指定路径。启动时创建目录和表，持久化运行编号、UTC 时间、类型及摘要。预测和排程明细不写入运行历史。请限制数据库和日志的本机访问权限，避免提交敏感数据。

当前服务面向本地使用，无身份认证、访问控制或 TLS。不要直接暴露到公网。请求体上限为 12 MiB，排程在单个服务进程内限并发。多进程部署时信号量不跨进程共享，SQLite 写入和求解资源需另行评估。现场使用前应结合人工复核、真实资源和完整随访验证。

## 错误处理

- 422 表示字段、类型或业务数据校验失败。查看 detail，核对字段、时间戳和概率。
- 413 表示请求体超过限制。
- 429 表示排程器正忙，可稍后重试。
- 503 表示运行存储不可用或求解未在限制内获得认证排程，分别检查数据库路径权限及排程配置。
- 404 表示运行编号不存在。

模型缺失、校验失败或依赖不可用时服务可能无法启动，请检查启动日志。
