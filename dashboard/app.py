from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="车队维保决策台", page_icon="🚘", layout="wide")
st.markdown(
    """
<style>
.block-container {max-width: 1480px; padding-top: 2rem}
[data-testid="stMetric"] {background:#f1f5f9;color:#133435; border:1px solid #dce5ed; border-radius:14px; padding:16px}
h1,h2,h3 {letter-spacing:-.035em}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def load_results(split, modified):
    df = pd.read_csv(ROOT / "results" / f"{split}.csv")
    for col in ["label", "p0", "p1", "p2", "p3", "p4"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["risk"] = df.p3 + df.p4

    df["urgent"] = df.label >= 3
    return df


@st.cache_data
def read_operational(split, vehicle, modified):
    path = ROOT / "data" / f"{split}_operational_readouts.parquet"
    with duckdb.connect() as con:
        return con.execute(
            "SELECT * FROM read_parquet(?) WHERE vehicle_id = ? ORDER BY time_step",
            [str(path), str(vehicle)],
        ).fetchdf()


def style(fig):
    fig.update_layout(
        template="plotly_white",
        margin={"l": 12, "r": 12, "t": 30, "b": 12},
        colorway=["#087f8c", "#e07a36", "#526db3"],
    )
    return fig


def rank(df, method):
    out = df.copy()
    out["priority"] = out["risk"] if method == "紧急风险" else out["saving"]
    if method == "预计正降幅":
        out = out[out.priority > 0]
    return out.sort_values(
        ["priority", "vehicle_id"], ascending=[False, True], kind="stable"
    )


st.title("车队维保决策台")
st.caption("下方总览为 V1 结果。选择「V3 多日排程」查看工位、技师和备件分配。")
splits = (
    ["test", "validation"]
    if (ROOT / "results" / "test.csv").exists()
    else ["validation", "test"]
)
split = st.sidebar.selectbox(
    "数据集",
    splits,
    format_func=lambda x: {"validation": "验证集", "test": "测试集"}[x],
)
path = ROOT / "results" / f"{split}.csv"
if not path.exists():
    st.info(f"等待生成结果文件：results/{split}.csv")
    st.stop()
df = load_results(split, path.stat().st_mtime_ns)
if df.empty:
    st.warning("结果文件为空。")
    st.stop()
false_cost = st.sidebar.number_input(
    "误检相对成本", min_value=0.0, value=10.0, step=1.0
)
df = df.copy()
df["saving"] = (
    -false_cost * df.p0 + 191 * df.p1 + 292 * df.p2 + 393 * df.p3 + 500 * df.p4
)
method = st.sidebar.radio("排序依据", ["紧急风险", "预计正降幅"])
quota = st.sidebar.number_input(
    "维保名额", min_value=1, max_value=len(df), value=min(50, len(df)), step=1
)
ordered = rank(df, method)
selected = ordered.head(int(quota))
hits = int(selected.urgent.sum())
total = int(df.urgent.sum())
cols = st.columns(4)
cols[0].metric("评估车辆", f"{len(df):,}")
cols[1].metric("紧急车辆", f"{total:,}")
cols[2].metric("入选紧急车辆", f"{hits:,}")
cols[3].metric("紧急覆盖率", f"{hits / total:.1%}" if total else "—")

chosen_ids = set(selected.vehicle_id)
labels = df.label.fillna(0).astype(int).clip(0, 4)
no_cost = labels.map({0: 0, 1: 200, 2: 300, 3: 400, 4: 500})
yes_cost = labels.map({0: false_cost, 1: 9, 2: 8, 3: 7, 4: 0})
cost = yes_cost.where(df.vehicle_id.isin(chosen_ids), no_cost)
st.metric("回测总成本", f"{cost.sum():,.1f}", help="按实际等级和是否入选计算。")
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    [
        "V1 名额分配",
        "V1 模型质量",
        "V1 单车分析",
        "V2 排序对比",
        "V3 多日排程",
        "自定义排程",
        "模型监测",
    ]
)
with tab4:
    if (ROOT / "results" / "v2" / f"{split}_scores.csv").exists():
        from compare import render_comparison

        render_comparison(ROOT, split, quota)
    else:
        st.info("运行 run_v2.py 后可查看新旧排序。")
with tab7:
    from monitoring import render_monitor

    render_monitor(ROOT)
with tab6:
    from planner import render_planner

    render_planner()
with tab5:
    from dispatch import render_dispatch

    render_dispatch(ROOT, split)
with tab1:
    st.subheader("优先维保名单")
    st.caption("同分按车辆编号升序排列。预计降幅按各等级概率加权计算。")
    display = selected.copy()
    display.insert(0, "rank", range(1, len(display) + 1))
    fields = ["rank", "vehicle_id", "risk", "saving", "label", "reason"]
    names = {
        "rank": "排名",
        "vehicle_id": "车辆编号",
        "risk": "紧急风险",
        "saving": "预计降幅",
        "label": "实际等级",
        "reason": "解释",
    }
    st.dataframe(
        display[[c for c in fields if c in display]].rename(columns=names),
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        "下载名单 CSV",
        display.drop(columns=["label", "urgent"])
        .to_csv(index=False)
        .encode("utf-8-sig"),
        f"{split}_maintenance.csv",
        "text/csv",
    )
    st.subheader("名额覆盖曲线")
    curve = pd.DataFrame(
        {
            "名额": range(len(ordered) + 1),
            "紧急覆盖率": [0] + (ordered.urgent.cumsum() / max(total, 1)).tolist(),
        }
    )
    fig = px.line(curve, x="名额", y="紧急覆盖率")
    fig.add_vline(x=len(selected), line_dash="dash", line_color="#e07a36")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(style(fig), width="stretch")

with tab2:
    st.subheader("分组质量")
    quality = df.copy()
    if "missing" in quality:
        missing = pd.to_numeric(quality["missing"], errors="coerce")
        quality["缺失分组"] = (
            pd.cut(
                missing,
                bins=[-0.000001, 0, 0.1, 0.3, 1],
                labels=["无缺失", "≤10%", "≤30%", ">30%"],
            )
            .astype("object")
            .fillna("未知")
        )
    if "n_obs" in quality:
        quality["观测量分组"] = pd.cut(
            pd.to_numeric(quality.n_obs, errors="coerce"),
            bins=[-float("inf"), 10, 30, 60, float("inf")],
            labels=["≤10", "11–30", "31–60", ">60"],
        ).astype(str)
    groupcols = [c for c in ["缺失分组", "观测量分组"] if c in quality]
    if groupcols:
        group = st.selectbox("分组维度", groupcols)
        summary = (
            quality.groupby(group, observed=True)
            .agg(
                车辆数=("vehicle_id", "size"),
                实际紧急率=("urgent", "mean"),
                平均风险=("risk", "mean"),
            )
            .reset_index()
        )
        st.dataframe(summary, width="stretch", hide_index=True)
        st.plotly_chart(
            style(
                px.bar(summary, x=group, y=["实际紧急率", "平均风险"], barmode="group")
            ),
            width="stretch",
        )
    st.subheader("精确率与召回率")
    sorted_risk = rank(df, "紧急风险")
    tp = sorted_risk.urgent.astype(int).cumsum()
    pr = pd.DataFrame(
        {
            "召回率": tp / max(total, 1),
            "精确率": tp / pd.Series(range(1, len(tp) + 1), index=tp.index),
        }
    )
    st.plotly_chart(style(px.line(pr, x="召回率", y="精确率")), width="stretch")
    st.subheader("风险校准")
    cal = df.assign(
        bin=pd.cut(
            df.risk, bins=[-0.001, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.001]
        )
    )
    cal = (
        cal.groupby("bin", observed=True)
        .agg(
            预测风险=("risk", "mean"),
            实际紧急率=("urgent", "mean"),
            车辆数=("vehicle_id", "size"),
        )
        .reset_index()
    )
    fig = go.Figure(
        go.Scatter(
            x=cal["预测风险"],
            y=cal["实际紧急率"],
            mode="lines+markers",
            text=cal["车辆数"],
        )
    )
    fig.add_shape(
        type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dash", "color": "gray"}
    )
    fig.update_layout(xaxis_title="预测风险", yaxis_title="实际紧急率")
    st.plotly_chart(style(fig), width="stretch")

with tab3:
    risk_order = df.sort_values(
        ["risk", "vehicle_id"], ascending=[False, True]
    ).vehicle_id.tolist()
    saving_order = df.sort_values(
        ["saving", "vehicle_id"], ascending=[False, True]
    ).vehicle_id.tolist()
    risk_rank = {v: i + 1 for i, v in enumerate(risk_order)}
    saving_rank = {v: i + 1 for i, v in enumerate(saving_order)}
    vehicle = st.selectbox(
        "选择车辆",
        risk_order if method == "紧急风险" else saving_order,
        format_func=lambda v: f"{v} · 风险第 {risk_rank[v]} · 降幅第 {saving_rank[v]}",
    )
    row = df[df.vehicle_id == vehicle].iloc[0]
    st.caption(f"风险排名第 {risk_rank[vehicle]} · 降幅排名第 {saving_rank[vehicle]}")
    a, b, c = st.columns(3)
    a.metric("紧急风险", f"{row.risk:.1%}")
    b.metric("预计降幅", f"{row.saving:.1f}")
    c.metric("实际等级", str(row.label))
    st.write("TreeSHAP 贡献", row.get("reason", "暂无"))
    st.caption(
        "展示校准前第 4 类原始分数的前三项贡献。正值提高该类分数，负值降低该类分数。贡献不具有因果含义。"
    )
    probs = pd.DataFrame(
        {"等级": ["0", "1", "2", "3", "4"], "概率": [row[f"p{i}"] for i in range(5)]}
    )
    st.plotly_chart(style(px.bar(probs, x="等级", y="概率")), width="stretch")
    st.dataframe(pd.DataFrame([row]), width="stretch", hide_index=True)
    op = ROOT / "data" / f"{split}_operational_readouts.parquet"
    if op.exists():
        try:
            history = read_operational(split, str(vehicle), op.stat().st_mtime_ns)
            sensors = [
                c
                for c in history.select_dtypes(include="number").columns
                if c not in ["vehicle_id", "time_step"]
            ]
            if not history.empty and sensors:
                sensor = st.selectbox("运行指标", sensors)
                st.plotly_chart(
                    style(px.line(history, x="time_step", y=sensor)), width="stretch"
                )
            if not history.empty:
                st.dataframe(history, width="stretch", hide_index=True)
        except (duckdb.Error, OSError, ValueError) as exc:
            st.warning(f"读取运行趋势失败：{exc}")
    else:
        st.caption(
            "当前使用发布版数据，未包含原始读数。完成本地全量复现后可查看单车运行趋势。"
        )
