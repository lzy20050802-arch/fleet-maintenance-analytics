"""Standalone, local-only manual planning interface."""

import hashlib
import json
import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.intake import archive, check_custom, schedule_bytes


def render_planner():
    st.subheader("自定义车间排程")
    st.caption(
        "用 28 辆示例车试排，或上传自己的五分类预测与工单。此页独立使用下方设置，不读取历史标签。"
    )
    demo = ROOT / "examples"
    a, b = st.columns(2)
    orders = (demo / "work_orders.csv").read_bytes()
    config = (demo / "workshop.json").read_bytes()
    with a:
        st.download_button("下载工单模板", orders, "work_orders.csv", "text/csv")
        upload = st.file_uploader("工单 CSV，留空使用示例", type=["csv"], key="csv_in")
        if upload is not None:
            orders = upload.getvalue()
    with b:
        st.download_button("下载车间模板", config, "workshop.json", "application/json")
        settings = st.file_uploader(
            "车间 JSON，留空使用三天示例", type=["json"], key="cfg_in"
        )
        if settings is not None:
            config = settings.getvalue()
    if upload is not None and settings is None:
        st.warning("当前套用的是示例资源和技能要求，请在正式评审前替换车间配置。")
    try:
        cfg = json.loads(config.decode("utf-8-sig"))
        check_custom(cfg)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        st.error(f"车间配置无效，请对照模板检查。{exc}")
        return
    cols = st.columns(5)
    suffix = hashlib.sha256(config).hexdigest()[:12]
    for col, (field, name, cap) in zip(
        cols,
        [
            ("budget", "总预算", 10**9),
            ("limit", "名额", 500),
            ("bays", "工位", 20),
            ("stock_a", "A 件", 10**9),
            ("stock_b", "B 件", 10**9),
        ],
    ):
        cfg[field] = col.number_input(
            name, 0, cap, cfg[field], step=1, key=f"plan_{field}_{suffix}"
        )
    st.caption(
        f"共 {cfg['days']} 天，每日 {cfg['shift_start']}:00 至 {cfg['shift_start'] + cfg['shift_hours']}:00，名册 {len(cfg['staff'])} 人。每日折现系数 {cfg['discount']:.2f}。"
    )
    with st.expander("核对工时、技师出勤与备件要求"):
        st.json({"staff": cfg["staff"], "jobs": cfg["jobs"]})
    encoded = json.dumps(cfg, ensure_ascii=False).encode("utf8")
    version = hashlib.sha256(orders + encoded).hexdigest()
    if st.button("生成检修排程", type="primary", key="make_plan"):
        try:
            with st.spinner("正在分配班次并检查资源约束"):
                result = schedule_bytes(orders, encoded)
            st.session_state["last_plan"] = (version, result)
        except (ValueError, RuntimeError, TypeError, OverflowError) as exc:
            st.error(f"未生成排程。{exc}")
            return
    if "last_plan" not in st.session_state:
        return
    stamp, result = st.session_state["last_plan"]
    if stamp != version:
        st.info("输入已更改，请重新生成排程。")
        return
    summary, plan, left, daily, files = result
    a, b, c, d = st.columns(4)
    a.metric("安排车辆", f"{len(plan)} / {summary['submitted']}")
    b.metric("待复核", len(left))
    c.metric("占用工时", summary["hours"])
    d.metric("预算支出", f"{summary['spend']:,}")
    st.download_button(
        "下载排程、未排原因、每日汇总和求解摘要",
        archive(files),
        "FleetCare-dispatch.zip",
        "application/zip",
    )
    st.caption(
        "模型只最大化折现后的预期代价降幅。预算使用独立单位。派工前请人工核对现场条件和资质。"
    )
    if not plan.empty:
        fig = go.Figure()
        for j, color in zip("ABC", ["#087f8c", "#d77d30", "#526db3"]):
            block = plan[plan.job == j]
            if block.empty:
                continue
            fig.add_trace(
                go.Bar(
                    name=j,
                    orientation="h",
                    y="第 "
                    + block.day.astype(str)
                    + " 天 · 工位 "
                    + block.bay.astype(str),
                    x=block.hours,
                    base=block.start,
                    marker_color=color,
                    marker_line_width=2,
                    marker_line_color="white",
                    text=block.vehicle_id.astype(str) + " · " + block.tech,
                    textposition="inside",
                    customdata=block[["start", "end", "vehicle_id", "tech"]]
                    .astype(str)
                    .values.tolist(),
                    hovertemplate="车辆 %{customdata[2]} · %{customdata[3]}<br>%{customdata[0]}:00 – %{customdata[1]}:00<extra></extra>",
                )
            )
        fig.update_layout(
            barmode="overlay",
            template="plotly_white",
            height=max(310, 54 * len(plan.groupby(["day", "bay"])) + 90),
            margin={"t": 20, "b": 30},
        )
        fig.update_yaxes(
            autorange="reversed",
            categoryorder="array",
            categoryarray=(
                "第 " + plan.day.astype(str) + " 天 · 工位 " + plan.bay.astype(str)
            )
            .unique()
            .tolist(),
        )
        fig.update_xaxes(
            range=[cfg["shift_start"], cfg["shift_start"] + cfg["shift_hours"]],
            dtick=1,
            ticksuffix=":00",
        )
        st.plotly_chart(fig, width="stretch")
    labels = {
        "vehicle_id": "车辆",
        "job": "工单",
        "risk": "紧急风险",
        "gain": "预计降幅",
        "reason": "未排原因",
        "day": "日",
        "tech": "技师",
        "skill": "技能",
        "bay": "工位",
        "start": "开始时",
        "end": "结束时",
        "hours": "工时",
        "spend": "支出",
        "part_a": "A 件",
        "part_b": "B 件",
        "discounted_gain": "折现降幅",
        "vehicles": "车辆数",
        "used_a": "A 件",
        "used_b": "B 件",
        "objective": "折现降幅",
    }
    for tab, frame in zip(
        st.tabs(["已排工单", "未排原因", "每日汇总"]), [plan, left, daily]
    ):
        tab.dataframe(frame.rename(columns=labels), width="stretch", hide_index=True)


if __name__ == "__main__":
    st.set_page_config(page_title="FleetCare | 车间排程", layout="wide")
    render_planner()
