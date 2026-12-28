"""V3 多日检修排程浏览器。"""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

METHOD_LABELS = {
    "milp": "MILP 优化",
    "greedy": "预期降幅优先",
    "density": "单位工时优先",
}
METHOD_ORDER = ["milp", "greedy", "density"]
COLORS = {"milp": "#087f8c", "greedy": "#e07a36", "density": "#526db3"}


@st.cache_data(show_spinner=False)
def _load_dispatch_files(summary_path, schedules_path, summary_mtime, schedules_mtime):
    summary = pd.read_csv(summary_path)
    schedules = pd.read_csv(schedules_path)
    numeric_summary = [
        "scheduled",
        "hours",
        "spend",
        "budget",
        "bays",
        "staff",
        "stock_a",
        "stock_b",
        "used_a",
        "used_b",
        "objective",
        "hits",
        "realized",
        "cost",
        "gap",
    ]
    numeric_schedule = [
        "day",
        "skill",
        "bay",
        "start",
        "end",
        "hours",
        "spend",
        "part_a",
        "part_b",
        "risk",
        "gain",
        "discounted_gain",
    ]
    for column in numeric_summary:
        if column in summary:
            summary[column] = pd.to_numeric(summary[column], errors="coerce")
    for column in numeric_schedule:
        if column in schedules:
            schedules[column] = pd.to_numeric(schedules[column], errors="coerce")
    return summary, schedules


def _format_value(value, suffix=""):
    if pd.isna(value):
        return "—"
    return f"{value:,.1f}{suffix}"


def render_dispatch(root, split):
    """展示 V3 模拟排程、策略对照和逐日工位甘特图。"""
    folder = Path(root) / "results" / "v3" / str(split)
    summary_path = folder / "summary.csv"
    schedules_path = folder / "schedules.csv"
    st.subheader("V3 多日检修排程")
    st.caption(
        "以下为模拟资源下的排程结果，不代表真实排班，也不受侧栏 V1 成本或名额设置影响。"
    )
    if not summary_path.exists() or not schedules_path.exists():
        st.info(
            f"当前数据集尚无完整 V3 文件：results/v3/{split}/summary.csv 与 schedules.csv"
        )
        return

    summary, schedules = _load_dispatch_files(
        str(summary_path),
        str(schedules_path),
        summary_path.stat().st_mtime_ns,
        schedules_path.stat().st_mtime_ns,
    )
    if summary.empty:
        st.warning("V3 汇总文件为空。")
        return

    scenarios = summary[["scenario", "scenario_zh"]].drop_duplicates()
    scenario_ids = scenarios["scenario"].astype(str).tolist()
    preferred = "base" if "base" in scenario_ids else scenario_ids[0]
    scenario = st.selectbox(
        "模拟情景",
        scenario_ids,
        index=scenario_ids.index(preferred),
        format_func=lambda key: str(
            scenarios.loc[scenarios.scenario.astype(str) == key, "scenario_zh"].iloc[0]
        ),
        key=f"dispatch_scenario_{split}",
    )
    scenario_summary = summary[summary.scenario.astype(str) == scenario].copy()
    scenario_schedules = schedules[schedules.scenario.astype(str) == scenario].copy()
    available_methods = [
        method for method in METHOD_ORDER if method in set(scenario_summary.method)
    ]
    if not available_methods:
        available_methods = scenario_summary.method.astype(str).tolist()
    preferred_method = "milp" if "milp" in available_methods else available_methods[0]
    method = st.selectbox(
        "查看策略",
        available_methods,
        index=available_methods.index(preferred_method),
        format_func=lambda key: METHOD_LABELS.get(key, key),
        key=f"dispatch_method_{split}_{scenario}",
    )

    compare = (
        scenario_summary.set_index("method").reindex(available_methods).reset_index()
    )
    st.markdown("**三种策略对比**")
    comparison = compare[
        [
            "method",
            "scheduled",
            "hours",
            "spend",
            "objective",
            "realized",
            "hits",
            "gap",
        ]
    ].copy()
    comparison["method"] = comparison.method.map(
        lambda key: METHOD_LABELS.get(key, key)
    )
    comparison = comparison.rename(
        columns={
            "method": "策略",
            "scheduled": "排程工单",
            "hours": "工时",
            "spend": "预算占用",
            "objective": "预计折现降幅",
            "realized": "回测折现降幅",
            "hits": "紧急命中",
            "gap": "求解差距",
        }
    )
    st.dataframe(comparison, width="stretch", hide_index=True)

    chosen = scenario_summary[scenario_summary.method == method]
    if chosen.empty:
        st.warning("所选策略没有汇总数据。")
        return
    row = chosen.iloc[0]
    metrics = st.columns(4)
    metrics[0].metric("预计折现代价降幅", _format_value(row.get("objective")))
    metrics[1].metric("回测折现代价降幅", _format_value(row.get("realized")))
    metrics[2].metric(
        "紧急命中",
        f"{int(row.hits) if pd.notna(row.hits) else 0} / {int(row.scheduled) if pd.notna(row.scheduled) else 0}",
    )
    metrics[3].metric("总排程工时", _format_value(row.get("hours"), " 小时"))

    selected_jobs = scenario_schedules[scenario_schedules.method == method].copy()
    st.markdown("**模拟资源使用**")
    st.caption(
        "降幅按相对代价单位计算。预算、工时和备件来自情景设置，技师工时按出勤计算。"
    )
    resources = pd.DataFrame(
        {
            "资源": ["预算", "工位工时", "技师出勤工时", "零件 A", "零件 B"],
            "已用": [
                row.get("spend"),
                row.get("hours"),
                row.get("hours"),
                row.get("used_a"),
                row.get("used_b"),
            ],
            "容量": [
                row.get("budget"),
                row.bay_hours,
                row.roster_hours,
                row.get("stock_a"),
                row.get("stock_b"),
            ],
        }
    )
    resources["利用率"] = resources.apply(
        lambda item: (
            item["已用"] / item["容量"]
            if pd.notna(item["容量"]) and item["容量"]
            else 0
        ),
        axis=1,
    )
    resources["利用率"] = resources["利用率"].clip(lower=0, upper=1)
    fig_resource = go.Figure(
        go.Bar(
            x=resources["利用率"],
            y=resources["资源"],
            orientation="h",
            marker_color="#087f8c",
            text=resources.apply(
                lambda item: (
                    f"{item['已用']:,.1f} / {item['容量']:,.1f}"
                    if pd.notna(item["已用"]) and pd.notna(item["容量"])
                    else "—"
                ),
                axis=1,
            ),
            textposition="auto",
            hovertemplate="%{y}<br>占用 %{x:.0%}<extra></extra>",
        )
    )
    fig_resource.update_layout(
        template="plotly_white",
        height=240,
        xaxis={"range": [0, 1], "tickformat": ".0%", "title": "容量利用率"},
        yaxis={"autorange": "reversed"},
        margin={"l": 20, "r": 20, "t": 10, "b": 30},
    )
    st.plotly_chart(fig_resource, width="stretch", config={"displayModeBar": False})

    st.markdown("**逐日工位甘特图**")
    if selected_jobs.empty:
        st.info("所选策略没有排程工单。")
    else:
        days = sorted(selected_jobs.day.dropna().astype(int).unique().tolist())
        day = st.selectbox(
            "排程日",
            days,
            format_func=lambda number: f"第 {number} 天",
            key=f"dispatch_day_{split}_{scenario}_{method}",
        )
        day_jobs = selected_jobs[selected_jobs.day == day].copy()
        bays = sorted(day_jobs.bay.dropna().astype(int).unique().tolist())
        bay_options = ["全部工位"] + bays
        bay = st.selectbox(
            "工位",
            bay_options,
            format_func=lambda value: (
                value if isinstance(value, str) else f"工位 {value}"
            ),
            key=f"dispatch_bay_{split}_{scenario}_{method}_{day}",
        )
        if bay != "全部工位":
            day_jobs = day_jobs[day_jobs.bay == bay]
        day_jobs["工位显示"] = day_jobs.bay.map(
            lambda value: f"工位 {int(value)}" if pd.notna(value) else "未分配"
        )
        day_jobs["工单悬浮信息"] = day_jobs.apply(
            lambda item: (
                f"车辆 {item.vehicle_id}<br>工单 {item.job}<br>技师 {item.tech}（技能 {item.skill}）<br>预计收益 {item.discounted_gain:,.1f}"
            ),
            axis=1,
        )
        fig = go.Figure()
        for kind, color in {"A": "#087f8c", "B": "#d77d30", "C": "#526db3"}.items():
            jobs = day_jobs[day_jobs.job == kind]
            if jobs.empty:
                continue
            fig.add_trace(
                go.Bar(
                    y=jobs["工位显示"],
                    x=jobs.hours,
                    base=jobs.start,
                    orientation="h",
                    name=kind,
                    marker_color=color,
                    marker_line_color="white",
                    marker_line_width=2,
                    text=jobs.vehicle_id.astype(str) + " · " + jobs.tech,
                    textposition="inside",
                    customdata=jobs["工单悬浮信息"],
                    hovertemplate="%{customdata}<extra></extra>",
                )
            )
        fig.update_layout(barmode="overlay")
        begin = int(row.shift_start)
        finish = begin + int(row.shift_hours)
        fig.update_yaxes(autorange="reversed", title="工位")
        fig.update_xaxes(
            range=[begin - 0.1, finish + 0.1],
            tickmode="array",
            tickvals=list(range(begin, finish + 1)),
            ticktext=[f"{hour}:00" for hour in range(begin, finish + 1)],
            title="时刻",
        )
        fig.update_layout(
            template="plotly_white",
            height=max(300, 80 * max(1, len(bays))),
            margin={"l": 20, "r": 20, "t": 15, "b": 30},
            legend_title="工单类型",
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    export_columns = [
        "scenario",
        "method",
        "vehicle_id",
        "job",
        "day",
        "tech",
        "skill",
        "bay",
        "start",
        "end",
        "hours",
        "spend",
        "part_a",
        "part_b",
        "risk",
        "gain",
        "discounted_gain",
    ]
    export = selected_jobs[
        [column for column in export_columns if column in selected_jobs.columns]
    ].sort_values(["day", "start", "bay", "vehicle_id"], kind="stable")
    st.dataframe(
        export[
            ["day", "bay", "tech", "start", "end", "vehicle_id", "job", "spend", "risk"]
        ].rename(
            columns={
                "day": "日",
                "bay": "工位",
                "tech": "技师",
                "start": "开始时",
                "end": "结束时",
                "vehicle_id": "车辆",
                "job": "工单",
                "spend": "预算",
                "risk": "紧急风险",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        "下载所选情景与策略的全部工单（CSV）",
        export.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"v3_{split}_{scenario}_{method}_schedules.csv",
        mime="text/csv",
        key=f"dispatch_download_{split}_{scenario}_{method}",
    )
