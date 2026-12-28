"""第二阶段风险排序比较。"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def render_comparison(root, split, quota):
    """展示同一批车辆在相同名额下的排序结果。"""
    scores = pd.read_csv(root / "results" / "v2" / f"{split}_scores.csv")
    quota = max(0, min(int(quota), len(scores)))
    ranked = {
        name: scores.sort_values([name, "vehicle_id"], ascending=[False, True])
        for name in ("v1", "v2")
    }
    selected = {name: frame.head(quota) for name, frame in ranked.items()}
    ids = {name: set(frame.vehicle_id) for name, frame in selected.items()}
    hits = {name: int((frame.label >= 3).sum()) for name, frame in selected.items()}

    st.subheader("第二阶段风险排序比较")
    st.caption(
        "验证集参与校准与选型，测试集为复用回测。V2 按风险排序，只使用侧栏的名额与数据集设置。"
    )
    a, b, c = st.columns(3)
    a.metric("V1 紧急命中", hits["v1"])
    b.metric("V2 紧急命中", hits["v2"], hits["v2"] - hits["v1"])
    c.metric("名单重合", f"{len(ids['v1'] & ids['v2'])} / {quota}")

    added = selected["v2"][~selected["v2"].vehicle_id.isin(ids["v1"])].copy()
    st.markdown("**V2 增补车辆**")
    if added.empty:
        st.info("当前名额下没有增补车辆。")
    else:
        st.dataframe(
            added[["vehicle_id", "v1", "v2", "reason_v2"]].rename(
                columns={
                    "vehicle_id": "车辆编号",
                    "v1": "V1 风险",
                    "v2": "V2 风险",
                    "reason_v2": "V2 特征贡献",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    download = selected["v2"][["vehicle_id", "v2", "reason_v2"]].copy()
    download.insert(0, "rank", range(1, len(download) + 1))
    st.download_button(
        "下载 V2 风险名单",
        download.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{split}_v2_risk_list.csv",
        mime="text/csv",
    )
    st.caption("名单说明来自二分类模型原始分的 TreeSHAP 贡献，不能据此判断故障原因。")

    limit = min(200, len(scores))
    fig = go.Figure()
    for name, frame in ranked.items():
        fig.add_trace(
            go.Scatter(
                x=list(range(1, limit + 1)),
                y=(frame.head(limit).label >= 3).cumsum(),
                mode="lines",
                name=name.upper(),
            )
        )
    fig.update_layout(
        title="前 1 至 200 名累计紧急命中",
        xaxis_title="检修名额",
        yaxis_title="累计命中",
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
    )
    st.plotly_chart(fig, width="stretch")
