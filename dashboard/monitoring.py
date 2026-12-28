"""Batch diagnostics for the included reference run."""

import json

import pandas as pd
import streamlit as st


def render_monitor(root):
    st.subheader("模型监测 · V1 固定批次")
    st.caption(
        "这里始终以验证集为参考、测试集为对照。侧栏选择不改变这两个批次。监测结果不触发自动训练。"
    )
    data = json.loads((root / "results/monitor.json").read_text(encoding="utf8"))
    p = data["replay"]["performance"]
    cols = st.columns(4)
    for col, title, value in zip(
        cols,
        ["紧急车预测总量", "实际紧急车", "平均精确率 AP", "Brier 分数"],
        [f"{p['predicted']:.1f}", p["urgent"], f"{p['ap']:.4f}", f"{p['brier']:.5f}"],
    ):
        col.metric(title, value)
    df = pd.DataFrame(data["replay"]["metrics"])
    df["field"] = df.field.map(
        {
            "risk": "紧急概率",
            "time_step": "相对时间",
            "n_obs": "读数条数",
            "missing": "末次缺失率",
        }
    )
    df["flag"] = df.flag.map(
        {"review": "复核", "ok": "未触发", "small_batch": "样本不足"}
    )
    st.dataframe(
        df.rename(
            columns={
                "field": "监控变量",
                "reference_mean": "参考均值",
                "current_mean": "当前均值",
                "psi": "群体稳定性指标 PSI",
                "flag": "分布预警",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "每个变量以 PSI ≥ 0.2 为演示预警线，少于 200 辆仅作描述。分布稳定不保证概率校准准确。"
    )
    st.write(
        f"本批次预测总量与实际相差 {p['predicted'] - p['urgent']:+.1f} 辆。需结合完整随访标签检查偏差。"
    )
    st.code("POST /v1/monitor", language=None)
    st.caption(
        "外部批次可通过本地 API 上报。无标签时只计算分布，有完整标签时同时计算预测表现。"
    )
