from pathlib import Path

import duckdb
import pandas as pd


def quality():
    audit = [
        "# 数据质量与训练截面",
        "",
        "| 分区 | 读数 | 车辆 | 重复键 | 无效键 | 读数缺失率 | 相邻时间差 P10 / P50 / P90 | 计数器回退行 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in ["train", "validation", "test"]:
        r = pd.read_csv(f"results/{s}_audit.csv").iloc[0]
        if s == "train":
            train = r
        audit.append(
            f"| {s} | {r.records:,.0f} | {r.vehicles:,.0f} | {r.duplicates:.0f} | {r.bad_key:.0f} | {r.overall_missing:.3%} | {r.gap_p10:.1f} / {r.gap_p50:.1f} / {r.gap_p90:.1f} | {r.reset_rows:.0f} |"
        )
    audit += [
        "",
        "重复键按车辆和相对时间定义。缺失率分母为读数行数乘以 105 个传感器字段。计数器回退只统计单列计数器相邻有效差分为负的行，直方图不参与。",
        "",
        f"训练中有 {train.excluded:,.0f} 条读数因事件已过或无维修随访不足 48 个单位被排除。每辆车最多随机选 6 个合格截面，共保留 {train.eligible_vehicles:,.0f} 辆、{train.cuts:,.0f} 个截面。已知维修车中 {train.boundary:,.0f} 条记录恰在 6、12、24 或 48 的窗口边界，改变区间闭合方向会改变这些训练候选标签。",
        "",
        "## 历史长度与低置信度复核",
        "",
        "| 分区 | 历史条数中位数 | 末次缺失超过 30% 或不足 3 次观测 |",
        "|---|---:|---:|",
    ]
    for s in ["train", "validation", "test"]:
        a = pd.read_parquet(f"data/{s}_features.parquet", columns=["n_obs", "missing"])
        audit.append(
            f"| {s} | {a.n_obs.median():.0f} | {((a.n_obs < 3) | (a.missing > 0.3)).sum():,} |"
        )
    audit += [
        "",
        "训练按截面计数，验证和测试按车辆计数。复核阈值是演示假设，低覆盖车辆仍参与评分。训练截断和实际评估截断的分布可能有偏差，折外校准不能保证跨车队的绝对风险可靠。",
        "",
        "## 验证集复核",
        "",
    ]
    frame = duckdb.sql(Path("sql/quality.sql").read_text(encoding="utf8")).df()
    assert frame.vehicles.tolist() == [4910, 16, 14, 30, 76]
    frame.to_csv("results/validation_by_class.csv", index=False)
    audit += [
        "| 等级 | 车辆 | 历史条数中位数 | 相对使用时间中位数 |",
        "|---|---:|---:|---:|",
    ]
    for r in frame.itertuples():
        audit.append(
            f"| {r.class_label} | {r.vehicles:,} | {r.median_readouts:.1f} | {r.median_relative_age:.1f} |"
        )
    Path("reports/数据质量.md").write_text("\n".join(audit), encoding="utf8")
