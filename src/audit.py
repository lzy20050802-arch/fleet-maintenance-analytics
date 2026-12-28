"""Training follow-up and censoring. Does not use test labels."""

from pathlib import Path

import numpy as np
import pandas as pd


def survival():
    raw = Path("data/raw")
    d = pd.read_csv(raw / "train_tte.csv").merge(
        pd.read_csv(raw / "train_specifications.csv"), on="vehicle_id", validate="1:1"
    )
    rows = []
    for spec, g in [("All", d), *d.groupby("Spec_0")]:
        t = g.length_of_study_time_step
        events = g.in_study_repair.eq(1)
        counts = pd.crosstab(t, events).reindex(columns=[False, True], fill_value=0)
        at_risk = counts.sum(axis=1).iloc[::-1].cumsum().iloc[::-1]
        failures = counts[True]
        s = (1 - failures / at_risk).cumprod()
        var = (
            (failures / (at_risk * (at_risk - failures)).replace(0, np.nan))
            .fillna(0)
            .cumsum()
        )
        for horizon in (100, 250, 400):
            if (t >= horizon).sum() < 10 or t.min() > horizon:
                continue
            p = s.loc[:horizon].iloc[-1]
            se = p * np.sqrt(var.loc[:horizon].iloc[-1])
            rows.append(
                {
                    "spec": spec,
                    "total": len(g),
                    "horizon": horizon,
                    "at_risk": (t >= horizon).sum(),
                    "risk": 1 - p,
                    "low": max(0, 1 - p - 1.96 * se),
                    "high": min(1, 1 - p + 1.96 * se),
                }
            )
    f = pd.DataFrame(rows)
    f.to_csv("results/survival.csv", index=False)
    lines = [
        "# 训练车队的首次维修与随访",
        "",
        f"训练集共 {len(d):,} 辆车，观察期内记录首次维修 {d.in_study_repair.sum():,} 辆。其余车辆只知道截至随访结束尚未维修。",
        "",
        "用 Kaplan–Meier 方法估计截至各相对时点的累计首次维修概率。风险集指时点开始前尚在观察且未维修的车辆。区间采用 Greenwood 方差及正态近似。风险集不足 10 的时点省略。",
        "",
        "| 规格 0 | 总车数 | 相对时点 | 风险集 | 累计维修概率 | 95% 区间 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for v in f.itertuples():
        lines.append(
            f"| {v.spec} | {v.total:,} | {v.horizon} | {v.at_risk:,} | {v.risk:.2%} | {v.low:.2%} – {v.high:.2%} |"
        )
    lines += [
        "",
        "此分析假设组内删失与潜在事件时间相互独立。抽样、规格差异和使用条件均可能影响结论。累计维修概率与决策时点未来 12 单位的紧急率口径不同。",
    ]
    Path("reports/随访分析.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    survival()
