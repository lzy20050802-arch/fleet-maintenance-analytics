from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import bootstrap
from .policy import COST, select

NAMES = {
    "random": "随机抽查（期望）",
    "time_step": "使用时长",
    "interval": "仅采样信息",
    "logistic": "逻辑回归",
    "forest": "随机森林",
    "ablation": "移除直接采样与缺失特征",
    "binary": "二分类提升树",
    "risk": "五分类紧急风险",
    "cost": "预期降幅",
}


def report(d, t):
    out = Path("reports")
    f = t[t.k == 50].set_index("method")
    r = f.loc["risk"]
    base = f.loc["time_step"]
    alt = f.loc["cost"]
    n = (d.label >= 3).sum()
    h70 = t.query("method=='risk' and k==70").iloc[0]
    ci = bootstrap(d, "risk")
    np.savetxt(
        "results/bootstrap.csv", ci, delimiter=",", header="low,high", comments=""
    )
    ranked = select(d, "risk", len(d))
    chosen = ranked.head(50)
    chosen.drop(columns=["label"]).to_csv(
        "results/inspection_list.csv", encoding="utf-8-sig", index=False
    )
    cost0 = COST[d.label, 0].sum()
    five = pd.read_csv("results/test_errors.csv", index_col=0).values.sum()
    valid = (
        pd.read_csv("results/validation_capacity.csv")
        .query("k==50")
        .set_index("method")
    )
    scenarios = pd.read_csv("results/sensitivity.csv").set_index("false_cost")
    lines = [
        "# FleetCare｜检修评审简报",
        "",
        f"测试批次有 {len(d):,} 辆车，{n} 辆处在最近两个维修窗口。按五分类紧急风险选 50 辆，命中 **{r.hits:.0f} 辆**，名单精确率 {r.precision:.1%}，覆盖率 {r.recall:.1%}。增加到 70 个名额，额外命中 **{h70.hits - r.hits:.0f} 辆**。",
        "",
        f"相同名额下，与使用时长排序相比，风险排序多命中 {r.hits - base.hits:.0f} 辆，配对重抽样 95% 区间 [{ci[0, 0]:.0f}, {ci[0, 1]:.0f}]。相对代价减少 {base.cost - r.cost:,.0f}，区间 [{ci[1, 0]:,.0f}, {ci[1, 1]:,.0f}]。",
        "建议先在人工复核下试用风险名单，同步记录未入选车辆的后续维修。"
        if ci[0, 0] > 0
        else "命中优势证据不足，建议先做影子评估。",
        "",
        "## 相同 50 个名额下的回测",
        "",
        "| 策略 | 命中 | 非紧急入选 | 漏掉第 4 类 | 相对代价 | 平均精确率 AP |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, v in f.iterrows():
        lines.append(
            f"| {NAMES[key]} | {v.hits:.2f} | {v.false_alerts:.2f} | {v.missed4:.2f} | {v.cost:,.1f} | {v.AP:.3f} |"
        )
    lines += [
        "",
        "## 预算和风险",
        "",
        f"验证集上，风险排序命中 {valid.loc['risk', 'hits']:.0f} 辆，代价排序命中 {valid.loc['cost', 'hits']:.0f} 辆。测试集对应为 {r.hits:.0f} 和 {alt.hits:.0f} 辆，两者次序反转。保留预先指定的风险排序为主方案，代价排序供对照。仅凭一批测试车辆无法确定哪种策略长期更优。",
        "",
        f"当误检相对代价由 10 提至 50，按预期降幅重新选车，相比全部观察仍减少 {scenarios.loc[50, 'realized_gain']:,.0f} 单位代价。提高至 100 时反而多支出 {-scenarios.loc[100, 'realized_gain']:,.0f} 单位。建议试点前先核算误检工时和备件支出。",
        "",
        f"不检查的相对代价为 {cost0:,}。按预期降幅选车的实际代价为 {alt.cost:,.0f}，与风险排序名单重合 {len(set(chosen.vehicle_id) & set(select(d, 'cost', 50).vehicle_id))} 辆。五分类不限容量、按最小期望代价预测时，代价为 {five:,}。后者允许五种动作，不能与二选一直接比较。",
        "",
        f"从第 51 到 70 名，回测代价减少 {r.cost - h70.cost:,.0f}。只有在同一代价尺度下，额外工位总开销低于这一差额时，扩容才显示净收益。需收集工时、停机、备件和实际避免的损失后再做投资决定。",
        "",
        f"二分类提升树 AP 为 {f.loc['binary'].AP:.3f}，去除直接采样和缺失特征后为 {f.loc['ablation'].AP:.3f}，单用采样信息为 {f.loc['interval'].AP:.3f}。变化率和累计量仍可能间接反映采样过程。",
        "",
        "## 两例复核",
        "",
    ]
    for name, part in [
        ("排在前 50 的非紧急车", chosen[chosen.label < 3]),
        ("未入选的第 4 类车", ranked.iloc[50:].query("label==4")),
    ]:
        if len(part):
            v = part.iloc[0]
            lines.append(
                f"- {name} {int(v.vehicle_id)}，风险 {v.risk:.2%}，实际等级 {int(v.label)}，历史 {int(v.n_obs)} 条，末次缺失率 {v.missing:.1%}。第 4 类校准前贡献为 {v.reason}。"
            )
    lines += [
        "",
        "这些贡献解释模型原始分数，无法据此判断物理故障原因。复核时应查看原始传感器趋势及维修工单。",
        "",
        "## 解释边界",
        "",
        "按车配对抽样 1,000 次，每次重新排序并重新分配 50 个名额。区间仅反映测试批次抽样变动。随机基线为解析期望，AP 列用紧急率表示随机参考。时间为相对单位，各车辆没有共同调度日。标签来自维修记录，代价为情景相对值，实际收益尚未通过现场试验验证。",
    ]
    (out / "检修决策简报.md").write_text("\n".join(lines), encoding="utf8")
    print(lines[2], flush=True)
