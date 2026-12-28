"""Offline interactive summary, with no runtime or network dependency."""

import json
from pathlib import Path

import pandas as pd

from .report import NAMES


def overview():
    d = pd.read_csv("results/test.csv")
    t = pd.read_csv("results/test_capacity.csv")
    data = {
        NAMES[k]: g[["k", "hits", "precision", "recall", "missed4", "cost"]]
        .round(6)
        .values.tolist()
        for k, g in t.groupby("method", sort=False)
    }
    html = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FleetCare · 检修评审</title>
<style>
*{box-sizing:border-box}body{background:#f3f5f4;color:#133435;font:16px/1.65 "Microsoft YaHei",sans-serif;margin:0}
main{margin:auto;max-width:1080px;padding:4vh 4vw}header{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #cbd9d5;padding-bottom:15px}
b{color:#067065}h1{font-size:clamp(24px,4vw,36px);letter-spacing:-1px;margin:24px 0 4px}small,p{color:#516b6a}p{margin:5px 0 16px}
section{background:#fff;border:1px solid #dae4e1;border-radius:16px;padding:22px;margin:16px 0}
.controls, .stats{display:flex;gap:20px;align-items:center;flex-wrap:wrap}input{accent-color:#007969;flex:1;min-width:130px}
.stats div{flex:1;min-width:130px}strong{display:block;font:600 32px/1.5 Arial;color:#07665b}
.row{display:grid;grid-template-columns:minmax(130px,1fr) 2fr 60px;gap:12px;align-items:center;padding:7px 0;font-size:14px}
.bar{background:#f1f5f4;height:16px;border-radius:4px;overflow:hidden}.bar div{height:100%;background:#88aaa6}.row:first-child .bar div{background:#087569}
.row span:last-child{text-align:right;font-variant-numeric:tabular-nums}h2{font-size:18px;margin:0 0 8px}a{color:#00675c}
</style><main><header><b>FleetCare　/　车队检修</b><small>独立测试集 · 离线回测</small></header>
<h1>有限的检修名额，能覆盖多少紧急车辆？</h1>
<p>共 #N# 辆车，#H# 辆在最近两个维修窗口。拖动滑块，对比每种策略在相同名额下的表现。</p>
<section><div class="controls"><label for="k">可用名额　<b id="quota"></b></label><input id="k" type="range" min="0" max="200" step="10" value="50"></div>
<p>按五分类紧急风险排序</p><div class="stats" id="stats"></div></section>
<section><h2>各策略命中的紧急车辆数</h2><div id="bars"></div><small>随机抽查显示期望值。预期降幅仅选择估计收益为正的车辆。</small></section>
<section><h2>再增加 20 个名额</h2><div id="delta"></div></section>
<p>紧急指距离记录的维修事件不足 12 个相对时间单位。相对代价并非货币金额。评审批次为模拟场景，各车辆没有共同日历日。</p>
<a href="../results/inspection_list.csv">下载默认 50 辆名单</a>　<a href="../results/test_capacity.csv">查看完整策略数据</a></main>
<script>
const data=#DATA#, risk=data['五分类紧急风险'], k=document.querySelector('#k');
function update(){let i=Number(k.value)/10,r=risk[i],j=Math.min(i+2,20),s=risk[j], pct=x=>(100*x).toFixed(1)+'%';
document.querySelector('#quota').textContent=r[0]+' 辆';
document.querySelector('#stats').innerHTML=['命中紧急车','紧急覆盖率','漏掉第 4 类','相对代价'].map((x,n)=>'<div>'+x+'<strong>'+[r[1],pct(r[3]),r[4],r[5].toLocaleString()][n]+'</strong></div>').join('');
let rows=Object.entries(data).map(([name,v])=>[name,v[i][1]]).sort((a,b)=>b[1]-a[1]);
document.querySelector('#bars').innerHTML=rows.map(([name,n])=>'<div class="row"><span>'+name+'</span><div class="bar"><div style="width:'+100*n/Math.max(1,rows[0][1])+'%"></div></div><span>'+Number(n.toFixed(2))+'</span></div>').join('');
document.querySelector('#delta').textContent=i>18?'请将名额调至 180 或以下进行比较。':'风险名单从 '+r[0]+' 辆扩到 '+s[0]+' 辆，额外命中 '+(s[1]-r[1])+' 辆紧急车，相对代价变化 '+(s[5]-r[5])+'。负值表示代价下降。';}
k.oninput=update;update();
</script></html>"""
    Path("reports/检修评审.html").write_text(
        html.replace("#N#", f"{len(d):,}")
        .replace("#H#", str((d.label >= 3).sum()))
        .replace("#DATA#", json.dumps(data, ensure_ascii=False, allow_nan=False)),
        encoding="utf8",
    )


if __name__ == "__main__":
    overview()
