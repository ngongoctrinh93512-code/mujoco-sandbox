"""Build a portable evidence page, no network calls or externally supplied scripts."""
from pathlib import Path
import json,os,hashlib
import pandas as pd
import numpy as np
os.chdir(Path(__file__).resolve().parent)
load=lambda p:json.loads(Path(p).read_text())
g=load('physics.json');m=load('telemetry/metrics.json');t=load('telemetry/sensitivity.json')['primary_no_meter']
cc=load('sim/checks.json');f=load('field_web/protocol_test.json')
assert g['status']=='PRE-FIELD_READY' and not f['preview']
sh=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sh('dem/response.npz') in Path('field_web/sim.js').read_text() and sh('dem/response.npz')==load('sim/replayed/inputs.json')['DEM_sha256']
read=pd.read_csv
w=read('sim/full_check.csv').filter(regex='^(fertilizer|kg_mu|rpm|height)$|_full$').rename(columns=lambda x:x.removesuffix('_full'));c=read('dem/convergence.csv');s=read('dem/sensitivity.csv');a=read('dem/auger_disc.csv')
d=read('sim/results.csv');r=read('sim/replayed/summary.csv');z=read('dem/contacts.csv')
ma={'urea':'尿素','compound':'复合肥'}
def table(x,labels):
 x=x.copy()
 for k in x:
  if x[k].dtype.kind=='f':x[k]=x[k].apply(lambda y:f'{y:.2f}')
 x.columns=labels.split()
 return '<div class="table">'+x.to_html(index=False,border=0)+'</div>'
def plot(x,y,lab,unit):
 v=x[y];lo=np.floor(v.min()*2)/2-.5;hi=np.ceil(v.max()*2)/2+.5
 yy=lambda val:193-145*(val-lo)/(hi-lo)
 items=['<svg viewBox="0 0 400 230" role="img" aria-label="'+lab+'"><text x="12" y="19" font-weight="bold">'+lab+' · '+unit+'</text>']
 for val in np.linspace(lo,hi,4):
  Y=yy(val);items.append(f'<path d="M52 {Y}H378" stroke="#dfebe7"/><text x="10" y="{Y+4}">{val:.1f}</text>')
 for i,num in enumerate(g['rpm']):
  items.append(f'<text x="{64+i*99}" y="218" text-anchor="middle">{num}</text>')
 for dose,col in [(20,'#008474'),(40,'#ca5721')]:
  pts=[(64+i*99,yy(v)) for i,v in enumerate(x[x.kg_mu==dose].sort_values("rpm")[y])]
  items.append('<polyline points="'+' '.join('%s,%s'%p for p in pts)+'" fill="none" stroke="'+col+'" stroke-width="3"/>')
  for u,b in pts:items.append(f'<circle cx="{u}" cy="{b}" r="4" fill="{col}"/>')
 return ''.join(items)+'</svg>'
h="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>建瓯 · T100S 结构与复算</title><style>
*{box-sizing:border-box}body{background:#f2f4ef;color:#193e38;font:16px/1.65 system-ui,"PingFang SC",sans-serif;margin:0 auto;padding:24px 4% 65px;max-width:1150px}a{color:#05645e;text-underline-offset:4px}header{border-top:4px solid #1d6054;padding:13px 0}nav{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}small,footer{color:#516960}strong{color:#08665a}b{color:#a3481d}h1{font-size:clamp(26px,4vw,42px);line-height:1.22;margin:18px 0 10px;letter-spacing:-.02em}h2{font-size:21px;line-height:1.35;margin:0 0 12px}h3{font-size:17px}p{margin:9px 0}article{background:white;border:1px solid #d9e1dd;border-radius:15px;padding:clamp(15px,2.3vw,26px);margin-bottom:15px}section{display:grid;grid-template-columns:1fr 1fr;gap:18px;align-items:center}.table{overflow:auto}table{width:100%;font-size:14px;border-spacing:0;white-space:nowrap;font-variant-numeric:tabular-nums}th,td{text-align:right;border-bottom:1px solid #e6ebe8;padding:7px 9px}th{background:#edf4ef}th:first-child,td:first-child{text-align:left}svg{width:100%;display:block;font:13px system-ui;fill:#334f48}summary{cursor:pointer;color:#006b63;font-weight:600;margin:13px 0}.action{background:#08594d;color:white;border-radius:9px;padding:8px 16px;text-decoration:none}aside{background:#f8eddc;padding:13px;border-radius:10px} @media(max-width:690px){section{grid-template-columns:1fr}body{padding-top:12px}nav{font-size:14px}}
</style><header><nav><strong>建瓯  /  T100S  /  V6</strong><a href="bench.html">边行速度与行距试算</a><a class=action href="field_web/index.html">打开离线驾驶舱 ↗</a></nav><h1>肥料怎么落到甩盘上？</h1><aside><b>PRE-FIELD_READY　等待实机验证</b>　按 DS125L 预演。现场箱型、内孔、偏心和肥料筛分尚未确认。所有落点均为模型估计。</aside></header>
<article><section><div><h2>横着推，向下落，再由甩盘加速</h2><p>标准组件的图示支持一根横向绞龙、一套下料壳体和一只下置甩盘。内部可能分流，单凭外壳无法数清最后的孔。</p><p>本轮假设近轴单路落料。另测前后偏 12 毫米与双股分流，查看结论对结构有多敏感。双绞龙 DS100L 需要另行核实。</p></div>
<svg viewBox="0 0 440 224" role="img" aria-label="绞龙末端向下落料至甩盘的示意图，非实测尺寸">
<defs><marker id="arr" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3 0 6Z" fill="#c95721"/></marker></defs>
<path d="M22 38H365V137H270V99H22Z" fill="#eaf1ed" stroke="#47746d" stroke-width="2"/><path d="M30 70H286" stroke="#21695d" stroke-width="9"/>
<path d="M47 96Q15 40 52 43T95 96Q63 40 100 43T143 96Q111 40 148 43T191 96Q159 40 196 43T239 96Q207 40 244 43T287 96" stroke="#1e8c7b" stroke-width="4" fill="none"/>
<path d="M105 24H248 M282 74Q300 74 300 101V148 M350 101V148" stroke="#c95721" stroke-width="2.5" stroke-dasharray="5 3" fill="none" marker-end="url(#arr)"/>
<path d="M323 96V184" stroke="#46675e" stroke-width="13"/><ellipse cx="323" cy="169" rx="106" ry="14" fill="#bdd7ca" stroke="#134f42" stroke-width="2"/><path d="M225 161L303 167 M341 167L413 160" stroke="#164e45" stroke-width="8"/>
<text x="24" y="27">水平绞龙</text><text x="266" y="24">末端下料壳体</text><text x="96" y="130">假定近轴落料</text><path d="M192 125H292" stroke="#ac572c" stroke-dasharray="3 3"/><text x="280" y="205">下置甩盘</text><text x="22" y="201">位置示意 · 未按比例</text></svg></section>
<p>原厂资料　<a href="https://dl.djicdn.com/downloads/t100s_t70s_t55/20251118/DS125L_DS80L_Spreading_System_Product_Information_v1.0_multi.pdf#page=2">说明书图 B</a>　<a href="https://www-cdn.djiits.com/dps/ff34937e804235f3d6b57587061b109a@origin.jpg?w=2400&amp;h=1200">组件外观</a>　<a href="https://cdn.djivideos.com/watch/90cad491-99e3-4964-b4dd-a5e07612c79e?autoplay=false">系列教学 00:28 剖视 · 01:55 拆盘 · 05:10 清洗</a>　<a href="https://cdn.djivideos.com/watch/7d9a2b56-555a-4692-84f5-089b3023da44?autoplay=false">双绞龙安装实拍</a></p><small>外部链接需要联网。剖视为动画，不能据此确定本机偏心距或开关闸时间。</small></article>"""
sig=load("material/signature.json")
h+='<article><h2>一架次能猜出肥种吗？</h2><p>先用当地经验给出候选。机载称重和流量都没有把两档物料清楚分开。下表按名义面积折算，缺少袋签和农事记录。</p>'
xx=[]
for key,y in sig['prior'].items():
 xx.append(['追肥 · 尿素优先' if key=='20' else '底肥 · 复合肥优先',key,y['n'],y['kw'][1],y['km'][1],y['rpm'][1],y['cluster_B']])
h+=table(pd.DataFrame(xx),'经验候选 亩量档 架次 称重系数 流量系数 盘速中位 高供料组')
h+='<p>两个系数均按单位绞龙读数积分归一化。供料高低组都混有两个剂量档。另 582 架保留未知。盘速差异可能来自飞手习惯。现有字段不能认定粒径、堆积密度、石灰或种子。</p><a href="material/candidates.csv">逐架候选表</a>　<a href="material/lot_template.csv">现场物料标签模板</a>　<a href="material/README_说明.md">判别方法</a></article>'
h+='<article><h2>同一盘速，供料量翻倍会怎样？</h2><p><strong>● 20 公斤/亩</strong>　<b>● 40 公斤/亩</b>　飞高 3.5 米，速度 6 米/秒，以 5 米行距换算为 0.90 与 1.80 公斤/秒。横轴是甩盘转速（rpm）。</p>'
for k,label in ma.items():
 x=w[(w.fertilizer==k)&(w.height==3.5)]
 h+='<h3>'+label+'</h3><section>'+plot(x,'width_m','横向 90% 质量宽度','米')+plot(x,'right_pct','落在机身右侧的质量','%')+'</section>'
 y=x[['kg_mu','rpm','width_m','right_pct','centroid_m','cv30_spacing_m']].sort_values(['rpm','kg_mu'])
 h+='<details><summary>'+label+'逐档查看</summary>'+table(y,'公斤/亩 盘速 W90米 右侧% 质心米 CV30行距米')+'</details>'
h+='<small>右为正。W90 是横向 5% 到 95% 质量分位差，不能直接当作行距。CV30 另按多趟重叠计算。图表用全体离盘颗粒。离线实时页面用每格 1024 个质量样本，48 组 W90 中位绝对差 0.175 米，最大 1.70 米。CV30 间距最大差 6.25 米，不能据此定航距。</small></article>'
h+='<article><h2>出口偏一点，落肥会偏多少？</h2><p>盘速 900 rpm。采用全量离盘粒子，双股是假设的对称分流。正负是相对机头的前后偏移。</p>'
x=s[s.variant.isin(['full','eccP','eccM','twin'])][['material','Q','variant','horizontal_ms','width_m','right_pct','centroid_m']].copy()
x.material=x.material.map(ma);x.variant=x.variant.map(dict(full='近轴',eccP='前偏 12 mm',eccM='后偏 12 mm',twin='对称双股'))
h+=table(x,'肥料 kg/s 入口 水平速度m/s W90米 右侧% 质心米')
y=a[a.rpm==900][['material','screw_basis_rpm','Q','speed_ms','width_m','right_pct']].copy();y.material=y.material.map(ma)
h+='<details><summary>直接使用绞龙末段流量的独立试算</summary>部分填充，仅取单螺距 0.2 秒出料，未模拟持续补料，不能当作真机绞龙标定。'+table(y,'肥料 绞龙rpm kg/s 速度m/s W90米 右侧%')+'</details></article>'
h+='<article><h2>避埂时，同时检查漏施和过施</h2><p>按历史作业带与遥感埂路划分的 15 个样区中，3 个用于训练、12 个留出。下表为留出样区的情景均值。田外包括田埂和更远区域。作业带用历史航距缓冲，仅作模拟参照，缺少测绘田界。漏施按低于目标 50% 的田内面积计算，过施按高于 150% 计算。</p>'
x=d[d.train==0].groupby('policy')[['waste_pct','bund_pct','under50_pct','over150_pct','mean_ratio','cmd_s']].mean().reset_index();x.policy=x.policy.map(dict(base='基线',feedforward='前馈',ppo='PPO'))
h+=table(x,'策略 田外% 其中田埂% 漏施% 过施% 平均目标比 出料指令秒')
h+=f'<p>策略最差一组过施 {cc["max_policy_over150_pct"]:.2f}%，最低 {cc["min_rpm"]:.0f} rpm。出料时间只表示开闸时长，不计转场、换电、补肥。用全量粒子另核 360 个决策，最高过施 2.03%。策略比较未在真田验证。</p>'
y=r[r.fertilizer_assumed=='urea'][['trace','h_median_m','source_kg','supported_pct','unsupported_shape_proxy_kg']].copy()
h+='<details><summary>4 条真实 10 Hz 轨迹的计算适用范围</summary>'+table(y,'轨迹 高度米 机载积分kg 域内质量% 域外近似kg')+'仅依据记录的作业高度筛选。缺地块归属证明及实测边界，不能据此宣称某位机主浪费多少。</details></article>'
h+='<article><h2>哪些已经核验，哪些还要实测？</h2>'
u=m['mass'];e=m['energy'];b=cc['height_checks']
h+=f"""<p><strong>遥测</strong>　{m['snapshot']['pairs']} 对双轨中有 {m['snapshot']['T100S']} 架 T100S，{u['all']['n']} 架可核对首尾称重差。按账号×日期分五折，含机载流量的回算误差中位数 {u['all']['medae_kg']:.2f} kg，低空 {u['low_le5']['medae_kg']:.2f} kg。去掉流量后分别为 {t['all']:.2f} 和 {t['low']:.2f} kg，超过目标。电压条件回算 RMSE {e['voltage_rmse_V']:.3f} V，R² {e['voltage_r2']:.4f}。没有盆重真值。</p>
<p><strong>接触与弹道</strong>　{len(z)} 组，最大质量账差 {z.err_kg.max():.2e} kg，最大残留占比 {100*(z.resid_kg/z.input_kg).max():.1f}%。16 组升高对照有 {b['width_m_saturating']} 组 W90 增速递减，{b['blur_m_monotone']} 组边缘单调拉宽。</p>"""
y=c[c.base=='band'].groupby('check')[['speed_ms_pct','width_m_pct','meet5']].agg(dict(speed_ms_pct='max',width_m_pct='max',meet5='sum')).reset_index()
y.check=y.check.map({'coarse':'5 mm → 2.5–3.5 mm','bandhalf':'时间步减半'})
h+=table(y,'数值对照 最大速度变化% 最大W90变化% 达标组数/8')
h+=f"""<p>5 毫米粗球和细粒各用自身气阻。出盘速度与幅宽分开判读。细谱、摩擦、碰撞及风场均待标定。</p>
<aside>现场先确认箱型与出口，试排称重，记录肥料、盆口有效面积、秤读数、原速同步视频和机头方向。前四趟拟合后单独保存封存摘要，最后两趟留盲。合成流程用时见 field_web/protocol_test.json，不代表实测已通过。</aside></article>
<footer><a href="field_web/README_说明.md">现场步骤</a>　<a href="dem/README_说明.md">结构与假设</a>　<a href="dem/surface.csv">离盘表</a>　<a href="sim/width.csv">高度对照</a>　<a href="audit/V6_REDTEAM_AUDIT.json">独立验收</a></footer></html>"""
Path('T100S_V6.html').write_text(h)
print('offline report',len(h))
