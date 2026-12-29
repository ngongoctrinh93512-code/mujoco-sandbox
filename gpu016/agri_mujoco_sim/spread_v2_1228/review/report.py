from pathlib import Path
import pandas as pd, numpy as np,json
out=Path('out')
a=pd.read_csv(out/'aircraft.csv',dtype={'device':str})
assert len(a)==135 and a.flights.sum()==74314 and a.decisions.sum()==12794259
z=pd.read_parquet(out/'channels.parquet').dropna(subset=['device'])
assert z.groupby('device').drone_type.nunique().max()==1
b=z.groupby('device').agg(model=('drone_type','first'),auger=('auger','median'),rpm=('disc','median'),radar=('radar','median'),remain=('load','median'),spacing=('setting','median'))
b['remain']/=1000
x=pd.read_parquet(out/'pass_pairs.parquet').groupby(['device','fid']).measured.median().groupby(level=0).median().rename('measured')
d=a.join(b,on='device').join(x,on='device')
d['gain']=(d.external_road_loss-d.external_ridge40_loss)*1000
d['late']=(d.future_road_loss-d.future_ridge40_loss)*1000
d['code']=d.device.str.upper().str[:6]
assert d.code.is_unique
d=d[['code','model','days','flights','decisions','gain','late','auger','rpm','radar','remain','spacing','measured','ridge_sum']].sort_values('flights',ascending=False)
d.to_csv(out/'lookup.csv',index=False)
mi=json.load(open(out/'micro.json'))['later_days']['manual1']
micro=''
for key,title in zip(['open','close','turn','brake','dv'],['开启','关闭','转向 ≥45°','减速 ≥1.5 m/s','速度变化 MAE，m/s']):
 r=mi[key]
 micro+='<tr><td>'+title+'</td><td>'+str(r['sorties'])+'</td>'+''.join(f'<td>{r[k]:.5f}</td>' for k in ['base','rich','availability_only','full'])+'</tr>'
sim=''
p=pd.read_csv(out/'mujoco.csv')
for name,u in [('匀速联动基线',p[p.policy=='uniform']),('近埂关闸',p[p.policy=='gate']),('近埂降盘速',p[p.policy=='650']),('轻度调整供料',pd.read_csv(out/'refine_mujoco_1100.csv')),('加大调整供料',pd.read_csv(out/'refine_mujoco_1101.csv'))]:
 assert len(u)==5 and u.complete.all() and u.balance_error.max()<1e-6
 sim+='<tr><td>'+name+'</td>'+''.join(f'<td>{u[k].mean():.2f}</td>' for k in 'kg crop_mass_kg bund_mass_kg outside_mass_kg below_half_pct over_150_pct union_cover duration energy_wh'.split())+'</tr>'
html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>田埂飞手 · 仿真验收</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f4ee;color:#112d29;font:16px/1.75 system-ui,'PingFang SC',sans-serif}header{background:#103932;color:#f9fff6}main,section{width:min(1120px,92%);margin:auto}section{padding:44px 0 36px}h1{font-size:clamp(28px,4vw,45px);margin:12px 0;line-height:1.28}h2{font-size:26px;line-height:1.35;margin:38px 0 14px}h3{font-size:19px}a{color:#136652}header a{display:inline-block;background:#def673;color:#193a2c;padding:9px 15px;border-radius:7px;text-decoration:none;font-weight:650;margin:4px 12px 0 0}header small{color:#cdec95;letter-spacing:2px}header p{color:#d0e5dc;max-width:850px}.wrap{overflow:auto;background:#fff;border-radius:10px;max-height:480px}table{border-collapse:collapse;min-width:100%;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}td,th{padding:11px 12px;text-align:right;border-bottom:1px solid #e0e9e2}td:first-child,th:first-child{text-align:left}th{color:#305b50;background:#e0ebe2;position:sticky;top:0}tr:hover td{background:#f3f8e7}small,.note{font-size:14px;color:#47645d}.warn{border-left:4px solid #d49131;padding:8px 14px;background:#fff5df}input,select{border:1px solid #b8c9bb;border-radius:7px;padding:9px 12px;font:inherit;max-width:95%;margin:0 6px 10px 0;background:#fff;color:inherit}.up{color:#047559}.down{color:#ae5121}summary{cursor:pointer;font-weight:650}footer{margin:40px 0 70px;border-top:1px solid #b8c9bb;padding-top:16px}b{font-weight:650}
</style><header><section><small>田埂飞手　 /　2026.12.28　 /　离线研究</small>
<h1>飞机能跟上，飞手的下一步还难猜</h1>
<p>19 架次跟踪回放检验飞行力学。另用 11,035 架次模式可核的记录预测操作，用 135 架飞机检验田埂信息的增量。最稳的改善是供料与余粮估计，精确复现开关时点和过埂沉积仍需验证。</p>
<a href="http://127.0.0.1:8876/">进入本机 MuJoCo 游戏 ↗</a><a href="田埂飞手_实飞版.html">打开离线练习 ↗</a></section></header>
<main><h2>01　给定航迹，模型跟得上吗？</h2>
<p>给模型实测轨迹作为飞行参考，0.1 秒更新一次，每次执行 50 步刚体力学。对照新旧供料计算时，按账户分五组交叉验证。只使用当前及过去的流量读数，结束称重仅用来评分。</p>
<div class=wrap><table><tr><th>机型</th><th>称重对照架次</th><th>原固定倍率 MAE</th><th>分机型 MAE</th><th>500 Hz 回放</th><th>位置 RMSE 均值</th><th>地速 MAE</th></tr>
<tr><td>T100S</td><td>14,647</td><td>4.44 kg</td><td>2.09 kg</td><td>10</td><td>0.72 m</td><td>0.150 m/s</td></tr>
<tr><td>T70P</td><td>10,536</td><td>3.48 kg</td><td>2.90 kg</td><td>9</td><td>0.26 m</td><td>0.106 m/s</td></tr></table></div>
<p class=note>原固定倍率为旧代码单通道备用值 1.1322。回放中最差一架 T100S 的位置 RMSE 达 3.00 m。高度缺帧以垂直速度补齐，三维误差仅在有高度读数时计算。这里没有验证自主规划、真实离地高度或地面沉积。</p>
<details><summary>为什么要分别看绞龙、盘速、高度、余粮和行距？</summary>
<p>绞龙供料决定单位时间撒出多少。甩盘把转速转成颗粒初速度。离地高度决定颗粒有多久受风、重力和下洗作用。余粮同时约束供料与推力。行距进入速度联动流率，也决定相邻航线的重叠。</p>
<p>台账里 spread_rate 对应盘速，disc_rpm 对应流量代理，spread_valve 对应绞龙转速代理。T100S 与 T60 同时钟非空值和旧解码器交叉一致。T70P 沿用同一解释，仍需协议或独立称量。单用绞龙转速乘常数估总量，T100S 有效子样本的留出误差达 14.55 kg，同口径流量法为 2.10 kg。不宜把显示的绞龙估计当成独立测得的流率。</p>
<p>从 33,516 架次提取 74,825 对连续、近似反向的直线撒肥段。轨迹间距与平台设置的绝对差，先在架次内取中位再跨架次取中位为 0.096 m，第 90 分位为 2.63 m。有些记录可能跨过一行，数据未证明每一对都是相邻航线。</p>
<p>供料启停形状采用分机型的经验响应。T100S 开启归一化误差 0.248 降到 0.177，关闭 0.156 降到 0.138。T70P 关闭误差从 0.121 升到 0.143，因此保留原关停模型。标准化只用于离线比较，不能由此识别原厂控制器。</p></details>
<h2>02　遮住未来，能猜中开关、减速和转向吗？</h2>
<p>平台同时标记手动和模式 1。按来源留出后段工作日，预测一秒后，按架次等权。表中前四行是概率预测的均方误差（Brier 分数），最后一行是速度变化绝对误差，均为越低越好。</p>
<div class=wrap><table><tr><th>动作</th><th>测试架次</th><th>当前速度和闸态</th><th>加操作历史</th><th>再加五项是否可读</th><th>再用五项读数</th></tr>@MICRO</table></div>
<h3>提前半秒内预警一次，能命中多少次？</h3>
<p>另用 10 Hz 逐帧预警，当前时刻预测接下来 0.1 至 0.5 秒内的同向切换。1,988 个手动标记的测试架次中，1,920 架次来自同一来源。按独立验证日选择报警阈值，测试有 20,438 次开关，模型发出 20,491 次预警，命中 11,084 次。此处统计逐事件命中，口径与下一节逐机两步模型不同。</p>
<div class=wrap><table><tr><th>可用信息</th><th>精确率</th><th>召回率</th><th>F1</th></tr>
<tr><td>飞行和开关历史</td><td>28.05%</td><td>43.92%</td><td>0.342</td></tr>
<tr><td>另加五项可读标记</td><td>39.89%</td><td>45.21%</td><td>0.424</td></tr>
<tr><td>另加五项当前读数与变化</td><td>54.09%</td><td>54.23%</td><td>0.542</td></tr>
<tr><td>五项读数延迟 0.5 秒</td><td>30.78%</td><td>42.81%</td><td>0.358</td></tr></table></div>
<p><b>6,303 次命中只提前 0.1 秒。</b>绞龙和盘速可能先于平台闸态改变，上报时序对结果影响很大。模型捕捉到的可能是设备已经开始执行的动作。</p>
<p>手动标记的 6,604 处转向中，5,667 处在前后两秒内找到关闸。以过去一秒航向变化达到 45° 为零点，逐架次中位数再取中位，关闸提前 1.2 秒。自动标记组也是 1.2 秒。这种时序可能来自航线和设备控制，无法据此认定飞手主动打杆避埂。</p>
<p class=warn>五项读数主要帮助预测启停。开闸时五项齐全的窗口占 99.52%，关闭时为 0%，上报节奏本身就有信息。整组留出最大的手动来源后，转向误差 0.00467，高于始终预测不转的 0.00438。跨来源转向预测未通过。</p>
<h2>03　逐机查验田埂信息的作用</h2>
<p>82,853 架次中，75,433 架次开闸时至少一帧有图，986 架次缺可靠机身码。余下 74,447 架次，经 GPS 和有效决策窗口筛选后，74,314 架次、135 架飞机、12,794,259 个时点进入两步最大熵逆强化学习（IRL）。仅拟合闸态选择，运动保持给定。播撒记录未逐架排除其他颗粒物。</p>
<p>模型根据当前速度方向取前方 0.8 和 1.6 秒位置附近的遥感标签，比较未来 0.5 秒和 1 秒开关组合。控制操纵历史、设备状态和道路后，加入田埂图使 <b>86 / 135 架</b>留出损失降低。飞机等权平均损失从 0.22244 降到 0.22197。将图横移 25 米后，优势接近消失。换用 0.5 掩膜阈值后，83 架改善。</p>
<p>用训练数据选择开关判别阈值，留出飞机的切换精确率 24.46%，召回率 35.86%，F1 从不含田埂时的 0.2882 升到 0.2908。再排除训练出现过的空间网格，F1 为 0.2949。<b>有预测增量，尚不足以逐次还原微操。</b></p>
<select id="type"><option value="">全部机型</option></select><select id="which"><option value="">全部飞机</option><option value="yes">跨飞机改善</option><option value="no">跨飞机未改善</option><option value="late">有跨日测试</option></select><input type=search placeholder="按编号查找" id="query" size=12> <span id="cnt"></span>
<div class=wrap><table><thead><tr>@HEAD</tr></thead><tbody id="body"></tbody></table></div>
<p class=note>点击列名排序。增益为无田埂模型减含田埂模型的平均对数损失，放大 1,000 倍，正数表示预测改善。跨日列用每机最后一段日期，其他飞机的共同先验未按日期截断。76 架只有一天，跨日列留空。设备读数按开闸期架次中位再取中位，绞龙为代理，余粮为 kg。缺测用横线。权重和由同一架飞机的拟合样本估计，受收缩和场景选择影响，无经济偏好或因果含义。</p>
<h2>04　同一块田，少落埂有什么代价？</h2>
<p>浦城 P08882283 简化几何，13 条航线分 4 架次，每种策略用相同 5 组风况与随机种子。表中质量单位为 kg。目标 20 kg/亩，欠施指低于一半目标的田内格点，过施指超过 1.5 倍目标。覆盖按供料航段缓冲区在全部架次取并集后与作物区求交。</p>
<div class=wrap><table><tr><th>策略</th><th>撒出</th><th>落田</th><th>落埂</th><th>区外</th><th>欠施 %</th><th>过施 %</th><th>几何覆盖 %</th><th>飞行秒</th><th>耗电 Wh</th></tr>@SIM</table></div>
<p>加大调整供料后，在近似相同总量下，落埂减少约 0.93 kg，但欠施增加 0.75 个百分点，过施增加 1.62 个百分点。仅降盘速反而会增加落埂。几何覆盖约 89%，远没有达到漏施不超过 1% 的目标。飞行时间不含地面换电和装料。本轮只保留为研究对照。</p>
<footer>游戏练习田使用规则几何，微操挑战使用一条真实 T70P 轨迹和预测田埂图。预测掩膜未用现场边界逐点验真。要验收真实落埂，还需对齐时间戳、地面接肥盘称量、现场风速与粒径。<br><a href="out/lookup.csv">导出逐机表</a>　<a href="复算说明.md">复算说明</a></footer></main>
<script>const data=@DATA;const $=k=>document.getElementById(k);
for(const v of [...new Set(data.map(r=>r.model))].sort())$('type').add(new Option(v,v));
let sort='flights',dir=-1;
function render(){
const rows=data.filter(r=>(!$('type').value||r.model===$('type').value)&&r.code.includes($('query').value.trim().toUpperCase())&&({yes:r.gain>0,no:r.gain<=0,late:r.late!=null,'':true}[$('which').value]));
rows.sort((a,b)=>a[sort]==null?1:b[sort]==null?-1:dir*(typeof a[sort]==='string'?a[sort].localeCompare(b[sort]):a[sort]-b[sort]));
$('cnt').textContent=rows.length+' 架';$('body').innerHTML=rows.map(r=>'<tr>'+Object.entries(r).map(([k,v])=>'<td class="'+(['gain','late'].includes(k)?(v>0?'up':'down'):'')+'">'+(v==null?'—':typeof v==='number'&&!['days','flights','decisions'].includes(k)?v.toFixed(['gain','late','ridge_sum'].includes(k)?3:2):v)+'</td>').join('')+'</tr>').join('')}
document.querySelectorAll('th[data-key]').forEach(e=>{e.style.cursor='pointer';e.onclick=()=>{dir=e.dataset.key===sort?-dir:-1;sort=e.dataset.key;render()}});
for(let k of ['type','query','which'])$(k).oninput=render;render()</script></html>"""
headers='编号 机型 天数 架次 决策点 跨飞机增益 跨日增益 绞龙rpm 盘速rpm 雷达高m 余粮kg 设置m 轨迹m 田埂权重和'.split()
assert len(headers)==len(d.columns)
html=html.replace('@MICRO',micro).replace('@SIM',sim).replace('@HEAD',''.join(f'<th data-key="{k}">{v}</th>' for k,v in zip(d.columns,headers))).replace('@DATA',d.to_json(orient='records'))
Path('验收与逐机对照.html').write_text(html)
