"""Build a self-contained offline view of physical simulations. No browser-side refitting."""
import csv,json,math
from pathlib import Path
F=Path(__file__).parent
data={}
for p in sorted(list((F/'same').glob('*.json'))+list((F/'runs').glob('R4210033698_*.json'))):
    z=json.loads(p.read_text())
    assert z['dynamics_complete'] and z['sim_config']['start_pct']==98
    key=p.stem
    events=[[e['lap'],e['phase'],round(e['duration_s'],4),round(e['energy_Wh']/21.525,5)] for e in z['phase_ledger']]
    assert abs(sum(e[3] for e in events)+z['end_pct_unclipped']-98)<.001
    data[key]=[round(z['cycle_time_s'],2),round(z['total_energy_Wh']/21.525,3),events]
assert len(data)==6
sensitivity=list(csv.DictReader((F/'sensitivity/summary.csv').open()))
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>竹山吊运 · 机型与续航试验台</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1050px;padding:28px 4vw 55px;background:#f4f6f2;color:#173737;font:15px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums}header{border-top:4px solid #006d65;padding-top:12px}h1{font-size:clamp(24px,5vw,36px);margin:8px 0}h2{font-size:19px;margin:0 0 8px}small,p,footer{color:#496260}small{letter-spacing:.6px}section{background:white;border:1px solid #d8e2dd;border-radius:12px;margin:18px 0;padding:clamp(14px,3vw,26px)}.controls,.stats{display:flex;gap:14px;flex-wrap:wrap}.controls label{flex:1 1 120px}select,input{display:block;padding:10px;width:100%;background:#f6faf8;border:1px solid #a5c1b7;border-radius:6px;color:inherit;font-size:16px}.stats>div{flex:1 1 120px}.stats b{display:block;font-size:25px;font-weight:630;color:#01695b}.stats{margin:22px 0}.bar{height:15px;background:#edf0ee;margin:8px 0;border-radius:4px;overflow:hidden}.bar i{height:100%;display:block;background:#147e71}table{border-collapse:collapse;width:100%;font-size:14px}td,th{text-align:right;padding:8px 2px;border-bottom:1px solid #e7eeeb}td:first-child,th:first-child{text-align:left}a{color:#006d65}summary{cursor:pointer;font-weight:600}#flag{padding:10px 12px;background:#f9f4e6;color:#7d4a0a;border-radius:6px}.cap{font-size:13px}strong{color:#006d65}footer{font-size:13px}p{margin:10px 0}
</style>
<header><small>竹山 V2.1　 /　 四川屏山　 /　 V4.1 研究版</small><h1>一块电池，连续吊运四趟还是五趟？</h1>
<p>路边 A 起飞 → 空载上山 → B 挂货 → 重载返回 → A 卸货 → 续飞或落地</p></header>
<section><h2>01　同一路线，切换机型和往返次数</h2>
<p>单程水平 459.75 米，场景两端高差 175.07 米。以下为 16 号机预先计算的六组完整动力学结果。调整电量仅改变预算，超出预算后继续积分。</p>
<div class="controls"><label>机型与单捆重量<select id="m"><option value="R4210033698">T100S · 63.01 kg 实飞均重</option><option>T100S</option><option>T100</option></select></label><label>趟数<select id="n"><option value="4">4 趟</option><option value="5">5 趟</option></select></label><label>起始电量 %<input id="s" type="number" value="98" min="1" max="100"></label><label>假设预留 %<input id="r" type="number" value="10" min="0" max="99"></label></div>
<div id="metrics"></div><div id="flag"></div>
<p class="cap">两机型对照均按 70 kg。实飞对照仅有 T100S 四趟，起始 98%，落地 22%，用时 546 秒。第五趟无现场真值。预留比例是研究假设，正余额也不能认定实际可飞。</p>
<details open><summary>逐趟耗电与用时</summary><div id="laps"></div></details>
<details><summary>展开每一次挂卸、起降和巡航</summary><div id="ph"></div></details></section>
<section><h2>02　同一坡面，哪些参数最影响结果？</h2><p>T100S 单趟情景。条形长度代表增加的电量百分点，右侧显示增加的时间。每项使用指定对照，不能将影响相加。</p><div id="sens"></div><p class="cap">调速对照固定 25 米裸地软目标，其他项以原控制器为基准。仅为同一地点的模型响应。</p></section>
<section><h2>03　哪些结果经得起实飞对照？</h2>
<p>原 82 个复验任务和屏山当日 32 个任务，加 9 个 T100 补充样本，均完成数值积分。以下电量误差只用起止读数有效且未超参考总重的任务。</p>
<table><tr><th>分组</th><th>可核验</th><th>平均绝对误差</th></tr><tr><td>T100 复验</td><td>0 / 36</td><td>无可比数据</td></tr><tr><td>T100 补充</td><td>9 / 9</td><td>13.37 点</td></tr><tr><td>T100S 复验</td><td>29 / 46</td><td>22.25 点</td></tr><tr><td>T100S 屏山当日</td><td>32 / 32</td><td>13.15 点</td></tr></table>
<p>优先补逐秒高度、水平与垂直速度、挂卸时刻、单捆称重、电池电压电流和末次停飞原因。T100 补充样本只涉及两台飞机。</p></section>
<footer>计算按中文吊运参考配置。未独立验证高度、吊具摆幅和真实电池边界。本页用于科研复核，不能指导飞行。<br>大疆 <a href="__T__">T100 手册第 63 页</a>　<a href="__S__">T100S 手册第 73 页</a></footer>
<script>
const D=__DATA__,U=__SENS__,el=id=>document.getElementById(id),fmt=x=>x.toFixed(2);
const names={TAKEOFF_A:'起飞',CRUISE_TO_B:'空载去程',DESCEND_HOOK_B:'降至挂货',CLIMB_CRUISE_TO_A:'重载返程',SETTLE_RELEASE_A:'放货与卸钩',RECLIMB_A:'再次爬升',LAND_A:'末次落地',LIFT_OFF_B:'提货'};
function table(rows){return '<table><tr><th>阶段</th><th>秒</th><th>耗电百分点</th><th>余电 %</th></tr>'+rows.join('')+'</table>'}
function line(label,t,p,rem){return '<tr><td>'+label+'</td><td>'+fmt(t)+'</td><td>'+fmt(p)+'</td><td>'+fmt(rem)+'</td></tr>'}
function refresh(){
let m=el('m').value,n=+el('n').value,s=el('s').valueAsNumber,r=el('r').valueAsNumber;
let [t,p,st]=D[m+'_'+n];
if(!(s>r&&r>=0&&s<=100)){el('flag').textContent='起始电量应高于预留电量，范围 0–100%。';for(let k of ['metrics','laps','ph'])el(k).innerHTML='';return}
el('metrics').innerHTML='<div class="stats">'+['总用时<b>'+fmt(t)+' 秒','耗电<b>'+fmt(p)+' 点','末次余电<b>'+fmt(s-p)+' %','扣除预留后<b>'+fmt(s-p-r)+' 点'].map(x=>'<div>'+x+'</b></div>').join('')+'</div>';
el('flag').textContent=(m[0]=='R'&&n==4?'与实飞相比，少算 '+fmt(546-t)+' 秒、'+fmt(76-p)+' 个电量百分点。':'本组是模拟情景，暂无对应的实飞观测。')+(s-p<0?' 负余电表示电量缺口。':s-p<r?' 未满足假设预留。':' 账面满足假设预留。');
let rem=s;el('ph').innerHTML=table(st.map(([a,b,c,d])=>line(a+' · '+(names[b]||b),c,d,rem-=d)));
rem=s;let rows=[];for(let i=1;i<=n;i++){let v=st.filter(a=>a[0]==i),sum=k=>v.reduce((a,b)=>a+b[k],0);rows.push(line('第 '+i+' 趟',sum(2),sum(3),rem-=sum(3)))}el('laps').innerHTML=table(rows);
}
for(let id of ['m','s','n','r'])el(id).oninput=refresh;
el('m').options[1].textContent='T100S · 70 kg';el('m').options[1].value='T100S';el('m').options[2].textContent='T100 · 70 kg';el('m').options[2].value='T100';
el('sens').innerHTML=Object.entries({slow25:'坡度调速与升降策略',model100:'换为 T100',release10:'卸货停留加 10 秒',heavier10:'增加 10 kg',hook10:'挂货停留加 10 秒',sling15:'10 米绳改 15 米'}).map(([k,l])=>{let a=U.find(x=>x.case==k);return '<div>'+l+'　<strong>+'+fmt(+a.delta_pp)+' 点</strong>　+'+fmt(+a.delta_s)+' 秒<div class="bar"><i style="width:'+a.delta_pp/7*100+'%"></i></div></div>'}).join('');
refresh()
</script></html>"""
from contracts.airframes import MODELS
(F/'index.html').write_text(page.replace('__DATA__',json.dumps(data)).replace('__SENS__',json.dumps(sensitivity)).replace('__T__',MODELS['T100'].manual).replace('__S__',MODELS['T100S'].manual))
