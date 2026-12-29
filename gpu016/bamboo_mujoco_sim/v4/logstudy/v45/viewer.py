"""Build a self-contained V4.5 day replay. Python 3.10+, standard library only."""
import argparse
import csv
import gzip
import json
from math import isfinite
from pathlib import Path

FIELDS = (
    "day_s lap sortie x_m y_m z_m ground_z_m hook_x_m hook_y_m hook_z_m "
    "power_kw soc_pct day_wh kg payload_kg phase"
).split()
SUMMARY = (
    "model target_kg laps sorties s pp wh wall_s "
    "obs_laps obs_sorties obs_s obs_pp obs_wh "
    "v44_laps v44_sorties v44_s v44_pp v44_wh over_budget"
).split()


def build(folder: Path) -> Path:
    folder = Path(folder)
    raw = json.loads((folder / "summary.json").read_text(encoding="utf-8-sig"))
    summary = {k: raw[k] for k in SUMMARY if k in raw and raw[k] is not None}
    rows = []
    with gzip.open(folder / "trajectory.csv.gz", "rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("Missing fields " + str(set(FIELDS) - set(reader.fieldnames or [])))
        for r in reader:
            swap = r["phase"] == "swap"
            point = []
            for i, k in enumerate(FIELDS[:-1]):
                v = r[k]
                if swap and (not v or v.lower() == "nan"):
                    v = rows[-1][i] if rows and k in ("lap", "sortie", "day_wh", "soc_pct") else 0
                v = float(v)
                if not isfinite(v):
                    raise ValueError(f"Invalid {k} at row {reader.line_num}")
                point.append(int(v) if v.is_integer() else round(v, 4))
            if rows and point[0] < rows[-1][0]:
                raise ValueError("day_s must increase")
            rows.append(point + [r["phase"]])
    if not rows or not any(row[-1] != "swap" for row in rows):
        raise ValueError("Empty trajectory")
    blob = json.dumps([summary, rows], ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    html = PAGE.replace("DATA_HERE", blob)
    dest_v45 = folder / "全天复演_V45.html"
    dest_compat = folder / "全天复演.html"
    dest_v45.write_text(html, encoding="utf-8")
    dest_compat.write_text(html, encoding="utf-8")
    return dest_v45


PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>竹山吊运 V4.5 · 全天模型复演</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f4f0;color:#193838;font:14px/1.55 system-ui,"PingFang SC","Microsoft Yahei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1180px;margin:auto;padding:26px}h1,h2,p{margin:0}h1{font-size:clamp(22px,4vw,34px);letter-spacing:-1px}h2{font-size:16px}
header,.flex,nav{display:flex;align-items:center;gap:12px;flex-wrap:wrap}header,.flex{justify-content:space-between}
.tag{letter-spacing:2px;font-size:12px;color:#126e64;font-weight:700}section{background:white;border:1px solid #dfe7e3;border-radius:16px;padding:17px 20px;margin:14px 0}
header b{font-size:18px}small,p,footer{color:#59716d;font-size:13px}canvas{width:100%;display:block}
button,select{border-radius:8px;background:#f4f7f6;color:#193838;padding:8px 11px;border:1px solid #d3e0da;font:inherit;cursor:pointer}button:hover{background:#dae8e4}
#play{color:white;background:#176c62;min-width:82px}#seek{width:100%;margin:0;display:block;accent-color:#14786d;cursor:pointer}#time{font:600 18px monospace}
#metrics{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;background:#173e3c;color:white}#metrics small{color:#bbd4cf}#metrics b{display:block;font-size:21px}#phase{color:#f4c983}
#hill{height:270px}#plan{height:125px}#energy{height:205px;cursor:crosshair;touch-action:none}
#day{height:64px;cursor:crosshair;touch-action:none;margin-top:8px}
table{width:100%;border-collapse:collapse;text-align:right;margin-top:8px}td,th{padding:8px;border-top:1px solid #e3e9e7;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{font-size:12px;color:#59716d}
.phasebar{display:flex;height:20px;border-radius:8px;overflow:hidden;border:1px solid #d8e2de;margin-top:10px;background:#eef2f0}
.phasebar>div{height:100%;transition:opacity .15s}
.phasebar>div:hover{opacity:.82}
.legend{display:flex;flex-wrap:wrap;gap:8px 14px;margin-top:10px;font-size:12px;color:#3d5854}
.legend-item{display:inline-flex;align-items:center;gap:5px}
.swatch{width:10px;height:10px;border-radius:3px;display:inline-block;flex:0 0 auto}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:10px}
.kpi{background:#f7faf9;border:1px solid #e1ebe7;border-radius:10px;padding:10px 12px}
.kpi small{display:block;font-size:12px;color:#59716d}.kpi b{font-size:16px;color:#173e3c}
.tab{overflow:auto}footer{padding-bottom:10px}
@media(max-width:760px){main{padding:13px}section{padding:13px}#metrics{grid-template-columns:repeat(3,1fr)}#metrics b{font-size:17px}.kpis{grid-template-columns:repeat(2,1fr)}nav{gap:6px}button,select{padding:7px}#hill{height:228px}#time{font-size:15px}}
</style>
<main>
<header><div><div class="tag">竹山吊运研究 V4.5　/　分阶段动力学复演</div><h1>从山场到路边的一天</h1></div><div><b id="headline"></b><p id="desc"></p></div></header>
<p id="warn" hidden style="background:#fff4df;border:1px solid #e7ca91;border-radius:12px;padding:10px 14px;color:#734909;margin-top:12px"></p>
<section><div class="flex"><nav><button id="play">▶ 播放</button><button id="prev">‹ 上一趟</button><button id="next">下一趟 ›</button><select id="select"></select><select id="speed"><option value="1">1×</option><option value="5">5×</option><option value="20" selected>20×</option><option value="60">60×</option><option value="120">120×</option></select></nav><span id="time"></span></div><canvas id="day"></canvas><input id="seek" type="range" min="0" step="0.1" value="0"><div class="flex"><small>起点 00:00</small><small>条带分段为架次与全天分阶段着色，点击或拖动跳转</small><small id="end"></small></div></section>
<section id="metrics"></section>
<section><div class="flex"><h2>山体剖面与俯视航线（飞行阶段分色）</h2><small id="elevation"></small></div><canvas id="hill"></canvas><canvas id="plan"></canvas><div id="routeLegend" class="legend"></div></section>
<section><div class="flex"><h2>全天飞行阶段时长占比</h2><small id="phaseTotal"></small></div><div id="phasebar" class="phasebar"></div><div id="phaselegend" class="legend"></div></section>
<section><div class="flex"><h2>即时功率与剩余电量</h2><small><span style="color:#cf771a">━ 功率 kW（左）</span>　<span style="color:#0b8270">━ 剩余 SOC %（右）</span>　<span style="color:#657b78">■ 换电等待</span></small></div><canvas id="energy"></canvas></section>
<section><h2>模型与基准 / 实测对比</h2><div id="kpis" class="kpis"></div><div class="tab"><table id="table"></table></div></section>
<footer>V4.5 离线全天复演视图，仅用于研究仿真对比，不作为实际飞行放行依据。</footer>
</main>
<script>
const [s,R]=DATA_HERE,$=id=>document.getElementById(id),T=R[R.length-1][0];
const fmt=(v,n=1)=>Number.isFinite(v)?v.toFixed(n):'—';
const clock=v=>{const t=Math.round(v),h=Math.floor(t/3600),m=Math.floor(t%3600/60),sec=t%60;return(h?h+':':'')+String(m).padStart(h?2:1,'0')+':'+String(sec).padStart(2,'0')};
const amber='#cf771a',green='#0b8270',dark='#173e3c',grey='#cbd6d3';
const PHASE_META={
 arming:{name:'预检解锁',color:'#64748b',w:2.2},
 takeoff:{name:'起飞爬升',color:'#0284c7',w:2.2},
 reclimb:{name:'再次爬升',color:'#0ea5e9',w:2.2},
 empty_cruise:{name:'空载去程',color:'#2874ae',w:2.2},
 descend_pickup:{name:'下降提货',color:'#6366f1',w:2.2},
 hook:{name:'悬停挂钩',color:'#8b5cf6',w:2.2},
 lift:{name:'垂直吊起',color:'#d97706',w:3.0},
 loaded_cruise:{name:'重载回程',color:'#cf771a',w:3.0},
 descend_drop:{name:'下降卸货',color:'#e11d48',w:3.0},
 release:{name:'悬停解钩',color:'#ec4899',w:2.2},
 land:{name:'降落接地',color:'#0b8270',w:2.2},
 swap:{name:'换电等待',color:'#94a3b8',w:1.5}
};
const pInfo=p=>PHASE_META[p]||{name:p||'作业',color:'#475569',w:2.2};
const laps=new Map(),segments=[];
let peak=0,low=0,high=100;
const phaseDur=new Map();
for(let k=0;k<R.length;k++){
 const r=R[k],swap=r[15]==='swap',key=swap?0:r[2],last=segments[segments.length-1];
 if(!last||last.key!==key){if(last)last.end=r[0];segments.push({key,start:r[0],end:T})}
 if(k<R.length-1){
  const dt=Math.max(0,R[k+1][0]-r[0]);
  const ph=(R[k+1][15]==='swap')?'swap':r[15];
  phaseDur.set(ph,(phaseDur.get(ph)||0)+dt);
 }
 if(swap)continue;
 if(!laps.has(r[1]))laps.set(r[1],[]);
 laps.get(r[1]).push(r);peak=Math.max(peak,r[10]);low=Math.min(low,r[11]);high=Math.max(high,r[11]);
}
for(const [n,a] of laps)$('select').add(new Option('第 '+n+' 趟 · 架次 '+a[0][2],n));
$('headline').textContent=s.model+'　'+fmt(s.target_kg/1000,2)+' 吨任务';
$('desc').textContent=s.laps+' 趟　'+s.sorties+' 架次　'+fmt(s.wh/1000,2)+' kWh　总耗时 '+clock(s.wall_s||T);
if(s.over_budget>0){
 $('warn').hidden=false;
 $('warn').textContent='模拟有 '+s.over_budget+' 趟低于预设剩余电量，整日任务尚不能判为可行。'
}
$('seek').max=T;$('end').textContent=clock(T);

const orderedPhases=['arming','takeoff','reclimb','empty_cruise','descend_pickup','hook','lift','loaded_cruise','descend_drop','release','land','swap'];
const presentPhases=orderedPhases.filter(k=>phaseDur.has(k));
for(const k of phaseDur.keys())if(!presentPhases.includes(k))presentPhases.push(k);
$('routeLegend').innerHTML=presentPhases.filter(k=>k!=='swap').map(k=>{
 const m=pInfo(k);
 return '<span class="legend-item"><i class="swatch" style="background:'+m.color+'"></i>'+m.name+'</span>';
}).join('');
$('phaseTotal').textContent='总时间 '+clock(T)+'（含换电 '+clock(phaseDur.get('swap')||0)+'）';
$('phasebar').innerHTML=presentPhases.map(k=>{
 const sec=phaseDur.get(k)||0,pct=T>0?100*sec/T:0,m=pInfo(k);
 return '<div style="width:'+pct.toFixed(4)+'%;background:'+m.color+'" title="'+m.name+'：'+fmt(sec,1)+' s（'+fmt(pct,1)+'%）"></div>';
}).join('');
$('phaselegend').innerHTML=presentPhases.map(k=>{
 const sec=phaseDur.get(k)||0,pct=T>0?100*sec/T:0,m=pInfo(k);
 return '<span class="legend-item"><i class="swatch" style="background:'+m.color+'"></i>'+m.name+' '+fmt(sec,0)+'s ('+fmt(pct,1)+'%)</span>';
}).join('');

const hasV44=['v44_laps','v44_sorties','v44_s','v44_pp','v44_wh'].some(k=>s[k]!=null);
const hasObs=['obs_laps','obs_sorties','obs_s','obs_pp','obs_wh'].some(k=>s[k]!=null);
const showVal=(k,v)=>v==null?'—':k==='s'||k==='wall_s'?clock(v):k==='wh'?fmt(v/1000,2):fmt(v,k==='pp'?1:0);
const kpiList=[
 ['V4.5 往返趟数',s.laps+' 趟'+(s.v44_laps!=null?'（V4.4: '+fmt(s.v44_laps,0)+'）':'')],
 ['V4.5 架次',s.sorties+' 架次'+(s.v44_sorties!=null?'（V4.4: '+fmt(s.v44_sorties,0)+'）':'')],
 ['V4.5 飞行时长',clock(s.s)+(s.v44_s!=null?'（V4.4: '+clock(s.v44_s)+'）':'')],
 ['V4.5 耗电 / SOC',fmt(s.wh/1000,2)+' kWh · '+fmt(s.pp,1)+' pp']
];
$('kpis').innerHTML=kpiList.map(([k,v])=>'<div class="kpi"><small>'+k+'</small><b>'+v+'</b></div>').join('');
const rowsMeta=[
 ['laps','往返趟数'],
 ['sorties','架次'],
 ['s','作业飞行时长'],
 ['wall_s','含换电总时长'],
 ['pp','SOC 降幅合计（百分点）'],
 ['wh','耗电量（kWh）']
];
let head='<tr><th>指标</th><th>V4.5 模型</th>';
if(hasV44)head+='<th>V4.4 基线</th><th>V4.5 vs V4.4</th>';
if(hasObs)head+='<th>实测对照</th><th>V4.5 vs 实测</th>';
head+='</tr>';
$('table').innerHTML=head+rowsMeta.map(([k,title])=>{
 const val=s[k],v44=s['v44_'+k],obs=s['obs_'+k];
 let tr='<tr><td>'+title+'</td><td><b>'+showVal(k,val)+'</b></td>';
 if(hasV44){
  const diff=(val!=null&&v44>0)?fmt((val/v44-1)*100,2)+'%':'—';
  tr+='<td>'+showVal(k,v44)+'</td><td>'+diff+'</td>';
 }
 if(hasObs){
  const diff=(val!=null&&obs>0)?fmt((val/obs-1)*100,2)+'%':'—';
  tr+='<td>'+showVal(k,obs)+'</td><td>'+diff+'</td>';
 }
 return tr+'</tr>';
}).join('');

function canvas(id){
 const e=$(id),w=e.clientWidth,h=e.clientHeight,d=Math.min(devicePixelRatio||1,2);
 e.width=w*d;e.height=h*d;
 const c=e.getContext('2d');c.scale(d,d);c.font='12px system-ui';c.lineJoin='round';c.lineCap='round';
 function line(points,color,width=1,dash=[]){if(points.length<2)return;c.beginPath();c.moveTo(points[0][0],points[0][1]);for(let i=1;i<points.length;i++)c.lineTo(points[i][0],points[i][1]);c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);c.stroke();c.setLineDash([])}
 function label(x,y,t,color=dark,align='left'){c.fillStyle=color;c.textAlign=align;c.fillText(t,x,y)}
 return {c,w,h,line,label}
}
let t=0,index=0,active=null;
function route(a,r,side){
 const {c,w,h,line,label}=canvas(side?'hill':'plan');
 const b=a.reduce((p,q)=>Math.hypot(p[3],p[4])>Math.hypot(q[3],q[4])?p:q);
 const d=Math.hypot(b[3],b[4])||1,u=b[3]/d,v=b[4]/d;
 const along=(q,i=3)=>q[i]*u+q[i+1]*v,cross=(q,i=3)=>-q[i]*v+q[i+1]*u;
 const lo=side?Math.min(...a.map(q=>q[6]))-5:Math.min(-1,...a.map(q=>cross(q)));
 const hi=side?Math.max(...a.map(q=>q[5]))+5:Math.max(1,...a.map(q=>cross(q)));
 const X=x=>46+x/d*(w-73),Y=z=>h-30-(z-lo)/(hi-lo)*(h-54);
 const xy=(q,i=3)=>[X(along(q,i)),Y(side?q[i+2]:cross(q,i))];
 for(let j=0;j<=(side?4:2);j++){
  const z=lo+j*(hi-lo)/(side?4:2),y=Y(z);
  line([[43,y],[w-18,y]],'#e0e9e6');label(37,y+4,fmt(z,side?0:1),'#637e77','right')
 }
 if(side){
  const gpts=a.filter(q=>['arming','takeoff','reclimb','empty_cruise','descend_pickup'].includes(q[15]))
   .map(q=>[along(q),q[6]]).sort((p,q)=>p[0]-q[0]);
  const ground=gpts.map(([ax,gz])=>[X(ax),Y(gz)]);
  if(ground.length>=2){
   line(ground,'#6e9e86',1.5);
   c.lineTo(ground[ground.length-1][0],h-28);c.lineTo(ground[0][0],h-28);
   c.fillStyle='#deebe1';c.fill();
  }
 }
 label(X(0),h-6,'A 路边');label(X(d),h-6,'B 山场 · '+fmt(d,0)+' m',dark,'right');
 for(let k=0;k<a.length-1;k++){
  const p0=a[k],p1=a[k+1],m=pInfo(p0[15]);
  line([xy(p0),xy(p1)],m.color,m.w);
 }
 if(r[15]==='swap')return;
 const [x,y]=xy(r),[hx,hy]=xy(r,7);
 line([[x,y],[hx,hy]],dark,1.5);c.fillStyle=green;c.fillRect(hx-3,hy-3,6,6);
 c.fillStyle=dark;c.fillRect(x-8,y-3,16,6);line([[x-13,y-6],[x-5,y-6],[x,y],[x+5,y-6],[x+13,y-6]],dark,2);
}
const cache={};
function timeline(id){
 const energy=id==='energy',e=$(id),d=Math.min(devicePixelRatio||1,2);
 if(!cache[id]||cache[id].width!==Math.floor(e.clientWidth*d)){
  const {c,w,h,line,label}=canvas(id),l=energy?40:1,b=energy?w-43:w-1,X=x=>l+(b-l)*x/T;
  for(const q of segments){
   const x=X(q.start),dx=X(q.end)-x;
   c.fillStyle=q.key?(q.key%2?'#236c64':'#539d8f'):grey;
   if(!energy)c.fillRect(x,10,dx,20);
   else if(!q.key){c.fillStyle='#e8edeb';c.fillRect(x,16,dx,h-44)}
   if(!energy&&q.key&&dx>23)label(x+dx/2,24,q.key,'white','center');
  }
  if(!energy){
   for(let k=0;k<R.length-1;k++){
    const x0=X(R[k][0]),x1=X(R[k+1][0]);
    if(x1<=x0)continue;
    const ph=(R[k+1][15]==='swap')?'swap':R[k][15];
    c.fillStyle=pInfo(ph).color;
    c.fillRect(x0,32,Math.max(0.8,x1-x0),8);
   }
  }
  if(energy){
   for(let k=0;k<=4;k++){
    let y=h-28-(h-44)*k/4;
    line([[l,y],[b,y]],'#e0e9e6');
    label(l-6,y+4,fmt(peak*k/4,1),amber,'right');label(b+6,y+4,fmt(low+(high-low)*k/4,0),green);
   }
   for(const [field,min,max,color] of [[10,0,peak||1,amber],[11,low,high,green]]){
    c.beginPath();
    let moved=false;
    for(const r of R){
     if(r[15]==='swap'){moved=false;continue}
     const x=X(r[0]),y=h-28-(h-44)*(r[field]-min)/(max-min);
     if(moved)c.lineTo(x,y);else c.moveTo(x,y);
     moved=true;
    }
    c.strokeStyle=color;c.lineWidth=field===11?1.6:1;c.stroke()
   }
  }
  const ticks=w<600?3:6;
  for(let i=0;i<=ticks;i++)label(X(i*T/ticks),h-5,clock(i*T/ticks),'#637e77',i===0?'left':i===ticks?'right':'center');
  const image=document.createElement('canvas');image.width=e.width;image.height=e.height;
  image.getContext('2d').drawImage(e,0,0);cache[id]=image;
 }
 const c=e.getContext('2d'),x=energy?40+(e.clientWidth-83)*t/T:1+(e.clientWidth-2)*t/T;
 c.drawImage(cache[id],0,0,e.clientWidth,e.clientHeight);
 c.fillStyle=dark;c.fillRect(x-1,6,2,e.clientHeight-(energy?30:26));
 c.beginPath();c.arc(x,6,4,0,Math.PI*2);c.fill();
}
function interpRow(i){
 const r0=R[i];
 if(i+1>=R.length||r0[15]==='swap')return r0;
 const r1=R[i+1];
 if(r1[15]==='swap'||r0[1]!==r1[1])return r0;
 const dt=r1[0]-r0[0];
 if(dt<=1e-6)return r0;
 const u=Math.min(1,Math.max(0,(t-r0[0])/dt));
 const out=r0.slice();
 for(const idx of [3,4,5,6,7,8,9,10,11,12])out[idx]=r0[idx]+(r1[idx]-r0[idx])*u;
 return out;
}
function show(sec){
 t=Math.min(T,Math.max(0,sec));$('time').textContent=clock(t);$('seek').value=t;
 let i=0,j=R.length;
 while(i+1<j){const m=(i+j)>>1;if(R[m][0]<=t+.0001)i=m;else j=m}
 timeline('day');timeline('energy');
 const r=interpRow(i),a=laps.get(r[1])||laps.values().next().value;
 const swap=r[15]==='swap';
 if(active!==i){
  active=i;
  $('select').value=a[0][1];index=$('select').selectedIndex;
  const info=pInfo(r[15]);
  const cards=[
   ['阶段',info.name],
   ['本趟捆重 / kg',swap?'—':fmt(r[13])],
   ['即时载重 / kg',fmt(r[14])],
   ['功率 / kW',fmt(r[10])],
   ['剩余 SOC',swap?'—':fmt(r[11])+'%'],
   ['累计 / kWh',fmt(r[12]/1000,2)]
  ];
  $('metrics').innerHTML=cards.map(([k,v],idx)=>'<div><small>'+k+'</small><b '+(idx?'':'id="phase" style="color:'+(swap?'#cbd6d3':info.color)+'"')+'>'+v+'</b></div>').join('');
 }
 $('elevation').textContent=swap?'正在换电，保留上一趟的航线。':'机体相对起降点 '+fmt(r[5])+' m　模型地表 '+fmt(r[6])+' m　离模型地表 '+fmt(r[5]-r[6])+' m';
 route(a,r,true);route(a,r,false);
}
let playing=false,last=0;
function pause(){playing=false;$('play').textContent='▶ 播放'}
function tick(now){
 if(!playing)return;
 show(t+(now-last)/1000*Number($('speed').value));last=now;
 if(t>=T)pause();else requestAnimationFrame(tick)
}
$('play').onclick=()=>{
 if(playing)return pause();
 if(t>=T)show(0);
 playing=true;last=performance.now();$('play').textContent='Ⅱ 暂停';requestAnimationFrame(tick)
};
$('seek').oninput=e=>{pause();show(Number(e.target.value))};
function jump(n){
 pause();const opts=$('select').options;
 show(laps.get(Number(opts[Math.min(opts.length-1,Math.max(0,n))].value))[0][0])
}
$('select').onchange=e=>jump(e.target.selectedIndex);
$('prev').onclick=()=>jump(index-1);$('next').onclick=()=>jump(index+1);
for(const id of ['day','energy']){
 const e=$(id);
 function seek(ev){const a=e.getBoundingClientRect();pause();show(T*(ev.clientX-a.left-(id==='energy'?40:1))/(a.width-(id==='energy'?83:2)))}
 e.onpointerdown=ev=>{e.setPointerCapture(ev.pointerId);seek(ev)};
 e.onpointermove=ev=>{if(e.hasPointerCapture(ev.pointerId))seek(ev)};
}
window.onresize=()=>{active=null;delete cache.day;delete cache.energy;show(t)};
const first=laps.values().next().value;
show((first.find(r=>r[15]==='loaded_cruise'&&Math.hypot(r[3],r[4])<=.6*Math.max(...first.map(q=>Math.hypot(q[3],q[4]))))||first[0])[0]);
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", type=Path)
    print(build(parser.parse_args().example))
