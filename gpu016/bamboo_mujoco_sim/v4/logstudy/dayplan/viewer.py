"""Build a self-contained day replay. Python 3.9+, no network or packages."""
import argparse
import csv
import gzip
import json
from math import isfinite
from pathlib import Path

FIELDS = "day_s lap sortie x_m y_m z_m ground_z_m hook_x_m hook_y_m hook_z_m power_kw soc_pct day_wh kg payload_kg phase".split()
SUMMARY = "model target_kg laps sorties s pp wh wall_s obs_laps obs_sorties obs_s obs_pp over_budget".split()


def build(folder):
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
    if not rows or not any(row[-1] != 'swap' for row in rows):
        raise ValueError("Empty trajectory")
    blob = json.dumps([summary, rows], ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    dest = folder / "全天复演.html"
    dest.write_text(PAGE.replace("DATA_HERE", blob), encoding="utf-8")
    return dest


PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>竹山吊运 · 全天模型复演</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f4f0;color:#193838;font:14px/1.55 system-ui,"PingFang SC","Microsoft Yahei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1170px;margin:auto;padding:26px}h1,h2,p{margin:0}h1{font-size:clamp(22px,4vw,34px);letter-spacing:-1px}h2{font-size:16px}
header,.flex,nav{display:flex;align-items:center;gap:12px;flex-wrap:wrap}header,.flex{justify-content:space-between}
.tag{letter-spacing:2px;font-size:12px;color:#126e64;font-weight:700}section{background:white;border:1px solid #dfe7e3;border-radius:16px;padding:17px 20px;margin:14px 0}
header b{font-size:18px}small,p,footer{color:#59716d;font-size:13px}canvas{width:100%;display:block}
button,select{border-radius:8px;background:#f4f7f6;color:#193838;padding:8px 11px;border:1px solid #d3e0da;font:inherit;cursor:pointer}button:hover{background:#dae8e4}
#play{color:white;background:#176c62;min-width:82px}#seek{width:100%;margin:0;display:block;accent-color:#14786d;cursor:pointer}#time{font:600 18px monospace}
#metrics{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;background:#173e3c;color:white}#metrics small{color:#bbd4cf}#metrics b{display:block;font-size:21px}#phase{color:#f4c983}
#hill{height:265px}#plan{height:120px}#energy{height:200px;cursor:crosshair;touch-action:none}
#day{height:56px;cursor:crosshair;touch-action:none;margin-top:8px}
table{width:100%;border-collapse:collapse;text-align:right;margin-top:8px}td,th{padding:8px;border-top:1px solid #e3e9e7;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{font-size:12px;color:#59716d}
.blue{color:#2874ae}.amber{color:#ab5c0d}.green{color:#097467}.muted{color:#657b78}.tab{overflow:auto}footer{padding-bottom:10px}
@media(max-width:760px){main{padding:13px}section{padding:13px}#metrics{grid-template-columns:repeat(3,1fr)}#metrics b{font-size:17px}nav{gap:6px}button,select{padding:7px}#hill{height:228px}#time{font-size:15px}}
</style>
<main>
<header><div><div class="tag">竹山吊运研究　/　模型复演</div><h1>从山场到路边的一天</h1></div><div><b id="headline"></b><p id="desc"></p></div></header>
<section>
<nav><button id="play">▶ 播放</button><select id="speed" aria-label="播放倍速"><option>1</option><option>5</option><option selected>15</option><option>60</option></select> 倍速
<button id="prev" aria-label="上一趟">‹</button><select id="select" aria-label="选择趟次"></select><button id="next" aria-label="下一趟">›</button><strong id="time"></strong></nav>
<canvas id="day"></canvas><input id="seek" aria-label="全天模型时间" type="range" min="0" step="0.05">
<div class="flex"><small>00:00:00　　<span class="green">■ 作业架次</span>　<span class="muted">■ 换电等待</span></small><small id="end"></small></div>
</section>
<section id="metrics"></section>
<p class="amber" id="warn" hidden></p>
<section>
<div class="flex"><h2>本趟山地剖面</h2><small><b class="blue">┅ 空载去程</b>　<b class="amber">━ 重载回程</b>　<span class="green">◆ 吊钩</span></small></div>
<small id="elevation"></small>
<canvas id="hill"></canvas>
<div class="flex"><h2>俯视航迹</h2><small>横向偏移放大显示 · 单位 m</small></div>
<canvas id="plan"></canvas>
<p>沿起降点到提货点的连线投影。高程以起降点为零，山形取自模型地形输入，缺少剖面时按两端高差线性插值。去回航线可能重合。</p>
</section>
<section><div class="flex"><h2>全天能耗</h2><small><b class="amber">━ 功率 kW</b>　<b class="green">━ 剩余电量 SOC %</b>　灰带为换电等待</small></div>
<canvas id="energy"></canvas><p>拖动图表定位。秒级功率按每趟预测 Wh 归一化，SOC 随模型电池段更新。曲线为模拟结果。</p></section>
<section><div class="flex"><h2>单机单日对照</h2><small>实测仅提供日汇总，缺测以横线标记</small></div><div class="tab"><table id="table"></table></div></section>
<footer>时间轴从模拟作业开始计时，包含模型换电等待。累计作业时长不含换电。SOC 降幅相加可超过 100 个百分点，不能据此推定实际耗电量或换电次数。轨迹和功率均用于研究复演，不能用于飞行放行。</footer>
</main>
<script>
'use strict';
const [s,R]=DATA_HERE;
const $=id=>document.getElementById(id),fmt=(v,n=1)=>Number(v).toFixed(n),clock=t=>[Math.floor(t/3600),Math.floor(t/60)%60,Math.floor(t)%60].map(n=>String(n).padStart(2,'0')).join(':');
const T=Math.max(R[R.length-1][0],Number(s.wall_s)||0),blue='#2874ae',amber='#cf771a',green='#0b8270',dark='#173e3c',grey='#cbd6d3';
const phases={takeoff:'起飞',reclimb:'再次爬升',empty_cruise:'空载去程',descend_pickup:'下降提货',hook:'挂钩',lift:'吊起',loaded_cruise:'重载回程',descend_drop:'下降卸货',release:'解钩',land:'降落',swap:'换电等待'};
const laps=new Map(),segments=[];
let peak=0,low=0,high=100;
for(const r of R){
 const swap=r[15]==='swap',key=swap?0:r[2],last=segments[segments.length-1];
 if(!last||last.key!==key){if(last)last.end=r[0];segments.push({key,start:r[0],end:T})}
 if(swap)continue;
 if(!laps.has(r[1]))laps.set(r[1],[]);
 laps.get(r[1]).push(r);peak=Math.max(peak,r[10]);low=Math.min(low,r[11]);high=Math.max(high,r[11]);
}
for(const [n,a] of laps)$('select').add(new Option('第 '+n+' 趟 · 架次 '+a[0][2],n));
$('headline').textContent=s.model+'　'+fmt(s.target_kg/1000,2)+' 吨任务';
$('desc').textContent=s.laps+' 趟　'+s.sorties+' 架次　'+fmt(s.wh/1000,2)+' kWh';
if(s.over_budget>0){
 $('warn').hidden=false;
 $('warn').textContent='模拟有 '+s.over_budget+' 趟低于预设剩余电量，整日任务尚不能判为可行。'
}
$('seek').max=T;$('end').textContent=clock(T);
$('table').innerHTML='<tr><th>指标</th><th>模型</th><th>实测</th><th>相对偏差</th></tr>'+Object.entries({laps:'趟数',sorties:'架次',s:'作业时长',pp:'SOC 降幅合计（百分点）',wh:'耗电量（kWh）'}).map(([k,title])=>{
 const obs=s['obs_'+k],value=s[k],show=v=>k==='s'?clock(v):k==='wh'?fmt(v/1000,2):fmt(v,k==='pp'?1:0);
 return '<tr><td>'+title+'</td><td>'+show(value)+'</td><td>'+(obs>0?show(obs):'—')+'</td><td>'+(obs>0?fmt((value/obs-1)*100)+'%':'—')+'</td></tr>'
}).join('');
function canvas(id){
 const e=$(id),w=e.clientWidth,h=e.clientHeight,d=Math.min(devicePixelRatio||1,2);
 e.width=w*d;e.height=h*d;
 const c=e.getContext('2d');c.scale(d,d);c.font='12px system-ui';c.lineJoin='round';
 function line(points,color,width=1,dash=[]){c.beginPath();for(const [x,y] of points)c.lineTo(x,y);c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);c.stroke();c.setLineDash([])}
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
  const ground=a.filter(q=>q[15]==='empty_cruise'||q[15]==='descend_pickup').map(q=>[X(along(q)),Y(q[6])]);
  line(ground,'#6e9e86',1.5);c.lineTo(X(d),h-28);c.lineTo(X(0),h-28);c.fillStyle='#deebe1';c.fill()
 }
 label(X(0),h-6,'A 路边');label(X(d),h-6,'B 山场 · '+fmt(d,0)+' m',dark,'right');
 const turn=a.findIndex(q=>q[15]==='lift');
 line(a.slice(turn).map(q=>xy(q)),amber,3);
 line(a.slice(0,turn+1).map(q=>xy(q)),blue,2,[6,5]);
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
   if(!energy)c.fillRect(x,10,dx,23);
   else if(!q.key){c.fillStyle='#e8edeb';c.fillRect(x,16,dx,h-44)}
   if(!energy&&q.key&&dx>23)label(x+dx/2,26,q.key,'white','center');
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
 c.fillStyle=dark;c.fillRect(x-1,6,2,e.clientHeight-(energy?30:28));
 c.beginPath();c.arc(x,6,4,0,Math.PI*2);c.fill();
}
function show(sec){
 t=Math.min(T,Math.max(0,sec));$('time').textContent=clock(t);$('seek').value=t;
 let i=0,j=R.length;
 while(i+1<j){const m=(i+j)>>1;if(R[m][0]<=t+.0001)i=m;else j=m}
 timeline('day');timeline('energy');
 if(active===i)return;
 active=i;
 const r=R[i],a=laps.get(r[1])||laps.values().next().value;
 $('select').value=a[0][1];index=$('select').selectedIndex;
 const swap=r[15]==='swap';
 $('elevation').textContent=swap?'正在换电，保留上一趟的航线。':'机体相对起降点 '+fmt(r[5])+' m　模拟地表 '+fmt(r[6])+' m　离模型地表 '+fmt(r[5]-r[6])+' m';
 const cards=[['阶段',phases[r[15]]||'作业'],['本趟捆重 / kg',swap?'—':fmt(r[13])],['即时载重 / kg',fmt(r[14])],['功率 / kW',fmt(r[10])],['剩余 SOC',swap?'—':fmt(r[11])+'%'],['累计 / kWh',fmt(r[12]/1000,2)]];
 $('metrics').innerHTML=cards.map(([k,v],i)=>'<div><small>'+k+'</small><b '+(i?'':'id="phase"')+'>'+v+'</b></div>').join('');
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
window.onresize=()=>{active=null;show(t)};
const first=laps.values().next().value;
show((first.find(r=>r[15]==='loaded_cruise'&&Math.hypot(r[3],r[4])<=.6*Math.max(...first.map(q=>Math.hypot(q[3],q[4]))))||first[0])[0]);
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", type=Path)
    print(build(parser.parse_args().example))
