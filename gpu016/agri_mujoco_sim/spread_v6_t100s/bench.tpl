<!doctype html><html lang="zh-CN"><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>边行试算 · T100S</title>
<style>
*{box-sizing:border-box}body{background:#f1f4f0;margin:auto;padding:24px 4%;max-width:1250px;font:15px/1.6 system-ui,sans-serif;color:#143c36;font-variant-numeric:tabular-nums}a{color:#166755}nav,header{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px}h1{font-size:30px;margin:8px 0}h2{font-size:17px;margin:0 0 12px}section,form{background:white;border-radius:15px;border:1px solid #dce6df;padding:19px;min-width:0}main{display:grid;grid-template-columns:310px 1fr;gap:15px;margin-top:17px}form,.cards{display:grid;grid-template-columns:1fr 1fr;gap:13px;align-content:start}form b,form small{grid-column:1/-1}label{display:block;font-size:13px;min-width:0}input,select,button{font:inherit;font-size:15px;color:inherit;background:#fcfdfa;border:1px solid #cbd8cf;padding:7px;border-radius:7px;width:100%;margin-top:4px}button{cursor:pointer;background:#e5f1eb}small,p{color:#4e6d65}p{margin:9px 0 0}.cards{grid-template-columns:repeat(3,1fr);margin-bottom:20px}.cards div{padding:12px;border-radius:10px;background:#e7f4ec}.cards div:nth-child(2),.cards div:nth-child(3){background:#faf0e0}.cards strong{font-size:25px;display:block}svg{display:block;width:100%;font:14px system-ui;fill:#2d514b}aside{margin-top:14px;padding:10px 13px;background:#fff3e2;border-left:3px solid #c66d37}#err{color:#963907}footer{margin-top:16px;overflow-wrap:anywhere;font-size:12px} @media(max-width:820px){main{grid-template-columns:1fr}body{padding:14px}form{grid-template-columns:repeat(3,1fr)}.cards{gap:6px}.cards div{padding:8px;font-size:12px}.cards strong{font-size:19px}section{padding:12px}}@media(max-width:450px){form{grid-template-columns:repeat(2,1fr)}}
</style>
<nav><strong>建瓯  /  T100S  /  单趟模型</strong><a href="field_web/index.html">切到地图驾驶舱 ↗</a><a href="T100S_V6.html">结构与验证 ↗</a></nav>
<header><h1>边行离田埂多远？</h1><span>PRE-FIELD_READY · 离线试算</span></header>
<aside>仅看稳定直线飞行的一侧。近轴单路落料为假设，箱型与横向偏态待实测。请先核实机头方向与风向，勿把这里的偏移直接用作飞行指令。</aside>
<main><form onsubmit="return false" id="cfg">
<label>肥料<select id="mat"><option value="0">尿素</option><option value="1">复合肥</option></select></label>
<label>目标 · 公斤/亩<select id="dose"><option>20</option><option>40</option></select></label>
<label>高度 · 米<input type=number id="h" min=2 max=15 step=any value=3.5 required></label>
<label>甩盘 · rpm<select id="rpm"></select></label>
<label>速度 · 米/秒<input type=number id="v" min=1 max=7 step=any value=6 required></label>
<label>行距 · 米<input type=number id="gap" min=1 max=15 step=any value=5 required></label>
<label>田埂位于<select id="side"><option value="1">机头右侧</option><option value="-1">机头左侧</option></select></label>
<label>埂宽 · 米<input type=number id="b" min=0.05 max=10 step=any value=1 required></label>
<label>航线距埂内沿 · 米<input type=number id="off" min=0 max=20 step=any value=3 required></label>
<label>横风 · 米/秒<input type=number id="wind" min=-6 max=6 step=any value=0 required></label>
<small>横风按距地 10 米处计，正数向机头右侧吹。</small>
<b>可选 · 绞龙试排称重</b>
<label>净重 · 公斤<input type=number id="mass" min=.001 step=any placeholder="未填按目标"></label>
<label>时长 · 秒<input type=number id="sec" min=.01 step=any placeholder="与净重同填"></label>
<button type=button id="clear">清除试排</button><button type=button id="restore">恢复示例</button></form>
<section><div id="err" role=status></div><div id="panel"><div id="stats" class=cards></div><h2>横向落肥　<span style="color:#b96122">橙色为埂</span></h2>
<svg id="chart" viewBox="0 0 700 248" role=img aria-label="落肥质量横向直方图"></svg>
<p id="caption"></p><p id="diff"></p><p>绿柱为田内，橙柱落在选定田埂，灰柱越过田埂。下方刻度以航线为零点，左负右正，每柱 0.5 米。另一侧视为无限延伸的田地。</p>
<p>田内落肥多不代表均匀。越往田里移，贴埂的一排越可能漏施。请结合地图页的漏施与过施一起看。效率只计直线覆盖，不含转弯、装肥和换电。</p></div></section></main>
<footer>按相邻流量工况的质量分布插值。恒速平飞，500 Hz 颗粒推进，风廓线、下洗、一次弹跳及滚动均沿用 V6 假设。样本摘要 __SHA__</footer>
<script>
const C=__CFG__,S=new Float32Array(Uint8Array.from(atob('__BANK__'),c=>c.charCodeAt(0)).buffer),el=k=>document.getElementById(k),n=k=>+el(k).value
el('rpm').innerHTML=C.rpm.map(r=>'<option>'+r+'</option>').join('');el('rpm').value=900
const winds=Float64Array.from({length:12001},(_,j)=>Math.pow(Math.max(.05,.005*j)/10,.18))
let last='',cache
function fly(H,V,W,Q,K,J){
 let data=[],u=C.Q.findIndex(a=>a>=Q),l=Math.max(0,u-1),f=l===u?1:(Q-C.Q[l])/(C.Q[u]-C.Q[l]),dt=.002
 for(const [q,wt] of [[l,1-f],[u,f]]){
 if(wt<1e-12)continue
 let base=((K*5+q)*4+J)*7168
 for(let i=base;i<base+7168;i+=7){
 let x=S[i],y=S[i+1],z=S[i+2]+H,vx=S[i+3]+V,vy=S[i+4],vz=S[i+5],d=S[i+6],k=.75*1.225/(C.density_kg_m3[K]*d),hop=0
 for(let j=0;j<4000;j++){
 let w=winds[Math.min(12000,Math.floor(z*200))],dx=x-V*dt*j,drop=Math.max(0,H-z),r=1.3+.12*drop,a=1+(dx*dx+y*y)/(r*r),u=vx,v=vy+w*W,s=vz+4/(a*a*(1+.15*drop)),spd=Math.sqrt(u*u+v*v+s*s),re=Math.max(.001,1.225*d*spd/1.81e-5),drag=k*(re>1000?.44:24/re*(1+.15*Math.pow(re,.687)))*spd
 vx-=drag*u*dt;vy-=drag*v*dt;vz-=(C.gravity_m_s2+drag*s)*dt
 let delta=z+vz*dt<=0?-z/vz:dt
 x+=vx*delta;y+=vy*delta;z+=vz*delta
 if(delta<dt||z<=0){
 if(hop++===0&&-vz>.4){z=0;vx*=.24;vy*=.24;vz*=-.12;continue}
 y+=.0144*Math.hypot(vx,vy)/(2*.42*C.gravity_m_s2)*vy;data.push([-y,wt/1024]);break
 }
 }
 }}
 if(Math.abs(data.reduce((t,a)=>t+a[1],0)-1)>1e-8)throw Error('质量账异常')
 return data.sort((a,b)=>a[0]-b[0])
}
function calc(){
 el('panel').hidden=true;el('err').textContent=''
 let V=n('v'),H=n('h'),D=n('gap'),B=n('b'),A=n('off'),K=n('mat'),W=n('wind'),side=n('side'),J=C.rpm.indexOf(n('rpm'))
 if(!el('cfg').checkValidity()||!!n('mass')!==!!n('sec')){el('err').textContent='请核对输入范围。试排净重与时间须同时填写或同时留空。';return}
 let Q=n('mass')?n('mass')/n('sec'):n('dose')*V*D*3/2000
 if(Q<C.Q[0]||Q>C.Q.at(-1)){el('err').textContent='所需流量 '+Q.toFixed(3)+' kg/s，超出 '+C.Q[0]+'–'+C.Q.at(-1)+' kg/s 响应域，暂停估算。';return}
 let key=JSON.stringify([H,V,W,Q,K,J]);if(key!==last){cache=fly(H,V,W,Q,K,J);last=key}
 let t=0,prev=0,x0=cache[0][0],lo,hi,centroid=0,right=0,R=Math.ceil(Math.max(Math.abs(x0),cache.at(-1)[0],A+B)/5)*5
 let hist=Array.from({length:R*4},()=>[0,0,0])
 for(let [x,m] of cache){
 let p=t+m/2
 if(prev<=.05&&p>=.05)lo=x0+(x-x0)*(.05-prev)/(p-prev)
 if(prev<=.95&&p>=.95)hi=x0+(x-x0)*(.95-prev)/(p-prev)
 prev=p;t+=m;x0=x;centroid+=m*x;if(x>0)right+=m
 hist[Math.min(hist.length-1,Math.floor((x+R)*2))][x*side<A?0:x*side<A+B?1:2]+=m
 }
 const sums=hist.reduce((a,h)=>a.map((u,i)=>u+h[i]),[0,0,0]),pct=v=>(v*100).toFixed(1)+'%'
 let list=[['这一侧田内',pct(sums[0])],['落到田埂',pct(sums[1])],['越过田埂',pct(sums[2])],['供料 kg/s',Q.toFixed(2)],['折算公斤/亩',(Q*2000/3/V/D).toFixed(1)],['亩/小时 · 理论',(5.4*V*D).toFixed(0)]]
 el('stats').innerHTML=list.map(([k,v])=>'<div>'+k+'<strong>'+v+'</strong></div>').join('')
 let mx=Math.max(...hist.map(a=>a[0]+a[1]+a[2])),X=y=>350+y*315/R
 let svg='<rect fill="#fae7d1" x="'+X(side>0?A:-A-B)+'" y="23" width="'+B*315/R+'" height="181"/><path d="M35 204H665 M350 20V204" stroke="#8ba398" stroke-dasharray="4 3"/>'
 hist.forEach((a,i)=>{let y=204;a.forEach((v,j)=>{let h=v*165/mx;y-=h;svg+='<rect x="'+(35+i*630/hist.length)+'" y="'+y+'" height="'+h+'" width="'+(630/hist.length-.7)+'" fill="'+['#1c8270','#c76623','#94a49d'][j]+'"/>'})})
 for(let i=-R;i<=R;i+=5)svg+='<text text-anchor="middle" x="'+X(i)+'" y="226">'+i+' m</text>'
 el('chart').innerHTML=svg+'<text x="34" y="16">最高柱 '+pct(mx)+'</text>'
 el('caption').textContent='单趟 W90 为 '+(hi-lo).toFixed(2)+' 米，右侧占 '+pct(right)+'，质心偏'+(centroid<0?'左 ':'右 ')+Math.abs(centroid).toFixed(2)+' 米。'
 el('diff').textContent='把这一趟往田里移 0.5 米，落上田埂及越埂的合计比例将从 '+pct(sums[1]+sums[2])+' 变为 '+pct(cache.reduce((u,[x,m])=>u+(x*side>=A+.5?m:0),0))+'。'
 el('panel').hidden=false
}
function clearTrial(){el('mass').value=el('sec').value=''}
el('cfg').oninput=e=>{if(e.target.id==='mat')clearTrial();calc()};el('clear').onclick=()=>{clearTrial();calc()};el('restore').onclick=()=>{el('cfg').reset();el('rpm').value=900;calc()};calc()
</script></html>
