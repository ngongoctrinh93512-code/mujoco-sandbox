/* One T70P episode, three windows. No network or external dependencies. */
(() => {
 const data=window.DUEL_DATA, el=id=>document.getElementById(id), btn=el('duel');
 if(!btn || !data?.rows?.length || !data?.mask?.length)return;
 const windows=[[32,58],[90,134],[151,181]], lime='#e2ff77', cyan='#7eeed9';
 let shown=false, phase='intro', idx=0, rows=[], mine=[], tick=0, play=false, start=0, raf, state=0, initial=0;
 const f=(n,d=1)=>Number.isFinite(n)?n.toFixed(d):'—';
 const base=document.createElement('canvas');base.width=480;base.height=516;
 const a=base.getContext('2d');
 data.mask.forEach((row,y)=>Array.from(row).forEach((s,x)=>{
   a.fillStyle=['#446c4c','#df9c61','#c7be9f','#2c3c40'][Number(s)]||'#2c3c40';
   a.fillRect(x*6,y*6,6,6);
   if(+s===0){a.fillStyle='#9dcd881e';a.fillRect(x*6,y*6,1,6)}
 }));
 function leave(){play=false;shown=false;cancelAnimationFrame(raf);resume()}
 function draw(){
  const board=el('dboard'), g=board.getContext('2d'), record=rows[tick], review=phase==='review';
  g.drawImage(base,0,0);
  const point=r=>[(r[1]+10)*6,(76-r[2])*6],valid=r=>r&&Number.isFinite(r[1])&&Number.isFinite(r[2]);
  for(let j=1;j<=tick;j++)if(valid(rows[j-1])&&valid(rows[j])){
   g.strokeStyle=mine[j]===1?lime:'#ffffffc9';g.lineWidth=mine[j]===1?6:2;
   g.beginPath();g.moveTo(...point(rows[j-1]));g.lineTo(...point(rows[j]));g.stroke()
  }
  if(valid(record)){
   const [x,y]=point(record);
   g.fillStyle=state?lime:'#fff';g.strokeStyle='#102622';g.lineWidth=4;g.beginPath();g.arc(x,y,10,0,2*Math.PI);g.fill();g.stroke()
  }
  g.fillStyle='#132e2be0';g.fillRect(10,10,111,36);g.fillStyle='white';g.font='20px sans-serif';g.fillText('↑ 北　10 m',16,34);g.fillRect(59,40,60,3);
  el('dtime').textContent=f(record[0])+' s';
  el('dspeed').textContent=f(record[3])+' m/s';
  el('dgate').textContent=state?'开闸':'关闸';el('dgate').style.color=state?lime:'#ddd';
  el('dprogress').style.width=(100*tick/(rows.length-1))+'%';
  if(phase==='challenge')el('dtoggle').textContent=state?'关闸　空格':'开闸　空格';
  if(review){
   el('dseek').value=tick;
   el('dobs').textContent=record[4]==null?'缺测':record[4]?'开闸':'关闸';
   [5,6,7,8,9].forEach((k,i)=>el('dm'+i).textContent=f(record[k],i<2?0:2));
   let c=el('dline'),b=c.getContext('2d');
   b.clearRect(0,0,c.width,c.height);b.font='bold 23px sans-serif';
   for(let j=0;j<2;j++){
    let y=j*44;
    b.fillStyle=j?cyan:lime;b.fillText(j?'实测':'玩家',0,y+28);
    const size=(c.width-70)/rows.length;
    for(let i=0;i<rows.length;i++){
     const gate=j?rows[i][4]:mine[i];
     b.fillStyle=gate==null?'#6d6e72':gate?(j?cyan:lime):'#385550';
     b.fillRect(70+i*size,y+6,size+.5,26)
    }
   }
   b.fillStyle='#fff';b.fillRect(70+tick*(c.width-70)/rows.length,0,2,84)
  }
 }
 function score(){
  const obs=rows.map(r=>r[4]), valid=(v)=>v===0||v===1;
  function events(vals,d){
   let e=[];
   for(let i=1;i<vals.length;i++)if(valid(obs[i])&&valid(obs[i-1])&&valid(vals[i-1])&&vals[i]===d&&vals[i-1]!==d)e.push(Math.round(rows[i][0]*10));
   return e
  }
  let hit=0,den=0,count=0,delay=0;
  // Monotone sequence assignment by direction: maximize matches, then minimize absolute time error.
  for(let direction of [0,1]){
   let A=events(obs,direction),B=events(mine,direction);den+=A.length;count+=B.length;
   let prev=Array(B.length+1).fill([0,0]);
   for(let x of A){
    let cur=[[0,0]];
    B.forEach((y,j)=>{
     let options=[cur[j],prev[j+1]],gap=Math.abs(x-y);
     if(gap<=5)options.push([prev[j][0]+1,prev[j][1]+gap]);
     cur.push(options.sort((a,b)=>b[0]-a[0]||a[1]-b[1])[0])
    });prev=cur
   }
   hit+=prev[B.length][0];delay+=prev[B.length][1]
  }
  let n=obs.filter(valid).length,ok=obs.filter((v,i)=>valid(v)&&mine[i]===v).length;
  return '<div class="split">事件命中 <b class="limeText">'+hit+' / '+den+'</b>　多按 '+(count-hit)+'　漏按 '+(den-hit)+'</div><div class="small">逐帧一致 '+(n?f(100*ok/n)+'%':'—')+'　命中时间绝对误差均值 '+(hit?f(delay/10/hit,2)+' s':'—')+'</div>'
 }
 function update(now){
  if(!shown||!play)return;
  const until=Math.min(rows.length-1,Math.floor((now-start)/100));
  if(until>tick){
   while(tick<until){
    tick++;
    if(phase==='challenge')mine[tick]=state;else state=mine[tick]
   }
   draw()
  }
  if(tick===rows.length-1){
   play=false;
   if(phase==='challenge'){phase='review';screen()}else el('dplay').textContent='从头回看';
   return
  }
  raf=requestAnimationFrame(update)
 }
 function run(){
  cancelAnimationFrame(raf);
  if(play){play=false;el('dplay').textContent='继续';return}
  if(tick===rows.length-1){tick=0;state=mine[0];draw()}
  start=performance.now()-100*tick;play=true;
  el('dplay').textContent='暂停';raf=requestAnimationFrame(update)
 }
 function toggle(){
  if(phase!=='challenge'||!play)return;
  // Each command changes the state sampled at the next 100 ms tick.
  const idx=Math.min(rows.length-1,Math.floor((performance.now()-start)/100));
  while(tick<idx)mine[++tick]=state;
  state=1-state;draw()
 }
 function select(i){
  cancelAnimationFrame(raf);play=false;idx=i;phase='intro';tick=0;
  rows=data.rows.filter(r=>r[0]>=windows[idx][0]-1e-6&&r[0]<=windows[idx][1]+1e-6);
  if(rows.length<2){modal('片段缺失','本段数据不足。',[['返回',leave]]);return}
  initial=Number(rows[0][4]===1);state=initial;mine=[initial];screen()
 }
 function begin(){tick=0;state=initial;mine=[initial];phase='challenge';screen();run()}
 function screen(){
  let review=phase==='review', intro=phase==='intro', seg=windows[idx];
  let html='<div class="small">T70P　·　手动标记　·　'+seg[0]+'–'+seg[1]+' 秒</div>';
  if(intro)html+='<div class="row">'+windows.map(([s,e],i)=>'<button id="ds'+i+'" style="padding:0 6px" class="'+(idx===i?'lime':'')+'">'+s+'–'+e+' s</button>').join('')+'</div>';
  if(review)html+=score();
  html+='<div style="display:flex;align-items:center;gap:14px;margin:12px 0"><canvas id="dboard" width="480" height="516" style="width:52%;border-radius:9px;max-height:31dvh;object-fit:contain;background:#1a3934"></canvas><div style="flex:1;line-height:1.8"><div class="small">实飞时刻</div><b id="dtime"></b><div class="small">地速</div><b id="dspeed"></b><div class="small">玩家</div><b id="dgate"></b>'+(review?'<div class="small">实测状态</div><b class="cyan" id="dobs"></b>':'')+'</div></div><div class="meter"><div id="dprogress"></div></div>';
  if(intro)html+='<p>飞机跟随实飞轨迹。起点闸门同步，之后由你判断开关。空格或点按操作，P 暂停。同方向且相差不超过 0.5 秒的切换一对一计分。</p><div class="small">橙色为遥感预测田埂，浅灰为道路，深灰为未知，绿色为其余区域。平台标记为手动，可能有辅助，无摇杆信号。挑战对照记录，不代表最佳操作。</div>';
  else if(review){
   html+='<canvas id="dline" width="800" height="88" style="width:100%"></canvas><input id="dseek" type="range" min="0" max="'+(rows.length-1)+'" aria-label="回看时刻"><div class="small">亮色为开闸，暗色为关闸。拖动查看实测读数。</div><div style="display:grid;grid-template-columns:repeat(3,1fr);gap:5px;margin-top:6px">'+['绞龙代理 rpm','甩盘 rpm','雷达高 m','余料 kg','行距 m'].map((s,i)=>'<div><div class="small">'+s+'</div><b id="dm'+i+'"></b></div>').join('')+'<button id="dplay" style="padding:0 6px">回看</button></div>'
  }else html+='<div class="row"><button id="dplay">暂停</button><button class="lime" id="dtoggle" style="flex:2"></button></div>';
  modal(review?'微操复盘':'微操挑战',html,intro?[['返回练习',leave],['开始跟飞',begin]]:review?[['返回',leave],['换段',()=>select((idx+1)%3)],['重试',begin]]:[['退出挑战',leave],['重新选段',()=>select(idx)]]);
  if(intro)windows.forEach((_,i)=>el('ds'+i).onclick=()=>select(i));
  else{
   el('dplay').onclick=run;
   if(review)el('dseek').oninput=e=>{if(play)run();tick=+e.target.value;state=mine[tick];draw()};
   else el('dtoggle').onclick=toggle
  }
  draw()
 }
 btn.hidden=false;btn.onclick=()=>{shown=true;select(0)};
 window.addEventListener('keydown',e=>{
  if(!shown)return;
  e.stopImmediatePropagation();
  if(['Escape','Space','KeyP'].includes(e.code)){
   e.preventDefault();if(e.repeat)return;
   if(e.code==='Escape')leave();else if(phase==='intro'&&e.code==='Space')begin();
   else if(phase!=='intro'&&(e.code==='KeyP'||phase==='review'))run();else toggle()
  }
 },true);
 window.addEventListener('blur',()=>{if(shown&&play)run()})
})();
