const id=s=>document.getElementById(s), fmt=(v,n=1,u='')=>Number.isFinite(v)?v.toFixed(n)+u:'—';
let profiles={},edgeImg,seq=0,routeSeq=0,timer,loaded=false,fall=false,flat,finished=false,ready=false,launchTime,routeReady=false;
function getJSON(url){return fetch(url,{signal:AbortSignal.timeout(18000)}).then(r=>{if(!r.ok)throw Error(r.status);return r.json()})}
function status(text,action,fn,where='notice'){
 const b=id(where);b.hidden=!text;b.textContent=text||'';
 if(action){let x=document.createElement('button');x.textContent=action;x.onclick=fn;b.append(x)}
}
function clearKeys(){keysHeld.clear();document.querySelectorAll('.held').forEach(x=>x.classList.remove('held'))}
function disconnect(){
 clearKeys(); ready=false;clearTimeout(launchTime);
 if(ws){const old=ws;ws=null;old.close()}
}
function switchTab(t){
 if(t==='cockpit'){if(id('stageCockpit').hidden)launchCockpit();return}
 disconnect();showTab(t);
 if(t==='plan')requestAnimationFrame(drawPlanMap);
 if(t==='bench')loadBenchmarks().catch(()=>{id('benchRoot').textContent='验收数据未连接，请稍后重试。';benchLoaded=false});
}
function showTab(t){
 for(const name of ['Plan','Cockpit','Bench']){
 const on=name.toLowerCase()===t;id('stage'+name).hidden=!on;id('tab'+name).setAttribute('aria-pressed',String(on))
 }
}
function lock(){id('startFlight').disabled=id('tabCockpit').disabled=!loaded||(!routeReady&&id('cfgMode').value!=='real_replay')}
async function initApp(){
 lock();initPlanEvents();
 try{
 const [h,s]=await Promise.all([getJSON('/api/health'),getJSON('/api/scenes')]);
 profiles=h.profiles;SCENES=s.scenes;id('srvStatus').textContent='16 号机在线 · '+SCENES.length+' 个样区';
 id('sceneSelect').replaceChildren(...SCENES.map(m=>new Option(m.title+' · '+m.field_area_mu+' 亩',m.scene_id)));
 await loadSelectedScene()
 }catch(e){id('srvStatus').textContent='服务器未连接';status('暂时无法读取 16 号机','重试',()=>location.reload(),'loading')}
}
function readImg(url){const im=new Image();im.src=url;return im.decode().then(()=>im)}
async function loadSelectedScene(){
 const request=++seq,sid=id('sceneSelect').value;routeSeq++;clearTimeout(timer);loaded=false;routeReady=false;lock();status('正在加载卫星影像和实飞数据…',null,null,'loading');
 try{
 const p='/api/scene/'+sid+'/';
 const [b,im,ov,edge]=await Promise.all([getJSON(p+'bundle'),readImg(p+'ortho.jpg'),readImg(p+'bund_overlay.png'),readImg(p+'edge.png')]);
 if(request!==seq)return;
 CUR_BUNDLE=b;CUR_SCENE=b.meta;PLAN_IMG=im;PLAN_BUND_IMG=ov;edgeImg=edge;
 const m=b.meta;id('scTitle').textContent=m.title;id('scDate').textContent=m.work_date;id('scArea').textContent=m.field_area_mu+' 亩';id('scBund').textContent=m.bund_share_pct+'%';id('scFlights').textContent=m.n_real_flights+' 架次';
 id('cfgAirframe').value=m.airframe;
 const fl=id('cfgFlightIdx');fl.replaceChildren(...b.real_flights.map((f,i)=>new Option('#'+(f.flight_idx+1)+' · '+(f.mode==='manual'?'手动':'自动')+' · '+f.start.toFixed(1)+'–'+f.stop.toFixed(1)+'s',i)));
 fl.value=String(b.real_flights.findIndex(f=>f.active===Math.max(...b.real_flights.map(q=>q.active))));
 loaded=true;status('',null,null,'loading');resetMapView();profileChanged();
 }catch(e){if(request===seq)status('本样区加载失败','重试',loadSelectedScene,'loading')}
}
function selected(){return CUR_BUNDLE?.real_flights[+id('cfgFlightIdx').value]}
function profileChanged(){
 if(!loaded)return;
 const type=id('cfgAirframe').value,mode=id('cfgMode').value;
 const m=profiles[type+'_'+(mode==='manual'?'manual':'auto')];
 const manual=profiles[type+'_manual'];
 id('slDisc').value=Math.round(manual.med_disc_rpm);id('slAuger').value=Math.round(manual.med_auger_rpm);
 onManualSlider();id('cfgSwath').value=m.med_swath_set_m;
 const replay=mode==='real_replay';
 id('cfgAirframe').disabled=id('cfgSwath').disabled=replay;
 if(replay){id('cfgAirframe').value=selected().drone_type;id('cfgSwath').value=selected().swath_m||m.med_swath_set_m}
 id('chkAuto').checked=!replay;id('chkReal').checked=mode==='manual'||replay;
 refreshRoute();referenceNote()
}
function referenceNote(){
 if(!loaded)return;const f=selected();const replay=id('cfgMode').value==='real_replay';
 const m=profiles[id('cfgAirframe').value+'_'+(id('cfgMode').value==='manual'?'manual':'auto')];
 id('scCfWrap').innerHTML='<strong>'+f.drone_type+' · '+(f.mode==='auto'?'自动':'手动')+' · 第 '+(f.flight_idx+1)+' 架次</strong><div class="reading"><span>记录幅宽<b>'+fmt(f.swath_m,1,' m')+'</b></span><span>片段<b>'+f.n_points+' 帧</b></span><span>开闸<b>'+fmt(f.active/10,1,' s')+'</b></span><span>实飞时段<b>'+Math.round(f.start)+'–'+Math.round(f.stop)+' s</b></span></div>'+(replay?'回放按 10 Hz 播放当前连续片段，仪表读取遥测，颗粒落点由模型估算。':'相同机型、模式的参考中位数为盘速 '+Math.round(m.med_disc_rpm)+' rpm，绞龙 '+Math.round(m.med_auger_rpm)+' rpm，高度 '+fmt(m.med_radar_h_m)+' m。')+'<div style="margin-top:8px">记录幅宽与实际航距可能不同。边界按开闸轨迹和幅宽重建，橙红色为田埂预测。</div>';
 drawPlanMap()
}
function refreshRoute(){
 const n=++routeSeq;clearTimeout(timer);if(!loaded)return;
 const w=+id('cfgSwath').value;id('lblSwath').textContent=w.toFixed(1);routeReady=false;lock();CUR_BUNDLE.auto_route=[];drawPlanMap();
 timer=setTimeout(async()=>{
 try{
 const pts=await getJSON('/api/scene/'+CUR_SCENE.scene_id+'/route?swath_m='+w);
 if(n!==routeSeq)return;CUR_BUNDLE.auto_route=pts;routeReady=pts.length>1;id('routeInfo').textContent=w.toFixed(1)+' m · '+pts.length/2+' 段';lock();drawPlanMap()
 }catch(e){if(n===routeSeq)status('航线计算失败','重试',()=>{status('',null,null,'loading');refreshRoute()},'loading')}
 },100)
}
function zoom(v){planCam.scale=Math.max(.6,Math.min(8,planCam.scale*v));drawPlanMap()}
function initPlanEvents(){
 id('cfgSwath').addEventListener('input',refreshRoute);
 id('cfgAirframe').onchange=id('cfgMode').onchange=profileChanged;
 id('cfgFlightIdx').onchange=()=>{if(id('cfgMode').value==='real_replay')profileChanged();else referenceNote()};
 const c=id('planCanvas');c.onwheel=e=>{e.preventDefault();zoom(e.deltaY<0?1.15:1/1.15)};
 const points=new Map();
 c.onpointerdown=e=>{c.setPointerCapture(e.pointerId);points.set(e.pointerId,e)};
 c.onlostpointercapture=c.onpointercancel=c.onpointerup=e=>points.delete(e.pointerId);
 c.onpointermove=e=>{const a=points.get(e.pointerId);if(!a)return;
 if(points.size===1){planCam.ox+=e.clientX-a.clientX;planCam.oy+=e.clientY-a.clientY;drawPlanMap()}
 if(points.size===2){const b=[...points.values()].find(i=>i!==a);const dist=p=>Math.hypot(p.clientX-b.clientX,p.clientY-b.clientY);zoom(dist(e)/Math.max(1,dist(a)))}
 points.set(e.pointerId,e)};
 new ResizeObserver(()=>{drawPlanMap();resizeGL()}).observe(id('stagePlan'));
 new ResizeObserver(()=>{if(fall)drawFlat();else resizeGL()}).observe(id('glWrap'))
}
