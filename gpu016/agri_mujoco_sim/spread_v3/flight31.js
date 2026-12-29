function drawFlat(){
 if(!flat||id('stageCockpit').hidden||!lastFrame)return;
 const c=flat,ctx=c.getContext('2d'),[x,X,y,Y]=CUR_SCENE.bounds_enu;
 c.width=c.clientWidth*devicePixelRatio;c.height=c.clientHeight*devicePixelRatio;
 const scale=Math.min(c.width/(X-x),c.height/(Y-y))*2;
 const ox=c.width/2-(lastFrame.pos[0]-x)*scale,oy=c.height/2-(Y-lastFrame.pos[1])*scale;
 for(const im of [PLAN_IMG,showBund3d&&PLAN_BUND_IMG,edgeImg,heatCanvas])if(im)ctx.drawImage(im,ox,oy,(X-x)*scale,(Y-y)*scale);
 ctx.fillStyle='#ffe260';ctx.beginPath();ctx.arc(c.width/2,c.height/2,9*devicePixelRatio,0,Math.PI*2);ctx.fill();
}
function pauseLabel(){
 id('btnPause').textContent=isPaused?'继续 P':'暂停 P';id('btnPause').setAttribute('aria-pressed',String(isPaused))
}
function launchCockpit(){
 if(!loaded||id('startFlight').disabled)return;
 disconnect();showTab('cockpit');finished=false;lastFrame=null;manualGate=false;isPaused=false;pauseLabel();
 id('btnPause').disabled=true;id('btnGate').disabled=true;
 status('正在连接 16 号机…');
 if(!fall)try{initThree();resizeGL()}catch(e){
   fall=true;glRenderer=null;flat=document.createElement('canvas');id('glWrap').replaceChildren(flat);
   id('cam_top').textContent='兼容俯视';setCam('top');['chase','fpv','orbit'].forEach(k=>id('cam_'+k).disabled=true)
 }
 const ref=selected();curMode=id('cfgMode').value;
 const replay=curMode==='real_replay',manual=curMode==='manual';
 id('slWind').value=id('cfgWind').value;
 id('slDisc').disabled=id('slAuger').disabled=!manual;
 id('rcSticks').hidden=!manual;
 id('btnGhost').disabled=replay;
 id('hudSceneName').textContent='样区 '+CUR_SCENE.scene_id.slice(1,3)+' · '+(replay?(ref.mode==='auto'?'自动实飞':'手动实飞'):manual?'手动练习':curMode==='auto_baseline'?'自动基线':'变速避埂');
 id('hudAirframe').textContent=id('cfgAirframe').value;
 updateModeButtons();updateGateUI();
 const socket=ws=new WebSocket((location.protocol==='https:'?'wss://':'ws://')+location.host+'/ws/sim');
 const failure=()=>{if(ws!==socket)return;disconnect();id('btnPause').disabled=id('btnGate').disabled=true;status('连接中断，本次已停止','重新开飞',launchCockpit)};
 socket.onclose=socket.onerror=failure;
 launchTime=setTimeout(failure,15000);
 socket.onopen=()=>{
 if(socket!==ws)return;
 socket.send(JSON.stringify({type:'start',scene_id:CUR_SCENE.scene_id,airframe:id('cfgAirframe').value,control_mode:curMode,
 swath_m:+id('cfgSwath').value,target_dose:+id('cfgDose').value,wind_ms:+id('cfgWind').value,sim_speed:+id('slSpeed').value,flight_idx:ref.flight_idx,segment:ref.segment}))
 };
 socket.onmessage=ev=>{
 if(socket!==ws)return;
 const f=JSON.parse(ev.data);
 if(f.type==='started'){
   if(!fall)build3DTerrain(CUR_SCENE,f.dnx,f.dny,replay?ref.track_xy:f.wps);
   else{heatCanvas=document.createElement('canvas');heatCanvas.width=depNx=f.dnx;heatCanvas.height=depNy=f.dny;heatCtx=heatCanvas.getContext('2d');heatTex={}}
   ready=true;id('btnPause').disabled=false;id('btnGate').disabled=!manual;
   if(manual)pushManualInput();
   id('slWindVal').textContent=fmt(+id('slWind').value,1,' m/s')
 }else if(f.type==='frame'){
   if(!lastFrame){clearTimeout(launchTime);status('');if(!fall){smoothPos.set(f.pos[0],f.pos[2],-f.pos[1]);glCam.position.copy(smoothPos).add(new THREE.Vector3(-10,6,2))}}
   onFrame(f);if(fall)drawFlat();
   if(f.done){finished=true;id('btnGate').disabled=id('btnPause').disabled=true;clearKeys();status(f.reason+' · 模拟落地 '+fmt(f.ledger.landed_kg,2,' kg'),'再来一次',resetCockpit)}
 }
 }
}
function writeTelemetry(f){
 const r=f.reference;
 id('tAlt').textContent=fmt(r?r[3]:f.pos[2],1,' m');
 id('tSpd').textContent=fmt(f.vxy,1,' m/s');
 id('tDisc').textContent=fmt(f.disc_rpm,0,' rpm');
 id('tAuger').textContent=fmt(f.auger_rpm,0,' rpm');
 id('tFlow').textContent=fmt(f.flow_kg_s,2,' kg/s');
 id('tRem').textContent=fmt(f.remain_kg,2,' kg');
 id('tSoc').textContent=fmt(f.soc_pct,1,'%');
 id('tWidth').textContent=fmt(f.swath_m,1,' m');
 id('tWidthLabel').textContent=r?'记录幅宽':'规划行距';
 id('tAtt').textContent=r?'实飞 · 10 Hz':'倾角 '+fmt(f.tilt_deg,1,'°');
 id('tClock').textContent=fmt(f.t_s,1,' s');
 id('tBundDist').textContent=fmt(f.d_bund_m,1,' m');
 id('refNote').textContent=r?('遥测 · '+(r[12]===1?'手动帧':r[12]===4?'自动帧':'模式未知')+' · '+fmt(f.swath_m,1,' m')+'。模拟落点，缺测跳过 '+f.skipped+' 帧。'):(curMode==='manual'?'手动控量 · 按住方向键移动，空格开关闸。':'自动控量 · 目标 '+id('cfgDose').value+' kg/亩。')+' 切换模式将重新开始。';
 id('lRoad').textContent=fmt(f.ledger.road_kg,2,' kg');
}
