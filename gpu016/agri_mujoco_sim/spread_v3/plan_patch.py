from pathlib import Path
import re
s=Path('static/spread_rc_3d.html').read_text()
def sub(a,b):
 global s
 assert a in s,a
 s=s.replace(a,b)
def sec(a,b,new):
 global s
 i=s.index(a);j=s.index(b,i);s=s[:i]+new+s[j:]
def insert(a,b):sub(a,b+a)
insert('</style>',Path('cockpit.css').read_text()+Path('planner.css').read_text())
sec('    <span>Agri-Spread V3','  </div>', '''    <svg viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="1.7" stroke-linecap="round"><path d="M3 5h18L3 12h18L3 19h18"/><circle cx="20" cy="5" r="2" fill="#b4f388"/></svg><span>田埂飞手</span><span class="badge">Agri-Spread 3.1</span>
''')
sub('1. 真实地块与规划','地块规划');sub('2. 3D RC Plus 驾驶舱','3D 驾驶舱');sub('3. 物理校准与 IRL 验收','仿真验收')
sub('Agri-Spread V3 · 真实地块 3D MuJoCo 撒肥数字孪生','田埂飞手 · Agri-Spread 3.1')
insert('      <div id="mapLayers"', '''      <div id="loading">加载中…</div><div id="zoom"><button aria-label="放大" onclick="zoom(1.25)">+</button><button aria-label="缩小" onclick="zoom(.8)">−</button></div>
      <button id="layerToggle" onclick="document.getElementById('mapLayers').classList.toggle('show')">图层</button>
''')
sub('mix_pseudo 田埂/道路','田埂与道路');sub('真实 10 Hz 实飞轨迹','实飞轨迹');sub('自动规划往返航线','航线 <span id="routeInfo"></span>');sub('地块外包边界','作业带边界')
sub('真实 10 Hz 实飞','实飞');sub('自动往返航线','规划');sub('样区面积','作业带');sub('真实田埂占比','预测埂占比');sub('真实10Hz架次','实飞记录')
sub('仿真配置（真 500 Hz MuJoCo）','飞行设置 · MuJoCo 500 Hz');sub('进入 3D RC Plus 驾驶舱开飞 →','进入 3D 驾驶舱　→')
sub('onclick="launchCockpit()"','id="startFlight" disabled onclick="launchCockpit()"')
sec('              <option value="manual">','            </select>', '''              <option value="manual">手动飞行</option>
              <option value="auto_baseline">自动基线</option>
              <option value="v3_avoid">变速避埂</option>
              <option value="real_replay">实飞回放</option>
''')
sub('本样区 500 Hz 工作日并集反事实对照','实飞参照 · 10 Hz')
sub('实飞参照架次','参照架次与片段');sub('min="4.5" max="8.5"','min="3.5" max="10"')
sub('id="slDisc" min="400" max="1300" step="25"','id="slDisc" min="400" max="1300" step="1"')
sub('id="slAuger" min="25" max="300" step="5"','id="slAuger" min="25" max="300" step="1"')
sub('🎮 全手动','手动');sub('🤖 自动基线','自动基线');sub('✨ V3 避埂','变速避埂');sub('📼 实飞回放','实飞回放')
sub('机头FPV','机头');sub('幽灵机','实飞参照');sub('重置/满料','重开');sub('撒肥闸门','闸门');sub('R/F 调高','R/F 升降')
sub('    <div class="rc-telemetry">','''    <div class="rc-telemetry"><div class="tele-item"><small id="tWidthLabel">规划行距</small><b id="tWidth">—</b></div>''')
insert('    <div style="display:flex;justify-content:space-between;font-size:11px;color:#b8d7ce">','    <div id="refNote"></div>')
sub('<div id="glWrap"></div>','<div id="glWrap"></div><div id="notice" role="status" hidden></div>')
sub('落田有效率','落田占比');sub('落埂浪费','模拟落埂');sub('已撒总量','模拟撒出');sub('浪费折算','非田区折算¹');sub('达标覆盖率(≥50%)','≥半量覆盖')
sub('热图：','¹ 按 3.4 元/kg 估算<br>热图　');sub('区外漂失','带外占比');sub('距最近田埂','距埂或路')
insert('    <div class="ledger-row"><span>带外占比', '    <div class="ledger-row"><span>模拟落路</span><b id="lRoad">—</b></div>\n')
sec('// ---- Tab Switching','function drawPlanMap()',Path('frontend31.js').read_text()+'''
function resetMapView(){planCam.scale=1;planCam.ox=planCam.oy=0;drawPlanMap()}
''')
sub("  ctx.drawImage(PLAN_IMG, x0, y0, wPx, hPx);","""  ctx.save();ctx.beginPath();ctx.rect(x0,y0,wPx,hPx);ctx.clip();
  ctx.drawImage(PLAN_IMG, x0, y0, wPx, hPx);""")
sec("  if (document.getElementById('chkPoly')","  if (document.getElementById('chkReal')","""  if(id('chkPoly').checked)ctx.drawImage(edgeImg,x0,y0,wPx,hPx);
""")
sub('CUR_BUNDLE.real_flights.forEach(f => {','CUR_BUNDLE.real_flights.forEach((f,k) => {\n      const highlight=k===+id("cfgFlightIdx").value;')
sub('ctx.lineWidth = 1.6;', 'ctx.lineWidth = highlight?2.6:1.25;')
sub("pts[i][2] ? '#38d9c0dd' : '#ffffff44'","pts[i][2]&&pts[i-1][2] ? (highlight?'#60ffeb':'#28dfc081') : (highlight?'#ffffff80':'#ffffff12')")
sub("ctx.strokeStyle = wps[i][2] ? '#ffe066ee' : '#ffe06655';","ctx.setLineDash(wps[i][2]?[]:[3,5]);ctx.strokeStyle = wps[i][2] ? '#ffe066ee' : '#ffe0666a';")
sub('}\n\n// ==================== STAGE 2: THREE','''  ctx.restore();
  const length=20*sc;
  if(length<r.width*.45){ctx.fillStyle='#10221ecc';ctx.fillRect(r.width-length-31,r.height-48,length+22,35);ctx.fillStyle='#fff';ctx.font='12px sans-serif';ctx.fillText('20 m',r.width-length-21,r.height-31);ctx.fillRect(r.width-length-20,r.height-25,length,2)}
}

// ==================== STAGE 2: THREE''')
sec('function launchCockpit(){','function onFrame(f){',Path('flight31.js').read_text())
sec('  // Update HUD readings','  const rpct =','  writeTelemetry(f);\n')
sub("rpct.toFixed(0) + '%'","f.remain_kg==null?'—':rpct.toFixed(0) + '%'")
sub("L.crop_eff_pct.toFixed(1) + '%'","L.landed_kg>.05?L.crop_eff_pct.toFixed(1) + '%':'—'")
sec('    gb.innerHTML =','\n  }',"""    gb.innerHTML=(f.reference?'记录':'自动')+' · '+(f.gate_on?'开闸':'关闸');""")
sub('smoothPos = new THREE.Vector3(0, 4, 0), smoothEuler = new THREE.Vector3(0, 0, 0)','smoothPos = null')
sub('  glScene = new THREE.Scene();','  smoothPos=new THREE.Vector3();glScene = new THREE.Scene();')
sub("Math.min(devicePixelRatio, 2)","Math.min(devicePixelRatio, 1.6)")
sub('glScene.add(cloudPts);','cloudPts.frustumCulled=false;glScene.add(cloudPts);')
sub('if (m) glScene.remove(m);','if(m){glScene.remove(m);m.geometry.dispose();m.material.map?.dispose();m.material.dispose()}')
sec('  const orthoTex = loader.load','  orthoTex.minFilter','  const orthoTex = new THREE.Texture(PLAN_IMG); orthoTex.needsUpdate=true;\n')
sec('  const bundTex = loader.load','  bundMesh3d =','  const bundTex=new THREE.Texture(PLAN_BUND_IMG);bundTex.needsUpdate=true;\n')
sub('    const pts = wps.map(([x, y]) => new THREE.Vector3(x, 0.35, -y));','''    const pts=[];for(let i=1;i<wps.length;i++){if(wps[i][2])for(const [x,y] of [wps[i-1],wps[i]])pts.push(new THREE.Vector3(x,.26,-y))}''')
sub('new THREE.Line(lg,','new THREE.LineSegments(lg,')
sub("el.addEventListener('mousedown', e => { orbitDrag","el.addEventListener('pointerdown', e => {el.setPointerCapture(e.pointerId); orbitDrag")
sub("window.addEventListener('mouseup', () => orbitDrag = false);","el.addEventListener('lostpointercapture', () => orbitDrag = false);")
sub("window.addEventListener('mousemove', e => {","el.addEventListener('pointermove', e => {")
sub("    rotorMeshes.forEach(r => r.rotation.z += 0.45);","    if(!isPaused&&!finished)rotorMeshes.forEach(r => r.rotation.z += 0.45);")
sub("    discMesh.rotation.y += (lastFrame.disc_rpm / 600.0) * 0.35;","    if(!isPaused&&!finished)discMesh.rotation.y += (lastFrame.disc_rpm / 600.0) * 0.35;")
sub('glCam.lookAt(smoothPos.clone().addScaledVector(fwd, 5.0));','glCam.lookAt(smoothPos.clone().addScaledVector(fwd, 3.0).add(new THREE.Vector3(0,-1,0)));')
sec('  curMode = m; updateModeButtons();','function setCam(c)',"""  if(curMode===m&&ready)return;
  id('cfgMode').value=m;
  if(m==='real_replay')id('cfgAirframe').value=selected().drone_type;
  id('cfgAirframe').disabled=id('cfgSwath').disabled=m==='real_replay';
  id('cfgWind').value=id('slWind').value;
  launchCockpit();
}
""")
sec("  isPaused = !isPaused;","function sendParams()", """  if(!ready||finished)return;
  isPaused=!isPaused;clearKeys();pushManualInput();pauseLabel();
  ws.send(JSON.stringify({type:'update_params',paused:isPaused}));status(isPaused?'已暂停':'',isPaused?'继续':null,togglePause)
}
function resetCockpit(){id('cfgWind').value=id('slWind').value;launchCockpit()}
""")
sub("  if (curMode !== 'manual') setMode('manual');","  if(curMode!=='manual'||!ready||finished||isPaused)return;")
sub("  if (!ws || ws.readyState !== 1) return;","  if (!ready || finished || curMode!=='manual'|| !ws || ws.readyState !== 1) return;")
sub('  const spd = 6.2;',"""  const spd = profiles[id('cfgAirframe').value+'_manual'].med_vxy_ms;""")
sub("    type: 'manual_input', vx, vy, vz,","    type: 'manual_input', vx:vx&&vy?vx/Math.SQRT2:vx, vy:vx&&vy?vy/Math.SQRT2:vy, vz,")
sub("  if (e.code === 'Digit1')", "  if(curMode!=='manual'||isPaused||finished||!ready)return;\n  if (e.code === 'Digit1')")
sub("  const down = e => { e.preventDefault(); btn.classList.add('held');","  const down = e => { if(isPaused||!ready||finished||curMode!=='manual')return;e.preventDefault();btn.setPointerCapture(e.pointerId);btn.classList.add('held');")
sub("btn.addEventListener('pointerleave', up);","btn.addEventListener('lostpointercapture',up);btn.addEventListener('pointercancel',up);")
sub('initApp();',"""window.addEventListener('blur',()=>{if(ready&&!finished&&!isPaused)togglePause()});
document.addEventListener('visibilitychange',()=>{if(document.hidden&&ready&&!finished&&!isPaused)togglePause()});
initApp();""")
sub('因果决策点','决策点');sub('田埂厌恶权重','田埂项权重');sub('零泄漏分模式结构化 IRL（自动 vs 手动联合微操机理）','分模式逆强化学习 · 手动与自动')
s=re.sub('剔除一切当期.*?边界。','模型用历史状态和局部田埂图解释动作选择。权重反映模型内关联，不能据此确定飞手意图或因果效应。',s)
s=re.sub('在同一批真实浦城.*?策略。','以下为旧版离线情景对照。新版已重建开闸并集，旧面积和损失表不能用于本轮实时验收。',s)
s=re.sub('与 V2 开环硬跟不同.*?全程。','以下为原版留出结果，使用粗航点与标量设置。10 Hz 实飞回放不能用于判定自主预测精度。',s)
sub('零适应直接证据','描述性对照');sub('因果首趟','首趟')
sub(" if(t==='plan')requestAnimationFrame(drawPlanMap);"," if(t==='plan'&&loaded){referenceNote();refreshRoute();requestAnimationFrame(drawPlanMap)}")
Path('static/spread31.html').write_text(s)
insert('<div id="glWrap">','<canvas id="navMap" width="360" height="360" aria-label="北向导航图"></canvas>')
insert('function onFrame(f){',Path('nav31.js').read_text())
sub('  paintHeatCells(f.landed_cells);','  paintHeatCells(f.landed_cells);drawNav(f);')
sub('const orthoTex = new THREE.Texture(PLAN_IMG);','const orthoTex = new THREE.Texture(PLAN_IMG);orthoTex.anisotropy=Math.min(8,glRenderer.capabilities.getMaxAnisotropy());')
sub('new THREE.MeshLambertMaterial({map: orthoTex})','new THREE.MeshBasicMaterial({map: orthoTex})')
sub('  glScene.add(droneGrp);',Path('detail31.js').read_text()+'  glScene.add(droneGrp);')
sub('droneGrp.position.copy(smoothPos);','droneGrp.position.copy(smoothPos);droneGrp.userData.shadow.position.set(smoothPos.x+.2,.19,smoothPos.z+.25);droneGrp.visible=camMode!=="fpv";')
sub('    arm.rotation.z = Math.PI / 2;\n    arm.rotation.y = -ang;', '    arm.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),new THREE.Vector3(ax,0,az).normalize());')
sub("glCam.position.lerp(targetCam, 0.14);","glCam.position.lerp(targetCam, 0.18);")
sub("const targetCam = smoothPos.clone().addScaledVector(fwd, -11.5).add(new THREE.Vector3(0, 6.2, 0));","const targetCam = smoothPos.clone().addScaledVector(fwd, -8.7).add(new THREE.Vector3(0, 6.8, 0));")
sub("    if (camMode === 'chase'){","    if (camMode === 'chase'){")
sub("if(!isPaused&&!finished)discMesh.rotation.y += (lastFrame.disc_rpm / 600.0) * 0.35;","if(!isPaused&&!finished)discMesh.rotation.y += (lastFrame.disc_rpm||0)*Math.PI/30*spinDt;")
sub("  if (lastFrame){", """  if (lastFrame){
    const now=performance.now(),spinDt=Math.min(.05,(now-(animate3D.prev||now))/1000);animate3D.prev=now;""")
sub("rotorMeshes.forEach(r => r.rotation.z += 0.45);","rotorMeshes.forEach(r => r.rotation.z += 25*spinDt);")
sub("  glScene.add(droneGrp);","  glScene.add(droneGrp);")
sub('if (m) glScene.remove(m);','if(m)glScene.remove(m);') if 'if (m) glScene.remove(m);' in s else None
sub("  const loader = new THREE.TextureLoader();","")
sub("  glScene.add(groundMesh);","""  glScene.add(groundMesh);
  if(build3DTerrain.edge){const q=build3DTerrain.edge;glScene.remove(q);q.material.map.dispose();q.material.dispose();q.geometry.dispose()}
  const et=new THREE.Texture(edgeImg);et.needsUpdate=true;
  const em=build3DTerrain.edge=new THREE.Mesh(new THREE.PlaneGeometry(w,h),new THREE.MeshBasicMaterial({map:et,transparent:true,opacity:.62,depthWrite:false}));
  em.rotation.x=-Math.PI/2;em.position.set(cx,.08,-cy);em.visible=id('chkPoly').checked;glScene.add(em);""")
sub("  if (wps && wps.length >= 2){","  if (wps && wps.length >= 2){")
sub("const pts=[];for(let i=1;i<wps.length;i++){if(wps[i][2])", "const pts=[];for(let i=1;i<wps.length;i++){if(wps[i][2]&&(curMode!=='real_replay'||wps[i-1][2]))")
sub("  const rpct =", "  const rpct =")
sub("  if (f.under_class === 2", "  if (f.under_class === 2")
sub('实时','实时') if '实时' in s else None
sub("  if(t==='plan'&&loaded){referenceNote();refreshRoute();requestAnimationFrame(drawPlanMap)}","  if(t==='plan'&&loaded){referenceNote();refreshRoute();requestAnimationFrame(drawPlanMap)}") if "  if(t==='plan'&&loaded)" in s else None
insert('function mkTable(rows, cols)',Path('bench31.js').read_text())
sub('<th>${k}</th>', '<th title="${k}">${labels31[k]||k}</th>')
sub('let v = r[k];','let v = r[k]; if(v==="manual")v="手动";if(v==="auto")v="自动";')
sec('      <h2>1. 500 Hz', '      <p>以下为原版', '''      <h2>1. 分模式飞行与余料误差</h2>
''')
sec('      <h2>2. 分机型','      ${mkTable(b.mass_calibration', '''      <h2>2. 绞龙转速与料箱减重</h2>
      <p>每转排料量需标定。这里用料箱减重核对总量，单位为千克，不能据此判断转速的逐帧误差。跨账号和首趟校准后可用的样本不同。</p>
''')
insert('      <h2>3. 真实地块','''      <h2>甩盘转速、高度与实际航线间距</h2>
      <p>分手动和自动对比各盘速档。航距按实飞轨迹计算，撒幅来自颗粒模型。两者的差值不等于落肥测量误差。</p>
      ${mkTable(b.ballistic_vs_emp)}
    </div><div class="bench-card">
''')
sec('      <h2>5. 无模型','      ${mkTable(b.event_study_raw)}','''      <h2>5. 飞近田埂时的闸态与设备读数</h2>
      <p>按预测田埂距离分组，列出开闸率及各通道中位数。</p>
''')
sec('      <h2>6. 事前','      ${mkTable(b.ex_ante_quartiles)}','''      <h2>6. 不同田埂占比下的航距与设备设置</h2>
      <p>按预测田埂占比四等分，分别报告两种模式的原始统计。</p>
''')
sub('手动低高窄幅','手动低飞窄幅') if '手动低高窄幅' in s else None
Path('static/spread31.html').write_text(s)
insert('  <!-- Bottom Action Dock -->','''<div id="progress31" hidden><span id="progressLabel"></span><div><i id="progressFill"></i></div></div>''')
insert(" id('rcSticks').hidden=!manual;",""" id('stageCockpit').classList.toggle('isManual',manual);
 id('progress31').hidden=true;
 id('btnGhost').hidden=replay;
 id('tRem').parentElement.querySelector('small').textContent=replay?'实测余料':'余料';
 id('tFlow').parentElement.querySelector('small').textContent=replay?'流量代理':'瞬时流率';
 """)
insert(" id('lRoad').textContent", """ if(r){
   const ref=selected(),lo=ref.start,hi=ref.stop;
   id('progress31').hidden=false;id('progressLabel').textContent=(f.record_mode==='manual'?'手动':'自动')+'回放 · '+fmt(f.t_s)+' / '+fmt(hi)+' s';
   id('progressFill').style.width=100*Math.min(1,(f.t_s-lo)/Math.max(.1,hi-lo))+'%';
 }
 """)
sub('alt="1"','alt="1"') if 'alt="1"' in s else None
sub("  id('cfgMode').value=m;", """  if(curMode==='real_replay'&&m!=='real_replay')id('cfgAirframe').value=id('cfgAirframe').dataset.beforeReplay||CUR_SCENE.airframe;
  if(curMode!=='real_replay'&&m==='real_replay')id('cfgAirframe').dataset.beforeReplay=id('cfgAirframe').value;
  id('cfgMode').value=m;""")
sub(" id('cfgAirframe').value=m.airframe;"," id('cfgAirframe').value=m.airframe;id('cfgAirframe').dataset.beforeReplay=m.airframe;") if " id('cfgAirframe').value=m.airframe;" in s else None
sub("id('cfgAirframe').value=m.airframe;\n","id('cfgAirframe').value=m.airframe;id('cfgAirframe').dataset.beforeReplay=m.airframe;\n") if "id('cfgAirframe').value=m.airframe;\n" in s else None
sub("if(replay){id('cfgAirframe').value=selected().drone_type;","if(replay){id('cfgAirframe').dataset.beforeReplay=type;id('cfgAirframe').value=selected().drone_type;")
sub('距田埂 ${f.d_bund_m.toFixed(1)}m','距埂或路 ${f.d_bund_m.toFixed(1)}m')
sub('规划航距','规划行距')
sub('真实地块工作日并集反事实前沿（500 Hz MuJoCo × mix_pseudo/step1500 田埂掩膜）','原版地块策略对比')
sub('甩盘转速 (1/2)','手动甩盘 (1/2)');sub('绞龙转速 (3/4)','手动绞龙 (3/4)')
sub('id="slWind" min="0" max="8"','id="slWind" min="0" max="6"')
sub("  const s = Number(document.getElementById('slSpeed').value);","  const s = Number(document.getElementById('slSpeed').value);id('cfgWind').value=w;id('lblWind').textContent=w.toFixed(1);")
sub("if(ready&&!finished&&!isPaused)togglePause()","if(ready&&!finished&&!isPaused)togglePause()")
Path('static/spread31.html').write_text(s)
