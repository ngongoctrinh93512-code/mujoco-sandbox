const {chromium}=require('playwright'),assert=require('node:assert/strict');
(async()=>{let b=await chromium.launch({channel:'chrome',headless:true,args:['--enable-unsafe-swiftshader']});
try{
let err=[];
for(let [width,height] of [[1440,890],[390,844]]){
 let p=await b.newPage({viewport:{width,height},hasTouch:width<600});p.setDefaultTimeout(16000);
 const snap=n=>p.screenshot({path:n+width+'.jpg',quality:85});
 p.on('pageerror',e=>{console.log(e.message);err.push(e.message)});
 p.on('console',m=>{if(m.type()==='error')console.log('console',m.text().slice(0,155))});
 p.on('response',r=>{if(!r.ok())console.log(r.url(),r.status())})
 await p.goto('http://127.0.0.1:'+(process.env.PORT||'18898')+'/');
 await p.waitForFunction(()=>loaded&&routeReady);await snap('plan');
 console.log('ready',width,await p.innerText('#scCfWrap'));
 await p.click(width<600?'#startFlight':'#tabCockpit');
 await p.waitForFunction(()=>lastFrame?.t_s>.2);await snap('flight');
 console.log('3D',await p.evaluate(()=>[!!glRenderer,fall,curMode,lastFrame.pos,glRenderer?.info.render.calls]));
 if(width<600){await p.tap('#btnGate');await p.tap('button[data-k="KeyW"]')}else{await p.keyboard.press('Space');await p.keyboard.down('w');await p.waitForTimeout(630);await p.keyboard.up('w')}
 await p.waitForFunction(()=>lastFrame?.flow_kg_s>0);await p.click('#btnPause');await p.waitForTimeout(450);
 let t=await p.innerText('#tClock');await p.waitForTimeout(350);assert.equal(t,await p.innerText('#tClock'));await p.click('#btnPause');
 await p.click('#m_auto_baseline');await p.waitForFunction(()=>lastFrame?.mode==='auto_baseline'&&lastFrame.t_s>=.4);
 await p.click('#cam_top');await p.waitForTimeout(620);await snap('auto')
 await p.click('#m_v3_avoid');await p.waitForFunction(()=>lastFrame?.mode==='v3_avoid'&&lastFrame.t_s>=.3);
 await p.click('#m_real_replay');await p.waitForFunction(()=>lastFrame?.reference);await p.waitForTimeout(1300);await snap('replay');
 console.log(await p.evaluate(()=>[lastFrame.reference,lastFrame.swath_m,lastFrame.remain_kg]));
 await p.click('#tabBench');await p.waitForSelector('.sci-table');await snap('bench');
 await p.click('#tabPlan');await p.selectOption('#sceneSelect',{index:11});await p.waitForFunction(()=>loaded&&routeReady&&CUR_SCENE.scene_id.startsWith('S12'));
 await p.selectOption('#cfgMode','auto_baseline');await p.fill('#cfgSwath','7.4');await p.waitForFunction(()=>routeReady);await snap('s12');
 await p.click('#startFlight');await p.waitForFunction(()=>lastFrame?.airframe==='T60'&&lastFrame.swath_m===7.4);
 for(const cam of ['fpv','orbit','chase'])await p.click('#cam_'+cam);
 await p.keyboard.press('x');await p.waitForFunction(()=>!!lastFrame);
 await p.click('#tabPlan');await p.close()
}
assert.deepEqual(err,[])
}finally{await b.close()}})()
