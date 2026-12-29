const {chromium}=require('playwright');
(async()=>{const b=await chromium.launch({headless:true,channel:'chrome',args:['--disable-gpu']});
try{
let page=await b.newPage({viewport:{width:1330,height:800}}),errs=[]; page.on('pageerror',e=>{errs.push(e.message);console.log('error',e.message)});
page.setDefaultTimeout(6000);
await page.goto("http://127.0.0.1:8876/"); await page.waitForTimeout(800);
await page.screenshot({path:'out/start.jpg'});
await page.click('#trial'); await page.fill('#seek','333');console.log(await page.innerText('#readout'));await page.click('#buttons button');
await page.click('#duel');await page.click('#ds2');await page.click('#buttons .lime');await page.waitForTimeout(1100);await page.keyboard.press('Space');await page.screenshot({path:'out/duel.jpg'});await page.keyboard.press('Escape');
await page.click('#action');await page.waitForTimeout(600);await page.click('#action');await page.waitForTimeout(3200);
console.log(await page.evaluate(()=>[p,mode,hold,liveMode,particles.length]));await page.screenshot({path:'out/flying.jpg'});
await page.click('#end');await page.waitForSelector('#sheet h2',{state:'visible'});console.log(await page.innerText('#sheet'));
await page.click('#buttons .lime');await page.setViewportSize({width:390,height:820});await page.waitForTimeout(300);await page.screenshot({path:'out/mobile.jpg'});
await page.goto('file://'+process.cwd()+'/田埂飞手_实飞版.html');await page.waitForTimeout(400);
console.log('offline',await page.evaluate(()=>{action();action();for(let i=0;i<1000&&mode!=='done';i++)step();return [mode,p.m,p.remain,capacity-p.remain-p.m.reduce((a,b)=>a+b),liveMode]}));console.log('errors',errs);
}finally{await b.close()}})().catch(e=>{console.error(e);process.exitCode=1})
