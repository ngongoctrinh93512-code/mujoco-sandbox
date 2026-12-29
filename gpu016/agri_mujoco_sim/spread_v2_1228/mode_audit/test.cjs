const {chromium}=require('playwright');
const assert=require('node:assert/strict');
(async()=>{
 const b=await chromium.launch({headless:true,channel:'chrome'});
 try{
 for(const [width,height] of [[1280,840],[390,844]]){
 const p=await b.newPage({viewport:{width,height}}), errors=[];
 p.on('pageerror',e=>errors.push(e.message));
 await p.addInitScript(()=>{let orig=performance.now.bind(performance),a=0;performance.now=()=>orig()+a;let raf=window.requestAnimationFrame.bind(window);window.requestAnimationFrame=fn=>raf(t=>fn(t+a));window.jump=v=>{a+=v}});
 await p.goto(process.env.URL||'http://127.0.0.1:8896/');p.setDefaultTimeout(4200);
 await p.click('#duel');
 for(let m of [0,1]){
 await p.click('#group'+m);
 for(let k of [0,1,2]){await p.click('#ds'+k);assert((await p.innerText('#sheet')).includes(m?'自动记录':'手动记录'))}
 await p.click('#ds0');
 if(m)await p.screenshot({path:'/tmp/sim_mode'+width+'.jpg'});
 await p.click('#buttons .lime');
 await p.waitForTimeout(180);await p.click('#dtoggle');await p.evaluate(()=>jump(32000));
 await p.waitForSelector('#dseek');await p.fill('#dseek','50');let s=await p.innerText('#sheet');
 console.log(width,m,s.replaceAll('\n',' '));assert(s.includes('8.00'));
 await p.getByRole('button',{name:'换段',exact:true}).click();
 }
 await p.keyboard.press('Escape');
 if(!process.env.URL){
 await p.keyboard.press('Space');await p.waitForFunction(()=>p.tick>=3);
 console.log('simulation ticks',await p.evaluate(()=>p.tick));
 }
 assert.deepEqual(errors,[]);await p.close()
 }
 }finally{await b.close()}
})()
