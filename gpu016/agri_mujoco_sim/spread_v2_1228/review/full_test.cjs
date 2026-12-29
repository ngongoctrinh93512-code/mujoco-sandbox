const {chromium}=require('playwright');
(async()=>{const b=await chromium.launch({headless:true,channel:'chrome'});
try{let page=await b.newPage({viewport:{width:1340,height:820}});
page.on('pageerror',e=>console.log(e.message));
await page.addInitScript(()=>{window.requestAnimationFrame=()=>1})
await page.goto('http://127.0.0.1:8876/');
let result=await page.evaluate(async()=>{
 action(); let prev=-1, offsets=[],h=[],turns=[],stats=[],lastv=0;
 for(let i=0;i<1400 && !hold;i++){
 let w=path[floor(p.index)]; if(mode==='play')gate(w.straight);
 await liveStep(); let u=path[floor(p.index)];if(u.straight && abs(u.z)<25){offsets.push(abs(p.x-u.x));h.push(p.h)}else{turns.push(p.v)}
 if(prev!==u.i){stats.push([p.tick,u.i,p.x,p.z,p.v,p.h]);prev=u.i}
 }
 return {mode,stats,xmax:Math.max(...offsets),zmin:Math.min(...h),zmax:Math.max(...h),m:p.m,err:capacity-p.remain-p.m.reduce((a,b)=>a+b),energy:p.energy,t:p.tick/10,info:document.getElementById('sheet').innerText}
});
console.log(result);if(result.mode!=='done'||Math.abs(result.err)>1e-6)throw Error('failed');
}finally{await b.close()}})()
