const {chromium}=require('playwright'),path=require('path'),fs=require('fs'),assert=require('node:assert/strict'),crypto=require('crypto');
const locationFor=f=>require('url').pathToFileURL(path.resolve(f)).toString();
(async()=>{
const b=await chromium.launch({channel:'chrome',headless:true,args:['--enable-unsafe-swiftshader']});
try{
const ctx=await b.newContext({viewport:{width:1260,height:990},offline:true});let errors=[],network=[],report={};
ctx.on('page',p=>{p.on('pageerror',e=>{console.log(e.message);errors.push(e.message)});p.on('console',m=>{if(m.type()==='error')console.log('console',m.text().slice(0,120))})});
ctx.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url())});
const p=await ctx.newPage();p.setDefaultTimeout(10000)
for(let key of ['report','screw']){
 await p.goto(locationFor(key+'.html'));
 if(key==='report'){
  let counts=await p.evaluate(()=>{let set=new Set;for(let x of mat.options)for(let y of rpm.options)for(let z of h.options)for(let w of q.options){mat.value=x.value;rpm.value=y.value;h.value=z.value;q.value=w.value;update();set.add(factor.innerText)}return [set.size,real.rows.length]});
  assert.deepEqual(counts,[48,5]);report.report=counts
 }else{
  await p.click('#thin');await p.locator('#tabs button').nth(2).click();await p.click('#next');await p.click('#prev');await p.selectOption('#speed','1×');await p.click('#go');await p.waitForFunction(()=>document.querySelector('#pos').value==='64');report.screw=await p.locator('#mass').innerText()
 }
 await p.screenshot({path:'checks/'+key+'.png',fullPage:true})
}
for(const file of ['T100S_84.html','play.html']){
 console.log('open',file);await p.goto(locationFor(file));await p.waitForFunction(()=>ready);
 if(file.startsWith('T100S')){
  for(const href of ['绞龙','验收']){
   const next=ctx.waitForEvent('page');await p.locator('nav a').filter({hasText:href}).first().click();
   const tab=await next;await tab.waitForLoadState();await tab.waitForSelector(href==='绞龙'?'#rows tr':'#factor tr');await tab.close();
  }
  for(let mode of [1,2,3,4,5,0]){await p.locator('[data-act="mode"][data-val="'+mode+'"]').click();await p.waitForFunction(()=>ready)}
 }
 let results=await p.evaluate(async()=>{
  let all=[],worst=0,n=0;
  for(let c of C){
   let tr=await getTrack(c);now=c.end;calc(tr);let diff=Math.abs(tr.landed-tr.total);
   if(!Number.isFinite(diff)||diff>1e-9)throw Error('mass '+c.id+' '+diff);
   worst=Math.max(diff,worst);n+=tr.d.n
   let hash=await crypto.subtle.digest('SHA-256',tr.pts.buffer);all.push([c.id,[...new Uint8Array(hash)].map(a=>a.toString(16).padStart(2,'0')).join('')])
  }
  return {all,worst,n}
 });
 for(let [k,h] of results.all){
  let s=fs.readFileSync('data/'+k+'.js','utf8'),d=JSON.parse(s.slice(s.indexOf('=')+1,-1)),buf=Buffer.from(d.xyz,'base64');
  assert.equal(h,crypto.createHash('sha256').update(buf).digest('hex'));
 }
 assert.equal(results.all.length,file==='play.html'?605:99)
 report[file]={files:results.all.length,exact_hash_count:results.all.length,trajectories:results.n,worst_kg:results.worst};console.log(report[file]);
}
report.errors=errors;report.network=network;assert.equal(errors.length+network.length,0)
fs.writeFileSync('checks/all_offline.json',JSON.stringify(report,null,2))
}finally{await b.close()}})().catch(e=>{console.error(e);process.exitCode=1})
