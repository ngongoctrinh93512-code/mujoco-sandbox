const {chromium}=require('playwright');
(async()=>{const b=await chromium.launch({headless:true,channel:'chrome'});
try{let page=await b.newPage({viewport:{width:1050,height:800}});
page.on('pageerror',e=>console.log('ERROR',e.message));
await page.addInitScript(()=>{let o=performance.now.bind(performance),a=0;performance.now=()=>o()+a;let raf=window.requestAnimationFrame.bind(window);window.requestAnimationFrame=fn=>raf(t=>fn(t+a));window.jump=(v)=>{a+=v}});
await page.goto('http://127.0.0.1:8876/');await page.click('#duel');await page.click('#buttons .lime');await page.waitForTimeout(120);
await page.evaluate(()=>jump(1900));await page.keyboard.press('Space');await page.waitForTimeout(150);await page.evaluate(()=>jump(5600));await page.keyboard.press('Space');
await page.evaluate(()=>jump(21000));await page.waitForSelector('#dseek',{timeout:3500});await page.fill('#dseek','61');console.log(await page.innerText('#sheet'));if(!(await page.innerText('#sheet')).includes('2 / 8')) throw Error('event match');await page.screenshot({path:'out/review.jpg'})
}finally{await b.close()}})()
