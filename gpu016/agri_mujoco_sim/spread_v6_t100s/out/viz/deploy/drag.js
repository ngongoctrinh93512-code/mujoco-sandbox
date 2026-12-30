function compareDrag(h){
 if(record||busy)return;
 mode=1;edit=1;P[0]={...defaults,h};P[1]={...defaults,h,effect:'rough'};view='top';
 $('rate').value='0.25×';
 history.replaceState(null,'','#drag'+h);refresh().then(()=>{if(ready&&mode===1&&P[1].effect==='rough')jump(end)})
}
function dragIntro(){
 const z=document.createElement('section');
 z.innerHTML='<h2>空气阻力对照</h2><p>A 用基准阻力，B 将阻力增加 20%。选高度可同时重置两边为尿素、900 rpm、6 m/s、0.9 kg/s。</p><div class="row" id="dragHeights"></div><p>两组使用相同离盘样本。阻力随相对风速、粒径和密度改变。20% 仅作敏感性检验。</p>';
 for(let h of [3.5,7,15]){let btn=document.createElement('button');btn.textContent=h+' m';btn.onclick=()=>compareDrag(h);z.querySelector('#dragHeights').append(btn)}
 $('panel').prepend(z)
}
let h0=({'#drag':3.5,'#drag3.5':3.5,'#drag7':7,'#drag15':15})[location.hash]
if(h0){mode=1;edit=1;P[0]={...defaults,h:h0};P[1]={...defaults,h:h0,effect:'rough'};view='top'}
