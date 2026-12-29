const liveMode=location.protocol==='http:'&&location.hostname==='127.0.0.1'&&location.port==='8876';
const backendTag=document.querySelector('.tag');
if(liveMode)backendTag.textContent='T100S · MuJoCo 500 Hz';
else backendTag.textContent='T100S · 离线力学';
let busy=false;
async function liveStep(){
 if(busy||hold||mode==='ready'||mode==='done')return;
 let old=p;busy=true;
 try{
 if(!p.sid){p.sid=crypto.randomUUID();p.vref=0;p.vx=0;p.vz=0}
 let vx=0,vy=0,ax=0,ay=0;
 const u=Number(!!key.U)-Number(!!key.D),turn=Number(!!key.R)-Number(!!key.L);
 if(mode==='play'){
 p.flight++;p.set=clamp(p.set+u*.35,0,11);
 if(turn&&aux)useAuto(false);
 if(aux){
 let w=path[floor(p.index)],a=w.a;
 if(p.autoReturn){
 let dx=w.x-p.x,dz=w.z-p.z,r=hypot(dx,dz);
 if(r<1){p.autoReturn=false;p.vref=0}
 else{vx=dx*min(1,4/r);vy=dz*min(1,4/r);p.a=Math.atan2(dx,dz)}
 }else{
 let ahead=path[min(path.length-1,floor(p.index)+105)];
 let goal=(!w.straight||!ahead.straight)?min(2.9,p.set):p.set;
 let prev=p.vref;p.vref+=clamp(goal-p.vref,-.3,.27);
 p.index=min(path.length-1,p.index+p.vref);
 w=path[floor(p.index)];
 let curvature=w.straight?0:(w.i%2?-1:1)*2/lane;
 let dV=10*(p.vref-prev);
 ax=dV*sin(a)+cos(a)*curvature*p.vref*p.vref;
 ay=dV*cos(a)-sin(a)*curvature*p.vref*p.vref;
 vx=p.vref*sin(a)+clamp(1.35*(w.x-p.x),-3,3);
 vy=p.vref*cos(a)+clamp(1.35*(w.z-p.z),-3,3);
 p.a+=Math.atan2(sin(w.a-p.a),cos(w.a-p.a))*.6;
 if(p.index>=path.length-1)settle();
 }
 }else{
 p.turn=lerp(p.turn,turn,.35);p.a+=p.turn*.095;
 vx=p.set*sin(p.a);vy=p.set*cos(p.a);
 if(abs(p.x)>42||abs(p.z)>47){vx=clamp(vx,-42-p.x,42-p.x);vy=clamp(vy,-47-p.z,47-p.z);hint('练习边界 · 转向返回',5)}
 }
 if(p.flight>=1500||p.remain<1e-8)settle()
 }
 p.tick++;
 const res=await fetch('/step',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
 id:p.sid,tick:p.tick,on:p.cmd,n:lanes,h:settings.h,c:[vx,vy,settings.h,settings.gain,settings.rpm,ax,ay],yaw:PI/2-p.a})});
 if(!res.ok)throw Error('physics');
 const s=await res.json();
 if(old!==p)return;
 [p.x,p.z,p.h]=s.pos;p.v=hypot(s.v[0],s.v[1]);p.rpm=s.rpm;p.flow=s.flow;p.remain=s.remain;p.energy=s.energy;p.tilt=s.tilt;
 for(const [x,z,m] of s.landed)deposit({x,z,m});
 particles=s.cloud.map(([x,z,h])=>({ax:x,az:z,h:h+.35,x,z,life:1,age:1}));
 if(p.tick%2===0)trail.push([p.x,p.z,p.flow]);
 if(mode==='settle'&&!s.airborne&&s.flow<1e-8){mode='done';result()}
 refresh()
 }catch(e){if(old===p)modal('物理引擎已断开','<p>请确认本机 MuJoCo 服务正在运行，再重新开始。</p>',[['重开',reset]])}
 finally{busy=false}
}
// Offline fallback: gravity and quadratic drag relative to an eastward wind.
function localBallistics(dm){
 if(dm>0){
 const n=128,vt=.60*.20*p.rpm*tau/60;
 for(let i=0;i<n;i++){
 let phi=tau*(i+rand())/n,rad=vt*(.75+.5*rand());
 particles.push({x:p.x+.2*cos(phi),z:p.z+.2*sin(phi),y:p.h-.465,vx:p.v*sin(p.a)+rad*cos(phi),
 vz:p.v*cos(p.a)+rad*sin(phi),vy:vt*(rand()-.5)*.28,m:dm/n,life:1,age:1})
 }}
 particles=particles.filter(s=>{
 for(let j=0;j<10;j++){
 let u=s.vx-1.5,v=s.vy,w=s.vz,k=.75*1.225*.47/(.0025*1800)*hypot(u,v,w);
 s.vx-=.01*k*u;s.vz-=.01*k*w;s.vy-=.01*(9.81+k*v);s.x+=.01*s.vx;s.z+=.01*s.vz;s.y+=.01*s.vy;
 if(s.y<=0){deposit(s);return false}
 }
 s.ax=s.x;s.az=s.z;s.h=s.y+.35;return true
 })
}
