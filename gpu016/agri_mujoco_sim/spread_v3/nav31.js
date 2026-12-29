function drawNav(f){
 const el=id('navMap'),bb=id('rcRight').getBoundingClientRect();
 el.hidden=innerWidth>780&&bb.bottom>innerHeight-parseFloat(getComputedStyle(el).width||'180')-132;
 if(el.hidden||!el.clientWidth)return;
 const g=el.getContext('2d'),[x,X,y,Y]=CUR_SCENE.bounds_enu,s=342/Math.max(X-x,Y-y);
 const u=v=>180+(v-(x+X)/2)*s,v=b=>180-(b-(y+Y)/2)*s;
 g.clearRect(0,0,360,360);
 for(const im of [PLAN_IMG,edgeImg,showBund3d&&PLAN_BUND_IMG,heatCanvas])if(im)g.drawImage(im,u(x),v(Y),(X-x)*s,(Y-y)*s);
 g.lineWidth=2.5;g.strokeStyle='#ffe47e';
 const path=f.reference?selected().track_xy:CUR_BUNDLE.auto_route;
 g.beginPath();
 for(let i=0;i<path.length;i++){const a=path[i];if(!i||!a[2])g.moveTo(u(a[0]),v(a[1]));else g.lineTo(u(a[0]),v(a[1]))}
 g.stroke();g.fillStyle='#fff';g.font='bold 25px sans-serif';g.fillText('N ↑',14,32);
 if(showGhost&&f.ghost){g.fillStyle='#2cf3d5';g.beginPath();g.arc(u(f.ghost[0]),v(f.ghost[1]),7,0,Math.PI*2);g.fill()}
 g.save();g.translate(u(f.pos[0]),v(f.pos[1]));g.rotate(-f.euler_deg[2]*Math.PI/180);g.fillStyle='#fff';g.strokeStyle='#07312c';g.lineWidth=5;
 g.beginPath();g.moveTo(22,0);g.lineTo(-14,-13);g.lineTo(-7,0);g.lineTo(-14,13);g.closePath();g.stroke();g.fill();g.restore()
}
