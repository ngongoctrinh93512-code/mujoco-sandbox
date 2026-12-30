const fs=require('node:fs'),path=require('node:path'),z=require('node:zlib'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const src=process.argv[2],dest=process.argv[3],sha=b=>crypto.createHash('sha256').update(b).digest('hex');
assert(src&&dest&&path.isAbsolute(dest)&&(dest.startsWith('/srv/t100s-viz/releases/') || dest===path.resolve('deploy/testsite')));
const load=k=>fs.readFileSync(path.join(src,k),'utf8');
function put(key,buf,compress=true){
 const p=path.join(dest,key);fs.mkdirSync(path.dirname(p),{recursive:true});fs.writeFileSync(p,buf);
 if(compress){const gz=z.gzipSync(buf,{level:3});assert.equal(sha(z.gunzipSync(gz)),sha(buf));fs.writeFileSync(p+'.gz',gz)}
}
const catalog=JSON.parse(load('catalog.js').slice(15,-1));assert.equal(catalog.length,605);
let manifest={},out=0,all=0;
function encode(meta){
 const k=meta.id;assert(/^[a-z0-9_-]+$/i.test(k));
 const name='data/'+k+'.js',text=load(name),sep=text.indexOf('"xyz":"'),end=text.indexOf('"',sep+7);
 const pre=text.slice(0,sep),post=text.slice(end+1),coord=Buffer.from(text.slice(sep+7,end),'base64');
 const obj=JSON.parse(pre.slice(pre.indexOf('=')+1)+'"xyz":""'+post.slice(0,-1));
 const m=obj.n,L=obj.len,M=m*L,w=obj.int32?4:2,T=obj.int32?Int32Array:Int16Array;
 assert.equal(m,meta.n);assert.equal(coord.length,M*3*w);assert(!/\b(?:latitude|longitude|owner|work_date|rid|lat|lon|account|username|password|token|device|sha_std|sha_bin)\b/i.test(pre+post));
 if(obj.frames){let ok=new Set('t x y h v rpm q gate remain heading supported missing auger'.split(' '));for(let f of obj.frames)assert(Object.keys(f).every(a=>ok.has(a)))}
 const arr=new T(coord.buffer,coord.byteOffset,M*3),diff=new T(M*3),flat=new Uint8Array(diff.buffer),packed=Buffer.alloc(coord.length);
 for(let h=0;h<3;h++)for(let i=0;i<m;i++){
  let a=0,b=0;for(let j=i*L;j<(i+1)*L;j++){let cur=arr[j*3+h];diff[h*M+j]=cur-a-a+b;b=a;a=cur}
 }
 let p=0;for(let b=0;b<w;b++)for(let j=0;j<M*3;j++)packed[p++]=flat[j*w+b]
 const body=Buffer.concat([Buffer.from([name,sha(text),pre,post,''].join('\0')),packed]);
 let filename='data/'+k+'.bin';put(filename,body);
 manifest[k]={source:sha(text),encoded:sha(body),xyz:sha(coord)};out+=fs.statSync(path.join(dest,filename+'.gz')).size;all+=m
}
for(let i=0;i<catalog.length;i++){encode(catalog[i]);if(i%100===0)console.log('encoded',i+1,all)}
for(let k of [900,1200]){
 let s=load('disc/'+k+'.js').split('=')[1].slice(0,-1);assert.equal(JSON.parse(s).frames.length,196);put('disc/'+k+'.bin',s)
}
let js=load('unpack.js');js=js.slice(js.indexOf('async function inflate'));
js=js.slice(0,js.indexOf(' const raw='))+` const response=await fetch(path.slice(0,-3)+'.bin');if(!response.ok)throw Error('轨迹载入失败，请重试');
 let bytes=new Uint8Array(await response.arrayBuffer()),dec=new TextDecoder();
 `+js.slice(js.indexOf("if(path.startsWith('disc/'))"));
let page=load('play.html');
page=page.slice(0,page.indexOf('function inject(path){'))+js+'\n'+page.slice(page.indexOf('function dataFor(p){'));
page=page.replace(/ const bytes=typeof Uint8Array.*?new Int16Array\(bytes.buffer\);/s,' const pts=d.decoded;delete d.decoded;');
assert(page.includes('const pts=d.decoded;')&&page.includes('function dataFor(p)')&&page.includes("fetch(path.slice"));
page=page.replace('离线仿真','在线仿真').replace('<a href="screw.html">','<a href="T100S_84.html" download="T100S_84.html">下载离线版 · 56 MB</a><a href="screw.html">');
page=page.replace('仅导入本项目','网页只读，接肥表在浏览器内处理。仅导入本项目');
page=page.replace('<title>', '<link rel="icon" href="data:,"><title>').replace('function drawPanel(){','function drawPanel(){').replace("now=0;disable(true);drawPanel();","now=0;disable(true);drawPanel();if(mode===1)dragIntro();").replace("else if(k==='view'){view=v;drawPanel();","else if(k==='view'){view=v;drawPanel();if(mode===1)dragIntro();").replace("edit=+v;drawPanel();","edit=+v;drawPanel();dragIntro();")
page=page.replace(/\nboot\(\)\s*<\/script>/,()=> '\n'+fs.readFileSync(path.join(__dirname,'drag.js'),'utf8')+'\nboot()\n</script>');
page=page.replace("render();\n }catch(e){if(serial", "if(h0){now=end;h0=null}render();\n }catch(e){if(serial")
assert(page.includes('function compareDrag(h)')&&page.includes('if(h0){now=end'))
page=page.replace('<th>已压埂</th>','<th>已压埂</th><th>已越埂</th>').replace('bank:b,total,entered','bank:b,beyond,total,entered').replace("pct(100*b/total)+'</td>'","pct(100*b/total,2)+'</td><td>'+pct(100*beyond/total,2)+'</td>'").replace('20% 仅作敏感性检验。','20% 仅作敏感性检验。压埂指落在右侧埂面，越埂指落在更远处，占比以本次模拟总质量为分母。')
put('play.html',page);put('T100S_84.html',load('T100S_84.html'),false);
for(let k of ['catalog.js','screw.html','screw.js','evidence.js','paper.css','report.html','checks/mass.json','checks/factors.csv','checks/decomposition.csv','checks/trace_equivalence.json'])put(k,load(k));
put('NOTICE.txt',load('ui/vendor/three/LICENSE')+'\n'+load('ui/vendor/gifenc/LICENSE.md'),false);
put('ready','T100S V6 · 605 · PRE-FIELD_READY\n',false);
assert.equal(all,1210099);
console.log('packed',out,'bytes',all,'trajectories');
fs.writeFileSync(path.join(dest,"temp-audit.json"),JSON.stringify(manifest));
