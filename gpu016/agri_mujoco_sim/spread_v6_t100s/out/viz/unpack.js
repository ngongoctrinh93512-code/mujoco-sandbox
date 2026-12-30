function read64(s){if(Uint8Array.fromBase64)return Uint8Array.fromBase64(s);let t=atob(s),a=new Uint8Array(t.length);for(let i=0;i<a.length;i++)a[i]=t.charCodeAt(i);return a}
function auxPage(id){let u=URL.createObjectURL(new Blob([read64(aux[id])],{type:'text/html;charset=utf-8'}));window.open(u,'_blank','noopener');setTimeout(()=>URL.revokeObjectURL(u),60000)}
async function inflate(path){
 const raw=read64(payload[path]),stream=new Blob([raw]).stream().pipeThrough(new DecompressionStream('deflate'));
 let bytes=new Uint8Array(await new Response(stream).arrayBuffer()),dec=new TextDecoder();
 if(path.startsWith('disc/')){DISC[path]=JSON.parse(dec.decode(bytes));return}
 let at=0;function next(){let stop=bytes.indexOf(0,at);if(stop<at)throw Error('轨迹文件损坏');let s=dec.decode(bytes.subarray(at,stop));at=stop+1;return s}
 if(next()!==path)throw Error('数据名不一致');next();
 let a=next(),c=next(),d=JSON.parse(a.slice(a.indexOf('=')+1)+'"xyz":""'+c.slice(0,-1)),n=d.n,L=d.len,M=n*L,z=d.int32?4:2,T=d.int32?Int32Array:Int16Array;
 if(bytes.length-at!==M*3*z)throw Error('数据长度不符');
 let vect=new T(3*M),tmp=new T(3*M),u=new Uint8Array(tmp.buffer);
 for(let j=0;j<z;j++)for(let i=0;i<3*M;i++)u[i*z+j]=bytes[at++];
 for(let k=0;k<3;k++)for(let i=0;i<n;i++){
  let v=0,s=0,b=i*L;for(let j=b;j<b+L;j++){v+=tmp[k*M+j];s+=v;vect[3*j+k]=s}
 }
 d.decoded=vect;VIZ[path.slice(5,-3)]=d
}
function inject(path){if(!queue.has(path))queue.set(path,inflate(path).finally(()=>queue.delete(path)));return queue.get(path)}
