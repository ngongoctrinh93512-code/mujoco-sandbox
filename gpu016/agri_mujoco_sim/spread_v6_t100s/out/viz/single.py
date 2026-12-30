import json,base64,zlib,re,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from wire import pack
def blob(k):
 path=Path(k)
 if k.startswith('data/'):raw=pack(path)
 else:raw=zlib.compress(path.read_bytes().split(b'=',1)[1][:-1])
 return k,base64.b64encode(raw).decode()
if __name__=='__main__':
 cat=json.loads(Path('catalog.js').read_text()[15:-1])
 c=[r for r in cat if r['kind']=='replay' or r['kind']=='grid' and r['v']==6 or r['v']==6 and r['mat']=='urea' and r['rpm']==900 and r['q']==.9 and r['h']==3.5 and r['kind']!='grid']
 assert len(c)==99
 paths=['data/'+r['id']+'.js' for r in c]+['disc/900.js','disc/1200.js']
 with ProcessPoolExecutor(int(os.environ.get('N_WORKERS','10'))) as pool:data=dict(pool.map(blob,paths))
 aux={}
 for k,file in [('screw','screw.js'),('report','evidence.js')]:
  html=Path(k+'.html').read_text().replace('<link rel="stylesheet" href="paper.css">','<style>'+Path('paper.css').read_text()+'</style>').replace('<script src="'+file+'"></script>','<script>'+Path(file).read_text()+'</script>')
  html=re.sub('<footer class="note" id="files">.*?</footer>','',html)
  html=re.sub('<nav>.*?</nav>','<nav><a href="#" onclick="window.close();return false">关闭并返回</a></nav>',html)
  aux[k]=base64.b64encode(html.encode()).decode()
 head=Path('play.html').read_text().replace('<script src="catalog.js"></script>','<script>window.CATALOG='+json.dumps(c,ensure_ascii=False)+';window.payload='+json.dumps(data)+';window.aux='+json.dumps(aux)+'</script>')
 head=head.replace('href="screw.html"','href="#" onclick="auxPage(\'screw\');return false"').replace('href="report.html"','href="#" onclick="auxPage(\'report\');return false"')
 head=head.replace('function inject(path){',Path('unpack.js').read_text()+'\nfunction unused(path){')
 head=re.sub(r' const bytes=typeof Uint8Array.*?new Int16Array\(bytes.buffer\);',' const pts=d.decoded;delete d.decoded;',head,flags=re.S)
 assert 'const pts=d.decoded' in head
 head=head.replace('if(mode===2&&k===\'v\')continue;',"""if(k==='v'){s+='<p>便携版固定 6 m/s。完整目录版可比较 4、5、6、7 m/s。</p>';continue}
   if(mode===2){s+='<p>便携版四格选用尿素、900 rpm、3.5 m、0.9 kg/s。其余组合数值见验收页。</p>';break}""")
 head=head.replace("s+=row(fertilizer,'mat',p.mat);","if(mode!==2)s+=row(fertilizer,'mat',p.mat);")
 head=head.replace("if(k==='rpm'||k==='v')p.effect='base'","p.effect='base'").replace("else if(k==='mat')p.mat=v;","else if(k==='mat'){p.mat=v;p.effect='base'}")
 head=head.replace('单项机制 · 非标准项仅开放 900 rpm、6 m/s','单项机制 · 便携版限尿素 900 rpm、3.5 m、0.9 kg/s').replace('改动转速或速度时恢复标准工况','更改参数时恢复标准工况').replace('离线仿真','单文件版')
 head=head.replace(' · 未计算',' · 未收录')
 head+='\n<!--\n'+Path('ui/vendor/three/LICENSE').read_text()+Path('ui/vendor/gifenc/LICENSE.md').read_text()+'\n-->\n'
 Path('T100S_84.html').write_text(head);print('size',len(head))
