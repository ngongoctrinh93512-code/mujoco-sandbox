# Stream only geospatial observations, without pilot or account metadata
import gzip,json,zipfile,glob,sys,hashlib,xml.etree.ElementTree as ET
from pathlib import Path
want=set(sys.stdin.read().split())
with gzip.GzipFile(fileobj=sys.stdout.buffer,mode='wb',mtime=0) as g:
 for p in sorted(glob.glob('v1*/raw_selected/shards/*.zip')):
  with zipfile.ZipFile(p) as z:
   for name in z.namelist():
    rid=Path(name).stem
    if rid not in want:continue
    data=z.read(name);root=ET.fromstring(data)
    segments=[];times=0
    for node in root.iter():
     tag=node.tag.split('}')[-1]
     if tag=='coordinates' and node.text:segments.append(node.text.strip())
     if tag=='when':times+=1
    g.write((json.dumps([rid,Path(p).name,hashlib.sha256(data).hexdigest(),times,segments])+'\n').encode())
