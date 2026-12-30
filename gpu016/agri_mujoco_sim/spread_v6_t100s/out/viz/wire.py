"""Lossless transport of the JS. SHA256 check before rename."""
import numpy as np,base64,re,sys,hashlib,zlib,struct,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
def pack(path):
 x=path.read_bytes();a,b=x.split(b'"xyz":"');s,c=b.split(b'"',1)
 n=int(re.search(b'"n":([0-9]+)',a)[1])
 z=4 if path.stem.startswith('replay') else 2
 p=np.frombuffer(base64.b64decode(s),dtype='<i'+str(z)).reshape(n,-1,3).copy()
 for _ in range(2):p[:,1:]=np.diff(p,axis=1)
 v=p.transpose(2,0,1).copy().view('u1').reshape(-1,z).T.tobytes()
 return zlib.compress(b'\0'.join([str(path).encode(),hashlib.sha256(x).hexdigest().encode(),a,c,v]),3)
def unpack(data):
 k,sha,a,c,v=zlib.decompress(data).split(b'\0',4);n=int(re.search(b'"n":([0-9]+)',a)[1])
 z=4 if b'replay_' in k else 2
 p=np.frombuffer(v,'u1').reshape(z,-1).T.copy().view('<i'+str(z)).reshape(3,n,-1).transpose(1,2,0)
 for _ in range(2):np.cumsum(p,axis=1,dtype='<i'+str(z),out=p)
 x=a+b'"xyz":"'+base64.b64encode(p.tobytes())+b'"'+c
 assert hashlib.sha256(x).hexdigest().encode()==sha
 path=Path(k.decode());temp=path.with_suffix('.tmp');temp.write_bytes(x);temp.replace(path)
if __name__=='__main__':
 if sys.argv[1]=='send':
  with ProcessPoolExecutor(8) as pool:
   for data in pool.map(pack,sorted(Path('data').glob(sys.argv[2]))):
    sys.stdout.buffer.write(struct.pack('<I',len(data))+data)
  sys.stdout.buffer.write(b'\0'*4)
 else:
  n=0;tot=0
  while True:
   size,=struct.unpack('<I',sys.stdin.buffer.read(4))
   if not size:break
   unpack(sys.stdin.buffer.read(size));n+=1;tot+=size
   if n%20==0:print(n,tot,flush=True)
  print('verified',n,tot)
