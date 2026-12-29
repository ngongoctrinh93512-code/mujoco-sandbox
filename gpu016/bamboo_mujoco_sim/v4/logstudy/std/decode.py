from inspect_std import *
import collections,numpy as np
def node(d,p='',depth=0):
    o={}
    if depth>6:return {}
    for k,v in d.items():
        key=p+'.'+str(k)
        if len(v)>1:o[key+'_n']=len(v)
        for i,x in enumerate(v[:2]):
            kk=key if not i else key+'b'
            if isinstance(x,bytes):
                try:m=parse(x)
                except: 
                    o[kk+'_len']=len(x);continue
                o.update(node(m,kk,depth+1))
            else:o[kk]=x
    return o
def frames(f,idx):
 return [node(parse(a)) for a in parse(load(f))[idx]]
def arrays(rows):
 results={}
 for k in sorted(set().union(*rows)):
    ar=np.array([r.get(k,0.) for r in rows],dtype=float)
    typ=next(type(r[k]) for r in rows if k in r)
    if typ is int:
        ar=np.array([int(r.get(k,0))-(2**64 if r.get(k,0)>=2**63 else 2**32 if r.get(k,0)>=2**31 else 0) for r in rows],float)
    results[k]=ar
 return results
def both():return arrays(frames('sample_std_detail_url.bin',1)),arrays(frames('sample.bin',2))
