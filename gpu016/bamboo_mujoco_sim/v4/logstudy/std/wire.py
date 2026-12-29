import struct,collections
def parse(b):
 i=0; out=collections.defaultdict(list)
 def var():
    nonlocal i
    n=0
    for j in range(10):
        x=b[i];i+=1;n|=(x&127)<<(7*j)
        if x<128:return n
    raise ValueError()
 while i<len(b):
    t=var();f=t>>3;w=t&7
    if f<=0 or f>=1<<29:raise ValueError()
    if w==0:v=var()
    elif w==2:
        n=var();v=b[i:i+n];i+=n
        if len(v)!=n:raise ValueError()
    elif w in (1,5):
        v=struct.unpack_from('<d' if w==1 else '<f',b,i)[0];i+=8 if w==1 else 4
    else:raise ValueError()
    out[f].append(v)
 return dict(out)
