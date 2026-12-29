"""Compact policy runtime. No filesystem access or simulator state."""
def charge(hs,c,height):
    a=hs[-1];d=[h['drop'] for h in hs]
    x=[d[0],d[-1],sum(d)/len(d),max(d),a['soc'],max(0.,55.-a['soc']),a['swing'],a['ratio'],len(hs),float(len(hs)==1)]
    v=c[0]+sum(z*t for z,t in zip(c[1:],x))
    ref=max(d)*(1.14 if a['soc']<=55 else 1.06)+.03*max(0.,height-30)
    return ref+.5*max(-3.,min(4.,v-ref))
def choose(p,history):
    for k,o in enumerate(history,1):
        if o['base']!='continue':break
        if p['kg']<68:continue
        v=charge(history[:k],p['model'],p['height'])
        rem=o['soc']-19.
        ratio=rem/max(v,1.)
        slack=rem-v
        rough=float(p['b']>=4)
        lo,stress,hi,widen,stop,risk,heavy,tense=p['gate']
        if ratio>stop:continue
        if p['kg']>=72 and slack<lo+stress*rough+heavy*(p['kg']>=85)+tense*(o['ratio']>=1.42):
            return k,-6
        if (p['kg']<=86 and slack>=hi+widen*rough and o['swing']<23.
            and o['ratio']<1.48 and p['risk']<risk):
            return k,4
    return 0,0
