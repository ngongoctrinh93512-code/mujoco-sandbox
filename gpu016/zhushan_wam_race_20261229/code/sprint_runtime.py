"""Decisions at landing depend only on observed history, the prior forecast and mission parameters."""
from reserve import action
from power_rule import revision
from terminal_rule import change
def decide(p,hs):
    rule=p['rule']
    if rule=='static':return 0,0
    if rule=='reserve':
        k=action(p,hs)
        return (k,-6) if k else (0,0)
    if rule in ('power','split'):return revision(p,hs)
    if rule=='terminal':
        k=next((q for q in range(1,len(hs)+1) if change(p,hs[:q])),0)
        return (k,4) if k else (0,0)
    assert rule in ('adaptive','paired')
    for k,r in enumerate(hs,1):
        if r['base']!='continue':break
        m=p['kg'];rough=p['b']>=4
        recent=max(h['drop'] for h in hs[:k])
        estimate=max(.95*p['drop'],recent)
        ratio=(r['soc']-19.)/max(estimate,1.)
        # Consider one intervention in the last-lap band only. Allow for convex power
        # consumption when already heavy and for increased mass variance in rough air.
        if ratio>=1.98:continue
        if rule=='paired':
            if m<74 or m>86:continue
            r0,r1,r2=p['down']
            a0,a1,a2=p['up']
            # Same observed consumption and charge features as the paired training records.
            available=(r['soc']-19.)/max(recent,1.)
            if available<r0+r1*rough+r2*(m==86):
                # Interpolate between the historically tested load classes. Limit the cost
                # of a preventive reduction under moderate bundle variance.
                return k,(-6 if m>=85 or available<1.16 else -4)
            if (m<=82 and p['risk']<a0 and available>=a1+a2*rough and
                r['ratio']<1.48 and r['swing']<23.):
                return k,(2 if rough or p['risk']>a0-.05 else 4)
            continue
        if ratio<1.16+.19*rough+.13*(m>=85):
            return k,-6 if rough or m>=85 else -4
        if m>82 or m<78 or r['swing']>23 or r['ratio']>1.48:continue
        if ratio<1.31+.19*rough:continue
        if p['tier']==2:return k,4
        if p['tier']==1:return k,2
    return 0,0

