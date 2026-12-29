"""Causal arbitration between the two policies for the same representation.
A rejected candidate leaves the flight unchanged. A proposal cannot be repeated
after rejection. Only the same controllers' own proposed transitions are candidates.
"""
import boost_policy
import marginal_policy
def choose(launch,adjust,hs):
    assert launch['initial']==adjust['initial']
    if adjust['rule']=='static':return 0,0
    nominal=adjust['kg']
    for k,o in enumerate(hs,1):
        if o['base']!='continue':break
        prefix=hs[:k]
        left=boost_policy.choose(launch,prefix)
        right=marginal_policy.choose(adjust,prefix)
        # Charge and tension are observed at the end of the completed lap.
        cost=boost_policy.charge(prefix,adjust['model'],adjust['height'])
        margin=o['soc']-19.-cost
        if any(t==k and d<0 for t,d in (left,right)):
            if margin<1.+2.*(adjust['b']>=4) or (left==right and margin<4.):
                return k,-6
            continue
        offers={d for t,d in (left,right) if t==k and d>0}
        for d in sorted(offers,reverse=True):
            a=next(x for x in adjust['alternatives'] if x['d']==d)
            # An observed peak is only a leading indicator. It is never relabeled
            # as the simulator's sustained tension or a confirmed overload.
            scaled=o['ratio']*(nominal+d)
            if scaled>=110.:continue
            if margin-a['charge']<adjust['tail'][0 if k==1 else 1]:continue
            if a['retie']>=.15:continue
            return k,d
    return 0,0
