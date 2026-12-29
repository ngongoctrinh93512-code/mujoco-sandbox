"""A decision is a pure function of observed prefixes. (k,0), k>0 denotes a voluntary swap."""
from boost_policy import charge
from irl_policy_protocol import choose as old_choose

def choose(p,hs):
    if p['rule']!='irl':return old_choose(p,hs)
    rough=int(p['b']>=4)
    for k,o in enumerate(hs,1):
        if o['base']!='continue':break
        cost=charge(hs[:k],p['model'],p['height'])
        # Upper-tail residuals measured in SOC percentage points. A censored
        # response is only a lower bound; these are empirical guards, not guarantees.
        shut,trim,up=p['bounds'][int(k>1)]
        free=o['soc']-15.-cost
        if free < trim:
            down=p['down']
            if down is None or down['charge']>=0:
                if free<shut:return k,0
                continue
            if free-.6*down['charge']<shut:return k,0
            return k,-6
        if p['up'] is None or o['soc']-19.>1.76*max(1.,cost):continue
        a=p['up']
        if free-a['charge']<up or o['swing']>=23. or o['ratio']>=1.46:continue
        # Dynamic effects are estimates from paired interventions at fixed seeds.
        # A peak from the previous lap is never treated as a sustained overload.
        if o['ratio']*p['kg']+a['strain']>=110 or o['swing']+a['sway']>24:continue
        if a['retie']>=.15:continue
        seconds=max(1.,p['duration'])
        price=.16448169275842278
        power=.0007936234346310782
        burden=12.*price+45.*max(0.,p['hourly']+40.005397789686)/3600.+23.2*power
        net=(4.*price-burden*a['retie']-19.7*a['charge']*power)*3600./seconds
        if net+a['irl_delta']>0:return k,4
    return 0,0
