"""Evaluate the value of one load change on board from information available at a completed lap."""
from boost_policy import charge
def proposal(p,hs):
    o=hs[-1]
    if o['base']!='continue':return 0
    nominal=p['kg']
    rough=int(p['b']>=4)
    cost=charge(hs,p['model'],p['height'])
    budget=o['soc']-19.
    if budget>1.79*max(cost,1.):return 0
    # Use measured peak load and swing from the just completed lap. Estimate changes
    # with the conditional response model, never use observations on the upcoming lap.
    load=o['ratio']*nominal
    low=budget-cost
    score=0.;choice=0
    for a in p['alternatives']:
        d=a['d']
        left=low-a['charge']
        peak=load+a['strain']
        swing=o['swing']+a['sway']
        if d<0:
            if low>=1.+3.*rough+2.*(nominal>=85):continue
            if left<=low:continue
        else:
            if o['ratio']>=1.46 or o['swing']>=23. or peak>122. or swing>24.:continue
            if left<max(1.5+3.5*rough,p['tail'][int(len(hs)>1)]):continue
            if d>4 and (rough or nominal>82. or peak>112. or left<4. or budget>1.69*cost):continue
        # Expected mass minus energy and a 45-second/12-kg re-tie. Convert hourly net
        # into a time opportunity cost using the current launch value estimate.
        price=.16448169275842278
        electricity=.0007936234346310782
        tie=12.+(45.*max(0.,p['hourly']+40.005397789686)/3600.+23.2*electricity)/price
        gain=d-tie*a['retie']-19.7*a['charge']*electricity/price
        buffer=2.+3.*rough+1.*(nominal>=85)
        # A cubic loss near depletion makes a preventive reduction economical only
        # when the projected operating margin is small and the action helps.
        def risk(z):return max(0.,buffer-z)**3
        gain+=.18*(risk(low)-risk(left))
        if gain>score:score=gain;choice=d
    return choice
def choose(p,history):
    if p['rule']=='static':return 0,0
    for k,o in enumerate(history,1):
        if o['base']!='continue':break
        delta=proposal(p,history[:k])
        if delta:return k,delta
    return 0,0
