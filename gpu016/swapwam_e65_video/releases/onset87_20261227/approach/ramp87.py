"""Counterfactual request only. Apply earlier than existing downstream clearance/attitude checks."""
from math import isfinite
S=(5,10,20,40,80,120)
def request(before,cap,s,vxy,saved):
    """For loaded cruise only. s=(position at hook X)-(current X), X along the historical A to B axis."""
    if saved is None or len(saved)!=len(S) or not 5<=s<120:return before
    if not all(map(isfinite,[s,vxy,cap,before,*saved])) or vxy<0 or cap<=before:return before
    j=next(i for i,m in enumerate(S) if m>s)
    r=(s-S[j-1])/(S[j]-S[j-1])
    ref=saved[j-1]*(1-r)+saved[j]*r
    k=min(1.,(120.-s)/40.)
    return min(cap,before+k*min(1.,max(0.,ref-vxy)))

