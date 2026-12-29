"""Bounded final-leg adjustment, constant load whenever the remaining trip count is ambiguous."""
def change(policy,history):
    if not policy['allow'] or policy['initial']!=20 or not history:return False
    row=history[-1]
    if row['base']!='continue' or row['swing']>23.0 or row['ratio']>1.48:return False
    soc=row['soc']
    # Only in the single remaining lap band. Require at least 19% after a stressed draw.
    d=policy['base_drop'];u=policy['next_drop']
    upper=max(h['drop'] for h in history)
    remaining=soc-19.
    return 1.22*max(upper,u)+.5<=remaining<1.94*d

