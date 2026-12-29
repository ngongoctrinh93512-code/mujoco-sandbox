"""Online safety reduction. This policy only sees the probe forecast, wind class and past telemetry."""
def reduce_now(p,history):
    if not history or history[-1]['base']!='continue': return False
    level=history[-1]['soc']
    drop=max(p['base_drop'],max(x['drop'] for x in history))
    stress=max(0.,max(x['ratio'] for x in history)-1.25)
    # Higher variation of the next bundle in wind conditions 4 and 5.
    factor=1.24+.20*(p['b']>=4)+.2*stress
    # Protect the longest loaded returns against convex power demand.
    if p['initial']==21:factor+=.17
    return level-19. < factor*drop

def action(p,history):
    return next((j for j in range(1,len(history)+1) if reduce_now(p,history[:j])),0)

