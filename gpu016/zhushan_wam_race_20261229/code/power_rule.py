"""One intervention at most per simulated battery. No future outcomes or site identifiers."""
from reserve import reduce_now
from terminal_rule import change
def revision(p,hs):
    for j in range(1,len(hs)+1):
        part=hs[:j];h=hs[j-1]
        if h['base']!='continue':break
        if reduce_now(p,part):return j,-6
        if not change(p,part):continue
        # Increase only under sufficient power slack. The pressure index is a ranking,
        # never interpreted as a calibrated probability. Without a head use median risk.
        margin=p['base_margin']
        high=p['b']>=4
        forecast=max(p['next_drop'],max(x['drop'] for x in part))
        if h['soc']-19. >= (margin + .19*high)*forecast+.5:
            return j,4
    return 0,0

