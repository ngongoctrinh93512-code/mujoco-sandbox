from fit83 import pair
def branch86(x,y):
    j=pair(x,y)
    if not x['decisions']:
        assert not y['decisions'] and j is None and not x['metrics']['finished']
        return None
    assert x['decisions'][0]==y['decisions'][0]
    u,v=x['decisions'][1],y['decisions'][1]
    assert {k:u[k] for k in u if k!='a'}=={k:v[k] for k in v if k!='a'}
    s=u['step']
    assert u['z'][11:14]==[1,0,0]
    # phase 2 targets are realised by discrete commands. First unwind speed by 2 x 0.5.
    cmds=[(1,1,0),(0,0,0),(1,1,1),(1,1,3),(1,1,4)]
    for r,a in ((x,u['a']),(y,v['a'])):
        assert tuple(t[2] for t in r['log'][s:s+3])==cmds[a]
    assert u['a']!=v['a'] and j==s+(0 if 1 in (u['a'],v['a']) else 2)
    return j-s
