import json,sys
from pathlib import Path
import numpy as np,pandas as pd
root=Path(__file__).resolve().parent
def first(a,threshold):
    wh=np.flatnonzero(a>threshold)
    return int(wh[0]) if len(wh) else None
def test(version,rid):
    p=root/version/rid;q=root/(version+'_ridge')/rid
    summary=json.loads((q/'summary.json').read_text())
    a=np.load(p/'control.npz')['x'];b=np.load(q/'control.npz')['x']
    # Each record is one substep. Use the first approach only.
    n=min(len(a),len(b));a=a[:n];b=b[:n]
    edge=summary['edge']
    end=min(first(a[:,1],edge-12) or n,first(b[:,1],edge-12) or n)
    assert end>1000 and np.allclose(np.diff(a[:end,0]),.002) and np.allclose(a[:end,0],b[:end,0])
    err=abs(a[:end]-b[:end])
    assert np.isfinite(err).all() and err.shape[1]==27
    row=dict(version=version,rid=rid,edge=edge,rise=summary['rise'],tested=end,end_t=a[end-1,0],success=summary['success'],reason=summary['failure'])
    for k,part in [('state',slice(1,7)),('range',slice(7,8)),('target',slice(8,11)),('ref',slice(11,14)),('controller',slice(14,23)),('force',slice(23,None))]:
        delta=err[:,part].max(1)
        i=first(delta,1e-8)
        row[k+'_first']=a[i,0] if i is not None else np.nan
        row[k+'_max']=delta.max()
        if k=='target' and i is not None:
            row['ahead']=edge-a[i,1]
            assert np.array_equal(a[i,:8],b[i,:8])
    if version=='local':assert not err.any(),row
    return row
if __name__=='__main__':
    d=pd.DataFrame([test(v,r) for r in ['R7875193180','R2196200444'] for v in ['full','local']])
    print(d.round(5).to_string(index=False))
    d.to_csv(root/'hidden.csv',index=False)
