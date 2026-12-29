"""Frozen behavioral classifier. Labels are observed departures, not rewards or safe actions."""
from pathlib import Path
import json,numpy as np
P=Path(__file__).resolve().parent
MODEL=json.loads((P/'frozen.json').read_text(encoding='utf8'))
def probability(line,soc,lap,prev2,kg_last,elapsed):
    if line not in ('short','long'):raise ValueError("line must be 'short' or 'long'")
    b=MODEL[line]
    arrays=[np.atleast_1d(np.asarray(v,dtype=float)) for v in (soc,lap,prev2,kg_last,elapsed)]
    if any(x.ndim!=1 or x.shape!=arrays[0].shape for x in arrays):raise ValueError('Expected equal length vectors')
    x=np.column_stack(arrays)
    x[np.isnan(x[:,2]),2]=b['prev_fill']
    if not np.isfinite(x).all():raise ValueError('Non-finite features')
    z=(x-np.array(b['mu']))/np.array(b['sd'])
    logits=z@np.array(b['coef'])+b['intercept']
    return 1/(1+np.exp(-np.clip(logits,-50.,50.)))
def predict(line,soc,lap,prev2,kg_last,elapsed):
    return (probability(line,soc,lap,prev2,kg_last,elapsed)>=.5).astype(np.int64)
