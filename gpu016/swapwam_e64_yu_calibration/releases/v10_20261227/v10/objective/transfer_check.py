from test import *
import pandas as pd
for f,h in json.loads((P/'fit.lock').read_text()).items():assert sha(P/f)==h
cfg=json.loads((P/'policies.json').read_text())
rows=[]
for l,j in e.read('jobs.json').items():
    k=l+'_persistent'
    boots=np.random.default_rng(836).integers(1024,size=(1500,1024))
    for sc in ['iid','persistent']:
        results={}
        for w in W:
            for tag,pol in cfg[k][str(w)].items():
                results[w,tag]=run(l,sc,j['cargo'],j['initial'],1024,7417,pol if tag=='Q' else tuple(pol))
            rows.append(pair(l+'_'+sc,w,'Q-linear',results[w,'Q'],results[w,'linear'],boots))
            if w:rows.append(pair(l+'_'+sc,w,'Q-own0',results[w,'Q'],results[0,'Q'],boots))
save('transfer.csv',rows)
c=pd.DataFrame(rows)
print(c[c.w.isin([5,60])].round(3).to_string(index=False))
