"""Development data only. Store weights and policy definitions for subsequent evaluation."""
from learn import *
import pandas as pd,hashlib
main=dict(guard=True,compact=True)
specs={'Full':main,'Small':dict(main,mode='M1_WAM_Full17f'),'Frame':dict(main,mode='M3_RGB1f'),
       'Last':dict(main,mode='dit5b_single'),'Zero':dict(main,mode='dit5b_mask'),
       'NoPrior':dict(main,prior=False),'Sensors':dict(main,mode=None,prior=False),
       'Static':dict(main,memory=False),'Free':dict(main,guard=False,mask=False),
       'NoFallback':dict(main,guard=False),'Wide':dict(main,compact=False)}
def fit():
    assert fixed(D)==0
    check(**main);check()
    pols={f'P{i}':dict(fixed=i) for i in range(7)}
    pols.update(BC=dict(kw=dict(mask=False)),GatedBC=dict(kw=main),Rule=dict(rule=True),Score=dict(rank='dit5b'))
    for name,kw in specs.items():pols[name]=train(D,.08,**kw)
    return pols
def dev():
    pols=fit()
    out=[]
    for kw in [dict(),dict(guard=True),dict(compact=True),main,dict(main,mode=None,prior=False),dict(main,prior=False)]:
        for lam in [.02,.08,.32]:
            rows=[]
            for s,z in D.items():
                tr={k:v for k,v in D.items() if k!=s}
                rows.extend(play(z,train(tr,lam,**kw)))
            out.append([str(kw),lam,*metrics(rows),' '.join(str(r['i']) for r in rows)])
    pd.DataFrame(out,columns=['options','penalty','pass','contact','mean_net','utility','actions']).to_csv('results/development.csv',index=False)
    for name,pol in pols.items():
        rows=[r for z in D.values() for r in play(z,pol)]
        print(name,np.round(metrics(rows),2),''.join(str(r['i']) for r in rows))
    Path('results/models.json').write_text(json.dumps(pols,indent=1))
if __name__=='__main__':dev()
