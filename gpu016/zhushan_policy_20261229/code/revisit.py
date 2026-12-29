"""Score separate, recurring-site adaptation and synthetic transfer diagnostics."""
from evaluate import *
from adapt import choose
import hashlib
def transfer():
    pred=json.load(open('encoder/transfer_pred.json'))
    lab=read('transfer')
    out=[]
    for s,z in {**D,**read('test')['sites']}.items():
        rec={'site':s,'split':'dev' if s in D else 'test',**lab[s]}
        for name in ['ego','rgb1','hist5']:
            rec[name]=np.mean([pred[s][name+'_'+str(i)] for i in [2601,2602,2603]])
        for mode in ['dit5b','dit5b_mask','dit5b_single','M1_WAM_Full17f','M3_RGB1f']:
            rec[mode]=z['enc'][mode]['H'][0]
        out.append(rec)
    d=pd.DataFrame(out)
    d.to_csv(R/'transfer_table.csv',index=False)
    for name,g in d.groupby('split'):
        print(name,len(g),'phase change',sum(g.phase_change),g.iloc[:,4:].sub(g.H,axis=0).abs().mean().round(3).to_dict())
def follow():
    a=read('adapt_policy')
    assert a['test_digest']==hashlib.sha256((R/'test.json').read_bytes()).hexdigest()
    assert (R/'adapt_policy.json').read_bytes()==Path('code/adapt_policy.json').read_bytes()
    rows=read('fresh')
    assert len(rows)==len({(r['seed'],r['i']) for r in rows})==124
    cells={(r['site'],r['b'],r['i']):r for r in rows}
    assert len(cells)==len(rows)
    Z=read('test')['sites']
    assert all(abs(net(r)-r['net_yuan_per_h_schemeA'])<.25 for r in rows)
    recs=[]
    for site,z in Z.items():
        assert choose(z)==a['policies'][site]
        pol=choose(z)
        for name in ['P0','P3','Mean','Robust']:
            for b in a['ids']:
                r=cells[site,b,pol[name]]
                assert r['seed']==z['rows'][0][0]['seed']+b
                recs.append(dict(policy=name,flagged=pol['NoSwitch'],**r))
    d=pd.DataFrame(recs)
    d.to_csv(R/'fresh_episodes.csv',index=False)
    totals=[];diffs=[]
    for name,g in [('all',d),('screen',d[~d.flagged])]:
        t=g.groupby(['site','policy']).net_yuan_per_h_schemeA.mean().unstack()
        for p,rows in g.groupby('policy'):
            totals.append(dict(scope=name,policy=p,**rates(rows)))
            diffs.append(dict(scope=name,reference=p,**paired(t.Robust-t[p])))
    tab=pd.DataFrame(totals)
    tab.to_csv(R/'fresh_summary.csv',index=False)
    print(tab[['scope','policy','n','passed','contact','net','pooled','kg_h']].round(2))
    print(pd.DataFrame(diffs).round(3))
    pd.DataFrame(diffs).to_csv(R/'fresh_contrasts.csv',index=False)
    for p in ['P0','P3','Mean','Robust']:
        for b in [4,5]:
            if (R/'test6.json').exists():
                zz=read('test6')['sites']
                rr=[z['rows'][b][a['policies'][s][p]] for s,z in zz.items()]
                print('supplementary',p,b,metrics(rr))
if __name__=='__main__':
    transfer()
    if (R/'fresh.json').exists():follow()
