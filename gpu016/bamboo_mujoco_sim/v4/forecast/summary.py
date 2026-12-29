from routes import *
import hashlib
TRIALS=2000
MEAS=['line','copy','fullcopy','main','best','pure','older','blend']

def cluster_ci(g):
    """Site-cluster percentile bootstrap, paired medians and mean hit-rates.
    Resample all records in a site together. Sorting once saves work."""
    idx,sites=pd.factorize(g.site_id)
    if len(sites)<2:return {}
    rng=np.random.default_rng(4371)
    weights=rng.multinomial(len(sites),np.ones(len(sites))/len(sites),TRIALS).astype(np.uint16)[:,idx]
    def med(x):
        y=np.asarray(x)
        perm=np.argsort(y);vals=y[perm];w=np.cumsum(weights[:,perm],axis=1,dtype=np.int32)
        n=w[:,-1]
        lo=np.argmax(w>(n[:,None]-1)//2,axis=1);hi=np.argmax(w>n[:,None]//2,axis=1)
        return .5*(vals[lo]+vals[hi])
    def ci(v):return list(np.quantile(v,[.025,.975]))
    v={k:med(g[k+'_cte']) for k in ['line','copy','fullcopy','main','best']}
    h={k:weights.astype(float)@g[k+'_covered'].values/weights.sum(axis=1) for k in ['line','main','best']}
    out={k+'_cte':ci(y) for k,y in v.items()}
    out.update({k+'_covered':ci(y) for k,y in h.items()})
    out.update({k+'_minus_'+r:ci(v[k]-v[r]) for k,r in [('main','line'),('main','copy'),('main','fullcopy'),('best','main')]})
    out['gain_coverage']=ci(h['best']-h['main'])
    return out

def overall(g,bootstrap):
    s=dict(n=len(g),sites=g.site_id.nunique(),future=int(g.n_laps.sum()))
    if g.empty:return s
    for col in g:
        if col.endswith(('_covered','_covered5')) or col in ['precision10','matched_candidates10']:
            s[col]=float(g[col].mean())
        elif col.startswith(tuple(m+'_' for m in MEAS)) and col.endswith(('_cte','_frechet','_p90','_empty','_loaded','_along')):
            if g[col].count():s[col]=float(g[col].median())
    s['main_cte_q90']=float(g.main_cte.quantile(.9))
    s['main_beats_copy']=float((g.main_cte<g.copy_cte).mean())
    s['main_beats_line']=float((g.main_cte<g.line_cte).mean())
    s['diversity_m']=float(g.diversity_m.median())
    for k in ['pure','older','blend']:
        if k+'_cte' not in g:continue
        h=g[g[k+'_cte'].notna()]
        s[k+'_n']=len(h)
        if len(h):
            s[k+'_main']=float(h.main_cte.median());s[k+'_copy']=float(h.copy_cte.median())
    if bootstrap:s['ci95']=cluster_ci(g)
    return s

if __name__=='__main__':
    d=records()
    z=pd.read_csv(ROOT/'by_lap.csv.gz')
    # Median over future round trips per record; hit-rates use means; each record contributes equally.
    keys=['record_id','site_id','split','agree']
    agg={k:('mean' if k.endswith(('_covered','_covered5')) or k in ('precision10','matched_candidates10') else 'median')
         for k in z if k not in keys+['lap','best_p90_index']}
    g=z.groupby(keys,as_index=False).agg(agg)
    g['n_laps']=g.detected-1
    g.to_csv('by_record.csv.gz',index=False,float_format='%.9g')
    d['agree']=(d.detected==d.platform_laps).astype(int)
    d['usable']=d.detected>=2
    d[['record_id','site_id','split','platform_laps','detected','agree','usable','sha256']].to_csv('eligibility.csv',index=False)
    obj={}
    for split in ['confirm','test','geometry','new2500','day','dev']:
        sub=[split] if split!='new2500' else ['confirm','test','geometry']
        a=d[d.split.isin(sub)]; h=g[g.split.isin(sub)];f=z[z.split.isin(sub)&(z.lap==2)].copy();f['n_laps']=1
        obj[split]=dict(total=len(a),sites=a.site_id.nunique(),match=int(a.agree.sum()),zero=int((a.detected==0).sum()),
            single=int((a.detected==1).sum()),platform_multi=int((a.platform_laps>=2).sum()),
            platform_multi_usable=int(((a.platform_laps>=2)&a.usable).sum()),
            all=overall(h,True),matched=overall(h[h.agree==1],True),disagree=overall(h[h.agree==0],False),
            first_next=overall(f,False))
        s=obj[split]['all']
        print(split,{k:round(s[k],4) for k in ['n','future','line_cte','copy_cte','fullcopy_cte','main_cte','best_cte','main_covered','best_covered','main_covered5','best_covered5','precision10']})
    (ROOT/'summary.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
