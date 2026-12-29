"""Lock all controls and matched tests prior to evaluation."""
from paired_fit import prior_risk,train
from sprint_fit import *
from sprint_protocol import offset,REPS
from sprint_transfer import model,configuration
from sprint_runtime import decide
def directive(i,rule='static',**kw):return dict(initial=int(i),rule=rule,**kw)
def build():
    local,fit_table=fit()
    assert local==load(D/'local.json')
    _,params=train()
    assert params==load(D/'paired_fit.json')
    probe,_=model();assert probe==load(D/'probe.json')
    past=load('code/confirm.json')
    power=load('code/power.json')['rows']
    split=load('code/split.json')['rows']
    views={m:embed(m) for m in VARS}
    # Quantiles from the 14 source sites only for the probe version.
    cal=views['5B_full'][T,17,:,-2:].sum(2).mean(1)
    low,medium=np.quantile(cal,[.25,.5])
    logs=[];rows=[]
    for s,b in keys:
        j=S.index(s);pol={}
        ix=past['keys'].index([s,b])
        for m,v in past['policies'].items():
            pol['prior/'+m]=directive(v[ix])
        for m,a in local.items():
            i=a[s];pol['static/'+m]=directive(i)
            if m not in VARS:continue
            v=fit_table[(fit_table.site==s)&(fit_table.method==m)&(fit_table.selected==1)].iloc[0]
            assert int(v.i)==i
            risk=prior_risk(m,s,i,views[m])
            h,speed,mass=actions(s)[ALL_IDS.index(i)]
            if i>=19:
                pol['learned/'+m]=directive(i,'paired',kg=mass,b=b,drop=v['drop'],risk=risk,up=params['up'],down=params['down'])
            else:pol['learned/'+m]=directive(i)
        if s in SIX:
            g=SIX.index(s)*5+b-1
            row=power[g];assert row['site']==s and row['b']==b
            for name,i in row['controls'].items():
                if not name.startswith('local/'):pol[name]=directive(i)
                else:assert pol['prior/'+name.split('/')[1]]['initial']==i
            for p in row['proposals']:
                m=p['mode']
                pol['pooled/'+m]=directive(p['initial'])
                for rule in ['reserve','terminal','power']:
                    pol[rule+'/'+m]=dict(p,rule=rule)
                v=probe[m][g];i=v['initial']
                assert v['site']==s and v['b']==b
                assert list(actions(s)[ALL_IDS.index(i)])==configuration(j,i)
                risk=prior_risk(m,s,i,views[m])
                pol['probe/'+m]=dict(v,rule='adaptive',risk=risk,tier=int(risk<low)+int(risk<medium))
                pol['probe_fixed/'+m]=directive(i)
            for p in split[g]['proposals']:pol['split/'+p['mode']]=dict(p,rule='split')
        rows.append(dict(site=s,b=b,policies=pol))
    files=['code/'+k+'.py' for k in ['sprint','sprint_fit','sprint_sim','sprint_old','sprint_protocol','sprint_runtime','sprint_lock','sprint_transfer','paired_fit','height_actions','fast_actions','heldout','bank','terminal_rule','power_rule','reserve']]
    files+=['code/'+k+'.json' for k in ['power','split','confirm','height','terminal']]
    return dict(rows=rows,reps=REPS,seed_offsets=[offset(r) for r in range(1,REPS+1)],
        primary='learned/5B_full',source_only='probe/5B_full',legacy_reps=[1],source_cutoffs=[low,medium],
        criterion='mean scheme A net per hour strictly above all others, at least as many passes and no more contacts, matched six-site and full twenty-site tests',
        sha={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files})
if __name__=='__main__':
    p=build();dst=Path('code/sprint_lock.json')
    if dst.exists():assert p==load(dst)
    else:dst.write_text(json.dumps(p,allow_nan=False))
    print('initial cases',sum(len(set(v['initial'] for v in row['policies'].values())) for row in p['rows'])*p['reps'])
    print('methods',len(p['rows'][0]['policies']),len(p['rows'][5]['policies']))

