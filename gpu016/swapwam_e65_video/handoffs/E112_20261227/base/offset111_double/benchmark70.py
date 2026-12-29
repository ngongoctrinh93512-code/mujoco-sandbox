"""Offline evaluator for complete paired cohorts. The policy only receives a copy of its current observation."""
from pathlib import Path
import sys,os,math,copy,json,hashlib
from collections import Counter
here=Path(__file__).resolve().parent
def dependency(day,folder):
    local=here.parent/day/'work'
    return local if local.is_dir() else Path('/data/swapwam_e65_video/releases')/folder/'work'
B=dependency('E69','rigging_20261227')
C=dependency('E68','approach_20261227')
sys.path[:0]=[str(B),str(C)]
from contract import audit,compare,require
def trace(env,act,seed):
    """Trusted execution wrapper for Shift69. Code isolation must be supplied separately."""
    obs,info=env.reset(seed=seed)
    full=[];h=hashlib.sha256()
    for i in range(10000):
        require(env.observation_space.contains(obs),'invalid observation')
        for name,t in sorted(obs.items()):
            import numpy as np
            a=np.asarray(t)
            h.update(repr((name,a.shape,a.dtype.str)).encode());h.update(a.tobytes())
        choice=act(copy.deepcopy(obs))
        require(env.action_space.contains(choice) and obs['mask'][int(choice)],'masked action')
        full.append([i,h.hexdigest(),int(choice),float(obs['instruments'][6])])
        obs,_,done,tr,info=env.step(choice)
        require(not tr and not info,'unexpected side channel')
        if done:
            a=env.audit();audit(a)
            require(a['steps']==len(full),'trace length')
            return dict(a,log=full)
    raise RuntimeError('unresolved mission')
def check_log(report,legacy):
    log=report['log']
    if not legacy:
        require(len(log)==report['steps'] and len(log)>0,'complete transcript required')
    last=-1
    for i,(step,digest,action,soc) in enumerate(log):
        require(type(step)==int and last<step<report['steps'] and (legacy or step==i),'step')
        require(type(digest)==str and len(digest)==64 and all(c in '0123456789abcdef' for c in digest),'digest')
        require(type(action)==int and 0<=action<=12 and 0<=soc<=100,'action')
        last=step
    return log
def evaluate(manifest,ref,trial,*,legacy=False):
    """Externally fixed mapping of case IDs to trusted task specifications. Diagnostics alone cannot qualify RL."""
    require(set(manifest)==set(ref)==set(trial) and len(manifest)>0,'missing or extra scenario')
    require(len({json.dumps(x,sort_keys=True) for x in manifest.values()})==len(manifest),'duplicate specification')
    counts=Counter();pairs=[];rows=[]
    for name,spec in manifest.items():
        a=ref[name];b=trial[name]
        require(a['spec']==b['spec']==spec,'task mismatch')
        verdict=compare(a,b)
        x=check_log(a,legacy);y=check_log(b,legacy)
        first=None
        for i,j in zip(x,y):
            require(i[:2]==j[:2] and i[3]==j[3],'different evidence before action divergence')
            if i[2]!=j[2]:first=i[0];break
        if first is None:
            require(x==y and a['records']==b['records'] and a['metrics']==b['metrics'],'unexplained divergence')
        counts[verdict['status']]+=1
        rows.append(dict(id=name,first_change=first,**verdict))
        if 'wh' in verdict:
            require(abs(a['metrics']['kg']-b['metrics']['kg'])<1e-6,'mass')
            pairs.append((a['metrics'],b['metrics']))
    out=dict(n=len(rows),paired=len(pairs),status=dict(counts),rows=rows,legacy=legacy)
    for label,m in [('baseline',ref),('candidate',trial)]:
        out[label]={k:sum(v['metrics'][k] for v in m.values()) for k in ('orders','delivered','finished','low','swaps','interventions')}
    if pairs:
        out['equal_work_only']={k:[sum(p[j][k] for p in pairs) for j in (0,1)] for k in ('kg','seconds','wh')}
    out['eligible_for_independent_review']=bool(not legacy and counts['pareto_candidate'] and set(counts)<={'pareto_candidate','tie'})
    return out
def test():
    def read(method):
        return {n:json.loads((B/'runs'/(n+'_coarse_'+method+'.json')).read_text()) for n in ['R4511853386','R7875193180']}
    ref=read('adaptive');trial=read('pack');cases={k:v['spec'] for k,v in ref.items()}
    results={k:evaluate(cases,ref,read(k),legacy=True) for k in ['pack','fixed','keep']}
    assert results['pack']['status']=={'tie':2} and results['fixed']['status']=={'tie':2}
    assert results['keep']['status']=={'new_failure':2} and 'equal_work_only' not in results['keep']
    for mode in ['omission','view','prefix','weight','failure','utility','shortlog']:
        z=copy.deepcopy(trial);k=next(iter(z));v=z[k]
        if mode=='omission':del z[k]
        if mode=='view':v['spec']['view']='sequence'
        if mode=='prefix':v['log'][0][1]='0'*64
        if mode=='weight':v['metrics']['kg']+=1
        if mode=='failure':v['metrics']['failure']='abort'
        if mode=='utility':v['net_reward']+=1
        try:evaluate(cases,ref,z,legacy=mode!='shortlog')
        except ValueError:continue
        raise AssertionError(mode)
    return results
if __name__=='__main__':
    assert __debug__
    z=test()
    print('cohort regression',[(k,v['status']) for k,v in z.items()])
    if '--write' in sys.argv:(here/'benchmark.json').write_text(json.dumps(z,indent=2)+'\n')
    assert z==json.loads((here/'benchmark.json').read_text())

