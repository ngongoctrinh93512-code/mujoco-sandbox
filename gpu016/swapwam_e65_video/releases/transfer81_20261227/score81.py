"""Independent paired scoring. No environment imports and no reward changes."""
import numpy as np,sys,csv,json
from pathlib import Path
def save(name,rows):
    with (dest/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        for row in rows:w.writerow({k:round(float(v),6) if isinstance(v,(np.floating,float)) else v for k,v in row.items()})
def load(p):return json.loads(Path(p).read_text())
def data(name):return {v['case']:v for v in csv.DictReader(open(name))}
def score(r):
    i=r['case'];m=r['metrics']
    assert m['orders']==1 and not m['swaps'] and not m['interventions'] and m['finished']!=bool(m['failure'])
    row=dict(case=i,arm=r['profile'],finished=int(m['finished']),failure=m['failure'],signed=m['delivered'],low=m['low'],sec=m['seconds'],wh=m['wh'],net=m['delivered']-4*bool(m['failure'])-2*m['low']-.5*m['seconds']/(m['seconds']+120)-.5*m['wh']/(m['wh']+400),intervened=int(bool(r['changes'])),lower=r['lower'])
    if not m['finished']:return row
    g=truth[i];f=lambda k:float(g[k])
    a,b,c=r['records'][1:4];p=r['gates']['20']
    assert [a[1],b[1],c[1]]==['hook','release','receipt']
    assert r['wait'][0]<=r['descend'][0]<=r['dwell'][0]<r['unlink'][0]<=b[0]+1e-5 and .448<=c[0]-b[0]<=.501
    assert abs((r['unlink'][0]-r['dwell'][0])-8.8)<.005
    assert r['support'] and r['support'][0]<r['unlink'][0]
    row.update(mode=g['mode'],wait_s=r['descend'][0]-r['wait'][0],desc_s=r['dwell'][0]-r['descend'][0],wait_timeout=int(r['wait_timeout']),timeout=int(r['timeout']),touch_to_unlink=r['unlink'][0]-r['touch'][0],support_to_unlink=r['unlink'][0]-r['support'][0],support_to_unlink_pp=r['support'][1]-r['unlink'][1],pre_touch=r['early_contacts'],peak=r['peak'],touch_vz=r['touchdown_vertical'],touch_xy=r['impact_range'],min_loaded=r['heavy_min'],min_wait=r['settle_min'],max_wait_swing=r['swing'],A_bias=r['delta_z'],support_before=r['hold_pre_unlink'],tension_before=r['stop_kg'],legacy_sec=b[0]-a[0]-(f('d0')-f('h0')),legacy_pp=a[4]-b[4]-f('pp0'),legacy_end=b[0]-p[0]-f('orig20'),legacy_end_pp=p[1]-b[4]-f('origpp20'),real_dt=f('d')-f('h'),real_pp=f('pp'))
    for name,h in r['checks'].items():
        if not h:continue
        t=h['te']-h['ts'];pp=h['start'][1]-h['end'][1]
        z=dict(case=i,arm=r['profile'],signal=name,dt=t-row['real_dt'],dpp=pp-f('pp'),last=h['te']-p[0]-f('t20'),last_pp=p[1]-h['end'][1]-f('pp20'))
        sens.append(z)
        if name!='0.00_0':continue
        row.update(dt=z['dt'],dpp=z['dpp'],last=z['last'],last_pp=z['last_pp'],early=z['dt']-z['last'],early_pp=z['dpp']-z['last_pp'],delay_start=h['ts']-a[0],early_end=b[0]-h['te'],vs_support=h['te']-r['support'][0],confirm_lag=h['issued']-h['te'],low_to_unlink_wh=b[8]-h['end'][2],low_to_unlink_pp=h['end'][1]-b[4],vs_legacy_time=row['legacy_sec']-z['dt'],vs_legacy_pp=row['legacy_pp']-z['dpp'])
        for dist in ('100','60','40','20','10','5'):
            if dist not in r['gates']:continue
            u=r['gates'][dist]
            st=dict(case=i,arm=r['profile'],distance=dist,dt=h['te']-u[0]-f('t'+dist),dpp=u[1]-h['end'][1]-f('pp'+dist),dz=u[3]-h['end'][5]-f('z'+dist),dv=u[4]-f('v'+dist),dvz=u[5]-f('vz'+dist))
            gates.append(st)
            if dist=='20':row.update(dz=st['dz'],dv=st['dv'],dvz=st['dvz'])
    return row
def stats(group,k,v):
    x=np.array(v,float)
    if not len(x):return
    rng=np.random.default_rng(8100)
    q=np.percentile(rng.choice(x,(5000,len(x))).mean(1),[2.5,97.5])
    summary.append(dict(arm=group,metric=k,n=len(x),mean=x.mean(),mae=abs(x).mean(),median=np.median(x),p90abs=np.percentile(abs(x),90),minimum=x.min(),maximum=x.max(),positive=int(sum(x>1.e-6)),negative=int(sum(x<-1.e-6)),lower=q[0],upper=q[1]))
if __name__=='__main__':
    dest=Path(sys.argv[1]);dest.mkdir(exist_ok=True)
    modes=sys.argv[2:] or ['base','pace','unload']
    truth=data('truth81.csv')
    rows=[];sens=[];gates=[];summary=[];evidence={};pairs=[]
    prev=Path('../E79/wide/wide_data')
    if not prev.exists():prev=Path('/data/swapwam_e65_video/releases/wide80_20261227/wide_data')
    for branch in modes:
        reports=load(branch+'14.json')+load(branch+'16.json')
        assert len(reports)==len({r['case'] for r in reports})==48
        evidence[branch]={}
        for r in reports:
            assert r['profile']==branch
            i=r['case'];row=score(r)
            if branch=='base':
                z=load(prev/(i+'_tags.json'))
                assert z['hashes_digest']==r['hashes'] and z['metrics']==r['metrics'] and z['records']==r['records']
                assert bool(row['finished'])==(i in truth)
            else:
                assert i in evidence['base']
                if r['first_diff'] is not None:assert r['changes'] and r['first_diff']*.25+1.e-5>=r['changes'][0][0]
            evidence[branch][i]=row;rows.append(row)
        group=[r for r in evidence[branch].values() if r['finished']]
        for k in group[0]:
            if k not in ('case','arm','failure','mode','finished','signed','low'):stats(branch,k,[r[k] for r in group if k in r])
        print(branch,'completed',len(group),'failure',[(r['case'],r['failure']) for r in evidence[branch].values() if not r['finished']],flush=True)
        if branch=='base':continue
        for r in group:
            b=evidence['base'][r['case']]
            if not b['finished'] or b['low'] or r['low']:continue
            pair=dict(case=r['case'],arm=branch)
            for k in ('sec','wh','min_loaded','min_wait','peak','touch_vz','touch_xy','max_wait_swing','timeout','support_before','wait_s','desc_s','dt','dpp','last','last_pp','early','early_pp','dz','dv','dvz'):
                if k not in r or k not in b:continue
                pair[k]=r[k]-b[k]
                if k in ('dt','dpp','last','last_pp','dz','dv','dvz'):pair['abs_'+k]=abs(r[k])-abs(b[k])
            pairs.append(pair)
        cur=[r for r in pairs if r['arm']==branch]
        for k in cur[0]:
            if k not in ('case','arm'):stats(branch+'-base',k,[r[k] for r in cur if k in r])
    for q in (rows,pairs):
        if not q:continue
        keys=dict.fromkeys(k for r in q for k in r);q[0]={**keys,**q[0]}
    save('metrics.csv',rows);save('summary.csv',summary);save('sensitivity.csv',sens);save('gates.csv',gates)
    if pairs:save('paired.csv',pairs)
