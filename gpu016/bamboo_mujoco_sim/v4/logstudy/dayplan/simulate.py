"""V4.4 conditional day simulation. Standard library only. All heights relative to A."""
import argparse, json, csv, gzip, math, random
from pathlib import Path
from weights import draw_weights
from trajectory import trace

def features(d,z,w,m):
    return [1.,d/300,max(z,0)/100,max(-z,0)/100,w/2,(m-70)/30]

def cost(route,kg,p,extra=0,scale=(1.,1.)):
    x=features(math.hypot(route['x_m'],route['y_m']),route['dz_m'],route.get('wind_ms',1),kg)
    clock=max(25.,sum(a*b for a,b in zip(x,p['clock'])))*scale[0]+extra
    kw=max(4.,sum(a*b for a,b in zip(x,p['kw'])))*scale[1]
    return clock,clock*kw/3.6

def single(route,kg,p):
    return cost(route,kg,p,p['overhead_s'])

def plan(cfg,p,seed,scale=(1.,1.)):
    if set(cfg)-set('model target_kg routes start_pct reserve_pct swap_s capacity_wh seed draws'.split()):
        raise ValueError('Unexpected input. Only planned task fields are allowed')
    m=cfg['model']
    start,reserve,cap,swap=[float(cfg.get(k,v)) for k,v in [('start_pct',100),('reserve_pct',10),('capacity_wh',2152.5),('swap_s',90)]]
    total=round(cfg['target_kg']*1000)
    routes=cfg['routes']
    if not (0<=reserve<start<=100 and math.isfinite(cap) and cap>0 and 0<swap<86400 and routes and total>=len(routes)):
        raise ValueError('Invalid battery or day configuration')
    budget=(start-reserve)*cap/100
    overhead=p['overhead_s']/2
    rng=random.Random(seed)
    rows=[]
    sortie=0
    for site,r in enumerate(routes,1):
        if set(r)-set('x_m y_m dz_m wind_ms terrain_m corridor_m clearance_m sling_m lateral_sd_m'.split()):
            raise ValueError('Unexpected route field')
        if not (all(math.isfinite(r[t]) for t in ['x_m','y_m','dz_m']) and math.hypot(r['x_m'],r['y_m'])>0 and 0<=r.get('wind_ms',1)<math.inf):
            raise ValueError('Invalid geometry or wind')
        kg=(total//len(routes)+int(site<=total%len(routes)))/1000
        weights=draw_weights(kg,m,p['weights'],rng.getrandbits(48))
        group=[]
        used=0.
        for w in weights:
            sec,wh=cost(r,w,p,scale=scale)
            kw=wh*3.6/sec
            # Reserve the current final landing. A new loop replaces that landing.
            if group and used+wh+kw*overhead/3.6>budget:
                group[-1]['last']=True
                group=[]
                used=0.
            if not group:
                sortie+=1
                used=kw*overhead/3.6
            item=dict(lap=len(rows)+1,sortie=sortie,site=site,model=m,kg=w,first=not group,last=False,seed=rng.getrandbits(48),kw=kw,seconds=sec)
            rows.append(item)
            group.append(item)
            used+=wh
        group[-1]['last']=True
    wall=energy=0.
    for a in rows:
        if a['first']:
            soc=start
            if a['sortie']>1:
                wall+=swap
        a['seconds']+=overhead*(int(a['first'])+int(a['last']))
        wh=a['seconds']*a['kw']/3.6
        a.update(wh=wh,begin_s=wall,begin_wh=energy,soc_start=soc,soc_end=soc-wh*100/cap)
        soc=a['soc_end']
        a['over_budget']=bool(soc<reserve-1e-7)
        wall+=a['seconds']
        energy+=wh
    summary=dict(model=m,target_kg=total/1000,kg=round(math.fsum(a['kg'] for a in rows),3),laps=len(rows),sorties=sortie,s=math.fsum(a['seconds'] for a in rows),pp=energy*100/cap,wh=energy,wall_s=wall,over_budget=sum(a['over_budget'] for a in rows),seed=seed)
    return summary,rows

def sample(cfg,p):
    """Choose an actual generated trajectory nearest the marginal medians; no observations."""
    n=cfg.get('draws',31)
    if type(n)!=int or n<1 or n>1001: raise ValueError('Invalid draw count')
    rng=random.Random(cfg.get('seed',44))
    sims=[]
    for i in range(n):
        scale=rng.choice(p['residuals']) if i else [1.,1.]
        seed=rng.getrandbits(48)
        a,_=plan(cfg,p,seed,scale)
        sims.append((a,scale))
    keys=['laps','s','pp','sorties']
    quant={k:sorted(a[k] for a,_ in sims) for k in keys}
    best,scale=min(sims,key=lambda pair:sum(abs(pair[0][k]/quant[k][n//2]-1) for k in keys))
    a,b=plan(cfg,p,best['seed'],scale)
    a['scales']=scale
    for k,x in quant.items():
        for f,q in [('lo',.05),('hi',.95)]:
            a[f+'_'+k]=x[round((n-1)*q)]
    return a,b

def dump(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def frames(cfg,rows):
    prev=None
    for a in rows:
        extra={k:a[k] for k in ['lap','sortie','site','kg']}
        if prev and a['first']:
            for j in range(1,math.ceil(a['begin_s']-prev['day_s']-1e-8)):
                yield dict(prev,day_s=prev['day_s']+j,phase='swap',power_kw=0.,kg=0.)
        points=trace(a,cfg['routes'][a['site']-1])
        for j,r in enumerate(points):
            if prev and not a['first'] and j==0: continue
            prev=dict(r,**extra,day_s=a['begin_s']+r['t_s'],day_wh=a['begin_wh']+r['energy_wh'])
            yield prev

def export(cfg,summary,rows,out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    dump(out/'laps.csv',rows)
    from itertools import groupby
    sorties=[]
    for i,g in groupby(rows,key=lambda a:a['sortie']):
        q=list(g)
        sorties.append(dict(sortie=i,site=q[0]['site'],laps=len(q),kg=sum(a['kg'] for a in q),seconds=sum(a['seconds'] for a in q),wh=sum(a['wh'] for a in q),soc_end=q[-1]['soc_end'],over_budget=q[-1]['over_budget']))
    dump(out/'sorties.csv',sorties)
    with gzip.open(out/'trajectory.csv.gz','wt',compresslevel=3,newline='') as f:
        last=-1
        for i,r in enumerate(frames(cfg,rows)):
            if i==0:
                w=csv.DictWriter(f,fieldnames=list(r))
                w.writeheader()
            assert r['day_s']>last and r['day_s']-last<=1.00001
            last=r['day_s']
            w.writerow({k:round(v,7) if isinstance(v,float) else v for k,v in r.items()})
    assert abs(last-summary['wall_s'])<1e-5 and abs(r['day_wh']-summary['wh'])<1e-5
    (out/'summary.json').write_text(json.dumps(dict(summary,frames=i+1),indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('config',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--params',type=Path,default=Path(__file__).with_name('params.json'))
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text())
    params=json.loads(args.params.read_text())[cfg['model']]
    summary,rows=sample(cfg,params)
    export(cfg,summary,rows,args.out)
    print(json.dumps(summary,indent=2))
