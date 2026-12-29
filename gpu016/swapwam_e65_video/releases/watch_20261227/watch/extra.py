from forward import *
from reserve72 import Persistent
def overlay(a,r,tag):
    s=r['s'];sec=a.sec.to_numpy();loaded=r['x'][:,1]>0
    assert np.array_equal(sec,np.arange(len(s))) and np.array_equal(s,a.soc)
    down=s<=np.where(loaded,30.,25.)
    cross=r['cross'];low=np.isfinite(cross);seen=(sec<cross) if low else np.ones(len(s),bool)
    z=Persistent();p=np.array([z.update(v) for v in a['median']])
    out=[]
    for k,v in dict(t25=s<=25,t30=s<=30,hist=a['median'].to_numpy()<20,stable=p,load=down,union=down|p).items():
        v=v&seen;lead=cross-sec[v];on=v&~np.r_[False,v[:-1]]
        out.append(dict(sample=tag,rid=r['rid'],day=r['day'],rule=k,n=1,low=int(low),fp=int(v.any() and not low),early15=int((lead>=15).any()),active15=int(((lead>=15)&(lead<=60)).any()),active30=int(((lead>=30)&(lead<=60)).any()),starts=int(on.sum()),false_seconds=int((v&(r['target']>=20)).sum())))
    return out
def main():
    f=B/'inputs/yu.parquet'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((B/'E68/independent/approved_source.json').read_text())['sha256']
    data=pd.read_parquet(f,columns='work_date rid t_s local_x_m local_y_m vxy vup soc_pct load_kg'.split()).sort_values(['work_date','rid','t_s'])
    pop=pd.read_csv('population.csv').set_index('rid').why
    orig=dict(tuple(pd.read_csv('steps_forward.csv').groupby('rid')))
    seen=[];out=[];extras=[];dates=[]
    for day,g in data.groupby('work_date'):
        lines[day]='earlier'
        batch=[];ref=seen[-60:]
        for rid,z in g.groupby('rid'):
            if pop[rid]=='missing':
                i=np.flatnonzero(z.soc_pct.notna().values)
                if not len(i) or i[0]>100 or z.iloc[i[0]:].soc_pct.isna().any() or len(ref)<15:continue
                a=z.iloc[i[0]:].copy();a.t_s=a.t_s.astype(float)-float(a.t_s.iloc[0])
                if a.soc_pct.iloc[0]<20:continue
                r=unpack((rid,a))
                assert max(b['day'] for b in ref)<day
                xx=[];yy=[]
                for b in ref:
                    keep=np.arange(len(b['s']))<b['cross'] if np.isfinite(b['cross']) else np.ones(len(b['s']),bool)
                    xx.append(b['x'][keep]);yy.append((b['s']-b['target'])[keep])
                lib=Library.__new__(Library)
                lib.x=np.vstack(xx);lib.y=np.concatenate(yy);lib.idx=np.cumsum([0]+list(map(len,xx[:-1])))
                v=direct(lib,r);out+=overlay(v,r,'extra')
                extras.append(v);dates.append(dict(day=day,rid=rid,delay=i[0]/10.,previous=len(ref),latest=max(b['day'] for b in ref)))
            elif pop[rid] in ('use','cold'):
                r=unpack((rid,z));batch.append(r)
                if rid in orig:out+=overlay(orig[rid],r,'forward')
        seen+=batch
    w=pd.DataFrame(out);s=w.groupby(['sample','rule'],as_index=False).sum(numeric_only=True)
    print(s.to_string(index=False));save(s,'combined');save(w,'combined_cases')
    save(pd.DataFrame(dates),'added');save(pd.concat(extras,ignore_index=True),'steps_extra')
if __name__=='__main__':main()
