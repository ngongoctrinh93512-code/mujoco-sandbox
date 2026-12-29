from rebuild import *
from score72 import assess,save
from sensitivity import run
def direct(lib,r):
    s=r['s'];x=r['x']
    a,b=lib.predict(x).T
    return pd.DataFrame(dict(rid=r['rid'],line=r['line'],sec=np.arange(len(s)),soc=s,median=s-a,q80=s-b,
       target=r['target'],cross=r['cross'],final=r['final'],length=r['length'],day=r['day']))
def main():
    f=B/'inputs/yu.parquet'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((B/'E68/independent/approved_source.json').read_text())['sha256']
    data=pd.read_parquet(f,columns='work_date rid t_s local_x_m local_y_m vxy vup soc_pct load_kg'.split()).sort_values(['work_date','rid','t_s'])
    assert len(data)==2430373 and data.rid.nunique()==658
    seen=[];notes=[];rows=[];ledger=[]
    with ThreadPoolExecutor(workers) as pool:
        for day,g in data.groupby('work_date'):
            lines[day]='prior' if day<'2026-12-01' else 'dec'
            batch=[]
            ref=seen[-60:]
            for rid,z in g.groupby('rid'):
                s=z.soc_pct.to_numpy()
                reason='missing' if not np.isfinite(s).all() else ('already_low' if s[0]<20 else ('cold' if len(ref)<15 else 'use'))
                notes.append(dict(rid=rid,day=day,why=reason,frames=len(z),valid=np.isfinite(s).sum(),known=len(ref)))
                if reason in ('missing','already_low'):continue
                batch.append(unpack((rid,z)))
            if len(ref)>=15 and batch:
                assert max(b['day'] for b in ref)<day
                xx=[];yy=[]
                for b in ref:
                    ids=np.arange(len(b['s']))<b['cross'] if np.isfinite(b['cross']) else np.ones(len(b['s']),bool)
                    xx.append(b['x'][ids]);yy.append((b['s']-b['target'])[ids])
                    ledger.append(dict(target_day=day,source_day=b['day'],source=b['rid'],rows=ids.sum()))
                lib=Library.__new__(Library)
                lib.x=np.vstack(xx);lib.y=np.concatenate(yy);lib.idx=np.cumsum([0]+list(map(len,xx[:-1])))
                rows+=list(pool.map(lambda r:direct(lib,r),batch))
                print(day,'scored',len(batch),'from',len(ref),flush=True)
            seen+=batch
    d=pd.DataFrame(notes);print(d.why.value_counts())
    a=pd.concat(rows,ignore_index=True)
    assert set(a.rid)==set(d[d.why=='use'].rid)
    save(d,'population');save(pd.DataFrame(ledger),'origins');save(a,'steps_forward')
    u,v=run(a,methods=['median','q80']);save(u[u.method!='static'],'forward_cases');save(v,'forward_summary')
    print(v.query("line!='both' and (method!='static' or threshold in [25,27,30])").to_string(index=False))
if __name__=='__main__':main()
