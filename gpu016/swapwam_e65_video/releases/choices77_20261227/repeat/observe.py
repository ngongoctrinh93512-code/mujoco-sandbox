from memory import D,R,Replay,average
import numpy as np,pandas as pd,json,hashlib

def replay():
    p=R/'inputs/yu.parquet'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((R/'E68/independent/approved_source.json').read_text())['sha256']
    C='local_x_m local_y_m rel_h_m vxy vup t_s lon lat mode load_kg'.split()
    t=pd.read_parquet(p,columns=['rid','work_date']+C,filters=[('work_date','>=','2026-12-01')])
    starts=pd.read_csv(R/'inputs/start.csv').set_index('rid').start_ts_ms
    g={k:v.sort_values('t_s')for k,v in t.groupby('rid')}
    attempts=[];checks=[];scores=[];bank={'long':[],'short':[]};end=-1
    for idx,k in enumerate(sorted(g,key=lambda r:starts[r])):
        f=g[k];day=f.work_date.iloc[0];line='long' if day>='2026-12-22' else 'short'
        assert starts[k]>end
        data=f[C].to_numpy(float)
        assert np.max(abs(data[:,5]-.1*np.arange(len(data))))<.001
        end=starts[k]+round(data[-1,5]*1000)
        base=bank[line].copy()
        obs=Replay(line,bank[line],k,starts[k])
        for row in data:obs.feed(*row)
        # Repeat a prefix at a live reference issue without the remainder of the flight.
        issued=[a.get('gate',a['high']) for a in obs.attempts if a['available']]
        cut=round(issued[len(issued)//2]*10) if issued else len(data)//2
        sub=Replay(line,base,k,starts[k])
        for row in data[:cut+1]:sub.feed(*row)
        if issued:
            assert sub.pending
            key=sub.pending['info']['key']
            target=next((p for p,_ in obs.complete if p['info']['key']==key),None)
            if target:
                for method,donors in sub.pending['choices'].items():
                    assert [r['key'] for r in donors]==[r['key'] for r in target['choices'][method]]
                assert sub.pending.get('offset')==target.get('offset')
        attempts.extend(dict(day=day,**i) for i in obs.attempts)
        checks.append(dict(rid=k,day=day,n=len(data),cut=cut,live=bool(issued)))
        for p,r in obs.complete:
            truth,actual=r['prediction'];a=p['info']
            for method,donors in p['choices'].items():
                delay=method in ['closest20','height20']
                when=a['gate'] if delay else a['high']
                gap=(starts[k]+1000*when-max(d['confirmed'] for d in donors))/1000
                assert gap>0
                pred,clock=average([q['prediction'] for q in donors])
                if method=='height20':pred[:,2]+=p['offset']
                delta=pred[1:]-truth[1:];e=clock-actual
                scores.append(dict(day=day,rid=k,key=r['key'],method=method,issued=when,lag=gap,latest=donors[-1]['key'],
                    chosen='|'.join(d['key']for d in donors),same_rid=donors[-1]['rid']==k,
                    xyz=np.linalg.norm(delta[:,:3],axis=1).mean(),xy=np.linalg.norm(delta[:,:2],axis=1).mean(),
                    h=abs(delta[:,2]).mean(),speed=abs(delta[:,3]).mean(),climb=abs(delta[:,4]).mean(),arrival=abs(delta[:,5]).mean(),
                    clock_xyz=np.nan if delay else np.linalg.norm(e[:,:3],axis=1).mean(),clock_speed=np.nan if delay else abs(e[:,3]).mean()))
        if idx%50==0:print(idx,len(scores),flush=True)
    for x,name in [(scores,'predictions'),(attempts,'attempts'),(checks,'qc')]:
        pd.DataFrame(x).to_csv(D/(name+'.csv'),index=False,float_format='%.6f')
if __name__=='__main__':replay()
