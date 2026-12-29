"""Score pulse and otherwise matched waits, including all failures. Requires private calibrated traces."""
from pathlib import Path
import os,sys,json,numpy as np,pandas as pd,hashlib
os.chdir(Path(__file__).resolve().parent)
from advisory import observe
assert __debug__
def read(path):return json.loads(path.read_text())
def check(folder):
    for name in ['frozen.sha','outputs.sha']:
        for line in (folder/name).read_text().splitlines():
            h,f=line.split(None,1);assert hashlib.sha256((folder/f).read_bytes()).hexdigest()==h,f
def run():
    out=[];logs={};full='--final' in sys.argv
    f=pd.read_csv('../E73/flights.csv').query("arm=='rate'").set_index('rid')
    for prefix in ['drop','median/drop','center/drop']:
        d=Path(prefix)
        if not d.is_dir() and not full:continue
        check(d)
        for key,(rid,n,lap,mode,seconds,rise,gap) in read(d/'jobs.json').items():
            tag=('center_' if prefix.startswith('center') else '')+key
            path=d/'runs'/key/(rid+'_archive_keep')
            a=read(path/'result.json');z=a['reseat'];m=a['metrics'];raw=np.load(path/'trace.npz');x=raw['flight']
            src=Path('../E73/rate/continuous')/path.name
            b=read(src/'result.json');y=np.load(src/'trace.npz')['flight']
            assert a['case']==b['case']==rid and a['seed']==b['seed']==42 and a['orders']==b['orders']==n
            assert [z[k] for k in ('lap','kind','duration','rise','gap')]==[lap,mode,seconds,rise,gap]
            assert np.isfinite(x).all() and abs(m['wh']-x[-1,8])<1e-6 and abs(m['seconds']-x[-1,0])<1e-6
            assert np.all(np.diff(x[:,8])>=-1e-7)
            assert len(a['receipts'])==m['delivered']==sum(q[1]=='receipt' for q in a['records'])
            assert len(a['landing'])==int(m['finished'])==int(not m['failure'])
            assert abs(m['kg']-sum(read(Path('../E73/rate/scenario')/(rid+'.json'))['loads'][:m['delivered']]))<1e-5
            for t,dist,speed,hit,free,ticks in a['receipts']:assert dist<=2.5 and speed<=.5 and hit and free and ticks>=100
            for t,dist,speed,skids,ticks,h in a['landing']:assert dist<=1.5 and speed<=.25 and skids==2 and ticks>=100
            orig=f.loc[rid];ev=z['events'];seq=[v[0] for v in ev]
            if mode=='none':
                assert not ev and np.array_equal(x,y)
                pre=len(x)
            else:
                assert ev[0][0]=='support'
                cutoff=ev[0][1]-1e-6
                pre=np.sum(x[:,0]<cutoff)
                assert pre>100 and pre==np.sum(y[:,0]<cutoff)
                np.testing.assert_allclose(x[:pre],y[:pre],rtol=0,atol=2e-5)
                q=raw['reseat'];assert np.isfinite(q).all() and np.all(q[:,-1]==1)
                assert np.all(np.diff(q[:,0])>0) and np.max(np.diff(q[:,0]))<.101
                assert all(v[-1]==ev[0][-1] for v in ev)
                if len(ev)>1:assert ev[1][-2]>=100
                if m['finished']:
                    assert seq==(['support','up','hold','down','done'] if mode=='lift' else ['support','wait','done'])
                    assert z['max_pos']<=2.5 and m['delivered']==n and not z['fail']
                    assert a['receipts'][lap-1][0]>ev[-1][1] and [r[1] for r in a['records']]==['launch']+['hook','release','receipt']*n+['land']
                    if mode=='lift':assert z['air']>0
                assert not any(r[1]=='receipt' and ev[0][1]<=r[0]<=ev[-1][1] for r in a['records'])
            end=float(x[-1,7])
            active=len(ev)>1
            events=dict(peak=z['max_height'],off=z['max_pos'],air=z['air'],start=ev[0][1] if ev else None,
                action_s=ev[-1][1]-ev[1][1] if active and seq[-1]=='done' else None,action_pp=ev[1][2]-ev[-1][2] if active and seq[-1]=='done' else None)
            fields=dict(tag=tag,rid=rid,lap=lap,kind=mode,n=n,pre=pre,requested=seconds,rise=rise,gap=gap,done=m['finished'],signed=m['delivered'],failure=m['failure'],seconds=m['seconds'],wh=m['wh'],end=end,real_end=orig.real_end,base_end=orig.last_soc,real_seconds=orig.real_seconds,
                dt=m['seconds']-orig.seconds if m['finished'] else None,pp=orig.last_soc-end if m['finished'] else None,real_error=end-orig.real_end if m['finished'] else None)
            logs[tag]={k:a[k] for k in ['case','metrics','receipts','landing','reseat']}
            out.append(dict(**fields,**events,**observe(a,x)))
    tab=pd.DataFrame(out)
    print(tab[['tag','done','signed','failure','peak','air','window','seconds','end','pp','first']].round(2).to_string(index=False))
    if full:
        assert len(tab)==tab.tag.nunique()==19
        tab.to_csv('drop.csv',index=False,float_format='%.8f')
        Path('drop.json').write_text(json.dumps(logs,allow_nan=False,indent=1))
if __name__=='__main__':run()
