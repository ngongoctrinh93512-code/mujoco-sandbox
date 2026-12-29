"""Reconstruct the 1 Hz design and segregate 2 Hz realized motions + 20 Hz safety labels."""
from cmdp_collect9 import check,D
from cmdp_tariff4 import valid
from cmdp_report import csvwrite
from cmdp_finance import turnover
from pathlib import Path
import numpy as np,json,hashlib

def main():
    files=check()
    samples=[];packs=[];contacts=[];trans=[];timing=[]
    for file in files:
        p=D/file.name
        src=json.loads(file.read_text());r=json.loads(p.read_text())
        assert all(src[k]==r[k] for k in ('conditions','seed','initial','physics','d','dz','k','control_hz','substeps','dt','site'))
        assert r['mode']=='sensors' and r['control_hz']==20 and r['substeps']==25 and not r['conditions']['god_view_lookahead']
        with np.load(p.with_suffix('.npz')) as z:q=dict(z)
        with np.load(p.with_suffix('.scores.npz')) as f:target=f['targets']
        rows=q['rows'];assert len(rows)==len(target)==sum(s['ticks'] for s in r['legs'])
        assert r['laps']==len(r['decisions'])==len(r['release']) and r['n_tension']==len(r['warnings'])
        assert np.isfinite(rows).all() and np.isfinite(target).all()
        site=r['site'];fold=r['k'];group=r['seed']
        assert group==int(q['group'])
        j=0;count=0;worst=0.;peak=0.
        for l,leg in enumerate(r['legs']):
            prev=[0.,r['entry_speed'] if leg['loaded'] else 13.7]
            assert leg['ticks']==sum(c['ticks'] for c in leg['commands'])
            for n,c in enumerate(leg['commands']):
                assert abs(c['t']-leg['entry']-n)<.051 and abs(c['t']-q['t'][j])<1e-7
                assert max(abs(c['dh']-prev[0]),abs(c['v']-prev[1]))<=1.00001
                assert np.allclose(q['previous'][j,0,[4,2]]*[30.,12.],[r['initial'][0]+prev[0],prev[1]])
                prev=[c['dh'],c['v']]
                assert np.allclose(q['act'][j,0,[4,2]]*[30.,12.],[r['initial'][0]+prev[0],prev[1]])
                if c['ticks']>=18:assert np.allclose(c['readback'],prev)
                peak=max(peak,c['latency_s'])
                i=q['row'][j];j+=1
                assert rows[i,1]==l and rows[i,0]==c['t']
                if i+160>=len(rows) or rows[i+160,1]!=l:continue
                a=rows[i+10:i+161:10]
                assert np.allclose(a[:,0]-c['t'],np.arange(1,17)/2,atol=1e-5)
                motion=np.column_stack([(a[:,2:4]-rows[i,2:4])*(-1 if c['loaded'] else 1),a[:,5],a[:,6],a[:,4]])
                labels=[]
                for h in [60,100,160]:
                    s=target[i+1:i+h+1]
                    labels.append([s[-1,0]-target[i,0],s[:,1].min(),*s[:,2:5].max(0),s[-1,5]-target[i,5]])
                item=dict(group=group,site=site,k=fold,leg='back' if c['loaded'] else 'out',motion=motion)
                item.update({key:q[key][j-1] for key in ('t','ego','previous','act','power_kw','left','lap','bin_id')})
                item.update(zip(('wh','clearance','swing','tension','canopy','warn'),np.array(labels).T))
                samples.append(item);count+=1
        assert j==len(q['row'])
        credited=0.;grounded=0;errors=0
        for i,(dec,ev) in enumerate(zip(r['decisions'],r['release'])):
            b=dec['plan']
            if ev['contact']:credited+=ev['kg'];grounded+=1
            errors+=int(b['receipt']!=ev['contact'])
            contacts.append(dict(site=site,k=fold,group=group,lap=i+1,mass=ev['kg'],contact=int(ev['contact']),
                 measured=int(b['receipt']),tip_m=ev['tip_m'],fraction=b['unload_ratio'],action=dec['chosen']))
            if dec['chosen']=='continue':
                assert b['receipt'] and b['available_wh']>=b['required_wh'] and b['soc_lower']>=16 and b['p_safe']>=.94
                if i+1==len(r['decisions']):continue
                nq=r['decisions'][i+1]
                point=b['wh_mean'][b['menu'].index(b['payload_kg'])] if r['use_meter'] else b['next_wh']
                trans.append(dict(site=site,k=fold,group=group,after=i+1,command=b['payload_kg'],
                    contact_pair=int(ev['contact'] and r['release'][i+1]['contact']),pred_wh=point,pred_s=b['next_s'],
                    actual_wh=nq['wh']-dec['wh'],actual_s=nq['t']-dec['t'],available_wh=b['available_wh']))
        ok=bool(valid(r) and r['laps']>0 and grounded==r['laps'] and errors==0 and peak<1.)
        ledger=turnover(credited,r['seconds'],r['wh'],'bottleneck')
        packs.append(dict(site=site,k=fold,seed=group,n=count,commands=j,peak_ms=peak*1000,eligible=int(ok),basic=int(valid(r)),
            laps=r['laps'],ground=grounded,receipt_errors=errors,kg=credited,wh=r['wh'],seconds=r['seconds'],cycle=ledger['cycle_s'],
            rate=ledger['rate'] if ok else None,soc=r['soc'],collision=int(r['true_phys_collision']),gap=r['clearance'],
            peak_swing=r['swing'],warn=r['n_tension'],ticks=r['loaded_ticks'],reason=r['failure_reason']))
    for name,t in [('packs',packs),('contacts',contacts),('transitions',trans)]:csvwrite(D/(name+'.csv'),t)
    for name,keys in [('data',['site','group','k','leg','lap','t','ego','previous','act','power_kw','left','bin_id']),
                      ('labels',['t','group','motion','wh','clearance','swing','tension','canopy','warn'])]:
        np.savez_compressed(D/(name+'.npz'),**{k:np.stack([q[k] for q in samples]) for k in keys})
    print('windows',len(samples),'pairs',len(trans),'contact_pairs',sum(q['contact_pair'] for q in trans))
    print({k:sum(q[k] for q in packs) for k in ('commands','eligible','basic','laps','ground','receipt_errors','collision')})
if __name__=='__main__':main()
