"""Research-only parser for the two paired standard/playback files, output anonymized scalar diagnostics only."""
from pathlib import Path
import numpy as np
import csv,sys
from wire import parse

def val(d,key,default=0):
    return d.get(key,[default])[0]
def sub(d,key):
    return parse(val(d,key,b''))
def signed(x):
    return x-(2**64 if x>=2**63 else 2**32 if x>=2**31 else 0)

def stdrows(data):
    for f in parse(data)[1]:
        a=parse(f);pos=sub(a,1);bat=sub(a,5);vel=sub(pos,26)
        curr=val(bat,2,None)
        row=dict(clock_s=val(pos,28),h_rel_m=val(pos,5),speed_xy_ms=np.hypot(val(vel,1),val(vel,2)),speed_up_ms=-val(vel,3),soc=val(bat,5,np.nan),
                batt_V=val(bat,1,np.nan)/1e3,discharge_A=-signed(curr)/1e3 if curr is not None else np.nan,
                batt_full_Ah=val(bat,13,np.nan)/1e3,batt_left_Ah=val(bat,14,np.nan)/1e3,
                down_event_m=np.nan,down_mode=np.nan,load_proxy_kg=np.nan,lap_event=np.nan,mass_event_kg=np.nan,total_event_kg=np.nan)
        for v in sub(a,20).get(1,[]):
            m=parse(v);kind=(val(m,1),val(m,2))
            if kind not in [(5,6),(8,9),(8,30)]:continue
            v=sub(m,4)
            if kind==(5,6):row.update(down_event_m=val(v,2,0)/10,down_mode=val(v,1))
            elif kind==(8,9):row.update(load_proxy_kg=val(v,1,0)/100)
            elif kind==(8,30):row.update(lap_event=val(v,1),mass_event_kg=val(v,2),total_event_kg=val(v,6))
        yield row

def playrows(data):
    for f in parse(data)[2]:
        a=parse(f);pos=sub(a,11);vel=sub(a,3);load=sub(a,10)
        yield dict(p_hrel=val(pos,3),p_soc=val(pos,2),p_vxy=np.hypot(val(vel,1),val(vel,2)),p_vup=-val(vel,3),
           p_down=val(a,4),p_lap=val(load,8),p_cum=val(load,9),p_load=val(load,2)/100)

def compare(S,B):
    s={k:np.array([r[k] for r in S],dtype=float) for k in S[0]}
    b={k:np.array([r[k] for r in B],dtype=float) for k in B[0]}
    t=s['clock_s'];dt=np.diff(t)
    print('n,play,nonpositive dt,dt>0.15',len(S),len(B),sum(dt<=0),sum(dt>.15))
    for a,k in [('h_rel_m','p_hrel'),('soc','p_soc'),('speed_up_ms','p_vup'),('speed_xy_ms','p_vxy'),('down_event_m','p_down'),('lap_event','p_lap'),('total_event_kg','p_cum'),('load_proxy_kg','p_load')]:
        x=s[a][:len(B)];y=b[k][:len(x)]
        ok=np.isfinite(x)
        print(a,ok.sum(),np.isclose(x[ok],y[ok],atol=.001).sum())
        if a=='down_event_m':
            for code in np.unique(s['down_mode'][np.isfinite(s['down_mode'])]):
                q=s['down_mode'][:len(x)]==code
                print('mode',code,q.sum(),np.isclose(x[q],y[q],atol=.001).sum(),'invalid0',sum(x[q]==0))
            hold=np.maximum.accumulate(np.where(ok,np.arange(len(x)),0))
            print('down ffill',np.isclose(x[hold],y,atol=.001).sum(),'max gap',np.max(np.diff(np.flatnonzero(ok))))
    print('time integration')
    I=s['discharge_A'];V=s['batt_V'];cap=s['batt_left_Ah']
    print('energy_Wh,discharge_Ah,deltaAh',np.sum((I*V)[1:]*dt)/3600,np.sum(I[1:]*dt)/3600,cap[0]-cap[-1])
    print('velocity test',np.corrcoef(np.diff(s['h_rel_m'][::10]),s['speed_up_ms'][5::10])[0,1])
    for j in range(1,5):
        q=s['lap_event']==j
        print('lap,update count,weight,accumulated',j,q.sum(),np.median(s['mass_event_kg'][q]),np.median(s['total_event_kg'][q]))

if __name__=='__main__':
    base=Path('/data/zh_dji_session41')
    s=list(stdrows((base/'sample_std_detail_url.bin').read_bytes()))
    b=list(playrows((base/'sample.bin').read_bytes()))
    compare(s,b)
    with open('standard_trial.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(s[0]));w.writeheader();w.writerows(s)
