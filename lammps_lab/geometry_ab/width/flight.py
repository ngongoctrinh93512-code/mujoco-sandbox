"""Replay archived exits with the zero-wind V6 transport and overlap definitions."""
import csv
import math
import sys
from pathlib import Path
import numpy as np
from numba import njit
from .sweep import ROOT, CASES


@njit(cache=True)
def transport(p, height, speed=6., rho=1600., dt=.002, wake=4.):
    # V6 sim/flight.cpp at eta=1. Balanced horizontal carrier x(t)=speed*t.
    out=np.full((len(p),3), np.nan)
    for i in range(len(p)):
        x,y,z,vx,vy,vz,d=p[i]
        vx+=speed
        z+=height
        k=.75*1.225/(rho*d)
        bounced=False
        for j in range(int(8./dt)):
            drop=max(0.,height-z)
            a=((x-speed*j*dt)**2+y*y)/(1.3+.12*drop)**2
            s=vz+wake/((1+a)**2*(1+.15*drop))
            v=math.sqrt(vx*vx+vy*vy+s*s)
            re=max(.001,1.225*d*v/1.81e-5)
            cd=.44 if re>1000 else 24./re*(1+.15*re**.687)
            drag=k*cd*v
            vx-=drag*vx*dt
            vy-=drag*vy*dt
            vz-=(9.81+drag*s)*dt
            t=-z/vz if z+vz*dt<=0 else dt
            x+=vx*t
            y+=vy*t
            z+=vz*t
            if t<dt or z<=0:
                if not bounced:
                    out[i,1]=-y
                    out[i,2]=j*dt+t
                    if -vz>.4:
                        z=0.
                        vx*=.24
                        vy*=.24
                        vz*=-.12
                        bounced=True
                        continue
                stop=.12**2*math.hypot(vx,vy)/(2*.42*9.81)
                out[i,0]=-y-stop*vy
                break
    return out


def quant(y,w):
    i=np.argsort(y)
    a=w[i]/w.sum()
    return np.interp([.05,.95],np.cumsum(a)-.5*a,y[i])


def measure(out,w):
    assert np.isfinite(out).all() and len(out)==len(w)
    y=out[:,0]
    lo,hi=quant(y,w)
    first=np.diff(quant(out[:,1],w))[0]
    bins=np.floor(y/.25+.5).astype(int)
    ww=np.tile(w,2)
    def cv(n):
        u=np.bincount(np.r_[bins,n-bins]%(2*n),weights=ww,minlength=2*n)
        assert np.isclose(u.sum(),2*w.sum())
        return u.std()/u.mean()
    n=1
    while n<120 and cv(n+1)<=.30:
        n+=1
    return dict(left05_m=lo,right95_m=hi,width_m=hi-lo,first_width_m=first,
                cv30_spacing_m=n*.25,cv_at_5m=cv(20),cv_at_6m=cv(24),cv_at_8m=cv(32),
                cv_at_10m=cv(40),cv_last=cv(n),cv_next=cv(n+1),first_s=out[:,2]@w/w.sum())


def verify(v6):
    # Read the server archive directly. Its 20 and 40 kg/mu cases hit exact Q nodes.
    with np.load(v6/'dem/response.npz') as b:
        bank=b['samples'].astype(float)
        flow,rpm=b['Q'],b['rpm']
    with (v6/'sim/width.csv').open() as f:
        refs=list(csv.DictReader(f))
    errors=[]
    for row in refs:
        mat=['urea','compound'].index(row['fertilizer'])
        i=np.argmin(abs(flow-float(row['Q'])))
        j=np.argmin(abs(rpm-float(row['rpm'])))
        assert np.isclose(flow[i],float(row['Q'])) and rpm[j]==float(row['rpm'])
        p=bank[mat,i,j]
        out=transport(p,float(row['height']),6.,[1320.,1800.][mat])
        m=measure(out,np.ones(len(p))/len(p))
        errors.append([abs(m[k]-float(row[k])) for k in ('width_m','cv30_spacing_m','cv_at_5m')])
    print('V6 server regression',len(errors),'max errors',np.max(errors,axis=0),flush=True)
    assert len(errors)==48 and np.max(errors)<1e-7


def load(case,phase):
    if case in ('base','off','open','old'):
        model={'open':'v6_open','old':'original'}.get(case,'v6')
        mode='off' if case=='off' else 'on'
        path=ROOT.parent/'runs'/f'{model}_{phase}_2us_{mode}.npz'
    else:
        path=ROOT/'runs'/f'{case}_{phase}.npz'
    with np.load(path) as z:
        e=z['events']
    assert np.allclose(np.hypot(e[:,4],e[:,5]),.11 if case=='old' else .115)
    return e


def write(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run():
    rows=[]
    detail=[]
    for case in [*CASES,'off','open','old']:
        parts=[load(case,i) for i in range(3)]
        e=np.vstack(parts)
        w=np.concatenate([np.full(len(z),1/(3*len(z))) for z in parts])
        split=np.cumsum([len(z) for z in parts[:-1]])
        p=np.column_stack((e[:,4:],np.full(len(e),.0025)))
        x,y,z,vx,vy,vz,d=p.T
        r=np.hypot(x,y)
        h=np.hypot(vx,vy)
        speed=np.hypot(h,vz)
        grain,vane=CASES.get(case,(.4,.4))
        for H in ([2.5,3.,3.5,4.,5.,7.,15.] if case=='base' else [3.5]):
            out=transport(p,H)
            metrics=measure(out,w)
            a=dict(case=case,height_m=H,grain_mu=grain if case!='off' else 'off',vane_mu=vane,wall_mu=.35 if case=='all35' else .4)
            for phase,(o,s) in enumerate(zip(np.split(out,split),np.split(speed,split))):
                detail.append(dict(**a,phase=phase,n=len(s),speed_ms=s.mean(),**measure(o,np.ones(len(s)))))
            rows.append(dict(**a,n=len(e),speed_ms=speed@w,horiz_ms=h@w,radial_ms=((x*vx+y*vy)/r)@w,
                             tangential_ms=((x*vy-y*vx)/r)@w,vertical_ms=vz@w,abs_vertical_ms=abs(vz)@w,
                             elevation_deg=np.degrees(np.arctan2(vz,h))@w,**metrics))
            print(case,H,round(speed@w,4),round(metrics['width_m'],4),metrics['cv30_spacing_m'],round(metrics['cv_at_5m'],4),flush=True)
            if case=='base' and H==3.5:
                half=measure(transport(p,H,dt=.001),w)
                write('step_check.csv',[dict(dt=t,**m) for t,m in [(.002,metrics),(.001,half)]])
                ix=np.floor(out[:,0]/.25+.5).astype(int)
                profile=[dict(right_m=i*.25,mass_pct=100*w[ix==i].sum()) for i in range(ix.min(),ix.max()+1)]
                write('profile.csv',profile)
                write('particles.csv',[dict(phase=int(row[0]),id=int(row[1]),cross_s=row[3],
                      x_m=row[4],y_m=row[5],z_m=row[6],vx_ms=row[7],vy_ms=row[8],vz_ms=row[9],
                      first_right_m=o[1],final_right_m=o[0],first_s=o[2]) for row,o in zip(e,out)])
    write('width.csv',rows)
    write('replicates.csv',detail)


if __name__=='__main__':
    if len(sys.argv)>1:
        verify(Path(sys.argv[1]))
    run()
