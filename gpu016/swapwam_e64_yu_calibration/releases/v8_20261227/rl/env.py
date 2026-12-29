from pathlib import Path
import numpy as np,json
P=Path(__file__).resolve().parent
def read(name):return json.loads((P/name).read_text())
def spec(line):
    m=read('spec.json')[line]
    for k in ('supply','stop','fail','cycle','first'):m[k]=np.array(m[k],float)
    for k in ('cycle','first'):m['noise'][k]=np.array(m['noise'][k],float)
    m['typ']=m['policy']['cycle']
    return m
def draw(a,u):return a[(u*len(a)).astype(int)].T
def state(m,soc,last):
    typ=m['typ']
    return 101*np.where(np.isnan(last),0,1+np.searchsorted([-3.,0.,3.],last-typ))+np.clip(np.rint(soc),0,100).astype(int)
def segment(m,ph,kg,d,h,soc,u,age,last,scene):
    w=m[ph];q0,d0,h0=m['ref']
    tm,pp=draw(m['noise'][ph],u)
    cold=np.exp(-age/2.) if ph=='first' else 0
    def v(j):
        a,b,c,l,r,y=w[j];return a+b*(kg-q0)/10+c*(d-d0)/100+l*(np.abs(h)-h0)/50+r*(70-soc)/50+y*cold
    delta=.5*np.clip(np.nan_to_num(last-m['typ']),-6,6) if ph=='cycle' and scene=='persistent' else 0
    return np.maximum(.1,tm+v(0)+3*delta),np.maximum(.1,pp+v(1)+delta)*(1.10 if scene=='draw110' else 1.)
def gap(m,u,scene):
    arr=m['supply']
    if scene=='routine':arr=arr[arr[:,4]==0]
    t,work,zero,s,_,_=draw(arr,u)
    return t+work,s,zero
def costs(m,soc,go,U,scene):
    fail=go & (U[0]<m['failed_rate'])
    tf,ef=draw(m['fail'],U[1]);ts,es=draw(m['stop'],U[2])
    duration=np.where(fail,tf,ts)
    drop=np.where(fail,ef,es)*(1.10 if scene=='draw110' else 1.)
    return fail,duration,soc-drop
def transit(m,kg,d,h,soc,last,age,go,U,scene):
    fail,tc,end=costs(m,soc,go,U,scene)
    tm,ep=segment(m,'cycle',kg,d,h,soc,U[3],age,last,scene)
    # If a continuing attempt cannot reach the next decision point, it is not credited.
    lost=go&~fail&(soc-ep<0)
    reset=(~go)|fail|lost
    tg,start,zero=gap(m,U[4],scene)
    ft,fp=segment(m,'first',kg,d,h,start,U[5],age+1,last,scene)
    final=np.where(lost,soc-ep,end)
    neg=reset&(final<0);low=reset&(final<20)
    dt=np.where(reset,np.where(lost,tm,tc)+tg+ft,tm)+1800*neg
    after=np.where(reset,start-fp,soc-ep)
    return dt,after,np.where(reset,np.nan,ep),reset,neg,low,fail,zero*reset,final,ft,lost
