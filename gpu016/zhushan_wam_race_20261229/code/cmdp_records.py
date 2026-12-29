"""Training only. Future labels never enter observation features."""
from cmdp_states import *
from cmdp_develop import *
def build():
    frames=json.load(open('code/cmdp_frames.json'))
    out=[]
    for s in SITES:
        env=make_zhushan_env_v26(eg.ZhushanSlingEnv,**case(s,0));env.reset(seed=7291000+100*ALL.index(s))
        d=float(env.d_m);terrain=[(x,sample_coarse_30m_bare_dem(env,x,0.)) for x in np.linspace(0,d,51)]
        env.close()
        for k in range(6):
            rec=json.loads((DIR/f'{s}_{k}.json').read_text())
            for j,q in enumerate(rec['legs']):
                B=q['loaded'];name='back' if B else 'out';v=rec['v'] if B else 13.7
                data=np.array(q['samples'])
                if len(data)<81:continue
                for i in range(0,len(data)-80,10):
                    now=data[i];t,x=now[:2]
                    recent=data[np.maximum(0,i-np.arange(5)*5)]
                    h=dict(loaded=B,mass=rec['m'],rad0=data[max(0,i-80),6],ten_std=np.std(recent[:,12]))
                    a=canonical(d,x,terrain,B,rec['m'],rec['h'],v)
                    energy=[];can=[];sw=[]
                    for r in [30,50,80]:
                        assert abs(data[i+r,0]-t-r/10.)<.01
                        energy.append(data[i+r,13]-now[13])
                        can.append(data[i+1:i+r+1,14].max());sw.append(data[i+1:i+r+1,11].max())
                    out.append(dict(ego=ego14(now,h),act=a,power_kw=now[15],wh=energy,canopy=can,swing=sw,group=rec['seed'],cal=k>=3,
                        site=s,leg=name,bin_id=bin_for(frames[s][name],d-x if B else x),lap=j//2,t=t,dist=d))
    payload={key:np.asarray([r[key] for r in out]) for key in out[0]}
    assert len(set(payload['group']))==18 and len(set(payload['group'][payload['cal']]))==9
    for k in ['wh','canopy','swing','ego','act','power_kw']:assert np.isfinite(payload[k]).all()
    assert payload['wh'].min()>=0
    Path('cmdp_forecast').mkdir(exist_ok=True)
    np.savez_compressed('cmdp_forecast/wh_dev.npz',**payload)
    print('windows',len(out),'cal',payload['cal'].sum(),'mean Wh',payload['wh'].mean(0),flush=True)
if __name__=='__main__':build()
