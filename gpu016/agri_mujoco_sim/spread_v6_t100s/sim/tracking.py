"""Independent 500 Hz XY tracking diagnostic, not a fitted airframe."""
from replay import *
def follow(job):
    name,dest=job
    t=pd.read_csv(INPUT/(name+'.csv'))
    m=carrier(.002);d=mj.MjData(m)
    xy=t[['x_m','y_m']].to_numpy()
    d.qpos[:2]=xy[0];d.qpos[2]=1.
    d.qfrc_applied[2]=m.body_mass[1]*CFG['gravity_m_s2']
    rows=[[*xy[0],0.]]
    for p0,p1 in zip(xy[:-1],xy[1:]):
        v=(p1-p0)/.1
        for j in range(50):
            e=p0+j*.002*v-d.qpos[:2]
            force=9*e+6*(v-d.qvel[:2])
            d.qfrc_applied[:2]=force/max(1,np.linalg.norm(force)/4)
            mj.mj_step(m,d)
        rows.append([*d.qpos[:2],np.linalg.norm(d.qpos[:2]-p1)])
    t[['x_track','y_track','err_m']]=rows
    t[['time_s','x_m','y_m','x_track','y_track','err_m']].to_csv(dest/(name+'.csv'),index=False)
    err=t.err_m[t.q_kg_s>0]
    return dict(trace=name,mj_steps=(len(xy)-1)*50,sim_s=d.time,emitting_median_m=err.median(),emitting_p95_m=err.quantile(.95),max_m=t.err_m.max())
if __name__=='__main__':
    dest=OUT/'tracking';dest.mkdir(exist_ok=True)
    names=list(json.loads((INPUT/'metadata.json').read_text()))
    with ProcessPoolExecutor(N_WORKERS) as ex:
        r=pd.DataFrame(ex.map(follow,product(names,[dest])))
    r.to_csv(dest/'summary.csv',index=False)
    print(r)
