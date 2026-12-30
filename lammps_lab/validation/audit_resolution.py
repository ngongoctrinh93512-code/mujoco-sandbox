from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, json
from t100s_rotor.coaxial.lammps_disc import simulate

def job(job):
    dt,contacts,phase,batch=job
    e,s=simulate(dt=dt,contacts=contacts,phase_id=phase,batch=batch)
    name=f"dt{dt*1e6:g}_pair{int(contacts)}_phase{phase}_batch{batch*1e6:g}"
    np.savez_compressed(Path(__file__).resolve().parent/"local"/"energy_v34"/(name+".npz"),events=e,stats=json.dumps(s))
    v=np.linalg.norm(e[:,7:],axis=1)
    print(name,len(v),v.mean(),np.percentile(v,[50,95]),s["wall_overlap_ratio"],flush=True)
if __name__=="__main__":
    (Path(__file__).resolve().parent/"local"/"energy_v34").mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(job,[(1e-6,True,0,.0005),(1e-6,False,0,.0005),
            (2e-6,True,0,.00025),(2e-6,True,0,.001),(1e-6,True,1,.0005),(1e-6,True,2,.0005)]))
