"""T100S full-field experiment. LAMMPS -> tilted rim -> flight -> A+B terrain."""
import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from model_ab.physics_v3 import SpreadMuJoCoV3, quat_wxyz_to_rotmat
from terrain_ab import profiles, save, SEEDS
from t100s_rotor import MODEL_ID, T100SRotor

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "local" / MODEL_ID / "85mm" / "field"
DOSE, CELL = 16.1, .5
Y,X = np.mgrid[-29.75:90:.5,-29.75:110:.5]
FIELD = (X>=0)&(X<80)&(Y>=0)&(Y<60)
STRIP = FIELD & (np.abs(X[:,:,None]-[20,40,60]).min(axis=2)<.5)
CROP = FIELD & ~STRIP


def deposit(grid, xy, m):
    if not len(m):
        return
    ix,iy = np.floor((xy+30)/CELL).astype(int).T
    if ix.min()<0 or ix.max()>=280 or iy.min()<0 or iy.max()>=240:
        raise ArithmeticError("Landing outside audit grid")
    np.add.at(grid,(iy,ix),m)


class FieldTrace:
    """Accumulate a flat control and the first intersections with three A+B sections.

    Continue to z=0 for the flat control only. Each parcel may hit each
    scenario once. The three sections meet on level fields halfway between bunds.
    """
    def __init__(self, cloud):
        surfaces = profiles()
        self.up,self.down = surfaces["up_20cm"],surfaces["down_20cm"]
        self.cloud = cloud
        self.origins = np.empty(0,dtype=np.int32)
        self.hit = np.empty(0,dtype=bool)
        self.raised = np.zeros_like(X)
        self.landings = []

    def first_contact(self,start,end):
        # In this geometry a single 10 ms segment cannot span two bunds.
        if len(self.hit)!=len(start) or self.cloud.total_expired_kg:
            raise ArithmeticError("Parcel order changed")
        near = np.flatnonzero((~self.hit) & (np.minimum(start[:,2],end[:,2])<=.35))
        if len(near):
            a,b = start[near].copy(),end[near].copy()
            center = np.where(a[:,0]<30,20.,np.where(a[:,0]<50,40.,60.))
            if np.any(np.abs(a[:,0]-b[:,0])>=9):
                raise ArithmeticError("Segment too long for section selection")
            a[:,0] -= center
            b[:,0] -= center
            time = np.empty(len(a))
            for mask,s in ((center!=40,self.up),(center==40,self.down)):
                if mask.any():
                    time[mask] = s.first_contact(a[mask],b[mask])
            valid = np.isfinite(time)
            k = near[valid]
            self.hit[k] = True
            pts = start[k,:2]+time[valid,None]*(end[k,:2]-start[k,:2])
            deposit(self.raised,pts,self.cloud.mass[k])
        done = end[:,2]<=0
        t = np.full(len(start),np.inf)
        if done.any():
            if not self.hit[done].all():
                raise ArithmeticError("Missing terrace intersection")
            z = start[done,2]
            t[done] = np.clip(z/np.maximum(z-end[done,2],1e-9),0.,1.)
            self.landings.append(self.origins[done])
            self.hit = self.hit[~done]
            self.origins = self.origins[~done]
        return t


def measure(g,dm,pending):
    if not np.isfinite(g).all() or (g<0).any() or abs(g.sum()+pending-dm)>1e-7:
        raise ArithmeticError("Field mass ledger failed")
    dose = g[CROP]*(2000/3)/CELL**2
    ratio = dose/DOSE
    return dict(discharged_kg=dm,crop_kg=g[CROP].sum(),ridge_kg=g[STRIP].sum(),
                outside_kg=g[~FIELD].sum(),
                ridge_pct=100*g[STRIP].sum()/dm,mean_kg_mu=dose.mean(),
                cv_pct=100*dose.std()/dose.mean(),
                within_pct=100*np.mean((ratio>=.8)&(ratio<=1.2)),
                under_pct=100*np.mean(ratio<.8),over_pct=100*np.mean(ratio>1.2))


def run(job):
    version, seed = job
    if version not in ("V31","V33"):
        raise ValueError(version)
    folder=OUTPUT / f"{version}_{seed}"
    folder.mkdir(exist_ok=True,parents=True)
    ref=np.genfromtxt(BASE/"field_cross.csv",delimiter=",",names=True,encoding="utf-8-sig")
    if len(ref)!=5746 or not np.allclose(np.diff(ref["t_s"]),.05):
        raise ValueError("Expected the 10-pass reference")
    gates=ref["gate"].reshape(-1,2).mean(axis=1)
    ties=np.where(gates==.5)[0]
    gates[ties]=np.arange(len(ties))%2
    if abs(gates.sum()*.1-ref["gate"].sum()*.05)>=.051 or sum(np.diff(gates,prepend=0)>0)!=40:
        raise ArithmeticError("Gate duration changed")
    rotor=T100SRotor() if version=="V33" else None
    sim=SpreadMuJoCoV3(airframe="T100S",mode="auto",init_payload_kg=90.,init_soc_pct=98.,
                       wind_speed_ms=0.,wind_dir_deg=0.,gust_amp_ms=0.,parcels_per_step=720,seed=seed,rotor=rotor)
    sim.reset(pos_xyz=(-8.,3.,5.),vel_xyz=(2.,0.,0.),yaw_rad=0.,init_payload_kg=90.,init_soc_pct=98.,seed=seed)
    sim.feed_cfg.max_flow_kg_s=400/60
    cloud=sim.cloud
    cloud.terrain=plane=FieldTrace(cloud)
    emit=cloud.emit_from_uav
    departure=[]
    def record(dm,center,v,R,rpm):
        n=emit(dm,center,v,R,rpm)
        if n:
            mag=np.linalg.norm(cloud.vel[-n:]-v,axis=1)
            departure.append([step,cloud.mass[-n:].sum(),mag.mean()])
            plane.origins=np.concatenate((plane.origins,np.full(n,step,dtype=np.int32)))
            plane.hit=np.concatenate((plane.hit,np.zeros(n,dtype=bool)))
        return n
    cloud.emit_from_uav=record
    trajectory=[]; land=[]
    grid=np.zeros_like(X); added=0.; tail=0; maxerr=0.; pitch=6.
    for step in range(len(gates)+140):
        cur=sim.mj_data.qpos[:3].copy()
        if step<len(gates):
            r=ref[step*2]; nxt=ref[min(len(ref)-1,step*2+2)]
            if r["pitch_m"]>0:
                pitch=float(r["pitch_m"])
            pos=np.array([nxt["x_m"],nxt["y_m"],5.])
            vel=np.array([nxt["ex"]*nxt["v_mps"],nxt["ey"]*nxt["v_mps"],0.])
            yaw=math.atan2(nxt["ey"],nxt["ex"])
            gate=bool(gates[step]); rpm=1000.; dose=DOSE
            if sim.feed.remain_kg<2.:
                refill=90.-sim.feed.remain_kg
                sim.feed.remain_kg+=refill
                sim.feed_cfg.init_mass_kg+=refill
                added+=refill
        else:
            if tail>12 and not cloud.n_airborne and sim.feed.flow_kg_s==0:
                break
            tail+=1; pos=cur.copy();vel=np.zeros(3);gate=False;rpm=dose=0.
        state=sim.step_control(pos_des=pos,vel_des=vel,yaw_des=yaw,gate_on=gate,disc_rpm_cmd=rpm,
                               auger_rpm_cmd=None,dose_kg_per_mu=dose,swath_m=pitch,emit_particles=True)
        xy,m=state["landed_xy"],state["landed_m"]
        if len(m):
            deposit(grid,xy,m)
            land.append(np.column_stack((np.concatenate(plane.landings),xy,m)))
            plane.landings.clear()
        trajectory.append([step,*cur,state["discharged_step_kg"],state["disc_rpm"],
                           *sim.mj_data.site_xpos[sim._emitter_site_id],*state["vel"],
                           *quat_wxyz_to_rotmat(state["quat_wxyz"]).ravel(),int(gate)])
        maxerr=max(maxerr,state["mass_conservation_err_kg"])
        if step%500==0:
            print(version,seed,step,round(state["discharged_kg"],4),flush=True)
    else:
        raise ArithmeticError("Flight incomplete")
    dm=sim.feed.discharged_total_kg
    if (len(plane.origins) or cloud.total_expired_kg or maxerr>=1e-7
            or abs(dm+sim.feed.remain_kg-90.-added)>1e-7):
        raise ArithmeticError("Incomplete material balance")
    trace=np.array(trajectory); desc=np.array(departure)
    hits=np.vstack(land); ids=hits[:,0].astype(int)
    side=(hits[:,2]-trace[ids,7])*np.sign(trace[ids,9])
    ii=np.argsort(side)
    weights=np.cumsum(hits[ii,3])
    low,high=side[ii[np.searchsorted(weights,np.array([.05,.95])*weights[-1])]]
    rows=[]
    for scene,g in (("flat",grid),("terrace_20cm",plane.raised)):
        rows.append(dict(version=version,seed=seed,scene=scene,
                         **measure(g,dm,cloud.unresolved_kg),
                         top_removed_kg=cloud.top_removed_kg if rotor else 0.,
                         retained_kg=cloud.retained_kg if rotor else 0.,
                         exit_m_s=np.average(desc[:,2],weights=desc[:,1]),
                         flat_width90_m=high-low,max_error_kg=maxerr))
    np.savez_compressed(folder/"flight.npz",grid=grid,terrace=plane.raised,trace=trace,departure=desc)
    if rotor:
        save(folder/"batches.csv",cloud.batches)
    save(folder/"results.csv",rows)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",action="store_true")
    p.add_argument("--baseline",action="store_true",help="Also compute the V3.1 reference")
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    if not args.run:
        p.print_help()
        return
    versions=["V33","V31"] if args.baseline else ["V33"]
    jobs=[(v,s) for v in versions for s in SEEDS]
    with ProcessPoolExecutor(args.workers) as pool:
        rows=[r for result in pool.map(run,jobs) for r in result]
    anchor=None
    for v,s in jobs:
        with np.load(OUTPUT/f"{v}_{s}"/"flight.npz") as f:
            trace=f["trace"]
        if anchor is None:
            anchor=trace
        np.testing.assert_allclose(trace,anchor,atol=1e-10,rtol=0)
    save(OUTPUT/"by_seed.csv",rows)
    summary=[]
    for v in versions:
        for scene in ("flat","terrace_20cm"):
            group=[r for r in rows if r["version"]==v and r["scene"]==scene]
            summary.append(dict(version=v,scene=scene,seeds=len(group),
                                **{k:np.mean([r[k] for r in group]) for k in group[0]
                                   if k not in ("version","seed","scene","max_error_kg")}))
    save(OUTPUT/"summary.csv",summary)
    print("PASS",OUTPUT)


if __name__=="__main__":
    main()
