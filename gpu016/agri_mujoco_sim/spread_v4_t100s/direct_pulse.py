"""Direct one-way V4 -> LAMMPS -> V4 check for one isolated steady feed pulse."""
from copy import deepcopy
import numpy as np
from compare_rotor import ROOT, SpreadMuJoCoV4, quantile, write
from coaxial_adapter import CoaxialCloud
from t100s_rotor.coaxial.inlet import inject
from t100s_rotor.coaxial.lammps_disc import simulate

START, FRAMES = 60, 2


def trajectory():
    sim = SpreadMuJoCoV4(seed=42)
    sim.reset(pos_xyz=(0,0,5),vel_xyz=(4,0,0),seed=42)
    states = []
    emit = sim.cloud.emit_from_uav
    step = sim.cloud.step

    def source(dm,center,velocity,rotation,rpm):
        if sim.step_count >= START:
            states.append([dm, rpm, center.copy(), velocity.copy(), rotation.copy()])
        return emit(dm,center,velocity,rotation,rpm)

    def transport(*args,**kwargs):
        if sim.step_count >= START:
            states[-1].extend(deepcopy((args,kwargs)))
        return step(*args,**kwargs)

    sim.cloud.emit_from_uav = source
    sim.cloud.step = transport
    for i in range(100):
        sim.step_control(vel_des=(4.,0.,0.),gate_on=True,disc_rpm_cmd=1000.,
                         auger_rpm_cmd=.55/sim.feed_cfg.k_auger_kg_s_per_rpm)
    assert len(states)==100-START
    return sim.granule_cfg,sim.control_dt,states


def direct():
    cfg,dt,states = trajectory()
    flow = np.array([s[0]/dt for s in states[:FRAMES]])
    rpm = np.array([s[1] for s in states[:FRAMES]])
    np.testing.assert_allclose(flow,.55,atol=1e-5)
    np.testing.assert_allclose(rpm,1000.,atol=.001)
    print("Steady V4 inputs",flow,rpm,flush=True)
    inputs = []

    def record(*args):
        xyz = inject(*args)
        inputs.append(xyz.copy())
        return xyz

    def replay(grid,start,count,g,residents):
        return sites[start:start+count].copy()

    results = []
    for mode,supply in (("on",record),("off",replay)):
        e,s = simulate(rpm.mean(),flow.mean(),phase_id=1,duration=dt*FRAMES,
                       contacts=mode=="on",supply=supply)
        if mode=="on":
            sites = np.vstack(inputs)
            clock = [line[1] for line in s["ledger"]]
        assert len(sites)==s["injected"] and clock==[line[1] for line in s["ledger"]]
        assert len(e)+len(s["retained_ids"])+len(s["top_ids"])==s["injected"]
        print(mode,len(e),np.linalg.norm(e[:,7:],axis=1).mean(),flush=True)
        cloud = CoaxialCloud(cfg,dt,mode)
        hits,speeds = [],[]
        for frame,(_,_,center,v,R,args,kwargs) in enumerate(states):
            rows = e[np.floor(e[:,3]/dt)==frame]
            if len(rows):
                cloud.append_exits(rows,np.full(len(rows),s["mass"]),center,v,R)
                speeds.extend(np.linalg.norm(cloud.vel[-len(rows):]-v,axis=1))
            xy,m = cloud.step(*args,**kwargs)
            if len(m):
                hits.append(np.column_stack([xy[:,1],m]))
        y,w = np.vstack(hits).T
        assert len(y)==len(e)==len(speeds) and not cloud.n_airborne
        np.testing.assert_allclose(np.mean(speeds),np.linalg.norm(e[:,7:],axis=1).mean(),atol=1e-10)
        np.testing.assert_allclose(w.sum(),len(e)*s["mass"],rtol=1e-10)
        residual = flow.sum()*dt-s["injected"]*s["mass"]
        assert 0<=residual<s["mass"]
        lo,hi = quantile(y,w,[.05,.95])
        results.append(dict(mode=mode,phase=s["phase"],input_rpm=rpm.mean(),flow_kg_s=flow.mean(),
                            pulse_s=FRAMES*dt,injected=s["injected"],landed=len(y),
                            retained=len(s["retained_ids"]),top=len(s["top_ids"]),
                            residual_kg=residual,exit_m_s=np.mean(speeds),landing_y90_m=hi-lo,
                            vane_net_J_kg=s["net_vane_J_kg"]))
    return results


if __name__=="__main__":
    out = ROOT/"results"
    out.mkdir(exist_ok=True)
    write(out/"direct_pulse.csv",direct())
