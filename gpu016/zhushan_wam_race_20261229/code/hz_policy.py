"""Only causal observables enter the 1 Hz planner. Simulated research use."""
from math import hypot,isfinite
def clip(x,lo,hi):return min(hi,max(lo,x))
def sample(x,points):
    if x<=points[0][0]:return points[0][1]
    for (a,b),(c,d) in zip(points,points[1:]):
        if x<=c:return b+(d-b)*(x-a)/max(c-a,1.e-7)
    return points[-1][1]
def policy_context(o):
    x,y,z=map(float,o['uav_pos'])
    u,v,w=map(float,o['uav_vel'])
    vec=dict(t=float(o['t_s']),x=x,z=z,speed=hypot(u,v),vz=w,radar=float(o['radar_obs_m']),lock=bool(o['radar_locked']),
        swing=float(o['swing_deg']),tension=float(o['tension_N']),soc=float(o['soc_pct']))
    assert all(isfinite(a) for a in vec.values())
    return vec
def prior_at(table,mode,site,leg,progress,plan):
    if table is None:return [(1.,0.)]*6
    out=[]
    for a in range(len(plan)):
        x=table[mode][site][str(a)][leg]
        out.append(tuple(sample(progress,[(.10,x[0][j]),(.50,x[1][j]),(.66,x[2][j])]) for j in [0,1]))
    return out
def decide(obs,prev,old,ctx,loaded):
    """Recompute a bounded height offset and speed target for this second.
    Learned action values are regularizers, never interpreted as a local clearance."""
    dist=ctx['dist'];site=ctx['site'];plan=ctx['menu'];a=ctx['a']
    i,ho,mo,hb,mb,vo,vb,kg=plan[a]
    h0,v0=(hb,vb) if loaded else (ho,vo)
    vmax=13.5 if loaded else 13.7
    dh0,cmd=old
    f=clip(obs['x']/dist,0.,1.);p=1-f if loaded else f;left=(1-p)*dist
    radar=obs['radar'];v=obs['speed'];vz=obs['vz']
    valid=obs['lock'] and 0.<radar<=60.
    dr=0.
    if prev and prev['lock'] and valid:dr=clip((radar-prev['radar'])/max(.5,obs['t']-prev['t']),-5.,5.)
    # Look only at the planned coarse elevation, not the true floor or obstacles.
    ahead=obs['x']+(-1 if loaded else 1)*max(8.,v*2.)
    wp=ctx['back' if loaded else 'front']
    rise=sample(ahead,wp)-sample(obs['x'],wp)
    height_gap=sample(ahead,wp)+dh0-obs['z']
    human=ctx.get('human')
    if human is not None:
        from hz_human import reference
        u=reference(human,loaded,p,dist,ctx['dz'],v,vz)
        trust=clip(float(u['weight']),0,1)
        dv=clip(float(u['dv']),-4.,4.)
        climb=clip(float(u['vz']),-4.,4.)
    else:dv=climb=trust=0.
    vis=prior_at(ctx.get('table'),ctx['mode'],site,'back' if loaded else 'out',p,plan)
    ps,q=vis[a]
    rel=clip((obs['swing']-12.)/10.,0,1) if loaded else 0.
    tension=clip((obs['tension']/max(1.,kg*9.80665)-1.25)/.3,0,1) if loaded else 0.
    hazard=max(rel,tension)
    budget=clip((obs['soc']-16.)/10.,0.,1.)
    # Keep the landing controller in charge of the final blend.
    taper=min(clip(left/30.,0.,1.),clip(p*dist/16.,0.,1.))
    risk=clip((1.-ps)*2.,0.,1.)
    anticip=clip(.24*rise+.12*height_gap+.45*trust*(climb-vz),-1.4,2.)
    if valid:
        low=clip((h0+(2 if loaded else 0)-radar-1.4*min(0.,dr)-2.)/5.,0.,1.)
    else:low=0.
    height=taper*(anticip+.65*risk+.5*hazard+.85*low)
    vel=clip(v0+taper*(.24*trust*clip(v+dv-v0,-3.,3.)+.32*budget-.58*risk-
                        .23*max(0.,rise-2.)-1.8*hazard-1.4*low),4.,vmax)
    # If ranging is unavailable or deteriorating, don't request a below-nominal profile.
    floor=0. if (not valid or dr<-.65 or radar<h0+3. or hazard>.25 or left<25.) else -2.
    height=clip(height,max(20.-h0,floor),min(4.,52.-h0))
    if left<8.:height=0.;vel=v0
    def eval_one(dh,vs):
        # Embed the local action in the same calibrated discrete command space.
        w=[]
        for j,row in enumerate(plan):
            if loaded:gap=((hb+dh-row[3])/3.)**2+((vs-row[6])/1.5)**2+((kg-row[7])/6.)**2
            else:gap=((ho+dh-row[1])/3.)**2+((vs-row[5])/1.5)**2
            w.append(1./(1.+gap)**2)
        bonus=sum(z*(.6*clip((r-ps)/.15,-1.,1.)+.4*clip((x-q)/15.,-1.,1.)) for z,(r,x) in zip(w,vis))/sum(w)
        return -(.8*(dh-height)**2+.7*(vs-vel)**2+.12*(dh-dh0)**2+.12*(vs-cmd)**2)+.9*bonus*taper
    lo=max(20.-h0,dh0-1.,min(floor,dh0+1.))
    hi=min(52.-h0,dh0+1.,4.)
    hs=sorted({clip(x,lo,hi) for x in [dh0-1,dh0,dh0+1,height,0.]})
    vs=sorted({clip(x,max(4.,cmd-1.),min(vmax,cmd+1.)) for x in [cmd-1.,cmd,cmd+1.,vel,v0]})
    value,dh,speed=max((eval_one(a,b),a,b) for a in hs for b in vs)
    assert abs(dh-dh0)<=1.00001 and abs(speed-cmd)<=1.00001
    return (dh,speed),dict(p=p,dh=dh,speed_cmd=speed,h_cmd=h0+dh,velocity_prior=dv,vertical_prior=climb,
        human_weight=trust,p_safe_prior=ps,delta_net_prior=q,objective=value,n_options=len(hs)*len(vs),radar_rate=dr)

