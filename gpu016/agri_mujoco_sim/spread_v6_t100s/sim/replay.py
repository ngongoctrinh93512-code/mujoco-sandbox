"""10 Hz observed-flow replay. No boundary inference or second actuator filtering."""
from control import *
from scipy.ndimage import gaussian_filter1d
INPUT=ROOT/'telemetry/replay'
def trace(name):
    t=pd.read_csv(INPUT/(name+'.csv'))
    if not np.allclose(np.diff(t.time_s),.1,atol=.00001):raise ValueError('Replay needs continuous 10 Hz')
    if not np.isfinite(t[['x_m','y_m','speed_mps','q_kg_s','rpm','height_m']].to_numpy()).all() or (t.q_kg_s<0).any():
        raise ValueError('Invalid telemetry')
    # Smoothed course is only a proxy for physical yaw, especially at low speed.
    x,y=[np.gradient(gaussian_filter1d(t[k].to_numpy(),2)) for k in ('x_m','y_m')]
    t['heading']=np.arctan2(y,x)
    s=t.q_kg_s>0
    if t.loc[s,'height_missing'].any():raise ValueError('No AGL on active frame')
    return t[s]
def run(args):
    name,f,cal,dest=args
    t=trace(name)
    lo,hi=limits()
    rho=CFG['density_kg_m3'][CFG['materials'].index(f)]
    xy=[];valid=[];mass=[];details=[]
    for j,a in enumerate(t.itertuples()):
        q=float(np.clip(a.q_kg_s,*lo));r=float(np.clip(a.rpm,*hi))
        domain=a.q_kg_s==q and a.rpm==r
        p,w=release(q,r,f)
        # Stratified sample for real-time 10 Hz replay. Deterministic at a given source frame.
        rng=np.random.default_rng(6000+a.Index)
        n=512
        ix=np.searchsorted(w.cumsum(),(np.arange(n)+rng.random(n))/n)
        eta,bias,fit_domain=calibration(cal,q,r,f)
        domain=domain and fit_domain
        out=propagate(p[ix],a.height_m,a.speed_mps,rho,eta=eta)
        u=np.exp(bias*np.sign(out[:,1]));u*=a.q_kg_s*.1/u.sum()
        c=np.cos(a.heading);s=np.sin(a.heading)
        pos=out[:,:2]@np.array([[c,s],[s,-c]])+[a.x_m,a.y_m]
        xy.append(pos);mass.append(u);valid.append(np.repeat(domain,n))
        details.append((a.time_s,a.q_kg_s,a.rpm,q,r,int(domain),eta,bias,a.q_kg_s*.1,a.x_m,a.y_m,a.height_m,a.speed_mps,a.heading,*(u@pos/u.sum())))
        if j%200==0:print(name,f,j,len(t),flush=True)
    pts=np.vstack(xy);kg=np.hstack(mass);valid=np.hstack(valid)
    xmin,ymin=np.floor(pts.min(0));xmax,ymax=np.ceil(pts.max(0))
    edges=[np.arange(ymin,ymax+DX,DX),np.arange(xmin,xmax+DX,DX)]
    A,B=[np.histogram2d(*pts[s,::-1].T,bins=edges,weights=kg[s])[0] for s in [valid,~valid]]
    key=name+'_'+f
    np.savez_compressed(dest/(key+'.npz'),supported_kg=A,edge_proxy_kg=B,xmin=xmin,ymin=ymin,dx=DX)
    pd.DataFrame(details,columns='time_s q_kg_s rpm shape_Q shape_rpm in_domain eta bias kg x_m y_m h_m speed_mps yaw_proxy_rad cx_m cy_m'.split()).to_csv(dest/(key+'.csv'),index=False)
    total=t.q_kg_s.sum()*.1
    info=json.loads((INPUT/'metadata.json').read_text())[name]
    err=abs(total-A.sum()-B.sum())
    assert err<1e-6 and abs(total-info['raw_meter_kg'])<1e-4
    return dict(trace=name,rid=info['rid'],fertilizer_assumed=f,emitting_frames=len(t),h_median_m=t.height_m.median(),
        source_kg=total,supported_kg=A.sum(),unsupported_shape_proxy_kg=B.sum(),supported_pct=100*A.sum()/total,
        mass_error_kg=err,under_rpm_frames=(t.rpm<CFG['min_disc_rpm']).sum(),low_speed_heading_kg=t.q_kg_s[t.speed_mps<1].sum()*.1,
        speed_above_7_frames=(t.speed_mps>CFG['max_obstacle_speed_m_s']).sum(),
        meter_sha=hashlib.sha256((INPUT/(name+'.csv')).read_bytes()).hexdigest())
def calibration(cal,q,r,f):
    if cal is None:return 1.,0.,True
    if f!=cal['calibrated_material']:raise ValueError('Wrong material')
    fit=cal['fit']
    Q=np.clip(q,fit['Q_min'],fit['Q_max']);R=np.clip(r,fit['rpm_min'],fit['rpm_max'])
    def evaluate(k):
        return fit[k+'0']+fit[k+'_Q']*(Q-fit['Q0'])+fit[k+'_rpm']*(R-fit['rpm0'])/1000
    eta,bias=evaluate('eta'),evaluate('bias')
    if not np.isfinite([eta,bias]).all() or abs(bias)>10 or not 0<eta<=4:raise ValueError('Invalid fit')
    return eta,bias,q==Q and r==R
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seal',type=Path)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--seal-sha256')
    a=ap.parse_args()
    if a.seal and not a.out:ap.error('--seal requires separate --out')
    cal=json.loads(a.seal.read_text()) if a.seal else None
    dest=a.out or OUT/'replayed'
    if not dest.resolve().is_relative_to(HERE):ap.error('Choose a path inside sim/')
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if cal is not None:
        if a.seal_sha256 and digest(a.seal)!=a.seal_sha256:ap.error('Seal digest mismatch')
        for path in [ROOT/'physics.json',HERE/'kernel.py',HERE/'flight.cpp',HERE/'flight.so',BANK]:
            if cal['model'][str(path.relative_to(ROOT))]!=digest(path):raise ValueError('Sealed model differs '+str(path))
        if PRE and not cal['is_rehearsal']:ap.error('Cannot use rehearsal DEM for real field replay')
        if cal['calibrated_material'] not in CFG['materials'] or type(cal['is_rehearsal']) is not bool:raise ValueError('Invalid seal')
        if dest.exists() and any(dest.iterdir()):ap.error('Refusing to overwrite prior replay')
    dest.mkdir(parents=True,exist_ok=True)
    materials=CFG['materials'] if cal is None else [cal['calibrated_material']]
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    (dest/'inputs.json').write_text(json.dumps(dict(DEM_sha256=digest(BANK),preview=PRE,physics_sha256=digest(ROOT/'physics.json'),
        seal_sha256=digest(a.seal) if a.seal else None,is_rehearsal=cal['is_rehearsal'] if cal else None,
        external_digest_checked=bool(a.seal_sha256),field_validation='unverified',materials=materials),indent=2))
    names=list(json.loads((INPUT/'metadata.json').read_text()))
    with ProcessPoolExecutor(N_WORKERS) as ex:
        results=list(ex.map(run,product(names,materials,[cal],[dest])))
    u=pd.DataFrame(results)
    u.to_csv(dest/'summary.csv',index=False)
    from figures import replay_figure
    replay_figure(dest)
    print(u.drop(columns='meter_sha').to_string(index=False))
