"""First-return diagnostics on the 24 development logs, exclusively on gpu016.

Only aircraft model, full-sortie OD, mapped terrain and wind enter the forecast.
OD is retrospective. No claim of forecasting unseen sites, true clearance or SOC.
Start at the first available frame. Stop after reaching 65% of OD and first
returning within 25 m of A, for both observations and reconstruction. This
excludes unloading and landing. Sensor clock remains unscaled. Shape is a
separate, duration-independent comparison by horizontal arc length per leg.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from trajectory import trace

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent
RAW = Path('/data/zh_dji_session41/raw')
sys.path.insert(0, str(ROOT/'std'))
from extract import parse, sub, val


def scene(row):
    scale = np.array([111319*np.cos(np.deg2rad(row.base_lat)), 110900])
    origin = np.array([row.base_lon, row.base_lat])
    b = (np.array([row.far_lon, row.far_lat])-origin)*scale
    route = dict(x_m=float(b[0]), y_m=float(b[1]), dz_m=float(row.dh_m),
                 lateral_sd_m=0., wind_ms=float(row.wind_ms))
    return route, origin, scale


def profile(code):
    folder = ROOT/'align'/'scenes'/code
    meta = json.loads((folder/'scene_meta.json').read_text())
    z = np.load(folder/'z_grid.npy', allow_pickle=False)
    assert z.shape == (meta['ny'], meta['nx']) and meta['source']=='Copernicus DSM 30m'
    y = round(-meta['y_min']/meta['dy'])
    xx = np.arange(z.shape[1])*meta['dx']+meta['x_min']
    d = meta['distance_m']
    v = np.interp(np.linspace(0, d, int(np.ceil(d/5))+1), xx, z[y])
    return list(v-v[0])


def observed(code, origin, scale):
    obs = pd.read_csv(ROOT/'observed'/(code+'.csv'))
    frames = parse((RAW/(code+'.bin')).read_bytes())[2]
    times = parse((RAW/(code+'.std')).read_bytes())[1][:len(frames)]
    t = np.round([val(sub(parse(f),1),28) for f in times], 3)
    xy = np.array([[val(z,1),val(z,2)] for z in (sub(parse(f),2) for f in frames)])
    keep = np.r_[np.diff(t)>0, True]
    assert np.all(np.diff(t)>=0) and np.allclose(t[keep],obs.t_s)
    assert obs.height_ref.eq('takeoff').all()
    return np.column_stack((t[keep]-t[0], (xy[keep]-origin)*scale, obs.height_m, obs.speed_ms, obs.vz_ms))


def cut(track, distance):
    r = np.linalg.norm(track[:,1:3], axis=1)
    far = np.flatnonzero(r>=.65*distance)[0]
    i = far+np.flatnonzero(r[far:]<=25.)[0]
    tr = track[:i+1].copy()
    assert np.isfinite(tr).all() and np.all(np.diff(tr[:,0])>0)
    return tr


def shape(tr):
    # One hundred equal-arc intervals per leg, excluding stationary duplicates.
    peak = np.argmax(np.linalg.norm(tr[:,1:3],axis=1))
    legs = []
    for a in (tr[:peak+1], tr[peak:]):
        d = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(a[:,1:3],axis=0),axis=1))]
        sel = np.r_[np.diff(d)>1e-6,True]
        target = d[-1]*np.arange(.5,100)/100.
        legs.append(np.column_stack([np.interp(target,d[sel],c[sel]) for c in a[:,1:4].T]))
    return np.concatenate(legs)


def compare(actual, forecast):
    d = shape(forecast)-shape(actual)
    endpoint = forecast[np.argmax(np.linalg.norm(forecast[:,1:3],axis=1)),1:3]
    perp = np.array([-endpoint[1],endpoint[0]])/np.linalg.norm(endpoint)
    def length(tr):
        return np.linalg.norm(np.diff(tr[:,1:3],axis=0),axis=1).sum()
    a, b = actual[-1,0], forecast[-1,0]
    ticks = np.arange(int(min(a,b))+1)
    # Never interpolate across a sensor gap > 0.5 s.
    t = actual[:,0]
    k = np.searchsorted(t,ticks)
    good = (t[k]==ticks) | (t[k]-t[np.maximum(k-1,0)]<=.5)
    def at(tr):
        return np.column_stack([np.interp(ticks[good],tr[:,0],c) for c in tr[:,1:].T])
    e = at(forecast)-at(actual)
    return dict(obs_return_s=a, pred_return_s=b, return_bias_s=b-a,
                return_ape_pct=100*abs(b/a-1), max_gap_s=np.diff(t).max(),
                start_offset_m=np.linalg.norm(actual[0,1:3]),
                path_ape_pct=100*abs(length(forecast)/length(actual)-1),
                cross_m=np.abs(d[:,:2]@perp).mean(),
                clock_speed_ms=np.abs(e[:,3]).mean(), clock_vz_ms=np.abs(e[:,4]).mean(),
                shape_xy_m=np.linalg.norm(d[:,:2],axis=1).mean(),
                shape_z_m=np.abs(d[:,2]).mean(),
                clock_xy_m=np.linalg.norm(e[:,:2],axis=1).mean(),
                clock_z_m=np.abs(e[:,2]).mean(),
                clock_3d_m=np.linalg.norm(e[:,:3],axis=1).mean(),
                paired_s=int(good.sum()), observed_ticks=int(a)+1,
                clock_pct=100*good.sum()/(int(a)+1),
                union_pct=100*good.sum()/(int(max(a,b))+1))


def main():
    from simulate import single
    params = json.loads((DIR/'params.json').read_text())
    sample = pd.read_csv(ROOT/'sample.csv').set_index('code')
    files = sorted((ROOT/'observed').glob('F[0-9][0-9][0-9].csv'))
    records = []
    for f in files:
        code = f.stem
        row = sample.loc[code]
        route, origin, scale = scene(row)
        dist = np.hypot(route['x_m'],route['y_m'])
        actual = cut(observed(code, origin, scale),dist)
        for terrain in ['linear','DSM']:
            if terrain=='DSM':
                route['terrain_m'] = profile(code)
            seconds, wh = single(route, 70., params[row.model])
            lap = dict(kg=70., model=row.model, seconds=seconds, wh=wh,
                       first=True,last=True,seed=709,soc_start=100,soc_end=100-wh/21.525)
            frame = pd.DataFrame(trace(lap,route))
            frame['vxy_ms'] = np.hypot(frame.vx_ms,frame.vy_ms)
            pred = frame[['t_s','x_m','y_m','z_m','vxy_ms','vz_ms']].to_numpy()
            records.append(dict(code=code,model=row.model,terrain=terrain,
                                **compare(actual,cut(pred,dist))))
    x = pd.DataFrame(records)
    assert len(x)==len(files)*2 and not x.isna().any().any()
    x.to_csv(DIR/'geo_pairs.csv',index=False,float_format='%.5f')
    out = []
    for (model,terrain),g in x.groupby(['model','terrain']):
        scores = g.drop(columns=['model','terrain','code','paired_s','observed_ticks']).median()
        out.append(dict(model=model,terrain=terrain,n=len(g),
                        early_n=int((g.return_bias_s<0).sum()),gapped_n=int((g.max_gap_s>.5).sum()),
                        mean_cross_m=g.cross_m.mean(),mean_shape_z_m=g.shape_z_m.mean(),
                        mean_speed_ms=g.clock_speed_ms.mean(),mean_vz_ms=g.clock_vz_ms.mean(),
                        pooled_coverage_pct=100*g.paired_s.sum()/g.observed_ticks.sum(),
                        **scores.to_dict()))
    summary = pd.DataFrame(out)
    summary.to_csv(DIR/'geo_summary.csv',index=False,float_format='%.5f')
    print(summary.round(2).to_string(index=False))


if __name__=='__main__':
    main()
