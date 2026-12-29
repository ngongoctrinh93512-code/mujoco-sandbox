"""Single-flight alignment. No dynamic time warping, no observation interpolation."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

COLUMNS = ('height_m', 'speed_ms', 'vz_ms', 'soc_pct')
REFS = ('bare_ground', 'takeoff', 'dsm', 'radar_surface', 'unknown')
MODELS = ('T100', 'T100S')


def checked_observations(path, height_ref=None):
    raw = pd.read_csv(path, encoding='utf-8-sig', dtype=str)
    if 't_s' not in raw:
        raise ValueError('Missing t_s: elapsed flight clock, not video frame time')
    frame = pd.DataFrame(index=raw.index)
    frame['t_s'] = pd.to_numeric(raw.t_s, errors='coerce')
    ref = raw.get('height_ref', pd.Series('unknown', index=raw.index)).fillna('unknown')
    ref = ref.str.strip().str.lower().where(lambda x: x.isin(REFS), 'unknown')
    if height_ref:
        if ((ref != 'unknown') & (ref != height_ref)).any():
            raise ValueError('Conflicting height reference')
        ref[:] = height_ref
    frame['height_ref'] = ref
    for name in COLUMNS:
        col = pd.to_numeric(raw.get(name, pd.Series(np.nan, index=raw.index)), errors='coerce')
        ok = np.isfinite(col)
        if name == 'soc_pct':
            ok &= col.between(0, 100)
        if name == 'speed_ms':
            ok &= col >= 0
        if name == 'height_m':
            ok &= (ref == 'takeoff') | (col >= 0)
        if name + '_valid' in raw:
            ok &= raw[name + '_valid'].str.strip().str.lower().isin(['true', '1', 'yes', '1.0'])
        frame[name] = col.where(ok)
    frame = frame.loc[np.isfinite(frame.t_s)].copy()
    if frame.empty:
        raise ValueError('No usable flight clock; never substitute video time')
    if (frame.t_s.diff() < 0).any():
        raise ValueError('Clock decreases; split flights or resolve OCR issues first')
    repeats = frame.duplicated('t_s', keep=False)
    duplicate_times = int(frame.loc[repeats, 't_s'].nunique())
    # Paused playback does not increase the weight of a second. Exclude conflicting readings.
    gb = frame.groupby('t_s', sort=False)
    unique = gb.first()
    conflict = gb.nunique() > 1
    unique = unique.mask(conflict)
    unique['height_ref'] = unique.height_ref.fillna('unknown')
    unique['conflicting_reading'] = conflict.any(axis=1)
    stats = dict(input_frames=len(raw), missing_clock=len(raw)-len(frame),
                 repeated_times=duplicate_times, conflicting_times=int(conflict.any(axis=1).sum()))
    return unique.reset_index(), stats


def describe(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not a.size:
        return {'n': 0}
    return dict(n=len(a), minimum=float(a.min()), maximum=float(a.max()), median=float(np.median(a)),
                p90=float(np.percentile(a, 90)))


def errors(obs, pred):
    e = np.array(pred)-np.array(obs)
    e = e[np.isfinite(e)]
    if not len(e):
        return dict(paired=0, mae=None)
    return dict(paired=len(e), mae=float(abs(e).mean()), rmse=float(np.sqrt((e*e).mean())),
                bias=float(e.mean()), p90_abs=float(np.percentile(abs(e), 90)))


def align_sim(df, npz, engine, model, maxgap):
    meta = json.loads(engine.read_text())
    if model not in MODELS or meta.get('model') != model:
        raise ValueError('A verified matching T100/T100S model is required')
    if meta.get('sim_config', {}).get('aircraft', model) != model:
        raise ValueError('Conflicting engine aircraft metadata')
    if not meta.get('dynamics_complete'):
        return dict(status='incomplete_simulation', errors={})
    duration = float(meta['cycle_time_s'])
    pack = float(meta['airframe']['nominal_Wh'])
    if not (np.isfinite(duration) and duration > 0 and np.isfinite(pack) and pack > 0):
        raise ValueError('Invalid simulation time or nominal capacity')
    with np.load(npz, allow_pickle=False) as data:
        t = data['t']
        vel, pos, agl, energy = (data[key] for key in ('uav_vel', 'uav_pos', 'agl', 'energy_Wh'))
    if len(t) < 2 or not np.isfinite(t).all() or not (np.diff(t)>0).all():
        raise ValueError('Invalid telemetry clock')
    if t[0] > .01 or t[0] < 0 or duration-t[-1] > maxgap or duration < t[-1]-.001:
        raise ValueError('Telemetry and engine clocks do not match')
    total = float(meta['total_energy_Wh'])
    if not np.isfinite(energy).all() or (np.diff(energy)<-1e-6).any() or not 0<=total-energy[-1]+1e-5<=10:
        raise ValueError('Check engine and telemetry energy ledger')
    elapsed = df.elapsed_s.to_numpy()
    # V4 samples position/velocity before integration, but stamps t and energy after the step.
    state_t = t-t[0]
    def mask(axis):
        i = np.searchsorted(axis, elapsed, side='left').clip(1, len(axis)-1)
        exact = np.minimum(abs(elapsed-axis[i]),abs(elapsed-axis[i-1])) < 1e-6
        return ((elapsed>=axis[0]-1e-6) & (elapsed<=axis[-1]+1e-6) &
                ((axis[i]-axis[i-1] <= maxgap+1e-6) | exact))
    inside = mask(state_t)
    def interp(a):
        return np.where(inside, np.interp(elapsed, state_t, a), np.nan)
    df['in_sim_window'] = inside
    df['sim_agl_m'] = interp(agl)
    df['sim_takeoff_m'] = interp(pos[:, 2]-pos[0, 2])
    surface_ref = meta.get('height_ref', 'bare_ground')
    if surface_ref not in ('dsm','bare_ground'):
        raise ValueError('Unidentified simulation surface')
    df['sim_height_m'] = np.select([df.height_ref == 'takeoff', df.height_ref == surface_ref],
                                   [df.sim_takeoff_m, df.sim_agl_m], default=np.nan)
    df['sim_speed_ms'] = interp(np.linalg.norm(vel[:, :2], axis=1))
    df['sim_vz_ms'] = interp(vel[:, 2])
    if t[0] > 0:
        t,energy=np.r_[0,t],np.r_[0,energy]
    df['sim_used_pp'] = np.where(mask(t), np.interp(elapsed,t,energy)*100/pack, np.nan)
    if meta.get('start_imputed'):
        df['sim_used_pp'] = np.nan
    metrics = {}
    for key in ('speed_ms', 'vz_ms', 'used_pp', 'height_m'):
        df[key + '_error'] = df['sim_' + key] - df[key]
        if key == 'height_m':
            for ref in ('takeoff', 'bare_ground', 'dsm'):
                sub = df[df.height_ref == ref]
                metrics['height_' + ref + '_m'] = errors(sub[key], sub['sim_' + key])
        else:
            metrics[key] = errors(df[key], df['sim_' + key])
    return dict(status='aligned', duration_s=duration, used_pp=total*100/pack, errors=metrics,
                surface_ref=surface_ref, start_imputed=bool(meta.get('start_imputed')),
                budget_status=meta.get('battery_status'), outside_or_in_sim_gap=int((~inside).sum()))


def score(path, *, takeoff=None, landing=None, height_ref=None, sim=None, engine=None, model=None, maxgap=.5):
    if landing is not None and takeoff is None:
        raise ValueError('Landing requires a takeoff timestamp')
    if takeoff is not None and not np.isfinite(takeoff):
        raise ValueError('Invalid takeoff time')
    if landing is not None and (not np.isfinite(landing) or landing <= takeoff):
        raise ValueError('Invalid landing time')
    if not np.isfinite(maxgap) or maxgap<=0:
        raise ValueError('Invalid maximum simulation gap')
    df, report = checked_observations(path, height_ref)
    if takeoff is not None:
        df = df[df.t_s>=takeoff].copy()
        if landing is not None:
            df = df[df.t_s<=landing].copy()
        df['elapsed_s'] = df.t_s-takeoff
    if df.empty:
        raise ValueError('No observations inside the specified flight interval')
    start = df.soc_pct.iloc[0] if takeoff is not None and df.t_s.iloc[0] == takeoff else np.nan
    end = df.soc_pct.iloc[-1] if landing is not None and df.t_s.iloc[-1] == landing else np.nan
    df['used_pp'] = start-df.soc_pct
    reset = int((df.soc_pct.dropna().diff()>0).sum())
    if reset:
        df['used_pp'] = np.nan
    measured = float(start-end) if (not reset and 0<=end<start<=100) else None
    duration = float(landing-takeoff) if landing is not None else None
    gaps = np.diff(df.t_s)
    report.update(model=model, samples=len(df), observed_span_s=float(df.t_s.iloc[-1]-df.t_s.iloc[0]),
                  duration_s=duration, measured_used_pp=measured, soc_increases=reset,
                  time_gaps_over_1_5s=int((gaps>1.5).sum()), max_time_gap_s=float(gaps.max()) if len(gaps) else None,
                  missing={k:int(df[k].isna().sum()) for k in COLUMNS},
                  by_height_reference={k:describe(s.height_m) for k,s in df.groupby('height_ref')},
                  speed_ms=describe(df.speed_ms), vz_ms=describe(df.vz_ms), soc_pct=describe(df.soc_pct))
    if sim is not None:
        if takeoff is None or engine is None:
            raise ValueError('Simulation scoring requires engine metadata and a verified takeoff clock')
        info=align_sim(df, Path(sim), Path(engine), model, maxgap)
        report['simulation']=info
        if info['status']=='aligned':
            info['duration_error_s']=info['duration_s']-duration if duration is not None else None
            info['soc_error_pp']=info['used_pp']-measured if measured is not None and not info['start_imputed'] else None
    return report, df


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('obs', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('--model', choices=MODELS)
    p.add_argument('--takeoff', type=float)
    p.add_argument('--landing', type=float)
    p.add_argument('--sim', type=Path)
    p.add_argument('--engine', type=Path)
    p.add_argument('--height-ref', choices=REFS)
    p.add_argument('--maxgap', type=float, default=.5)
    args=vars(p.parse_args())
    dest=args.pop('dest')
    result, frame=score(args.pop('obs'), **args)
    dest.mkdir(parents=True, exist_ok=False)
    (dest/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    frame.to_csv(dest/'matched.csv', index=False, float_format='%.6f')
    print('Evaluated samples', len(frame), 'model',args['model'] or 'unverified')

if __name__=='__main__':
    main()
