"""On gpu016 only. No observed track or clock is passed to the simulator."""
from concurrent.futures import ProcessPoolExecutor
import csv, json, math, re, sys, time, os
from pathlib import Path
import numpy as np
from contracts.airframes import MODELS
from src.run_sim import run_single_mujoco_route

ROOT=Path(__file__).parent.resolve()
SESSION=Path('/data/zh_dji_session41')
RAW=SESSION/'raw'
sys.path.insert(0,str(SESSION))
from wire import parse

def first_charge(code):
    # Only the first frame can initialise SOC. Missing data do not imply full charge.
    try:
        b=parse(parse((RAW/(code+'.bin')).read_bytes())[2][0])
        val=float(parse(b[11][0])[2][0])
        if 10<val<=100: return val,False
    except Exception: pass
    return 100.,True

def job(code,model,laps,kg,wind,span):
    dest=ROOT/'runs'/code
    try:
        dest.mkdir(exist_ok=True,parents=True)
        start,imputed=first_charge(code)
        r=dict(record_id=code,model=model,payload_per_lap_kg=kg,wind_ms=wind,range_m=span)
        cfg=dict(keep_telemetry=True,ignore_kml_waypoints=True,scene_dir=str(ROOT/'scenes'/code),
                 start_pct=start,reserve_pct=10.,telemetry_hz=10,cruise_speed_ms=12.5,
                 seed=41+int(code[1:]),mission_laps=laps)
        result=run_single_mujoco_route(r,cfg)
        a=result.pop('telemetry')
        result.update(height_ref='dsm',surface='Copernicus DSM 30m',start_imputed=imputed)
        keys=['t','phase','uav_pos','uav_vel','soc','energy_Wh','power_kW','lap','agl','loaded','swing_deg']
        if a:
            np.savez_compressed(dest/'telemetry.npz',**{k:np.asarray([row[k] for row in a]) for k in keys})
        tmp=dest/'engine.tmp'
        tmp.write_text(json.dumps(result,allow_nan=False))
        tmp.rename(dest/'engine.json')
        return 'complete' if result['dynamics_complete'] else 'incomplete'
    except Exception as e:
        return 'failed_'+type(e).__name__

def inputs(code,rec,coverage):
    if coverage.get(code)!='complete':return 'skip_dsm'
    p=RAW/(code+'.json');b=RAW/(code+'.bin')
    if not p.exists() or not b.exists() or b.stat().st_size<10 or time.time()-b.stat().st_mtime<1:return 'waiting'
    try:
        raw=json.loads(p.read_text())
    except Exception:return 'waiting'
    try:
        model=raw['drone_type']
        if model not in MODELS: return 'skip_model'
        if str(raw['id'])!=str(rec['id']):return 'skip_link'
        laps=int(raw['delivery_work_lap'])
        if laps<=0 or laps!=float(raw['delivery_work_lap']):return 'skip_laps'
        kg=float(raw['delivery_net_weight'])/1000/laps
        wind=float(rec['wind_ms'])
        if not np.isfinite([kg,wind]).all() or kg<=0 or wind<0:return 'skip_input'
        if MODELS[model].audit(kg,1.6)['over_reference_mass']:return 'skip_over_mass'
        span=json.loads((ROOT/'scenes'/code/'scene_meta.json').read_text())['distance_m']
        return (code,model,laps,kg,wind,span)
    except Exception as exc:return 'skip_invalid_'+type(exc).__name__

def main():
    codes=re.findall(r'F[0-9]{3}',(SESSION/'order').read_text())[:24]
    assert len(set(codes))==24
    records={r['code']:r for r in csv.DictReader(open(ROOT.parent/'sample.csv',encoding='utf-8-sig'))}
    coverage={r['code']:r['scene_status'] for r in csv.DictReader(open(ROOT/'coverage.csv'))}
    state={k:'waiting' for k in codes};models={};running={}
    deadline=time.monotonic()+3600
    with ProcessPoolExecutor(24) as pool:
        while True:
            for code in codes:
                if code in running:
                    if running[code].done():
                        try:state[code]=running.pop(code).result()
                        except Exception as e: state[code]='failed_'+type(e).__name__
                    continue
                if state[code]!='waiting':continue
                answer=inputs(code,records[code],coverage)
                if isinstance(answer,str):
                    state[code]='missing_after_1h' if answer=='waiting' and time.monotonic()>deadline else answer
                    continue
                models[code]=answer[1]
                prev=ROOT/'runs'/code/'engine.json'
                if prev.is_file():
                    state[code]='complete' if json.loads(prev.read_text())['dynamics_complete'] else 'incomplete'
                else:
                    running[code]=pool.submit(job,*answer)
                    state[code]='running'
                    print(code,answer[1],'submitted',flush=True)
            tmp=ROOT/'queue.tmp'
            with open(tmp,'w') as file:
                out=csv.writer(file);out.writerow(['code','model','status'])
                out.writerows((k,models.get(k,''),state[k]) for k in codes)
            tmp.rename(ROOT/'queue.csv')
            if 'waiting' not in state.values() and not running:break
            time.sleep(3)
    print('done',flush=True)

if __name__=='__main__':main()
