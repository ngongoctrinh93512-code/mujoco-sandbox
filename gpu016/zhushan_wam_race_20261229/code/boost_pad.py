"""Simulator-only sensitivity test. Never imported by a training or ranking program."""
from bank import *
def main():
    dst=Path('raw/boost_pad')
    dst.mkdir(exist_ok=True,parents=True)
    out=[]
    for s in ALL:
        kw=case(s,0)
        e=make_zhushan_env_v26(eg.ZhushanSlingEnv,**kw)
        e.reset(seed=kw['seed'])
        x,y,z=e._pad_A_pos
        assert e.pad_echo_bias_m is None and not e.god_view_lookahead
        out.append(dict(site=s,surface=e._radar_surface_mode_active(),pad=float(z),ground=float(e._ground_z(x,y)),
            offset=float(e._radar_surface_offset(x,y)),initial_radar=float(e._last_radar_obs_m),initial_z=float(e._get_uav_state()[0][2])))
        e.close()
    (dst/'offsets.json').write_text(json.dumps(out,allow_nan=False))
    for s in [r['site'] for r in out if r['offset']<-1]:
        for b in (0,3,4):
            f=dst/f'{s}_{b}.json'
            if f.exists():continue
            # Apply the built-in echo bias only in LAND_A, using the observed reset residual.
            r=simulate((s,b,0),calibrate=True)
            z={k:v for k,v in r.items() if k not in ['prof','trace','wall_s']}
            z['sample_count']=len(r['trace'])
            f.write_text(json.dumps(z,allow_nan=False))
            print(s,b,z['start_residual'],z['safe_pass'],z['end_soc_pct'],flush=True)
if __name__=='__main__':main()
