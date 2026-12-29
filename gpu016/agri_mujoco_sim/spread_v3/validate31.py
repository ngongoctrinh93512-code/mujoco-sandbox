import json,asyncio
from pathlib import Path
import server31 as m
import numpy as np
from PIL import Image
root=m.SCENES_DIR
n=seg=frames=hits=0
missing=[]
for entry in m.get_scenes_index():
    sid=entry['scene_id'];d=m.load_scene_data(sid)
    ix=d['scene_class'];rgb=np.asarray(Image.open(root/sid/'bund_overlay.png'))[::-1]
    assert np.array_equal(ix==2,rgb[:,:,1]==82)
    assert np.array_equal(ix==3,rgb[:,:,1]==168)
    assert np.array_equal(ix>0,d['in_field'].astype(bool))
    assert ix.max()<4
    prev=json.loads((m.ROOT/'scenes_20'/sid/'real_flights.json').read_text())
    files={k['fid'] for k in d['real_flights']}
    missing.extend((sid,q['fid']) for q in prev if q['fid'] not in files)
    a,b,c,e=entry['bounds_enu']
    for f in d['real_flights']:
        n+=1
        for run in f['segments']:
            seg+=1;frames+=len(run)
            assert np.allclose(np.diff([v[0] for v in run]),.1,atol=.005)
            assert all(a<=v[1]<=b and c<=v[2]<=e for v in run)
    for w in [3.5,4.5,5.2,6.2,6.5,7.4,8,8.5,10]:
        p=m.route(d,w)
        assert len(p)>=2 and not len(p)%2 and all(a<=v[0]<=b and c<=v[1]<=e for v in p)
        assert all(bool(i%2)==t[2] for i,t in enumerate(p))
        hits+=1
print('scenes,flights,segments,frames,routes',len(m.get_scenes_index()),n,seg,frames,hits,'excluded',missing)
for name in ['T60','T70P','T100S']:
    for mode in ['auto_baseline','manual','v3_avoid']:
        s=m.LiveSpreadSession(dict(airframe=name,control_mode=mode))
        s.man_gate=True
        if mode=='manual':s.man_vy=2.
        s.sim.feed.reset(init_mass_kg=.55)
        s.init_m=.55
        for i in range(150):
            z=s.step_tick()
            if z['done']:break
        L=z['ledger']
        assert z['done'] and z['remain_kg']==0 and s.sim.cloud.n_airborne==0 and abs(L['discharged_kg']-.55)<.001,(z['mode'],L)
        assert abs(L['landed_kg']-sum(L[k] for k in ['road_kg','bund_loss_kg','crop_kg','outside_kg']))<.02
        assert L['cons_err_kg']<1e-6
        print(name,mode,'empty',i,'ticks, conservation error',L['cons_err_kg'])
for idx in [0,8,11]:
    scene=m.get_scenes_index()[idx]
    s=m.LiveSpreadSession(dict(scene_id=scene['scene_id'],control_mode='real_replay',flight_idx=0))
    start=s.replay_cursor
    for step in range(45):
        r=s.replay_rows[s.replay_cursor]
        z=s.step_tick()
        assert [z[x] for x in ['t_s','vxy','disc_rpm','auger_rpm','flow_kg_s','remain_kg','soc_pct','swath_m']]==[r[i] for i in [0,4,6,7,8,9,10,11]]
        assert z['ledger']['cons_err_kg']<1e-6
        if z['done'] or s.replay_cursor>=len(s.replay_rows):break
    print(scene['scene_id'],step+1,'reference frames matched')
