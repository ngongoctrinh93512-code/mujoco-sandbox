import server31 as a,numpy as np,json,time
ml=a.get_scenes_index()
tot=0;frames=0;segs=0
for m in ml:
 b=a.load_scene_data(m['scene_id'])
 for f in b['real_flights']:
    tot+=1
    for q in f['segments']:
        frames+=len(q);segs+=1
        assert np.allclose(np.diff([r[0] for r in q]),.1,atol=.005)
 for w in [4.5,6.2,8.5]:
    p=a.route(b,w)
    assert len(p)>=2 and len(p)%2==0,m
    x,u,y,v=m['bounds_enu']
    assert all(x<=i<=u and y<=j<=v for i,j,_ in p)
 print(m['scene_id'],m['field_area_mu'],len(p))
print('flights',tot,frames,segs)
for mode in ['real_replay','manual','auto_baseline','v3_avoid']:
 s=a.LiveSpreadSession(dict(control_mode=mode))
 s.man_gate=True;s.man_vy=3
 t=time.time()
 for i in range(200 if mode!='auto_baseline' else 840):
    f=s.step_tick()
    json.dumps(f,allow_nan=False)
    if i in [0,10,60,120,199,839] or f['done']:print(mode,i,f['pos'],f['disc_rpm'],f['auger_rpm'],f['remain_kg'],s.wp_i,len(s.wps),f['reason'],f['ledger'])
    if f['done']:break
 print((time.time()-t)/(i+1),flush=True)
