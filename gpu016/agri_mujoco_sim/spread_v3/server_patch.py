from pathlib import Path
s=Path('server_3d.py').read_text()
def section(a,b,new):
 global s
 i=s.index(a);j=s.index(b,i);s=s[:i]+new+s[j:]
def sub(a,b):
 global s
 assert a in s,a
 s=s.replace(a,b)
sub("SCENES_DIR = ROOT / 'scenes_20'","SCENES_DIR = ROOT / 'scenes31'\nCAL=json.loads((ROOT/'out/actuator_params_v3.json').read_text())")
sub("STATIC_DIR / 'spread_rc_3d.html'","STATIC_DIR / 'spread31.html'")
sub("SCENES_DIR / scene_id / 'ortho.jpg'","ROOT / 'scenes_20' / scene_id / 'ortho.jpg'")
sub("'engine': 'Agri-Spread V3 MuJoCo 500Hz'","'engine':'Agri-Spread 3.1 MuJoCo 500Hz', 'profiles':{k:{p:v for p,v in m.items() if p.startswith('med_')} for k,m in CAL.items() if k!='ballistic_v3'}")
sub("if scene_id in _SCENE_CACHE:","if scene_id not in {m['scene_id'] for m in json.loads((SCENES_DIR/'index.json').read_text())}: raise ValueError('样区无效')\n    if scene_id in _SCENE_CACHE:")
section('    # Attach counterfactual','@app.get(\'/\')', '''    return metas

def route(b,w):
    # Connect working runs across *all* footprints, crossing gaps with gate off.
    field=b['in_field']
    x0,x1,y0,y1=b['meta']['bounds_enu']; c=b['meta']['cell_m']
    def plan(horizontal):
        z=field if horizontal else field.T
        lo,hi=np.flatnonzero(z.any(axis=1))[[0,-1]]
        n=max(1,round((hi-lo+1)*c/w));mid=(hi+lo+1)*c/2
        pts=[]
        for offset in mid+(np.arange(n)-(n-1)/2)*w:
            line=z[min(len(z)-1,int(offset/c))]
            segs=[]
            for l,r in np.flatnonzero(np.diff(np.r_[False,line>0,False])).reshape(-1,2):
                if (r-l)*c<3: continue
                segs.append([l*c+.45,r*c-.45])
            if not segs:continue
            if pts:
                prev=pts[-1][0]-x0 if horizontal else pts[-1][1]-y0
                if abs(prev-segs[-1][-1])<abs(prev-segs[0][0]):segs=[p[::-1] for p in segs[::-1]]
            for seg in segs:
                for i,v in enumerate(seg):
                    x,y=(v,offset) if horizontal else (offset,v)
                    pts.append((round(x0+x,3),round(y0+y,3),bool(i)))
        return pts
    def score(p):
        diffs=np.diff(np.array(p)[:,:2],axis=0) if p else np.zeros((0,2))
        lengths=np.linalg.norm(diffs,axis=1)
        return float(lengths[::2].sum()-.12*lengths[1::2].sum()-len(p)*.35) if p else -1e6
    return max(plan(True),plan(False),key=score)

@app.get('/api/scene/{scene_id}/edge.png')
async def edge(scene_id:str):
    load_scene_data(scene_id)
    return FileResponse(SCENES_DIR/scene_id/'edge.png')

@app.get('/api/scene/{scene_id}/route')
async def get_route(scene_id:str,swath_m:float=6.2):
    return route(load_scene_data(scene_id),float(np.clip(swath_m,3.5,10)))

''')
section('    # Return compact','@app.get(\'/api/benchmarks\')', '''    flights=[]
    for idx,f in enumerate(b['real_flights']):
        for j,seg in enumerate(f['segments']):
            flights.append(dict(fid=f['fid'],drone_type=f['drone_type'],mode=f['mode'],flight_idx=idx,segment=j,
                n_points=len(seg),swath_m=f['swath_m'],track_xy=[[r[1],r[2],r[5]] for r in seg],
                start=seg[0][0],stop=seg[-1][0],active=sum(row[5] for row in seg)))
    return {'meta':b['meta'],'real_flights':flights,'auto_route':route(b,6.2)}

''')
sub("self.replay_cursor = 0\n        self.replay_rows:", """self.seg=int(cfg.get('segment',0))
        if self.control_mode=='real_replay':
            self.airframe=self.bundle['real_flights'][self.replay_flight_idx]['drone_type']
        self.replay_cursor = 0
        self.replay_rows:""")
section('        self.wps = generate_field','        init_m =', '''        self.wps=route(self.bundle,self.swath_m)
        self.wp_i=1
        f0=self.bundle['real_flights'][self.replay_flight_idx]
        self.replay_rows=f0['segments'][self.seg]
        self.replay_meta={k:f0[k] for k in ('fid','drone_type','mode','work_date','swath_m')}
        phys_mode=f0['mode'] if self.control_mode=='real_replay' else 'manual' if self.control_mode=='manual' else 'auto'
        self.profile=CAL[self.airframe+'_'+phys_mode]
        self.man_gate=False;self.man_vx=self.man_vy=self.man_vz=self.man_yaw=0.
        self.man_disc_rpm=self.profile['med_disc_rpm'];self.man_auger_rpm=self.profile['med_auger_rpm']
        self.outside=0.;self.skipped=0;self.done_reason=None
''')
section('        # Pick clean starting','        if self.control_mode == \'real_replay\' and self.replay_rows:', '''        self.replay_cursor=0
        self.ghost_start=next((i for i,r in enumerate(self.replay_rows) if r[5]),0)
        if self.control_mode=='real_replay':
            self.replay_cursor=max(0,self.ghost_start-10)
            self.init_m=next((v[9] for v in self.replay_rows[self.replay_cursor:] if v[9] is not None and v[9]>0),init_m)
''')
sub('max(2.5, float(r0[3]))','max(.5,float(r0[3] or 4))')
sub('self.wps[0][1]), 4.2','self.wps[0][1]), float(self.profile["med_radar_h_m"])')
sub('self.dep_cell_m = 1.0','self.dep_cell_m = self.cell_m')
section('        # Auto-refill','        gate_on = False', '''        empty=self.sim.feed.remain_kg<=1e-8
        if self.control_mode=='real_replay':
            return self.replay_tick()

''')
section("        elif self.control_mode == 'real_replay' and self.replay_rows:","        else:\n            # auto_baseline",'')
sub("gate_on = bool(self.man_gate)","gate_on = bool(self.man_gate and not empty)")
sub("h_cmd = 4.5 if", "h_cmd = float(self.profile['med_radar_h_m']) if")
sub("v_nom = 7.0 if", "v_nom = float(self.profile['med_vxy_ms']) if")
sub("disc_cmd = 1000.0 if", "disc_cmd = float(self.profile['med_disc_rpm']) if")
sub('gate_on = bool(seg_on)','gate_on = bool(seg_on and self.wp_i<len(self.wps) and not empty)')
sub('if dist_xy < 1.8:', 'if dist_xy < 1.15:')
sub('if dist_xy < 4.5:\n                    v_mag = min(v_mag, max(2.0, dist_xy * 1.1))','v_mag=min(v_mag,max(0.65,math.sqrt(max(0,dist_xy-.25)*4.6)))')
sub('        st = self.sim.step_control(','''        if empty or self.mission_done:
            self.done_reason='余料用尽' if empty else '航线完成'
            gate_on=False;v_des=np.zeros(3);p_des=cur.copy();disc_cmd=0.
        st = self.sim.step_control(''')
sub("        self.total_discharged += st['discharged_step_kg']",'''        if self.done_reason:
            self.mission_done=self.sim.cloud.n_airborne==0 and st['flow_kg_s']<1e-4
        return self.package(st,gate_on)

    def replay_tick(self):
        # Observed states drive replay directly. Particle deposit is a conditional estimate.
        i=min(self.replay_cursor,len(self.replay_rows)-1); r=self.replay_rows[i]
        draining=self.replay_cursor>=len(self.replay_rows)
        a=self.replay_rows[max(0,i-1)];b=self.replay_rows[min(i+1,len(self.replay_rows)-1)]
        dt=max(.1,b[0]-a[0])
        vel=np.array([(b[1]-a[1])/dt,(b[2]-a[2])/dt,0.])
        if np.linalg.norm(vel)>.3:self.man_yaw=math.atan2(vel[1],vel[0])
        h=r[3] if r[3] and r[3]>.5 else 4.
        pos=np.array([r[1],r[2],h])
        m=0.;cl=self.sim.cloud
        if not draining and r[5]:
            if r[8] is None or r[6] is None or not r[3] or r[3]<=.5 or not 0<=r[8]<=10:
                self.skipped+=1
            else:
                m=.1*r[8]*self.profile['k_flow_scale']
                if m>0:cl.emit_from_uav(m,pos-np.array([0.,0.,.65]),vel,np.eye(3),max(0.,r[6]))
        xy,lm=cl.step(.1,self.sim.wind,pos,vel,np.eye(3),(self.sim.spec['empty_kg']+max(0,r[9] or 0))*9.81,0.)
        self.sim.total_landed_kg+=float(lm.sum())
        err=abs(self.total_discharged+m-self.sim.total_landed_kg-cl.airborne_mass_kg-cl.total_expired_kg)
        if not draining:self.replay_cursor+=1
        self.mission_done=self.replay_cursor>=len(self.replay_rows) and cl.n_airborne==0
        if self.mission_done:self.done_reason='片段结束'
        st=dict(pos=pos,vel=vel,t_s=r[0],landed_xy=xy,landed_m=lm,discharged_step_kg=m,
            euler_deg=[0.,0.,math.degrees(self.man_yaw)],tilt_deg=0.,mass_conservation_err_kg=err,
            disc_rpm=r[6] or 0.,auger_rpm=r[7] or 0.,flow_kg_s=r[8] or 0.,remain_kg=r[9] or 0.,soc_pct=r[10] or 0.,power_kw=0.)
        ans=self.package(st,bool(r[5]))
        ans.update(reference=r,skipped=self.skipped,disc_rpm=r[6],auger_rpm=r[7],flow_kg_s=r[8],remain_kg=r[9],
                   soc_pct=r[10],vxy=r[4],swath_m=r[11],record_mode=self.replay_meta['mode'],draining=draining)
        return ans

    def package(self,st,gate_on):
        self.total_discharged += st['discharged_step_kg']''')
sub('            np.add.at(self.dep_fine','            self.outside+=float(lm[~ok].sum())\n            np.add.at(self.dep_fine')
sub('int(ux_i * 2)','int(ux_i)');sub('int(uy_i * 2)','int(uy_i)')
sub('bund_m = (self.scene_class == 2) | (self.scene_class == 3)','bund_m = self.scene_class == 2\n        road_kg=float(self.dep_fine[self.scene_class==3].sum())')
sub('landed = float(self.dep_fine.sum())','landed = float(self.dep_fine.sum())+self.outside')
sub('out_kg = float(self.dep_fine[out_m].sum())','out_kg = float(self.dep_fine[out_m].sum())+self.outside')
sub('if landed > 0.05 else 100.0','if landed > 0.05 else 0.0')
sub('(bund_kg + out_kg) * 3.4','(bund_kg + road_kg + out_kg) * 3.4')
sub("                'bund_loss_kg':", "                'road_kg':round(road_kg,3), 'outside_kg':round(out_kg,3), 'crop_kg':round(crop_kg,3),\n                'bund_loss_kg':")
sub("        # Sample up",'''        if not (self.xmin<=st['pos'][0]<self.xmax and self.ymin<=st['pos'][1]<self.ymax):
            cls_now=0
        # Sample up''')
sub("if self.replay_rows and self.control_mode != 'real_replay':","if self.control_mode!='real_replay' and self.ghost_start+self.sim.step_count<len(self.replay_rows):")
sub("min(int(self.sim.step_count // 2), len(self.replay_rows) - 1)","self.ghost_start+self.sim.step_count")
sub("np.clip(gr[3], 2.0, 15.0)","np.clip(gr[3] or 4., .5, 30.)")
sub("'done': bool(self.mission_done),","'done': bool(self.mission_done),'reason':self.done_reason,'swath_m':self.swath_m,")
sub("                await ws.send_json(frame)","                await ws.send_json(frame)\n                if frame['done']:session.paused=True")
sub('    except Exception:\n        pass','    except Exception as exc:\n        import traceback;traceback.print_exc()')
sub("    await ws.accept()","""    if ws.headers.get('origin') and ws.headers.get('origin')!='http://'+ws.headers.get('host',''):
        await ws.close(code=1008);return
    await ws.accept()""")
section('                            session.control_mode = m','                    elif act == \'update_params\':','''                            session.control_mode=m
                            session.reset_sim()
                            await ws.send_json({'type':'reset_ok'})
''')
sub("                        session.reset_sim()\n                        await", "                        session.paused=False\n                        session.reset_sim()\n                        await")
sub('                await ws.send_json(frame)\n                if frame', '                await ws.send_json(frame)\n                if frame')
Path('server31.py').write_text(s)
sub('        self.man_h = start_pos[2]',"""        if self.control_mode=='manual':
            # Launch in a broad crop pixel cluster near the middle of the map, looking north.
            iy,ix=np.indices(self.scene_class.shape)
            clearance=distance_transform_edt(np.pad(self.scene_class==1,1))[1:-1,1:-1]*self.cell_m
            quality=clearance-.013*np.hypot(iy-self.ny*.5,ix-self.nx*.5)*self.cell_m
            quality[clearance<=0]=-1e6
            if clearance.max()>0:
                j,i=np.unravel_index(quality.argmax(),quality.shape)
                start_pos=(self.xmin+(i+.5)*self.cell_m,self.ymin+(j+.5)*self.cell_m,start_pos[2])
            self.man_yaw=math.pi/2
        elif self.control_mode!='real_replay' and len(self.wps)>1:
            self.man_yaw=math.atan2(self.wps[1][1]-self.wps[0][1],self.wps[1][0]-self.wps[0][0])
        self.man_h = start_pos[2]""")
sub('self.sim.reset(pos_xyz=start_pos, init_payload_kg=init_m','self.sim.reset(pos_xyz=start_pos, yaw_rad=self.man_yaw,init_payload_kg=init_m')
sub('            p_des = cur + v_des * 0.1\n            p_des[0]', '''            for axis,lo,hi in ((0,self.xmin,self.xmax),(1,self.ymin,self.ymax)):
                v_des[axis]=np.clip(v_des[axis],-max(0.,cur[axis]-lo-2),max(0.,hi-2-cur[axis]))
            p_des = cur + v_des * 0.1
            p_des[0]''')
sub("        self.swath_m = float", "        self.swath_m = float")
sub("                frame = session.step_tick()","                frame = session.step_tick()")
sub("        'n_scenes': len(get_scenes_index()),","        'n_scenes': len(get_scenes_index()),")
sub("step_c = max(1, self.sim.cloud.n_airborne // 180)","step_c = max(1, math.ceil(self.sim.cloud.n_airborne / 120))")
sub("np.round(self.sim.cloud.pos[::step_c], 2).tolist()","np.round(self.sim.cloud.pos[::step_c].astype(np.float64), 2).tolist()")
sub("            'd_bund_m': round(d_bund_now, 1),","            'd_bund_m': round(d_bund_now, 1) if cls_now else None,")
sub("                'cons_err_kg':", "                'airborne_kg':round(self.sim.cloud.airborne_mass_kg,3),'expired_kg':round(self.sim.cloud.total_expired_kg,3),\n                'cons_err_kg':")
sub("            'cloud': cloud_pts,", "            'cloud': cloud_pts,")
sub('        self.mission_done = False','        self.mission_done = False')
sub('    if not (sdir /', '    if not (sdir /')
sub("    html_p = STATIC_DIR", "    html_p = STATIC_DIR")
sub('media_type=\'text/html; charset=utf-8\'','media_type=\'text/html; charset=utf-8\',headers={"Cache-Control":"no-store"}')
sub("    if not str(fp).startswith(str(STATIC_DIR.resolve())) or not fp.exists():","    if fp.parent!=STATIC_DIR.resolve() or not fp.is_file():")
sub("    uvicorn.run(app, host=args.host, port=args.port, log_level='warning')","    uvicorn.run(app, host=args.host, port=args.port, log_level='warning',ws_per_message_deflate=True)")
Path('server31.py').write_text(s)
