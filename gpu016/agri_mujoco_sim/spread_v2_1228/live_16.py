"""Local interactive simulation. The browser submits controls, never aircraft state."""
from pathlib import Path
import math,sys,os
import numpy as np
import mujoco
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json,time,threading
from urllib.parse import urlparse
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from response import SpreadV2
from core.uav_mjcf_builder import update_payload_mass_in_mj
from core.se3_controller import quat_wxyz_to_rotmat
from core.wind_downwash import WindConfig
from fertilizer.ballistic_kernel import GranuleConfig

class Session:
    def __init__(self,s):
        self.env=e=SpreadV2(backend='mujoco',init_payload_kg=71.,grid_cell_m=1.,
            wind_cfg=WindConfig(wind_speed_ms=1.5,gust_amp_ms=0.,wind_dir_deg=0),
            granule_cfg=GranuleConfig(parcels_per_step=180))
        self.lane=32./max(4,min(7,int(s['n'])))
        self.k=0;self.yaw=0.
        e.reset(seed=719)
        self.pos=np.array([-16.+self.lane/2,-34.,float(np.clip(s['h'],2,6))])
        e.mj_data.qpos[:3]=self.pos
        mujoco.mj_forward(e.mj_model,e.mj_data)
        self.total_landed=0.
    def step(self,c):
        e=self.env; m,d=e.mj_model,e.mj_data
        vx,vy,h,rate,rpm,ax,ay=np.clip(np.array(c,float),[-12,-12,2,60,400,-4,-4],[12,12,6,130,1300,4,4])
        sp=np.linalg.norm(d.qvel[:2])
        cmd=20/666.66667*self.lane*sp*rate/100 if self.on else 0
        r=e.feed.step(.1,cmd,rpm)
        dm=r['discharged_kg']
        mass=update_payload_mass_in_mj(m,d,e._payload_body_id,r['remain_kg'])
        mt=mass+e.airframe_spec['empty_kg']+.8
        vel=np.array([vx,vy,0.])
        acc=np.array([ax,ay,0.])
        target=d.qpos[:3].copy()
        target[2]=h
        for i in range(50):
            p=d.qpos[:3];v=d.qvel[:3]
            f,tau=e.controller.compute_control(p,d.qpos[3:7],v,d.qvel[3:6],target+vel*(.002*i),vel,
                 acc_des=acc,yaw_des=self.yaw,m_total_kg=mt)
            d.ctrl[0]=f;d.ctrl[1:4]=tau;d.ctrl[4]=r['disc_rpm']*math.pi/30.
            d.xfrc_applied[e._uav_body_id,:3]=e.wind.apply_uav_aero_drag(p,v)
            mujoco.mj_step(m,d)
        R=quat_wxyz_to_rotmat(d.qpos[3:7])
        pos=d.qpos[:3].copy();v=d.qvel[:3].copy(); real_rpm=max(0.,d.qvel[6]*30./math.pi)
        if dm>1e-9:
            e.cloud.emit_from_uav(dm,d.site_xpos[e._emitter_site_id],v,R,real_rpm)
        xy,mass=e.cloud.step(.1,e.wind,pos,v,R,f,0.)
        self.total_landed+=mass.sum()
        err=abs(71.-r['remain_kg']-e.cloud.airborne_mass_kg-self.total_landed-e.cloud.total_expired_kg)
        if err>1e-6 or not np.isfinite(pos).all():raise ValueError('invalid dynamics')
        e.battery.step(.1,f,np.linalg.norm(v[:2]),v[2],is_active=dm>0,m_total_kg=mt)
        self.k+=1
        return dict(pos=pos.tolist(),v=v.tolist(),flow=r['flow_kg_s'],auger=r['auger_rpm'],remain=r['remain_kg'],
             rpm=real_rpm,energy=e.battery.energy_wh,thrust=f,tilt=math.degrees(math.acos(np.clip(R[2,2],-1,1))),
             airborne=e.cloud.n_airborne,cloud=e.cloud.pos[::6].round(2).tolist(),err=err,
             landed=np.c_[xy.round(4),mass].tolist(),t=d.time)
sessions={}
lock=threading.Lock()
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def send(self,body,mime='application/json',code=200):
        self.send_response(code);self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)))
        self.end_headers();self.wfile.write(body)
    def do_GET(self):
        if self.path=='/': self.send((ROOT/'田埂飞手_实飞版.html').read_bytes(),'text/html; charset=utf-8')
        elif self.path=='/health':self.send(json.dumps(dict(engine='mujoco',version=mujoco.__version__)).encode())
        else:self.send(b'{}',code=404)
    def do_POST(self):
        host='127.0.0.1:'+str(self.server.server_port)
        if self.path!='/step' or self.headers.get('Host')!=host or self.headers.get('Origin')!='http://'+host:
            return self.send(b'{}',code=403)
        try:
            n=int(self.headers['Content-Length']);assert 0<n<=2048
            q=json.loads(self.rfile.read(n));sid=q['id']; now=time.monotonic()
            assert isinstance(sid,str) and len(sid)<60 and np.isfinite(q['c']).all()
            with lock:
                for key in list(sessions):
                    if now-sessions[key][1]>1800:del sessions[key]
                if q['tick']==1:
                    if len(sessions)>=10:del sessions[next(iter(sessions))]
                    sessions[sid]=(Session(q),now)
                sim=sessions[sid][0]
                if q['tick']!=sim.k+1: raise ValueError('clock mismatch')
                sim.on=bool(q['on']);sim.yaw=float(q['yaw']);assert math.isfinite(sim.yaw)
                ans=sim.step(q['c'])
                sessions[sid]=(sim,now)
            self.send(json.dumps(ans,allow_nan=False,separators=(',',':')).encode())
        except Exception as exc:
            print(type(exc).__name__,str(exc),flush=True)
            self.send(b'{}',code=400)
if __name__=='__main__':
    port=int(os.environ.get('PORT','8876'))
    httpd=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    print(f'MuJoCo {mujoco.__version__}  http://127.0.0.1:{port}/',flush=True)
    httpd.serve_forever()
