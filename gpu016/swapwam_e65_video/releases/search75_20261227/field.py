"""Environment-only changes. Relocate the next free load before the new outbound leg."""
import numpy as np,struct
from look import Look
def pads(folder,meta):
    path=folder/'z_grid.npy';z=np.load(path);saved=z.copy()
    y,x=np.indices(z.shape);x=x+meta['x_min'];y=y+meta['y_min']
    for u,v in [(411.1754,-17.0836),(411.1754,17.0836)]:
        i=int(u-meta['x_min']);j=int(v-meta['y_min'])
        a=u-meta['x_min']-i;b=v-meta['y_min']-j
        h=(1-b)*((1-a)*saved[j,i]+a*saved[j,i+1])+b*((1-a)*saved[j+1,i]+a*saved[j+1,i+1])
        w=np.clip((5.-np.hypot(x-u,y-v))/2.,0.,1.)
        z[:]=(1-w)*z+w*h
    assert np.min(z)>=0 and np.max(z)<=meta['z_span']
    np.save(path,z)
    (folder/'hfield.bin').write_bytes(struct.pack('<ii',*z.shape)+(z/meta['z_span']).astype('<f4').tobytes())
def install(e,where,rule,mj):
    assert where in ('old','right','left') and rule in ('known','minus','plus','static','dark','route')
    assert e._lap_idx==2 and not e._is_loaded
    e.survey=None;e.scene75=dict(where=where,rule=rule,old=e._pad_B_pos.tolist())
    if where=='old' and rule=='route':return
    p=e._pad_B_pos.copy();m=e._model
    if where!='old':
        p[:2]=[411.1754,-17.0836 if where=='right' else 17.0836]
        p[2]=e._ground_z(*p[:2])
        i=e._ground_rest_weld_id;b=e._bundle_body_id;j=e._bundle_qpos_adr
        assert i>=0 and m.eq_obj1id[i]==b and m.eq_obj2id[i]==0
        before=e._data.qpos.copy()
        delta=p-e._pad_B_pos
        e._data.qpos[j:j+3]+=delta
        m.eq_data[i,3:6]-=delta
        mj.mj_forward(m,e._data)
        assert np.array_equal(e._data.qpos[:j],before[:j])
        assert np.linalg.norm(e._data.xpos[b,:2]-p[:2])<.001
    e.new75=p.copy();e.scene75['placed']=p.tolist()
    if rule=='known':
        e._pad_B_pos=p.copy()
    else:
        if rule!='dark':
            mask=(m.geom_bodyid==e._bundle_body_id)&(m.geom_group==0)
            m.geom_matid[mask]=-1;m.geom_rgba[mask]=[1.,0.,1.,1.]
        e.survey=Look(e._pad_B_pos,1 if rule=='plus' else -1)
        if rule=='static':e.survey.plan=e.survey.plan[:1]
def patch(s):
    def edit(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    edit('            self._stage_next_bundle()', '''            self._stage_next_bundle()
            if self._lap_idx==2:
                self.stage75()''')
    edit('            end_B_xy = bundle_pos[:2].copy() if rem_path_m < 6.0 and not self.returning else self._poly_to_B.end_xy','''            survey=self.survey
            looking=survey is not None and not survey.lock
            end_B_xy = bundle_pos[:2].copy() if rem_path_m < 6.0 and not self.returning and not looking else self._poly_to_B.end_xy''')
    at=s.index('            target_pos = np.array([carrot_xy[0]',s.index('        elif active_phase == "CRUISE_TO_B":'))
    until=s.index('            self._cur_target_pos = target_pos',at)
    s=s[:until]+'''            if looking and (rem_path_m<12. or survey.log):
                if self._t_s+1e-8>=survey.next:
                    frame=self.render_dual_fpv(128,128)["nadir_belly"]
                    survey.sense(self._t_s,uav_pos,uav_vel,frame)
                    if survey.expired:
                        self._failure_reason='visual_timeout'
                        terminated=True
                        break
                    if survey.lock:
                        self.scene75['confirm']=[self._t_s,float(np.linalg.norm(bundle_pos[:2]-uav_pos[:2])),float(np.linalg.norm(bundle_pos[:2]-survey.target[:2]))]
                        if self.scene75['confirm'][1]>2.5:
                            self._failure_reason='wrong_lock'
                            terminated=True
                            break
                        self._pad_B_pos=self.new75.copy()
                        self._poly_to_B=_PolylineTracker([],self._ref_pos[:2],self._pad_B_pos[:2])
                target_pos=survey.target.copy()
                v_xy_cb=6.
                rem_eff=float(np.linalg.norm(target_pos[:2]-self._ref_pos[:2]))
'''+s[until:]
    edit('if rem_eff < 0.35 and uav_rem < 3.0 and uav_hspd < 1.5:', 'if not looking and rem_eff < 0.35 and uav_rem < 3.0 and uav_hspd < 1.5:')
    return s
