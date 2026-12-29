import numpy as np
from camera79 import Camera,Sight
def patch(s):
    def sub(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    sub('end_B_xy = bundle_pos[:2].copy() if rem_path_m < 6.0 and not self.returning else self._poly_to_B.end_xy','end_B_xy = self._poly_to_B.end_xy')
    for name in 'BA':
        a='            carrot_xy, dir_xy, rem_path_m, spd_scale = self._poly_to_'+name+'.query('
        sub(a,f'            self.obs79.sample(self,"{name}",uav_pos)\n'+a)
    mark='        elif active_phase == "SETTLE_RELEASE_A":'
    sub(mark,mark+'\n            if self._settle_substage=="WAIT_SETTLE":self.obs79.sample(self,"A",uav_pos)')
    a=s.index('        elif active_phase == "DESCEND_HOOK_B":')
    b=s.index('        elif active_phase == "LIFT_OFF_B":',a)
    lines=s[a:b].splitlines(True)
    for i,l in enumerate(lines):
        if l.strip().startswith(('log.append','rec[7]','self.approaches.append')):continue
        lines[i]=l.replace('bundle_attach_pos','estimate_attach').replace('float(bundle_pos[2])','(float(self._pad_B_pos[2])+.39657)')
    # Time and bias use estimated error. Only the final latch predicate can see real coincidence.
    lines.insert(1,'            estimate_attach=self._pad_B_pos+np.array([0.,0.,.65657])\n')
    s=s[:a]+''.join(lines)+s[b:]
    sub('tip_horiz<.30 and tip_dz<.50','np.linalg.norm(hook_tip_pos[:2]-bundle_attach_pos[:2])<.30 and abs(hook_tip_pos[2]-bundle_attach_pos[2])<.50')
    sub('rec[6]=float(np.linalg.norm(raw_hook_err_xy))','rec[6]=float(np.linalg.norm(bundle_attach_pos[:2]-hook_tip_pos[:2]))')
    sub('        if active_phase=="CLIMB_CRUISE_TO_A" and self._is_loaded:', '''            if ar[4]>0 or ar[1]>0:
                self._failure_reason="approach_clearance"
                terminated=True
                break
        if active_phase=="CLIMB_CRUISE_TO_A" and self._is_loaded:''')
    mark='        elif active_phase == "DESCEND_HOOK_B":'
    sub(mark,mark+'\n            if self.obs79.sights["B"].lock is None:\n                self._failure_reason="unconfirmed_B"\n                truncated=True\n                break')
    sub('                    self._settle_substage = "DESCEND_RELEASE"', '                    if self.obs79.sights["A"].lock is None:\n                        self._failure_reason="unconfirmed_A"\n                        truncated=True\n                        break\n                    self._settle_substage = "DESCEND_RELEASE"')
    return s
class Optics:
    def __init__(self,e,world,arm,engine):
        self.cam=Camera();self.world=world;self.arm=arm;self.engine=engine
        self.sights={n:Sight() for n in 'AB'}
        e._judgeA=world['A'].copy()
        m=e._model;q=e._bundle_qpos_adr;j=e._ground_rest_weld_id
        assert j>=0 and m.eq_obj1id[j]==e._bundle_body_id and m.eq_obj2id[j]==0 and e._data.eq_active[j]
        delta=world['B']+[0.,0.,.35]-e._data.qpos[q:q+3]
        e._data.qpos[q:q+3]+=delta
        m.eq_data[j,3:6]-=delta
        engine.mujoco.mj_forward(m,e._data)
        self.init=e._data.qpos[q:q+3]-world['B']
        assert np.linalg.norm(self.init-[0,0,.35])<.00001 and np.linalg.norm(e._data.qpos[q:q+3]+m.eq_data[j,3:6])<.0001 and abs(e._ground_z(*world['B'][:2])-world['B'][2])<.0001 and abs(e.d_m-e._pad_B_pos[0])<.001,self.init
    def sample(self,e,name,pos):
        if self.arm=='prior':return
        sight=self.sights[name]
        if sight.lock is not None or e._t_s<sight.next:return
        p=getattr(e,'_pad_'+name+'_pos')
        if np.linalg.norm(pos[:2]-p[:2])>18.:return
        self.cam.key=name
        rgb=self.cam.sense(e,pos,self.world,'AB' if self.arm=='tags' else '')
        sight.observe(e._t_s,pos,rgb,name)
        if sight.lock is not None:
            setattr(e,'_pad_'+name+'_pos',sight.lock.copy())
            setattr(e,'_poly_to_'+name,self.engine._PolylineTracker([],e._ref_pos[:2],sight.lock[:2]))
