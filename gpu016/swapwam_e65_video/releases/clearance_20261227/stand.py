from pathlib import Path
import shutil
b=Path('../e69_5d2a/both' if str(Path.cwd()).startswith('/tmp/') else '../E69/both')
d=Path('stand');d.mkdir(exist_ok=True)
assert not (d/'pilot').exists()
for f in 'change.py limited.py objective.py touch_fix.py missing.py.txt dock.py topology.py inputs.sha homes.json rig.py test_fix.py fix_env.py'.split():shutil.copyfile(b/f,d/f)
for f in ['static','scenario','cases']:
    if not (d/f).exists():(d/f).symlink_to((b/f).resolve())
p=d/'rig.py';s=p.read_text()
s=s[:s.index("        put('                if self._hook_dwell")] + '''        anchor='        elif active_phase == "DESCEND_HOOK_B":'
        put(anchor, SUPPORT+anchor)
''' +s[s.index("        put('m_eff_kg"):]
s=s.replace('    scope={}',"""    needle='self._model = mujoco.MjModel.from_xml_path(tmp_xml)'
    assert src.count(needle)==1
    src=src.replace(needle,'_add(tmp_xml,self.scene_meta)\\n        '+needle)
    scope={}""").replace("exec(compile(src,'e69_builder','exec'),vars(engine),scope)","exec(compile(src,'e70_builder','exec'),dict(vars(engine),_add=add),scope)")
s+="""
import os,xml.etree.ElementTree as ET
HEIGHT=float(os.environ['STAND'])
assert HEIGHT in (0.,1.9)
def add(path,meta):
    if not HEIGHT:return
    tree=ET.parse(path);world=tree.getroot().find('worldbody')
    x,y,z=meta['pad_B']
    ET.SubElement(world,'geom',name='receiver',type='box',contype='1',conaffinity='4',pos=f'{x} {y-1.6} {z+HEIGHT-.10}',size='1.2 .92 .1',friction='0.7 .02 .01')
    tree.write(path)
SUPPORT='''        elif active_phase in ("DESCEND_HOOK_B","LAND_A") and self.return_mass:
            assert self.near and not self._is_loaded
            if self.transfer is None:
                self.transfer={"start":self._t_s,"first":None,"stable":0,"lower":False,"phase":active_phase}
            tr=self.transfer
            target_pos=self._pad_B_pos.copy()+np.array([0.,-1.6,self.rack_z])
            err=float(np.linalg.norm(hook_tip_pos[:2]-target_pos[:2]))
            rate=float(np.linalg.norm(hook_tip_vel))
            if err<.8 and rate<.9 and np.linalg.norm(uav_vel)<.55:
                tr["lower"]=True
            target_pos[2]+=float(self._config.sling_length_m)+(.12 if tr["lower"] else 1.65)
            self._cur_target_pos=target_pos
            self._ref_pos,self._ref_vel,self._ref_acc=_advance_pos_vel(
                self._ref_pos,self._ref_vel,target_pos,2.,1.25,1.5,-.8 if tr["lower"] else -1.7,1.5,2.4,dt)
            gid=self._model.geom("sling_hook_geom").id
            touched=any(c.efc_address>=0 and c.dist<=.001 and gid in c.geom and self.receiver in c.geom for c in self._data.contact)
            if touched and tr["first"] is None:tr["first"]=[self._t_s,err,rate,*uav_vel,float(uav_pos[2]-self._pad_B_pos[2])]
            tr["stable"]=tr["stable"]+1 if touched and err<1. and rate<=.5 and tr["lower"] else 0
            if tr["stable"]>=100:
                self.mass_change(self,False,"support",mujoco)
                self.mass_log[-1].update(tr)
                self.transfer=None
                self._phase_t=0.;self._hover_trim_xy[:]=0.
                self._antiswing.reset()
            elif self._t_s-tr["start"]>32.:
                self._failure_reason="receiver_timeout"
                truncated=True
                break
'''
"""
s=s.replace('        if self.return_mass and active_phase=="CRUISE_TO_B":','''        if self.rack_z and self._data.ncon:
            for ct in self._data.contact:
                if ct.efc_address>=0 and ct.dist<=.001 and self.receiver in ct.geom:
                    other=ct.geom[0] if ct.geom[1]==self.receiver else ct.geom[1]
                    if other!=self._model.geom("sling_hook_geom").id:
                        self._failure_reason="receiver_collision"
                        terminated=True
                        break
                    if not self.return_mass:self.empty_contact+=dt
            if terminated:break
        if self.return_mass and active_phase=="CRUISE_TO_B":''')
p.write_text(s)
p=d/'fix_env.py';p.write_text(p.read_text().replace('        e.approaches=[];',"""        e.rack_z=rig.HEIGHT;e.transfer=None;e.empty_contact=0.
        e.receiver=e._model.geom('receiver').id if rig.HEIGHT else e._floor
        e.approaches=[];"""))
p=d/'test_fix.py';p.write_text(p.read_text().replace('result=dict(mass_log','result=dict(rack=e.e.rack_z,transfer=e.e.transfer,empty_contact=e.e.empty_contact,mass_log'))

