"""Isolated single-task candidate. Staging near the visual pad is distinct from release."""
def stage(pad,vz,timer,elapsed,dt=.002):
    stable=elapsed+dt if 0.38<=pad<=.65 and abs(vz)<=.25 and timer>=2. else 0.
    if pad<.38:return stable,'standard'
    if stable>=.30:return stable,'near'
    if timer>=11.:return stable,'halt'
    return stable,'wait'
def confirm(t,kg,slot,start):
    # 10 Hz subsampling of the last controller tension sample. No future or solver reaction.
    n=int((t+1e-7)*10)
    if slot is not None and n<=slot:return slot,start
    if not (0<=kg<32.):return n,None
    return n,(start if slot is not None and n==slot+1 and start is not None else n)
def patch(s):
    a='                allow81=pad_bundle_agl<.38 or self._phase_t>=11.'
    assert s.count(a)==1
    s=s.replace(a,a+"""
                if self.audit81.profile=='guard84':
                    import guard84
                    gate=self.audit81
                    gate.timer,tag=guard84.stage(pad_bundle_agl,uav_vel[2],self._phase_t,gate.timer,dt)
                    if tag=='halt' and self._phase_t<20.:
                        if not gate.changes:gate.changes.append([self._t_s,'continue_descent',pad_bundle_agl,uav_vel[2],self._last_tension_N/9.81])
                        tag='wait'
                    if tag in ('near','halt'):gate.changes.append([self._t_s,tag,pad_bundle_agl,uav_vel[2],self._last_tension_N/9.81])
                    if tag=='halt':
                        self._failure_reason='load_transfer_timeout'
                        truncated=True
                        break
                    allow81=tag in ('near','standard')""")
    a='                self._release_dwell_timer += dt'
    assert s.count(a)==1
    return s.replace(a,a+"""
                if self.audit81.profile=='guard84' and self._is_loaded:
                    import guard84
                    gate=self.audit81
                    gate.slot,gate.low=guard84.confirm(self._t_s,self._last_tension_N/9.81,gate.slot,gate.low)
                    if self._release_dwell_timer>=release_s and (gate.low is None or gate.slot-gate.low<20):
                        gate.changes.append([self._t_s,'blocked',gate.slot,gate.low,self._last_tension_N/9.81])
                        self._failure_reason='load_tension_unconfirmed'
                        truncated=True
                        break""")
if __name__=='__main__':
    from pathlib import Path
    import shutil
    assert stage(.7,0.,11.,0.)[1]=='halt' and stage(.37,-1,2.,0.)[1]=='standard'
    assert stage(.45,.3,5.,.299)[1]=='wait' and stage(.45,.1,5.,.299)[1]=='near'
    slot=start=None
    for n in range(21):slot,start=confirm(n*.1,8.,slot,start)
    assert slot-start==20 and confirm(2.1,32.,slot,start)[1] is None and confirm(2.2,8.,slot,start)[1]==22
    shutil.copyfile(__file__,'run/guard84.py')
    for name in ('bridge81','observe81'):
        f=Path('run')/(name+'.py')
        s=f.read_text()
        if "'guard84'" in s:continue
        assert s.count("'base','pace','unload'")==1
        s=s.replace("'base','pace','unload'","'base','pace','unload','guard84'")
        if name=='observe81':
            s=s.replace('s=trial81.patch(s)','import guard84\n    s=guard84.patch(trial81.patch(s))').replace('self.profile=profile','self.profile=profile\n        self.changes=[];self.slot=None;self.low=None')
        f.write_text(s)
