from pathlib import Path
import hashlib,os,sys,traceback
ROOT=Path(__file__).resolve().parent
src=Path('/tmp/e64v7_5d2a_phy/engine.py')
assert hashlib.sha256(src.read_bytes()).hexdigest()=='1a68404c4f5eb54327a3347cf9e8c74cbd3989c3a8097bb676b626ea82b53c88'
s=src.read_text().split("if __name__")[0].replace(str(src.parent),str(ROOT))
# Additional simulated handling time after the original settle signal.
needle='    exec(fn.replace(needle,replacement),vars(gym),ns)\n    return'
insert="""    cond='if self._settle_calm_timer >= 0.55 or self._phase_t >= 7.0:'
    assert fn.count(cond)==1
    prefix=fn[:fn.index(cond)].split('\\n')[-1]
    lines=[cond,'    if not hasattr(self,"_hold_until"):','        self._hold_until = self._phase_t + self._extra_hold','if self._phase_t >= getattr(self,"_hold_until",float("inf")) and (self._settle_calm_timer >= 0.55 or self._phase_t >= 7.0):']
    fn=fn.replace(cond,('\\n'+prefix).join(lines))
"""
assert s.count(needle)==1
s=s.replace(needle,insert+needle).replace('    assert 15<=k','    env._extra_hold=float(wait.loc[rid,"extra"])\n    assert 15<=k')

before="speed_target=np.clip(raw_speed*np.mean(1./raw_speed)*nominal, 4., caps['loaded'])" 
assert s.count(before)==1
s=s.replace(before,"speed_target=np.clip(raw_speed*factor,4.,caps['loaded'])")
s=s.replace("out=ROOT/version/rid","out=ROOT/tag/rid")
s=s.replace("summary=dict(version=version","summary=dict(tag=tag,factor=factor,version=version")
exec(s,globals())
wait=pd.read_csv(ROOT/'wait.csv').set_index('rid')
assert len(wait)==16 and wait.index.is_unique
ZhushanSlingEnv._step_mujoco=sandbox()['history']
lane=int(sys.argv[1])
tasks=[(tag,factor,rid) for tag,factor in [('prior',1.),('slow',.92),('fast',1.08)] for rid in wait.index]
for tag,factor,rid in tasks[lane::8]:
    print('START',tag,rid,wait.loc[rid,'extra'],flush=True)
    try: replay(rid,'history')
    except Exception: traceback.print_exc()
print('DONE',lane,flush=True)
