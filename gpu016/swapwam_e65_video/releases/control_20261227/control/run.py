import os,sys,hashlib,traceback
from pathlib import Path
from change import Readings,change_world,revise
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(ROOT/'replay10.py')=='cc5321835e06b8e73a58128b7e5e0faba7ab12611fd48ba8119f8b5b50c61416'
source=(ROOT/'replay10.py').read_text().split('exec(s,globals())')[0]
source=source.replace("Path('/tmp/e64v7_5d2a_phy/engine.py')","ROOT/'engine7.py'").replace("replace(str(src.parent),str(ROOT))","replace('/tmp/e64v7_5d2a_phy',str(ROOT))")
exec(source,globals())
def patch(old,new):
    global s
    assert s.count(old)==1,old
    s=s.replace(old,new)
patch('    exec(fn.replace(needle,replacement),vars(gym),ns)\n    return',"""    updated=revise(fn.replace(needle,replacement),local)
    if '--check' in sys.argv:(ROOT/('local.py.txt' if local else 'full.py.txt')).write_text(updated)
    exec(compile(updated,'process_local_step','exec'),vars(gym),ns)
    return""")
patch('    k=ref[',"""    edge,rise=change_world(out,geo,d) if ridge else (-1.,0.)
    k=ref[""")
patch('    env._extra_hold=',"""    env._sense=Readings(tag,trace,d)
    assert env.asymmetric_climb_cap_m is None
    env._extra_hold=""")
patch('frames.append(dict(t_s=',"""if f['t_s']>250: raise RuntimeError('simulation timeout')
        frames.append(dict(range_m=env._sense.range,range_valid=env._sense.z is not None,t_s=""")
patch('        result=env.run_episode(V5BaselinePolicy(),',"""        class FixedPilot(V5BaselinePolicy):
            def step_control(self,obs):return None
        result=env.run_episode(FixedPilot(),""")
patch('        summary=dict(tag=',"""        env._sense.dump(out)
        summary=dict(visible=env._sense.ok,missing=env._sense.missing,edge=edge,rise=rise,violations=env._n_violations,tag=""")
exec(s,globals())
assert sha(gym.__file__)=='08e4d4312af138967d5e1d73ea65b45ccb9a57afd7ef112c3d5073c95b088bcd'
wait=pd.read_csv(ROOT/'wait.csv').set_index('rid')
assert len(wait)==16 and wait.index.is_unique
anchors=[wait.index[0],wait.index[8]]
if '--check' in sys.argv:
    local=True; sandbox()
    sys.exit(0)
tag=sys.argv[1];factor=1.
local=tag.startswith("local")
ridge=tag.endswith("_ridge")
trace=False
assert tag in ['local','local_ridge','full','full_ridge']
ZhushanSlingEnv._step_mujoco=sandbox()['history']
for rid in sys.argv[2:]:
    trace=rid in anchors
    assert not (ROOT/tag/rid).exists()
    print('START',tag,rid,flush=True)
    replay(rid,'history')
    print('DONE',tag,rid,flush=True)
