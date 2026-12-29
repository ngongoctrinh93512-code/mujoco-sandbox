"""Preserve the same 250 s abort as the original. Persist censored telemetry on exception."""
from pathlib import Path
code=Path('run.py').read_text()
assert code.count("raise RuntimeError('simulation timeout')")==1
code=code.replace("raise RuntimeError('simulation timeout')","self_abort(env,frames,out,rid,edge,rise)")
def self_abort(e,frames,out,rid,edge,rise):
    e._sense.dump(out)
    pd.DataFrame(frames).to_csv(out/'sim.csv',index=False,float_format='%.5f')
    (out/'summary.json').write_text(json.dumps(dict(rid=rid,success=False,failure="simulation timeout",edge=edge,rise=rise,violations=e._n_violations,t_s=e._t_s,phase=e._phase),indent=2))
    raise SystemExit('CENSORED at 250s')
exec(code,globals())
