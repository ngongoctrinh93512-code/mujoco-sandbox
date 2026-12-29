import run79,numpy as np
worst=0.
for r in run79.jobs:
    env=run79.Shift79(r,'prior')
    try:
        o,_=env.reset(seed=42)
        e=env.e
        assert not e._next_bundle_needed and o['instruments'][7]==0
        assert abs(e._ground_z(*env.world79['A'][:2])-env.world79['A'][2])<.0001
        worst=max(worst,float(np.linalg.norm(env.optic.init-[0.,0.,.35])))
    finally:env.close()
print('48 starts checked, max center error',worst,flush=True)
