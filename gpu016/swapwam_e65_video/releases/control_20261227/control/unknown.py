"""Post hoc diagnostic. Treat a missing measurement as an unavailable field.
Retain route-specific climbing and rate bounds on the previously observed trajectory.
"""
from pathlib import Path
import change
old=change.revise
def updated(fn,local):
    assert local
    x=old(fn,local)
    def replace(a,b):
        nonlocal x
        assert x.count(a)==1,a
        x=x.replace(a,b)
    replace('else 0.)\n        damping_weight = 1.0','else None)\n        damping_weight = 1.0')
    for label in ['in','out']:
        replace('if observed_range < h_'+label,'if known and observed_range < h_'+label)
    # Low-range branch requires a measured value. Unknown uses a saved profile, not a fictitious zero.
    replace('if z_gap > 6.0 and observed_range < 18.0:', 'if known and z_gap > 6.0 and observed_range < 18.0:')
    replace('and observed_range >= max(h_out,18.) and z_gap > 1.2:', 'and known and observed_range >= max(h_out,18.) and z_gap > 1.2:')
    replace('if rem_eff > 14. and h_lead > h_now + 1.:', '''if not known and self.dh_m/self.d_m > 0.2:
                # No vertical margin is inferred. Follow previous trajectory with its climb-rate cap.
                v_xy_cb = min(v_cruise, self._e64_vlight_mean, v_up*self.d_m/self.dh_m)*spd_scale
            if rem_eff > 14. and h_lead > h_now + 1.:''')
    replace('and observed_range >= self.asymmetric_climb_cap_m:', 'and observed_range is not None and observed_range >= self.asymmetric_climb_cap_m:')
    replace('self._terrain_guard = z_target','self._terrain_guard = z_target if known else np.nan')
    return x
change.revise=updated
code=Path('run.py').read_text()
code=code.replace("tag=sys.argv[1];factor=1.","tag='local_missing';factor=1.").replace("assert tag in ['local','local_ridge','full','full_ridge']","assert tag=='local_missing'").replace("trace=rid in anchors","trace=False").replace("ROOT/('local.py.txt' if local else 'full.py.txt')","ROOT/'missing.py.txt'")
exec(code,globals())
