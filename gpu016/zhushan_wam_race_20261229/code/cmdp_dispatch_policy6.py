import hashlib
from pathlib import Path
def cruise():
    arm='glide';floor_limit='lead'
    raw=Path('code/cmdp_policy5.py').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="3c1dfa1214035a04709e0678e578ab5f6332bb5322b12112dcf937708a0865e5"
    src=raw.decode()
    if arm!='original':
        # Slope alone gates the descent policy. No site or simulation truth.
        src=src.replace('self.dz>120. and self.dz/d>.15','self.dz/d>.15')
    if arm in ('early','terminal','launch','glide'):
        at='        if loaded and self.dz/d>.32:cap=min(cap,b)'
        assert src.count(at)==1
        src=src.replace(at,at+"""
        if uncertain_drop:
            if downhill>.12 or self.dz/d>.30:
                cap=min(cap,max(3.,2.0/max(.05,downhill,self.dz/d)))
            if lock and rad>cur+5.:cap=min(cap,4.)
            if lock and rad>cur+9.:cap=min(cap,3.)
        """)
    if arm in ('terminal','launch','glide'):
        at='        vmax=clip(cap,last-1.,last+(.4 if loaded else 1.))'
        assert src.count(at)==1
        src=src.replace(at,"""
        if loaded and lock and left<max(40.,6*b):
            cap=min(cap,max(3.,left/8.))
"""+at)
    if arm in ('launch','glide'):
        at='        vmax=clip(cap,last-1.,last+(.4 if loaded else 1.))'
        extra="""
        if uncertain_drop and self.dz/d>.30:
            if trav<60. or rad>43.:cap=min(cap,2.5)
        if uncertain_drop and left<55. and lock and rad>cur:
            cap=min(cap,2.25)
"""
        if arm=='glide':
            extra+="""
        if uncertain_drop and lock and left<80. and rad>cur and vz>-3.5:
            cap=min(cap,2.25)
            if rad>cur+3. and not gap_alert:
                floor=max(-13.,min(floor,dh-1.))
"""
            src=src.replace("clip(u, -9.,8.)","clip(u, -13.,8.)")
        assert src.count(at)==1
        src=src.replace(at,extra+at)
    if floor_limit in ('lift','lead','lag'):
        text=chr(10)+'''        if uncertain_drop and self.dz/d>.30 and left>=45. and lock:
            # Keep radar authority on the downhill side. Retain a minimum
            # reference while the attached load is still close to lift-off.
            if trav<max(60.,6*b) and rad<50.:
                barrier=FLOOR
                floor=min(8.,max(floor,barrier))
            if rad<cur and vz<-1.:floor=min(8.,max(floor,dh+1.))
'''
        minimum={'lift':'38.-cur',
                 'lead':'clip(float(np.max(upper[active,0]))+18.55,34.,40.)-cur',
                 'lag':'clip(34.+max(0.,rad-(z-dem))+max(0.,-vz),34.,40.)-cur'}
        needle="        lo=clip(floor,dh-1.,dh+1.)"
        assert src.count(needle)==1
        src=src.replace(needle,text.replace("FLOOR",minimum[floor_limit])+needle)
    elif floor_limit is not None:
        assert arm=='glide' and floor_limit in (-4.,0.)
        text=chr(10)+'''        if uncertain_drop and self.dz/d>.30 and left>=45. and lock and rad<43.:
            floor=max(floor, LIMIT)
            if rad<cur and vz<-1.:floor=max(floor,dh+1.)
'''
        needle="        lo=clip(floor,dh-1.,dh+1.)"
        assert src.count(needle)==1
        src=src.replace(needle,text.replace("LIMIT",str(floor_limit))+needle)
    at='        vmax=clip(cap,last-1.,last+(.4 if loaded else 1.))'
    # Middle leg only. Retain the nominal and swing/energy checks.
    replacement="""
        if (uncertain_drop and trav>=60. and left>=80. and lock and rad<43. and sw<16.
            and ten<980.665 and upper[0,1]<28. and vz>=-2.5 and not gap_alert):
            cap=min(b,max(cap,min(7.,2.6/max(.05,downhill,self.dz/d))))
"""+at
    assert src.count(at)==1
    src=src.replace(at,replacement)
    ns={}
    exec(compile(src,'<arrival6_'+arm+'>','exec'),ns)
    return ns['Controller']
