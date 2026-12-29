"""Post-hoc contact-integrator diagnostic, no replacement of the primary runs.
Only the implicit solver mode changes on the two slack-rope integration substeps.
"""
import sys
from batch import v3,out,pd,json,job
import mujoco
saved_step=mujoco.mj_step
def contact_step(model,data,*args,**kw):
    if kw.get('nstep')!=2:
        return saved_step(model,data,*args,**kw)
    prev=model.opt.integrator
    try:
        model.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICIT
        return saved_step(model,data,*args,**kw)
    finally:
        model.opt.integrator=prev
if __name__=='__main__':
    inputs=pd.read_csv(v3/'validation_jobs.csv').set_index('record_id')
    tasks=pd.read_csv('continuous/tasks.csv').set_index('record_id')
    mujoco.mj_step=contact_step
    try:
        for rid in sys.argv[1:]:
            print(job((dict(record_id=rid,**inputs.loc[rid].to_dict()),int(tasks.loc[rid].platform_laps),'implicit_')),flush=True)
    finally:
        mujoco.mj_step=saved_step
