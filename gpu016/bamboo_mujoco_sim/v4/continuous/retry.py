"""Separate step-size sensitivity runs for failures only. Does not replace the primary results."""
from batch import v3,out,pd,json,job
import sys
if __name__=='__main__':
    inputs=pd.read_csv(v3/'validation_jobs.csv').set_index('record_id')
    tasks=pd.read_csv('continuous/tasks.csv').set_index('record_id')
    for rid in tasks.index:
        primary=out/(rid+'.json')
        if not primary.exists(): continue
        if json.loads(primary.read_text())['dynamics_complete']: continue
        if sys.argv[1:] and rid not in sys.argv[1:]: continue
        print(job((dict(record_id=rid,**inputs.loc[rid].to_dict()),int(tasks.loc[rid].platform_laps),'fine_')),flush=True)
