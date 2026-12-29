from pathlib import Path
import os,sys,subprocess,json,hashlib,csv
from concurrent.futures import ThreadPoolExecutor
def go(i):
    f=Path('clips94')/(i+'.json')
    if not f.exists():subprocess.run([sys.executable,'-Bu','view94/run94.py',i],check=True)
    data=json.loads(f.read_bytes())
    ref=Path('combined91runs')/(i+'_joint.json')
    assert data['source']==hashlib.sha256(ref.read_bytes()).hexdigest()
    if not data['metrics']['finished']:
        assert not data['times'] and data['metrics']['failure']=='unconfirmed_B'
        return i,0
    assert len(data['times'])==len(data['hashes'])>100 and len(data['events'])==2
    return i,len(data['times'])
if __name__=='__main__':
    cases=sorted(p.stem.split('_')[0] for p in Path('combined91runs').glob('*_joint.json'))
    assert len(cases)==24
    with ThreadPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:
        outputs=list(pool.map(go,cases))
    print('verified',len(outputs),sum(n>0 for i,n in outputs),sum(n for i,n in outputs),flush=True)
