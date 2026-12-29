"""Build and run the frozen case allocation on CPU only. No job restoration or overwrite."""
import csv,sys,os,subprocess,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
N_WORKERS=int(os.environ.get('N_WORKERS','10'))
host=sys.argv[1]
assert host in ('14','16') and N_WORKERS>=1
root=Path(__file__).resolve().parent
cohort=list(csv.DictReader((root/'cohort.csv').open()))
out=Path(sys.argv[2]).resolve()
subprocess.run([sys.executable,'-Bu',str(root/'build78.py'),str(out)],check=True)
assert hashlib.sha256((out/'run.sha').read_bytes()).hexdigest()=='e9f64dc8ab4e504b633b5f35e4f61c84bcb21c43ea6a8215a083b6f4d378f584'
(out/'history').symlink_to(root/'history')
cases=[]
for row in cohort:
    if row['host']!=host or row['group']!='cohort':continue
    k=row['case']
    assert hashlib.sha256((out/'history'/(k+'.json')).read_bytes()).hexdigest()==row['source']
    for arm in ('base','raw','sync','speed'):cases.append([k,arm,row['kg']])
print('cases',len(cases),'workers',N_WORKERS,flush=True)
def execute(job):
    r=subprocess.run([sys.executable,'-Bu','run78.py',*job],cwd=out)
    return r.returncode
with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:codes=list(pool.map(execute,cases))
assert not any(codes),codes
files=sorted((out/'out').glob('*.json'))
assert len(files)==len(cases)
(out/('reports'+host+'.sha')).write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  out/'+f.name+'\n' for f in files))
print('completed',len(files),flush=True)
