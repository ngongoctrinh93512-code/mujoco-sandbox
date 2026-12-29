from pathlib import Path
import sys,shutil,subprocess,hashlib,csv,os
from concurrent.futures import ThreadPoolExecutor
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
r=Path(__file__).resolve().parent
d=Path(sys.argv[1]).resolve()
host=sys.argv[2];assert host in ('14','16')
subprocess.run([sys.executable,'-Bu',str(r/'build78.py'),str(d)],check=True)
assert hashlib.sha256((d/'run.sha').read_bytes()).hexdigest()=='e9f64dc8ab4e504b633b5f35e4f61c84bcb21c43ea6a8215a083b6f4d378f584'
(d/'history').symlink_to(r/'history')
for n in ['feedback78.py','bounded78.py','limit.md']:shutil.copyfile(r/n,d/n)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
(d/'bound.sha').write_text(''.join(sha(d/n)+'  '+n+'\n' for n in ('feedback78.py','bounded78.py','limit.md')))
print(sha(d/'bound.sha'),flush=True)
jobs=[]
for row in csv.DictReader((r/'cohort.csv').open()):
    if row['host']==host:
        assert sha(d/'history'/(row['case']+'.json'))==row['source']
        jobs.append([row['case'],row['kg']])
jobs.sort(key=lambda x:x[0]!="R4469690586")
def run(job):subprocess.run([sys.executable,'-Bu','bounded78.py',*job],cwd=d,check=True)
with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as pool:list(pool.map(run,jobs))
files=sorted((d/'out').glob('*_bounded.json'))
assert len(jobs)==len(files) and jobs
(d/('bound'+host+'.sha')).write_text(''.join(sha(f)+'  out/'+f.name+'\n' for f in files))
print('complete',len(files),flush=True)
