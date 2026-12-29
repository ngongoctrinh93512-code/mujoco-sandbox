from pathlib import Path
import sys,shutil,subprocess,hashlib,csv,os
from concurrent.futures import ThreadPoolExecutor
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
r=Path(__file__).resolve().parent
d=Path(sys.argv[1]).resolve()
host=sys.argv[2];assert host in ('14','16','pilot')
subprocess.run([sys.executable,'-Bu',str(r/'build78.py'),str(d)],check=True)
assert hashlib.sha256((d/'run.sha').read_bytes()).hexdigest()=='e9f64dc8ab4e504b633b5f35e4f61c84bcb21c43ea6a8215a083b6f4d378f584'
(d/'history').symlink_to(r/'history')
for n in ['feedback78.py','extra78.py','extension.md']:shutil.copyfile(r/n,d/n)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
(d/'delta.sha').write_text(''.join(sha(d/n)+'  '+n+'\n' for n in ('feedback78.py','extra78.py','extension.md')))
print(sha(d/'delta.sha'),flush=True)
jobs=[]
for row in csv.DictReader((r/'cohort.csv').open()):
    if (host=='pilot' and row['group']=='pilot') or (row['host']==host and row['group']=='cohort'):
        assert sha(d/'history'/(row['case']+'.json'))==row['source']
        jobs.append([row['case'],row['kg']])
def run(job):subprocess.run([sys.executable,'-Bu','extra78.py',*job],cwd=d,check=True)
with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as pool:list(pool.map(run,jobs))
files=sorted((d/'out').glob('*_feedback.json'))
assert len(jobs)==len(files) and jobs
(d/('extra'+host+'.sha')).write_text(''.join(sha(f)+'  out/'+f.name+'\n' for f in files))
print('complete',len(files),flush=True)
