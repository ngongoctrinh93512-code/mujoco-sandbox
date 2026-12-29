import json,os,sys,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
host=int(sys.argv[1]);root=Path(__file__).resolve().parent
models=json.load(open(root/'chrono/weights.json'))['models']
Path('model84.json').write_text(json.dumps(models['video']))
src=Path('run/drive83.py').read_text().replace('from bridge81 import Visual81','from env84 import Visual84').replace("Visual81(i,'base')","Visual84(i)")
assert 'Visual81' not in src
Path('run/test84.py').write_text(src)
items=[v['case'] for v in json.load(open(root/'chrono/choices.json')) if v['host']==host]
def go(i):
    return subprocess.call([sys.executable,'-Bu','run/test84.py',i,'video','model84.json','proof'])
with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as p:res=list(p.map(go,items))
assert len(items)==9 and not any(res)
print('finished',len(items))
