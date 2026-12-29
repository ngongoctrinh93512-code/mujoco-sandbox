"""Materialize every held-out representative plan into gzipped per-frame files on node 16."""
from multiprocessing import Pool
from pathlib import Path
import json,csv
from simulate import export

def render(md):
    key=md['code']
    cfg,summary,rows=json.loads(Path('plans',key+'.json').read_text())
    assert abs(sum(a['kg'] for a in rows)-float(md['target_kg']))<1e-5
    assert len(rows)==int(md['pred_laps']) and rows[-1]['sortie']==int(md['pred_sorties'])
    assert abs(sum(a['wh'] for a in rows)/21.525-float(md['pred_pp']))<1e-5
    assert abs(sum(a['seconds'] for a in rows)-float(md['pred_s']))<1e-5
    out=Path('heldout',key)
    export(cfg,summary,rows,out)
    return key,json.loads((out/'summary.json').read_text())['frames']

if __name__=='__main__':
    with open('daily.csv') as f: tasks=list(csv.DictReader(f))
    assert len(tasks)==1513
    with Pool(20) as pool,open('frames.csv','w') as f:
        print('code,frames',file=f)
        for i,(k,n) in enumerate(pool.imap_unordered(render,tasks)):
            print(k,n,sep=',',file=f,flush=True)
            if i%200==0: print(i+1,flush=True)
    print('Done',len(tasks))
