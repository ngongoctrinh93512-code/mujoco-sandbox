"""Hard-link only same-layer/native-z18 tiles; original cache remains intact."""
import json,os,sqlite3
from pathlib import Path
from download_core import inspect_bytes,atomic_json
R=Path(__file__).resolve().parent
SOURCE=Path('/data/jl1_nanping_jiangxi_z18_20261022')

def main():
    plan=json.loads((R/'manifest.json').read_text());old=json.loads((SOURCE/'manifest.json').read_text())
    assert plan['zoom']==old['zoom']==18 and plan['layer_id']==old['layer_id']
    rows=[];groups={k:dict(total=v,reused=0) for k,v in plan['per_origin_tiles'].items()}
    for i,((x,y),bit) in enumerate(zip(plan['coords'],plan['origin_bits']),1):
        src=SOURCE/'tiles'/str(x)/f'{y}.tile';dst=R/'tiles'/str(x)/f'{y}.tile'
        if not src.exists():continue
        ok,reason,m=inspect_bytes(src.read_bytes())
        if not ok:continue
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():os.link(src,dst)
        assert dst.stat().st_ino==src.stat().st_ino
        rows.append((x,y,'valid',m['bytes'],dst.stat().st_mtime_ns,m['sha256'],''))
        for name,b in [('nanping',1),('jiangxi',2)]:
            if bit&b:groups[name]['reused']+=1
        if len(rows)%5000==0:print('REUSE',len(rows),flush=True)
    db=sqlite3.connect(R/'cache.sqlite');db.execute('CREATE TABLE IF NOT EXISTS tiles(x INTEGER,y INTEGER,status TEXT,bytes INTEGER,mtime_ns INTEGER,sha256 TEXT,error TEXT,PRIMARY KEY(x,y))')
    db.executemany('INSERT OR IGNORE INTO tiles VALUES(?,?,?,?,?,?,?)',rows);db.commit();db.close()
    for g in groups.values():g['missing']=g['total']-g['reused']
    summary=dict(source=str(SOURCE),total=plan['tile_count'],reused=len(rows),missing=plan['tile_count']-len(rows),groups=groups,coords_sha256=plan['coords_sha256'])
    atomic_json(R/'reuse_summary.json',summary);print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
