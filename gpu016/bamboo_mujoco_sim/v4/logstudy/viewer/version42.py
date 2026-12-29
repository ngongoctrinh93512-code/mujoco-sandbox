from pathlib import Path
import numpy as np, json, csv
B=Path('..')
D=json.loads((B/'viewer.json').read_text())
folds={r['code']:r['fold'] for r in csv.DictReader((B/'v42/split.csv').open())}
for k,d in D.items():
 if k=='ref':continue
 t=np.array([float(r['t_s']) if r['t_s'] else np.nan for r in csv.DictReader((B/f'tracks/{k}.csv').open())])
 with np.load(B/f'v42/runs/{k}/telemetry.npz') as b:
    clk=b['t'];xy=b['uav_pos'];v=b['uav_vel'];d['sim']=round(clk[-1],1)
    for i,y in zip([1,3,5,7,9],[xy[:,2]-xy[0,2],np.linalg.norm(v[:,:2],axis=1),v[:,2],np.linalg.norm(xy[:,:2]-xy[0,:2],axis=1),b['soc']*100]):
        est=np.interp(t,clk,y,left=np.nan,right=np.nan)
        for p,n in zip(d['points'],est):p[i]=round(float(n),2) if np.isfinite(n) else None
src=Path('build.py').read_text().replace("D=json.loads((base/'viewer.json').read_text())","").replace("Path('replay.html')","Path('v42.html')").replace('djson=json.dumps','''for k,z in D.items():
 if k!='ref':z['start']=('留出作业点 · ' if folds[k]=='test' else '校准作业点 · ')+z['start']
djson=json.dumps''').replace("read_text().replace('@@DATA@@',djson)","read_text().replace('@@DATA@@',djson).replace('V4.1','V4.2 探索版')")
exec(src)
