"""Diagnostic only. Return measured instrument windows to local reviewer."""
from pathlib import Path
import csv,json,sys,hashlib
import numpy as np
sys.path.insert(0,'run')
from detector import Detector
def pulse(p):
    a=json.loads(p.read_bytes());assert a['judge85']['accepted']
    x=np.load(p.with_suffix('.npz'))['rows']
    t=np.arange(int(np.ceil((x[0,0]-1e-7)*10)),int(np.floor((x[-1,0]+1e-7)*10))+1)/10
    idx=np.searchsorted(x[:,0],t+1e-7,'right')-1
    st=x[idx];assert min(idx)>=0 and (t-x[idx,0]).max()<.0201
    det=Detector();ev=[]
    for stamp,row in zip(t,st):ev.extend(det.step(round(stamp,4),*row[[2,3,4,7]],max(0.,row[22]/9.81)))
    q,=[e for e in ev if e['kind']=='transport']
    j=np.where(t==q['end'])[0][0]
    assert abs(q['issued']-q['end']-2)<.001
    rows=[]
    for k in range(-50,min(81,len(st)-j)):
        v=st[j+k]
        if not v[24]:break
        rows.append([k,round(v[4]-st[j,4],5),round(np.hypot(v[5],v[6]),5),round(v[7],5),round(max(0.,v[22]/9.81),5)])
    return dict(case=a['case'],arm=a['arm'],sha=hashlib.sha256(p.read_bytes()).hexdigest(),trace=rows)
if __name__=='__main__':
    rows=[]
    for i in [r['case'] for r in json.load(open('../choices.json')) if r['host']==int(sys.argv[1])]:
        for folder,arm in [('control','keep'),('budget','budget'),('early87','rampcap'),('bias87runs','bias')]:
            rows.append(pulse(Path(folder)/(i+'_'+arm+'.json')))
    Path('trace89'+sys.argv[1]+'.json').write_text(json.dumps(rows,allow_nan=False));print(len(rows),min(len(r['trace']) for r in rows))
