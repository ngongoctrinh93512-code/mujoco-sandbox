import json,numpy as np,pandas as pd,sys
sys.path.insert(0,'std')
from extract import playrows
from pathlib import Path
l=Path('/data/zh_dji_session41')
d=np.array(json.loads((l/'display.json').read_text()))
b=pd.DataFrame(playrows((l/'sample.bin').read_bytes()))
idx=np.rint(d[:,0]/100*len(b)).astype(int)
p=b.iloc[idx].reset_index(drop=True)
r=pd.DataFrame(d,columns=['pct','height_display','speed_display','soc_display'])
r['index']=idx;r['height_parsed']=p.p_hrel;r['speed_parsed']=p.p_vxy;r['soc_parsed']=p.p_soc
r.to_csv('display_check.csv',index=False,float_format='%.4f')
print(r.iloc[10:20].round(2).to_string(index=False))
for a,v in [('height','p_hrel'),('speed','p_vxy'),('soc','p_soc')]:
 e=abs(r[a+'_display']-r[a+'_parsed']);print(a,e.mean(),e.max(),(e<.051).sum())
