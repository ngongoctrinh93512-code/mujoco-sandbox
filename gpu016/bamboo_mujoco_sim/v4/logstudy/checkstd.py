from pathlib import Path
import sys
sys.path.insert(0,'std')
from extract import *
import pandas as pd
D=Path('/data/zh_dji_session41/raw')
for p in sorted(D.glob('F*.std'))[:4]:
 b=p.with_suffix('.bin').read_bytes()
 s=pd.DataFrame(stdrows(p.read_bytes()))
 r=pd.DataFrame(playrows(b))
 print(p.stem,len(r),len(s),r.p_soc.min(),r.p_soc.max(),r.p_lap.max(),r.p_cum.max())
 for c in ('clock_s','h_rel_m','down_event_m','batt_V','discharge_A','soc','load_proxy_kg','lap_event'):
    print(c, list(s[c].describe()[['count','min','max']].round(3)))
 print('downmode',s.down_mode.value_counts().to_dict())
 print('clock',s.clock_s.diff().round(3).value_counts().head(3).to_dict())
 print('match',np.isclose(s.h_rel_m[:len(r)].values,r.p_hrel.values,atol=.01).mean())
