import numpy as np,base64,json,pandas as pd
from pathlib import Path
rid='R4210033698'
d=np.load('land.npz');a=np.load('final/main/'+rid+'.npz')
assert json.load(open('final/main/'+rid+'.json'))['success']
def b64(p):return base64.b64encode(Path(p).read_bytes()).decode()
def nums(v):return v.round(5).tolist()
z=np.stack([d[k] for k in 'xyzuv'],-1)[135:266,116:271,:]
t={k:nums(a[k]) for k in ['t','uav_pos','uav_quat','bundle_pos','bundle_quat','hook','sling','swing_deg','power_kW','energy_Wh','agl']}
t['phase']=a['phase'].tolist()
legs=np.load('refs/'+rid+'.npz')['legs']
x=dict(t=t,land=nums(z),legs=nums(legs),stand=b64("stand.png"),photo=b64('sat.jpg'),air=b64('/data/bamboo_econ_20261103/haotian_site/public/models/refined/T100_airframe.glb'))
script='\n'.join(Path('web/'+f).read_text() for f in ['three.min.js','OrbitControls.js','GLTFLoader.js'])
page=Path('viewer.html').read_text().replace('/*ENGINE*/',script).replace('/*DATA*/',json.dumps(x,separators=(',',':')))
Path('SiteA.html').write_text(page)
