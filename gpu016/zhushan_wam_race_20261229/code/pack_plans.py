from bank import *
from extra import EXTRA
from canonical_io_v26 import action_to_tokens_16x7_canonical
pack={}
for s in ALL:
    data=json.loads(Path('/data/zhushan_policy_20261229/results/bank',s+'_0_0.json').read_text())
    req=json.load(open('render/'+s+'/req.json'))
    x=req['x0'];d=data['d']
    def dem(t):return np.interp(t,np.linspace(0,d,len(data['prof'])),data['prof'])
    acts=[]
    for h,hm,v,k in MENU+EXTRA:
        span=max(x,8*v)
        zs=dem(x-np.linspace(0,span,13))+h
        a=action_to_tokens_16x7_canonical(dict(kg=k,ys=np.zeros(13),vs=np.full(13,v),hs=np.full(13,h),zs_world=zs),dist_m=span)
        acts.append(a.tolist())
    assert np.array_equal(acts[:7],req['acts'])
    pack[s]=dict(ego=req['state20'],actions=acts)
Path('encoder/requests.json').write_text(json.dumps(pack))
