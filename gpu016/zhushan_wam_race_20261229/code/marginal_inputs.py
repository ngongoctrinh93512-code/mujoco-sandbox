from bank import *
from fast_actions import FAST
from canonical_io_v26 import action_to_tokens_16x7_canonical
plans=json.load(open("code/marginal_menu.json"))
for name in ['start','center','finish']:
    folder=Path('render') if name=='center' else Path('panorama',name)
    pack={}
    for s in ALL:
        data=json.loads(Path('/data/zhushan_policy_20261229/results/bank',s+'_0_0.json').read_text())
        req=json.load(open(folder/s/'req.json'))
        x=req['x0'];d=data['d']
        def dem(t):return np.interp(t,np.linspace(0,d,len(data['prof'])),data['prof'])
        acts=[]
        for h,hm,v,k in plans.get(s,[[31.,31.,12.5,82.]]):
            span=max(x,8*v)
            zs=dem(x-np.linspace(0,span,13))+h
            a=action_to_tokens_16x7_canonical(dict(kg=k,ys=np.zeros(13),vs=np.full(13,v),hs=np.full(13,h),zs_world=zs),dist_m=span)
            assert a.shape==(16,7) and np.isfinite(a).all()
            acts.append(a.tolist())
        pack[s]=dict(state20=req['state20'],acts=acts)
    Path('encoder/marginal_requests_'+name+'.json').write_text(json.dumps(pack,allow_nan=False))
    print(name,len(pack),len(acts))
