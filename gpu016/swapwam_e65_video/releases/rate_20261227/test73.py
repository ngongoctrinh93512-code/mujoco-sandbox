"""Negative controls against shortcutting the workload, battery, and landing. No simulator needed."""
from compare73 import P,evaluate,read,sys,server
from copy import deepcopy
assert __debug__
sys.path.insert(0,str(P.parent/'E71' if (P.parent/'E71/objective71.py').exists() else server/'motion_20261227'))
from objective71 import Ledger,Prices,potential
def refuse(fn):
    try:fn()
    except (ValueError,AssertionError,IndexError):return
    raise AssertionError('invalid evidence accepted')
def verify():
    root=P/'fair/runs'
    base={s:read(root/f'{s}_follow_3_4298_no_render.json') for s in ['R2736796899','R0731036316']}
    specs={k:r['spec'] for k,r in base.items()}
    assert evaluate(specs,base,base)['n']==2
    for mode in ['drop','video','return','mass','receipt','energy','score','steps','prefix','order','soc','landing','settle']:
        x=deepcopy(base);r=x['R2736796899'];assert r['metrics']['finished']
        if mode=='drop':x.pop('R0731036316')
        if mode=='video':r['spec']['view']='sequence'
        if mode=='return':r['records'].pop()
        if mode=='mass':r['metrics']['kg']-=1
        if mode=='receipt':r['receipts'].pop()
        if mode=='energy':r['metrics']['wh']-=1
        if mode=='score':r['net_reward']+=.1
        if mode=='steps':r['log'].pop()
        if mode=='prefix':r['log'][5][1]='0'*64
        if mode=='order':r['spec']['kg'].reverse()
        if mode=='soc':r['records'][1][4]=101
        if mode=='landing':r['landings'][0][3]=1
        if mode=='settle':r['receipts'][0][5]=99
        refuse(lambda:evaluate(specs,base,x))
    price=Prices(.5,.5,0.)
    for n in range(1,9):
        g=Ledger(n,price);reward=0
        state=dict(orders=n,delivered=0,swaps=0,low=0,seconds=0.,wh=0.,failure='',finished=False)
        for k in range(n):
            state.update(seconds=(k+1)*140.,wh=(k+1)*300.,delivered=k+1)
            reward+=g.advance(2,state,False)
        assert not g.closed
        refuse(lambda:g.advance(0,state,True))
        refuse(lambda:g.advance(0,dict(state,wh=-1),False))
        state.update(finished=True,seconds=state['seconds']+20.,wh=state['wh']+50.)
        reward+=g.advance(0,state,True)
        refuse(lambda:g.advance(0,state,True))
        score=lambda **args:sum(potential(dict(state,**args),0,price).values())
        assert abs(score()-reward)<1e-8
        assert score(seconds=1e10,wh=1e10)>score(low=1,seconds=0.,wh=0.)>score(failure='abort',seconds=0.,wh=0.)
        assert score(wh=state['wh']+1)<score() and score(seconds=state['seconds']+1)<score()
    print('PASS 13 corrupted histories and 8 workload sizes')
if __name__=='__main__':verify()

