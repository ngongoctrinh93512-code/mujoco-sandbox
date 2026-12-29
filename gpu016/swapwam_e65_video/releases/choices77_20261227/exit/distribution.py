
"""A frozen empirical distribution. Parameters exclude future events and final SOC."""
from ledger import *
def read(k):return pd.read_csv(D/(k+'.csv'))
def quantile(y,w,level):
    k=np.argsort(y,kind='stable')
    return float(y[k][min(len(y)-1,np.searchsorted(np.cumsum(w[k]),level-1.e-12))])
class ExitBank:
    def __init__(self,route):
        bank=read('bank')
        self.route=route
        self.a=bank[bank.route==route].reset_index(drop=True)
        assert set(self.a.day)=={days[route][0]}
    def scenarios(self,orders,initial,seconds,wh,mode='weighted'):
        assert mode in ("weighted","prior","no_exit","gross_local")
        if mode=="prior":orders=0
        assert (mode=="prior" or orders>=1) and 0<initial<=100 and seconds>=0 and wh>=0
        a=self.a
        cost=a.extra_wh.to_numpy(copy=True);duration=a.extra_s.to_numpy(copy=True)
        if mode=='gross_local':
            cost+=np.maximum(0,a.window_wh.to_numpy()-cost)*(1-a.has_exit.to_numpy())
            duration+=np.maximum(0,a.window_s.to_numpy()-duration)*(1-a.has_exit.to_numpy())
        if mode=='no_exit':
            cost-=a.exit_wh.to_numpy();duration-=a.exit_s.to_numpy()
        same=(a.n.values==orders)*np.exp(-np.abs(initial-a.s0.to_numpy())/5.)
        if mode=='prior':same*=0
        weight=same+10/len(a);w=weight/weight.sum()
        remain=soc(U(initial)-wh-cost)
        return pd.DataFrame(dict(probability=w,extra_s=duration,extra_wh=cost,projected_s=seconds+duration,remaining=remain,exit=a.has_exit.values if mode!='no_exit' else np.zeros(len(a)),drop=a.has_drop.values>0,pickup=a.has_pickup.values>0,match=same>0))
    def estimate(self,orders,initial,seconds,wh,mode='weighted'):
        a=self.scenarios(orders,initial,seconds,wh,mode)
        w=a.probability.values;cost=a.extra_wh.values;duration=a.extra_s.values;remain=a.remaining.values
        q90=min(1.,np.ceil(.90*(len(a)+1))/len(a))
        return dict(mean_s=w@duration,mean_wh=w@cost,p90_s=quantile(duration,w,.90),p90_wh=quantile(cost,w,.90),order_wh=quantile(cost,w,q90),max_wh=cost.max(),pexit=w@a.exit.values,pdrop=w@a['drop'].values,ppickup=w@a.pickup.values,p_low=w@(remain<20),mean_soc=w@remain,q90_soc=soc(U(initial)-wh-quantile(cost,w,.9)),order_soc=soc(U(initial)-wh-quantile(cost,w,q90)),n_donor=len(w),effective=1/(w@w),same_n=sum(a.match))
def main():
    inputs=pd.read_csv(R/'E74/reserve/all_flights.csv',usecols=['rid','route','orders','seconds','wh','completed','reason'])
    initial=pd.read_csv(R/'E76/initial.csv')
    src=inputs.merge(initial,on='rid',validate='1:1')
    assert len(src)==96 and src.completed.sum()==89
    assert not set(src.rid)&set(read('bank').rid)
    save(src,'manifest')
    pred=[]
    for route,g in src.groupby('route'):
        bank=ExitBank(route)
        for i in g.itertuples():
            for mode in ['weighted','prior','no_exit','gross_local']:
                row=dict(rid=i.rid,route=i.route,mode=mode,complete=i.completed,reason=i.reason)
                if i.completed:row.update(bank.estimate(i.orders,i.initial,i.seconds,i.wh,mode))
                pred.append(row)
    z=save(pred,'forecast')
    print(z.groupby(['route','mode'])[['mean_s','mean_wh','p90_wh','order_wh','pexit','pdrop','ppickup','p_low']].mean().round(4))
if __name__=='__main__':main()

