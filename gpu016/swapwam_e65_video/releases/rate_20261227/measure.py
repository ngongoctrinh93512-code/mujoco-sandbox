from motions import *
def score():
    base=pd.read_csv('../E71/motion_base.csv')
    rows=[]
    for tag in ('gentle','crest'):simulate('../E71/'+tag,tag,rows)
    simulate('../E72/crest','crest',rows);simulate('rate','rate',rows)
    p=pd.concat([base,pd.DataFrame(rows)],ignore_index=True)
    assert not p.duplicated(['arm','rid','lap','kind','loc']).any()
    def select(arm):
        return p[p.arm.eq(arm)].set_index(['rid','lap','kind','loc'])[['t','distance','dh','peak','v','vz','pp']]
    ref=select('test');out=[];overall=[]
    f=pd.read_csv('flights.csv')
    prev=pd.read_csv('../E71/flights.csv')
    f=pd.concat([f,prev[prev.arm.isin(['gentle','guided'])]],ignore_index=True)
    assert not f.duplicated(['arm','rid']).any()
    for tag,orig in [('rate','crest'),('rate','guided'),('rate','gentle')]:
        q=f[f.arm==tag]
        idx=select(tag).index.intersection(select(orig).index)
        idx=idx[idx.get_level_values('rid').isin(q.rid)]
        paired=q[q.completed & q.rid.isin(f[f.arm.eq(orig)&f.completed].rid)]
        assert len(paired) and not paired.rid.duplicated().any()
        for name,cases in [('both_delivered',q),('both_completed',paired),('new',q[~q.prior])]:
            part=idx[idx.get_level_values('rid').isin(cases.rid)]
            if not len(part):continue
            assert len(part)%41==0
            for arm in (orig,tag):
                v=select(arm).loc[part];r=ref.loc[part]
                key=dict(group=name,test=tag,against=orig,arm=arm)
                assert len(v)==len(r) and not v.isna().any().any()
                err=(v-r).abs()
                for (kind,k),x in v.groupby(['kind','loc']):
                    y=r.loc[x.index];e=err.loc[x.index]
                    out.append(dict(**key,kind=kind,loc=k,n=len(x),flights=x.index.get_level_values('rid').nunique(),up=(x.dh>0).sum(),up_real=(y.dh>0).sum(),**{m+'_'+stat:float(fun[m]) for stat,fun in [('real',y.median()),('median',x.median()),('bias',(x-y).mean()),('mae',e.mean())] for m in e}))
                for kind,ks in [('start',[1,2,3,5,7,10,12,15]),('middle',[20,25,30,35,40,50,60,70,80]),('end',[85,90,95,98,100]),('clock',list(range(1,16)))]:
                    hit=(part.get_level_values('kind')==('sec' if kind=='clock' else 'pct')) & part.get_level_values('loc').isin(ks)
                    a=err[hit].groupby(level='rid').mean()
                    overall.append(dict(**key,kind=kind,flights=len(a),legs=len(part)//41,**a.mean().to_dict()))
    w=pd.DataFrame(out);b=pd.DataFrame(overall)
    w.to_csv('motion_compare.csv',index=False,float_format='%.7f')
    b.to_csv('motion_mae.csv',index=False,float_format='%.7f')
    print(w.query("group=='both_delivered' and kind=='pct' and loc==15")[['test','arm','n','up','up_real','dh_real','dh_median','dh_mae','v_mae','t_mae','pp_mae','peak_median','peak_real']].round(2).to_string(index=False))
    print(b.query("group=='both_delivered' and test=='rate' and kind!='clock'")[['test','arm','kind','legs','t','dh','peak','v','vz','pp']].round(2).to_string(index=False))
if __name__=='__main__':score()

