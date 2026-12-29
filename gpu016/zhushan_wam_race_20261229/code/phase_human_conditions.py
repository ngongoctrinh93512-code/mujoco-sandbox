"""Descriptive conditional results under frozen national preferences. No evaluation inputs."""
from phase_human import *
def main():
    d=pd.read_parquet(OUT/'_training.parquet')
    d['avg_excess']=(d.L_excess+d.E_excess)/2
    d['slope'] = pd.cut(d.ground_dz/d.dist,[-np.inf,-.25,-.10,.10,.25,np.inf],
                        labels=['up_steep','up','level','down','down_steep'],right=False)
    d['distance']=pd.cut(d.dist,[-np.inf,200,400,700,np.inf],labels=['short','medium','long','far'],right=False)
    d['bumpy']=np.where(d.rough*50/d.dist>=.15,'variable','smooth')
    d['load']=np.where(d.netload<80,'light','heavy')
    result=[]
    for cols in [['slope'],['slope','distance'],['slope','load'],['slope','bumpy'],['slope','distance','bumpy','load']]:
        for key,t in d.groupby(cols,observed=True):
            if not isinstance(key,tuple):key=(key,)
            if t.account_fe.nunique()<3 or t.work_date.nunique()<4 or len(t)<40:continue
            k=balanced(t,np.ones(len(t)))
            row=stats(t,k)
            row.update(group='+'.join(cols),**dict(zip(cols,key)))
            day=t.groupby(['account_fe','work_date']).gap.median().reset_index()
            acc=day.groupby('account_fe').gap.median()
            row['account_pos']=(acc>0).mean()
            result.append(row)
    df=pd.DataFrame(result).fillna('all')
    col=['group','slope','distance','load','bumpy']
    df=df[col+[c for c in df if c not in col]]
    df.to_csv(OUT/'conditions.csv',index=False,float_format='%.8f')
    c=df[df.group.eq('slope')]
    print(c[['slope','ref_n','ref_accounts','p_lower','gap_lo','gap_center','gap_hi','account_pos','L_joint_center','E_joint_center','L_speed_center','E_speed_center']].round(3).to_string(index=False))
    print(df[df.group.isin(['slope+bumpy','slope+load'])][['slope','load','bumpy','ref_n','ref_accounts','p_lower','gap_center']].round(2).to_string(index=False))
    print(df[df.group.eq('slope+distance')][['slope','distance','ref_n','ref_accounts','p_lower','gap_center']].round(2).to_string(index=False))
    print('coverage',len(c),c.ref_n.sum(),len(d))
if __name__=='__main__':
    os.umask(0o077)
    main()
