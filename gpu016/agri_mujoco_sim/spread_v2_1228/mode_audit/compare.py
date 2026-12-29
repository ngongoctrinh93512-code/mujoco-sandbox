"""Run from any working directory after extract.py, server_labels.py and labels.py."""
from pathlib import Path
import pandas as pd,numpy as np
r=Path(__file__).resolve().parent
o=r.parent/'out'
def save(a,s):
    a.to_csv(r/(s+'.csv'),index=False,encoding='utf-8-sig',float_format='%.6f')
c=pd.read_parquet(o/'channels.parquet')
f=pd.read_parquet(r/'frames.parquet')
s=pd.read_parquet(r/'labels.parquet')
x=c.merge(f,on='fid',validate='1:1').merge(s,on='fid',how='left',validate='1:1')
assert (x.active==x.on).all() and len(x)==len(c)
lab=x.label_16.fillna(x.label_local)
cross=(x.label_16.notna()&x.label_local.notna()&(x.label_16!=x.label_local))
x['平台']=np.select([cross,lab==1,lab==4],['冲突','手动','自动'],'未定')
x['帧']=np.select([(x.manual>=.95*x.active)&(x.auto==0),(x.auto>=.95*x.active)&(x.manual==0),(x.auto*x.manual>0)],['手动','自动','混合'],'不足')
x['分组']=np.select([x['帧']=='混合',x['帧']=='不足',lab.isna(),cross|(x['帧']!=x['平台'])],['混合','帧不足','平台未定','冲突'],x['帧'])
p=pd.read_parquet(o/'pass_pairs.parquet')
a=p.groupby('fid').agg(n_pairs=('measured','size'),distance=('measured','median'),plan=('setting','median'),bias=('diff','median'),err=('absdiff','median'))
x=x.join(a,on='fid')
x['w']=x.setting.round(1)
x.to_parquet(r/'tagged.parquet',index=False)
save(x.groupby(['平台','帧','分组']).agg(架次=('fid','size'),有航线对=('err','count')).reset_index(),'分组')
print(x.groupby('分组').agg({'fid':'size','err':'count','device':'nunique'}))
modes=['自动','手动']
def summary(k,d):
    b=d.dropna(subset=['err'])
    return dict(口径=k,架次=len(d),已知机身=d.device.nunique(),有航线对=len(b),航线对数=b.n_pairs.sum(),可测占比=len(b)/len(d),设置中位米=b.plan.median(),航距中位米=b.distance.median(),有符号差中位米=b.bias.median(),绝对差中位米=b.err.median(),绝对差P90米=b.err.quantile(.9),半米内占比=(b.err<=.5).mean(),一米内占比=(b.err<=1).mean())
rows=[]
for label,col in [('双核','分组'),('只看平台','平台'),('只看帧','帧')]:
    for mode in modes:
        d=x[x[col]==mode]
        rows.append(summary(label+' '+mode,d))
        for model,b in d.groupby('drone_type'):rows.append(summary(label+' '+mode+' '+model,b))
rows=pd.DataFrame(rows)
print(rows[rows.口径.str.match(r'^\S+ (手动|自动)( T100S| T70P)?$')].to_string(index=False))
save(rows,'航距')
z=x[x['分组'].isin(modes)].copy()
def rstats(key,d):
    b=d[(d.n_auger>=.9*d.active)&(d.n_disc>=.9*d.active)&(d.n_setting>=.9*d.active)]
    row=dict(口径=key,架次=len(d),三通道齐备架次=len(b),已知机身=b.device.nunique(),有航线对=b.err.count())
    for v in ['setting','distance','err','disc','auger','speed','radar','load']:
        for q in [10,50,90]: row[v+str(q)]=b[v].quantile(q/100)
    return row
rows=[]
for (model,mode),d in z.groupby(['drone_type','分组']):
    rows.append(rstats(model+' '+mode,d))
    for w,b in d.groupby('w'):
        if len(b)>=10: rows.append(rstats(model+' '+mode+' '+str(w),b))
rows=pd.DataFrame(rows)
save(rows,'三通道')
print(rows[rows.口径.str.match(r'^T(100S|70P) (手动|自动)( 8.0| 6.4)?$')].iloc[:,:22].to_string(index=False))
m=pd.read_csv(o/'flight_mass.csv',dtype={'fid':str,'account':str}).merge(x[['fid','分组','active','r_count','rot','rot_on']],on='fid',validate='1:1')
m=m[(m.r_count>=.9*m.active)&(m.rot>0)].copy()
assert (m.active==m.on_frames).all()
rows=[]
for model,d in m.groupby('drone_type'):
    k={'T100S':.010439,'T70P':.012278,'T60':.005225}[model]
    for mode,b in d[d['分组'].isin(modes)].groupby('分组'):
        row=dict(机型=model,模式=mode,架次=len(b),账号=b.account.nunique(),减重中位=b.delta.median())
        for name,v in [('游戏系数',b.rot*k),('流量',None),('全程校准',b.rot),('开闸校准',b.rot_on)]:
            if name=='流量':e=b.oof
            elif name=='游戏系数': e=(b.delta-v).abs()
            else:
                src='rot' if name=='全程校准' else 'rot_on'
                train=d[d[src]>0]
                gain=train.delta/train[src]
                e=(b.delta-v*b.fold.map({i:gain[train.fold!=i].median() for i in b.fold.unique()})).abs()
            assert e.notna().all()
            row.update({name+'中位绝对差':e.median(),name+'平均绝对差':e.mean(),name+'P90':e.quantile(.9)})
        rows.append(row)
rows=pd.DataFrame(rows)
print(rows.to_string(index=False))
save(rows,'料箱核验')
