from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Hiragino Sans GB','axes.unicode_minus':False,'font.size':12})
rr=Path('../E107'); true=pd.read_csv('actual107.csv')
data={'实飞':true}
for label,n in [('平台测距  E107',107),('减缓起升  E108',108),('协调离场  E110',110)]:
    p=rr if n<108 else (Path('../E108') if n==108 else Path('.'))
    data[label]=pd.concat([pd.read_csv(p/f'base/trace{n}_{h}.csv') for h in [14,16]])
ids=sorted(set.intersection(*(set(d.case) for d in data.values())))
d= {k:v[v.case.isin(ids)].groupby('tick')[['z','vz','v','s']].median() for k,v in data.items()}
assert len(ids)==46 and all(len(df)==121 for df in d.values())
ink='#163247';grey='#4f6271';base='#fbfbf8'
fig,axs=plt.subplots(2,2,figsize=(13,8.6));fig.set_facecolor(base)
fig.subplots_adjust(left=.063,right=.97,bottom=.126,top=.78,hspace=.43,wspace=.14)
fig.text(.055,.929,'起升和水平速度能否协调？',fontsize=25,color=ink,weight='bold')
fig.text(.055,.868,'余总 10 Hz 实飞与模拟  /  46 架共同交付的首趟  /  各时刻按架次取中位数',fontsize=13,color=grey)
for ax,(field,title) in zip(axs.flat,[('z','相对起吊点的升高（米）'),('vz','上升速度（米/秒）'),('s','沿卸点方向前进的距离（米）'),('v','水平速度（米/秒）')]):
    ax.set_facecolor(base);ax.axvspan(0,3,color='#e8efe8',lw=0)
    ax.grid(axis='y',color='#dce1de',lw=.8);ax.spines[:].set_visible(False)
    ax.set_title(title,loc='left',fontsize=14,pad=9,color=ink)
    for j,((name,a),col,ls) in enumerate(zip(d.items(),[ink,'#be7c1b','#98669a','#03866b'],['-',':','--','-'])):
        ax.plot(a.index/10,a[field],label=name,color=col,lw=[2.9,2.5,2,2.4][j],ls=ls,zorder=[4,5,6,3][j],alpha=.96)
    ax.set_xlim(0,12);ax.set_xticks([0,2,4,6,8,10,12],['0','2','4','6','8','10','12 秒']);ax.tick_params(length=0,pad=6,labelcolor=grey)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.98,.972),ncol=2,frameon=False,fontsize=12,labelcolor=ink)
fig.text(.055,.038,'以各自检测到重载的时刻对齐。浅色区域为起步前三秒。另两架模拟未确认装载点，保留在完成率分母中。',fontsize=11.5,color=grey)
fig.savefig('离场12秒_协调控制对照.png',dpi=165);fig.savefig('preview.png',dpi=85)
