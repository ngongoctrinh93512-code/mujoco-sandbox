"""Numerical figures and audit tables. No raw imagery in the paper."""
import numpy as np,pandas as pd,json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
R=Path('results')
def rd(f):return pd.read_csv(R/(f+'.csv'))
def js(f):return json.load(open(f+'.json'))
navy='#183950';teal='#007f78';ochre='#b04b20';grey='#6283a1';violet='#7b4f96'
plt.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,
'axes.spines.right':False,'axes.edgecolor':'#a8b8c2','axes.labelcolor':navy,'axes.titlecolor':navy,
'text.color':navy,'axes.titleweight':'bold','xtick.color':navy,'ytick.color':navy,'axes.axisbelow':True,
'xtick.major.size':2,'ytick.major.size':2,'axes.titlesize':9})
def export(fig,f):
    fig.savefig('paper/'+f+'.pdf',bbox_inches='tight',pad_inches=.035)
    plt.close(fig)
def temporal():
    a=js('encoder/forecast');p=js('encoder/prefix')
    ii=np.linspace(0,7421,1600).round().astype(int)
    h=np.array(a['H']);r=rd('route').iloc[ii]
    models={'5B, estimated plan':a['estimated']['H'],'17-frame head':np.mean([p['hist5_'+str(s)] for s in [2601,2602,2603]],0)[ii],
        'Track lookup':r.track.to_numpy()}
    fig,ax=plt.subplots(1,2,figsize=(7.05,2.32),layout='constrained')
    bins=[0,1,5,15,30,100]
    rows=[]
    for (k,y),c,m in zip(models.items(),[navy,teal,ochre],'os^'):
        err=abs(h-y)
        ys=[]
        for i,(l,u) in enumerate(zip(bins,bins[1:])):
            sel=(r.distance>=l)&(r.distance<u)
            ys.append(err[sel].mean());rows.append(dict(name=k,lower=l,upper=u,n=sel.sum(),mae=ys[-1]))
        ax[0].plot(range(5),ys,label=k,color=c,marker=m,ms=4,lw=1.4)
    pd.DataFrame(rows).to_csv(R/'position_bins.csv',index=False)
    ax[0].set_xticks(range(5),['<1','1–5','5–15','15–30','≥30'])
    ax[0].set(xlabel='Nearest training position (m)',ylabel='Mean absolute error (m)')
    ax[0].set_title('A    Later dates, one scene',loc='left')
    ax[0].set_ylim(bottom=0);ax[0].legend(frameon=False,fontsize=7,loc='upper left',borderpad=.1)
    d=rd('blocked_table')
    for j,(name,c,m,label) in enumerate([('ego',grey,'D','Sensors'),('hist5',teal,'s','17 frames'),('track',ochre,'^','Track')]):
        for i,k in enumerate(['x30','x70','y30']):
            x=(j-1)*.24+i
            vals=d[(d.region==k)&(d['mode']==name)].set_index('scheme').mae
            u,v=vals['random'],vals['blocked']
            ax[1].plot([x,x],[u,v],color=c,lw=1.6)
            ax[1].plot(x,u,marker=m,ms=4,color=c,mfc='white')
            ax[1].plot(x,v,marker=m,ms=4,color=c,label=label if i==0 else None)
    ax[1].set_title('B    Removing nearby trajectories',loc='left')
    ax[1].set_xticks(range(3),['Low x','High x','Low y'])
    ax[1].set(ylabel='Mean absolute error (m)',xlabel='Validation region',xlim=(-.47,2.46),ylim=(0,10.8))
    ax[1].legend(ncol=3,loc='upper center',fontsize=7,frameon=False,columnspacing=.7,handletextpad=.15,borderpad=.1)
    for a1 in ax:a1.grid(axis='y',lw=.45,color='#d7dfe4')
    export(fig,'spatial')
def policies():
    t=rd('main_episodes').query("account == 'run'")
    g=t.query("policy in ['Full','P0']").pivot(index=['site','b'],columns='policy',values='net_yuan_per_h_schemeA')
    q=t[t.policy.str.fullmatch(r'P\d')].groupby(['site','policy']).safe_pass.sum().unstack()
    d=(g.Full-g.P0).groupby(level=0).mean()
    fig,ax=plt.subplots(1,2,figsize=(7.02,2.88),layout='constrained',gridspec_kw={'width_ratios':[1,1.08]})
    im=ax[0].imshow(q,aspect='auto',cmap=mpl.colors.ListedColormap(['#893720','#e1a264','#adcdc9','#006963']),vmin=0,vmax=3)
    for i,row in enumerate(q.values):
        for j,v in enumerate(row):
            ax[0].text(j,i,str(v),color='white' if v in [0,3] else navy,va='center',ha='center')
    labs=['S%02d'%(j+1) for j in range(len(q))]
    ax[0].set_xticks(range(7),q.columns);ax[0].set_yticks(range(11),labs)
    ax[0].set_title('A    Passes out of three batteries',loc='left')
    ax[0].set_xlabel('Fixed plan')
    ax[1].axvline(0,color=grey,lw=.8)
    for i,(s,v) in enumerate(d.items()):
        c=ochre if v<0 else teal if v>0 else '#95a5ae'
        ax[1].plot([0,v],[i,i],lw=2,color=c)
        ax[1].plot(v,i,'o',ms=4,color=c)
        if abs(v)>0:ax[1].text(v+(4 if v>0 else -4),i,'%+.1f'%v,va='center',ha='left' if v>0 else 'right',size=7)
    ax[1].set_yticks(range(11),labs)
    ax[1].set(ylim=(10.5,-.5),xlim=(-121,46),xlabel='Mean difference (CNY per hour)')
    ax[1].set_title('B    Learned policy minus P0',loc='left')
    ax[1].grid(axis='y',lw=.4,color='#d7dfe4')
    export(fig,'policy')
    c=rd('main_episodes').query("account == 'run' and policy in ['Full','P0','P3','BC']")
    out=[]
    for threshold in [2,2.5,3,3.5,4,5]:
        for name,r in c.groupby('policy'):
            # Sensitivity limited to margin-only failures (no engine violation or other flag).
            extra=(r.violations==0)&(r.failure_reason.isna())&r.margin_breach_3m&(~r.swing_violation)&(r.end_soc_pct>=15)&(r.laps>0)&(r.raw_kg>0)
            passed=(r.safe_pass|extra)&(r.min_canopy_clr_m>=threshold)
            val=r.net_yuan_per_h_raw-r.raw_kg*164.48169275842278/1000*3600/r.total_time_s*(~passed)
            out.append(dict(threshold=threshold,policy=name,passed=passed.sum(),mean=val.mean()))
    pd.DataFrame(out).to_csv(R/'threshold.csv',index=False)
def field():
    levels=[15,30,60]
    rec=[]
    for k in ['field','replay']:
        a=rd(k)
        for v in levels:
            rec.append(dict(sample=k,radius=v,total=len(a),usable=a.joint.count(),joint=(a.joint<=v).sum(),direct=(a.direct<=v).sum()))
    pd.DataFrame(rec).to_csv(R/'endpoint.csv',index=False)
    a=rd('field'); a['near']=a.joint<=30;a['direction']=a.direct<=30
    a.groupby('site').agg(n=('joint','size'),near=('near','sum'),direction=('direction','sum')).to_csv(R/'field_site.csv')
if __name__=='__main__':temporal();policies();field()
