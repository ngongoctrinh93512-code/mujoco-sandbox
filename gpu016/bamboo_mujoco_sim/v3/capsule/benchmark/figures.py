import pandas as pd, numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from pathlib import Path
from scipy.ndimage import map_coordinates
from tracks import physical
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':'#142e3a','axes.labelcolor':'#233d47','xtick.color':'#456069','ytick.color':'#456069','axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#a9bbc1','axes.titleweight':600,'axes.titlesize':11,'axes.titlepad':11,'pdf.fonttype':42,'axes.axisbelow':True})
blue='#006787';gold='#da671e';teal='#188274';ink='#1c3442';gray='#e0e8e8'
d=pd.read_csv('results.csv')
def save(fig,name,note):
 fig.text(.065,.023,note,fontsize=9,color='#435966')
 for fmt in ['pdf','png']:fig.savefig(name+'.'+fmt,dpi=220,facecolor='white')
 plt.close(fig)
def header(title,subtitle):
 f=plt.figure(figsize=(12,8))
 f.text(.065,.941,title,fontsize=19,weight='bold')
 f.text(.065,.904,subtitle,color='#47636d',fontsize=10)
 return f
def grid(ax,title):
 ax.grid(color=gray,linewidth=.6);ax.set_title(title,loc='left')
def case():
 rid='R4210033698';a=np.load('final/main/'+rid+'.npz');legs=np.load('refs/'+rid+'.npz')['legs']
 g=d.set_index('record_id').loc[rid];sim=physical('final/main/'+rid+'.npz')
 fig=header('A round trip above the Pingshan valley','SITE A   /   20 MAY 2026     •     '+rid+'     •     459.7 m span     •     63.01 kg reported per trip     •     T100S record, shared T100-family model')
 gs=fig.add_gridspec(3,2,left=.075,right=.967,top=.827,bottom=.106,hspace=.65,wspace=.26,height_ratios=[1,1.12,1])
 for j,name in enumerate(['a    Outbound  /  empty hook','b    Return  /  loaded']):
  ax=fig.add_subplot(gs[0,j]);grid(ax,name)
  for i,l in enumerate(legs):
   ax.plot(*l[j].T,c=blue,lw=1.45,alpha=.68,label='KML trips' if not i else None)
  ax.plot(*sim[j].T,c=gold,lw=2,label='MuJoCo')
  ax.set(xlabel='Along baseline (m)',ylabel='Lateral offset (m)',ylim=(-24,24),xlim=(-5,465))
  if j:ax.invert_xaxis()
  else:ax.legend(ncol=2,loc='lower left',frameon=False,fontsize=8)
 ax=fig.add_subplot(gs[1,:]);grid(ax,'c    Terrain and simulated flight heights   /   no measured altitude available')
 m=__import__('json').load(open('scenes/'+rid+'/scene_meta.json'));z=np.load('scenes/'+rid+'/z_grid.npy')
 xs=np.linspace(-10,470,500)
 ground=np.interp(xs,np.arange(z.shape[1])*5-130,z[26])+m['z_origin']
 ax.fill_between(xs,ground.min()-10,ground,color='#dde9e1');ax.plot(xs,ground,color=teal,lw=1.3,label='FABDEM')
 for key,color,ls,label in [('CRUISE_TO_B',blue,'--','Outbound UAV'),('CLIMB_CRUISE_TO_A',gold,'-','Return UAV')]:
  p=a['uav_pos'][a['phase']==key];ax.plot(p[:,0],p[:,2]+m['z_origin'],c=color,ls=ls,label=label)
 p=a['bundle_pos'][a['phase']=='CLIMB_CRUISE_TO_A'];ax.plot(p[:,0],p[:,2]+m['z_origin'],color=ink,lw=1,label='Suspended load')
 ax.set(xlim=(-5,465),ylabel='Elevation (m)',xlabel='Along baseline (m)');ax.legend(ncol=2,loc='upper left',frameon=False,fontsize=8)
 for i,key,label,title in [(0,'power_kW','Power (kW)','d    Simulated electrical power'),(1,'swing_deg','Angle (degrees)','e    Simulated suspended load angle')]:
  ax=fig.add_subplot(gs[2,i]);grid(ax,title);t=a['t'];k=a['loaded'] if i else np.ones(len(t),bool)
  ax.plot(t[k],a[key][k],c=teal if i else ink,lw=1.1);ax.set(xlabel='Simulation time (s)',ylabel=label,xlim=(t[k].min(),t[k].max()),ylim=(0,None))
  if not i:ax.axvspan(t[a['loaded']].min(),t[a['loaded']].max(),color=teal,alpha=.09)
 save(fig,'Fig1_SiteA','Plan views use different axis scales. KML polylines have no point timestamps. Only the horizontal tracks in panels a and b are observations.')
def comparison(split,name):
 g=d[d.split==split];s=g[g.success==True];b=s[s.real_pp.notna()]
 fig=header(('New locations' if split=='confirm' else 'Engineering benchmark')+'   /   end-point conditioned simulation',f'{len(g)} sites     •     {len(s)} completed missions     •     {s.cte.count()} with paired horizontal tracks     •     {len(b)} with battery readings')
 gs=fig.add_gridspec(2,2,left=.083,right=.967,top=.819,bottom=.111,hspace=.53,wspace=.28)
 ax=fig.add_subplot(gs[0,0]);grid(ax,'a    Median horizontal error per sortie')
 for m,c,l in [('line_cte',blue,'Direct segment'),('cte',gold,'MuJoCo')]:
  v=np.sort(s[m].dropna());ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',c=c,label=l,lw=2)
 ax.set(xlabel='Symmetric distance (m, log scale)',ylabel='Cumulative share',xscale='log',ylim=(0,1.04));ax.legend(frameon=False,loc='lower right')
 ax=fig.add_subplot(gs[0,1]);grid(ax,'b    Elapsed time per reported trip')
 lo=min(40,s.real.min()*.9);hi=max(s.real.max(),s.cycle_time_s.max())*1.1
 ax.plot([lo,hi],[lo,hi],ls='--',c='#83979c')
 for cat,col,label in [(s.platform_laps<=2,gold,'1–2 trips'),(s.platform_laps>=3,blue,'3+ trips')]:
  q=s[cat];ax.scatter(q.real,q.cycle_time_s,s=21,c=col,alpha=.75,label=label)
 ax.set(xlabel='Recorded (s, log scale)',ylabel='Simulated (s, log scale)',xlim=(lo,hi),ylim=(lo,hi),xscale='log',yscale='log')
 for axis in [ax.xaxis,ax.yaxis]:axis.set_major_locator(mpl.ticker.FixedLocator([v for v in [40,80,150,300,600,900] if lo<=v<=hi]));axis.set_major_formatter(mpl.ticker.ScalarFormatter());axis.set_minor_formatter(mpl.ticker.NullFormatter())
 ax.legend(loc='upper left',fontsize=8,frameon=False)
 ax=fig.add_subplot(gs[1,0]);grid(ax,'c    Discharge per reported trip')
 lo=min(b.real_pp.min()-2,0);hi=max(b.real_pp.max(),b.pp.max())+2
 ax.plot([lo,hi],[lo,hi],ls='--',c='#83979c')
 ax.scatter(b.real_pp,b.pp,c=np.where(b.real_pp<=0,gold,teal),s=22,alpha=.77);ax.set(xlabel='Recorded battery change (pp)',ylabel='Simulated discharge (pp)',xlim=(lo,hi),ylim=(0,hi))
 ax=fig.add_subplot(gs[1,1]);grid(ax,'d    Paired time error by method')
 for i,(key,c) in enumerate([('simple',blue),('reduced',teal),('cycle_time_s',gold)]):
  x=(s[key]-s.real).abs().values;val=x.mean();a,b=np.percentile(np.random.default_rng(10).choice(x,(5000,len(x))).mean(axis=1),[2.5,97.5])
  ax.errorbar(val,i,xerr=[[val-a],[b-val]],fmt='o',color=c,capsize=4,lw=2)
  ax.text(b+1,i,f'{val:.1f}',va='center',color=c)
 ax.set_yticks([0,1,2],['Distance','Reduced','MuJoCo']);ax.set(xlabel='Mean absolute error (s), bootstrap 95% CI',ylim=(2.55,-.55),xlim=(0,None));ax.set_xlim(right=ax.get_xlim()[1]*1.15)
 save(fig,name,'Scores are conditional on completion and available observations. One sortie per site. Nonpositive battery readings are shown in orange.')
case()
comparison('confirm','Fig2_Confirmation')
comparison('test','Fig3_Benchmark')
