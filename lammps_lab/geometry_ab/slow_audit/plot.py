from .data import root, np,pd,load
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import Rectangle
matplotlib.rcParams.update({'font.family':'Microsoft YaHei','font.size':10.5,'axes.unicode_minus':False,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b8c9d3','text.color':'#19364b',
 'xtick.color':'#4d6575','ytick.color':'#4d6575','axes.labelcolor':'#4d6575'})
x=pd.read_csv(root/'example.csv')
d=load()
on=d[d['mode']=='on']
orange,teal,navy,slate='#bd4a18','#00766d','#123a55','#536d80'
f,(a,b)=plt.subplots(1,2,figsize=(13.6,5.8),gridspec_kw=dict(width_ratios=[1.18,1]))
f.subplots_adjust(left=.065,right=.971,top=.72,bottom=.205,wspace=.24)
f.text(.046,.898,'同一粒肥料，为什么会从导片上方飞出去？',size=19,weight='bold')
f.text(.047,.823,'V6 原生求解器    /    1000 rpm    /    0.55 kg/s    /    粒径 2.5 mm    /    盘缘半径 115 mm',color=slate,fontsize=11)
for ax in (a,b):
 ax.set_axisbelow(True)
 ax.grid(axis='y',color='#e7edf1')
a.set_title('同一投料记录的两条轨迹   ·   尿素入口，种子 9775，编号 6720',fontsize=11,pad=14)
a.axhspan(0,22.5,color='#e6f3f3',zorder=0)
a.axhline(22.5,color=slate,ls='--',lw=1.2)
a.text(82,23.9,'导片可接触的球心高度上限 22.5 mm',ha='center',color=slate,fontsize=9)
a.add_patch(Rectangle((51.8,32),.4,20,facecolor=navy))
a.annotate('进料管下沿 32 mm',xy=(52,32),xytext=(64,47),arrowprops=dict(arrowstyle='->',color=slate),color=slate)
for m,c in [('off',teal),('on',orange)]:
 p=x[(x.id==6720)&(x['mode']==m)].copy()
 a.plot(p.radius_mm,p.height_mm,color=c,lw=2.4)
 a.scatter(p.radius_mm.iloc[-1],p.height_mm.iloc[-1],s=34,c=c,zorder=6)
 if m=='off':
  g=p[p.n_rail.diff()>0]
  a.scatter(g.radius_mm,g.height_mm,color=c,s=32,edgecolor='white',zorder=4)
  a.text(71,12,'关互撞  ·  导片加速',color=c,weight='bold')
  a.text(101,6.6,'13.76 m/s',color=c,weight='bold')
 else:
  a.text(72,40.7,'开互撞  ·  未接触导片',color=c,weight='bold')
  a.text(104,46.8,'2.43 m/s',color=c,weight='bold')
a.set(xlim=(42,118),ylim=(-1,52),xticks=[45,55,65,75,85,95,105,115],xlabel='距转轴的半径 (mm)',ylabel='颗粒中心离盘面高度 (mm)')
b.set_title('六组开互撞试算中，两类颗粒经过外盘的高度',fontsize=11,pad=14)
for flag,c,name in [(True,orange,'出盘低于 5 m/s'),(False,teal,'出盘达到 5 m/s')]:
 vals=on[on.slow==flag][['z55','z80','z']].to_numpy()*1000
 q=np.quantile(vals,[.25,.50,.75],axis=0)
 b.fill_between([55,80,115],q[0],q[2],color=c,alpha=.11)
 b.plot([55,80,115],q[1],'-o',color=c,lw=2.5,label=name)
 for r,h in zip([55,80,115],q[1]):
  b.text(r,h+2.0,f'{h:.1f}',ha='center',weight='bold',color=c)
b.axhline(22.5,color=slate,ls='--',lw=1.2)
b.text(114,19.5,'22.5 mm',color=slate,ha='right')
b.set(xlim=(50,120),ylim=(0,60),xticks=[55,80,115],xlabel='距转轴的半径 (mm)',ylabel='颗粒中心离盘面高度 (mm)')
b.legend(loc='upper left',frameon=False)
f.text(.05,.058,'左图为径向投影，浅色区域表示高度允许接触，实际是否接触取决于方位。右图为首次通过各半径时的高度中位数，阴影为中间 50% 的范围。',color=slate,fontsize=10)
f.savefig(root/'paths.png',dpi=135)
