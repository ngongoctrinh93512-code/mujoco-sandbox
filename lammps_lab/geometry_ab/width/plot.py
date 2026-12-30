"""Render the 3.5 m V6 baseline from the per-grain CSV."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


root=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c3d0d8',
                     'text.color':'#152f44','xtick.color':'#445f72','ytick.color':'#445f72',
                     'axes.labelcolor':'#445f72'})
a=np.genfromtxt(root/'particles.csv',delimiter=',',names=True)
q=np.genfromtxt(root/'profile.csv',delimiter=',',names=True)
s=np.genfromtxt(root/'step_check.csv',delimiter=',',names=True)[0]
navy,teal,orange='#183b57','#007e7b','#c0571a'
f,axes=plt.subplots(1,3,figsize=(14.6,5.1),gridspec_kw={'width_ratios':[1,1.24,1.21]})
f.subplots_adjust(left=.055,right=.978,top=.72,bottom=.21,wspace=.31)
f.text(.043,.9,'从出盘矢量到播撒幅宽',fontsize=20,weight='bold')
f.text(.044,.817,'V6 候选盘  /  LAMMPS    ·    1,000 rpm    ·    0.55 kg/s    ·    盘高 3.5 m    ·    航速 6 m/s    ·    无环境风    ·    29,704 粒',color='#526e80',fontsize=11)
ax=axes[0]
for b in axes:
    b.grid(axis='y',color='#e4ebf0',lw=.8)
    b.set_axisbelow(True)
ax.set_aspect('equal',adjustable='box')
ax.add_patch(plt.Circle((0,0),115,fc='#f1f6f8',ec=navy,lw=1.2))
theta=np.arctan2(a['y_m'],a['x_m'])
pick=np.array([np.flatnonzero((theta>=t)&(theta<t+np.pi/18))[0] for t in np.arange(-18,18)*np.pi/18])
p=a[pick]
ax.quiver(-p['y_m']*1000,p['x_m']*1000,-p['vy_ms'],p['vx_ms'],angles='xy',scale_units='xy',scale=.185,width=.006,color=teal)
ax.text(0,0,'12.18 m/s\n平均三维速率',ha='center',va='center',fontsize=11)
ax.set(xlim=(-207,207),ylim=(-207,207),xticks=[-150,0,150],yticks=[-150,0,150],xlabel='向右  (mm)',ylabel='向前  (mm)')
ax.set_title('出盘水平速度方向  ·  抽样 36 粒',pad=12,fontsize=11)
ax=axes[1]
ax.axvspan(s['left05_m'],s['right95_m'],color='#e4f3f1')
ax.bar(q['right_m'],q['mass_pct'],width=.22,color=teal)
ax.set(xlim=(-11,11),xlabel='航线横向距离  (m)     左负右正',ylabel='每 0.25 m 的质量占比  (%)')
top=q['mass_pct'].max()
ax.set_ylim(0,top*1.26)
ax.annotate('',xy=(s['right95_m'],top*1.09),xytext=(s['left05_m'],top*1.09),arrowprops=dict(arrowstyle='<->',color=navy))
ax.text(0,top*1.13,'中间 90% 质量',ha='center')
ax.set_title(f"单趟落点宽度  {s['width_m']:.2f} m",pad=12,fontsize=12)
ax=axes[2]
bins=np.floor(a['final_right_m']/.25+.5).astype(int)
w=1/(3*np.bincount(a['phase'].astype(int))[a['phase'].astype(int)])
def cv(n):
    c=np.bincount(np.r_[bins,n-bins]%(2*n),weights=np.tile(w,2),minlength=2*n)
    return 100*c.std()/c.mean()
ns=np.arange(1,49)
ys=np.array([cv(n) for n in ns])
with (root/"spacing.csv").open("wb") as f_csv:
    np.savetxt(f_csv,np.column_stack((ns*.25,ys)),delimiter=",",header="spacing_m,cv_percent",comments="",fmt="%.8f")
idx=np.flatnonzero(ys>30)[0]
assert (ns[idx]-1)*.25==s['cv30_spacing_m']
ax.plot(ns*.25,ys,'o-',color=navy,ms=3,lw=1.6)
ax.axhline(30,color=orange,ls='--')
ax.axvline(ns[idx]*.25,color=orange,ls=':',alpha=.65)
ax.scatter(7,ys[idx],s=40,color=orange,zorder=3)
ax.annotate(f'7 m 首次越线\nCV {ys[idx]:.2f}%',xy=(7,ys[idx]),xytext=(2.3,37),color=orange,arrowprops=dict(arrowstyle='->',color=orange))
ax.set(xlim=(2,12),ylim=(0,max(48,max(ys)+2)),xlabel='相邻往返航线间距  (m)',ylabel='叠加后的变异系数 CV  (%)')
ax.set_title(f"连续满足 CV ≤ 30% 的行距上限  {s['cv30_spacing_m']:.2f} m",pad=12,fontsize=11)
f.text(.044,.046,'箭头按水平速率缩放。落点包括一次回弹和滚动。行距从小到大每次增加 0.25 m，首次超标即停止，结果未经实机接肥试验标定。',color='#526e80',fontsize=10)
f.savefig(root/'overview.png',dpi=150)
