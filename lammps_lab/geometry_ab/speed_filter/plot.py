from .report import load,root,np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#cad6dd','text.color':'#183651','axes.labelcolor':'#183651'})
data=load()
fig,axes=plt.subplots(1,2,figsize=(12,4.65),gridspec_kw={'width_ratios':[1.4,1]})
fig.subplots_adjust(left=.07,right=.98,bottom=.2,top=.76,wspace=.26)
fig.text(.05,.89,'低速颗粒如何影响出盘均速',weight='bold',fontsize=18)
fig.text(.05,.81,'1000 rpm   /   0.55 kg/s   /   2.5 mm 等径球   /   开启颗粒互撞   /   每组 3 次等权',color='#536d80')
ax,bx=axes
for a in axes:
    a.grid(axis='y',color='#e3ebf0')
    a.set_axisbelow(True)
edges=np.arange(0,20.1,.5)
for label,title,color in [('lammps','本地 LAMMPS','#036a72'),('compound_inlet','V6 复合肥入口','#be501c'),('urea_inlet','V6 尿素入口','#6954a5')]:
    arr=[v for (m,mode,i),v in data.items() if m==label and mode=='on']
    hist=np.mean([100*np.histogram(v,bins=edges)[0]/len(v) for v in arr],axis=0)
    ax.stairs(hist,edges,color=color,label=title,lw=1.9)
    xs=[0,3,4,5,6,7]
    ys=[np.mean([np.mean(v[v>=x]) for v in arr]) for x in xs]
    bx.plot(range(6),ys,marker='o',color=color,lw=1.8)
ax.axvspan(0,5,color='#fbe8cf',alpha=.6,zorder=0)
ax.axvline(5,color='#ba6b28',ls='--')
ax.text(2.5,ax.get_ylim()[1]*.87,'低于 5 m/s',ha='center',color='#984615')
ax.legend(loc='upper left',bbox_to_anchor=(.27,1),frameon=False,fontsize=9)
ax.set(xlim=(0,18),xlabel='出盘三维速率 (m/s)',ylabel='每 0.5 m/s 区间占比 (%)')
bx.set(xticks=range(6),xticklabels=['全体','3','4','5','6','7'],xlabel='保留颗粒的最低速率 (m/s)',ylabel='保留组均速 (m/s)')
bx.axvline(3,ls='--',color='#839399',zorder=-1)
fig.text(.05,.035,'低速颗粒仍参与仿真。右图只改变统计范围，各入口均使用相同粒径和密度。',color='#536d80',fontsize=10)
fig.savefig(root/'comparison.png',dpi=135)
