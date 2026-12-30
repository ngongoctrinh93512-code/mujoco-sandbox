from .data import root, np, pd, ZipFile, BytesIO
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.unicode_minus':False,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b8c9d3','text.color':'#19364b',
 'xtick.color':'#4d6575','ytick.color':'#4d6575','axes.labelcolor':'#4d6575'})
with ZipFile(root/'runs.zip') as z:
    arrays=[np.vstack([np.loadtxt(BytesIO(z.read(f'{m}_{s}.feed'))) for s in (9775,10076,10377)]) for m in (0,1)]
native=np.vstack(arrays)
local=np.vstack([np.load(root.parent/'runs'/f'v6_{i}_2us_on.npz')['xyz'] for i in range(3)])
g=[]
for name,pos in [('V6 urea',arrays[0][:,1:3]),('V6 compound',arrays[1][:,1:3]),('V6 both',native[:,1:3]),('LAMMPS',local[:,:2])]:
    g.append(dict(inlet=name,n=len(pos),negative_x=int(sum(pos[:,0]<0)),negative_x_pct=100*np.mean(pos[:,0]<0),outer_pct=100*np.mean(np.linalg.norm(pos,axis=1)>=.045)))
pd.DataFrame(g).to_csv(root/'inlet.csv',index=False,lineterminator='\n')
s=pd.read_csv(root/'summary.csv').set_index('variant')
f,axes=plt.subplots(1,3,figsize=(13.5,5.4),gridspec_kw={'width_ratios':[1,1,1.6]})
f.subplots_adjust(left=.036,right=.968,top=.718,bottom=.20,wspace=.20)
f.text(.042,.884,'投料集中在哪一侧，会改变多少颗粒被导片推到',fontsize=18,weight='bold')
f.text(.043,.806,'1000 rpm   /   0.55 kg/s   /   粒径 2.5 mm   /   开启颗粒互撞   /   左侧两图为实际投入的颗粒中心位置',color='#536d80',fontsize=10.5)
for ax,xy,name,color in zip(axes[:2],[native[:,1:3],local[:,:2]],['V6 原始入口','本地 LAMMPS 入口'],['#b84513','#006b62']):
    r=np.arange(-54,55,3)
    h=np.histogram2d(*(xy*1000).T,bins=r)[0]*100/len(xy)
    cmap=LinearSegmentedColormap.from_list('mass',['#ffffff',color])
    ax.imshow(h.T,origin='lower',cmap=cmap,vmin=0,vmax=.42,extent=[-54,54,-54,54],interpolation='nearest')
    ax.add_patch(plt.Circle((0,0),52,fill=False,ec='#637a88',lw=1))
    ax.add_patch(plt.Circle((0,0),7,fc='#d9e2e6',ec='#637a88',lw=1))
    ax.axvline(0,ls='--',color='#385063',lw=.8)
    ax.axis('off')
    ax.set_title(name,fontsize=12,pad=7)
    ax.text(.5,-.10,f'负 x 半区占 {100*np.mean(xy[:,0]<0):.2f}%',transform=ax.transAxes,ha='center',color=color,fontsize=11,weight='bold')
ax=axes[2]
labels=['V6 原始','只分散方位角','只设竖直落料','只均匀分布位置','位置和初速度都改']
cases=['baseline','angle','straight','area','combined']
vals=s.loc[cases,'slow_pct'].to_numpy()
cs=['#ba4c1d']+['#476984']*3+['#00776e']
ax.barh(np.arange(5),vals,height=.53,color=cs)
ax.invert_yaxis()
ax.set_xlim(-20,35)
ax.set_xticks([0,10,20,30])
ax.set_yticks([])
ax.spines['left'].set_visible(False)
ax.set_title('V6 内部对照  ·  低于 5 m/s 的出盘颗粒占比',fontsize=11,pad=12)
for i,(v,l) in enumerate(zip(vals,labels)):
    ax.text(-1,i,l,ha='right',va='center')
    ax.text(v+.9,i,f'{v:.2f}%',va='center',color=cs[i],weight='bold')
ax.axvline(0,color='#bac8ce',lw=.8)
f.text(.043,.044,'入口图按 3 mm 方格统计，颜色越深表示投料越集中。右图每组为六次试算的平均值，竖直落料速度为 1.5 m/s。位置均匀化仅用于模型诊断。',color='#536d80')
f.savefig(root/'inlet.png',dpi=132)
