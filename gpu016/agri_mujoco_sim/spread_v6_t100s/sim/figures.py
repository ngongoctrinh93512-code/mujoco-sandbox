from control import *
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'.mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.font_manager import fontManager
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fontManager.addfont(font)
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.titlelocation':'left','axes.titleweight':'bold','font.size':10})
def replay_figure(dest):
    u=pd.read_csv(dest/'summary.csv')
    u=u[u.trace.str.endswith('_supported')].sort_values(['fertilizer_assumed','h_median_m'])
    fig,axes=plt.subplots(1,len(u),figsize=(3.6*len(u)+1,5.2),layout='constrained',squeeze=False)
    for ax,r in zip(axes.ravel(),u.itertuples()):
        with np.load(dest/f'{r.trace}_{r.fertilizer_assumed}.npz') as a:
            z=a['supported_kg']*1000/DX**2
            x,y=a['xmin'],a['ymin'];ny,nx=z.shape
        ax.set_facecolor('#f1f3f4')
        im=ax.imshow(np.ma.masked_less(z,.01),origin='lower',extent=[x,x+nx*DX,y,y+ny*DX],
                     cmap='viridis',norm=LogNorm(.05,300),interpolation='nearest')
        t=pd.read_csv(ROOT/f'telemetry/replay/{r.trace}.csv')
        for i,j in spans((t.q_kg_s>0).to_numpy()):
            ax.plot(t.x_m.iloc[i:j],t.y_m.iloc[i:j],lw=.75,color='#fb603a')
        mat='尿素' if r.fertilizer_assumed=='urea' else '复合肥'
        ax.set_title(f'{r.h_median_m:g} m   /   {mat}假设\n覆盖 {r.supported_pct:.2f}% 出料质量',fontsize=11)
        ax.set_xlabel('相对东向距离 (m)');ax.set_ylabel('北向 (m)')
    fig.colorbar(im,ax=axes.ravel(),shrink=.72,label='模拟落地量 (g/m²)，对数色阶')
    fig.suptitle('10 Hz 实轨回放   /   橙线为出料航段，域外质量单列，图中无实测田界',fontsize=13)
    fig.savefig(dest/'replay.png',dpi=150);plt.close(fig)
if __name__=='__main__':
    w=pd.read_csv(OUT/'width.csv').query('rpm==900')
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for (f,d),g in w.groupby(['fertilizer','kg_mu']):
        c='#266d79' if f=='urea' else '#be5f26'
        lbl=('尿素' if f=='urea' else '复合肥')+f' {d} kg/亩'
        for a,k,title in zip(ax.ravel(),['width_m','blur_m','right_pct','cv30_spacing_m'],['单趟中间 90% 质量宽度（m）','两侧模糊带的平均宽度（m）','机体右侧质量（%）','交替航向 CV≤30% 连续最大间距（m）']):
            a.plot(g.height,g[k],marker='o' if d==20 else 's',color=c,ls='-' if d==20 else '--',label=lbl)
            a.set_xticks(CFG['height_m']);a.set_xlabel('离地高度（m）');a.set_title(title);a.grid(axis='y',alpha=.22)
    ax[0,0].legend(fontsize=8,frameon=False,ncol=2)
    fig.suptitle('离盘响应面与弹道联算   /   900 rpm，6 m/s，静风，按 5 m 行距给料',fontsize=14)
    fig.savefig(OUT/'height.png',dpi=150)
    u=pd.read_csv(OUT/'results.csv').query('train==0')
    fig,ax=plt.subplots(1,3,figsize=(12,5),layout='constrained',sharey=True)
    for a,k,t in zip(ax,['waste_pct','under50_pct','over150_pct'],['非作物区质量占比（%）','作物区低于半量的面积（%）','作物区超过 1.5 倍的面积（%）']):
        for policy,label,c in [('base','连续直飞','#9b9ea5'),('feedforward','前馈','#be5f26'),('ppo','PPO','#266d79')]:
            g=u[u.policy==policy].groupby('scene')[k].mean()
            a.scatter(g.values,np.arange(len(g)),s=30,c=c,label=label)
            a.set_yticks(np.arange(len(g)),[f'S{v:02d}' for v in g.index])
        a.grid(alpha=.2);a.set_title(t,fontsize=11)
    ax[0].legend(frameon=False,fontsize=8);ax[0].invert_yaxis()
    fig.suptitle('12 个留出样区   /   每个点为两种肥料、两种剂量和三档飞高的等权均值',fontsize=14)
    fig.savefig(OUT/'policy.png',dpi=150)
    import matplotlib.colors as colors
    from matplotlib.patches import Patch
    z=np.load(OUT/'S09.npz');m=z['mask']
    shades=['#ead9ad','#b6cca5','#33876c','#82b5c5','#d85246']
    legend=[Patch(color=c,label=label) for c,label in zip(shades,['< 50%','50%–80%','80%–120%','120%–150%','> 150%'])]
    legend.extend([Patch(color='#252934',label='田埂'),Patch(color='#ffb818',label='出料轨迹')])
    for dose in CFG['dose_kg_mu']:
        fig,axes=plt.subplots(3,3,figsize=(13,11))
        for row,(policy,label) in enumerate([('base','连续直飞'),('feedforward','前馈'),('ppo','PPO')]):
            for col,h in enumerate(CFG['height_m']):
                ax=axes[row,col]
                key=f'{policy}_{dose}_{h:g}'
                dose_ratio=z['dose_'+key]
                src=z['src_'+key]
                r=u[(u.policy==policy)&(u.scene==9)&(u.kg_mu==dose)&(u.height==h)&(u.fertilizer=='compound')].iloc[0]
                ax.imshow(np.where(m>0,1,np.nan),cmap=colors.ListedColormap(['#caccce']),interpolation='nearest')
                ax.imshow(np.where(m==1,dose_ratio,np.nan),cmap=colors.ListedColormap(shades),
                          norm=colors.BoundaryNorm([0,.5,.8,1.2,1.50000001,1000],5),interpolation='nearest')
                ax.imshow(np.where(m==2,1,np.nan),cmap=colors.ListedColormap(['#252934']),interpolation='nearest')
                ax.imshow(np.where(src>1e-6,1,np.nan),cmap=colors.ListedColormap(['#ffb818']),interpolation='nearest',alpha=.8)
                ax.set_xlim(PAD-24,m.shape[1]-PAD+24);ax.set_ylim(m.shape[0]-PAD+24,PAD-24)
                ax.set_title(f'{label} · {h:g} m · {r.rpm:g} rpm   /   非作物区 {r.waste_pct:.1f}%',fontsize=11)
                ax.axis('off')
        fig.suptitle(f'S09   /   复合肥假设，{dose} kg/亩，静风，按目标剂量着色',fontsize=15,y=.98)
        fig.legend(handles=legend,loc='lower center',ncol=7,frameon=False,bbox_to_anchor=(.5,.015))
        fig.tight_layout(rect=(.01,.05,.99,.95))
        fig.savefig(OUT/f'S09_{dose}.png',dpi=150)
        plt.close(fig)
