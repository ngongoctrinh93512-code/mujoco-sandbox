"""Summarize mapped candidate sites and necessary constraints, not a route recommendation."""
from candidates import HERE, xy, geo, pd, np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource,LinearSegmentedColormap
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
mpl.rcParams.update({'font.family':'WenQuanYi Micro Hei','font.size':10,'text.color':'#16394a',
                     'axes.labelcolor':'#476271','xtick.color':'#587181','ytick.color':'#587181',
                     'pdf.fonttype':42,'axes.unicode_minus':False})
a=pd.read_csv(HERE/'site_candidates.csv')
real=pd.read_csv(HERE/'score.csv').iloc[0]
p=pd.read_csv(HERE/'site_conflicts.csv')
g=pd.read_csv(HERE/'site_envelope.csv')
grid=np.load(HERE/'site_grid.npz')['road']
r=a.iloc[0]
x,y=xy(r.far_lon,r.far_lat)
u=np.linspace(-840,840,421)
xx,yy=np.meshgrid(u,u[::-1])
z,s,b=geo(xx+x,yy+y)
cmap=LinearSegmentedColormap.from_list('relief',['#cfddde','#d6e3dc','#eee9d7','#f3e6d5'])
hill=LightSource(azdeg=315,altdeg=50).shade(z,cmap=cmap,vert_exag=.9,dx=4,dy=4,blend_mode='soft')
fig=plt.figure(figsize=(13.5,7.75))
ax=fig.add_axes([.035,.144,.435,.758])
ax.imshow(hill,extent=(-840,840,-840,840))
ax.contour(xx,yy,z,levels=np.arange(650,1200,50),colors='#606957',linewidths=.5,alpha=.34)
ax.contour(np.arange(-839.5,840),np.arange(839.5,-840,-1),grid>0,levels=[.5],colors='#384b53',linewidths=.75,alpha=.68)
ax.add_patch(Circle((0,0),800,ec='#6c8282',lw=1,ls='--',fc='none'))
ax.add_patch(Circle((0,0),60,ec='#6c8282',lw=1,ls='--',fc='none'))
teal='#007d75'; coral='#cf5035';ink='#173645';blue='#3d78a8'
for color,t in [(teal,False),(coral,True)]:
    d=a[(p.excess_over_40_m>0)==t]
    ax.scatter(d.east_m,d.north_m,s=21,color=color,edgecolor='white',lw=.55,zorder=5)
for _,q in a[a.record_id.notna()].iterrows():
    k=int(q.record_id[-1])
    off={1:(-3,16),2:(22,7),3:(22,7),4:(0,18),5:(16,11),6:(-17,9)}[k]
    ax.scatter(q.east_m,q.north_m,s=70,facecolor='none',edgecolor=ink,lw=1.2,zorder=7)
    ax.annotate('C'+str(k),(q.east_m,q.north_m),xytext=off,textcoords='offset points',ha='center',va='center',fontsize=10,
                bbox=dict(boxstyle='round,pad=.18',fc=ink,ec='none'),color='white',zorder=8)
ax.scatter(0,0,s=100,marker='D',color=ink,ec='white',zorder=6)
ax.text(37,0,'B  采伐点',va='center',fontsize=11,weight='bold',zorder=6)
ax.scatter(real.A_east,real.A_north,s=200,marker='*',color='#fdce42',ec=ink,lw=.9,zorder=9)
ax.annotate('真实 A',(real.A_east,real.A_north),xytext=(11,8),textcoords='offset points',fontsize=11,weight='bold',zorder=8)
ax.plot([-775,-575],[-755,-755],color=ink,lw=2);ax.text(-675,-720,'200 m',ha='center',size=9)
ax.text(-758,710,'N',ha='center',weight='bold')
ax.annotate('',xy=(-758,695),xytext=(-758,625),arrowprops=dict(arrowstyle='-|>',lw=1.2,color=ink))
ax.set_xlim(-840,840);ax.set_ylim(-840,840);ax.set_axis_off()
fig.text(.035,.938,'A   屏山样区  /  固定 B 后生成的 172 个道路候选点',size=14,weight='bold')
ax.legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=txt) for c,txt in [(teal,'未发现冲突  104'),(coral,'存在冲突  68')]]+[Line2D([],[],color='#384b53',lw=1,label='道路分类')],loc='upper center',bbox_to_anchor=(.5,-.005),ncol=3,frameon=False)
def axes(rect):
    ax=fig.add_axes(rect)
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color('#ced8db')
    ax.tick_params(length=0,pad=5)
    ax.grid(axis='y',color='#dbe3e4',lw=.6)
    ax.set_axisbelow(True)
    return ax
fig.text(.53,.938,'B   C1 返程  /  两个位置的高度要求冲突',size=14,weight='bold')
ax=axes([.565,.599,.395,.269])
s=np.linspace(180,340,241)
h=geo(x+r.east_m*(1-s/r.range_m),y+r.north_m*(1-s/r.range_m))[0]
ax.fill_between(s,h,925,color='#dce4d9')
ax.plot(s,h,color='#708671',lw=1.2)
ax.fill_between(s,h+17.5,h+40,color='#a6d8cd',alpha=.65)
w=p.iloc[0]
hs,ls=w.high_s_m,w.low_s_m
hz=w.high_z_m+17.5;lz=w.low_z_m+40
ax.plot([hs,ls],[hz,lz+w.excess_over_40_m],color=coral,lw=2)
ax.plot([ls,ls],[lz,lz+w.excess_over_40_m],color=coral,lw=1.5,ls='--')
ax.scatter([hs,ls],[hz,lz],s=36,color=coral,edgecolor='white',zorder=4)
ax.annotate('下降速率上限',(270,1056),xytext=(255,1093),ha='center',color=coral,arrowprops=dict(arrowstyle='-',color=coral))
ax.annotate('差 15.8 m',(ls,1024),xytext=(218,1042),ha='center',color=coral,arrowprops=dict(arrowstyle='-',color=coral))
ax.text(306,1081,'高度带',color=teal,ha='center',fontsize=10)
ax.text(303,1000,'裸地 DEM',color='#50604e',ha='center')
ax.set(xlim=(340,180),ylim=(925,1110),yticks=[950,1000,1050,1100],xlabel='距 C1 的沿线距离（m，返程从左向右）',ylabel='高程（m）')
fig.text(.53,.485,'C   直线恒速假设  /  未发现冲突的比例',size=14,weight='bold')
ax=axes([.565,.171,.395,.25])
for i,(name,f) in enumerate([('屏山候选',g),('复验端点',pd.read_csv(HERE/'observed_endpoint_envelope.csv').iloc[1:])]):
    for k,v in enumerate([6,12.5]):
        vals=np.array([(f[f'cap{cap}_v{v}_b0']=='possible').mean()*100 for cap in (30,40,55)])
        dx=np.arange(3)*1.65+i*.64+k*.29
        bars=ax.bar(dx,vals,width=.26,color=[teal,blue][i],alpha=[1,.47][k],label=f'{name} · {v} m/s')
        ax.bar_label(bars,fmt='%.0f',padding=2,size=9)
ax.set_xticks(np.arange(3)*1.65+.465,['30 m','40 m','55 m'])
ax.set(ylim=(0,118),yticks=[0,25,50,75,100],ylabel='比例（%）')
ax.legend(frameon=False,ncol=2,fontsize=9,loc='upper center',bbox_to_anchor=(.5,-.115))
fig.text(.035,.028,'A、B 图采用 6 m/s、裸地以上 17.5–40 m，C 图改变高度上限。仅比较离散直线巡航段，未验证林冠净空和起降条件。',size=10,color='#536e78')
fig.savefig(HERE/'Road_feasibility.png',dpi=185)
fig.savefig(HERE/'Road_feasibility.pdf')
fig.savefig(HERE/'preview.png',dpi=87)
