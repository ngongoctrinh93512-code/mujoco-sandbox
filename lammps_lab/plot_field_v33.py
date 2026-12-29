"""Make paired maps from mean deposit mass. Requires matplotlib and Microsoft YaHei."""
from pathlib import Path
import numpy as np
import csv

BASE = Path(__file__).resolve().parent / 'local' / 't100s-v3.3' / '85mm' / 'field'
TARGET = 16.1
unit = (2000/3)/.5**2
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager as fm


font=fm.FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
bold=fm.FontProperties(fname='C:/Windows/Fonts/msyhbd.ttc')
mpl.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'savefig.dpi':175})
navy='#153348'; grey='#496273'; teal='#00786e'; red='#b34a2d'
colors=['#f6f7f5','#ceddf0','#77b5df','#15848b','#136955','#ecc151','#ed8947','#b84131','#862836']
cm=LinearSegmentedColormap.from_list('dose',colors)
versions = ('V31','V33')
G = []
with (BASE/'summary.csv').open(encoding='utf8') as f:
    flat = {r['version']:r for r in csv.DictReader(f) if r['scene']=='flat'}
stats = {k:[float(flat[v][k]) for v in versions] for k in ('crop_kg','ridge_kg','outside_kg','within_pct')}
for v in versions:
    grids = []
    for seed in range(42,47):
        with np.load(BASE/f'{v}_{seed}'/'flight.npz') as data:
            grids.append(data['grid'])
    G.append(np.mean(grids,axis=0)*unit)
fig=plt.figure(figsize=(13,8.65),facecolor='white')
def txt(x,y,t,size=11,color=navy,b=False,ha='left'):
    fig.text(x,y,t,fontproperties=bold if b else font,fontsize=size,ha=ha,va='center',color=color)
txt(.055,.95,'同田同航线，肥料落在哪里？',23,b=True)
txt(.946,.95,'T100S     /     V3.1   ×   V3.3',12,teal,True,'right')
txt(.055,.899,'80 × 60 米平田，三条田埂各宽 1 米   ·   10 趟跨埂往返   ·   相同排料 100.19 kg   ·   5 组配对均值',12,grey)
for i,name in enumerate(['V3.1   原始参数出射','V3.3   LAMMPS 盘内碰撞']):
    x0=.056+i*.475
    txt(x0,.838,name,15,navy if i==0 else teal,True)
    txt(x0+.415,.838,'作物区  %.2f kg'%stats['crop_kg'][i],11,grey,False,'right')
    a=fig.add_axes([x0,.298,.414,.512])
    im=a.imshow(G[i],origin='lower',extent=(-30,110,-30,90),interpolation='nearest',vmin=0,vmax=TARGET*2,cmap=cm)
    a.set_xlim(-10,90);a.set_ylim(-10,70);a.set_aspect('equal')
    a.add_patch(Rectangle((0,0),80,60,facecolor='none',edgecolor=navy,linewidth=1.2))
    for xx in [20,40,60]:
        for edge in (xx-.5,xx+.5):
            a.plot([edge]*2,[0,60],color=navy,lw=.65,ls=(0,(4,3)),alpha=.95)
    a.set_xticks([0,20,40,60,80]);a.set_yticks([0,15,30,45,60])
    a.tick_params(length=0,labelcolor=grey,pad=4,labelsize=9)
    for sp in a.spines.values():sp.set_edgecolor('#e2e9ee')
    for label,k,xx in [('田埂','ridge_kg',.0),('田外','outside_kg',.135),('达标面积占比','within_pct',.265)]:
        txt(x0+xx,.253,label,10.5,grey)
        txt(x0+xx,.211,'%.2f'%stats[k][i]+('%' if k.endswith('pct') else ' kg'),16,red if k=='outside_kg' else navy,True)
ax=fig.add_axes([.261,.128,.47,.018])
bar=fig.colorbar(im,cax=ax,orientation='horizontal',ticks=[0,8.05,16.1,24.15,32.2])
bar.ax.set_xticklabels(['0','8.05','16.1 目标','24.15','≥32.2'])
bar.ax.tick_params(labelsize=9,colors=grey,length=0,pad=4)
bar.outline.set_visible(False)
txt(.246,.137,'落地剂量（kg/亩）',10,grey,False,'right')
txt(.055,.041,'黑框为田界，双虚线为田埂。坐标单位为米。热图按五次落地质量取均值，达标面积按单次作物区剂量在目标 ±20% 内统计后取均值。',10,grey)
fig.savefig(BASE/'同田落点对照.png')
