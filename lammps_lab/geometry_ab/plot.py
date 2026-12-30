"""Render the actual sections and measured means without importing the DEM runtime."""
from pathlib import Path
import json
import csv
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, Rectangle

root=Path(__file__).resolve().parent
font=Path('C:/Windows/Fonts/msyh.ttc')
if font.exists():
    fm.fontManager.addfont(str(font))
    plt.rcParams['font.family']=fm.FontProperties(fname=str(font)).get_name()
else:
    plt.rcParams['font.family']=['Noto Sans CJK SC','sans-serif']
plt.rcParams['axes.unicode_minus']=False
fig=plt.figure(figsize=(12,7.15),facecolor='#f4f7fb')
navy='#122f45'
dim='#476077'
off='#50769c'
on='#008478'
def label(x,y,t,size=12,color=navy,ha='left',weight='normal'):
    fig.text(x,y,t,fontsize=size,color=color,ha=ha,va='center',weight=weight)
label(.04,.938,'更换导片后，颗粒互撞对出盘均速的影响反转',20,weight='bold')
label(.04,.87,'LAMMPS   /   1,000 rpm     ·     0.55 kg/s     ·     2.5 mm     ·     3 组初始条件等权平均',11,dim)
label(.04,.793,'甩盘结构（俯视）',11,dim)
label(.355,.793,'出盘均速  /  m/s',11,dim)
label(.855,.793,'开启互撞后',11,dim,ha='center')
rows={r['case']:r for r in csv.DictReader((root/'means.csv').open())}
geos=json.loads((root/'sections.json').read_text())
for j,(c,name,note) in enumerate([('original','原 V3.4 结构','220 mm · 两组镂空导片'),('rails','只换 V6 导片','220 mm · 三组导轨'),('v6','V6 候选结构','230 mm · 三组导轨')]):
    top=.757-j*.207
    y=top-.095
    fig.add_artist(Rectangle((.032,top-.19),.936,.19,facecolor='white',edgecolor='none',zorder=-1))
    a=fig.add_axes([.039,y-.084,.102,.168]);a.set(xlim=(-.121,.121),ylim=(-.121,.121),aspect='equal');a.axis('off')
    geo=geos[c]
    a.add_patch(Circle((0,0),geo["radius"],facecolor='#eff5fa',edgecolor='#7492a9',linewidth=1))
    a.add_patch(Circle((0,0),geo["hub_radius"],facecolor='#95abbc'))
    for x0,y0,dx,dy,_,z in geo["lines"]:
        a.plot([x0,x0+dx],[y0,y0+dy],color=navy if not z else '#df7c24',lw=1.65 if c=='original' else 2.)
    label(.155,y+.026,name,13,weight='bold');label(.155,y-.025,note,10,dim)
    r=rows[c]
    for i,(key,title,color) in enumerate([('off','关',off),('on','开',on)]):
        yc=y+(.036 if not i else -.036)
        label(.348,yc,title,10,dim)
        length=float(r[key+'_mean_ms'])*.029
        fig.add_artist(Rectangle((.377,yc-.018),length,.036,facecolor=color,edgecolor='none'))
        label(.386+length,yc,format(float(r[key+'_mean_ms']),'.2f'),11,color,weight='bold')
    val=float(r["change_pct"])
    label(.855,y+.018,f'{val:+.1f}%',16,'#a95416' if val>0 else on,'center','bold')
    label(.855,y-.028,f'{float(r["delta_ms"]):+.2f} m/s',10,dim,'center')
label(.04,.091,'每组 10,084 颗。开关互撞复用相同进料位置和时刻，统计首次越过盘缘的三维速率。橙色段为下部镂空。',10,dim)
label(.04,.047,'沿用 85 mm 上边界。V3.4 来自 T70P 实拍原型，V6 为 T100S 候选几何。两版均未用实机出盘测速标定。',10,dim)
fig.savefig(root/'comparison.png',dpi=150)
