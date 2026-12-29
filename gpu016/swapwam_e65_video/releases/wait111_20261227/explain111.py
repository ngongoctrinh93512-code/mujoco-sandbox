import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Hiragino Sans GB','axes.unicode_minus':False,'font.size':12})
s=pd.concat([pd.read_csv(f'base/examples111_{h}.csv') for h in [14,16]],ignore_index=True)
ids=['R2685526252','R2736796899','R2196200444']
paper='#fbfaf6';ink='#172f43';sub='#475c66'
fig,axs=plt.subplots(1,3,figsize=(14,5.8));fig.set_facecolor(paper)
fig.subplots_adjust(left=.056,right=.975,bottom=.25,top=.69,wspace=.22)
fig.text(.053,.884,'卸载前，竹捆何时碰到地面？',fontsize=23,color=ink)
fig.text(.055,.802,'三架原先等待消摆时提前接触的模拟任务   /   以进入等待阶段为零秒   /   纵轴为竹捆中心竖直速度（米/秒）',fontsize=13,color=sub)
for ax,i in zip(axs,ids):
    ax.set_facecolor(paper);ax.spines[:].set_visible(False);ax.grid(axis='y',color='#d9dedd',lw=.8)
    ax.set_title(i,loc='left',color=ink,pad=10)
    for a,label,col in [('pace','E110','#be6b20'),('wait','E111','#007869')]:
        q=s[(s.case==i)&(s.arm==a)];r=q[q.onset==1].iloc[0]
        u=q[q.descend==1].iloc[0]
        assert abs(q[q.onset==1].sec.iloc[0]-r.sec)<1e-8
        p=q[q.sec<=r.sec];ax.plot(p.sec,p.speed_z,label=label,c=col,lw=2.6)
        ax.axvline(u.sec,color=col,ls='--',lw=1.2)
        ax.scatter(r.sec,r.speed_z,s=70,facecolors=col,edgecolors=paper,zorder=3)
        ax.annotate(f'{abs(r.speed_z):.2f}',(r.sec,r.speed_z),xytext=(17 if a=='pace' else 0, -14 if a=='pace' else 12),textcoords='offset points',ha='center',fontsize=12,color=col)
    ax.set_xlim(0,4.1);ax.set_xticks([0,1,2,3,4],['0','1','2','3','4 秒']);ax.set_ylim(-3.05,1.25);ax.tick_params(length=0,pad=5,labelcolor=sub)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.974,.95),ncol=2,frameon=False)
fig.text(.055,.118,'虚线为进入卸载下降阶段的时刻，圆点为首次接触，数字为接触时竖直速度的绝对值。负值表示向下。',fontsize=12,color=ink)
fig.text(.055,.058,'MuJoCo 模拟接触记录，物理步长 2 毫秒。曲线每 20 毫秒采样，并保留事件时刻。真实竹捆的接触速度尚未测得。',fontsize=11,color=sub)
fig.savefig('卸载前首次接触.png',dpi=155);fig.savefig('preview.png',dpi=80)
