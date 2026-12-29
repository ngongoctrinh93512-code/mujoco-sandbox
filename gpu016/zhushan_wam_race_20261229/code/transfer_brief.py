"""One-page research brief from the locked independent and paired scores."""
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import pandas as pd,numpy as np
from pathlib import Path
for name,f in [('zh','STHeiti Light.ttc'),('zb','STHeiti Medium.ttc'),('en','Supplemental/Arial.ttf'),('eb','Supplemental/Arial Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(name,'/System/Library/Fonts/'+f,subfontIndex=int(name[0]=='z')))
W,H=A4
P=Path('transfer')
C=Canvas('transfer/WAM跨场地复测.pdf',pagesize=A4)
C.setTitle('竹山吊运 | WAM 跨场地与用电复测')
ink='#152E3C';gray='#475D70';teal='#007362';faint='#E3EFED';red='#A44628';pale='#EDF3F5'
def text(x,y,string,size=10,b=False,c=ink,align='left',en=False):
    string=str(string)
    f=('eb' if b else 'en') if en else ('zb' if b else 'zh')
    w=pdfmetrics.stringWidth(string,f,size)
    if align=='right':x-=w
    if align=='center':x-=w/2
    assert x>=0 and x+w<W,(string,x+w)
    C.setFont(f,size);C.setFillColor(HexColor(c));C.drawString(x,H-y,string)
def rect(x,y,w,h,c):
    C.setFillColor(HexColor(c));C.rect(x,H-y-h,w,h,stroke=0,fill=1)
def line(y):rect(34,y,W-68,.65,'#CCDADF')
def num(z):return '0.00' if abs(z)<.0001 else f'{z:+.2f}'
def head(n,label):
    rect(34,29,4,12,teal)
    text(46,40,'竹山吊运研究    /    '+label,10,True,teal)
    text(W-34,40,'2026.12.29    /    0%d'%n,10,True,gray,'right',True)
def note(y,s):
    assert pdfmetrics.stringWidth(s,'zh',9.8)<525,s
    text(34,y,s,9.8,False,gray)
def cell(x,y,t,sz=10,b=False,c=ink):
    text(x,y,t,sz,b,c,'right',True)
def table(y,d,rows,n):
    rect(34,y,527,21,pale)
    for x,z in [(43,'方法'),(303,'净收益（元/小时）'),(398,'安全通过'),(459,'碰撞'),(551,'WAM 收益差')]:
        text(x,y+14,z,9,True,gray,'left' if x==43 else 'right')
    ref=d.loc['power/5B_full']
    for i,(k,desc) in enumerate(rows):
        r=d.loc[k];a=k=='power/5B_full';sy=y+21+i*23
        if a:rect(34,sy,527,23,faint)
        c=teal if a else ink
        text(43,sy+15,desc,10,a,c)
        cell(303,sy+15,f'{r.net:.2f}',10,a,c)
        cell(398,sy+15,f'{int(r.safe)} / {n}',10,a,c)
        cell(459,sy+15,int(r.contact),10,a,c)
        cell(551,sy+15,'-' if a else num(ref.net-r.net),10,True,teal if ref.net>=r.net else red)
        line(sy+23)
def headline(x,y,s):text(x,y,s,13,True)
def board(k):return pd.read_csv(P/(k+'_board.csv')).set_index('method')
d=board('power');old=board('fresh16');base='power/5B_full'
a=d.loc[base];prior=old.loc[base]
r=d.drop(index=base);close=r.iloc[0];legacy=old[old.index.str.startswith('legacy/')]
won=(r.advantage.gt(0)&r.safety_gap.ge(0)&r.contact_gap.le(0)).sum()
top='完整 WAM 在本轮同场复测中取得最高平均收益' if a.net>close.net else '完整 WAM 仍未超过本轮全部对照'
head(1,'五组独立扰动下的模拟收益与安全')
text(34,77,top,20,True)
note(100,'六场地各五块电池，重复五组。每块电池等权，安全不合格的运量计零，成本和时间保留。')
line(118)
for j,(title,val,sub) in enumerate([('完整 WAM 的平均净收益',f'{a.net:.2f}','元/小时，模拟器方案 A'),('安全检查',f'{int(a.safe)} / 150',f'碰撞 {int(a.contact)} 次，最低剩余电量 {a.worst_soc:.1f}%'),('同时满足三项要求',f'{won} / {len(r)}','收益较高、通过不少、碰撞不多')]):
    x=34+j*178;text(x,140,title,10,True,gray)
    text(x,171,val,24,True,teal,en=True);text(x,190,sub,9,False,gray)
line(207)
headline(34,233,'同一调载规则下，完整 WAM 收益最高，仍低于旧的末圈加重策略')
note(251,'最后一列为新版完整 WAM 减对应方法。末圈加重的完整、单帧和错配视频均为 94.87 元/小时。')
table(264,d,[(base,'完整 5B WAM'),('power/sensors','仅传感器'),('power/M3_RGB1f_full','单帧小模型'),('power/M1_WAM_Full17f_full','小型视频模型'),('power/5B_single','5B 只看单帧'),('power/5B_zero','5B 遮挡视频'),('power/5B_swap','5B 换成其他场地画面'),('split/5B_full','完整 WAM，单独用传感器估电'),('terminal/sensors','末圈加重，纯传感器'),('terminal/5B_full','末圈加重，完整 5B WAM')],150)
x=d.loc['power/sensors'];z=d.loc['power/5B_swap']
note(537,f'对比纯传感器，完整 WAM 在 {int(x.different)} 个工况改变动作，五组中 {int(x.draw_wins)} 胜 {int(x.draw_losses)} 负，收益差为 {num(x.advantage)} 元/小时。')
note(555,f'按六个场地重抽样，收益差的描述性 95% 区间为 [{x.lo:.2f}, {x.hi:.2f}]。与错配画面相比有 {int(z.different)} 个工况动作不同。')
headline(34,588,'原有 16 种系统只在第一组同场复跑')
table(602,old,[(base,'完整 5B WAM'),('legacy/god_view_oracle','提前看到地形的参考方法'),('legacy/wam_dit5b_545full_zero_mem','原 5B WAM，无历史记忆'),('legacy/pi_rl_wam_dit5b','原 5B 强化学习直接输出动作')],30)
nw=sum((legacy.advantage>0)&(legacy.safety_gap>=0)&(legacy.contact_gap<=0))
note(738,f'第一组按三项要求胜过 {nw}/16 个旧系统。第一组已含在上述五组中。地形前视方法额外获得真实地形信息。')
note(757,'跨场地版每场仅用一次标准模拟试飞。旧系统与新方法的差距包含控制器改动，不能全归因于 5B。')
line(782)
text(34,801,'仅供模拟研究。未检验真实飞手、实飞条件或新地区的作业效果。',9,True,teal)
C.showPage()
head(2,'故障复现与模型诊断')
text(34,78,'电量不足时，减载能否保住整块电池的收益？',19,True)
note(102,'先在七组扰动中复现失败，再对原有工况做减载复验。下面三行共用同样的 210 个工况，仅用于开发诊断。')
line(120)
hist=board('terminal');trial=board('reserve_dev')
for i,(df,k,lab) in enumerate([(hist,'terminal/5B_full','末圈允许加重'),(hist,'pooled/5B_full','维持初始载重'),(trial,'reserve/5B_full','电量吃紧时减载')]):
    u=df.loc[k];y=146+i*43
    text(34,y,lab,10,True)
    rect(140,y-10,255,10,pale);rect(140,y-10,255*u.net/100,10,teal if i==2 else '#648998')
    cell(448,y,f'{u.net:.2f}',11,True);cell(552,y,f'{int(u.safe)} / 210',11,True)
    text(140,y+14,('加重 60 次，出现 4 次低电量迫降','仍有 3 次低电量迫降','减载 65 次，未出现低电量迫降')[i],8.5,False,gray)
note(277,'横条从零起算，右侧依次为元/小时、安全通过次数。减载后传感器仍有 93.67 元/小时，比 WAM 多 0.14。')
line(294)
headline(34,320,'第一轮跨场地评估记录了失败，后续修改均另行检验')
note(342,'在 14 个训练场地用 924 条带结果的模拟记录拟合耗电、用时、净空和风险。六个目标场地不提供历史收益。')
note(360,'首个预定方案只有 28/30 次合格，平均 58.69 元/小时。允许逐圈自由改载后，4 次低电量迫降把收益拖到')
note(378,'53.44 元/小时。改为只允许末圈加重后，七组复测仍有一次因加重而新增的迫降。')
note(396,f'第 1 页的新策略会检查剩余电量和既往耗电，再决定是否调整。在 150 个工况中加重 {int(a.more)} 次，减载 {int(a.less)} 次。')
headline(34,434,'视频提供的信息是否可靠')
err=pd.read_csv(P/'error_table.csv').set_index('mode')
rect(34,451,527,21,pale)
for x,s in [(42,'输入'),(250,'耗电误差（百分点）'),(350,'时间误差（秒）'),(448,'净空误差（米）'),(552,'摆角误差（度）')]:
    text(x,465,s,8.7,True,gray,'left' if x==42 else 'right')
for i,(k,lab) in enumerate([('5B_full','完整 5B WAM'),('sensors','仅传感器'),('5B_zero','遮挡视频'),('5B_swap','错配画面')]):
    u=err.loc[k];y=488+i*23;text(42,y,lab,10,i==0)
    for x,b in zip([250,350,448,552],['drop_abs','sec_abs','clear_abs','swing_abs']):cell(x,y,f'{u[b]:.3f}')
    line(y+8)
note(586,'平均绝对误差越小越好。净空和摆角用全部 450 条记录，按圈分摊的耗电与时间只在 428 条合格记录估算。')
note(604,'视频改善了部分预测，但换错画面后净空误差还会下降。目前无法证明正确视频是收益提高的主要原因。')
headline(34,646,'2.31 元/小时的差距主要来自哪一步')
note(668,'旧策略维持载重时，新版有 40 次减载 6 公斤。两者都通过检查，新版少运 240 公斤，单这一项就拉低')
note(686,'均值 1.81 元/小时，占差距的 78%。新版把落地电量不超过 19% 的次数从 4 次降至 1 次。')
note(704,'本次沿用已有 5B 权重，重新拟合决策层。六个场地曾参与调试，更换扰动没有增加新场地。')
note(722,'首轮、七组开发复测和五组新检验的随机种子不同。请按同组对照判断收益差。')
line(757)
text(34,780,'核验资料',10,True,teal)
text(96,780,'power_board.csv    /    fresh16_board.csv    /    error_table.csv    /    replay_transfer.sh',9,False,gray,en=True)
C.showPage();C.save()
