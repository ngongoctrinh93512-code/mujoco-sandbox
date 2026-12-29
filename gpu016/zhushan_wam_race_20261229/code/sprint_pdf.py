"""Two-page research brief from the locked independent and paired scores."""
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
P=Path('sprint')
C=Canvas('sprint/WAM速度高度与困难场地复验.pdf',pagesize=A4)
C.setTitle('竹山吊运 | WAM 速度、高度与困难场地复验')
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
def read(k):
    return pd.read_csv(P/(k+'.csv')).set_index('method')
k='learned/5B_full'
a,b,c,d=map(read,('six','twenty','shared','first'))
def title(y,t):text(34,y,t,13,True)
def row(y,vals,em=False):
    if em:rect(34,y-15,527,22,faint)
    text(42,y,vals[0],10,em,teal if em else ink)
    for i,(pos,val) in enumerate(zip([266,350,454,551],vals[1:])):
        if isinstance(val,str):text(pos,y,val,9.5,True,gray,'right')
        else:cell(pos,y,f'{val:.2f}',10,em,teal if em else ink)
    line(y+7)
def footer(t):
    line(772);text(34,795,t,9,True,gray)
    C.showPage()
head(1,'三组新扰动下的同场比较')
text(34,79,'WAM 提高了收益，仍未超过全部对照',22,True)
note(104,'同种子、同风况和相同安全判定。按每块电池的净收益率等权平均，安全不合格时运输收入归零。')
line(121)
for x,l,v,t in [(34,'六场地平均净收益','106.36','元/小时，90 次均合格'),(214,'二十场地原始测试','180 / 216','通过次数，碰撞 9 次'),(393,'三处改用单圈方案后','207 / 216','事后复验，碰撞 0 次')]:
    text(x,143,l,10,True,gray);text(x,175,v,24,True,teal,en=True);text(x,193,t,9,False,gray)
line(210)
title(236,'六场地距第一名还差 2.56 元/小时，二十场地差 0.90 元/小时')
note(256,'同一行内分别列原有六场地与全部二十场地的结果。最后一列是统一替换三处困难场地方案后的复算。')
rect(34,270,527,22,pale)
row(285,['方法','六场地收益','二十场地收益','原始通过次数','事后复算收益'])
for i,(lab,m) in enumerate([('按历史平均收益选择','static/Mean'),('小型视频模型，固定载重','static/M1_WAM_Full17f_full'),('完整 WAM，固定载重','static/5B_full'),('完整 WAM，逐圈调整',k),('仅传感器，逐圈调整','learned/sensors'),('上轮有本场校准的 WAM','prior/5B_full')]):
    row(308+23*i,[lab,a.loc[m].net,b.loc[m].net,str(int(b.loc[m].safe))+' / 216',c.loc[m].net],m==k)
note(454,'新 WAM 在六场地胜过 98 个对照中的 91 个，在二十场地胜过 34 个对照中的 24 个。多个配置动作相同。')
note(472,'第一组另跑了原有 16 个系统。WAM 为 110.16 元/小时，原系统最高为可提前看到地形的 63.46 元/小时。')
title(504,'未追回的收益主要损失在哪里')
note(525,'六场地以历史平均收益规则为参照。WAM 的初始方案少赚 1.18 元/小时，逐圈调整又少赚 1.38 元/小时。')
for j,(s,v) in enumerate([('初始选择',-1.182),('29 次加重',.481),('31 次减载',-1.862)]):
    y=552+28*j
    text(43,y,s,10,True);rect(350,y-13,1,19,gray);rect(350+min(0,v)*106,y-9,abs(v)*106,8,red if v<0 else teal)
    cell(549,y,num(v),11,True,red if v<0 else teal)
note(638,'条形为各项对全部 90 次均值的贡献。与固定载重相比，动态调整仅将落地电量不超过 19% 从 3 次减到 2 次。')
title(673,'只给一次标准试飞时，视频的优势有多大')
note(694,'另外 14 个场地提供训练记录。完整 WAM 六场地收益为 104.03，纯传感器为 103.74，换错视频为 103.69。')
note(713,'优于同规则的六个输入对照，但相对传感器仅多 0.29 元/小时。六场地配对检验 p=0.50，结论仍不稳定。')
note(732,'模型沿用已有 5B 权重，新增候选方案、动作收益估计和逐圈策略。收益差包括控制方案和校准数据的影响。')
footer('以上均为模拟结果。测试场地在开发阶段已知，重复试验只更新扰动，未检验新地区或真实飞手。')
head(2,'四个困难场地的失败复验')
text(34,79,'三处避免了失败，单圈作业仍然亏损',21,True)
note(104,'原始测试中，四个场地共 36 次不合格。保留原始成绩，另用 81 次仿真排查原因，再独立测试两档载重。')
line(123)
title(150,'先用新种子检验，再回到原来的同一批工况')
note(171,'每处各 9 个新工况。78 公斤为事先指定的主方案，86 公斤为额外对照。最后一列使用原测试的 9 个种子。')
r=pd.read_csv(P/'recovery_by_site.csv').set_index(['site','i'])
q=pd.read_csv(P/'shared_cases.csv').groupby('site').net.mean()
rect(34,185,527,22,pale)
row(200,['场地与原始问题','78 公斤','86 公斤','新种子收益','原种子收益'])
for ind,(s,name) in enumerate([('A0058_S0132','触发限高'),('A0060_S0030','触发限高'),('A0060_S0047','发生碰撞')]):
    x=r.loc[(s,0)];u=r.loc[(s,1)]
    row(223+ind*24,[s+'    '+name,str(int(x.safe))+' / 9',str(int(u.safe))+' / 9',x.net,q[s]])
note(303,'两列收益均用 78 公斤方案，单位为元/小时。减速并在一圈后换电可降低风险，但单圈运费不足以覆盖成本。')
note(322,'在原种子复验中，35 个配置共用相同处理。完整 WAM 的收益由 51.02 升至 60.67，第一名升至 61.57。')
title(359,'剩余一处卡在降落阶段')
note(380,'A0023_S0006 进入降落流程时仍有 41% 至 71% 电量。即使完成一圈就换电，最终也会因低电量结束。')
note(399,'以下是标准方案中一块电池的电量变化。横轴是模拟时间，竖线后均处于降落阶段。')
import json
f=json.loads(Path('raw/hard/A0023_S0006_0_0.json').read_text())
xy=np.array([[z[0],z[-1]] for z in f['points']])
tx=lambda x:74+465*x/700
ty=lambda z:568-1.40*(z-10)
center=tx(f['phases'][-1][1])
rect(center,440,tx(xy[-1,0])-center,128,'#FCF0E9')
for g in (15,40,70,100):
    rect(74,ty(g),465,.55,'#C8D8DD');cell(66,ty(g)+3,str(g)+'%',8,False,gray)
for g in (0,100,200,300,400,500,600,700):cell(tx(g)+5,586,str(g),8,False,gray)
rect(center,437,1,130,red)
for (t1,v1),(t2,v2) in zip(xy[:-1],xy[1:]):
    C.setStrokeColor(HexColor(teal if t2<f['phases'][-1][1] else red));C.setLineWidth(1.65)
    C.line(tx(t1),H-ty(v1),tx(t2),H-ty(v2))
text(center+9,458,'开始降落时约 46%',10,True,red)
text(center+9,475,'此后持续约 376 秒',9,False,red)
text(539,604,'模拟时间（秒）',8.5,False,gray,'right')
note(633,'9 次排查中，末次记录的雷达读数在 2.13 至 2.34 米，超过模拟器的 1.25 米落地判定门槛。')
note(652,'可能涉及起降平台位置与雷达地面参考不一致。尚未确认根因，未改传感器、物理引擎或通过标准。')
title(692,'判断边界')
note(714,'二十场地共 216 个工况，包含六场地的 90 个。新增独立复验及原种子复验单列，不能累加为独立场地。')
note(733,'三处改进只证明在这组仿真里可以完成单圈。仍应复核降落逻辑和作业成本，无法据此判断实飞安全。')
footer('原始成绩见 twenty.csv，事后复算见 shared.csv，单圈新种子见 recovery_by_site.csv。')
C.save()
