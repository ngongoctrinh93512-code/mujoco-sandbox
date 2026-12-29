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
P=Path('results')
df=pd.read_csv(P/'second.csv')
complete=(P/'pooled.csv').exists()
C=Canvas('WAM阶段汇报.pdf' if complete else 'checks/layout.pdf',pagesize=A4)
C.setTitle('竹山吊运 | WAM 强化学习阶段汇报')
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
rect(34,30,4,13,teal)
text(45,41,'竹山吊运研究   /   仿真与策略评估',10,True,teal)
text(W-34,41,'2026.12.29     /     GPU 016',10,True,gray,'right',True)
text(34,82,'WAM 在 20 个场地的七组平均净收益超过 10 个对照',21,True)
text(34,104,'相对最接近的遮挡视频对照，平均多 0.15 元/小时，七组中五胜两负。下列绝对收益取第二轮首组。',10,False,gray)
line(121)
for j,(key,val,desc) in enumerate([('六个原场地','85.35','元/小时，安全通过 30/30'),('全部二十个场地','38.59','元/小时，安全通过 61/72'),('未来八秒最大高差','0.986','米，7,422 个窗口的平均绝对误差')]):
    x=34+j*177;text(x,143,key,10,True,gray)
    text(x,174,val,25,True,teal,en=True);text(x,192,desc,9,False,gray)
line(208)
text(34,234,'同一批新种子下，六场地收益比上一版提高 13.80 元/小时',13,True)
text(34,252,'第二轮首组测试，单位为元/小时，每块电池等权。六个原场地是二十个场地的子集。',9,False,gray)
names=[('5B_full','完整 WAM'),('prev_5B_full','上一版 WAM'),('M3_RGB1f_full','单帧小模型'),('5B_zero','遮挡视频的 WAM'),('LCB','按历史收益及波动选方案')]
rect(34,263,W-68,19,pale)
for x,s in [(43,'方法'),(285,'六场地收益'),(366,'通过次数'),(472,'二十场地收益'),(552,'通过次数')]:
    text(x,276,s,9,True,gray,'left' if x==43 else 'right')
for j,(k,name) in enumerate(names):
    y=297+18*j
    if j==0:rect(34,y-13,W-68,18,faint)
    col=teal if j==0 else ink
    text(43,y,name,9.5,j==0,col)
    for scope,x in [('six',285),('twenty',472)]:
        z=df[(df.model==k)&(df.scope==scope)].iloc[0]
        text(x,y,f'{z.net:.2f}',10,j==0,col,'right',True)
        text(x+80,y,f'{z.safe}/{z.n}',10,j==0,col,'right',True)
line(381)
text(34,405,'七组随机扰动下，完整 WAM 相对各方法的平均收益差',13,True)
text(34,422,'正数表示 WAM 收益更高，单位为元/小时。右列统计二十场地中收益差为正的组数。',9,False,gray)
names=[('sensors','传感器与历史'),('M3_RGB1f_full','单帧小模型'),('M1_WAM_Full17f_full','小型 WAM'),('5B_single','单帧 WAM'),('5B_zero','遮挡视频'),('5B_swap','错配场地视频'),('Mean','历史均值'),('LCB','历史均值减半个标准差'),('Maximin','按最差收益选方案'),('MatchedLCB','匹配风况的稳健规则')]
if complete:
    a=pd.read_csv(P/'pooled.csv').set_index(['scope','second'])
    scale=64./max(.1,a.avg.abs().max())
rect(34,433,W-68,19,pale)
for x,s in [(43,'对照方法'),(278,'六场地'),(417,'二十场地'),(521,'胜出组数')]:text(x,446,s,9,True,gray,'left' if x==43 else 'center')
for j,(k,name) in enumerate(names):
    y=465+j*16
    if j%2:rect(34,y-12,W-68,16,'#F6F9FA')
    text(43,y,name,9.4)
    for tag,x in [('six',248),('twenty',397)]:
        rect(x,y-10,.6,13,'#9FB2B6')
        if not complete:continue
        z=a.loc[tag,k];g=z.avg
        col=teal if g>=0 else red
        rect(x+min(0,g*scale),y-7,abs(g)*scale,5,col)
        text(x+95,y,num(g),9.5,True,col,'right',True)
        if tag=='twenty':text(521,y,str(int(z.won))+' / 7',9.5,False,ink,'center',True)
line(622)
text(34,641,'首次测试和六组追加复测等权。相同条件下选择相同动作，收益差计为零。分歧场次少，',9,False,gray)
text(34,655,'同一场地反复试验不能增加独立场地数。六场地的完整视频和错配视频选择完全相同。',9,False,gray)
text(34,684,'11 次未通过集中在 4 个历史校准从未合格的场地',13,True,red)
text(34,704,'5 次触发仿真限高，3 次电量不足迫降，3 次碰撞。四场地仍计入总分。其余 16 场地通过 60/60 次。',9.5)
text(34,721,'只给一次试飞时，跨场地 5B 策略仅通过 28/30 次，净收益 38.12 元/小时，低于小型 WAM 的 51.21 元。',9.5)
text(34,738,'高差预测在同一场地后期航班上验证。加入 WAM 后误差从 1.016 米降至 0.986 米，低估超过 3 米',9.5)
text(34,755,'的比例从 5.77% 升至 6.66%。下一步应优先验证新场地和低估风险，保留不合格条件的停派复核。',9.5)
line(778)
text(34,797,'所有金额均按仿真参数计算。未作实机安全认证，未与真实飞手同场比较。',9,True,gray)
text(34,814,'数据表    results/second.csv    /    results/pooled.csv    /    results/coverage.csv    /    results/predict.csv',8,False,gray)
C.showPage();C.save()

