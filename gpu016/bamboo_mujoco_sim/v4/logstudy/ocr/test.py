from extract import *
from PIL import Image, ImageFont,ImageDraw
cfg={'wh':[480,200],'height_ref':'unknown','height_label':'test','clock_zero_s':0,'fields':{'clock':{'box':[6,6,146,45]},'height_m':{'box':[6,52,102,94],'digits':1,'min':0},'speed_ms':{'box':[6,102,102,144],'digits':1,'min':0}}}
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',32)
def synthetic():
    with av.open('test.mp4','w') as v:
        s=v.add_stream('libx264',rate=5)
        s.width=480;s.height=200;s.pix_fmt='yuv420p';s.thread_count=1
        for i in range(50):
            j=i//5
            im=Image.new('RGB',(480,200),'black');draw=ImageDraw.Draw(im)
            for top,txt in [(6,'00:0'+str(j)),(52,('' if j==5 else f'{22+j/10:04.1f}')),(102,'10.5')]:
                draw.text((10,top),txt,font=font,fill='white')
            f=av.VideoFrame.from_image(im)
            for p in s.encode(f):v.mux(p)
        for p in s.encode():v.mux(p)
import os
Path('synthetic').mkdir(exist_ok=True)
os.chdir('synthetic')
synthetic();src=Path('test.mp4')
read(src,cfg)
path=Path('results')/digest(src)[:16]/'samples.csv'
rows=list(csv.DictReader(path.open()))
for r in rows: print(r['video_s'],r['t_s'],r['height_m'],r['speed_ms'],r['flags'])
assert len(rows)==10 and rows[5]['height_m']=='' and rows[5]['height_m_valid']=='0'
assert numeric('220','height_m',cfg['fields']['height_m']) is None
assert numeric('00:71','clock',{}) is None
assert number_clock('01:02:03')==3723

for j,r in enumerate(rows):
    assert float(r['t_s'])==j and float(r['speed_ms'])==10.5
    if j!=5:assert float(r['height_m'])==22+j/10
print('SYNTHETIC PASS')
