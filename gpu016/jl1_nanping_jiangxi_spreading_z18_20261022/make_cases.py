"""Readable source/model comparison cards, with fixed legends and coordinates."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import rasterio
from inference_core import HALO,CORE,read_block
R=Path(__file__).resolve().parent
PALETTE=np.array([[0,0,0],[18,150,56],[142,194,94],[220,110,172],[255,214,35],[252,126,15],[237,45,51],[132,132,132],[35,125,219]],np.uint8)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');a=ap.parse_args()
    plan=json.loads((R/'manifest.json').read_text());allowed=set(map(tuple,plan['coords']));blocks=json.loads((R/'blocks.json').read_text())
    if a.pilot:blocks=json.loads((R/'pilot_manifest.json').read_text())['blocks'];root=R/'pilot_outputs';dest=R/'pilot_previews'
    else:
        root=R/'predictions';dest=R/'previews';bits=dict(zip(map(tuple,plan['coords']),plan['origin_bits']))
        chosen=[]
        for bit in [1,2]:
            eligible=[b for b in blocks if any(bits[tuple(c)]&bit for c in b['coords'])]
            eligible.sort(key=lambda b:-len(b['coords']))
            chosen+=eligible[:3]+[eligible[int(i)] for i in np.linspace(3,len(eligible)-1,5)]
        blocks=list({b['id']:b for b in chosen}.values())
    dest.mkdir(exist_ok=True);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
    for b in blocks:
        rgb,_=read_block(R,b,allowed);rgb=rgb[HALO:HALO+CORE,HALO:HALO+CORE]
        # Select the densest occupied 2x2 tile window so fine ridges remain legible.
        occupied=set(map(tuple,b['coords']));xy=max([(x,y) for x in range(b['x'],b['x']+5) for y in range(b['y'],b['y']+5)],key=lambda xy:sum((xy[0]+i,xy[1]+j) in occupied for i in range(2) for j in range(2)))
        dx,dy=(xy[0]-b['x'])*256,(xy[1]-b['y'])*256;cut=np.s_[dy:dy+512,dx:dx+512];base=rgb[cut]
        panels=[('2025 JL1 z18',base)]
        specs=[('Landcover','landcover_labels'),('Road: orange=soil, red=hard','roads_labels'),('Old SegFormer t=0.50','ridge_old_labels_t050'),('New SegFormer t=0.50','ridge_new_labels_t050'),('New SegFormer t=0.40','ridge_new_labels_t040')]
        for title,key in specs:
            with rasterio.open(root/b['id']/(key+'.tif')) as ds:lab=ds.read(1)[cut]
            im=base.astype(np.float32).copy()
            if key=='landcover_labels':
                valid=(lab>=1)&(lab<=8);im[valid]=.58*im[valid]+.42*PALETTE[lab[valid]]
            else:
                colors=[(1,(250,140,35)),(2,(255,60,60))] if key=='roads_labels' else [(1,(0,240,240)),(2,(255,180,30))]
                for cls,col in colors:im[lab==cls]=.55*im[lab==cls]+.45*np.array(col)
            panels.append((title,im.astype(np.uint8)))
        canvas=Image.new('RGB',(1024,776),'white');draw=ImageDraw.Draw(canvas)
        for i,(title,im) in enumerate(panels):
            x=(i%3)*341;y=(i//3)*370;draw.text((x+5,y+4),title,font=font,fill='black');canvas.paste(Image.fromarray(im).resize((336,336),Image.Resampling.BILINEAR),(x+2,y+28))
        draw.text((5,742),f'XYZ: 18/{xy[0]}/{xy[1]}   cyan=ridge; orange=new-model road; prediction only',font=font,fill='black')
        canvas.save(dest/(b['id']+'.jpg'),quality=88)
    (dest/'index.html').write_text('<meta charset="utf-8"><title>播撒区三模型对照</title><h1>2025 一张图：播撒区三模型预测</h1><p>自动预测，非人工真值。青色为田埂；两版阈值与道路另列。</p>'+''.join(f'<h2>{b["id"]}</h2><img src="{b["id"]}.jpg" style="max-width:100%">' for b in blocks))
    print('PREVIEWS',len(blocks),str(dest),flush=True)
if __name__=='__main__':main()
