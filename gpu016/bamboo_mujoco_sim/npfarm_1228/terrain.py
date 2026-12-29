import numpy as np, rasterio as r,math,os
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from rasterio.windows import Window,from_bounds
from pathlib import Path
Path('tiles').mkdir(exist_ok=True)
f=r.open('/data/nanping_roads_v3_20261225/nanping_2025_roads_type_z17_v3.tif')
d=r.open('/data/nanping_tea_v2_20261206/dem/nanping_cop30.vrt')
if not os.path.exists('rd.npy'):
 rd=np.zeros((f.height//16,f.width//16),np.uint8)
 for y in range(0,f.height,4096):
  print('roads',y,flush=True)
  for x in range(0,f.width,4096):
   a=f.read(1,window=Window(x,y,4096,4096))
   a[a>2]=0
   b=a.reshape(a.shape[0]//16,16,a.shape[1]//16,16).max(axis=(1,3))
   rd[y//16:y//16+b.shape[0],x//16:x//16+b.shape[1]]=b
 np.save('rd',rd)
else:rd=np.load('rd.npy')
def ty(lat):return int(1024*(1-math.asinh(math.tan(math.radians(lat)))/math.pi))
def tx(lon):return int((lon+180)*2048/360)
def name(x,y,z):return f'tiles/np27_{z}_{x}_{y}.webp'
N=1024
def render(x,y):
 t=(np.arange(-6,N+6)+.5)/N
 lon=(x+t)*360/2048-180
 lat=np.degrees(np.arctan(np.sinh(math.pi*(1-(y+t)/1024))))
 h=d.read(1,window=from_bounds(lon[0],lat[-1],lon[-1],lat[0],d.transform),out_shape=(N+12,N+12),resampling=r.enums.Resampling.bilinear).astype('float32')
 h=np.clip(h,0,2200)
 dy,dx=np.gradient(gaussian_filter(h,.88))
 lum=np.clip((dx+dy)*2.8-0.11*(dx**2+dy**2),-68,38)
 col=np.stack([np.interp(h,[0,130,300,650,1200,1850],pal)+lum for pal in [[250,238,202,152,123,200],[246,237,222,196,162,199],[226,205,178,153,136,169]]],axis=-1)
 line=np.abs((h+50)%100-50)
 col-=(np.maximum(1-line/5,0)*14)[:,:,None]
 ry=(f.bounds.top-(1-(y+t)/1024)*20037508.342789)/(f.res[1]*16)-.5
 rx=(lon*20037508.342789/180-f.bounds.left)/(f.res[0]*16)-.5
 a=map_coordinates(rd,np.meshgrid(ry,rx,indexing='ij'),order=0)
 for n,c,s,op in [(1,[162,105,52],.55,.78),(2,[141,113,72],1.1,1.4),(2,[255,254,245],.5,1.4)]:
  w=np.minimum(1,gaussian_filter((a==n).astype('float32'),s)*op)[:,:,None]
  col=col*(1-w)+w*c
 Image.fromarray(np.clip(col[6:-6,6:-6],0,255).astype('uint8')).save(name(x,y,11),quality=86,method=2)
for z in range(11,6,-1):
 for x in range(tx(116.84)>>(11-z),(tx(119.41)>>(11-z))+1):
  print('map',z,x,flush=True)
  for y in range(ty(28.41)>>(11-z),(ty(26.09)>>(11-z))+1):
   if z==11:render(x,y)
   else:
    im=Image.new('RGB',(N,N),(231,235,213))
    for j in range(2):
     for i in range(2):
      p=name(x*2+i,y*2+j,z+1)
      if os.path.exists(p):im.paste(Image.open(p).resize((512,512)),(512*i,512*j))
    im.save(name(x,y,z),quality=82)
