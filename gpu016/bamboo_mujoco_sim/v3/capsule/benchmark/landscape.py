import numpy as np,json,glob,math,rasterio
from scipy.ndimage import map_coordinates
from PIL import Image
from pyproj import Transformer,CRS
from pathlib import Path
from src.terrain.fabdem_builder import DEFAULT_FABDEM_PATH
def terrain(rid):
 m=json.load(open('scenes/'+rid+'/scene_meta.json'))
 lon,lat=m['lon_lat_A']
 c=CRS.from_proj4(f'+proj=aeqd +lon_0={lon} +lat_0={lat} +datum=WGS84 +units=m')
 tr=Transformer.from_crs(c,4326,always_xy=True)
 ang=np.deg2rad(m['azimuth_deg'])
 def geo(x,y):return tr.transform(x*np.sin(ang)-y*np.cos(ang),x*np.cos(ang)+y*np.sin(ang))
 def pix(x,y):
  a,b=geo(x,y)
  return ((a+180)*131072/360-103399)*256,((1-np.arcsinh(np.tan(np.radians(b)))/np.pi)*65536-54589)*256
 mosaic=Image.new('RGB',(1536,1792))
 for p in glob.glob('tiles/*.jpg'):
  a,b=map(int,Path(p).stem.split('_')[-2:]); mosaic.paste(Image.open(p),((a-103399)*256,(b-54589)*256))
 mosaic.save('sat.jpg',quality=96)
 x,y=np.meshgrid(np.arange(-1700,2201,10.),np.arange(-2000,2001,10.))
 a,b=geo(x,y)
 with rasterio.open(DEFAULT_FABDEM_PATH) as ds:
  u,v=(~ds.transform)*(a,b);z=map_coordinates(ds.read(1).astype(float),[v-.5,u-.5],order=3)-m['z_origin']
 px,py=pix(x,y)
 np.savez('land.npz',x=x,y=y,z=z,u=px/1536,v=1-py/1792)
 print('pad',pix(0.,0.),pix(m['distance_m'],0.),z.min(),z.max(),z[200,170],m['pad_A'])
if __name__=='__main__':
 import sys
 terrain(sys.argv[1])
