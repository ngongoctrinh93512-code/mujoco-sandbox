"""Build masked Copernicus DSM scenes. Run from v4, on gpu016 only."""
import csv, math, json, re
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import map_coordinates
from src.terrain import fabdem_builder as builder

ROOT=Path(__file__).parent.resolve()
VRT=Path('/data/nanping_tea_v2_20261206/dem/nanping_cop30.vrt')
RECS=ROOT.parent/'sample.csv'

class Uncovered(Exception):
    pass

def sample(ds,lons,lats,**kw):
    # VRT has no explicit nodata; derive footprint separately from source rectangles.
    if ds.crs.to_epsg()!=4326:
        raise ValueError('unexpected_crs')
    xx,yy=(~ds.transform)*(lons,lats)
    xx-=.5
    yy-=.5
    x0=math.floor(xx.min());y0=math.floor(yy.min())
    w=math.ceil(xx.max())-x0+1;h=math.ceil(yy.max())-y0+1
    if x0<0 or y0<0 or x0+w>ds.width or y0+h>ds.height:
        raise Uncovered('outside')
    covered=np.zeros((h,w),dtype=bool)
    for node in ET.parse(VRT).iter('DstRect'):
        x,y,r,b=(float(node.attrib[k]) for k in ('xOff','yOff','xSize','ySize'))
        covered|=((x0+np.arange(w)+.5>=x)&(x0+np.arange(w)+.5<x+r))[None,:] & ((y0+np.arange(h)+.5>=y)&(y0+np.arange(h)+.5<y+b))[:,None]
    if not covered.all():
        raise Uncovered('gap')
    block=ds.read(1,window=Window(x0,y0,w,h),masked=True).astype(float)
    if np.ma.getmaskarray(block).any() or not np.isfinite(block).all() or (block<=-9999).any():
        raise Uncovered('nodata')
    z=map_coordinates(block.data,np.stack([yy-y0,xx-x0]),order=1,mode='constant',cval=np.nan)
    if not np.isfinite(z).all():
        raise Uncovered('edge')
    return z[None], np.ones(z.shape,dtype=bool)

def one(r):
    code=r['code']
    if not re.fullmatch(r'F\d{3}',code): raise ValueError('code')
    folder=ROOT/'scenes'/code
    coords=[float(r[k]) for k in ('base_lon','base_lat','far_lon','far_lat')]
    if not np.isfinite(coords).all():raise ValueError('coordinates')
    meta=builder.build_scene_from_endpoints(*coords,code,folder,pad_m=130.,grid_step_m=5.,fabdem_path=VRT,s2_path=None)
    for k in ['lon_lat_A','lon_lat_B','azimuth_deg']:
        meta.pop(k,None)
    meta.update(source='Copernicus DSM 30m',height_ref='dsm',coverage=1.,interpolation='bilinear')
    (folder/'scene_meta.json').write_text(json.dumps(meta,indent=2))
    return 'complete'

def main():
    orig=builder._sample_raster_window_bilinear
    builder._sample_raster_window_bilinear=sample
    try:
        with open(RECS,encoding='utf-8-sig') as stream,open(ROOT/'coverage.csv','w') as file:
            out=csv.writer(file)
            out.writerow(['code','scene_status'])
            for r in csv.DictReader(stream):
                try: status=one(r)
                except Uncovered as exc:status='skip_'+str(exc)
                except Exception as exc: status='error_'+type(exc).__name__
                out.writerow([r['code'],status]);file.flush()
    finally:
        builder._sample_raster_window_bilinear=orig

if __name__=='__main__':main()
