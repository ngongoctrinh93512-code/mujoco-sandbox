"""Sparse native-z18 blocks. Missing manifest tiles fail; outside-scope pixels stay nodata."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from affine import Affine

CORE_TILES=6
CORE=CORE_TILES*256
HALO=192
ORIGIN=20037508.342789244
PIXEL=2*ORIGIN/(2**18*256)

def make_blocks(coords):
    groups=defaultdict(list)
    for x,y in coords:groups[(x//CORE_TILES,y//CORE_TILES)].append([x,y])
    return [dict(id=f'{bx}_{by}',x=bx*CORE_TILES,y=by*CORE_TILES,coords=sorted(cs))
            for (bx,by),cs in sorted(groups.items())]

def transform_for(block):
    return Affine(PIXEL,0,-ORIGIN+block['x']*256*PIXEL,0,-PIXEL,ORIGIN-block['y']*256*PIXEL)

def read_block(root,block,allowed):
    x0,y0=block['x']-1,block['y']-1
    size=(CORE_TILES+2)*256
    canvas=np.zeros((size,size,3),np.uint8);valid=np.zeros((size,size),bool)
    for dy in range(CORE_TILES+2):
        for dx in range(CORE_TILES+2):
            x,y=x0+dx,y0+dy
            if (x,y) not in allowed:continue
            p=Path(root)/'tiles'/str(x)/f'{y}.tile'
            with Image.open(p) as im:
                if im.size!=(256,256):raise ValueError(f'bad tile dimensions: {p}')
                canvas[dy*256:(dy+1)*256,dx*256:(dx+1)*256]=np.asarray(im.convert('RGB'))
            valid[dy*256:(dy+1)*256,dx*256:(dx+1)*256]=True
    margin=256-HALO
    return canvas[margin:-margin,margin:-margin],valid[margin:-margin,margin:-margin]

def ridge_labels(probabilities,valid,threshold):
    # probabilities includes ridge first, and optionally road second.
    result=(probabilities[0]>=threshold).astype(np.uint8)
    if len(probabilities)>1:result[probabilities[1]>=.5]=2
    result[~valid]=255
    return result

def require_download(plan,summary):
    if (summary.get('status')!='download_verified' or
        summary.get('coords_sha256')!=plan['coords_sha256'] or
        summary.get('verified_tiles')!=plan['tile_count']):
        raise ValueError('Download completion does not match locked spreading manifest')
