"""Independent on-disk hash, grid, coverage, class and threshold verification."""
import argparse,hashlib,json,os,time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import rasterio
from inference_core import CORE,transform_for,require_download
from download_core import atomic_json
R=Path(__file__).resolve().parent
PRODUCTS=['landcover_labels','roads_labels','cloud_mask','cloud_probability_0_255',
          'ridge_old_ridge_probability_0_10000','ridge_old_labels_t050',
          'ridge_new_ridge_probability_0_10000','ridge_new_road_probability_0_10000',
          'ridge_new_labels_t050','ridge_new_labels_t040','valid_mask']

def build_vrt(path,root,blocks,product):
    """Non-overlapping regular blocks; XML VRT avoids another binary GDAL binding."""
    x0=min(b['x'] for b in blocks);y0=min(b['y'] for b in blocks)
    x1=max(b['x'] for b in blocks)+CORE//256;y1=max(b['y'] for b in blocks)+CORE//256
    first=root/blocks[0]['id']/(product+'.tif')
    with rasterio.open(first) as ds:dtype='Byte' if ds.dtypes[0]=='uint8' else 'UInt16';nodata=int(ds.nodata)
    node=ET.Element('VRTDataset',rasterXSize=str((x1-x0)*256),rasterYSize=str((y1-y0)*256))
    ET.SubElement(node,'SRS').text='EPSG:3857'
    ET.SubElement(node,'GeoTransform').text=', '.join(map(str,transform_for(dict(x=x0,y=y0)).to_gdal()))
    band=ET.SubElement(node,'VRTRasterBand',dataType=dtype,band='1');ET.SubElement(band,'NoDataValue').text=str(nodata)
    for b in blocks:
        source=ET.SubElement(band,'SimpleSource');p=root/b['id']/(product+'.tif')
        ET.SubElement(source,'SourceFilename',relativeToVRT='1').text=os.path.relpath(p,path.parent)
        ET.SubElement(source,'SourceBand').text='1'
        ET.SubElement(source,'SourceProperties',RasterXSize=str(CORE),RasterYSize=str(CORE),DataType=dtype,BlockXSize='256',BlockYSize='256')
        ET.SubElement(source,'SrcRect',xOff='0',yOff='0',xSize=str(CORE),ySize=str(CORE))
        ET.SubElement(source,'DstRect',xOff=str((b['x']-x0)*256),yOff=str((b['y']-y0)*256),xSize=str(CORE),ySize=str(CORE))
    ET.ElementTree(node).write(path,encoding='utf-8',xml_declaration=True)
    # Reopen through the production raster reader and compare source pixels.
    from rasterio.windows import Window
    with rasterio.open(path) as ds:
        assert ds.crs.to_epsg()==3857
        for b in [blocks[0],blocks[-1]]:
            with rasterio.open(root/b['id']/(product+'.tif')) as src:
                actual=ds.read(1,window=Window((b['x']-x0)*256,(b['y']-y0)*256,CORE,CORE))
                assert np.array_equal(actual,src.read(1))

def verify_block(item):
    block,root,contract=item;out=root/block['id'];meta=json.loads((out/'complete.json').read_text())
    assert meta['status']=='block_verified' and meta['contract_sha256']==contract
    assert sorted(p['file'] for p in meta['outputs'])==sorted(p+'.tif' for p in PRODUCTS)
    expected=np.zeros((CORE,CORE),bool)
    for x,y in block['coords']:
        dx=(x-block['x'])*256;dy=(y-block['y'])*256;expected[dy:dy+256,dx:dx+256]=True
    arrays={}
    for entry in meta['outputs']:
        p=out/entry['file'];assert p.stat().st_size==entry['bytes']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==entry['sha256']
        with rasterio.open(p) as ds:
            assert (ds.width,ds.height,ds.count)==(CORE,CORE,1)
            assert ds.crs.to_epsg()==3857 and ds.transform.almost_equals(transform_for(block),precision=1e-8)
            assert ds.tags()['contract_sha256']==contract and ds.nodata==entry['nodata']
            a=ds.read(1);key=p.stem;arrays[key]=a
            if key=='valid_mask':assert np.array_equal(a,expected.astype(np.uint8));continue
            assert np.all(a[~expected]==entry['nodata'])
            allowed=(1,8) if key=='landcover_labels' else (0,10000) if key.endswith('0_10000') else (0,255) if key=='cloud_probability_0_255' else (0,1) if key in ['cloud_mask','ridge_old_labels_t050'] else (0,2)
            values=a[expected];assert values.min()>=allowed[0] and values.max()<=allowed[1]
    low=arrays['ridge_new_labels_t040'];high=arrays['ridge_new_labels_t050']
    assert not ((high==1)&(low!=1)).any() and np.array_equal(high==2,low==2)
    assert meta['valid_pixels']==int(expected.sum())==len(block['coords'])*256*256
    hist={k:np.bincount(arrays[k][expected],minlength=9).tolist() for k in ['landcover_labels','roads_labels','ridge_old_labels_t050','ridge_new_labels_t050','ridge_new_labels_t040']}
    return dict(block=block['id'],valid_pixels=int(expected.sum()),tiles=len(block['coords']),histograms=hist)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');args=ap.parse_args()
    plan=json.loads((R/'manifest.json').read_text());contract=json.loads((R/'inference_contract.json').read_text())['contract_sha256']
    if args.pilot:
        p=json.loads((R/'pilot_manifest.json').read_text());blocks=p['blocks'];root=R/'pilot_outputs'
    else:
        require_download(plan,json.loads((R/'completion_summary.json').read_text()))
        blocks=json.loads((R/'blocks.json').read_text());root=R/'predictions'
    start=time.time();results=[]
    with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as pool:
        for i,result in enumerate(pool.map(verify_block,[(b,root,contract) for b in blocks]),1):
            results.append(result)
            if i%100==0:print('VERIFY_PREDICTIONS',i,len(blocks),flush=True);atomic_json(R/'verification_progress.json',dict(stage='verification',completed=i,total=len(blocks)))
    total_pixels=sum(r['valid_pixels'] for r in results)
    atomic_json(root/'block_statistics.json',results)
    if args.pilot:
        for product in PRODUCTS:build_vrt(root/(product+'.vrt'),root,blocks,product)
        atomic_json(R/'pilot_verified.json',dict(status='pilot_outputs_verified',contract_sha256=contract,blocks=[b['id'] for b in blocks],valid_pixels=total_pixels,seconds=time.time()-start));return
    assert sum(r['tiles'] for r in results)==plan['tile_count']
    assert total_pixels==plan['tile_count']*256*256
    vrt=R/'vrt';vrt.mkdir(exist_ok=True)
    bits=dict(zip(map(tuple,plan['coords']),plan['origin_bits']));vrt_paths=[]
    for group,bit in [('all',3),('nanping',1),('jiangxi',2)]:
        members=[b for b in blocks if any(bits[tuple(c)]&bit for c in b['coords'])]
        for product in PRODUCTS:
            path=vrt/f'{group}_{product}.vrt'
            build_vrt(path,root,members,product);vrt_paths.append(str(path))
    summary=dict(status='all_three_models_verified',model_families=3,blocks=len(blocks),tile_count=plan['tile_count'],valid_pixels=total_pixels,contract_sha256=contract,coords_sha256=plan['coords_sha256'],products=PRODUCTS,vrt_paths=vrt_paths,verified_at=time.strftime('%Y-%m-%d %H:%M:%S'),verification_seconds=time.time()-start,unresolved_missing_geometry=plan['unresolved_missing_geometry'],boundary='model predictions, not independently labeled ground truth; all georeferenced outputs use native z18 grid')
    atomic_json(R/'inference_completion.json',summary);print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
