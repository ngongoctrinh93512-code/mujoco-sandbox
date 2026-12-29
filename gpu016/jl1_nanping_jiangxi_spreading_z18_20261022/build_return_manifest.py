"""Create an exact return inventory only after all three models pass verification."""
import argparse,hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');a=ap.parse_args()
    contract=json.loads((R/'inference_contract.json').read_text())['contract_sha256']
    ready=json.loads((R/('pilot_verified.json' if a.pilot else 'delivery_ready.json')).read_text())
    assert ready['contract_sha256']==contract
    assert ready['status']==('pilot_outputs_verified' if a.pilot else 'delivery_ready')
    blocks=json.loads((R/'pilot_manifest.json').read_text())['blocks'] if a.pilot else json.loads((R/'blocks.json').read_text())
    output='pilot_outputs' if a.pilot else 'predictions';records={}
    def add(path,expected=None):
        key=path.relative_to(R).as_posix();size=path.stat().st_size
        if expected:assert size==expected['bytes'];digest=expected['sha256']
        else:digest=sha(path)
        records[key]=dict(path=key,bytes=size,sha256=digest)
    for b in blocks:
        dest=R/output/b['id'];m=json.loads((dest/'complete.json').read_text());assert m['contract_sha256']==contract
        for f in m['outputs']:add(dest/f['file'],f)
        add(dest/'complete.json')
    if not a.pilot:
        assert len(blocks)==ready['blocks'] and sum(len(b['coords']) for b in blocks)==ready['tile_count']
        for name in ['manifest.json','manifest_summary.json','blocks.json','inference_config.json','inference_contract.json','completion_summary.json','inference_completion.json','delivery_ready.json','完成报告.txt']:
            add(R/name)
        for directory in ['vrt','previews']:
            for p in sorted((R/directory).rglob('*')):
                if p.is_file():add(p)
        add(R/'predictions/block_statistics.json')
    else:
        for p in (R/'pilot_previews').glob('*'):
            if p.is_file():add(p)
        for p in (R/'pilot_outputs').glob('*.vrt'):add(p)
    rows=sorted(records.values(),key=lambda r:r['path'])
    result=dict(status='return_manifest_ready',pilot=a.pilot,contract_sha256=contract,file_count=len(rows),total_bytes=sum(r['bytes'] for r in rows),files=rows)
    name='pilot_return_manifest.json' if a.pilot else 'return_manifest.json';p=R/name;temp=p.with_suffix('.tmp');temp.write_text(json.dumps(result,ensure_ascii=False,indent=2));temp.replace(p)
    print(json.dumps({k:v for k,v in result.items() if k!='files'}),flush=True)
if __name__=='__main__':main()
