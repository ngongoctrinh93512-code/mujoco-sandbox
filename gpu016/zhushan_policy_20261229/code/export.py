"""Compact accounting arrays and probe-only features, with a holdout lock."""
from bank import DEV,TEST,MENU,case,SHA,SCENES_20_DIR
from pathlib import Path
import json,numpy as np,sys,hashlib
from pyproj import Geod
g=Geod(ellps="WGS84")
meta=json.loads((SCENES_20_DIR/'manifest_20sites.json').read_text())['sites']
pts={s['site_id']:[(s[p+'_lon'],s[p+'_lat']) for p in ['base','far']] for s in meta}
def probe(r):
    site=r['site']
    z=json.load(open('render/'+site+'/verify.json'))
    radar=[]
    for t,p,x,y,h,a,lock,*_ in r['trace']:
        if p=='CRUISE_TO_B' and lock and .08*r['d']<x<.92*r['d']:
            radar.append(h-a-np.interp(x,np.linspace(0,r['d'],51),r['prof']))
        if p=='DESCEND_HOOK_B':break
    assert len(radar)>2
    return dict(d=r['d'],gain=r['prof'][-1]-r['prof'][0],span=np.ptp(r['prof']),
      rad=np.percentile(radar,[50,90,99,100]).tolist(),n=len(radar),
      offset=z['pad_B_raycast_z']-r['pad'][2],nearest=min(g.inv(*a,*b)[2] for a in pts[site] for s in DEV if s!=site for b in pts[s]))
def export(site,n):
    enc=json.load(open('encoder/'+site+'.json'))
    for k,file in [('video','view.mp4'),('request','req.json')]:
        assert enc[k]==hashlib.sha256((Path('render')/site/file).read_bytes()).hexdigest()
    rows=[]
    for b in range(n):
        tmp=[]
        for i,m in enumerate(MENU):
            r=json.load(open(f'results/bank/{site}_{b}_{i}.json'))
            if b==i==0:feat=probe(r)
            assert (r['site'],r['b'],r['i'],r['seed'],r['dt'],tuple(r['requested']))==(site,b,i,case(site,b)['seed'],.002,m)
            assert r['loaded_commands']==([m[2]] if 'CLIMB_CRUISE_TO_A' in r['phases'] else [])
            assert r['valid_kg_schemeA']==(r['raw_kg'] if r['safe_pass'] else 0.)
            tmp.append({k:v for k,v in r.items() if k not in ['prof','trace','pad','wall_s','d','phases','site','requested']})
        rows.append(tmp)
    return dict(probe=feat,enc=enc,rows=rows)
if __name__=='__main__':
    split=sys.argv[1];n=int(sys.argv[2]) if len(sys.argv)>2 else 4
    if split=='test':assert Path('code/LOCK').is_file()
    sites={'dev':DEV,'test':TEST}[split]
    out=dict(sha=SHA,menu=MENU,sites={s:export(s,n) for s in sites})
    Path('results/'+split+('' if n==4 else str(n))+'.json').write_text(json.dumps(out,allow_nan=False))
    print(split,len(sites)*7*n,'checked')
