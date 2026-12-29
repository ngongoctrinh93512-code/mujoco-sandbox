"""Verify by independent aggregation, reproduce the single-probe cold decisions without local calibration."""
from pathlib import Path
import sys,os,csv,json,shutil,tempfile,subprocess
from decimal import Decimal
from collections import defaultdict
def load(f):return json.loads(Path(f).read_text())
def isolate():
    with tempfile.TemporaryDirectory(prefix='wam_unseen_') as td:
        base=Path(td)
        sites=set(s for s,b,_ in load('transfer/lock.json')['order'])
        assert len(sites)==6
        for key in ['code','encoder','transfer','raw/source14','raw/fast_train','sprint']:
            (base/key).mkdir(exist_ok=True,parents=True)
        for f in ['sprint_transfer','sprint','source_pack','fast_actions','transport','regimes']:
            shutil.copyfile('code/'+f+'.py',base/'code'/(f+'.py'))
        for f in ['full.npz','stratified_15.json']:
            shutil.copyfile('transfer/'+f,base/'transfer'/f)
        # Keep only the prior probe controller's initial choices. No locally calibrated
        # choices or target response files are provided.
        prior=load('code/terminal.json')
        clean=[dict(proposals=[dict(mode=z['mode'],initial=z['initial']) for z in row['proposals']]) for row in prior]
        (base/'code/terminal.json').write_text(json.dumps(clean))
        for f in Path('encoder').glob('*.npz'):
            if f.name.startswith('fast_') or f.stem in ['M3_RGB1f_full','M1_WAM_Full17f_full','5B_full','5B_zero','5B_swap','5B_single']:
                shutil.copyfile(f,base/f)
        for f in Path('raw/fast_train').glob('*.json'):
            if load(f)['site'] not in sites:shutil.copyfile(f,base/f)
        assert len(list((base/'raw/fast_train').glob('*.json')))==252
        subprocess.run([sys.executable,'-Bu','code/sprint_transfer.py'],cwd=base,check=True,stdout=subprocess.DEVNULL)
        a=load('sprint/probe.json');b=load(base/'sprint/probe.json')
        assert a.keys()==b.keys() and len(a)==7
        for name in a:
            assert len(a[name])==len(b[name])==30
            for v,w in zip(a[name],b[name]):
                assert v['initial']==w['initial'] and v['site']==w['site'] and v['b']==w['b']
                assert abs(v['drop']-w['drop'])<1.e-7
    print('PASS isolated single-probe initial plans',flush=True)
def audit():
    observations=defaultdict(dict)
    seeds={}
    with open('sprint/records.csv') as f:
        for r in csv.DictReader(f):
            k=(r['site'],int(r['b']),int(r['rep']))
            assert k not in observations[r['method']] and seeds.setdefault(k,int(r['seed']))==int(r['seed'])
            observations[r['method']][k]=(int(Decimal(r['net'])*100),int(r['safe']),int(r['collision']))
    assert len(set(seeds.values()))==len(seeds)==216
    for f in ['transfer/records.csv','transfer/power_records.csv','transfer/terminal_records.csv','sprint/paired.csv']:
        with open(f) as g: assert not set(seeds.values())&set(int(x['seed']) for x in csv.DictReader(g))
    primary='learned/5B_full'
    target=set(site for site,b,rep in seeds if b>3)
    assert len(target)==6
    for tag,size,n,ref in [('twenty',216,35,primary),('six',90,99,primary),('first',30,115,primary),('transfer',90,99,'probe/5B_full'),('other14',126,35,primary)]:
        with open('sprint/'+tag+'.csv') as g:board=list(csv.DictReader(g))
        assert len(board)==n and len(set(x['method'] for x in board))==n
        keep=[k for k in seeds if tag=='twenty' or (tag=='other14' and k[0] not in target) or (tag in ('six','transfer') and k[0] in target) or (tag=='first' and k[0] in target and k[2]==1)]
        assert len(keep)==size
        for r in board:
            v=observations[r['method']]
            total=sum(v[k][0] for k in keep);base=sum(observations[ref][k][0] for k in keep)
            assert abs(total/(size*100)-float(r['net']))<1.e-9
            assert abs((base-total)/(size*100)-float(r['gap']))<1.e-9
            assert sum(v[k][1] for k in keep)==int(r['safe']) and sum(v[k][2] for k in keep)==int(r['collision'])
        print('PASS',tag,size,n,flush=True)
if __name__=='__main__':
    isolate()
    if len(sys.argv)==1:audit()
