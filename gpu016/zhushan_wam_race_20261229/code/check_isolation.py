"""Rebuild all decisions in a directory without six-site outcomes or a simulation engine."""
from pathlib import Path
import json,hashlib,tempfile,subprocess,sys,shutil
import numpy as np
ROOT=Path.cwd()
def copy(folder,src):
    to=folder/src;to.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,to)
def main():
    with tempfile.TemporaryDirectory(prefix='single_probe_') as tmp:
        d=Path(tmp)
        for p in Path('code').glob('*.py'):copy(d,p)
        for name in ['actors.json','probe14.json']:
            copy(d,Path('encoder')/name)
        for pattern in ('*full.npz','*5B_single.npz','*5B_zero.npz','*5B_swap.npz','pan_*.npz'):
            for p in Path('encoder').glob(pattern):copy(d,p)
        for path in ['code/confirm.json','code/feedback_lock.json']:
            copy(d,path)
        base=json.load(open('transfer/lock.json'))
        holdout=set(r[0] for r in base['order'])
        assert len(holdout)==6
        for tag in ['dev6','test6']:
            data=json.load(open('results/'+tag+'.json'))
            stripped={s:{'rows':x['rows']} for s,x in data['sites'].items() if s not in holdout}
            (d/'results').mkdir(exist_ok=True)
            (d/'results'/(tag+'.json')).write_text(json.dumps({'sites':stripped}))
        for path in Path('raw/source14').glob('*.json'):
            assert path.stem[:11] not in holdout
            copy(d,path)
        assert len(list((d/'raw').glob('*/*.json')))==336
        (d/'transfer').mkdir(exist_ok=True)
        # Hash metadata for an earlier actor and warm policy is checked separately; neither enters fitting.
        for p in ['code/confirm.json','code/feedback_lock.json','encoder/actors.json']:
            (d/p).write_text('{}')
        for cmd in [['source_pack.py','full'],['cold_lock.py'],['regimes.py'],['protected.py']]:
            r=subprocess.run([sys.executable,'-Bu','code/'+cmd[0],*cmd[1:]],cwd=d,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            if r.returncode:print(r.stdout.decode()[-1500:]);r.check_returncode()
        for p in ['full.npz','physical.npz']:
            with np.load(d/'transfer'/p) as x,np.load(ROOT/'transfer'/p) as y:
                for k in y.files:
                    if y[k].dtype.kind in 'f': np.testing.assert_allclose(x[k],y[k],atol=1e-8,equal_nan=True)
                    else:assert np.array_equal(x[k],y[k])
        for p in ['lock.json','stratified_7.json','stratified_15.json','protected.json']:
            a=json.load(open(d/'transfer'/p));b=json.load(open(ROOT/'transfer'/p))
            assert a['actions']==b['actions'],p
            print('isolated decisions',p,len(a['actions']),flush=True)
        # Only the local comparison needs the original calibration actions.
        (d/'code/confirm.json').write_text(json.dumps(dict(keys=[],policies={})))
        for name in ('terminal_plan.py','power_lock.py','separate.py'):
            subprocess.run([sys.executable,'-Bu','code/'+name],cwd=d,check=True,stdout=subprocess.DEVNULL)
        for name in ('terminal','power','split'):
            a=json.load(open(d/'code'/(name+'.json')))
            b=json.load(open(ROOT/'code'/(name+'.json')))
            if name!='terminal':a,b=a['rows'],b['rows']
            assert len(a)==len(b)==30
            for u,v in zip(a,b):
                assert u['site']==v['site'] and u['b']==v['b']
                assert not any(k.startswith('local/') for k in u.get('controls',{}))
                for pi,pj in zip(u['proposals'],v['proposals']):
                    assert pi['mode']==pj['mode'] and pi['initial']==pj['initial'] and pi['allow']==pj['allow']
                    for col in ('base_drop','next_drop','base_margin'):
                        if col in pi:assert abs(pi[col]-pj[col])<1.e-8
            print('isolated charge plans',name,len(a),flush=True)
        assert not (d/'raw'/'heldout15').exists()
        print('PASS model reconstruction with all target rewards and prior policy actions removed')
if __name__=='__main__':main()

