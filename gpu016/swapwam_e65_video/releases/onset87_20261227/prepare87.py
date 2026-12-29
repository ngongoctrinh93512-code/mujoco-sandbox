import csv,hashlib,sys,os,json,shutil,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from fit83 import read,check
def setup(mode):
    orig=Path('cap85' if mode=='rampcap' else 'run')
    dst=Path(mode+'87')
    if not dst.exists():shutil.copytree(orig,dst,symlinks=True)
    for f in ['ramp87.py','L_ramp87.csv']:shutil.copyfile('../'+f,dst/f)
    s=(orig/'plant.py').read_text()
    a='        if leg==1:\n            from budget85 import limit' if mode=='rampcap' else '        e.set_live_params(v_cruise_ms=float(v))'
    assert s.count(a)==1
    s=s.replace('        self._spawn()',"""        import csv
        from ramp87 import S
        with open(P/'L_ramp87.csv') as f:
            prior={r['rid']:[float(r['v'+str(x)]) for x in S] for r in csv.DictReader(f) if float(r['lead_s'])>0}
        assert len(prior)==48
        self._v87=prior[self.case];self._edits87=[]
        self._spawn()""",1)
    s=s.replace(a,"""        if leg==1:
            from ramp87 import request
            hook=self.records[-1];assert hook[1]=='hook'
            s87=hook[5]-float(pos[0])
            cmd87=float(v)
            v87=float(np.linalg.norm(vel[:2]))
            v=request(cmd87,self.caps[tag],s87,v87,self._v87)
            if v>cmd87:self._edits87.append([e._t_s,cmd87,v,s87,v87,self.caps[tag]])
"""+a)
    (dst/'plant.py').write_text(s)
    p=(orig/'verify85.py').read_text()
    assert p.count('judge85=judge,world=')==1
    (dst/'verify87.py').write_text(p.replace('judge85=judge,world=', 'ramp=h.env._edits87,judge85=judge,world='))
def go(row):
    i,m=row
    dest=Path('early87')/(i+'_'+m+'.json')
    if not dest.exists():subprocess.run([sys.executable,'-Bu',m+'87/verify87.py',i,m,'00','early87'],check=True)
    q=read(dest);check(q);assert q['judge85']['accepted']==q['metrics']['finished']
    old=read(Path('control')/(i+'_keep.json'))
    assert old['records'][:2]==q['records'][:2] and q['initial_hash']==old['initial_hash']
    for t,a,b,s,v,c in q['ramp']:assert 5<=s<120 and a<b<=min(a+1.,c)+1e-7
    t=min([float(a[0]) for a in q['ramp']+q.get('edits',[])]+[1.e7])
    assert all(a==b for a,b in zip(q['log'],old['log']) if a[0]*.25<t-1.e-6)
    return len(q['ramp'])
if __name__=='__main__':
    assert hashlib.sha256(Path('../L_ramp87.csv').read_bytes()).hexdigest()=='481d3f6bb290ad351e6122b09ac24abea6ea903e880ef544ea7ffa88ef310939'
    arms=['ramp','rampcap']
    for m in arms:setup(m)
    rows=[(q['case'],m) for m in arms for q in read('../choices.json') if q['host']==int(sys.argv[1])]
    assert len(rows)==18
    with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS',10))) as pool:r=list(pool.map(go,rows))
    print('verified',sys.argv[1],len(r),r,flush=True)

