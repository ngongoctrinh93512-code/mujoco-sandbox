"""Read-only verification. --write creates aggregate tables next to evidence on first assembly."""
import sys,json,hashlib,csv,itertools,math,io
from pathlib import Path
from statistics import mean
import numpy as np
from cue77 import choose
assert __debug__
def verify(f):
    f=Path(f)
    for line in f.read_text().splitlines():
        h,n=line.split('  ')
        assert h==hashlib.sha256((f.parent/n).read_bytes()).hexdigest(),n
def read(p):return json.loads(Path(p).read_text())
def table(n,r):
    b=io.StringIO();w=csv.DictWriter(b,fieldnames=list(r[0]),lineterminator='\n');w.writeheader()
    for row in r:w.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in row.items()})
    p=Path(n+'.csv')
    if '--write' in sys.argv:p.write_text(b.getvalue())
    assert p.read_text()==b.getvalue()
def judge(z,q):
    s=z['spec'];m=z['metrics'];t=m['seconds'];w=m['wh']
    assert s['seed']==4298 and s['initial_soc']==100 and s['orders']==1 and not s['wind'] and s['case']=='R3389476488'
    assert len(z['log'])==z['steps'] and not z['updates'] and not m['swaps']
    assert m['finished'] and not m['failure'] and m['delivered']==1 and m['kg']==s['kg'][0] and not m['low']
    assert [r[1] for r in z['records']]==['launch','hook','release','receipt','land']
    assert len(z['receipts'])==len(z['landings'])==1
    a=z['receipts'][0];b=z['landings'][0]
    assert a[1]<=2.5 and a[2]<=.5 and a[3] and a[4] and a[5]>=100
    assert b[1]<=1.5 and b[2]<=.25 and b[3]==2 and b[4]>=100
    assert abs(t-b[0])<1.e-6 and z['records'][-1][4]>=20 and abs(z['records'][-1][-1]-w)<1e-5
    assert q['confirmed'] and q['scene']['confirm'][1]<=2.5 and q['scene']['rule']==s['controller'] and q['scene']['where']==s['where']
    assert q['clearance']['1'][1]==0 and len(q['approaches'])==1
    ret=1-4*bool(m['failure'])-2*m['low']-.5*t/(t+120)-.5*w/(w+400)
    assert abs(ret-q['undiscounted_return'])<1e-7 and q['manual_real'] is None
    return dict(sec=t,wh=w,peak=q['approaches'][0][-1],hook_sec=z['records'][1][0],hook_wh=z['records'][1][-1],reward=ret)
for name in ('pair','controls'):
    for k in (14,16):verify(f'{name}/reports{k}.sha')
assert hashlib.sha256(Path('pair/frozen.sha').read_bytes()).hexdigest()=='b14c9b4090c6a78571a87f7b04049fc1e467c8def34f8431ee5b87090395f035'
source=Path('../E76/wide')
if not source.exists():source=Path('/data/swapwam_e65_video/releases/extent76_20261227/wide')
pairs=[];refs=[];Z=[]
for i,(rope,kg,side,pace) in enumerate(itertools.product((16.3,12.),(92.44,70.70),('minus','plus'),(4.5,6.,3.))):
    a,b=[read(f'pair/out/{j:02}.json') for j in (2*i,2*i+1)];Z.extend([a,b])
    s=a['spec'];assert s['where']=='right' and not s['shaping'] and dict(s,shaping=True)==b['spec']
    assert (s['rope'],s['kg'],s['controller'],s['pace'])==(rope,[kg],side,pace)
    assert a['initial_hash']==b['initial_hash'] and a['raw']['delay'] is None and b['raw']['delay']==round(math.pi*math.sqrt(rope/9.81)/.002)
    x,y=[judge(z,z['score']) for z in (a,b)]
    for z in (a,b):
        r=z['raw'];assert r['approaches']==z['score']['approaches'] and len(r['frames'])==len(r['visual'])==z['score']['frames']
        assert not any(r['light']['1'][1:]) and not any(r['heavy']['1'][2:])
    n=next(j for j,f in enumerate(a['raw']['visual']) if f[7]!=-1)
    k=int(a['raw']['visual'][n][0]*4)
    assert n>0 and a['log'][:k]==b['log'][:k]
    for field in ('frames','visual'):assert a['raw'][field][:n]==b['raw'][field][:n]
    row=dict(pair=i,rope=rope,kg=kg,side=side,pace=pace,common_frames=n)
    for key in x:row.update({key:x[key],key+'_shaped':y[key],'d_'+key:y[key]-x[key]})
    pairs.append(row)
    if i<6:
        f=read(source/f'right_{side}_{pace:g}.json')['metrics']
        refs.append(dict(pair=i,delta_s=x['sec']-f['seconds'],delta_wh=x['wh']-f['wh']))
table('pairs',pairs);table('reference',refs)
for l in (None,16.3,12.):
    rows=[r for r in pairs if l is None or r['rope']==l]
    print(l,len(rows),{k:(round(mean(r[k] for r in rows),3),sum(r[k]<0 for r in rows)) for k in ('d_sec','d_wh','d_peak','d_hook_sec','d_hook_wh')})
def check_option(z):
    a=z['task'];s=a['spec'];u=s['option77'];cmds=z['commands']
    assert len(cmds)==a['steps'] and [c for c in cmds if c>=13]==[u]
    assert [r[2] for r in a['log']]==[0 if c==u else c for c in cmds]
    assert z['chosen']==u-12 and (s['controller'],s['pace'],s['shaping'])==list(itertools.product(('minus','plus'),(3.,4.5,6.),(False,True)))[u-13]
    row=judge(a,z['score']);assert abs(z['net']-row['reward'])<1e-7
    return dict(where=s['where'],rope=s['rope'],action=u,view=s['view77'],**row)
controls=[];C={}
for f in sorted(Path('controls').glob('*_*.json')):
    z=read(f);r=check_option(z);g=z['decision'];a=r['action'];v=r['view'];s=r['where']
    assert f.stem==f'{s}_{v}_{a}' and g['choice']==a and z['commands'][g['index']]==a and g['hash']==z['task']['log'][g['index']][1]
    assert g['age'][-1]==0 and (g['first']!=g['last'])==(v=='sequence') and bool(z['valid_views'])==(v!='off')
    if s=='right':
        h=Z[{16:1,21:6,22:7}[a]]['metrics']
        assert abs(h['seconds']-r['sec'])<.01 and abs(h['wh']-r['wh'])<.01
    C[s,v,a]=z;controls.append(dict(**r,frame_steps=z['valid_views'],time=g['time'],obs=g['hash']))
assert len(C)==8
for s in ('right','left'):assert C[s,'sequence',16]['decision']['hash']==C[s,'sequence',21]['decision']['hash']
u,v,w=[C['right',mode,22] for mode in ('sequence','latest','off')]
assert u['decision']['last']==v['decision']['last']!=w['decision']['last']
for k in ('records','metrics','landings','receipts'):assert u['task'][k]==v['task'][k]==w['task'][k]
table('options',controls)
print('48 pairs arms, 8 controls verified')

verify('eyes/reports16.sha');verify('eyes/cue.sha')
eyes=[];cue=[]
for i in range(8):
    z=read(f'eyes/{i}.json');rgb=np.load(f'eyes/{i}.npy',allow_pickle=False)
    assert z['blind']==read(f'eyes/{i//2*2}.json')['blind'] and z['blind']==read(f'eyes/{i%4}.json')['blind']
    assert rgb.shape==(17,128,256,3) and rgb.dtype==np.uint8
    r,g,b=rgb.astype(np.int16).transpose(3,0,1,2)
    counts=(r-g>50)&(b-g>50)
    for k,m in enumerate(z['seen'][-17:]):assert [m[1],m[4]]==[int(counts[k,:,:128].sum()),int(counts[k,:,128:].sum())]
    eyes.append(dict(where=z['where'],rope=z['rope'],dark=z['dark'],front_peak=max(t[1] for t in z['seen'][-17:]),bottom_peak=max(t[4] for t in z['seen'][-17:]),obs=z['hash'],nonrgb=z['blind']))
    if i>=4:continue
    tasks={}
    for j,arm in enumerate(('sequence','latest','plus','minus')):
        u=read(f'eyes/cue{i*4+j:02}.json');row=check_option(u)
        assert arm==u['arm'] and row['where']==z['where'] and row['rope']==z['rope']
        if arm=='sequence':assert u['observation']==z['hash']
        im=rgb if j==0 else np.repeat(rgb[-1:],17,axis=0) if j==1 else np.zeros_like(rgb)
        obs=dict(rgb=im,frame_mask=np.full(17,int(j<2)),mask=np.ones(25))
        assert choose(obs,arm)==row['action']
        tasks[arm]=u;cue.append(dict(arm=arm,**row))
    for arm in ('sequence','latest'):
        ref=tasks['minus' if tasks[arm]['chosen']==3 else 'plus']
        for key in ('metrics','records','receipts','landings'):assert tasks[arm]['task'][key]==ref['task'][key]
    assert tasks['sequence']['commands']==tasks['latest']['commands']
table('vision',eyes);table('cue',cue)
for arm in ('sequence','latest','plus','minus'):
    rows=[r for r in cue if r['arm']==arm]
    print(arm,len(rows),*[round(mean(r[k] for r in rows),4) for k in ('sec','wh','peak','reward')])
def records(path):
    with open(path) as f:return {r['key']:r for r in csv.DictReader(f)}
ori=records('repeat/retime.csv');alt=records('repeat/checked20.csv')
assert len(ori)==661 and ori.keys()==alt.keys()
for k in ori:
    assert ori[k]['day']==alt[k]['day']
    for f in ['original_xyz','aligned_xyz','original_speed','aligned_speed']:
        assert abs(float(ori[k][f])-float(alt[k][f]))<.00001
for d in sorted({r['day'] for r in alt.values()}):
    rows=[r for r in alt.values() if r['day']==d]
    print(d,len(rows),*[round(mean(float(r[k]) for r in rows),4) for k in ('original_xyz','aligned_xyz','original_speed','aligned_speed')])
print('E77 verified. Experimental only.')
