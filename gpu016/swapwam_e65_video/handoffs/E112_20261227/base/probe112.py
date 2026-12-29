import sys,os,numpy as np,csv,subprocess,json,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from joint91 import roster
from fit83 import check,read
from timegate87 import Detector
host=int(sys.argv[1]); arm=sys.argv[2];assert arm in ('audit','track')
P=Path('inspect112_'+arm+'_double');out=Path('runs112_'+arm)
def setup():
    if P.exists():
        assert (P/'probe112.py').read_bytes()==Path(__file__).read_bytes()
        if arm=='track': assert (P/'track112.py').read_bytes()==Path('track112.py').read_bytes()
        return
    shutil.copytree('offset111_double',P,symlinks=True)
    f=P/'plant.py';assert not f.is_symlink();s=f.read_text()
    patch="""    put('        if not is_arming_step and self._sense.trace:', '''        if active_phase=="CLIMB_CRUISE_TO_A" and self._phase_t<=16.:
            if not hasattr(self,'detail112'):self.detail112=[]
            if not self.detail112 or self._t_s-self.detail112[-1][0]>=.09999:
                self.detail112.append([self._t_s,self._phase_t,int(known),observed_range if known else None,h_in,z_gap,z_hist-uav_pos[2],self._terrain_guard-uav_pos[2] if known else None,v_cruise*spd_scale,v_xy_ca,np.linalg.norm(self._ref_vel[:2]),np.linalg.norm(v_cmd[:2]),np.linalg.norm(uav_vel[:2]),self._ref_vel[2],v_cmd[2],uav_vel[2],uav_pos[0]-self._ref_pos[0],uav_pos[0]-p_cmd[0],self._ref_pos[2]-uav_pos[2],_az_climb])
        if not is_arming_step and self._sense.trace:''')
"""
    if arm=='track':
        import track112
        patch=track112.patch+patch
        shutil.copy('track112.py',P)
    assert s.count('    scope={}')==1
    f.write_text(s.replace('    scope={}',patch+'    scope={}'))
    f=P/'verify91.py';s=f.read_text();a="a.update(guard111=";assert s.count(a)==1
    f.write_text(s.replace(a,"a.update(detail112=getattr(h.env.e,'detail112',[]),control112=getattr(h.env.e,'control112',[]),guard111="))
    shutil.copy(__file__,P)
def run(i):
    p=out/(i+'_'+arm+'.json')
    if not p.exists():subprocess.run([sys.executable,'-Bu',str(P/'verify91.py'),i,arm,'00',str(out)],check=True)
    key=Path('runs111')/(i+'_wait.json')
    a=read(p);b=read(key);check(a)
    x=np.load(p.with_suffix('.npz'))['rows'];y=np.load(key.with_suffix('.npz'))['rows']
    assert a['spec']==b['spec'] and a['initial_hash']==b['initial_hash']
    if arm=='audit' or not b['metrics']['finished']:
        assert np.array_equal(x,y)
        assert {k:v for k,v in a.items() if k not in ['arm','detail112','control112']}=={k:v for k,v in b.items() if k!='arm'}
    if not b['metrics']['finished']:return []
    j=np.where(y[:,1]==2)[0][0];assert np.array_equal(x[:j+1],y[:j+1])
    t=np.arange(int(np.ceil((y[0,0]-1.e-7)*10)),int(np.floor((y[-1,0]+1.e-7)*10))+1)/10
    st=y[np.searchsorted(y[:,0],t+1e-7,'right')-1];det=Detector();ev=[]
    for stamp,row in zip(t,st):ev.extend(det.step(round(stamp,4),*row[[2,3,4,7]],max(0.,row[22]/9.81)))
    q,=[r for r in ev if r['kind']=='transport']
    return [[i,round(row[0]-q['start'],5),*row[1:]] for row in a['detail112']]
if __name__=='__main__':
    setup();ids=[i for i,_ in roster(host)];assert len(ids)==24
    if len(sys.argv)>3:ids=ids[:int(sys.argv[3])]
    with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as ex:rows=list(ex.map(run,ids))
    with open('detail112_'+arm+'_'+str(host)+'.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('case t phase known radar h_in gap hist terrain nominal cap ref cmd actual refz cmdz actualz lag lag_cmd lag_z az'.split())
        for r in rows:w.writerows(r)
    print('verified',host,len(rows),sum(bool(r) for r in rows))
