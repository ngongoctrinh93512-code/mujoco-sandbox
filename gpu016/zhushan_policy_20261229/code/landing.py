"""Simulator measurement sensitivity. Do not change touchdown, physics, or safety checks."""
from bank import *
def bias(s):
    r=json.load(open('results/bank/'+s+'_0_0.json'))
    env=make_zhushan_env_v26(eg.ZhushanSlingEnv,**case(s,0))
    env.reset(seed=case(s,0)['seed'])
    return float(r['trace'][0][4]-env._pad_A_pos[2]-r['trace'][0][5])
def task(job):
    s,b,i=job
    dst=Path('results/echo')/f'{s}_{b}_{i}.json'
    if not dst.exists():
        a=simulate(job,calibrate=True)
        dst.write_text(json.dumps(a,allow_nan=False))
    return job
def main():
    tag=sys.argv[1]
    if tag=='test': assert Path('code/LOCK').is_file()
    sites={'dev':DEV,'test':TEST}[tag]
    offsets={s:bias(s) for s in sites}
    Path('results/echo').mkdir(exist_ok=True)
    print('bias',offsets,flush=True)
    jobs=[(s,b,i) for s in sites if offsets[s]<-1 for i in [0,4] for b in [0,1,2,3,4,5]]
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:
        for j in pool.map(task,jobs):print(j,flush=True)
if __name__=='__main__':main()
