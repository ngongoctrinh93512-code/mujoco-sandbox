"""Previously exposed development conditions only. Keep V7 scheduling intact."""
from pathlib import Path
import concurrent.futures as cf,sys,os,hashlib
def main():
    import cmdp_trial7 as runner
    dest=Path(os.environ.get('LONG_DIR','cmdp_long8'))
    runner.OUT=dest
    dest.mkdir(parents=True,exist_ok=True)
    for line in (dest/'inputs.sha256').read_text().splitlines():
        h,path=line.split()
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,path
    jobs=[('A0058_S0132',k,'response',weight) for weight in [45,78,85] for k in range(3)]
    print('cases',jobs,flush=True)
    with cf.ProcessPoolExecutor(min(len(jobs),int(os.getenv('N_WORKERS','10')))) as pool:
        for i,q in enumerate(cf.as_completed([pool.submit(runner.execute,j) for j in jobs])):
            print(i+1,len(jobs),q.result(),flush=True)
    print('DONE',flush=True)
if __name__=='__main__':main()
