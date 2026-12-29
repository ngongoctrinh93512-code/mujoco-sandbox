"""Additional diagnostics after seeing initial results. No changes to primary metrics."""
import numpy as np,pandas as pd
from limited import LocalHistory
import probe
from memory65 import Memory
class Check(Memory):
    def __init__(self):
        super().__init__()
        self.live=LocalHistory()
    def query(self,start,flight,xy,h):
        main=super().query(start,flight,xy,h)
        hat,n,spread,consistent=self.live.read(start,xy,h)
        np.testing.assert_allclose(hat,main['five'],equal_nan=True)
        main.update(threehits=np.where(n>=3,hat,np.nan),consistent=np.where(consistent,hat,np.nan))
        return main
    def finish(self,stop,flight,xy,h,r):
        super().finish(stop,flight,xy,h,r)
        self.live.finish(stop,xy,h,r)
if __name__=='__main__':
    probe.Memory=Check
    # Isolate follow-up output files.
    orig=pd.DataFrame.to_csv
    def writer(self,path,*args,**kwargs):return orig(self,'extra_'+path,*args,**kwargs)
    pd.DataFrame.to_csv=writer
    probe.main()
    d=pd.read_csv('extra_results.csv')
    print(d.query("group=='own' and model in ['five','threehits','consistent']").to_string(index=False))
