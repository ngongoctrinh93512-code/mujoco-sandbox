"""Optional event accounting for stress tests. Does not emulate flight mechanics."""
import numpy as np,json
from pathlib import Path
from dataclasses import dataclass
@dataclass(frozen=True)
class Expense:
    seconds:float
    soc_points:float
    events:int
    deliveries:int=0
class Visits:
    def __init__(self,line,seed):
        if line not in ('short','long') or type(seed)!=int or seed<0:raise ValueError('line or seed')
        data=json.loads(Path(__file__).with_name('earlier.json').read_text())
        self.table=data[line];self.line=int(line=='long');self.seed=seed
        self.i=0;self.next=('start',)
    def visit(self,phase):
        if phase not in self.next:raise ValueError('out of sequence')
        if phase=='pickup':self.i+=1
        k=('start','pickup','drop','finish').index(phase)
        self.next=(('pickup',),('drop',),('pickup','finish'),())[k]
        stream=np.random.default_rng(np.random.SeedSequence([self.seed,self.line,self.i,k,671]))
        pool=self.table[phase];t,pp,n=pool[int(stream.integers(len(pool)))]
        if min(t,pp,n)<0 or (n==0 and (t or pp)):raise ValueError('invalid pool')
        return Expense(t,pp,n)

