"""Independent fixed point comparisons from the row-level ledgers."""
import csv
from decimal import Decimal as D
from pathlib import Path
from collections import defaultdict
def records(tag):
    return csv.DictReader(open(Path('transfer')/(tag+'.csv')))
def main():
    batches={}
    for tag,n,model in [('terminal',210,'terminal'),('reserve_dev',210,'reserve'),('power',150,'power'),('fresh16',30,'power'),('split',150,'split')]:
        totals=defaultdict(dict);seeds={}
        for row in records(tag+'_records'):
            name=row['method']
            j=(row['site'],row['b'],row['rep'])
            assert j not in totals[name] and seeds.setdefault(j,row['seed'])==row['seed']
            totals[name][j]=(int(D(row['net'])*100),int(row['safe']),int(row['contact']))
        assert len(seeds)==len(set(seeds.values()))==n
        batches[tag]=set(seeds.values())
        if tag=='power':orig=totals
        if tag=='split':assert orig==totals
        if tag=='fresh16':
            for m,t in orig.items():assert totals[m]=={j:v for j,v in t.items() if j[-1]=='1'}
        first=totals[model+'/5B_full']
        board=list(records(tag+'_board'))
        assert len(board)==len(totals)
        for r in board:
            t=totals[r['method']]
            assert t.keys()==first.keys()==seeds.keys()
            assert abs(sum(x[0] for x in t.values())/100/n-float(r['net']))<1.e-9
            assert sum(x[1] for x in t.values())==int(r['safe'])
            assert sum(x[2] for x in t.values())==int(r['contact'])
            if 'advantage' in r:
                v=sum(first[j][0]-t[j][0] for j in t)/100/n
                assert abs(v-float(r['advantage']))<1.e-9
        print('checked',tag,n,len(totals),flush=True)
    assert batches['terminal']==batches['reserve_dev']
    assert batches['fresh16']<batches['power']==batches['split']
    assert not batches['power']&batches['terminal']
    assert not (batches['power']|batches['terminal'])&set(r['seed'] for r in records('records'))
    print('PASS paired means, denominators, no overlap with development draws',flush=True)
if __name__=='__main__':main()
