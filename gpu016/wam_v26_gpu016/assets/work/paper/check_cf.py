"""Inspect the pinned CF shards. Read arrays in memory. Never extract a tar."""
import io, tarfile, hashlib, json, argparse
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parent/'upstream/assets/cf64k'
SHARDS = [f'shards/contexts-{i:05d}.tar' for i in range(20)]+['shards/samples-00000.tar']
VIEWS = ['observation.images.agentview_rgb','observation.images.eye_in_hand_rgb']

def check(ok,what):
    if not ok:
        raise ValueError(str(what))

def read_index(name):
    return [json.loads(line) for line in (DATA/(name+'.jsonl')).read_text().splitlines()]

def sample_arrays(raw):
    expected={k:((129,128,128,3),np.uint8) for k in VIEWS}
    expected.update({'future_actions':((128,7),np.float32),'observation.state':((129,8),np.float32),
                     'frame_index':((129,),np.int64),'timestamp':((129,),np.float64)})
    with np.load(io.BytesIO(raw),allow_pickle=False) as f:
        check(sorted(f.files)==sorted(expected),'sample keys')
        out={}
        for k,(shape,dtype) in expected.items():
            a=f[k]
            check(a.shape==shape and a.dtype==dtype and np.isfinite(a).all(),k)
            out[k]=a
    check(np.array_equal(out['timestamp'],np.arange(129)/20.) and
          np.array_equal(out['frame_index'],np.arange(129)),'clock')
    return out

def read_tar(shard,index):
    seen=set()
    with tarfile.open(DATA/shard,mode='r|') as t:
        for member in t:
            name=member.name
            check(name in index and name not in seen and member.isfile(),name)
            row=index[name]
            check(member.size==row['bytes'] and member.size<32*1024**2,name)
            with t.extractfile(member) as fp:
                raw=fp.read()
            check(hashlib.sha256(raw).hexdigest()==row['sha256'],name)
            seen.add(name)
            yield row,raw
    check(seen==set(index),'incomplete archive')

def inspect(verify_samples=False):
    doc=json.loads((DATA/'dataset.json').read_text())
    for fn in ('contexts.jsonl','samples.jsonl','shards.json'):
        check(hashlib.sha256((DATA/fn).read_bytes()).hexdigest()==doc['indices'][fn],fn)
    contexts,samples=read_index('contexts'),read_index('samples')
    ctx={r['context_id']:r for r in contexts}
    check(len(ctx)==len(contexts)==doc['contexts'] and len(samples)==doc['samples'],'index size')
    shards={r['path']:r for r in json.loads((DATA/'shards.json').read_text())}
    tables=[{r['path']:r for r in (samples if shard==SHARDS[-1] else contexts) if r['shard']==shard}
            for shard in SHARDS]
    for idx,shard in zip(tables,SHARDS):
        check(len(idx)==shards[shard]['members'],shard)
    counts=Counter()
    parents=defaultdict(set)
    for r in tables[-1].values():
        c=ctx[r['context_id']]
        check(c['task_id']==r['task_id'] and c['shard'] in SHARDS[:-1],r['path'])
        counts[r['context_id']]+=1
        parents[c['parent_id']].add(c['context_id'])
    result=dict(sample_records=len(tables[-1]),context_records=len(contexts),distinct_starts=len(counts),
                starts_with_multiple_actions=sum(v>1 for v in counts.values()),
                within_start_pairs=sum(v*(v-1)//2 for v in counts.values()),
                parent_ids=len(parents),tasks=len(set(r['task_id'] for r in tables[-1].values())),
                full_sample_index=len(samples),source='CF64k first sample shard, no terminal rollout scores',
                sample_payloads_checked=False,physics_contexts_checked=0)
    for r,raw in (z for shard,idx in zip(SHARDS[:-1],tables[:-1]) for z in read_tar(shard,idx)):
        with np.load(io.BytesIO(raw),allow_pickle=False) as f:
            check(f.files==['simulator_state'],r['path'])
            a=f['simulator_state']
            check(a.shape==(r['state_length'],) and a.dtype==np.float64 and np.isfinite(a).all(),r['path'])
        result['physics_contexts_checked']+=1
    if verify_samples:
        starts={}
        for r,raw in read_tar(SHARDS[-1],tables[-1]):
            a=sample_arrays(raw)
            sig=hashlib.sha256(b''.join(a[k][0].tobytes() for k in VIEWS+['observation.state'])).hexdigest()
            check(starts.setdefault(r['context_id'],sig)==sig,'mismatched start')
        result['sample_payloads_checked']=True
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    result=inspect(args.full)
    args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)
