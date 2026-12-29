"""Read only full immutable blocks. Verify member digests before inspecting any arrays."""
import io, hashlib, json, re, tarfile
from pathlib import Path
import numpy as np
from check_cf import sample_arrays, DATA, VIEWS
from e5_cf import build

OUT=Path(__file__).resolve().parent/'out/e5/cf'
BLOCK=32*1024**2

def spans():
    part=DATA/'shards/samples-00000.tar'
    if part.is_file():
        with part.open('rb') as fp:
            for start in range(0,part.stat().st_size,BLOCK):
                yield start,fp.read(BLOCK)
        return
    folder=part.with_name(part.name+'.parts')
    for p in sorted((q for q in folder.iterdir() if q.name.isdecimal()),key=lambda z:int(z.name)):
        # Only published blocks, never a partial range or a stream in use.
        data=p.read_bytes()
        yield int(p.name)*BLOCK,data

def members(index):
    pending=b''
    last=0
    for start,chunk in spans():
        if start!=last:pending=b''
        last=start+len(chunk)
        base=start-len(pending)
        data=pending+chunk
        pending=b''
        for match in re.finditer(rb'samples/[0-9]{5}\.npz\x00',data):
            offset=match.start()
            if (offset+base)%512:continue
            name=match.group()[:-1].decode()
            if name not in index:continue
            t=tarfile.TarInfo.frombuf(data[offset:offset+512],'utf-8','strict')
            r=index[name]
            assert t.isfile() and t.name==name and t.size==r['bytes']
            end=offset+512+t.size
            if end>len(data):
                pending=data[offset:]
                break
            body=data[offset+512:end]
            if hashlib.sha256(body).hexdigest()!=r['sha256']:raise ValueError('sample hash mismatch')
            yield r,body

def main():
    split=json.loads((OUT/'summary.json').read_text())
    assert hashlib.sha256((DATA/'samples.jsonl').read_bytes()).hexdigest()==split['sha256']['samples.jsonl']
    assert hashlib.sha256((OUT/'first_shard.jsonl').read_bytes()).hexdigest()==split['output_sha256']['first_shard.jsonl']
    index={r['path']:r for r in map(json.loads,(DATA/'samples.jsonl').read_text().splitlines())
           if r['shard']=='shards/samples-00000.tar'}
    groups={r['context_id']:r for r in map(json.loads,(OUT/'first_shard.jsonl').read_text().splitlines())}
    ids=[]; starts={}; splits={}; tasks=set()
    for r,body in members(index):
        a=sample_arrays(body)
        cid=r['context_id']
        row=groups[cid]
        assert r['task_id']==row['task_id'] and any(z['sample_id']==r['sample_id'] for z in row['samples'])
        # Sanity-check the first 16 actions and first 17 frame pairs at the source clock.
        frames=np.concatenate([a[k][:17] for k in VIEWS],axis=2)
        actions=a['future_actions'][:16]
        assert frames.shape==(17,128,256,3) and actions.shape==(16,7)
        assert abs(a['timestamp'][16]-a['timestamp'][0]-.8)<1e-8
        label=hashlib.sha256(frames[0].tobytes()+a['observation.state'][0].tobytes()).hexdigest()
        if starts.setdefault(cid,label)!=label:raise ValueError(f'start mismatch for {cid}')
        ids.append(r['sample_id'])
        tasks.add(r['task_id'])
        splits[row['split']]=splits.get(row['split'],0)+1
    assert ids and len(ids)==len(set(ids))
    result=dict(status='verified available complete members only',members=len(ids),split_counts=splits,
                contexts=len(starts),tasks=len(tasks),sample_ids=sorted(ids),sample_shard_total=len(index),
                camera_pair_shape=[17,128,256,3],actions_shape=[16,7],input_clock_hz=20,
                note='Partial availability sample, no encoder, training, terminal labels or performance claims.')
    (OUT/'available.json').write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='sample_ids'})

if __name__=='__main__':main()
