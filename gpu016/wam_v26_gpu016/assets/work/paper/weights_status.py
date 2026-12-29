"""Read both progress sources, counting each byte range at most once."""
from datetime import datetime,timezone
from pathlib import Path
import argparse, collections, json, time
import verify_release as vr

P=Path(__file__).resolve().parent/'upstream'
OUT=P/'multi'
def read_records(p):
    if not p.exists():return
    with p.open() as f:
        for line in f:
            if line.endswith('\n'):yield json.loads(line)

def snapshot():
    initial=json.loads((OUT/'before.json').read_text())
    since=datetime.fromisoformat(initial['time_utc']).timestamp()
    now=time.time()
    by_source=collections.Counter()
    sources={s:collections.Counter() for s in ('vta','pretrain')}
    for z in read_records(OUT/'transfer.jsonl'):
        if z['kind']=='range' and z['added'] and z['at']>=since:
            by_source[z['host']]+=z['added']
            sources[z['scope']][z['host']]+=z['added']
    result={}
    for scope in sources:
        dst=P/'assets'/scope/'model_state.pt'
        parts=Path(str(dst)+'.parts')
        stage=collections.Counter()
        for p in (OUT/scope).glob('*.data'):
            try:stage[int(p.name.split('.')[0])]+=p.stat().st_size
            except FileNotFoundError:continue
        # A just-published block can have both the committed name and private slices.
        # Ignore staged bytes if the primary downloader has reached the same block.
        extra=sum(n for k,n in stage.items() if not dst.exists() and
                  not any((parts/(str(k)+e)).exists() for e in ('','.new','.part','.header')))
        result[scope]=dict(staged=extra,sources=dict(sources[scope]),
                           linked=sum(1 for _ in read_records(OUT/scope/'linked.jsonl')))
    snap=vr.verify(P)
    for scope,entry in result.items():
        x=snap['scopes'][scope]
        amount=min(x['total_bytes'],x['downloaded_bytes']+entry['staged'])
        base=initial['scopes'][scope]['downloaded_bytes']
        entry.update(total=x['total_bytes'],downloaded=amount,before=base,gain=amount-base,
                     percent=round(100*amount/x['total_bytes'],3))
    total,downloaded,before=(sum(x[k] for x in result.values()) for k in ('total','downloaded','before'))
    dt=now-since
    title=dict(time_utc=snap['time_utc'],models=result,
               weights_total=total,weights_downloaded=downloaded,weights_before=before,
               gain=downloaded-before,elapsed_s=round(dt,2),sources=dict(by_source),
               mbps=round((downloaded-before)/1e6/max(dt,1),3),
               hours_at_observed_rate=round((total-downloaded)*dt/(downloaded-before)/3600,2) if downloaded>before else None,
               release_downloaded=snap['summary']['downloaded_bytes']+sum(x['staged'] for x in result.values()),
               release_total=snap['summary']['total_bytes'])
    return title

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--log',action='store_true')
    args=ap.parse_args()
    line=json.dumps(snapshot(),separators=(',',':'))
    if args.log:
        with (OUT/'progress.jsonl').open('a') as f:f.write(line+'\n')
    print(line)
