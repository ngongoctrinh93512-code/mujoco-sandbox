"""Require exactly the three matching docker stop receipts after DONE."""
import re,json
from pathlib import Path
def verify(text):
    lines=text.strip().splitlines()
    assert lines.count('DONE')==1
    pos=lines.index('DONE')
    ids=[s for s in lines[:pos] if re.fullmatch('[0-9a-f]{64}',s)]
    assert len(set(ids))==len(ids)==3 and ids==lines[pos+1:]
    names=[s.split()[2] for s in lines[:pos] if s.startswith('finished ')]
    assert len(names)==len(set(names))==12
    return names

def validate():
    from cmdp_stream9 import verify as input_checks,cv,R,SITES
    input_checks()
    names=verify((R/'gpu.log').read_text())
    v=json.loads((R/'service.json').read_text())
    assert set(v)=={'13','14','15'} and all(x['ok'] and not x['missing'] and not x['queued'] for x in v.values())
    assert len(set(x['digest'] for x in v.values()))==1
    sites=SITES|{'DIKOU_XIELONGGANG'}
    assert set(names)=={f'{s}_{m}.json' for s in sites for m in (*cv.MODES,'5B_entry')}
    for s in sites:
        for m in [*cv.MODES,'5B_entry','sensors','latent_mean','static']:
            r=json.loads((R/f'{s}_{m}.json').read_text())
            assert r['site']==s and r['mode']==m
    for m in cv.MODES:
        n=sum(len(l['commands']) for s in sites for a in ([m,'5B_entry'] if m=='5B_full' else [m])
              for l in json.loads((R/f'{s}_{a}.json').read_text())['legs'])
        assert sum(x['timing'][m]['rows'] for x in v.values())==n

if __name__=='__main__':
    import sys,os
    if sys.argv[1:] == ['verify']:validate()
    elif sys.argv[1:] == ['claim']:
        validate()
        from cmdp_stream9 import D
        with (D/'start.claim').open('x') as f:f.write(str(os.getpid()))
        print('V7_COMPLETE_VERIFIED',flush=True)
    else:raise ValueError('verify or claim required')

