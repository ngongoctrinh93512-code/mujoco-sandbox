"""Host-only gate before starting the three vision workers. Does not change policy."""
from pathlib import Path
import json,os,hashlib
from cmdp_check7 import D,SITES,inspect
from cmdp_vision_server import DIGEST
def main():
    base=Path(os.environ['BASE'])
    log=(D/'warm.log').read_text().splitlines()
    assert len(log)==7
    assert log[0].split()[0]==DIGEST['5B_full'] and log[1].split()[0]==DIGEST['M1_WAM_Full17f_full']
    root=base/'assets/Wan2.2-TI2V-5B-BF16/transformer'
    assert {Path(line.split()[1]) for line in log[2:]}==set(root.glob('*.safetensors'))
    assert (D/'cpu.log').read_text().strip().endswith('DONE')
    assert (D/'cold'/'cpu.log').read_text().strip().endswith('DONE')
    for row in (D/'lock.sha256').read_text().splitlines():
        h,f=row.split()
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    for s in SITES:
        for m in ['static','sensors','latent_mean']:
            row,_,_=inspect(D/f'{s}_{m}.json')
            prev,current=[json.loads((p/f'{s}_{m}.json').read_text()) for p in (D/'cold',D)]
            for x in (prev,current):
                x.pop('wall')
                for leg in x['legs']:
                    for c in leg['commands']:
                        del c['latency_s'],c['query_s']
            assert prev==current,(s,m)
            print(s,m,row['eligible'],row['collision'],row['no_contact'],flush=True)
            if m!='static':assert row['eligible'] and not row['collision']
    assert not any(D.glob('*_5B*.json'))
    # SSH and the server-side continuation share this exclusive start claim.
    # Fail closed on interruption. No automatic retry, no switching devices.
    with (D/'vision_claim.txt').open('x') as f:f.write(str(os.getpid()))
    print('PRECHECK_OK',flush=True)
if __name__=='__main__':main()
