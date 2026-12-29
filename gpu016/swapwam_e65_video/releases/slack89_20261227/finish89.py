from trace89 import pulse
from release87 import test_row
from pathlib import Path
import csv,sys,json
rows=[];pulses=[]
for p in sorted(Path('slack89runs').glob('*.json')):
    r=test_row(p);a=json.loads(p.read_bytes());r.update(slack=a['slack'],wh=a['metrics']['wh'],seconds=a['metrics']['seconds'])
    rows.append(r)
    if r['finished']:pulses.append(pulse(p))
assert len(rows)==18
with open('slack89audit'+sys.argv[1]+'.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
Path('slack89pulse'+sys.argv[1]+'.json').write_text(json.dumps(pulses,allow_nan=False))
print(len(rows),len(pulses),[len(p['trace']) for p in pulses])
