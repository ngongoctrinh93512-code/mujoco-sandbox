from audit93 import extract
from pathlib import Path
import json,sys
from joint91 import roster
rows=[]
for i,late in roster(int(sys.argv[1])):
    p=Path('combined91runs')/(i+'_joint.json')
    rows.append(extract(p))
    if late:rows.append(extract(Path('frozen93runs')/(i+'_p11.json')))
assert len(rows)==33
Path('baseline95'+sys.argv[1]+'.json').write_text(json.dumps(rows,default=lambda v:v.item(),allow_nan=False))
print('baseline',len(rows),sum(r['success'] for r in rows))
