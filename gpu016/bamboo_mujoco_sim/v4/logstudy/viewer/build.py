from pathlib import Path
import json,csv,math,re
base=Path('..')
D=json.loads((base/'viewer.json').read_text())
assert len(D)==25 and len([v for v in D.values() if v['sim']])==24
Q={r['code']:r for r in csv.DictReader((base/'quality.csv').open())}
flags={r['code']:r['start_imputed'] for r in csv.DictReader((base/'align/metrics.csv').open())}
assert set(flags)==set(D)-{'ref'}
for k,d in D.items():
 assert re.fullmatch('ref|F[0-9]{3}',k)
 assert set(d)=={'model','laps','kg','obs','sim','points'}
 assert d['model'] in ('T100','T100S') and len(d['points'])==int(d['obs'])+1
 assert all(len(p)==12 and all(v is None or math.isfinite(v) for v in p) for p in d['points'])
 assert all(p[i]==None for t,p in enumerate(d['points']) if not d['sim'] or t>d['sim']+.1 for i in [1,3,5,7,9])
 q=Q[k];d['gaps']=int(q['empty_sec']);d['soc']=int(q['soc_valid']);d['maxDown']=round(float(q['down_max']),1)
 d['start']='' if k=='ref' else ('模拟假定满电起飞（100%）' if flags[k]=='True' else '模拟使用首帧电量起算')
djson=json.dumps(D,separators=(',',':'),ensure_ascii=False,allow_nan=False)
html=Path('template.html').read_text().replace('@@DATA@@',djson)
assert not re.search(r'https?://|@.*\.com|<script src',html)
Path('replay.html').write_text(html)
print('cases',len(D),'seconds',sum(len(v['points']) for v in D.values()),'usableSOC',sum(v['soc'] for v in D.values()))
