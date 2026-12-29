import csv,os,hashlib,json
from pathlib import Path
def rows(f):return list(csv.DictReader(open(f)))
def sheets(name):return sum([rows('base/'+name+str(i)+'.csv') for i in (14,16)],[])
if __name__=='__main__':
    from seat87 import test
    test()
    h=Path(os.environ.get('E85','../E85'))
    contact=sheets('contact87');releases=sheets('release87')
    assert len(contact)==len(set(a['sha'] for a in contact))==414
    assert len(set(a['case'] for a in contact))==46
    assert len(releases)==len(set(a['sha'] for a in releases))==108
    keyed={a['sha']:a for a in contact}
    files={'keep':h/'base/control','budget':h/'base/budget','ramp':Path('base/early87'),'rampcap':Path('base/early87'),'lower':Path('base/seat87runs'),'bias':Path('base/bias87runs')}
    for a in releases:
        f=files[a['arm']]/(a['case']+'_'+a['arm']+'.json')
        assert a['sha']==hashlib.sha256(f.read_bytes()).hexdigest()
        q=keyed[a['sha']]
        assert (a['case'],a['arm'],a['finished'])==(q['case'],q['arm'],q['success'])
        assert a['extra_gate']=='False' and a['finished']==a['valid']==a['receipt']==a['landed']
        if a['finished']=='True':
            assert float(a['low_s'])>=2 and float(a['last2s_max_kg'])<32 and float(a['final_min_support'])>=.5 and int(a['contact_ticks'])==151 and float(a['dwell'])>=8.8
        else:assert a['case']=='R3325345831' and a['error']=='load_transfer_timeout' and a['arm'] in ('ramp','lower')
    print('scenarios',len(releases),'low shortest',min(float(r['low_s']) for r in releases if r['finished']=='True'),'key',[(r['case'],r['arm']) for r in contact if int(r['bias_trigger'])])
    assert len([r for r in contact if int(r['bias_trigger'])])==3
    assert min(float(r['lead_s']) for r in rows('L_ramp87.csv'))>41
    assert len(rows('motion87_cases.csv'))==108 and len(rows('early87_cases.csv'))==106*8
