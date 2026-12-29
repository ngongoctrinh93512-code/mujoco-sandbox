"""Offline first-lift mode audit. No observed motion or mode is passed to a policy."""
from pathlib import Path
import hashlib, json
import pandas as pd, numpy as np
D=Path(__file__).resolve().parent; R=D.parents[1]
P=R/'E71/mode'; Q=R/'E65/replaycheck'; V=R/'E76/modes'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def checked(base,names,manifest='SHA256SUMS'):
    m={v.strip().lstrip('*'):k for k,v in (r.split(maxsplit=1) for r in (base/manifest).read_text().splitlines())}
    for name in names.split():assert digest(base/name)==m[name],name
def save(f,name):f.to_csv(D/(name+'.csv'),index=False,float_format='%.6f')
def chain(x):
    y=x[np.r_[True,x[1:]!=x[:-1]]]
    return '→'.join(map(str,y))
def run():
    checked(P,'archive.csv changes.csv spells.csv native.csv source.json metadata.json')
    checked(Q,'matched.csv frames.csv','verify.sha');checked(V,'legs.csv raw.csv')
    checked(R/'E73/anomaly','events.csv');checked(R/'E85','source.csv truth81.csv actions85.csv')
    raw=R/'inputs/yu.parquet'
    assert digest(raw)==json.loads((R/'E68/independent/approved_source.json').read_text())['sha256']
    past=pd.read_csv(P/'archive.csv')
    meta=json.loads((P/'metadata.json').read_text());source=json.loads((P/'source.json').read_text())
    assert meta['task_n']==meta['mission_n']==source['december_overlap']==0
    assert set(source['full_list_keys']).isdisjoint(['manual_mode','mission_serial_number','task_serial_number'])
    assert len(past)==527 and past.groupby('list_code').text.unique().map(list).to_dict()=={0:['未知'],1:['手动'],4:['自动']}
    assert (past.manual==(past.list_code!=4)).all() and (past.loc[past.list_code==4,['n1','n4']]>0).all().all()
    hr=past.assign(any_4=past.n4.gt(0),raw=past.frames.notna()).groupby(['list_code','manual','text'],as_index=False).agg(records=('rid','size'),has_frames=('raw','sum'),has4=('any_4','sum'))
    save(hr,'historical_mapping')
    jobs=pd.read_csv(R/'E85/source.csv').rename(columns={'case':'rid'}).sort_values('idx')
    assert jobs.idx.tolist()==list(range(1,49)) and jobs.rid.is_unique and not set(jobs.rid)&set(past.rid)
    assert jobs.rid.tolist()==pd.read_csv(R/'E83/run/jobs.csv').case.tolist()
    assert jobs.rid.tolist()[30:]==pd.read_csv(R/'E85/actions85.csv').case.tolist()
    truth=pd.read_csv(D.parent/'truth81.csv').set_index('case')
    assert digest(D.parent/'truth81.csv')==digest(R/'E85/truth81.csv')
    transport=pd.read_csv(R/'E73/anomaly/events.csv').query("kind=='transport'").sort_values('issued').groupby('rid').first()
    hist=pd.read_csv(R/'E79/history/history.csv').set_index('rid')
    legs=pd.read_csv(V/'legs.csv').set_index('key')
    ref=pd.read_csv(R/'telemetry/trips_checked.csv',usecols='rid lap hook_i drop_i'.split()).query('lap==1').set_index('rid')
    m65=pd.read_csv(Q/'matched.csv').set_index('rid').loc[jobs.rid]
    assert not m65.matched.any() and m65.manual_mode.isna().all()
    f65=pd.read_csv(Q/'frames.csv').set_index('rid')
    detail=pd.read_csv(P/'native.csv').set_index('rid')
    f76=pd.read_csv(V/'raw.csv').set_index('rid')
    changes=pd.read_csv(P/'changes.csv');spells=pd.read_csv(P/'spells.csv')
    rawdata=pd.read_parquet(raw,columns='rid t_s mode local_x_m local_y_m'.split(),filters=[('rid','in',jobs.rid.tolist())])
    grp=rawdata.groupby('rid');out=[];cuts=[];observed=[]
    for job in jobs.itertuples():
        k=job.rid;g=grp.get_group(k).sort_values('t_s')
        midref=legs.loc[k+'.1'];n=detail.loc[k];histrow=hist.loc[k]
        assert k!=histrow.heavy and histrow.lead_heavy>0 and job.old==histrow.heavy+'.'+str(histrow.heavy_lap)
        donor=legs.loc[job.old]
        m=g['mode'].to_numpy(int);x=g[['local_x_m','local_y_m']].to_numpy(float)
        assert np.allclose(g.t_s,np.arange(len(m))*.1,atol=.0001,rtol=0)
        assert set(m)<={-1,1,4} and n.day=='2026-12-25'
        assert n['head']==m65.loc[k,'j_mode_name']==f76.loc[k,'head']==midref['head']
        assert len(m)==n.n==f76.loc[k,'n']==f65.loc[k,'n']
        assert sum(m==4)==n.n4==f76.loc[k,'n4']==f65.loc[k,'mode_4']
        assert sum(m==-1)==f65.loc[k,'absent'] and sum(m==1)==f65.loc[k,'mode_1']
        full=np.flatnonzero((m[1:]!=m[:-1])&(m[1:]>0)&(m[:-1]>0))+1
        assert np.array_equal(full,changes[changes.rid==k].frame)
        rebuilt=np.zeros(len(m),bool)
        for r in spells[spells.rid==k].itertuples():rebuilt[r.i:r.j+1]=True
        assert np.array_equal(rebuilt,m==4)
        u,v=map(int,ref.loc[k,['hook_i','drop_i']])
        z=x[u:v+1]-x[u];proj=(z@z[-1])/(z[-1]@z[-1])
        a,b,c=(int(u+np.flatnonzero(proj>=q)[0]) for q in (.10,.55,.90))
        S=m[u:v+1];C=m[a:c+1];assert (S>0).all() and len(set(C))==1
        assert m[u]==midref.hook and m[b]==midref.mid
        delta=np.flatnonzero(np.diff(S))+1
        for j,i in enumerate(delta):
            cuts.append(dict(case_no=job.idx,order=j+1,old=int(S[i-1]),new=int(S[i]),from_hook_s=i/10,before_drop_s=(v-u-i)/10,progress=proj[i]))
        row=dict(case_no=job.idx,split='earlier30' if job.idx<=30 else 'later18',mode_name=n['head'],flight_n=len(m),
            flight_missing=int(sum(m==-1)),flight_code4_n=n.n4,flight_switch_n=len(full),
            heavy_n=len(S),heavy_known_n=sum(S>0),heavy_code4_n=sum(S==4),heavy_code4_share=np.mean(S==4),
            hook=m[u],at10=m[a],at55=m[b],at90=m[c],drop=m[v],mid_n=len(C),mid4_n=sum(C==4),
            first_lift_path=chain(S),switch_n=len(delta),first_lift_all4=bool((S==4).all()),
            donor_mid=donor.mid,donor_match=bool(donor.mid==m[b]),donor_lead_s=histrow.lead_heavy,
            manual_label_available=False,confirmed_replay=False,replay_baseline_eligible=False)
        ev=transport.loc[k]
        p,j,l=map(lambda s:round(s*10),[ev.start,ev.end,ev.issued])
        seq=m[p:j+1];assert (seq>0).all() and l-j==20 and p<a<b<c<j
        shifted=x[p:j+1]-x[p]
        frac=(shifted@shifted[-1])/(shifted[-1]@shifted[-1])
        ia,ib,ic=(int(np.flatnonzero(frac>=q)[0]) for q in (.1,.55,.9))
        assert len(set(seq[ia:ic+1]))==1 and seq[ib]==m[b]
        steps=np.flatnonzero(np.diff(seq))+1
        for ix,ii in enumerate(steps):
            observed.append(dict(case_no=job.idx,order=ix+1,old=int(seq[ii-1]),new=int(seq[ii]),from_hook_s=ii/10,before_drop_s=(j-p-ii)/10,progress=frac[ii],distance_to_drop_m=np.linalg.norm(x[p+ii]-x[j])))
        row.update(e85_reference=k in truth.index,score_path=chain(seq),score_known_n=int((seq>0).sum()),score_n=len(seq),score4_n=sum(seq==4),
                   score4_share=np.mean(seq==4),score_mid_n=ic-ia+1,score_at10=seq[ia],score_at55=seq[ib],score_at90=seq[ic],
                   score_switches=len(steps),score_drop=m[j],at_confirmation=m[l],
                   to_confirmation=chain(m[p:l+1]),score_drop_minus_old_s=(j-v)/10)
        if k in truth.index:
            t=truth.loc[k]
            assert abs(t.h0-u/10)<.001 and abs(t.d0-v/10)<.001
            assert [p,j,l]==[round(s*10) for s in [t.h,t.d,t.accepted]]
            row.update(legacy_last20_to_drop=t['mode'])
        out.append(row)
    a=pd.DataFrame(out);b=pd.DataFrame(cuts)
    s=pd.DataFrame(observed); save(a,'cases');save(b,'legacy_switches');save(s,'switches')
    cross=[]
    for group,g in [('all48',a),*list(a.groupby('split'))]:
        w=b[(b.case_no.isin(g.case_no))&(b.old==4)&(b.new==1)&b.case_no.isin(g.loc[g.switch_n==1,'case_no'])]
        r=s[(s.case_no.isin(g.case_no))&(s.old==4)&(s.new==1)&s.case_no.isin(g.loc[g.score_switches==1,'case_no'])]
        cross.append(dict(score_n=g.score_n.sum(),score4=g.score4_n.sum(),score4_share=g.score4_n.sum()/g.score_n.sum(),score_all4=sum(g.score_path=='4'),
            score_to1=sum(g.score_path=='4→1'),score_any_switch=sum(g.score_switches>0),
            score_noswitch_to_confirmation4=sum(g.to_confirmation=='4'),score_drop4=sum(g.score_drop==4),
            score_4to1_median_s=r.before_drop_s.median(),score_4to1_min_s=r.before_drop_s.min(),score_4to1_max_s=r.before_drop_s.max(),
            split=group,n=len(g),summary4=sum(g.mode_name==4),any_switch=sum(g.flight_switch_n>0),
            flight_frames=g.flight_n.sum(),flight_missing=g.flight_missing.sum(),flight_mode_coverage=1-g.flight_missing.sum()/g.flight_n.sum(),
            heavy_frames=g.heavy_n.sum(),heavy_known=g.heavy_known_n.sum(),heavy_code4_frames=g.heavy_code4_n.sum(),
            heavy_code4_share=g.heavy_code4_n.sum()/g.heavy_n.sum(),heavy_switched=sum(g.switch_n>0),mid4=sum(g.at55==4),
            all4=sum(g.first_lift_all4),at_drop4=sum(g['drop']==4),only4to1=len(w),before_drop_median_s=w.before_drop_s.median(),
            before_drop_min_s=w.before_drop_s.min(),before_drop_max_s=w.before_drop_s.max(),
            truth_n=g.e85_reference.sum(),score_changed=sum(g.score_path.ne(g.first_lift_path)),
            confirmed_changed=sum(g.to_confirmation.notna()&g.to_confirmation.ne(g.first_lift_path)),
            donor_mid4=sum(g.donor_mid==4),donor_equal=sum(g.donor_match),both_mid4=sum((g.at55==4)&(g.donor_mid==4)),
            replay_verified=sum(g.confirmed_replay)))
    t=pd.DataFrame(cross);save(t,'counts')
    cols=['case_no','split','mode_name','score_path','score_at10','score_at55','score_at90','score_drop','score4_share','score_n','score_known_n','score_switches','to_confirmation','donor_mid','donor_match','e85_reference','confirmed_replay','replay_baseline_eligible']
    save(a[cols],'score_modes')
    assert not a[cols].isna().any().any()
    assert len(a)==48 and len(a.query("split=='later18'"))==18
    assert a.score_switches.sum()==len(s)
    assert a.score_n.sum()==a.score_known_n.sum() and (a.score_at55==a.at55).all()
    assert a.score_switches.eq(a.score_path.str.count('→')).all()
    assert a.query("split=='later18'").e85_reference.all()
    print(t.T.to_string());print(pd.crosstab(a.score_path,a.split))
    print(a.query("split=='later18'")[['case_no','first_lift_path','score_path','to_confirmation','legacy_last20_to_drop','donor_mid']].to_string(index=False))
if __name__=='__main__':run()
