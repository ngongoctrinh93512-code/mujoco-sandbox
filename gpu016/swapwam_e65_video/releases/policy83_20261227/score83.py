"""Offline E83 paired scoring. Run in E83 with python3 -Bu score83.py.
Only result/ is written. No policy re-fitting, simulation imports or network calls.
"""
from pathlib import Path
from itertools import combinations
from collections import Counter
import hashlib,json,csv,re
import numpy as np
from fit83 import check,pair
from batch83 import plan
from pilot83 import predict,OPTIONS
ARMS=('keep','fast','tuned','meter','still','video')
FEATURES={'meter':14,'still':18,'video':23}
B=20000
SEED=831753
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_rows(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
def model_check(model,kind):
    assert model['variant']==kind
    for i in ('0','1'):
        w=model[i];b=np.asarray(w['coef']);s=np.asarray(w['scale']);c=np.asarray(w['center'])
        assert c.shape==s.shape==(23,) and b.shape==(5,24)
        assert np.isfinite(np.r_[c,s,b.ravel()]).all() and (s>=.025-1e-10).all()
        assert not np.any(b[:,FEATURES[kind]+1:]) and len(w['counts'])==5
        assert 0<min(w['counts']) and sum(w['counts'])==w['n']<=160
def choose(model,s,z):
    if isinstance(model,str):return int(model[s])
    w=model[str(s)];v=np.clip((np.asarray(z)-np.array(w['center']))/np.array(w['scale']),-3.,3.)
    # Independent row-by-row Q evaluation, including the signed intercept.
    a=np.asarray(w['coef'])
    q=a[:,0]+(a[:,1:]*v).sum(axis=1)
    ref=predict(model,s,z)
    assert np.allclose(q,ref,atol=1e-11,rtol=1e-11) and np.isfinite(q).all()
    return int(np.argmax(ref))
def command_sequence(start,target):
    """The bridge applies one component increment each 0.25-s action step."""
    out=[];unit=(.5,.75,1.)
    for i,(x,y) in enumerate(zip(start,OPTIONS[target])):
        n=(y-x)/unit[i]
        assert abs(n-round(n))<1e-5
        out+=[((2,1),(3,4),(5,6))[i][int(n<0)]]*abs(round(n))
    return out
def episode(r,job,policy):
    ret=check(r);m=r['metrics'];spec=r['spec'];ds=r['decisions'];log=r['log']
    assert job['case']==r['case']==spec['case'] and spec['orders']==m['orders']==1
    assert spec['seed']==42 and spec['known'] and spec['wind']==0 and not spec['manual_input']
    assert spec['score73']=='reserve_receipt_time_energy_v1' and spec['physics']=='E80-wide'
    assert np.allclose(spec['kg'],[float(job['kg'])],rtol=0,atol=.00001)
    assert len(spec['kg'])==1 and abs(spec['initial_soc']-float(job['soc']))<1e-5
    assert m['delivered'] in (0,1) and m['low'] in (0,1)
    assert np.isfinite([m['kg'],m['wh'],m['seconds'],ret]).all()
    assert m['wh']>=0 and m['seconds']>0 and abs(m['kg']-m['delivered']*spec['kg'][0])<.0001
    assert len(r['receipts'])==m['delivered'] and all(v[3] and v[4] and v[5]>=100 for v in r['receipts'])
    assert abs(sum(r['score']['components'].values())-ret)<1e-7
    assert len(ds)<=2 and log and len(log)==r['steps']
    assert all(i==v[0] and re.fullmatch(r'[0-9a-f]{64}',v[1]) and v[2] in (0,1,2,3,4,5,6,12) and np.isfinite(v[3]) for i,v in enumerate(log))
    cmd=[v[2] for v in log]
    edits=[sum(v in (k,k+1) for v in cmd) for k in (1,3,5)]
    assert edits==r['score']['edits'] and sum(edits)==r['updates']
    if m['finished']:
        assert [v[1] for v in r['records']]==['launch','hook','release','receipt','land']
        assert cmd.count(12)==1 and len(r['landings'])==1
        end=r['records'][-1];assert bool(m['low'])==(end[4]<20)
        assert abs(end[0]-m['seconds'])<.001 and abs(end[8]-m['wh'])<.001
    else:
        assert cmd.count(12)<=1 and m['failure']
    # With a single load, requested target changes expand to contiguous increments.
    requested={};last=(0.,0.,0.)
    for s,e in enumerate(ds):
        z=e['z'];j=e['step'];target=choose(policy,s,z)
        assert 0<=j<len(log) and e['a']==target and 0<=target<5
        assert np.isfinite([*z,e['clock'],e['progress'],e['image_time'],e['prior']]).all()
        assert e['progress']>=(.1,.55)[s] and e['clock']<=m['seconds']+1e-4
        assert abs(z[5]-log[j][3])<.0001 and np.allclose(z[11:14],last,atol=1e-5)
        assert (z[-1] in (2,3) and 0<=e['image_time']<=e['clock']) or (e['image_time']==-1 and not any(z[14:]))
        if s:assert j>ds[s-1]['step'] and e['clock']>ds[s-1]['clock']
        for p,c in enumerate(command_sequence(last,target),start=j):
            assert p not in requested
            if p<len(cmd):requested[p]=c
        last=OPTIONS[target]
    assert requested=={i:v for i,v in enumerate(cmd) if 1<=v<=6}
    assert not cmd.count(12) or not ds or cmd.index(12)>ds[-1]['step']
    track=np.asarray(r['track'],float)
    assert track.shape==((len(log)+3)//4,10) and np.isfinite(track).all()
    assert np.allclose(track[:,7],[q[3] for q in log[::4]],atol=.00006,rtol=0)
    assert np.all(np.diff(track[:,0])>=0)
    loaded=track[track[:,-1]==6]
    return dict(case=r['case'],arm=r['arm'],finished=int(m['finished']),failure=m['failure'],low=m['low'],
                delivered=m['delivered'],kg=m['kg'],seconds=m['seconds'],wh=m['wh'],reward=ret,
                steps=r['steps'],choices=''.join(str(e['a']) for e in ds) or '-',n_decisions=len(ds),
                speed_cmds=edits[0],lateral_cmds=edits[1],height_cmds=edits[2],
                avg_horizontal=float(np.hypot(loaded[:,4],loaded[:,5]).mean()) if len(loaded) else None,
                avg_vz=float(loaded[:,6].mean()) if len(loaded) else None,
                mean_cross=float(np.abs(loaded[:,2]).mean()) if len(loaded) else None,
                final_soc=r['records'][-1][4] if m['finished'] else None)
def aligned(x,y):
    change=pair(x,y)
    # At the first different command the observation, decision time and features are still shared.
    def prefix(q):
        return [{k:v for k,v in e.items() if k!='a'} for e in q['decisions'] if change is None or e['step']<=change]
    assert prefix(x)==prefix(y)
    if change is None:
        assert x['decisions']==y['decisions'] and x['track']==y['track']
    else:
        # Two intentions can share initial trim resets, e.g. 1→3 versus 1→4.
        divergent=[a['step'] for a,b in zip(x['decisions'],y['decisions']) if a['a']!=b['a']]
        assert divergent and divergent[0]<=change<divergent[0]+8
    return change

def image_rows(r,models):
    # Same-observation feature tests, not additional simulated flights.
    rows=[]
    for e in r['decisions']:
        s=e['s'];z=e['z'];repeat=z[:18]+[0.]*4+[z[-1]];blank=z[:14]+[0.]*9
        picks={k:choose(m,s,z) for k,m in models.items()}
        assert picks['still']==choose(models['still'],s,repeat)
        assert picks['meter']==choose(models['meter'],s,blank)
        v=models['video']
        rows.append(dict(case=r['case'],s=s,step=e['step'],clock=e['clock'],progress=e['progress'],image_time=e['image_time'],
             age_s=e['clock']-e['image_time'] if e['image_time']>=0 else None,views=int(z[-1]),
             x=z[14],y=z[15],sx=z[16],sy=z[17],dx=z[18],dy=z[19],dsx=z[20],dsy=z[21],
             **picks,video_repeat=choose(v,s,repeat),video_no_tag=choose(v,s,blank),
             motion_pixels=float(np.hypot(*z[18:20])),speed_trim=z[11],lateral_trim=z[12],height_trim=z[13]))
    return rows
def mean(v):return float(np.mean(v)) if len(v) else None
def aggregate(rows):
    good=[x for x in rows if x['finished']]
    def total(k,x=rows):return float(sum(t[k] for t in x))
    def avg(k):return mean([x[k] for x in good if x[k] is not None])
    return dict(n=len(rows),finished=len(good),reasons=dict(Counter(x['failure'] for x in rows if x['failure'])),
            low=int(total('low')),signed=int(total('delivered')),kg=total('kg'),total_wh=total('wh'),total_s=total('seconds'),
            finished_wh=total('wh',good),finished_s=total('seconds',good),mean_wh=avg('wh'),mean_s=avg('seconds'),
            all_reward=mean([x['reward'] for x in rows]),mean_vxy=avg('avg_horizontal'),mean_vz=avg('avg_vz'),
            mean_abs_cross=avg('mean_cross'),choices=dict(Counter(x['choices'] for x in rows)),
            actions=[dict(Counter(t['choices'][s] for t in rows if t['n_decisions']>s)) for s in [0,1]])
def interval(x):
    if not len(x):return dict(n=0,mean=None,lo=None,hi=None)
    # Reuse the same resampling indices for all statistics of a given sample size.
    v=np.asarray(x,float);rng=np.random.default_rng(SEED)
    sim=v[rng.integers(len(v),size=(B,len(v)))].mean(1)
    lo,hi=np.quantile(sim,[.025,.975])
    return dict(n=len(v),mean=float(v.mean()),lo=float(lo),hi=float(hi),sum=float(v.sum()),
                lower=int((v< -1e-7).sum()),same=int((np.abs(v)<=1e-7).sum()),higher=int((v>1e-7).sum()))
def contrast(left,right,raw,metrics,ids):
    out=[]
    for i in ids:
        u,v=metrics[i,left],metrics[i,right]
        diff=aligned(raw[i,left],raw[i,right])
        same=bool(u['finished'] and v['finished'] and abs(u['kg']-v['kg'])<1e-6)
        row=dict(case=i,arm=left,ref=right,first_step=diff,behavior_changed=int(diff is not None),
                 left_choices=u['choices'],ref_choices=v['choices'],common=int(same),
                 failed_delta=v['finished']-u['finished'],low_delta=u['low']-v['low'],reward=u['reward']-v['reward'])
        for key in ['wh','seconds','avg_horizontal','avg_vz','mean_cross']:
            row[key]=u[key]-v[key] if same and u[key] is not None and v[key] is not None else None
        out.append(row)
    good=[row for row in out if row['common']]
    obj={k:interval([r[k] for r in out if r[k] is not None]) for k in ['wh','seconds','reward','failed_delta','low_delta','avg_horizontal','avg_vz','mean_cross']}
    obj.update(common=len(good),changed=sum(r['behavior_changed'] for r in out),common_reward=interval([r['reward'] for r in good]))
    for k in ['wh','seconds']:
        for name,arm in [('ref',right),('arm',left)]:
            obj[name+'_'+k]=sum(metrics[r['case'],arm][k] for r in good)
        obj['pct_'+k]=100*obj[k]['sum']/obj['ref_'+k] if obj['ref_'+k] else None
    return out,obj
def summarize_vision(images):
    both={}
    for r in images:both.setdefault(r['case'],[]).append(r)
    pairs=[p for p in both.values() if len(p)==2]
    def counts(xs):
        ages=[r['age_s'] for r in xs if r['age_s'] is not None]
        return dict(n=len(xs),available=len(ages),age_median=float(np.median(ages)) if ages else None,
            age_max=max(ages,default=None),motion_px=mean([r['motion_pixels'] for r in xs if r['views']]),
            nonzero_delta=sum(any(r[k]!=0 for k in ('dx','dy','dsx','dsy')) for r in xs),
            **{'vs_'+k:sum(r['video']!=r[k] for r in xs) for k in ['video_repeat','video_no_tag','still','meter']})
    fields=('image_time','x','y','sx','sy','dx','dy','dsx','dsy','views')
    return dict(all=counts(images),by_stage=[counts([r for r in images if r['s']==j]) for j in [0,1]],
                two_stage_tasks=len(pairs),same_tag_both_stages=sum(x['views']>0 and all(x[k]==y[k] for k in fields) for x,y in pairs))
def report(summary):
    arms=summary['arms'];pairs=summary['pairs'];vis=summary['images'];v=vis['all']
    def fmt(n,d=2):return '—' if n is None else f'{n:.{d}f}'
    def ci(q,d=2):return '—' if not q['n'] else f"{fmt(q['mean'],d)} [{fmt(q['lo'],d)}, {fmt(q['hi'],d)}]"
    lines=['# E83 已知长线首单策略对照','',
        '32 个任务用于拟合，16 个任务留给策略比较。每组使用相同的任务、载荷、初电和物理种子。先报告全部任务的失败、低电及收益，再比较同一任务两组都完成且交付等量时的时间和模拟耗能。留出任务与训练任务同日，且此前用于环境校准。','',
        '|策略|落稳 / 16|低电|签收|总模拟 Wh|总秒|完成组平均 Wh|完成组平均秒|全组平均收益|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in ARMS:
        w=arms[k]
        lines.append(f"|{k}|{w['finished']}|{w['low']}|{w['signed']}|{fmt(w['total_wh'])}|{fmt(w['total_s'])}|{fmt(w['mean_wh'])}|{fmt(w['mean_s'])}|{fmt(w['all_reward'],6)}|")
    lines+=['','总消耗包括提前失败前的实际积分。提前停止没有节能信用。低电按原环境的落地或失败终止电量低于 20% 计。失败明细在 episodes.csv，收益为原单任务未折扣回报，无货币单位。','',
        '## 逐任务配对','',
        '差值为左侧策略减右侧。耗能和时间负值表示减少，收益正值表示提高。括号内为按任务有放回抽样 20,000 次的 95% 百分位区间。收益保留全部 16 架。','',
        '|比较|共同完成|指令有分歧|平均 Wh 差|平均秒差|平均收益差|','|---|---:|---:|---:|---:|---:|']
    for k,w in pairs.items():
        lines.append(f"|{k}|{w['common']}|{w['changed']}|{ci(w['wh'])}|{ci(w['seconds'])}|{ci(w['reward'],6)}|")
    lines+=['','保持、恒加速、训练集选出的固定规则分别是 keep、fast、tuned，动作编号为 '+ '、'.join(summary['fixed'][k] for k in ARMS[:3])+'。meter 使用仪表，still 加入上次检测到的标志形状和位置，video 再加入多帧变化及有效帧数。','',
            '## 实际行为','',
            '|策略|两阶段选项序列及次数|重载巡航水平速度，米/秒|平均垂速，米/秒|横向坐标绝对值均值，米|',
            '|---|---|---:|---:|---:|']
    for k,w in arms.items():
        desc='，'.join(f'{seq} × {n}' for seq,n in sorted(w['choices'].items()))
        lines.append(f"|{k}|{desc}|{fmt(w['mean_vxy'])}|{fmt(w['mean_vz'])}|{fmt(w['mean_abs_cross'])}|")
    lines+=['','编号 0 为回到原参考，1 和 2 分别请求加减速 1 米/秒，3 和 4 横移正负 1.5 米并上抬 2 米。短横线表示尚未决策。重载巡航取 phase=6 的约一秒采样，各完成任务先分别求均值，再等权汇总。横向坐标按历史航线轴计算。','',
            '## 画面信息','',
            f"video 组 {v['n']} 次选项决策，{v['available']} 次有合成标志特征，距最后一次提取的中位时长为 {fmt(v['age_median'])} 秒。两个阶段都有决策的 {vis['two_stage_tasks']} 个任务中，{vis['same_tag_both_stages']} 个复用了同一组有效特征。图像内容来自挂区模拟标志，不能据此推断飞手使用的实际视频或地形感知。",'',
            f"固定 video 的观测和权重，将四个跨帧差值置零、保留帧数，动作改变 {v['vs_video_repeat']}/{v['n']} 次。把标志特征全置零改变 {v['vs_video_no_tag']}/{v['n']} 次。换用分别拟合的 still 或 meter 权重，分别改变 {v['vs_still']}、{v['vs_meter']} 次。该项只在相同已记录状态上重算选项，不能替代闭环对照。",'',
            '日志核验覆盖所有配对的首次不同命令前缀、决策特征、模型选项、修正指令和交付收益。没有保存逐步完整图像与动作掩码，无法从摘要重新提取像素或复算每个观测哈希。无统计显著性筛选，多个比较共享任务，区间只反映本批任务差异。不能据此推断整架低电、新山场表现或实飞收益。']
    return '\n'.join(lines)+'\n'
def load_rules(train,test,expected):
    wd=Path('weights');rules=read(wd/'rules83.json')
    assert set(rules)==set(ARMS) and rules['keep']=='00' and rules['fast']=='11' and re.fullmatch('[0-4]{2}',rules['tuned'])
    files=[wd/'rules83.json',Path('run/jobs.csv')]
    models={}
    for kind in FEATURES:
        assert rules[kind]==kind+'.json'
        p=wd/rules[kind];files.append(p)
        models[kind]=read(p);model_check(models[kind],kind)
    info=wd/'fit.json'
    if info.exists():
        files.append(info);fit=read(info)
        assert fit['train']==train and fit['holdout']==test and fit['exploration']==160
        assert fit['tuned']==rules['tuned']==''.join(str(np.argmax(v)) for v in fit['marginal'])
        assert len(fit['episodes'])==160
        assert {item[0] for item in fit['episodes']}=={i+'_'+arm+'.json' for i,arm,_ in expected}
        for name,digest,u,n in fit['episodes']:
            path=Path('learn')/name
            if path.exists():assert sha(path)==digest
    return rules,models,{str(p):sha(p) for p in files}
def evaluate(ids,jobs,rules,models,runs):
    metrics={};observed=[];images=[]
    for i in ids:
        for arm in ARMS:
            r=runs[i,arm];assert (r['case'],r['arm'])==(i,arm)
            metrics[i,arm]=episode(r,jobs[i],models.get(arm,rules[arm]))
            for e in r['decisions']:
                observed.append(dict(case=i,arm=arm,s=e['s'],a=e['a'],progress=e['progress'],clock=e['clock'],step=e['step'],
                    image_time=e['image_time'],prior=e['prior'],**{'z'+str(j):v for j,v in enumerate(e['z'])}))
        images+=image_rows(runs[i,'video'],models)
    groups={k:aggregate([metrics[i,k] for i in ids]) for k in ARMS}
    pairs={};details=[]
    for ref,arm in combinations(ARMS,2):
        rows,stats=contrast(arm,ref,runs,metrics,ids)
        details+=rows;pairs[arm+'-'+ref]=stats
    summary=dict(n_cases=len(ids),n_runs=len(metrics),n_prefix_checks=len(details),bootstrap=B,seed=SEED,
                 fixed={k:rules[k] for k in ARMS[:3]},arms=groups,pairs=pairs,images=summarize_vision(images))
    return summary,dict(episodes=list(metrics.values()),paired=details,decisions=observed,images=images)
def main():
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    train,ids,expected=plan()
    assert len(train)==32 and len(ids)==len(set(ids))==16 and not set(train)&set(ids)
    with open('run/jobs.csv') as f:jobs={row['case']:row for row in csv.DictReader(f)}
    rules,models,digests=load_rules(train,ids,expected)
    paths={(i,a):Path('test')/(i+'_'+a+'.json') for i in ids for a in ARMS}
    missing=[p.name for p in paths.values() if not p.is_file()]
    if missing:raise FileNotFoundError(f'{len(missing)} of 96 runs missing, e.g. {missing[:3]}')
    assert set(Path('test').glob('R*.json'))==set(paths.values())
    runs={k:read(p) for k,p in paths.items()}
    digests.update({str(p):sha(p) for p in paths.values()})
    print('Checking 96 runs, 240 matched prefixes and all decision commands',flush=True)
    summary,tables=evaluate(ids,jobs,rules,models,runs)
    summary['train']=train;summary['holdout']=ids
    brief=report(summary);out=Path('result');out.mkdir(exist_ok=True)
    for k,rows in tables.items():write_rows(out/(k+'.csv'),rows)
    (out/'inputs.sha256').write_text(''.join(f'{h}  {p}\n' for p,h in sorted(digests.items())))
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
    (out/'README_说明.md').write_text(brief)
    print(brief,flush=True)
if __name__=='__main__':main()
