"""Post-hoc simple policy audit. No refitting based on these tasks."""
from score83 import *
from fit83 import exploration_pair
from collections import defaultdict
def run():
    train,ids,expected=plan()
    rules,models,files=load_rules(train,ids,expected)
    jobs={q['case']:q for q in csv.DictReader(open('run/jobs.csv'))}
    names=(*ARMS,'back','bend')
    rules.update(back='10',bend='13')
    raw={};metrics={};groups={};pairs={};rows=[];ps=[]
    for k in names:
        for i in ids:
            r=read(Path('test' if k in ARMS else 'extra')/(i+'_'+k+'.json'))
            assert r['case']==i and r['arm']==k
            raw[i,k]=r;metrics[i,k]=episode(r,jobs[i],models.get(k,rules[k]))
        groups[k]=aggregate([metrics[i,k] for i in ids])
    for left,right in combinations(names,2):
        data,score=contrast(left,right,raw,metrics,ids)
        rows+=data;pairs[left+'-'+right]=score
    for i in ids:
        for k in ('video','bend','back','keep','meter'):
            a=raw[i,k];b=raw[i,'fast']
            if not (a['metrics']['finished'] and b['metrics']['finished']):continue
            def phases(q):
                g=np.array(q['track']);w=q['records']
                start=q['decisions'][1]['clock']
                end=g[np.flatnonzero(g[:,9]==7)[0],0]
                assert w[1][0]<start<end<=w[2][0]<w[-1][0]
                assert np.all(g[:,7]>55)
                wh=(q['spec']['initial_soc']-np.interp(end,g[:,0],g[:,7]))*20.4
                return np.array([end,w[2][0]-end,w[-1][0]-w[2][0],wh,w[2][8]-wh,w[-1][8]-w[2][8]])
            d=phases(a)-phases(b)
            assert abs(sum(d[:3])-(a['metrics']['seconds']-b['metrics']['seconds']))<.001
            assert abs(sum(d[3:])-(a['metrics']['wh']-b['metrics']['wh']))<.001
            ps.append(dict(case=i,arm=k,cmd=metrics[i,k]['choices'],to_unload_s=d[0],handoff_s=d[1],home_s=d[2],to_unload_wh=d[3],handoff_wh=d[4],home_wh=d[5]))
    out=Path('post');out.mkdir(exist_ok=True)
    write_rows(out/'phases.csv',ps);write_rows(out/'paired.csv',rows)
    (out/'scores.json').write_text(json.dumps(dict(arms=groups,pairs=pairs),indent=1,allow_nan=False)+'\n')
    lines=['# E83 追加检验　把学到的动作写成固定规则，还差多少','',
        '首次看到留出任务的策略组合后，另加两条简单规则。对 16 个任务各跑两次，和原六组逐项核对。它们在第一个决策点加速 1 米/秒，第二个决策点分别恢复原线（back）或按横向正 1.5 米、抬高 2 米修正参考路线（bend）。这两组不属于事前选择，复用同一批任务，只用于定位机制。','',
        '|对照|共同完成|分歧任务|每单模拟 Wh 差及 95% 区间|每单时间差及 95% 区间，秒|','|---|---:|---:|---:|---:|']
    for name in ['video-back','video-bend','fast-back','fast-bend','back-bend']:
        v=pairs[name];c=lambda k:'%.2f [%.2f, %.2f]'%tuple(v[k][x] for x in ('mean','lo','hi'))
        lines.append(f"|{name}|{v['common']}|{v['changed']}|{c('wh')}|{c('seconds')}|")
    lines+=['','左列减右列。每条配对按任务重抽 20,000 次，区间仅说明当前任务波动。提前停止不享受节能信用。','',
        '## 比持续加速省在什么地方','',
        '|组别|起飞至卸区，秒|卸区至解除挂接，秒|之后至落稳，秒|起飞至卸区，Wh|卸区至解除挂接，Wh|之后至落稳，Wh|','|---|---:|---:|---:|---:|---:|---:|']
    for k in ('video','bend','back','keep','meter'):
        data=[list(v.values())[3:] for v in ps if v['arm']==k]
        lines.append('|'+k+'|'+'|'.join('%.2f'%q for q in np.mean(data,0))+'|')
    lines+=['','相对持续加速的分段差值。卸区起点用每秒轨迹首次进入卸区阶段近似，时刻有约 1 秒离散误差。此批轨迹均处在 55% 以上，按 20.4 模拟 Wh/点计算边界耗能，阶段合计核对最终积分。不能把边界差异直接解释为某项功率的因果效果。']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
if __name__=='__main__':run()
