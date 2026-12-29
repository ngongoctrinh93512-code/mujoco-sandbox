"""Render the sealed E5 score summary and interactive diagnostic without a network."""
import json
from html import escape
from pathlib import Path
from e5_curve import OUT,chart_data,PAGE

def read(path):return json.loads((OUT/path).read_text())
def table(keys,rows):
    def row(k,r):return '<tr>'+''.join(f'<{k}>{escape(str(v))}</{k}>' for v in r)+'</tr>'
    return '<div class="tb"><table><thead>'+row('th',keys)+'</thead><tbody>'+''.join(row('td',r) for r in rows)+'</tbody></table></div>'
def section(name,intro,body,note):
    return f'<section class="detail"><h2>{name}</h2><p>{intro}</p>{body}<p class="fine">{note}</p></section>'
def signed(x):return f'{x:+.1f}' if abs(x)>.0001 else '0.0'
def main():
    data=read('results.json')
    sig=read('signs.json')
    chart=chart_data(sig)
    doc=PAGE.replace('__E5_DATA__',json.dumps(chart,allow_nan=False,separators=(',',':')))
    doc=doc.replace('固定 k 后，枚举所有恰好翻转 k 项的组合，每种组合等权。阴影表示能达到的最低和最高通过率，不是置信区间。','每种翻转组合等权。阴影表示这些组合能达到的最低和最高通过率。它没有统计置信区间的含义。')
    doc=doc.replace('模型实际选路','预测省电方向选路').replace('模型实际 · k','按方向选路 · k')
    doc=doc.replace("模型有 '+D.k","状态模型有 '+D.k")
    doc=doc.replace('</style>','''
    .detail h2{margin-bottom:7px}.tb{overflow:auto;margin:15px 0 12px}
    .detail table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}
    .detail th,.detail td{padding:10px 14px;text-align:right;border-bottom:1px solid #e3ece7}
    .detail th{color:#195d50;background:#eff6f2;font-size:13px}
    .detail th:first-child,.detail td:first-child{text-align:left}
    .detail td:first-child{font-weight:550}.detail p.fine{font-size:13px}
    .detail tbody tr:hover{background:#f7faf9}.detail b{color:var(--ink)}
    .foot{font-size:12px;margin:20px 0}
    @media print{.tb{overflow:visible}.detail td,.detail th{white-space:normal;padding:6px;font-size:11px}}
    </style>''')
    panels=data['panels']
    edge=panels['edge']
    m=data['models']
    prim=m['primary_full_vs_none']
    ci=prim['descriptive_interval_pp']
    base=m['models']['vla/no_future']['passed']
    full=m['models']['vla/trajectory']['passed']
    hist=data['sign_summary']['history']
    pred=data['sign_summary']['predicted']
    n=sig['groups']
    assert n==76 and data['seal']==read('sealed.json')
    f=sig['flips'][sig['actual']['k']]
    spec=[('zero','始终直线'),('negative_only','只看 −30 米一侧'),('positive_only','只看 +30 米一侧'),
          ('negative_first','两侧都看，−30 米优先'),('positive_first','两侧都看，+30 米优先')]
    blocks=[section('01　固定选路规则下的误差敏感性',
        f'当 {sig["actual"]["k"]} 项判断与历史不同时，所有同等数量的错误组合可以使 <b>{f["worst_passed"]} 至 {f["best_passed"]} 次</b>任务达标。按预测方向优先选择 −30 米的一侧，实际达标 {pred["negative_first"]} 次。',
        table(['决策使用的信息','历史平均能耗 · 达标数','模型预测能耗 · 达标数'],[[v,hist[k],pred[k]] for k,v in spec]),
        '达标要求完成全程、无违规、最低冠层净空至少 3 米。两个方向各有一个判断，表示绕行用电低于直线。均不省电就直飞。模型每条路线先平均两段历史的预测能耗，再比较大小。')]
    variants=[('no_future','无预测状态'),('energy_order','相对直线是否省电'),('terminal_energy','终点能耗差'),
              ('final_state','终点五项状态'),('trajectory','四时刻共 20 项状态')]
    rows=[]
    for k,v in variants:
        a,b=(m['models'][t+'/'+k] for t in ('no_vla','vla'))
        rows.append([v,a['passed'],b['passed'],f"{a['brier']:.4f}",f"{b['brier']:.4f}"])
    blocks.append(section('02　加入多少预测信息有帮助',
        f'固定 OpenVLA 特征，直接预测达标概率可完成 <b>{base}/{n}</b>，加入 20 项预测后为 <b>{full}/{n}</b>。相同任务中新增成功 {prim["wins"]} 次、损失 {prim["losses"]} 次，差值 {signed(prim["difference_pp"])} 个百分点。按 8 个地点前缀重采样的描述性 95% 区间为 {ci[0]:.1f} 至 {ci[1]:.1f} 个百分点。',
        table(['提供的预测','无 OpenVLA','有 OpenVLA','均方误差 · 无','均方误差 · 有'],rows),
        '表中达标数满分 76。均方误差基于全部 228 条候选分支，越低越好。两列都使用地图、可用电量和历史特征。只改变冻结的 OpenVLA 编码是否可见。每组均训练五次，先对概率取平均再选路。这里的省电判断分别输入两段历史，由模型学习取舍，与上表的固定规则有区别。'))
    names={'time':'用时','horizontal':'横向位置','altitude':'相对高度','swing':'摆角','energy':'能耗'}
    rows=[]
    for k,name in names.items():
        x=m['noise']['vla/trajectory'][k]
        rows.append([name,*[signed(x[s]['delta_vs_clean']) for s in ('0.5','1','2')],f"{100*x['1']['route_changed_fraction']:.1f}%"])
    blocks.append(section('03　单独扰动哪种预测会影响结果',
        f'在包含 OpenVLA 和 20 项预测状态的模型上，每次只扰动一类状态。表中为相对原来 {full} 次达标的平均增减，负数表示完成得更少。',
        table(['扰动通道','0.5 倍标准差','1 倍标准差','2 倍标准差','1 倍时改选的比例'],rows),
        '标准差来自预测值在各时刻的离散程度。每种设置使用 200 次高斯扰动，复用同一批飞行结果。这是敏感性分析，不能将其解释为真实设备的误差分布。'))
    rows=[]
    for k,name in [('matched_edge','72 kg · 临界电量'),('light','54 kg · 临界电量'),('full','72 kg · 99% 电量')]:
        a=panels[k]
        rows.append([name,str(a['passed_branches'])+'/57',str(a['feasible'])+'/19',*a['n_with_0_1_2_3_routes']])
    mt=data['matched']['light']
    text=(f'减载后，{mt["only_variant"]} 条原先不达标的分支达标，{mt["only_edge"]} 条原先达标的分支未达标。'
          f'在双方都达标的 {mt["both"]} 条分支中，平均换电前单趟利润变化 {mt["common_mean_delta_lap_profit"]:+.2f} 元。') if mt['both'] else '没有可比的共同达标分支。'
    blocks.append(section('04　电量和配载怎样改变可行路线',
        '每个地点使用首次新扰动，按相同种子和路线配对。最后四列是分别有 0、1、2、3 条可行路线的任务数。',
        table(['工况','达标分支','至少一条可行','0 条','1 条','2 条','3 条'],rows),text+' 99% 电量模拟换电后重新出发，表中未扣出发前换电费用。'))
    cycles=data['cycles']
    stats=cycles['means_on_common']
    if stats:
        rows=[]
        for key,name in [('one_battery','同一电池连续两趟'),('two_batteries','中途换电再飞'),('diff','连续飞行减去中途换电')]:
            t=stats[key]
            rows.append([name,*[f'{t[z]:.2f}' for z in ['seconds','wh','revenue','fixed','net']]])
        body=table(['方案','周期秒数','耗电 Wh','收入（元）','固定换电费（元）','净额（元）'],rows)
    else:body='<p>没有两种方案都成功的地点，无法配对计算净额。</p>'
    blocks.append(section('05　连续飞两趟与中途换电',
        f'从 99% 电量起飞，直线往返，每趟 72 kg。连续两趟有 {cycles["continuation_pass"]}/19 处达标，中途换电有 {cycles["fresh_pass"]}/19 处达标。仅比较两者都达标的 {cycles["both_pass"]} 处。',
        body,'净额按全程收入减去时间成本、电费和固定换电费。周期时长包含换电等待，两种方案都计最后一次换电。第二趟扰动、落地与再次起飞流程有差异。两趟的结果不能外推整天的最优换电规则。'))
    cf=read('cf/summary.json')
    pre=read('cf/available.json')
    rows=[]
    for key,name in [('train','训练'),('validation','验证'),('test','测试')]:
        split=cf['full']['by_split'][key]
        rows.append([name,split['parents'],split['starts'],split['samples'],split['within_start_pairs']])
    blocks.append(section('06　OpenWAM 数据准备',
        '机械臂数据按来源轨迹和相同起点文件分组，分组间不共享父轨迹。以下是完整索引的数量。',
        table(['划分','父轨迹','起点','动作片段','同起点组合数'],rows),
        f'已实际验读 {pre["members"]} 个可用片段，校验了双相机、动作和时间戳。组合数含同类动作，不能当成独立样本。索引缺少终局标签。上述竹山结果来自状态预测模型和冻结的 OpenVLA 编码，尚未使用正式 OpenWAM 权重。'))
    term=m['models']['vla/final_state']['passed']
    overview=f'''<section class="detail"><h2>这次实验告诉了我们什么</h2>
    <p>19 个既有地点各跑 4 次新扰动，每次比较 3 条候选路线。{n} 个任务中，{edge["feasible"]} 个至少有一条路线达标，{n-edge["feasible"]} 个三条都失败。按同地点历史能耗的相对顺序选路可完成 {hist["negative_first"]} 个。这个结果依赖历史信息，不能直接代表新地点。</p>
    <p style="margin-top:10px">在相同的 OpenVLA 特征下，直接预测达标概率可完成 {base} 个任务，加入终点五项预测后为 {term} 个，加入四个时刻共 20 项预测后为 {full} 个。相比直接预测，最后一种方案在 {prim["changed_sites"]} 个地点改变了选路。这个小样本尚无法给出通用的最低预测维度。</p>
    <p style="margin-top:10px">下图单独考察一个简单决策规则。即使有同样多的省电判断和历史不符，结果也取决于具体错在何处。各地点的预测信息来自两次旧飞行的早期记录，选路不读取新扰动的真实未来。</p></section>'''
    doc=doc.replace('<section aria-label="判断错误与任务通过率">',overview+'<section aria-label="判断错误与任务通过率">')
    if edge['positive_booking_on_failure']:
        blocks.insert(4,section('为什么要单独核对收益',
            f'低电量组有 {edge["positive_booking_on_failure"]} 条未达标的分支仍记录了正的累计利润。若事后对每组直接挑选累计利润最高的路线，仅 {edge["argmax_raw_profit_passed"]}/{n} 个任务达标。','',
            '结算发生在任务的不同阶段。本报告先检查是否安全完成，再用飞行全程的时长、电量和实际换电次数重算两趟净额。'))
    foot='<p class="foot">竹山调运 · E5　/　Iluvatar BI-V150 · MuJoCo　/　380 个仿真回合，19 个既有地点。决策比较针对同地点新扰动，未验证陌生地形或实飞。</p>'
    doc=doc.replace('</main>','\n'.join(blocks)+foot+'</main>')
    assert '__E5_DATA__' not in doc and doc.count('<table>') in (5,6)
    (OUT/'report.html').write_text(doc,encoding='utf-8')
    print('report ready',len(doc))

if __name__=='__main__':main()
