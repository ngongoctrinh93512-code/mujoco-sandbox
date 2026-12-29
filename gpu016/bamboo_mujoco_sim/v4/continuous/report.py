from pathlib import Path
import json,pandas as pd
here=Path(__file__).resolve().parent
def read(name):return json.loads((here/name).read_text())
stats=read('summary.json')
assert not stats['missing']
a=stats['groups']['day'];b=stats['groups']['confirm']
m=pd.read_csv(here/'missions.csv')
phase=pd.read_csv(here/'phases.csv')
fold=read('offset_scores.json')
diagnostics=[]
for pattern in ['implicit_*.json','fine_*.json']:
    for path in sorted((here/'runs').glob(pattern)):
        x=json.loads(path.read_text())
        diagnostics.append(dict(test=path.stem.split('_')[0],record_id=x['scene_id'],
            status=x['failure_reason'] or 'ok',requested=x['requested_laps'],released=len(x['deliveries']),
            final_phase=x['phase_ledger'][-1]['phase'],t_s=x['cycle_time_s'],energy_Wh=x['total_energy_Wh']))
pd.DataFrame(diagnostics).to_csv(here/'diagnostics.csv',index=False)
def failures():
    lines=[]
    for r in m[~m.dynamics_complete].itertuples():
        item=phase[phase.record_id==r.record_id].iloc[-1]
        lines.append(f'| {r.record_id} | {item.lap}/{r.requested_laps} | {item.phase} | {item.end_s:.1f} | {r.dynamics_failure} |')
    return '\n'.join(lines)
s=f"""# 连续吊运　整架次验收

在本目录打开 [replay.html](replay.html) 可逐趟查看 {a['pairable']+b['pairable']} 个架次的实测往返、端点仿真及分阶段用时与电耗。回放只使用仿真时钟，实测航线保持静止。包含超预算案例。失败记录列在下表。

**范围**　竹山 v2.1 的端点、每趟平均载重、风速、平台趟数均为给定条件。FABDEM 地形和风场、吊索、控制器随飞行更新。仿真不读取实测中间航点、架次用时或电耗。以真实平台趟数为条件，不预测一天应该飞几趟。没有经济学选择，也没有强化学习。

| 整架次指标 | 屏山同一作业日 | 82 个复验点 |
|---|---:|---:|
| 架次 / 平台趟数 | 32 / 108 | 82 / 392 |
| 完成全部卸载并降落 | {a['dynamics_complete']} | {b['dynamics_complete']} |
| 完成且在假设电池预算内 | {a['budget_ok']} | {b['budget_ok']} |
| 完成但超预算 / 超名义容量 | {a['exceeded']} / {a['nominal_exceeded']} | {b['exceeded']} / {b['nominal_exceeded']} |
| 用时 MAE，秒 | {a['time_MAE_s']:.2f} | {b['time_MAE_s']:.2f} |
| 用时 MdAPE | {a['time_MdAPE_pct']:.2f}% | {b['time_MdAPE_pct']:.2f}% |
| V3 单趟乘趟数用时 MdAPE | {a['naive_time_MdAPE_pct']:.2f}% | {b['naive_time_MdAPE_pct']:.2f}% |
| 起止电量有效 / 其中完成 | 32 / {a['obs_pp']} | 30 / {b['obs_pp']} |
| 耗电 MAE，百分点 | {a['battery_MAE_pp']:.2f} | {b['battery_MAE_pp']:.2f} |
| 耗电 MdAPE | {a['pos_battery_MdAPE_pct']:.2f}% | {b['pos_battery_MdAPE_pct']:.2f}% |
| V3 单趟乘趟数耗电 MdAPE | {a['naive_pos_battery_MdAPE_pct']:.2f}% | {b['naive_pos_battery_MdAPE_pct']:.2f}% |
| 逐趟可对齐架次 / 趟数 | {a['pairable']} / {a['pairable_laps']} | {b['pairable']} / {b['pairable_laps']} |
| 横向误差中位数 / 直线基线，米 | {a['cte_median_m']:.2f} / {a['line_cte_median_m']:.2f} | {b['cte_median_m']:.2f} / {b['line_cte_median_m']:.2f} |
| 离散 Fréchet 中位数，米 | {a['frechet_median_m']:.2f} | {b['frechet_median_m']:.2f} |
| 完成任务中机体离地峰值超 40 / 50 / 60 米 | {a['over40']} / {a['over50']} / {a['over60']} | {b['over40']} / {b['over50']} / {b['over60']} |

实测屏山 32 架次共 17,318 秒。连续仿真 15,081.10 秒，低估 12.92%。V3 单趟乘趟数为 15,782.19 秒，低估 8.87%。连续版只在最后一趟落地，删去中间重复降落后，缺失的作业时间更明显。没有逐点时间，尚不能分辨是挂钩、卸载、等待还是飞行速度导致。当天另有一架次记录 911 秒、平台 0 趟，未模拟。

**算例 R4210033698**　四趟实测 546 秒，连续仿真 550.77 秒。实测 98% 降至 22%，需求模拟为 1,792.41 Wh、83.27 个百分点。首起占 4.92 秒、13.52 Wh，末降占 11.93 秒、25.80 Wh。四趟的横向误差中位为 5.72 米，直线基线为 5.64 米。返程的横向绕行没有复现。

## 物理实现和判定

- 每架次只初始化一次 MuJoCo。首趟由 A 起飞，空载到 B，挂钩、提载，重载回 A 卸货。再出发时延续机体、吊索、时钟、风、驱动和电量状态。只将脱开的货物自由关节换成 B 点初始状态，假设移走已卸竹捆且下一捆已就绪。防摆指令队列在下次挂钩时从 B 点重建。所有趟使用同一平均载重。
- 控制器、计量和常规积分步长 2 ms。连续多趟在卸载触地停留时将每步物理积分细分为两个 1 ms 子步，控制器频率不变。单趟保留 V3 策略。R4210033698 回归全部 20 个已有遥测字段、1,439 帧逐值相同。分阶段时间与电耗按控制步积分，阶段归属按本步执行的控制分支，卸载触发时刻和该阶段末尾相差一个控制步。
- 电量百分点统一以名义容量 2,152.5 Wh 换算。假设满电出发，保留 10%，预算 1,937.25 Wh。超过预算仍继续计算需求，超额段不能当作实际可飞。电池预算、数值发散和姿态失败分开报告。没有电池健康度、温度和换电记录。prefix_laps_with_landing 只在模拟趟数内统计按末次实际仿真降落成本预留后的前缀趟数，不能当作最大续航。
- 用时、电耗及高度描述针对全部动力学完成任务，含超预算，V3 基线在同一子集比较。起止电量必须满足 0 ≤ 终值 < 初值 ≤ 100、平台有量测、差值与净耗电一致。复验 82 件中 43 件缺测，9 件含 −1 占位值。无效字段原样保留，观测值留空。没有逐点高度、时钟或相位电耗真值，曲线和分项仅是模拟值。地形不包含林冠或架空线。
- 平面误差限于动力学完成、KML 自动识别趟数等于平台记录的任务。按出现顺序逐趟、分方向各自以弧长重采样 51 点，横向误差为双向点至折线距离的中位数。每趟先合并两方向，再在架次内取中位数，最后架次间取中位数。采用与 V3 一致的巡航区间。复验点及单日样本参与过工程排错，均不视为全新盲测。

## 失败与诊断

| 记录 | 发生趟 / 计划趟 | 最后控制阶段 | 秒 | 模型状态 |
|---|---:|---|---:|---|
{failures()}

最后阶段和姿态翻转描述求解器记录，不能据此认定实地不可飞。diagnostics.csv 另外保留个别失败例改变积分步长或接触积分器的结果，均不替换主批。初版调试中发现再次挂钩时防摆队列沿用 A 点参考和触地时松绳发散，修正队列并细分接触步长后重新提交全部任务。

**独立偏差诊断**　取 V3 开发和工程组 39 个完成任务、34 个点，排除本批作业点与机号，最近端点相隔至少 647 米。用 V3 单趟乘趟数，扣去中间起降，并按每次 2.5 秒的再爬升近似连续成本。按点等权取每趟残差中位，耗电仅 22 件、17 个点有效。由此得到每趟加 25.69 秒、1.42 个百分点的敏感性方案。屏山用时和电耗 MdAPE 分别为 {fold['day']['time_MdAPE_pct']:.2f}% 和 {fold['day']['pos_battery_MdAPE_pct']:.2f}%，复验分别为 {fold['confirm']['time_MdAPE_pct']:.2f}% 和 {fold['confirm']['pos_battery_MdAPE_pct']:.2f}%。这是事后算术校正，不能证明具体等待来源，没有写入主控制器或电源模型。

## 文件和复现

- missions.csv 每架次一行，trips.csv 按趟列出需求与空间误差，phases.csv 按控制阶段列出时间和电耗。失败任务可能只有部分趟或阶段，完整需求留空。summary.json 包含配对误差和复验点重抽样区间。
- 在 gpu016 的 /data/bamboo_mujoco_sim/v4 下执行 bash continuous/launch.sh 运行 53 个 CPU 工作者。已存在的结果默认跳过，修改物理参数后须使用新的输出目录。依赖相邻 v3 的场景和轨迹，以及 v2.1 的原始架次表。
- 使用父目录 .venv 环境依次运行 python continuous/checks.py、python continuous/eval.py、python continuous/offset.py、python continuous/build_replay.py、python continuous/report.py。浏览器自检运行 ../v3/web/browser/bin/python continuous/qa.py。
"""
(here/'README.md').write_text(s)
