# 可解释的单次试验入口

在 16 号机进入项目 v4 工作目录。已生成的候选地形、首趟前缀和实测文件留在同机。目录内 Python 模块按此工作目录执行。下列命令只做吊运物理仿真。

```bash
cd /data/bamboo_mujoco_sim/v4
source ../.venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiment.scenario experiment/example.json experiment/my_trial --check
python -m experiment.scenario experiment/example.json experiment/my_trial
```

第二条会创建新目录。每次试验使用不同输出目录，避免覆盖已有证据。先复制并编辑 example.json。选用一条原有路线做单因素对照时，只改下表中的一项。

| 想问什么 | 修改哪个字段 | 对应模块与边界 |
|---|---|---|
| 换场地 | site | 输入已有场景 ID。R4210033698 为实测样例，C0001 至 C0006 是同一个 B 的道路探针 |
| 换路线 | route, index | straight 直接飞，first 使用首趟前缀，corridor 使用地形走廊。后两者索引 0 至 4。C 类没有实测前缀，须用 corridor 或 straight |
| 哪项高度假设有影响 | controller | original 沿用旧控制。contour 和 low 的软目标分别为 34 和 25 米，速度策略相同。high 和 bare30 对应 34 和 25 米，但加强坡度降速并将垂直指令幅度限至 3 m/s。高度均以裸地为基准，实飞雷达参考面未知 |
| 更换载重、绳长、往返次数 | payload_kg, sling_m, laps | 每趟同质载荷。改绳长可能造成控制失配，要一起看挂钩、卸货结果 |
| 测不同风况 | wind_ms, wind_angle_deg, seed | 角度相对 A→B，0 为去程顺风，90 为横风。固定种子用于配对 |
| 机型与电量 | model, start_pct, reserve_pct | V4.1 入口必须指定 T100 或 T100S。按吊运模式空机质量、参考电池与满载悬停时间切换。预留与起始均以百分数填写。无电压衰减反馈，不能判定实际续航 |

输出 audit.json 是简表，engine.json 含逐阶段账本，telemetry.npz 为约 10 Hz 的仿真量。未完成时用时、电耗仅为中止前累计。功率来自模型，缺少实际电流电压。吊捆轴线采样净空只能筛查明显冲突，未建模详细树冠、电线或完整停机坪。一次任务完成只说明特定模型下的结果。研究用途，不作运行指导。

批量重算依次使用 forecast/README.md 和 terrain/README.md 复建输入，然后在 v4 目录运行。已有缓存的标签会被跳过，改模型时另建版本目录。首趟预测与 5 条候选闭环使用固定初版，增强版单独在平面验证。评估程序在运行结束后才打开目标轨迹和台账。

```bash
for mode in pilot replay set bare bare_set candidates road30 sensitivity
do
  python -m experiment.batch "$mode" 16
done
python -m experiment.joint
python -m experiment.score
python -m experiment.benchmark
python -m experiment.height_bounds
python -m experiment.report
```

其中 benchmark 在 continuous/ 任务完成后运行。score 中 bare_check 要求动力学完成、单趟在预算内、卸载偏差不超过 3 米、轨迹在图内、去程钩尖和返程竹捆外包近似到裸地最小采样距离均为正。bare30_check 另要求采样机体峰值不超过 30 米。检查覆盖巡航时的吊具，未保证每个积分步和装卸阶段无接触。full_cycles_90pct 是重复单趟含起降的整数折算，连续趟数看 continuous/ 的阶段累计。数值异常、超时不能推出物理不可能。
