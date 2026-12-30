# MuJoCo 隔离仿真

## 撒肥研究导航

当前分支 `research/v6-geometry-lammps` 使用 V3.4 LAMMPS 求解器对比甩盘几何。实机按 **T70P** 核对。V6 为来自 T100S 项目的候选结构，下面的计算结果不能当作 T70P 实测值。查原生 V6 的 C++ 求解器和离线浏览器请切到独立的 V6 分支。

**[阅读撒肥研究总报告](RESEARCH.md)** · [V3.4 六相位与同田回放](lammps_lab/v34_results/) · [低速颗粒逐粒追踪](lammps_lab/geometry_ab/slow_audit/) · [离线复核脚本](lammps_lab/geometry_ab/verify_slow.py)

在原生 V6 中，改变投料位置和初速度后，均速从 9.779 升至 12.172 m/s，低于 5 m/s 的比例从 26.68% 降到 7.36%。原始入口低速组有 74.2% 从未受过导片正压力。不同入口和导片条件下，互撞对均速的影响方向也会改变。

### 五项关键对照

| 研究问题 | 试验和数据 | 关键结果 |
|---|---|---|
| 低速颗粒为什么没有加速？ | [72 次对照](lammps_lab/geometry_ab/slow_audit/cases.csv) · [两粒轨迹](lammps_lab/geometry_ab/slow_audit/paths.png) · [投料位置](lammps_lab/geometry_ab/slow_audit/inlet.png) | 原生 V6 基线中，12,567 粒低速颗粒有 9,814 粒在外盘始终高于导片可接触高度 |
| 低速组对平均值的影响有多大？ | [五档速度门槛](lammps_lab/geometry_ab/speed_filter/) · [分组结果](lammps_lab/geometry_ab/speed_filter/summary.csv) | 只看 ≥5 m/s 的组，两套模型均速相差约 0.49–0.55 m/s。播幅计算仍保留全部有效出盘颗粒 |
| 更换导片后，互撞对出盘速度的影响有多大？ | [几何对照](lammps_lab/geometry_ab/) · [30 次结果](lammps_lab/geometry_ab/summary.csv) · [配对汇总](lammps_lab/geometry_ab/means.csv) | 开互撞相对关互撞，原盘均速增加 43.5%，只换导片降低 3.0%，换完整候选盘降低 3.7% |
| 出盘矢量如何影响播幅？ | [摩擦与弹道](lammps_lab/geometry_ab/width/) · [逐粒落点](lammps_lab/geometry_ab/width/particles.csv) · [行距曲线](lammps_lab/geometry_ab/width/spacing.csv) | 盘高 3.5 m、航速 6 m/s、静风基线下，中间 90% 质量宽 15.94 m，连续满足 CV ≤ 30% 的行距上限 6.75 m |
| 法向刚度与阻尼能否解释两套模型的均速差？ | [法向接触](lammps_lab/geometry_ab/normal/) · [单粒验证](lammps_lab/geometry_ab/normal/single.csv) · [整盘结果](lammps_lab/geometry_ab/normal/rotor.csv) | 只替换导片法向两项系数，三次均速从 12.1838 变为 12.1845 m/s，差值小于各起始条件间的波动 |

五项整盘基线均为 1000 rpm、0.55 kg/s、2.5 mm 颗粒。摩擦试验共 7 组 × 3 个起始角，法向试验共 4 组 × 3 个起始角。两者共用几何试验中的基线。各目录 README 说明了复算环境、分母和局限。

### 分支及目录

| 分支 | 用途与入口 |
|---|---|
| [main](https://github.com/ngongoctrinh93512-code/mujoco-sandbox/tree/main) | V3.3 联合基线、[同田验证](lammps_lab/v33_results/)、[A+B 单埂对照](lammps_lab/ab_results/) |
| [research/v4-rotor-ab](https://github.com/ngongoctrinh93512-code/mujoco-sandbox/tree/research/v4-rotor-ab) | [V3.4 盘内接触与配对样本](lammps_lab/t100s_rotor/coaxial/)接入 [V4 飞行与落点](gpu016/agri_mujoco_sim/spread_v4_t100s/) |
| [research/t70p-validation](https://github.com/ngongoctrinh93512-code/mujoco-sandbox/tree/research/t70p-validation) | [T70P 参数核对](lammps_lab/validation/T70P.md)、[原盘碰撞与能量验证、16 组参数试验](lammps_lab/validation/) |
| `research/v6-geometry-lammps` | 在上述验证分支上增加 [V6 候选几何、摩擦、法向接触与入口轨迹试验](lammps_lab/geometry_ab/) |
| [research/t100s-v6](https://github.com/ngongoctrinh93512-code/mujoco-sandbox/tree/research/t100s-v6/gpu016/agri_mujoco_sim/spread_v6_t100s) | 从 main 独立分出的 GPU016 原生 V6，含 C++ 盘内模型、飞行程序和浏览器轨迹归档 |

顶层 [lammps_lab](lammps_lab/) 存本地仿真与验证，[gpu016](gpu016/README.md) 存服务器项目快照，[terrain_b/flight_reference](terrain_b/flight_reference/) 存梯田航线研究参考数据。下文保留 V3.3 基线和早期实验说明。

## T100S V3.3 · LAMMPS 联合版

[同田对照及结论](lammps_lab/v33_results/) · [模型与复现步骤](lammps_lab/t100s_rotor/) · [三维装配](lammps_lab/t100s_rotor/T100S_DS125L.glb) · [离线预览](lammps_lab/t100s_rotor/viewer.html) · [联合入口](lammps_lab/run_v33.py)

此节基线版本为 `t100s-v3.3`。LAMMPS 求解盘内颗粒互撞，按实拍重建的导片、盘面、轮毂与固定罩同步施力。盘面上方 85 mm 处模拟绞龙阻挡，向上越界颗粒单列剔除。按转速、流量回放盘缘样本，接入 MuJoCo 飞行和 A＋B 首次落点。V3.2 已停用，V3.1 仅作配对基线。

同一块平田飞行五组，新版预测的横向 90% 落点宽度为 15.06 m，原版为 8.39 m。新版田外量同时上升，实测校准前不能据此加宽航线间距。

## 历史实验 · A＋B 盘缘模型

[研究结论与复现步骤](lammps_lab/ab_results/) · [运行入口](lammps_lab/terrain_ab.py) · [13 个场景汇总](lammps_lab/ab_results/summary.csv) · [65 组逐次结果](lammps_lab/ab_results/by_seed.csv)

用 B 阶段的航线观测约束合成田面高差，在同一条 MuJoCo 航迹和同一批 LAMMPS 出口颗粒上比较首次落点。假设高差 20 cm 时，低田向高田和高田向低田的平均落埂率为 11.73% 和 10.16%。结果仅适用于当前单埂试验，尚未验证整田收益。

## 原始资料与其他实验

- [B 阶段真实航线报告与 A 阶段强化学习参考数据](terrain_b/flight_reference/)
- [16 号机仿真与强化学习代码、入口和缺口清单](gpu016/README.md)
- [撒肥 PPO 和逆强化学习](gpu016/agri_mujoco_sim/rl)
- [LAMMPS Windows 安装和操作手册](lammps_lab/WINDOWS_GUIDE.md)
- [LAMMPS 接触试验方案](lammps_lab/TEST_PLAN.md)

服务器快照、LAMMPS 试验和本机开发环境分开管理。本仓库没有自动向服务器部署的任务。请勿提交原始遥测、账号、许可文件或本地环境。
