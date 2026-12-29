# MuJoCo 隔离仿真

## T100S V3.3 · LAMMPS 联合版

[同田对照及结论](lammps_lab/v33_results/) · [模型与复现步骤](lammps_lab/t100s_rotor/) · [三维装配](lammps_lab/t100s_rotor/T100S_DS125L.glb) · [离线预览](lammps_lab/t100s_rotor/viewer.html) · [联合入口](lammps_lab/run_v33.py)

当前研究版本为 `t100s-v3.3`。LAMMPS 求解盘内颗粒互撞，按实拍重建的导片、盘面、轮毂与固定罩同步施力。盘面上方 85 mm 处模拟绞龙阻挡，向上越界颗粒单列剔除。按转速、流量回放盘缘样本，接入 MuJoCo 飞行和 A＋B 首次落点。V3.2 已停用，V3.1 仅作配对基线。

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
