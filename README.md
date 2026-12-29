# MuJoCo 隔离仿真

## T100S V3.2 · 实拍甩盘版

[模型说明与参数依据](lammps_lab/t100s_rotor/) · [三维装配](lammps_lab/t100s_rotor/T100S_DS125L.glb) · [离线预览](lammps_lab/t100s_rotor/viewer.html) · [新版入口](lammps_lab/terrain_t100s.py)

版本标识 `t100s-v3.2`。根据照片和视频重建两组对置导片、轮毂、固定罩和绞龙外形。默认俯视逆时针，盘径暂按 220 mm。新版把已有的盘内离散元出射样本接入 MuJoCo 和 A＋B 首次落点计算。下载仓库后可直接打开离线预览。下方 65 组数据属于原 A＋B 方案，V3.2 联合实验待开展。

## T100S 撒肥仿真 · A＋B 联合版

[研究结论与复现步骤](lammps_lab/ab_results/) · [运行入口](lammps_lab/terrain_ab.py) · [13 个场景汇总](lammps_lab/ab_results/summary.csv) · [65 组逐次结果](lammps_lab/ab_results/by_seed.csv)

用 B 阶段的航线观测约束合成田面高差，在同一条 MuJoCo 航迹和同一批 LAMMPS 出口颗粒上比较首次落点。假设高差 20 cm 时，低田向高田和高田向低田的平均落埂率为 11.73% 和 10.16%。结果仅适用于当前单埂试验，尚未验证整田收益。

## 原始资料与其他实验

- [B 阶段真实航线报告与 A 阶段强化学习参考数据](terrain_b/flight_reference/)
- [16 号机仿真与强化学习代码、入口和缺口清单](gpu016/README.md)
- [撒肥 PPO 和逆强化学习](gpu016/agri_mujoco_sim/rl)
- [LAMMPS Windows 安装和操作手册](lammps_lab/WINDOWS_GUIDE.md)
- [LAMMPS 接触试验方案](lammps_lab/TEST_PLAN.md)

服务器快照、LAMMPS 试验和本机开发环境分开管理。本仓库没有自动向服务器部署的任务。请勿提交原始遥测、账号、许可文件或本地环境。
