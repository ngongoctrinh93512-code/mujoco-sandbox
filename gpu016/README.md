# GPU016 仿真代码快照

2026-12-29 只读导出。此目录对应服务器 /data 下的选定工程。文件名和模块布局沿用 Linux。与根目录在 Windows 上适配的独立驾驶舱分开。不要将本目录整体覆盖到服务器上。

## 快速定位

| 目标 | 入口及运行关系 |
|---|---|
| 撒肥物理 | [core](agri_mujoco_sim/core) 的飞控、机型和风场 → [fertilizer](agri_mujoco_sim/fertilizer) 的供料、弹道、沉积和 Gymnasium 环境 |
| 撒肥驾驶舱 | [spread_v3](agri_mujoco_sim/spread_v3) 中 server31.py 调用 physics_v3.py，check31.py 做场景和四模式验证。另存 spread_v2_1228 和 three_bunds_v31_Yre2rr42 对照实验 |
| 校准、回放和逆强化学习 | spread_v3 的 step1、1b、1c → step2 闭环 → step3a、3b 生成真实场景 → step4a 行为分析 → step4b 四策略对照。out 中保留部分标定与汇总 |
| PPO 训练 | [rl](agri_mujoco_sim/rl) 的 train_ppo_principal_agent.py、refine_ppo_social.py 和 study_yuxiaowei_rl_spreading.py。后者用简化环境训练，用 MuJoCo 评估。输入 22 维、输出速度、高度、剂量和转速四个控制量 |
| PPO 评估 | eval_yuxiaowei_saved_ppo.py 需要真实地块及标定。9 份农业权重在 [outputs](agri_mujoco_sim/outputs)，包含 4 份基础 PPO、3 份残差 PPO 和 2 份喷洒 PPO。驾驶舱的 v3_avoid 仍为规则控制，权重未接入在线服务 |
| 植保喷洒 | [spraying](agri_mujoco_sim/spraying) 和 rl/train_spray_ppo_dual_frontier.py |
| 吊运 | [zhushan_env](bamboo_mujoco_sim/zhushan_env) 含 fpv_game_server.py、env_gym.py、rl_starters 和 experiments。7 份权重位于 experiments。另含 [v2.7](bamboo_mujoco_sim/zhushan_env_v27)、v3、v4 和 v5_irl |
| 其他策略和世界模型 | zhushan_policy_20261229、zhushan_wam_race_20261229、pilot_inversion_v26_gpu016、wam_v26_gpu016、swapwam 系列 |
| 上游工具 | dji_agras_db_20261219 数据建库、fp_bunds_imagery_20261209 田埂推理、jl1_nanping_jiangxi_spreading_z18_20261022 遥感处理、nanping_roads_v3_20261225 道路和 bamboo_econ_20261103 经济模型。仅收录部分相关代码 |

## 完整性和缺口

- [MANIFEST.csv](MANIFEST.csv) 逐项记录 3,070 个文件的相对路径、字节数和入库 SHA-256。original 表示与本次取回的内容一致，masked 表示对账号、主机或联系信息做了替换。不得将替代值当作真实输入。使用本地私有配置重新映射账户和数据。
- 对农业、吊运、竹山策略、竹山 WAM 四个主要工程复查 Python 文件清单，排除第三方环境、缓存、隐藏目录、macOS 元数据和备份后覆盖 906 份。其余工程按关联选择。不是整个服务器镜像。
- [环境记录](environment.json) 中各组第一项是 Python 版本，其后是抽查到的依赖版本。宿主机和 test1 分开。CoreX 版 PyTorch 面向服务器硬件，不能把清单直接用于 Windows。原工程 requirements.txt 未覆盖训练用 PyTorch。
- 仍需补齐原始遥测、田块和田埂栅格、正射影像、场景网格、真实轨迹、外部模型与大型训练集。撒肥 scenes31 在原工作电脑本地副本。新克隆不能直接运行全部仿真。没有复制账户、浏览器配置、远程登录脚本、整套虚拟环境、视频和全部报告。
- 服务器代码保留 /data 路径、Linux 命令和部分外部服务依赖。运行前先指定隔离的输入、输出路径，确认不会调用线上服务、写原始数据或执行部署。权重仅检查归档完整性，未反序列化或重训。仅加载可信来源的模型。
- 建议先恢复独立数据目录与真实地块映射，再用固定种子对比已有规则和已保存 PPO 的落埂率、欠施率、耗时与质量守恒。静态校验不能代替复现实验。

在此目录执行 python verify_snapshot.py 可离线核验清单。该脚本不导入服务器模块，不运行训练。
