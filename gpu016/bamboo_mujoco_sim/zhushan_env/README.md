# ZhushanSlingEnv (`zhushan_env`)

> **2026-12-27 研究更新**　[逐趟校准、验收与 E64 复算](docs/11_E64.md) · [观测、动作与游戏接口](docs/环境与游戏接口.md) · [双机差异与 E63 断点](docs/14训练环境.md)
> 降阶最高 17 维，MuJoCo 最高 36 维。加载模型时逐项核对观测开关。16 有选址练习页，14 缺少 /ai。E64 仅供离线实验。旧版 PDF 与下文历史榜单不代表 E64 的效果。

> **山地毛竹无人机吊运 500 Hz 物理仿真与分层强化学习接口文档**
> 文档组织参照 [ManiSkill](https://maniskill.readthedocs.io/) 规范维护，面向强化学习研究者与算法工程师。两机环境核心相同，游戏服务有差异。

---

## 核心特性一览

| 维度 | 规格说明 |
| :--- | :--- |
| **标准 RL 接口** | 完全兼容 `gymnasium.Env`（已通过 `check_env`）、`AsyncVectorEnv` / `SyncVectorEnv` 并行封装与三层插件式策略接口 `BasePilotPolicy` |
| **双物理后端** | `backend="reduced"`（`< 0.5 ms/episode`，9D/13D/17D 观测，3D 动作）与 `backend="mujoco"`（500 Hz RK4 刚柔摆绳 3D 物理，20 Hz 控制，默认 22D；可叠加 4D 信号观测、6D 姿态和 4D 雷达张力观测至 `26D / 28D / 30D / 32D / 36D`，4D 残差动作） |
| **真实地理与树高** | 20 个四川屏山真实竹山林班（FABDEM 地形 + Esri z17 1 m 卫片 + **Meta 1 m 全球冠层树高模型 CHM**），覆盖坡度 `9.5°–41.4°`、斜距 `117–638 m`、廊道最高树高 `24.9 m` |
| **冠层感知越冠** | 新增 `canopy_aware_clearance=True`，基于真实 1 m CHM 执行起降场平滑过渡与前瞻爬坡越冠，20 林班 500 Hz 穿冠率由 `14/20 (70%)` 降至 `0/20 (0%)` |
| **山区信号遮挡与装卸标定（v2.1）** | 新增 `enable_signal_occlusion=True`（8 方位 DEM+CHM 天穹遮挡 + 三态 HMM RTK + OU 慢漂移 + 遥测冻结，仅扰动观测不扰动物理真值）、`include_signal_obs=True`（扩展 4D 信号观测至 26D/13D）、`dwell_calibration="empirical_f10_7"`（基于 51,355 条实飞吊运标定起卸载悬停与动张力 `calibrate_cable_dynamics=True`） |
| **多机型物理与电池** | 内置 `T100S`、`T100`、`T70`、`Future120` 气动/载重/非线性 LiPo 电池电压跌落模型，支持通过 `route_params` 与自定义扩展接入 `FC200` 等新机型 |
| **内置 Wrappers & Starters** | 域随机化（`DomainRandomizationWrapper`）、观测归一化（`ObservationNormalizeWrapper`）、安全奖励塑形（`SafetyShapingWrapper`）、一键向量化（`make_vec_env`）及零依赖 PPO / BC 残差启动脚手架 |
| **世界模型写实视频与 1:1 遥控器孪生（v2.3）** | Blender 4.2/4.3 CPU Cycles 双目无 HUD 渲染（`world_model_renderer.py`）、**2,161 条真实 10 Hz 飞手轨迹精确对齐**（`real_10hz_to_world_model.py` + 二阶阻尼摆重建）、像素级 **1:1 大疆 RC Plus 孪生**（`compose_dji_rc_hud.py`）与实时 MuJoCo `photoreal_visuals=True` / `render_dual_fpv()`（零物理漂移 `0.000e+00`） |
| **3D 遥控链路与混合气动（v2.1+ / v2.2）** | `rc_link_model.py`（ITU-R P.526 地形刃形衍射 + P.833-10 冠层穿透 + 4 种通讯模式）；`hybrid_aero.py`（NeuroBEM 零均值残差物理 + Split Conformal CVaR-95/99 + RAPTOR 首趟适应，纯 NumPy `158 μs/趟`） |
| **机身欧拉角与姿态接口（v2.3+）** | 约定 `intrinsic_ZYX_ENU`（匹配 `SE3Controller`）；默认零回归，始终在 `env.get_uav_attitude()`、`reset()/step() info`、`telemetry` 与在线 WS 帧输出 `uav_euler_deg/rad`、`uav_roll/pitch/yaw_deg/rad`、`uav_tilt_deg`、`uav_quat_wxyz`、`uav_angvel_rad_s`；设 `include_attitude_obs=True` 追加 6D 姿态观测 |
| **终版实飞策略与在线游戏（v2.2 / v2.3）** | `deploy_real_flight/`（`AeroLift v2.2` 3-Seed 集成 `131 KB` + `flight_advisor.py` 0.23 ms 推理）；公网可交互 3D 大疆 RC Plus 吊运游戏 `https://115.191.52.36:8449/`（`fpv_game_server.py`） |
| **真机数据与视觉渲染** | 附带 2,749 条真实 10 Hz 专家轨（1,259 万行 `expert_10hz/`）、MuJoCo 机载云台 FPV + 机腹吊钩画中画渲染器（16 核并行）与 Blender 4.2 写实 3D 毛竹林 FPV 管线 |

---

## 服务器部署路径（`gpu016` 与 `worker14`）

两台节点的项目根目录和解释器入口相同。迁移前请核对依赖、场景与服务版本。

| 资产 / 命令 | `gpu016`（主力开发 + 数据 + Blender） | `worker14`（高并发 RL 训练） |
| :--- | :--- | :--- |
| **代码与环境根目录** | `/data/bamboo_mujoco_sim/zhushan_env/` | `/data/bamboo_mujoco_sim/zhushan_env/` |
| **推荐 Python 解释器** | `/data/bamboo_mujoco_sim/.venv/bin/python` | `/data/bamboo_mujoco_sim/.venv/bin/python` |
| **20 林班 Meta 1 m 场景束** | `/data/bamboo_mujoco_sim/zhushan_env/scenes_20/` | `/data/bamboo_mujoco_sim/zhushan_env/scenes_20/` |
| **10 Hz 专家轨迹数据集** | `/data/bamboo_mujoco_sim/zhushan_env/expert_10hz/` | `/data/bamboo_mujoco_sim/zhushan_env/expert_10hz/` |
| **标准评测与基线权重** | `/data/bamboo_mujoco_sim/zhushan_env/experiments/` | `/data/bamboo_mujoco_sim/zhushan_env/experiments/` |
| **接口文档目录** | `/data/bamboo_mujoco_sim/zhushan_env/docs/` | `/data/bamboo_mujoco_sim/zhushan_env/docs/` |

> **共享超算 CPU 线程约束（必读）**：运行多进程并行采样或评测时，请始终附加 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`，防止 BLAS 线程风暴；MuJoCo 离屏渲染请附加 `MUJOCO_GL=osmesa`。

---

## 30 秒快速上手

### 1. 高速降阶后端（`backend="reduced"`，适合 PPO / SAC / Offline RL）

```python
import sys
sys.path.insert(0, "/data/bamboo_mujoco_sim")
import zhushan_env as ze

env = ze.ZhushanSlingEnv(
    backend="reduced",
    airframe="T100S",
    scene_id="A0009_S0026",
    wind_ms=2.0,
)
obs, info = env.reset(seed=42)
done = False
total_reward = 0.0
while not done:
    action = env.action_space.sample()  # [continue_logit, payload_ratio, speed_ratio]
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    done = terminated or truncated
print(f"laps={info['lap_idx']}, soc={info['soc_pct']:.1f}%, profit={total_reward:.2f} RMB")
env.close()
```

### 2. 500 Hz 3D 物理后端 + Meta 1 m 真冠层越冠（`backend="mujoco"`）

```python
import sys
sys.path.insert(0, "/data/bamboo_mujoco_sim")
import zhushan_env as ze

env = ze.ZhushanSlingEnv(
    backend="mujoco",
    airframe="T100S",
    scene_id="A0009_S0026",
    max_laps=1,
    wind_ms=2.0,
    anti_swing=True,
    canopy_aware_clearance=True,  # 开启 Meta 1 m 真实树高越冠控制律
)
summary = env.run_episode(ze.V5BaselinePolicy(), seed=42)
print(
    f"pass={summary['safety_passed']}, "
    f"min_bare_clr={summary['min_clearance_m']:.2f}m, "
    f"min_canopy_clr={summary['min_canopy_clearance_m']:.2f}m, "
    f"max_swing={summary['loaded_max_swing_deg']:.2f}deg"
)
env.close()
```

---

## 文档导航（ManiSkill 风格分册）

| 章节 | 文件 | 适用对象与核心内容 |
| :--- | :--- | :--- |
| **01 · 快速上手** | [docs/01_quickstart.md](docs/01_quickstart.md) | `gpu016`/`worker14` 环境配置、单环境与向量化启动、单元测试与冒烟验证 |
| **02 · 任务卡片与场景注册表** | [docs/02_tasks_and_scenes.md](docs/02_tasks_and_scenes.md) | 三层 RL 任务卡（选址 / 架次规划 / 500 Hz 轨控）、20 林班地形+Meta 树高全表、多机型物理参数表 |
| **03 · 核心概念：观测、动作与奖励** | [docs/03_concepts_obs_action_reward.md](docs/03_concepts_obs_action_reward.md) | 9D / 22D 观测空间逐维定义、3D / 4D 动作映射、10 态任务 FSM、逐项奖励公式、`info` 与终局字典规范 |
| **04 · Wrappers 与并行向量化** | [docs/04_wrappers_and_vectorization.md](docs/04_wrappers_and_vectorization.md) | `DomainRandomizationWrapper`、`ObservationNormalizeWrapper`、`SafetyShapingWrapper`、`make_vec_env` 与 CleanRL/SB3 接入模板 |
| **05 · 物理引擎、真实树高与 FPV** | [docs/05_simulation_canopy_and_fpv.md](docs/05_simulation_canopy_and_fpv.md) | 双后端物理机制、Meta 1 m CHM & Esri z17 接入、越冠控制律 20 林班审计、`geo_context` 7 层查询、MuJoCo/Blender FPV 渲染 |
| **06 · RL 基线、训练脚本与榜单** | [docs/06_rl_baselines_and_benchmarks.md](docs/06_rl_baselines_and_benchmarks.md) | `evaluator.py` 标准评测、`rl_starters/` 一键训练、离线预热 AWR+PPO 与双机已验证权重路径 |
| **07 · 自定义策略、场景与真机数据** | [docs/07_custom_tasks_and_data.md](docs/07_custom_tasks_and_data.md) | 继承 `BasePilotPolicy`、动态起点选址 API、新林班/新机型注册、`expert_10hz` 与全网 10 Hz 数据加载 |
| **08 · 统一 10 Hz + 增量 KML 数据库（v1.1 终版）** | [docs/08_unified_10hz_database_and_v21_plan.md](docs/08_unified_10hz_database_and_v21_plan.md) | `226,479` 条 10 Hz（6.05 亿帧，83,128 吊运）+ `380,695` 增量 KML、字段字典、实证标定参数与双节点路径 |
| **09 · v2.2 升级、AeroLift 终版 RL 与全量数据地图** | [docs/09_v22_aerolift_and_data_map.md](docs/09_v22_aerolift_and_data_map.md) | v2.2 冠顶硬碰撞/柔索默认校准、10Hz/KML/竹山v2 在 `gpu016` 与 `worker14` 的精确路径表与真机部署套件 |
| **10 · 高逼真世界模型视频、1:1 大疆 RC Plus 孪生与真实 10Hz 轨迹对齐** | [docs/10_photoreal_world_model_video.md](docs/10_photoreal_world_model_video.md) | Blender 双目无 HUD `.npz` 规范、2,161 条真实 10 Hz 飞手轨迹对齐、1:1 RC Plus HUD 合成、MuJoCo 写实网格升级与 PyTorch Dataset 读取示例 |

> 原合作者指南 [COLLABORATOR_GUIDE.md](COLLABORATOR_GUIDE.md) 与 [rl_starters/README.md](rl_starters/README.md) 仍保留兼容，推荐以本 `README.md` 及 `docs/`（以及整合版 PDF 手册 [docs/Zhushan_Env_v23_API_Reference.pdf](docs/Zhushan_Env_v23_API_Reference.pdf)）为最新 **v2.3** 权威接口参考。

---

## v2.3 变更日志（2026-12-22 · 世界模型写实双目视频、1:1 大疆 RC Plus 孪生与真实 10Hz 轨迹对齐）

- **离线写实双目世界模型渲染器（`world_model_renderer.py`）**：基于 Blender 4.2/4.3 LTS CPU Cycles（零触碰 GPU），融合 FABDEM + 3.2 km 远山柔雾棱线 + Meta 1 m CHM 实例化毛竹/阔叶/杉木/灌丛 + Esri z17 卫片纹理 + AgX + Mist Pass；输出 100% 无 HUD 的 `forward_fpv`（14.5 mm）与 `nadir_belly`（16.5 mm）双路 RGB 流及帧同步 6-DoF/动作/遥测 `.npz`；配套 `batch_render_world_model_dataset.py`（4×24 核并行）。
- **真实 10 Hz 人类飞手轨迹↔视频 1:1 对齐桥（`real_10hz_to_world_model.py`）**：采用 `upgrade_scenes_meta_chm.py` 同源 AEQD/ENU 变换与 FABDEM 起飞锚定，扫描宜宾干净吊运数据生成 `datasets/real_10hz_scenes20_index.parquet`（**2,161 条真实 10 Hz 架次**，覆盖 10 个 `scenes_20` 林班，实测 `R0728813041`/`R3230753090` 均 `in_box=1.000, dem_off=0.00m`），通过二阶阻尼球面摆 ODE 重建 3D 竹捆与摆角，完整保留原始动作/模式/RTK/搜星/雷达高字段。
- **1:1 大疆 Agras/T100S RC Plus 孪生合成器（`compose_dji_rc_hud.py`）**：依据 `real_rc_reference_videos/` 7 段实拍遥控器录像（27.41 MB，仅作视觉标定参考）像素级复刻绿条状态栏、右上 `货物距离`/`摆动角度`、`弃绳/消摆/添加`、三枚航点跳转白卡（`A/1/2`）、左下副摄+实时紫线轨迹卫星小地图、360° 避障雷达、2×3 遥测与下视 AR 同心圆；独立合成绝不污染干净训练帧。
- **实时 MuJoCo 写实视觉升级（`mujoco_visual_upgrade.py` + `env_gym.py`）**：新增 `photoreal_visuals: bool = False` 与 `render_dual_fpv(width, height)`，替换全部 840 个卡通椭球树冠与 840 根竹竿柱体为 Blender 导出轻量毛竹丛网格（`assets/meshes/bamboo_clump_{0,1}.obj`）；200 步 500 Hz 物理不变性实测 `max_uav_diff=0.000e+00, max_bundle_diff=0.000e+00`，`test_env.py` (7/7) 与 `test_vector_wrappers.py` (5/5) 全过。
- **文档与起手数据集**：新增 [docs/10_photoreal_world_model_video.md](docs/10_photoreal_world_model_video.md)，产出 `datasets/showcase_v23_hd/`（1280×720 真实飞手 + RL 各 1 支）与 `datasets/world_model_v23_starter/`（512×288 四场景 2 真实 + 2 RL × 4 天气预设）。
- **实时 3D 吊运游戏端（`https://115.191.52.36:8449/`）**：升级 `fpv_game_server.py` 与 `static/fpv_game.html`（`/legacy` 保留旧版），零外部 CDN 集成 Blender 毛竹丛实例化网格、3.2 km 远山雾效、4 套天气、Pad A 乡村公路皮卡场景、双路 Scissor 实时视角与 1:1 DJI RC Plus 触控/键盘/手柄操控，并支持 `P` 键一键切换 `AeroLift v2.2` 托管及对标真实飞手计分板（双机已 MD5 同步，详见 `docs/10_photoreal_world_model_video.md` 第七节）。

## v2.2 变更日志（2026-12-19 · 实飞安全加固与 AeroLift 终版发布）

- **硬安全判定与数值稳定性加固（`env_gym.py`）**：默认开启 `calibrate_cable_dynamics=True`（消除 39.9° 陡坡 `A0048_S0036` MuJoCo `QACC NaN/Inf` 发散，全部 4 套测试全绿）；新增 `strict_canopy_collision`（开启 CHM 时默认生效，穿冠 `<0 m` 记 `CANOPY_COLLISION` 违规）、`swing_violation_deg=28.0°`（`SWING_CRITICAL_VIOLATION`）、`safety_violations` 诊断清单，并打通 `h_margin_m` 联动吊物越冠保护底线。
- **混合气动与保形尾风险模块（`hybrid_aero.py`）**：NeuroBEM 风格零均值残差物理 + Rockafellar-Uryasev Split Conformal CVaR-95/99 + RAPTOR 首趟双通道在线适应（纯 NumPy `158 μs/趟`，较 CMU 蒙特卡洛快 `18.9×`）。
- **最终实飞版通用策略与部署包（`deploy_real_flight/`）**：`AeroLift-Foundation-RL v2.2`（ICML'25 Return-Capping CVaR-95 3-Seed 集成 `131 KB` + 20 Hz 无动捕抗风摆控制 + 4 重硬安全盾），在 500 Hz v2.2 跨机 OOD、`0–12 m/s` 强风阶梯及五重综合故障压测中全部 `100.0%` 零违规，2,500 真实架次影子回放将 `<15%` 低电险情降低 `-93.1%`；配套 `flight_advisor.py`（`0.23 ms` 推理）与三阶段真机测试手册。
- **双机全量数据地图与学生工作台对齐**：新增 [docs/09_v22_aerolift_and_data_map.md](docs/09_v22_aerolift_and_data_map.md)，完整登记 `10 Hz` / `KML` / `竹山 v2` 在 `gpu016` 与 `worker14` 的精确路径，并将 v2.2 引擎、文档、部署包与核心清洗表全量同步至 `worker14`。

## v2.1 变更日志（2026-12-19）

- **山区信号遮挡与 RTK 不稳定模块（`signal_occlusion.py`）**：接入 112,252 架次（含 51,355 吊运 / 421,348 次 `f10.7` 事件）聚合的 `empirical_calibration_signal_dwell.json`（同步内置于 `zhushan_env/calibration/`）；实现 8 方位 FABDEM+Meta 1 m CHM 天穹遮挡计算（`0.081 ms/步`）、三态 HMM RTK（`FIX/FLOAT/SINGLE_POINT`）、OU 慢漂移 + 白噪声与遥测卡顿；默认关闭 100% 兼容旧权重，开启 `include_signal_obs=True` 扩展 4D 信号观测至 26D（MuJoCo）/ 13D（Reduced）。
- **实飞 `f10.7` 装卸悬停标定与动张力对齐**：`ZhushanSlingEnv` 新增 `dwell_calibration="empirical_f10_7"`、`dwell_randomize=True`（同步耦合至 `reduced` 与 `mujoco` 双后端）及可选 `calibrate_cable_dynamics=True`（Sim2Real 动张力标准差降低 6.7×、陡坡最大摆角降 52%）；`DomainRandomizationWrapper` 新增 `signal_occlusion_scale_range` 与 `dwell_randomize`。
- **离线专家解码器升级（`decode_10hz_experts.py`）**：新增 `f10.3–f10.6` GPS-ENU 交叉质检、`f10.7` 锚定 `hook_dwell_s` / `drop_dwell_s` 测量、`f4/f11.4/f11.8` 遥测补导及 `--from-parquet-lake` 直连模式。

## v2.0 变更日志（2026-12-19）

- **真实 1 m 树高升级**：全部 20 个屏山场景束接入 Meta 1 m Global CHM（含跨分幅无缝拼接）与 Esri z17 1 m 真彩影像，`TerrainQuery` / `_FastTerrainQuery` 新增 `has_canopy_height`、`get_canopy_height`、`get_canopy_top_elevation` 与廊道剖面树高输出。
- **越冠控制律**：`ZhushanSlingEnv.__init__` 新增 `canopy_aware_clearance: bool = False`（默认 `False` 以 100% 保持 v1 实验复现兼容；设为 `True` 启用真实树高起降过渡与前瞻越冠），并在 20 Hz `info` 与 `run_episode()` 汇总中新增 `canopy_height_m`、`canopy_clearance_m`、`min_canopy_clearance_m`、`has_real_chm`。
- **第一人称 FPV 渲染管线**：新增 `fpv_renderer.py`、16 核并行 `fpv_renderer_fast.py`、Blender 4.2 写实毛竹林管线 `blender_fpv_bamboo.py` 及 20 林班越冠审计脚本 `audit_20sites_chm_clearance.py`。
- **双超算完全同步与文档重构**：将 v2.0 引擎、场景束与 ManiSkill 风格全套接口文档同步部署至 `gpu016` 与 `worker14`，并在双机全部通过单元测试与文档代码片段自检。
