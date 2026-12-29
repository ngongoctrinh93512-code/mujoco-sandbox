# Agri-MuJoCo 农业航空双物理仿真平台（化肥撒肥 + 植保喷洒）

> **设计继承**：参考超算 16 / 14 号机竹山毛竹吊运 MuJoCo 仿真平台（`/data/bamboo_mujoco_sim`）的双后端 Gymnasium 架构、500 Hz 6-DoF SE(3) 飞控、非线性 LiPo 电池与实时 WebSocket 驾驶舱；  
> **物理迁移**：完整迁移并升级 `/Users/hangyu/Desktop/龙行2024/化肥项目/撒肥代码数据整合包_20261207` 的离心甩盘弹道内核、绞龙供料流率、田埂避让策略与真实地块几何；  
> **实证锚定**：基于超算 16 最新爬取的 **1,454 架次 / 251.4 万行 10 Hz 真实作业遥测**（909 架次撒肥 + 545 架次植保）完成跨机型动力学、功耗与执行器滞后辨识；  
> **植保超越**：针对兰玉彬（2022–2026 UAVDP/CFD）、何雄奎（2024 离心雾化）、陈立平/张瑞瑞与 USDA-ARS AGDISPpro 的系统短板（详见 [docs/spray_sim_literature_benchmark.md](docs/spray_sim_literature_benchmark.md)），首次实现 **MuJoCo 变质量 6-DoF 动力学 + 实时推力耦合下洗流场/地效壁面射流 + Ranz-Marshall 瞬态蒸发 + Beer-Lambert 三层冠层截留** 实时闭环仿真。

---

## 一、核心架构

```text
agri_mujoco_sim/
├── core/                         # 共享 MuJoCo 500 Hz 变质量 6-DoF 核心（参考竹山 16/14 架构）
│   ├── airframes.py              # T100S / T100 / T60 / T50 机型参数（251 万行 10 Hz 标定）
│   ├── uav_mjcf_builder.py       # 动态 MJCF 构建器（实时更新料箱/药箱质量与转动惯量）
│   ├── se3_controller.py         # 几何 SE(3) 级联位姿飞控（自适应 m(t)*g 重力前馈）
│   ├── wind_downwash.py          # 大气边界层切变风 + 活推力 T(t) 耦合倾斜下洗 + 地效壁面射流/翼尖涡
│   ├── propulsion_battery.py     # 10 Hz 标定动量-前飞-寄生-爬升功耗与分段线性 LiPo SOC 模型
│   └── field_scenes.py           # 真实水稻田埂场景（5条块2m田埂、浦城 P08882283、10Hz实飞重构）
├── fertilizer/                   # 化肥离心撒肥 MuJoCo 仿真器（迁移自 Mac 撒肥代码整合包）
│   ├── auger_feed.py             # 10 Hz 标定绞龙/闸门一阶滞后（tau_rise=1.1s, tau_disc=0.8s）与严格质量账本
│   ├── ballistic_kernel.py       # 3D 离心颗粒弹道（保留 H=3m/1100rpm/CV30≈10m 锚点，升级 6-DoF 倾角+风+下洗）
│   ├── deposition_grid.py        # 高分辨 2D 沉积场、田块/田埂/区外质量账本、CV/FWHM/有效播幅
│   ├── spread_env.py             # Gymnasium 标准环境（mujoco 500Hz / reduced 双后端 + 10Hz 实飞闭环回放）
│   └── policies.py               # 大疆匀速基线 / 预测式避埂变转速策略 / 往复航线生成器
├── spraying/                     # 植保雾滴喷洒 MuJoCo 仿真器（对标并超越兰玉彬等公开基线）
│   ├── atomizer_pump.py          # 10 Hz 标定双泵流率滞后（tau=0.8s）+ 离心喷头 Dv50(rpm, q) 谱（Rosin-Rammler）
│   ├── droplet_physics.py        # 3D 雾滴追踪 + Schiller-Naumann 阻力 + Ranz-Marshall 瞬态蒸发 + 3层冠层截留
│   ├── spray_env.py              # Gymnasium 标准环境（mujoco 500Hz / reduced 双后端 + 10Hz 实飞闭环回放）
│   └── policies.py               # 大疆常规喷洒基线 / 风速-湿度自适应抗飘移粗化降高策略
├── monitor/                      # 纯离线 WebSocket 实时飞行与沉积热力图驾驶舱（0 CDN）
├── data/                         # 10 Hz 全量标定参数 + 20 架次典型 10 Hz 基准回放集
├── docs/                         # 兰玉彬等植保仿真文献定量基准调研报告
├── outputs/                      # 全量 MuJoCo 500 Hz 验证报告 JSON
└── tests/                        # 6 项核心物理与 Gymnasium check_env 自动化测试
```

---

## 二、10 Hz 真实数据标定与 MuJoCo 500 Hz 闭环验证结果

### 2.1 10 Hz 实飞遥测辨识（样本外 20% 架次测试）
- **撒肥（909 架次 / 117.9 万行，T100S/T60/T50）**：
  - T100S 整架次能耗预测 **$R^2 = 0.9903$，MRE = 4.92%**；10 Hz 瞬时功率 $R^2 = 0.893$，LiPo 中位耗电 **20.36 Wh/pp**（与竹山 V5 20.4 Wh/pp 偏差仅 0.2%）。
  - T100S 绞龙增益 $k_{\text{auger}} = 0.010439\ \text{kg/(s}\cdot\text{rpm)}$，供料上升滞后 $\tau_{\text{rise}} = 1.1\text{ s}$，甩盘起转滞后 $\tau_{\text{disc}} = 0.8\text{ s}$（1,978 次启停跃变辨识）。
- **植保（545 架次 / 133.5 万行，T100S/T100）**：
  - T100S 整架次能耗预测 **$R^2 = 0.9981$，MRE = 4.21%**；10 Hz 瞬时功率 $R^2 = 0.9111$（MAE = 0.872 kW），双泵+离心喷头辅功 $P_{\text{aux}} = 0.278\text{ kW}$。
  - 双泵增益 $k_{\text{pump}} = 8.5\times 10^{-5}\ \text{kg/(s}\cdot\text{rpm)}$，上升滞后 $\tau_{\text{pump}} = 0.8\text{ s}$（3,865 次启停跃变辨识）。

### 2.2 MuJoCo 500 Hz 实时闭环验证与策略对照

| 验证项目 | 关键定量指标 |
| :--- | :--- |
| **撒肥官方标定锚点**（H=3 m, 1100 rpm, 5 m/s） | 有效播幅 `CV30 = 10.25 m`（官网锚点 10.0 m，FWHM=17.18 m），质量守恒误差 `0.0 kg` |
| **撒肥 5 条块 2 m 田埂对照**（MuJoCo 500 Hz, 2 m/s 风） | 避埂预测变转速策略 vs 大疆匀速基线：落田有效率 **84.18% → 88.33%**（+4.15 pp），总脱靶浪费 **15.82% → 11.67%**（相对降 **26.2%**），区外浪费降 **77.7%**，质量守恒误差 `< 5e-7 kg` |
| **植保 5 条块水稻冠层对照**（H=0.9 m, LAI=3.5, 3.5 m/s 侧风, 32°C/45% RH） | 抗飘移自适应策略 vs 大疆常规策略：落田有效率 **90.48% → 98.03%**（+7.55 pp），脱靶飘失 **9.52% → 1.97%**（降 **79.3%**），冠层总沉积 **32.16% → 60.72%**（近翻倍），下层穿透 **3.56% → 7.43%**（>2×），蒸发损失 **65.16% → 32.92%** |
| **撒肥 10 架次真实 10 Hz 闭环回放**（MuJoCo 500 Hz） | 整架次能耗 **$R^2 = 0.9860$，MRE = 3.12%**，料箱质量 RMSE = **0.61 kg**，3D 轨迹 RMSE = **0.72 m**，仿真速度 **10.1× 实时** |
| **植保 10 架次真实 10 Hz 闭环回放**（MuJoCo 500 Hz） | 整架次能耗 **$R^2 = 0.9929$，MRE = 2.54%**，药箱质量 RMSE = **0.444 kg**，3D 轨迹 RMSE = **0.379 m**，仿真速度 **3.2× 实时** |

---

## 三、快速上手

### 1. 超算 16 号机（推荐，已配齐 MuJoCo 3.17 环境）
```bash
cd /data/agri_mujoco_sim
export PYTHONPATH=/data/agri_mujoco_sim OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/data/bamboo_mujoco_sim/.venv/bin/python

# ① 一键演示（撒肥锚点 + 浦城地块 MuJoCo 撒肥 + 水稻冠层 MuJoCo 植保）
$PY demo_quickstart.py

# ② 运行 6 项物理与 Gymnasium check_env 测试
$PY -c "import sys; sys.path.insert(0,'tests'); import test_agri_mujoco_sim as t; [getattr(t,n)() for n in dir(t) if n.startswith('test_')]; print('ALL PASSED')"

# ③ 启动实时 WebSocket 飞行与沉积驾驶舱（默认 :8796）
$PY -m monitor.server --host 127.0.0.1 --port 8796
# 本地转发查看：ssh -L 8796:127.0.0.1:8796 gpu016-via115 后打开 http://127.0.0.1:8796/
```

### 2. 本地 Mac（`/Users/hangyu/Desktop/龙行2024/化肥项目/agri_mujoco_sim`）
本地 Anaconda（Python 3.11）已自带 `numpy/scipy/pandas/pyarrow/shapely/gymnasium/fastapi`，只需安装一次 `mujoco` 即可本地原生运行完整 500 Hz MuJoCo：
```bash
/Users/hangyu/anaconda3/bin/pip install mujoco
cd "/Users/hangyu/Desktop/龙行2024/化肥项目/agri_mujoco_sim"
PYTHONPATH=. OMP_NUM_THREADS=1 /Users/hangyu/anaconda3/bin/python demo_quickstart.py
```

---

## 四、最新全网 10 Hz 撒肥 / 植保统一数据库底座（`2026-12-19` 更新）

全网分布式采集与建库已于 `2026-12-19` 在 `gpu016` 收官落盘至 **`/data/dji_agras_db_20261219/`**（完整说明见 `/data/dji_agras_db_20261219/README_数据库说明.md`），可直接为本项目的撒肥与植保 500 Hz MuJoCo 标定及大规模 RL 训练提供真实 10 Hz 数据：

| 作业子库 | 10 Hz 唯一架次 | Parquet 路径与体积 | 专属 10 Hz 执行器与称重通道 |
| :--- | ---: | :--- | :--- |
| **撒肥 / 播撒（`spread`）** | **`77,931` 条** | `/data/dji_agras_db_20261219/tables/trajectories_spread/`（156 分片，`1.6 GB`） | `swath_m(f6)`、`area_prog(f9)`、`spread_on(f8.1)`、`spread_rate(f8.3)`、`disc_rpm(f8.5)`、`spread_valve(f8.8)`、`hopper_g(f8.9)`（实时料箱称重） |
| **植保 / 喷洒（`spray`）** | **`65,420` 条** | `/data/dji_agras_db_20261219/tables/trajectories_spray/`（132 分片，`2.3 GB`） | `swath_m(f6)`、`area_prog(f9)`、`spray_on(f7.1)`、`spray_flow(f7.2)`、`nozzle_rpm(f7.3)`、`tank_val(f7.10)`（药箱/喷量） |
| **吊运（`lift`）** | **`83,128` 条** | `/data/dji_agras_db_20261219/tables/trajectories_lift/`（153 分片，`7.4 GB`） | `load_kg(f10.2)`、`f10.3–f10.6` 里程极值、`f10_event(f10.7)` |

- **全机型覆盖（v1.1 终版，总计 `226,479` 条 / `6.05` 亿帧 / 181 飞手）**：12 款活跃主力机型全覆盖（`T100S` 98,066 / `T100` 49,082 / `T70P` 34,550 / `T60` 13,116 / `T25P` 9,737 / `T55` 8,776 / `T70` 6,707 / `DJI FlyCart 200` 2,538 / `T25` 1,918 / `T50` 972 / `T30` 539 / `T70S` 461），GPS 交叉质检通过率 **`99.72%`**。
- **快速读取单条 10 Hz 撒肥轨**：
  ```python
  import pyarrow.parquet as pq
  from pathlib import Path
  DB = Path("/data/dji_agras_db_20261219/tables")
  idx = pq.read_table(DB / "flights_index.parquet").to_pandas()
  r = idx[(idx.op_bucket == "spread") & (idx.gps_cross_qc_pass)].iloc[0]
  df = pq.read_table(DB / r.parquet_shard, filters=[("rid", "=", r.rid)]).to_pandas()
  print(r.rid, r.drone_type, df[["t_s", "vxy", "rel_h_m", "disc_rpm", "spread_rate", "hopper_g", "soc_pct"]].head())
  ```
