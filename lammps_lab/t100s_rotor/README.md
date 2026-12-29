# T100S V3.3 · LAMMPS 联合版

[同田和单埂结果](../v33_results/) · [统一入口](../run_v33.py) · [三维装配](T100S_DS125L.glb) · [离线交互预览](viewer.html) · [参数](geometry.json)

下载完整仓库后打开 viewer.html，可以查看分解、装配、俯视和颗粒慢放。慢放展示 1,000 rpm、0.55 kg/s、初相位 0° 的一次真实计算，隐藏上罩以便观察。原始照片与视频留在本机。

## 绞龙边界和质量去向

盘面为 z = 0。粒心从盘内向上到达 z = 0.085 m 时按进入绞龙区处理，标记粒子编号，从当次播撒剔除。取消 0.50 m 的自由上升空间。85 mm 是本轮指定的简化边界，未实测绞龙间隙。此模型不计算螺旋叶片阻挡后的反弹或再供料。

每个相位按粒子编号核对三类互斥去向。先越盘缘的颗粒只进入弹道一次，向上越界量记为 top_removed_kg，观察窗结束仍在盘内的量记为 retained_kg。后两项计入 unresolved_kg，均不摊回已出射颗粒。整田排料量应等于作物区、田埂、田外、上越剔除、观察窗末留盘五项之和。剔除量不等于实际损耗。

## 从绞龙出口到地面

1. [几何装配](geometry.py) 读取实拍重建的 37 件网格，保留机体惯量、质量和排料基准。上罩、支撑和绞龙固定在机架，盘面、轮毂和两组相隔 180° 的导片随轴转动。每组包括一长折片和两短片。按[视频标记](rotation_tracks.csv)的三段共 27 帧，盘底看顺时针，对应俯视逆时针。尚未独立核实镜像。工作转速沿用实验设定 1,000 rpm。
2. [入口](inlet.py) 按质量流量从偏心 33 mm 的入口供料。盘径暂定 220 mm，导片高 17.6 mm、厚 1.32 mm。绞龙仅重建外形，隐藏结构按光滑喇叭形固定罩处理。尺寸、罩缘间隙与物性待实测。
3. [盘内计算](lammps_disc.py) 使用 LAMMPS 的 [granular](https://docs.lammps.org/pair_granular.html) 和 [nve/sphere](https://docs.lammps.org/fix_nve_sphere.html) 求解颗粒间 Hertz–Mindlin 接触、平动和自旋。球径 2.5 mm、密度 1,600 kg/m³、杨氏模量 260 MPa、泊松比 0.3、恢复系数 0.5、摩擦系数 0.4。每步由 [fix external](https://docs.lammps.org/fix_external.html) 回调施加重力和解析盘面、轮毂、导片、固定罩的力与力矩。机器表面用线性弹簧、阻尼和库仑摩擦，法向刚度 80,000 N/m。MuJoCo 中的装配网格只用于显示。
4. [出射库](lammps_tables/manifest.json) 按 0° 至 150° 每 30° 一个相位，每相位 192 粒，观察至多 0.32 s，步长 2 μs。每条 events 记录包含相位、粒子编号、驻留时间、首次越缘位置及速度，单位为秒、米和米每秒。另存关闭颗粒互撞和步长减半的两组诊断数据。读取校验模型文件、几何、每份数据的摘要和编号分区。缺档会报错。
5. [单向耦合](replay.py) 根据 MuJoCo 每个控制周期的流率和转速选择最近档位，记录超范围标记 clipped。用有效出射比例确定质量，按机体姿态变换盘缘速度和位置，再加飞机平移速度。保留 A＋B 的均匀方位抽样，未锁定进料方向相对机头的相位，未逐粒回放驻留延时。LAMMPS 离线构建样本，飞行时按工况抽取，尚无颗粒载荷对飞机的实时反馈。
6. 离盘后计算风阻、下洗、首次触地，不追加盘缘碰撞或旧出射系数。单埂采用 A＋B 的 13 个截面。整田同时记录平田和交替高差 20 cm 的首次交点，地形不改变气流。均不模拟落地反弹、滚动或土壤。

## 运行

从仓库根目录使用 Python 3.10 和 [A＋B 依赖](../model_ab/requirements.txt)。重建另需 Numba 0.63.1、[LAMMPS 依赖](../requirements.txt) 和可用的 MPI 运行库，Windows 参见[安装说明](../WINDOWS_GUIDE.md)。每个进程使用一个 MPI 进程。若 LAMMPS 单独安装，可将 LAMMPS_SITE 指向匹配环境的 site-packages。

~~~powershell
python -m pip install -r lammps_lab/model_ab/requirements.txt
python lammps_lab/run_v33.py --run --archived --workers 4
~~~

如需从零重算盘内接触并执行两组飞行实验，运行以下命令。去掉 --force 可复用同一版本的本地脉冲缓存。

~~~powershell
python -m pip install -r lammps_lab/requirements.txt numba==0.63.1
python lammps_lab/run_v33.py --run --force --workers 4
python -m unittest discover -s lammps_lab -p "test_t100s_assets.py" -v
~~~

结果写入 lammps_lab/local/t100s-v3.3/85mm/ 下的 field 和 ccw/ab/all。batches.csv 记录逐批排料和选档，by_seed.csv 和 summary.csv 分别保存逐次结果和均值。重建的出射库写入 local/tables_85mm，随仓库提供的归档保持独立。仅运行单个场景可用 python lammps_lab/terrain_t100s.py --run --flat --seed 42。

## 踩坑复盘

- V3.2 的盘内互撞由自写软球程序计算。早期独立的 LAMMPS 实验只覆盖盘缘附近。两者均未满足在旋转盘内同时求解颗粒接触和机器作用的要求。已从新版移除 V3.2 求解器和样本，仅保留历史标签 t100s-v3.2。V3.1 仅用作同航线基线。
- 将上边界拉高到 50 cm 会引入未经证实的回落空间。当前使用 85 mm 吸收边界，剔除时保留编号和质量。旧边界试算不进入本次汇总。
- 单埂峰值达到 1.13 kg/s，原 1.00 kg/s 档覆盖不足。新增 1.15 kg/s 档后重跑全部单埂场景。样本库仍只覆盖当前实验涉及的工况，调整控制策略时要重新检查选档。
- 计算可复现只能证明实现与数值记录可核查。出射速度和横向分布需要测速及接料盘试验校准。
