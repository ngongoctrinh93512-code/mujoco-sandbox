# T100S V4 甩盘对照

GPU016 的 500 Hz 飞行内核和参数保存在 abdc856。默认仍用 V4 的 prior 出射模型。只有选用 off 或 on 时才以 V3.4 同轴镂空甩盘替换出射源。cloud.py 延迟加载另一路 Linux 计算使用的 transport.so。未改飞控、供料、电池、风场、下洗和离盘积分。此目录不含服务端界面、训练数据和原始农服记录。

## 复算

在本目录用 Python 3.10 安装 requirements.txt 后运行以下命令。

    python -m unittest -v test_rotor
    python compare_rotor.py --workers 5

如需直接跑颗粒或重建样本，另装 numba 0.63.1 与 LAMMPS 2025.7.22.4.0，单进程单 MPI rank。可用 LAMMPS_SITE 指向独立的 site-packages。直接试验在本目录运行 python direct_pulse.py。重建样本从仓库的 lammps_lab 目录运行 python -m t100s_rotor.coaxial.build_pairs --workers 6。

## 两种试验

- [全程对照](results/summary.csv)及[各次结果](results/by_seed.csv)。高度 5 m，前飞 4 m/s，1000 rpm，0.55 kg/s，开闸 10 s，续算 5 s。三组各用种子 42 至 46，逐帧核对机体、供料和电池。V4 出射接口稳定输入约 1000 rpm，MuJoCo 关节读数约 980.39 rpm。4 至 10 s 统计相对机体平动的质量加权三维速率，均值依次为 V4 原版 4.32、关互撞 8.34、开互撞 11.81 m/s。landing_y90_m 为全程落地质量的横向 P95 减 P5，不是有效作业幅宽。
- V4 有效半径 115 mm，V3.4 物理半径 110 mm，安装偏角暂取零。每帧用对应盘缘样本联合抽取位置、速度和驻留时间。种子改变抽样，同一工况共用同一份相位 0 的 DEM 样本。过渡段就近取档，约 1.19 kg 用了近似档，另列上越和有限模拟时间内留盘的质量。仅针对本工况，不能外推全流量曲线。
- [直接逐粒试验](results/direct_pulse.csv)取第 6 秒开始的两个控制帧，以其平均流量与转速驱动初始空盘，初相位改为 30°，供料 0.2 s，尾随 0.12 s。开关两组共用 8403 颗的注入位置和时序。逐颗按越缘时间送回相应的 0.1 s V4 姿态和风场算落点，不做抽样。均速为关 8.16、开 11.88 m/s。
- 本分支两种试验均保留 V3.4 盘前 1.5 m/s 竖直向下的假定入速。尚未引入螺旋输送过程。两组差异说明模型对互撞敏感，不能证明互撞凭空生能。V4 经验值也不代表实测速度。
