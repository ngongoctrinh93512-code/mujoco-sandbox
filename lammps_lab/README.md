# LAMMPS 肥料颗粒接触试验

## T100S V3.2 · 实拍甩盘版

[模型和旋向说明](t100s_rotor/) · [组装与慢放预览](t100s_rotor/viewer.html) · [新版入口](terrain_t100s.py)

V3.2 使用盘内软球离散元样本，保留下面的 LAMMPS 盘缘模型作独立对照。直接打开新版入口只显示帮助，显式指定 `--run` 才会启动飞行。

## T100S 联合仿真

请从 [A＋B 模型与结果](ab_results/) 开始。[terrain_ab.py](terrain_ab.py) 读取 B 阶段航线参考数据，并调用 [MuJoCo 排料与 LAMMPS 耦合](coupled.py)、[盘缘颗粒碰撞](outlet.py) 和 [地形首次交点](terrain.py)。此入口独立运行，不启动训练或修改驾驶舱。

## 单粒接触基准

在 Windows 上双击 run.cmd，或者从仓库根目录运行以下命令。

```powershell
.venv_dem\Scripts\python.exe lammps_lab\run_tests.py
```

查看 local/results.json、各组可复用的 LAMMPS .in 输入文件和单粒撞击速度与高度 CSV。重复运行覆盖同名结果。首次配置见 [Windows 指南](WINDOWS_GUIDE.md)。[试验设计与结果](TEST_PLAN.md) 列出了判定条件。

上述 run_tests.py 只做独立 CPU 接触测试。原有 MuJoCo 驾驶舱继续统计首次触地位置。演示数值不能代替田间试验结果。
