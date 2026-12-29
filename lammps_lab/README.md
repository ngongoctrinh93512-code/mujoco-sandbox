# LAMMPS 肥料颗粒接触试验

在 Windows 上双击 run.cmd，或者从仓库根目录运行以下命令。

```powershell
.venv_dem\Scripts\python.exe lammps_lab\run_tests.py
```

查看 local/results.json、各组可复用的 LAMMPS .in 输入文件和单粒撞击速度与高度 CSV。重复运行覆盖同名结果。首次配置见 [Windows 指南](WINDOWS_GUIDE.md)。[试验设计与结果](TEST_PLAN.md) 列出了判定条件。

这是独立的 CPU 离散元测试。原有 MuJoCo 驾驶舱继续统计首次触地位置。未接入田埂几何、肥料实测材料参数、颗粒云或 PPO。禁止把演示数值当成田间试验结果。
