# EDEM 撒肥接触试验

本目录用于独立测试肥料接触模型。无需改动 MuJoCo 环境。软件、许可、工程和原始结果均留在本机。

## 准备

1. 在 [Siemens Support Center](https://support.sw.siemens.com/en-US/product/269200794/downloads) 登录有下载权限的账号，获取 Windows 版 Simcenter EDEM。使用学校或单位分配的许可。按所选版本的安装向导独立安装。
2. 在此目录用 PowerShell 运行 `./check_edem.ps1` 查找程序。自定义路径可用 `./check_edem.ps1 -Exe "D:\Altair\...\EDEM.exe"`。找到程序只代表文件存在。打开 EDEM 并运行短算例才能确认求解许可。
3. 新建 local 文件夹，按 [试验方案](TEST_PLAN.md) 分开保存三个工程和导出的数据。记录 EDEM 版本、接触模型、步长、输出间隔和材料参数。

## 单粒回弹数据分析

在 Analyst 导出同一颗粒的时间和竖直速度，统一为向上为正的 SI 单位，整理成 [example.csv](example.csv) 的列名。截取首次撞击前的自由落体到第一次回弹上升阶段，排除第二次碰撞。只用于静止水平面正撞，无风、无额外外力。运行以下命令。

```powershell
python rebound.py example.csv
python rebound.py local/impact.csv
```

example.csv 为人工构造的检查数据，预期结果 0.50000。脚本用入射与回弹速度峰值之比估计法向恢复系数。缩短输出间隔并检查结果收敛，未分辨出回弹时不能据此判断系数为零。示例数据不代表实测肥料，也不代表已运行 EDEM。

## 文件管理

Git 仅跟踪说明、测试脚本及合成样例。勿强制添加许可证、安装程序或原始数据。已有 MuJoCo 驾驶舱不会自动调用本目录。
