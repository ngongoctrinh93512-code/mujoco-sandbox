# Windows 上安装 EDEM 并验证肥料颗粒接触

按 [EDEM 在线手册](https://help.altair.com/edem/index.htm) 的 2026 版界面整理。下载页可能显示 Simcenter EDEM。若使用其他版本，以对应安装包的说明和许可证为准。本文是操作指南，尚未在本机完成商业软件安装和实算。

## 1. 下载与安装

1. 本机是 Windows 11 64 位，符合 [平台要求](https://help.altair.com/edem/topics/introducing_edem/hardware_requirements_r.htm)。官方给出的最低硬盘容量为 100 GB，软件约占 4 GB。密集保存颗粒数据会快速增加磁盘占用。
2. 登录 [Siemens Support Center 的 Simcenter EDEM 下载页](https://support.sw.siemens.com/en-US/product/269200794/downloads)，选择学校或单位授权覆盖的版本及 Windows x64 安装包。看不到产品时先核对账号注册和产品下载权限，参见 [厂商下载说明](https://community.altair.com/discussion/comment/202277)。不要把账号、许可文件或安装包提交到 Git。
3. 将安装程序保存在仓库之外，核对发布者、版本和系统。运行官方安装程序，按向导选择安装位置和 EDEM 组件，确认摘要再安装。若使用套件安装器，请按 [Windows 安装指南](https://help.altair.com/simulation/pdfs/install/altairhyperworks_2026_installguide.pdf) 配齐对应版本的组件包。无须改动 MuJoCo 的 Python 环境。
4. 在开始菜单查找 EDEM。Altair 版默认可执行文件为 `C:\Program Files\Altair\<版本>\EDEM\bin\edem.exe`。从本目录运行 `./check_edem.ps1` 可检查常见位置。只在需要从命令行直接调用时，按 [官方路径说明](https://help.altair.com/edem/topics/introducing_edem/adding_edem_windows_path_t.htm) 将对应版本的 bin 和 lib 目录追加到 Path，保留原有条目并重新打开终端。

## 2. 许可和首次启动

- 使用 Altair 托管许可时，在开始菜单打开 Altair License Utility，进入 Managed Licensing，使用有授权的 Altair One 账号登录，确认授权成功。若安装版本提供 License Setup，可在 Managed on Altair One 中激活。参见 [托管许可说明](https://help.altair.com/hwdesktop/altair_help/topics/getting_started/licensing_hosted_hwu_r.htm)。
- 若单位提供校园许可服务器、学生激活码或其他授权方式，按对应版本的授权说明设置。下载账号与求解许可应分别确认。不要自行更换单位已有许可配置。
- 启动 EDEM，新建工程并另存到本目录的 `local/impact/impact.dem`。工程文件和同名配套数据目录要一起保留。安装检查分三步完成：能打开界面、能启动求解且仿真时钟前进、能在 Analyst 查看并导出结果。

## 3. 先跑通官方案例

在 [官方教程和模型下载](https://help.altair.com/edem/topics/tutorials/tutorials_r.htm) 选择 **EDEM 1000 Conveyor**，将配套文件解压到本地独立目录，按教程从提供的起始工程操作。首次使用 Multi-Sphere 和 CPU，避免把 GPU 环境问题与许可问题混在一起。

1. **Creator** 检查物料、设备材料和两类接触对，核对输送带几何、运动和颗粒工厂。保存工程。
2. **Simulator** 仅对该输送带教程，按 [官方求解步骤](https://help.altair.com/EDEM/topics/tutorials/introduction_edem_tutorials/conveyor/conveyor_edem_simulator_run_the_simulation_t.htm) 取消 Auto Time Step，设固定步长 0.00015 s、总时长 10 s、目标保存间隔 0.02 s。选择授权允许的 CPU 核数，点击 Start Progress，再用 Refresh Viewer 或 Auto Update 观察进度。
3. **Analyst** 回放多个时刻，确认有物料产生、输送和落下。按 [官方分析步骤](https://help.altair.com/EDEM/topics/tutorials/introduction_edem_tutorials/conveyor/conveyor_edem_analyst_analyze_your_results_t.htm) 查看结果。后续可选 EDEM 1010 Screw Auger 学习螺旋供料，或 EDEM 1020 Rock Box 学习碰撞与堆积。

## 4. 改做肥料单粒回弹

另建工程，按 [本仓库试验方案 A](TEST_PLAN.md) 设置材料、球径和接触参数。输送带案例的保存间隔无法分辨此处的短时碰撞。

1. **Creator** 在 Bulk Material 下建立单球颗粒，用 Equipment Material 建立平板材料。分别设置颗粒与颗粒、颗粒与平板的接触参数。放置水平板，板面设为 z = 0。用静态工厂在 z = 0.202 m 处一次释放一粒半径 0.002 m 的球，初速度为零。确认模拟域覆盖整个落程，重力沿负 Z。
2. **Simulator** 按试验方案先取 Rayleigh 时间步的 10%，总时长 0.32 s，目标保存间隔 0.00001 s。求解后再以 5% 时间步复算。时间步控制计算精度，保存间隔控制记录密度。
3. **Analyst** 在 File → Export → Results Data 中，General 选取首次接触前后的一段时间，保留列名并选 CSV。Queries 新建 Particle 查询，选择 Velocity 的 Z 分量，Query Type 选 Standard。按同一颗粒 ID 提取向上为正的竖直速度，核对单位为秒和米每秒。参见 [导出选项和查询说明](https://help.altair.com/edem/topics/edem_analyst/exporting_results_data_t.htm)。
4. 将时间与速度整理为 [两列格式](example.csv)，保存为 `local/impact.csv`。从本目录运行 `python rebound.py local/impact.csv`。输入法向恢复系数为 0.50 时，理想回弹球心最高约 0.052 m。先检查采样收敛，再换用实际肥料。该值仅供测试，不能直接作为田埂材料参数。

## 5. 排查顺序

| 现象 | 优先检查 |
|---|---|
| 有下载账号但无产品 | 核对 Siemens Support Center 账号与单位的产品权限 |
| 界面能开、求解失败 | 保存错误原文和版本，核对求解许可、可用核数、所选引擎与颗粒类型 |
| CUDA 不可选 | 先用单球 Multi-Sphere 和 CPU 测试，再核对显卡、驱动和许可。官方列出的多面体和球柱体需要 CUDA |
| 时间在走、看不到颗粒 | 刷新视图，检查生成时间、工厂位置、数量、颗粒直径单位及模拟域 |
| 导出出现 N/A 或回弹缺失 | 核查保存属性、时间范围和输出间隔，必要时缩短间隔重新计算 |
| 复制后工程无法重开 | 检查 .dem 旁的配套数据是否完整，保留原始工程副本 |
