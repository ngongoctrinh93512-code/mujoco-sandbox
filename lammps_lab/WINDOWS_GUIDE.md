# Windows 复现指南

本机采用 64 位 Python 3.13 和 LAMMPS 22 Jul 2025 Update 4。以下在仓库根目录运行，使用独立环境。

```powershell
python -m venv .venv_dem
.venv_dem\Scripts\python.exe -m pip install --only-binary=:all: -r lammps_lab/requirements.txt
.venv_dem\Scripts\python.exe lammps_lab/setup_mpi.py
.venv_dem\Scripts\python.exe lammps_lab/run_tests.py
```

Windows wheel 依赖 MS-MPI。setup_mpi.py 从 conda-forge 下载锁定版本，核对 SHA-256 后只将 msmpi.dll 写入该虚拟环境的 LAMMPS 包目录。无需设置全局 PATH，不修改原有 MuJoCo 环境。若遇到 liblammps.dll 加载失败，先确认完成此步和已安装 Microsoft Visual C++ x64 运行库。测试通过 Python 接口以单进程 CPU 运行。

- [LAMMPS 颗粒接触模型](https://docs.lammps.org/pair_granular.html)
- [颗粒壁面](https://docs.lammps.org/fix_wall_gran.html)
- [Windows 安装说明](https://docs.lammps.org/Install_windows.html)
