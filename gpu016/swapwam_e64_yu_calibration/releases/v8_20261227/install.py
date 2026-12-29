from pathlib import Path
import os, hashlib, shutil, socket, tempfile, re, sys, subprocess
base=Path("/data/swapwam_e64_yu_calibration")
sdk=Path("/data/bamboo_mujoco_sim/zhushan_env")
stage=Path(__file__).resolve().parent
release=base/"releases/v8_20261227"
backup=base/"backups/v8_20261227"
def check(test):
    if not test:raise RuntimeError("precondition failed")
def digest(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def atomic(f,content):
    with tempfile.NamedTemporaryFile(dir=f.parent,delete=False) as temp:
        temp.write(content)
    os.chmod(temp.name,(f.stat().st_mode & 0o777) if f.exists() else 0o644)
    os.replace(temp.name,f)
subprocess.run(["sha256sum","-c","--quiet","SHA256SUMS"],cwd=stage,check=True)
name=socket.gethostname().split('.')[0]
check(name in ['TG150-worker14','gpu016'])
check(digest(sdk/'env_gym.py').startswith('08e4d4312af1'))
check(digest(sdk/'spaces.py').startswith('89f5be2dd242'))
check(digest(sdk/'fpv_game_server.py').startswith('07dbcb590067' if name=='gpu016' else 'ee6854c9a1d5'))
prior={'README.md':'19c194ddc45284a8','COLLABORATOR_GUIDE.md':'2601aaec481fbc35','docs/01_quickstart.md':'e082c43e880e37da','docs/03_concepts_obs_action_reward.md':'8fb78bc62c0b9cc0','docs/05_simulation_canopy_and_fpv.md':'51ad6fa69c6bb3d6','docs/06_rl_baselines_and_benchmarks.md':'2f16574de262d0cc'}
files={}
for f,h in prior.items():
    target=sdk/f
    check(digest(target).startswith(h) and not target.is_symlink())
    s=target.read_text()
    d='' if f.startswith('docs/') else 'docs/'
    note=f'> **2026-12-27 研究更新**　[逐趟校准、验收与 E64 复算]({d}11_E64.md) · [观测、动作与游戏接口]({d}环境与游戏接口.md) · [双机差异与 E63 断点]({d}14训练环境.md)\n> 降阶最高 17 维，MuJoCo 最高 36 维。加载模型时逐项核对观测开关。16 有选址练习页，14 缺少 /ai。E64 仅供离线实验。旧版 PDF 与下文历史榜单不代表 E64 的效果。'
    if f=='README.md':
        s=s.replace('(`zhushan_env` v2.3)','(`zhushan_env`)').replace('，在超算节点 **`gpu016`** 与 **`worker14`** 保持完全同步','。两机环境核心相同，游戏服务有差异').replace('（`gpu016` 与 `worker14` 完全同步）','（`gpu016` 与 `worker14`）').replace('两台计算节点采用完全一致的目录结构与虚拟环境路径，代码可零修改互迁：','两台节点的项目根目录和解释器入口相同。迁移前请核对依赖、场景与服务版本。').replace('9D/13D 观测','9D/13D/17D 观测').replace('与 6D 机身欧拉角/角速度姿态观测至 `26D / 28D / 32D`','、6D 姿态和 4D 雷达张力观测至 `26D / 28D / 30D / 32D / 36D`')
    top,body=s.split('\n',1)
    files[f]=(top+'\n\n'+note+'\n\n'+body.lstrip('\n')).encode()
for path in (stage/'docs').glob('*.md'):
    f='docs/'+path.name
    check(not (sdk/f).exists())
    files[f]=path.read_bytes()
check(len(files)==9)
for f,content in files.items():
    if f in prior:continue
    for link in re.findall(r'\]\(([^)]+)\)',content.decode()):
        p=((sdk/f).parent/link.split('#')[0]).resolve()
        check(p.is_file() or str(p.relative_to(sdk)) in files)
check(not release.exists() and not backup.exists())
if sys.argv[-1]!='publish':
    print(name,'preflight OK',len(files))
    sys.exit(0)
backup.mkdir(parents=True,mode=0o700)
for f in prior:
    (backup/f).parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(sdk/f,backup/f)
release.parent.mkdir(exist_ok=True)
stage.rename(release)
written=[]
try:
    for f in sorted(files,key=lambda x:(x in prior,x=='README.md')):
        p=sdk/f
        check((digest(p)==digest(backup/f)) if f in prior else not p.exists())
        atomic(p,files[f])
        written.append(f)
        check(p.read_bytes()==files[f])
except Exception:
    for f in reversed(written):
        if (sdk/f).read_bytes()==files[f]:
            if f in prior: atomic(sdk/f,(backup/f).read_bytes())
            else: (sdk/f).unlink()
    raise
(backup/'published.sha256').write_text(''.join(digest(sdk/f)+'  '+f+'\n' for f in sorted(files)))
print(name,'published',len(files),digest(release/'SHA256SUMS'),flush=True)
