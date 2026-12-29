"""Only ground-truth hosting on the simulator/render side. Never import scene
metadata into the policy. No modification of bridge paths or upstream assets.
"""
from pathlib import Path
from functools import wraps
import re

PILOT = 'DIKOU_XIELONGGANG'
REGION = Path('/data/bamboo_mujoco_sim/outputs/universal_region_scenes')
BASE = Path('/data/bamboo_mujoco_sim/zhushan_env/scenes_20')
SHA = 'b6c56f1a5ce5234acc29b5e7bbd7f758a477178759ea45deb8767d4e1c50e4ab'


def scene_dir(site):
    if site==PILOT:
        return REGION/site
    if re.fullmatch(r'A[0-9]{4}_S[0-9]{4}',site) and (BASE/site/'scene_meta.json').is_file():
        return BASE/site
    raise ValueError('Unknown or held-out scene')


def make_env(**kw):
    """Identical keywords to make_zhushan_env_v26 without its first argument."""
    from zhushan_env.env_gym import ZhushanSlingEnv
    from v26_env_bridge import make_zhushan_env_v26
    if kw.get('god_view_lookahead') or not kw.get('require_v26',True):
        raise ValueError('Only the sealed onboard simulator is available')
    if kw.get('expected_sha256') not in (None,SHA):
        raise ValueError('Unexpected physics version')
    kw['expected_sha256']=SHA
    target=scene_dir(kw['site'])
    class ExternalScene(ZhushanSlingEnv):
        @wraps(ZhushanSlingEnv.__init__)
        def __init__(self,*args,**kwargs):
            if kwargs.get('scene_id')!=PILOT:
                raise ValueError('Wrong pilot scene')
            kwargs['scene_dir']=target
            super().__init__(*args,**kwargs)
    cls=ExternalScene if kw['site']==PILOT else ZhushanSlingEnv
    env=make_zhushan_env_v26(cls,**kw)
    assert Path(env.scene_dir).resolve()==target.resolve() and not env.god_view_lookahead
    return env
