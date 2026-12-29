"""Narrow compatibility guards for the private OpenWAM installation only (not the system)."""
from pathlib import Path
import hashlib,json
p=Path(__file__).resolve().parent/'out'/'deps'
def patch(rel,records):
 path=p/rel
 assert path.resolve().is_relative_to(p.resolve())
 backup=Path(str(path)+'.orig')
 if not backup.exists():backup.write_bytes(path.read_bytes())
 text=backup.read_text()
 for old,new in records:
    assert text.count(old)==1,(path,old)
    text=text.replace(old,new)
 if path.read_text()!=text:path.write_text(text)
 return [hashlib.sha256(z.read_bytes()).hexdigest() for z in (backup,path)]
res={}
f='transformers/integrations/finegrained_fp8.py'
res[f]=patch(f,[('_UE8M0_SF_DTYPE = torch.float8_e8m0fnu','# CoreX 4.3 import guard. An unavailable scale type is never a usable dtype.\n_UE8M0_SF_DTYPE = getattr(torch, "float8_e8m0fnu", object())')])
f='open_wam/models/common/coupling_profiles.py'
res[f]=patch(f,[('resolved_build_dense = device.type != "cuda" if build_dense_masks is None', 'resolved_build_dense = True if build_dense_masks is None'),('resolved_build_flex = device.type == "cuda" if build_flex_masks is None','resolved_build_flex = False if build_flex_masks is None')])
(p.parent/'corex_patch_hashes.json').write_text(json.dumps(res,indent=2))
