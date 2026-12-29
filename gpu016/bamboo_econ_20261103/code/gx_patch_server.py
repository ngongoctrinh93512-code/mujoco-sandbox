# -*- coding: utf-8 -*-
"""在服务器本地生成 w4d_gx_transfer.py(按行打补丁, 避免跨机空白差异)。
只读 w4d_dinov3_source.py, 只写新文件 w4d_gx_transfer.py。"""
import ast
import io
import sys

SRC = "/data/bamboo_econ_20261103/code/w4d_dinov3_source.py"
DST = "/data/bamboo_econ_20261103/code/w4d_gx_transfer.py"

s = io.open(SRC, encoding="utf-8").read()
lines = s.split("\n")
out = []
hits = {}

ECUT = [
    '            Ecut = C - klen * Lp',
    '            row.update(E_cut=round(Ecut, 0),',
    '                       E_cut_per_m=round(Ecut / Lp, 3) if Lp > 0 else None,',
    '                       excess_depth_m=round(Ecut / (ccut * W_ROAD * Lp), 4) if (Lp > 0 and ccut > 0) else None,',
    '                       terrain_multiplier=round(C / (klen * Lp), 3) if Lp > 0 else None,',
    '                       kappa_base_yuan_m=klen, c_cut_used=ccut)',
]

for ln in lines:
    t = ln.strip()
    if t.startswith('OUT =') and 'w4d_dinov3' in t:
        ln = 'OUT = "/data/bamboo_econ_20261103/out/w4d_gx/"'; hits['OUT'] = 1
    elif t.startswith('KLEN_SET ='):
        ln = ('KLEN_SET = {"gx12_transfer": (12.0, 20.0), "gx12_rock": (12.0, 40.0), '
              '"gx12_flat_cf": (12.0, 0.0), "cx749_allin": (74.875, 0.0), '
              '"anji738_allin": (73.8, 0.0)}'); hits['KLEN'] = 1
    elif t == 'for kn, klen in KLEN_SET.items():':
        ln = ln.replace('for kn, klen in', 'for kn, (klen, ccut) in'); hits['loop'] = 1
    elif t.startswith('cost = klen * ln + C_CUT'):
        ln = ln.replace('C_CUT * W_ROAD', 'ccut * W_ROAD'); hits['cost'] = 1
    elif t.startswith('np.save(OUT + "cost_'):
        ln = '    pass  # gx: 不存 npy'; hits['npy'] = 1
    elif '"version": "w4d-dinov3-source-v1"' in t:
        ln = ln.replace('w4d-dinov3-source-v1', 'w4d-gx-transfer-v1'); hits['ver'] = 1
    out.append(ln)
    if t == 'for yk, V in p["Vi"].items()})':
        out.extend(ECUT); hits['Ecut'] = 1

need = {'OUT', 'KLEN', 'loop', 'cost', 'npy', 'ver', 'Ecut'}
missing = need - set(hits)
assert not missing, "missing anchors: %s" % missing
new = "\n".join(out)
ast.parse(new)
io.open(DST, "w", encoding="utf-8").write(new)
print("PATCH_OK", sorted(hits), "lines", len(out))