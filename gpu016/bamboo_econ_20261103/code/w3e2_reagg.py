# -*- coding: utf-8 -*-
"""W3e2: 从 w3e_segments.json 重算汇总 — 造价分位剔除爆表伪影, 单列为不可行。"""
import json
import numpy as np

OUT = "/data/bamboo_econ_20261103/out/w3e/"
rows = json.load(open(OUT + "w3e_segments.json"))
ok = [r for r in rows if r.get("status") == "ok"]
COST_CAP = 50000.0  # 元/km 以上视为"无合理路线"伪影

yk_all = np.array([r["ykm"] for r in ok])
sane = [r for r in ok if r["ykm"] < COST_CAP]
insane = [r for r in ok if r["ykm"] >= COST_CAP]
q = lambda key, p, src=ok: round(float(np.percentile([r[key] for r in src], p)), 3)
yk = np.array([r["ykm"] for r in sane])

summary = {
    "edge_check": {"scheme": "supercover 逐格检查(整数像元步进, 访问每个经过格, "
                             "逐相邻格 |Δz|/格距<=g_max×1.5, 全格有效)",
                   "why_not_half_pixel": "半像元间距在30m冠层DEM上量的是像元间噪声, "
                                         "v1实测 ok 从43跌到5, 过度拒绝; 逐格版保留 "
                                         "1/4处地形反例拦截能力且不误杀",
                   "synthetic_proof": "w3e_synthetic.json: 1/4处±20m峰/谷, "
                                      "midpoint放行, supercover拦截"},
    "funnel": {"picked": 250, "d_too_short": 3, "snap_fail(县界外NaN)": 198,
               "solve_fail": 22, "ok": len(ok)},
    "n_ok": len(ok),
    "L_len_over_actual": {"p25": q("ratio_len", 25), "p50": q("ratio_len", 50),
                          "p75": q("ratio_len", 75)},
    "L_cost_over_actual_p50": q("ratio_cost", 50),
    "mu_actual": {"p50": q("mu_actual", 50), "p90": q("mu_actual", 90)},
    "mu_len": {"p50": q("mu_len", 50), "p90": q("mu_len", 90)},
    "yuan_per_km_sane_lt50k": {
        "n": len(sane),
        "p25": round(float(np.percentile(yk, 25)), 0),
        "p50": round(float(np.percentile(yk, 50)), 0),
        "p75": round(float(np.percentile(yk, 75)), 0),
        "p90": round(float(np.percentile(yk, 90)), 0)},
    "cost_overflow_segments": {
        "n": len(insane),
        "note": "路径被迫穿越横坡≥边坡坡率90%的格子, A_cut发散, 属'无合理路线'信号, "
                "计入修路不可行而非造价统计",
        "ykm_min": round(min(r["ykm"] for r in insane), 0) if insane else None},
    "scale_limits": [
        "仅屏山县界内 OSM 机动化道路 2.5km 切段; 有效样本 n=%d, 不代表全川" % len(ok),
        "OSM 线位 vs 30m DEM 配准误差约±1像元; 纵坡高尾部分来自冠层噪声(FABDEM待复算)",
        "结论适用于 30m 尺度地形决策; 更细尺度(单弯道/挡墙)不可分辨",
        "snap_fail 198段=县界外NaN, 修OSM裁剪到县界可回收, 属采样而非模型限制",
    ],
}
with open(OUT + "w3e_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2))
