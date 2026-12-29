# -*- coding: utf-8 -*-
"""3 新账号正式合并: -> 统一 csv(分析表同构) + 摘要json。
字段映射同 23 账号口径: R=serial_number, kg=delivery_weight(每R总量口径),
laps=delivery_work_lap, 吨=laps口径校验, 时间戳/坐标/城市。
输出: out/w5_merge/records_3acct.csv + summary.json
"""
import csv
import json
import os
from datetime import datetime, timezone, timedelta

base = "/data/sc_diaoyun_3acct_20261103/raw/"
OUT = "/data/bamboo_econ_20261103/out/w5_merge/"
os.makedirs(OUT, exist_ok=True)
CST = timezone(timedelta(hours=8))

rows = []
for acct in ("01000000003", "01000000004", "01000000005"):
    fp = (base + acct + "/原始接口/" + acct + "/记录列表/"
          "flight_records_all.json")
    recs = json.load(open(fp, encoding="utf-8"))
    n_kg = n_laps = 0
    for r in recs:
        kg = r.get("delivery_weight")
        laps = r.get("delivery_work_lap")
        ts = r.get("start_timestamp")
        try:
            dt = datetime.fromtimestamp(int(ts), CST).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            dt = ""
        w = r.get("work_time_seconds")
        rows.append({
            "acct": acct, "R": r.get("serial_number") or r.get("no"),
            "mode": r.get("mode_name"), "usage": r.get("usage_type"),
            "city": r.get("city"), "district": r.get("district"),
            "lng": r.get("lng"), "lat": r.get("lat"),
            "dt": dt, "work_s": w, "kg": kg, "laps": laps,
            "plot": r.get("plot_name"), "team": r.get("team_name"),
        })
        if isinstance(kg, (int, float)) and kg > 0:
            n_kg += 1
        if isinstance(laps, (int, float)) and laps > 0:
            n_laps += 1
    print(acct, len(recs), "kg>0:", n_kg, "laps>0:", n_laps, flush=True)

with open(OUT + "records_3acct.csv", "w", newline="", encoding="utf-8-sig") as f:
    wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    wtr.writeheader()
    wtr.writerows(rows)

# 摘要
import collections
by_mode = collections.Counter(r["mode"] for r in rows)
by_city = collections.Counter((r["city"] or "?") for r in rows)
by_month = collections.Counter((r["dt"][:7] if r["dt"] else "?") for r in rows)
kg_vals = [r["kg"] for r in rows if isinstance(r["kg"], (int, float)) and r["kg"] > 0]
s_vals = [r["work_s"] for r in rows if isinstance(r["work_s"], (int, float)) and r["work_s"] > 0]
laps_vals = [r["laps"] for r in rows if isinstance(r["laps"], (int, float)) and r["laps"] > 0]
per_lap_kg = []
for r in rows:
    if isinstance(r["kg"], (int, float)) and isinstance(r["laps"], (int, float)) \
            and r["laps"] > 0 and r["kg"] > 0:
        per_lap_kg.append(r["kg"] / r["laps"])
import numpy as np
summary = {
    "version": "w5_merge-v1 (3acct -> analysis schema)",
    "n_total": len(rows),
    "by_mode": dict(by_mode.most_common(8)),
    "by_city_top10": dict(by_city.most_common(10)),
    "by_month": dict(sorted(by_month.items())),
    "kg_per_R": {"n": len(kg_vals), "p50": float(np.median(kg_vals)) if kg_vals else None,
                 "sum_t": round(sum(kg_vals) / 1000, 1)},
    "work_s_p50": float(np.median(s_vals)) if s_vals else None,
    "laps_p50": float(np.median(laps_vals)) if laps_vals else None,
    "kg_per_lap_p50": round(float(np.median(per_lap_kg)), 1) if per_lap_kg else None,
    "schema_note": "同构于23账号主表; kg=delivery_weight(每R总量); 每趟载重=kg/laps",
}
json.dump(summary, open(OUT + "summary.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
print("csv rows:", len(rows), "->", OUT + "records_3acct.csv", flush=True)
