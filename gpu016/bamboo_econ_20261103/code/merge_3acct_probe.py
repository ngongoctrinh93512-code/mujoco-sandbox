# -*- coding: utf-8 -*-
"""3 新账号最小合并器: 抽记录级字段(时间/坐标/kg/时长/趟数) -> 统一 csv。
先探 flight_records_all.json 的 schema, 再合并。小步: 先打印 schema 和计数。
"""
import json

base = "/data/sc_diaoyun_3acct_20261103/raw/"
for acct in ("01000000003", "01000000004", "01000000005"):
    fp = (base + acct + "/原始接口/" + acct + "/记录列表/"
          "flight_records_all.json")
    try:
        obj = json.load(open(fp, encoding="utf-8"))
        if isinstance(obj, dict):
            print(acct, "dict keys:", list(obj.keys())[:10])
            recs = obj.get("list") or obj.get("records") or obj.get("data") or []
            if isinstance(recs, dict):
                print("  data keys:", list(recs.keys())[:10])
                recs = recs.get("list", [])
        else:
            recs = obj
        print(acct, "n_records:", len(recs))
        if recs:
            r0 = recs[0]
            ks = list(r0.keys()) if isinstance(r0, dict) else type(r0)
            print("  fields:", ks)
            for k in ("startTime", "endTime", "totalWeight", "totalDuration",
                      "laps", "deviceName", "payload", "workArea"):
                if isinstance(r0, dict) and k in r0:
                    print("   ", k, "=", str(r0[k])[:60])
    except Exception as e:
        print(acct, "ERR", e)
