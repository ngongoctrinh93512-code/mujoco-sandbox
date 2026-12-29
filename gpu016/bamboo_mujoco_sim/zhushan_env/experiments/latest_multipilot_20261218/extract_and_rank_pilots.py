"""Unified Latest 10Hz Lifting Pilot Extraction & Multi-Dimensional Skill Ranking.
Reads read-only across:
  1. /data/zh_dji_pool/details/ (live 32-worker pool, op=2 lift)
  2. /data/zh_dji_pool/from_tos/115/ (115 Fujian bamboo lifting relay)
  3. /data/zh_dji_pool/from_tos/121/ (121 pool relay, op=2 lift)
  4. /data/zh_dji_121_17pilots/details/ (17-pilot benchmark)
  5. /data/zh_dji_session41/pilot/details/ (flagship Zhushan pilot 5f60c721d92a99f3, usage_type==2)
Zero interference with running crawlers.
"""
from __future__ import annotations
import csv, gzip, json, math, os, sqlite3, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

OUT_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/latest_multipilot_20261218")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CAP_KG_BY_DRONE = {
    "T100S": 93.4,
    "T100": 83.4,
    "T70": 65.0,
    "T70P": 65.0,
    "T60": 50.0,
    "T55": 50.0,
    "T50": 40.0,
    "DJI FlyCart 200": 150.0,
}
NOMINAL_KWH_BY_DRONE = {
    "T100S": 2.1525,
    "T100": 2.1525,
    "T70": 1.5400,
    "T70P": 1.5400,
    "T60": 1.5400,
    "T55": 1.5400,
    "T50": 1.5400,
    "DJI FlyCart 200": 3.5000,
}

# Frozen V5.0 structural economics (RMB)
REV_YUAN_PER_TON = 164.48169275842278
W_TIME_YUAN_H = 40.005397789686
C_ELEC_YUAN_KWH = 0.7936234346310782
C_SWAP_YUAN = 18.66
TAU_SWAP_S = 90.0


def parse_one_sortie(args: Tuple[str, str, str]) -> Optional[Dict[str, Any]]:
    check_path_str, pilot_hash, source = args
    cp = Path(check_path_str)
    stem = cp.stem
    ddir = cp.parent
    try:
        chk = json.loads(cp.read_text(encoding="utf-8"))
        if chk.get("qc") != "verified":
            return None
        metap = ddir / f"{stem}.json"
        if not metap.exists():
            return None
        meta = json.loads(metap.read_text(encoding="utf-8"))
        usage_type = meta.get("usage_type")
        if usage_type is not None and int(usage_type) != 2:
            return None
        csvgz = ddir / (chk["sha_playback"] + ".csv.gz")
        if not csvgz.exists():
            return None

        t_s, rel_h, vxy, vup, soc, load = [], [], [], [], [], []
        with gzip.open(csvgz, "rt", encoding="utf-8") as g:
            rdr = csv.DictReader(g)
            for row in rdr:
                t_s.append(float(row["t_s"]))
                rel_h.append(float(row["relative_height_m"]))
                vxy.append(float(row["vxy_ms"]))
                vup.append(float(row["vup_ms"]))
                s_val = row.get("soc_raw", "")
                soc.append(float(s_val) if s_val not in ("", "None", None) else float("nan"))
                l_val = row.get("load_proxy_kg", "")
                load.append(float(l_val) if l_val not in ("", "None", None) else float("nan"))

        n = len(t_s)
        if n < 30:
            return None

        t_arr = np.asarray(t_s, dtype=np.float64)
        h_arr = np.asarray(rel_h, dtype=np.float64)
        vxy_arr = np.asarray(vxy, dtype=np.float64)
        vup_arr = np.asarray(vup, dtype=np.float64)
        soc_arr = np.asarray(soc, dtype=np.float64)
        load_arr = np.asarray(load, dtype=np.float64)

        dur_s = float(t_arr[-1] - t_arr[0])
        if dur_s < 20.0 or dur_s > 3600.0:
            return None

        soc_valid = soc_arr[np.isfinite(soc_arr)]
        start_soc = float(soc_valid[0]) if len(soc_valid) else float("nan")
        end_soc = float(soc_valid[-1]) if len(soc_valid) else float("nan")

        dt = np.diff(t_arr)
        dt_ok = np.where((dt > 0.02) & (dt < 1.0), dt, np.nan)
        dvxy = np.diff(vxy_arr)
        acc_xy = dvxy / dt_ok
        acc_xy_valid = acc_xy[np.isfinite(acc_xy)]
        acc_xy_rms = float(np.sqrt(np.mean(acc_xy_valid ** 2))) if len(acc_xy_valid) else float("nan")

        dvup = np.diff(vup_arr)
        acc_z = dvup / dt_ok
        acc_z_valid = acc_z[np.isfinite(acc_z)]
        acc_z_rms = float(np.sqrt(np.mean(acc_z_valid ** 2))) if len(acc_z_valid) else float("nan")

        is_loaded = np.nan_to_num(load_arr, nan=0.0) >= 15.0
        moving = vxy_arr >= 2.0
        loaded_moving = is_loaded & moving
        empty_moving = (~is_loaded) & moving

        vxy_p90 = float(np.nanpercentile(vxy_arr, 90))
        vxy_max = float(np.nanmax(vxy_arr))
        vxy_loaded_med = float(np.nanmedian(vxy_arr[loaded_moving])) if loaded_moving.sum() >= 10 else float("nan")
        vxy_empty_med = float(np.nanmedian(vxy_arr[empty_moving])) if empty_moving.sum() >= 10 else float("nan")
        hover_frac = float(np.mean(vxy_arr < 1.0))
        loaded_frac = float(np.mean(is_loaded))

        raw_wt = meta.get("delivery_net_weight")
        if raw_wt is None:
            raw_wt = meta.get("delivery_weight")
        total_kg = float(raw_wt) / 1000.0 if raw_wt is not None else float("nan")
        if raw_wt is not None and 15.0 <= float(raw_wt) <= 2000.0:
            total_kg = float(raw_wt)

        laps = meta.get("delivery_work_lap")
        laps_f = float(laps) if laps is not None else float("nan")

        drone_type = str(meta.get("drone_type") or "").strip()
        ts_start = meta.get("start_timestamp")
        max_h_dist = meta.get("max_horizon_distance")
        max_v_dist = meta.get("max_vertical_distance")
        loc = str(meta.get("location") or "").strip()
        nick = str(meta.get("nickname") or "").strip()

        return {
            "record_id": stem,
            "pilot_hash": pilot_hash,
            "source": source,
            "check_path": check_path_str,
            "drone_type": drone_type,
            "start_timestamp": int(ts_start) if ts_start is not None else 0,
            "n_samples": n,
            "duration_s": round(dur_s, 2),
            "delivery_work_lap": laps_f,
            "total_kg": round(total_kg, 3) if np.isfinite(total_kg) else float("nan"),
            "max_horizon_distance_m": float(max_h_dist) if max_h_dist is not None else float("nan"),
            "max_vertical_distance_m": float(max_v_dist) if max_v_dist is not None else float("nan"),
            "max_rel_height_m": round(float(np.nanmax(h_arr)), 2),
            "start_soc": start_soc,
            "end_soc": end_soc,
            "vxy_p90_ms": round(vxy_p90, 3),
            "vxy_max_ms": round(vxy_max, 3),
            "vxy_loaded_med_ms": round(vxy_loaded_med, 3) if np.isfinite(vxy_loaded_med) else float("nan"),
            "vxy_empty_med_ms": round(vxy_empty_med, 3) if np.isfinite(vxy_empty_med) else float("nan"),
            "hover_frac": round(hover_frac, 4),
            "loaded_frac": round(loaded_frac, 4),
            "acc_xy_rms": round(acc_xy_rms, 4) if np.isfinite(acc_xy_rms) else float("nan"),
            "acc_z_rms": round(acc_z_rms, 4) if np.isfinite(acc_z_rms) else float("nan"),
            "location": loc,
            "nickname": nick,
        }
    except Exception:
        return None


def main():
    t0 = time.time()
    pilot_meta = {}
    con = sqlite3.connect("file:/data/zh_dji_pool/progress_pool.db?mode=ro", uri=True)
    for owner, prio, tier, prov, city, total_25 in con.execute(
        "SELECT owner, priority, tier, prov, city, total_25 FROM pilots_pool"
    ):
        pilot_meta[owner] = {"prov": prov or "未知", "city": city or "未知", "tier": tier or "", "total_25": total_25 or 0}
    con.close()

    s41_pid = Path("/data/zh_dji_session41/pilot_id").read_text().strip()
    pilot_meta.setdefault(s41_pid, {"prov": "福建", "city": "南平(竹山主力)", "tier": "tier0_zhushan_main", "total_25": 4249})

    seen_rids: Dict[str, Tuple[str, str, str]] = {}

    def add_dir(base_details: Path, source: str):
        if not base_details.exists():
            return
        for pdir in sorted(base_details.iterdir()):
            if not pdir.is_dir():
                continue
            phash = pdir.name
            for cp in pdir.glob("*.check"):
                rid = cp.stem
                if rid not in seen_rids:
                    seen_rids[rid] = (str(cp), phash, source)

    add_dir(Path("/data/zh_dji_pool/details"), "gpu016_pool")
    for p in Path("/data/zh_dji_pool/from_tos").rglob("*.check"):
        rid = p.stem
        phash = p.parent.name
        src = "tos_115" if "/115/" in str(p) else "tos_121"
        if rid not in seen_rids:
            seen_rids[rid] = (str(p), phash, src)

    add_dir(Path("/data/zh_dji_121_17pilots/details"), "121_17pilots")

    s41_dir = Path("/data/zh_dji_session41/pilot/details")
    if s41_dir.exists():
        for cp in s41_dir.glob("*.check"):
            rid = cp.stem
            if rid not in seen_rids:
                seen_rids[rid] = (str(cp), s41_pid, "session41")

    tasks = list(seen_rids.values())
    print(f"Scanning {len(tasks)} deduplicated .check files across all 4 sources with 32 workers...", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=32) as pool:
        for res in pool.map(parse_one_sortie, tasks, chunksize=64):
            if res is not None:
                rows.append(res)

    df = pd.DataFrame(rows)
    print(f"Extracted {len(df)} verified lifting (usage_type=2) 10Hz sorties across {df['pilot_hash'].nunique()} pilots in {time.time()-t0:.1f}s", flush=True)

    fc_sub = df[(df["drone_type"] == "DJI FlyCart 200") & (df["delivery_work_lap"] >= 1) & (df["total_kg"] > 20)]
    if len(fc_sub) >= 10:
        fc_q = fc_sub["total_kg"] / fc_sub["delivery_work_lap"]
        print(f"DJI FlyCart 200 empirical load/lap (n={len(fc_sub)}): median={fc_q.median():.1f} kg, p90={fc_q.quantile(0.9):.1f} kg, p95={fc_q.quantile(0.95):.1f} kg, p99={fc_q.quantile(0.99):.1f} kg, max={fc_q.max():.1f} kg", flush=True)

    raw_pq = OUT_DIR / "all_pilots_lift_sorties_latest.parquet"
    df.to_parquet(raw_pq, index=False, compression="zstd")

    df["cap_kg"] = df["drone_type"].map(CAP_KG_BY_DRONE)
    df["nominal_kwh"] = df["drone_type"].map(NOMINAL_KWH_BY_DRONE)
    valid = df[
        df["cap_kg"].notna()
        & df["start_soc"].notna()
        & df["end_soc"].notna()
        & (df["start_soc"] >= 80.0)
        & (df["end_soc"] >= 0.0)
        & (df["end_soc"] <= 75.0)
        & (df["start_soc"] > df["end_soc"] + 15.0)
        & (df["delivery_work_lap"] >= 1.0)
        & (df["total_kg"] >= 20.0)
        & (df["duration_s"] >= 60.0)
        & (df["max_horizon_distance_m"] >= 30.0)
        & (df["max_horizon_distance_m"] <= 3000.0)
    ].copy()

    valid["payload_per_lap_kg"] = valid["total_kg"] / valid["delivery_work_lap"]
    valid["cap_util"] = valid["payload_per_lap_kg"] / valid["cap_kg"]
    valid = valid[(valid["cap_util"] >= 0.20) & (valid["cap_util"] <= 1.25)].copy()

    valid["soc_drop"] = valid["start_soc"] - valid["end_soc"]
    valid["soc_per_lap"] = valid["soc_drop"] / valid["delivery_work_lap"]
    valid["e_kwh"] = valid["nominal_kwh"] * (valid["soc_drop"] / 100.0) * 0.90
    valid["t_tot_s"] = valid["duration_s"] + TAU_SWAP_S
    valid["rev_yuan"] = REV_YUAN_PER_TON * (valid["total_kg"] / 1000.0)
    valid["cost_yuan"] = W_TIME_YUAN_H * (valid["t_tot_s"] / 3600.0) + C_ELEC_YUAN_KWH * valid["e_kwh"] + C_SWAP_YUAN
    valid["net_profit_yuan"] = valid["rev_yuan"] - valid["cost_yuan"]
    valid["pph_yuan"] = valid["net_profit_yuan"] / (valid["t_tot_s"] / 3600.0)
    valid["kg_per_h"] = valid["total_kg"] / (valid["t_tot_s"] / 3600.0)
    valid["tail_lap_feasible"] = (valid["end_soc"] - 15.0) >= (0.75 * np.maximum(valid["soc_per_lap"], 8.0))
    valid["cycle_s_per_lap"] = valid["duration_s"] / valid["delivery_work_lap"]

    # Distance- & Drone-Controlled Residual Profit/Hour (OLS controlling for drone_type, log(dist), log(dist)^2, vertical_dist)
    valid["log_dist"] = np.log(np.maximum(valid["max_horizon_distance_m"], 30.0))
    valid["v_dist"] = valid["max_vertical_distance_m"].fillna(valid["max_rel_height_m"]).clip(0, 500)
    dummies = pd.get_dummies(valid["drone_type"], drop_first=False, dtype=float)
    X_cols = pd.concat([
        dummies,
        valid[["log_dist", "v_dist"]],
        (valid["log_dist"] ** 2).rename("log_dist2"),
    ], axis=1)
    X = X_cols.to_numpy(dtype=np.float64)
    y_pph = valid["pph_yuan"].to_numpy(dtype=np.float64)
    y_kgh = valid["kg_per_h"].to_numpy(dtype=np.float64)
    beta_pph, *_ = np.linalg.lstsq(X, y_pph, rcond=None)
    beta_kgh, *_ = np.linalg.lstsq(X, y_kgh, rcond=None)
    valid["expected_pph_yuan"] = X @ beta_pph
    valid["skill_residual_pph_yuan"] = valid["pph_yuan"] - valid["expected_pph_yuan"]
    valid["expected_kgh"] = X @ beta_kgh
    valid["skill_residual_kgh"] = valid["kg_per_h"] - valid["expected_kgh"]

    pilot_rows = []
    for phash, g in valid.groupby("pilot_hash"):
        n_v = int(len(g))
        n_raw = int((df["pilot_hash"] == phash).sum())
        if n_v < 25:
            continue
        meta_p = pilot_meta.get(phash, {"prov": "未知", "city": "未知", "tier": ""})
        dom_drone = str(g["drone_type"].value_counts().index[0])
        drone_mix = {str(k): int(v) for k, v in g["drone_type"].value_counts().items()}
        locs = [x for x in g["location"].tolist() if x]
        top_loc = Counter(locs).most_common(1)[0][0] if locs else ""
        prov = meta_p["prov"]
        city = meta_p["city"]
        if prov == "未知" and top_loc:
            for p_cand in ["福建", "四川", "江西", "云南", "浙江", "贵州", "湖南", "湖北", "广西", "广东", "安徽", "重庆"]:
                if p_cand in top_loc:
                    prov = p_cand
                    break

        cap_util_pct = 100.0 * float(g["cap_util"].mean())
        sweetspot_pct = 100.0 * float(((g["end_soc"] >= 15.0) & (g["end_soc"] < 25.0)).mean())
        waste_ge25_pct = 100.0 * float((g["end_soc"] >= 25.0).mean())
        waste_ge30_pct = 100.0 * float((g["end_soc"] >= 30.0).mean())
        risk_lt15_pct = 100.0 * float((g["end_soc"] < 15.0).mean())
        severe_lt10_pct = 100.0 * float((g["end_soc"] < 10.0).mean())
        tail_feas_pct = 100.0 * float(g["tail_lap_feasible"].mean())

        end_soc_med = float(g["end_soc"].median())
        end_soc_mean = float(g["end_soc"].mean())
        q_lap_mean = float(g["payload_per_lap_kg"].mean())
        laps_mean = float(g["delivery_work_lap"].mean())
        dist_med = float(g["max_horizon_distance_m"].median())
        vdist_med = float(g["v_dist"].median())
        dur_mean = float(g["duration_s"].mean())

        vxy_p90_med = float(g["vxy_p90_ms"].median())
        vxy_loaded_med = float(g["vxy_loaded_med_ms"].median())
        vxy_empty_med = float(g["vxy_empty_med_ms"].median())
        hover_frac_pct = 100.0 * float(g["hover_frac"].mean())
        acc_xy_rms_med = float(g["acc_xy_rms"].median())

        emp_kgh = float(g["kg_per_h"].mean())
        emp_pph = float(g["pph_yuan"].mean())
        resid_pph = float(g["skill_residual_pph_yuan"].mean())
        resid_kgh = float(g["skill_residual_kgh"].mean())

        # Composite Skill Score (0-100)
        s_econ = float(np.clip((resid_pph + 55.0) / 110.0, 0.0, 1.0) * 35.0)
        s_load = float(np.clip((cap_util_pct - 55.0) / 40.0, 0.0, 1.0) * 25.0)
        s_bat_eff = float(np.clip(1.0 - max(0.0, end_soc_mean - 18.0) / 22.0, 0.0, 1.0)) * 12.0
        s_bat_safe = float(np.clip(1.0 - (risk_lt15_pct / 50.0) - (severe_lt10_pct / 25.0), 0.0, 1.0)) * 13.0
        s_bat = s_bat_eff + s_bat_safe
        s_hover = float(np.clip((48.0 - hover_frac_pct) / 28.0, 0.0, 1.0)) * 8.0
        s_speed = float(np.clip((vxy_loaded_med - 6.0) / 6.0, 0.0, 1.0)) * 7.0
        s_ctrl = s_hover + s_speed

        skill_score = round(s_econ + s_load + s_bat + s_ctrl, 1)

        if skill_score >= 72.0 and risk_lt15_pct < 20.0:
            arch = "S级·顶尖高效稳健型"
        elif resid_pph >= 15.0 and risk_lt15_pct >= 25.0:
            arch = "高产激进低电风险型"
        elif cap_util_pct >= 82.0 and waste_ge25_pct < 35.0 and risk_lt15_pct < 25.0:
            arch = "A级·高效稳健型"
        elif waste_ge25_pct >= 50.0 and cap_util_pct < 75.0:
            arch = "保守早降+严重轻载低效型"
        elif waste_ge25_pct >= 50.0:
            arch = "保守早降电量浪费型"
        elif cap_util_pct < 72.0:
            arch = "严重轻载未满编型"
        elif risk_lt15_pct >= 35.0:
            arch = "激进低电高违约型"
        else:
            arch = "均衡中等型"

        issues = []
        if cap_util_pct < 76.0:
            issues.append(f"轻载(仅{cap_util_pct:.0f}%额载)")
        if waste_ge25_pct >= 45.0:
            issues.append(f"早降浪费({waste_ge25_pct:.0f}%架次余电≥25%)")
        if risk_lt15_pct >= 25.0:
            issues.append(f"低电高危({risk_lt15_pct:.0f}%架次<15%,{severe_lt10_pct:.0f}%<10%)")
        if hover_frac_pct >= 40.0:
            issues.append(f"悬停/装卸废时偏高({hover_frac_pct:.0f}%)")
        if np.isfinite(vxy_loaded_med) and vxy_loaded_med < 8.0:
            issues.append(f"重载巡航偏慢({vxy_loaded_med:.1f}m/s)")
        if not issues:
            issues.append("各项指标均衡逼近前沿")

        pilot_rows.append({
            "pilot_hash": phash,
            "prov": prov,
            "city": city,
            "top_location": top_loc[:28],
            "dominant_drone": dom_drone,
            "drone_mix": drone_mix,
            "sources": sorted(g["source"].unique().tolist()),
            "n_raw_lift": n_raw,
            "n_valid_full_bat": n_v,
            "skill_score": skill_score,
            "score_breakdown": {
                "econ_35": round(s_econ, 1),
                "load_25": round(s_load, 1),
                "battery_25": round(s_bat, 1),
                "control_15": round(s_ctrl, 1),
            },
            "archetype": arch,
            "diagnosis": "；".join(issues),
            "emp_pph_yuan": round(emp_pph, 2),
            "expected_pph_yuan": round(float(g["expected_pph_yuan"].mean()), 2),
            "skill_residual_pph_yuan": round(resid_pph, 2),
            "emp_kg_per_h": round(emp_kgh, 1),
            "skill_residual_kgh": round(resid_kgh, 1),
            "cap_util_pct": round(cap_util_pct, 1),
            "payload_per_lap_kg": round(q_lap_mean, 1),
            "laps_mean": round(laps_mean, 2),
            "dist_med_m": round(dist_med, 0),
            "vdist_med_m": round(vdist_med, 0),
            "dur_mean_s": round(dur_mean, 1),
            "end_soc_mean": round(end_soc_mean, 1),
            "end_soc_med": round(end_soc_med, 1),
            "sweetspot_15_25_pct": round(sweetspot_pct, 1),
            "waste_ge25_pct": round(waste_ge25_pct, 1),
            "waste_ge30_pct": round(waste_ge30_pct, 1),
            "tail_lap_feas_pct": round(tail_feas_pct, 1),
            "risk_lt15_pct": round(risk_lt15_pct, 1),
            "severe_lt10_pct": round(severe_lt10_pct, 1),
            "vxy_loaded_med_ms": round(vxy_loaded_med, 2) if np.isfinite(vxy_loaded_med) else 0.0,
            "vxy_empty_med_ms": round(vxy_empty_med, 2) if np.isfinite(vxy_empty_med) else 0.0,
            "vxy_p90_med_ms": round(vxy_p90_med, 2),
            "hover_frac_pct": round(hover_frac_pct, 1),
            "acc_xy_rms_med": round(acc_xy_rms_med, 3) if np.isfinite(acc_xy_rms_med) else 0.0,
        })

    pilot_rows.sort(key=lambda r: -r["skill_score"])
    for idx, r in enumerate(pilot_rows, 1):
        r["rank"] = idx
        if idx <= max(1, int(round(len(pilot_rows) * 0.22))):
            r["tier_grade"] = "S/A+ (高水平梯队)"
        elif idx <= max(2, int(round(len(pilot_rows) * 0.50))):
            r["tier_grade"] = "A/B+ (中上梯队)"
        elif idx <= max(3, int(round(len(pilot_rows) * 0.78))):
            r["tier_grade"] = "B/C (中下待提效)"
        else:
            r["tier_grade"] = "D (低水平/高风险待改造)"

    out = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_total_verified_lift_sorties": int(len(df)),
        "n_valid_full_bat_sorties": int(len(valid)),
        "n_pilots_total_extracted": int(df["pilot_hash"].nunique()),
        "n_pilots_ranked_ge25": int(len(pilot_rows)),
        "drone_counts_valid": {str(k): int(v) for k, v in valid["drone_type"].value_counts().items()},
        "ols_r2_pph": round(float(1.0 - np.var(valid["skill_residual_pph_yuan"]) / np.var(valid["pph_yuan"])), 4),
        "pilots": pilot_rows,
    }
    out_json = OUT_DIR / "pilot_skill_ranking_latest.json"
    out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    valid.to_parquet(OUT_DIR / "valid_full_bat_lift_sorties_latest.parquet", index=False, compression="zstd")

    print(f"\n=== PILOT SKILL RANKING COMPLETE ({len(pilot_rows)} ranked pilots, {len(valid)} valid full-bat sorties, OLS R2={out['ols_r2_pph']}) ===")
    hdr = f"{'Rk':>2} {'Hash':>16} {'Loc':>10} {'Drone':>7} {'N':>4} {'Score':>5} {'ResidPPH':>8} {'PPH':>6} {'Util%':>5} {'EndSoC':>6} {'W>=25%':>6} {'R<15%':>5} {'Hov%':>5} {'Vld':>4} {'Arch'}"
    print(hdr)
    for r in pilot_rows:
        loc = f"{r['prov']}-{r['city']}"[:10]
        dr = r["dominant_drone"].replace("DJI FlyCart 200", "FC200")
        print(f"{r['rank']:2d} {r['pilot_hash']:>16} {loc:>10} {dr:>7} {r['n_valid_full_bat']:4d} {r['skill_score']:5.1f} {r['skill_residual_pph_yuan']:+8.1f} {r['emp_pph_yuan']:6.1f} {r['cap_util_pct']:5.1f} {r['end_soc_med']:6.1f} {r['waste_ge25_pct']:6.1f} {r['risk_lt15_pct']:5.1f} {r['hover_frac_pct']:5.1f} {r['vxy_loaded_med_ms']:4.1f} {r['archetype']}")

if __name__ == "__main__":
    main()
