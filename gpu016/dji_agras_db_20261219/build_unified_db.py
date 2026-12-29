#!/usr/bin/env python3
"""Build the unified, zero-duplicate DJI Agras 10Hz + Incremental KML Database.

Output root: /data/dji_agras_db_20261219/
Reuses existing verified Parquet shards from:
  - /data/zh_dji_pool/parquet_10hz/        (gpu016-pool + session41 + zh121_17pilots)
  - /data/zh_dji_pool/from_tos/115_legacy_parquet/ (115 legacy 18.6k flights)
And decodes all remaining pulled .bin files from:
  - /data/zh_dji_pool/from_tos/115/        (115-pool)
  - /data/zh_dji_pool/from_tos/121/        (121-pool extracted + pool_details)
  - /data/zh_dji_pool/from_tos/121_legacy/ (121 legacy 14.5k flights)
With strict global deduplication by `rid`, exact `in_v2_lift_base` join against
the 283,501 v2.0.1 lifting base table, full incremental KML ZIP index, summary
tables, empirical calibration JSON, and SQLite catalog.
"""
from __future__ import annotations

import datetime
import glob
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, "/data/zh_dji_pool")
from build_parquet_10hz import decode_one_task  # noqa: E402

DB_ROOT = Path("/data/dji_agras_db_20261219")
TABLES_DIR = DB_ROOT / "tables"
CALIB_DIR = DB_ROOT / "calibration"
BASE_V2_PATH = Path("/data/zh_dji_session41/lift_ids.txt")
OLD_KML_PATH = Path("/data/zh_dji_pool/dedup/existing_kml_rids.txt")

RID_RE = re.compile(r"(R[0-9]{6,})")


def load_pilot_geo_map() -> Dict[str, Tuple[str, str]]:
    """Return anonymized owner_hash -> (prov, city). Zero PII."""
    geo: Dict[str, Tuple[str, str]] = {}
    for dbp in [
        "/data/zh_dji_pool/progress_pool.db",
        "/data/zh_dji_pool/from_tos/115/115/progress_pool.db",
        "/data/zh_dji_pool/from_tos/121/121/progress_pool_121.db",
    ]:
        if not os.path.exists(dbp):
            continue
        try:
            c = sqlite3.connect(dbp)
            for o, prov, city in c.execute("SELECT owner, prov, city FROM pilots_pool"):
                if o and (o not in geo or geo[o][0] in ("", "未知")):
                    geo[o] = (str(prov or ""), str(city or ""))
            c.close()
        except Exception:
            pass
    return geo


def load_lists_fresh_meta() -> Dict[str, Dict[str, Any]]:
    """Load serial_number -> {op_bucket, start_ts, owner} from all lists_fresh JSONs across 3 nodes."""
    out: Dict[str, Dict[str, Any]] = {}
    patterns = [
        "/data/zh_dji_pool/lists_fresh/*_2025plus.json",
        "/data/zh_dji_pool/from_tos/115/115/lists_fresh/*_2025plus.json",
        "/data/zh_dji_pool/from_tos/115/115/lists_fresh/lists_fresh/*_2025plus.json",
        "/data/zh_dji_pool/from_tos/121/121/lists_fresh/*_2025plus.json",
        "/data/zh_dji_pool/from_tos/121/121/lists_fresh/lists_fresh/*_2025plus.json",
    ]
    for pat in patterns:
        for fp in glob.glob(pat):
            owner = Path(fp).name.split("_2025plus")[0]
            try:
                rows = json.loads(Path(fp).read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                continue
            for x in rows:
                sn = x.get("serial_number") or ""
                if not sn.startswith("R"):
                    continue
                is_lift = (
                    x.get("usage_type") == 2
                    or (x.get("delivery_work_lap") or 0) > 0
                    or (x.get("delivery_net_weight") or 0) > 0
                )
                op_b = "lift" if is_lift else ("spread" if x.get("usage_type") == 1 else "spray")
                ts = x.get("start_timestamp") or 0
                if ts > 1e12:
                    ts = ts / 1000.0
                out[sn] = {"op_bucket": op_b, "start_ts": float(ts), "owner": owner}
    return out


def copy_existing_parquet_source(
    src_dir: Path,
    source_override: Optional[str],
    seen_rids: Set[str],
    shard_counters: Dict[str, int],
    all_meta_rows: List[Dict[str, Any]],
) -> int:
    """Import already-built Parquet shards with strict global rid deduplication."""
    idx_p = src_dir / "flights_index.parquet"
    if not idx_p.exists():
        print(f"[IMPORT] skip missing {idx_p}", flush=True)
        return 0
    rows = pq.read_table(idx_p).to_pylist()
    keep_by_bucket: Dict[str, Set[str]] = {"lift": set(), "spread": set(), "spray": set()}
    rid_to_row: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        rid = r["rid"]
        if rid in seen_rids:
            continue
        seen_rids.add(rid)
        if source_override:
            r["source"] = source_override
        if r.get("owner") in ("", "details", None) and r.get("source") == "115_legacy":
            r["owner"] = hashlib.sha256(b"115_legacy_pilot").hexdigest()[:16]
        ob = r.get("op_bucket") or "spray"
        if ob not in keep_by_bucket:
            ob = "spray"
            r["op_bucket"] = ob
        keep_by_bucket[ob].add(rid)
        rid_to_row[rid] = r

    imported = 0
    for ob in ("lift", "spread", "spray"):
        src_bdir = src_dir / f"trajectories_{ob}"
        dst_bdir = TABLES_DIR / f"trajectories_{ob}"
        dst_bdir.mkdir(parents=True, exist_ok=True)
        if not src_bdir.exists():
            continue
        keep_set = keep_by_bucket[ob]
        if not keep_set:
            continue
        for pf in sorted(src_bdir.glob("part_*.parquet")):
            tbl = pq.read_table(pf)
            rids_col = tbl["rid"].to_pylist()
            uniq_in_file = set(rids_col)
            matched = uniq_in_file & keep_set
            if not matched:
                continue
            out_name = f"part_{shard_counters[ob]:05d}.parquet"
            dst_p = dst_bdir / out_name
            if len(matched) == len(uniq_in_file):
                shutil.copy2(pf, dst_p)
            else:
                mask = pa.array([x in keep_set for x in rids_col])
                sub_tbl = tbl.filter(mask)
                pq.write_table(sub_tbl, dst_p, compression="zstd", compression_level=3)
            rel_shard = f"trajectories_{ob}/{out_name}"
            for rid in matched:
                rid_to_row[rid]["parquet_shard"] = rel_shard
                all_meta_rows.append(rid_to_row[rid])
                imported += 1
            shard_counters[ob] += 1
    print(f"[IMPORT] from {src_dir}: imported={imported} unique flights", flush=True)
    return imported


def flush_traj_bucket(
    ob: str,
    buf_traj: List[Dict[str, Any]],
    buf_meta: List[Dict[str, Any]],
    shard_counters: Dict[str, int],
    all_meta_rows: List[Dict[str, Any]],
) -> None:
    if not buf_traj:
        return
    dst_bdir = TABLES_DIR / f"trajectories_{ob}"
    dst_bdir.mkdir(parents=True, exist_ok=True)
    out_name = f"part_{shard_counters[ob]:05d}.parquet"
    dst_p = dst_bdir / out_name
    tmp_p = dst_bdir / f".{out_name}.tmp"
    cols = list(buf_traj[0].keys())
    arrays = {}
    for col in cols:
        cat = np.concatenate([item[col] for item in buf_traj])
        arrays[col] = pa.array(cat, type=pa.string()) if col == "rid" else pa.array(cat)
    pq.write_table(pa.table(arrays), tmp_p, compression="zstd", compression_level=3)
    os.replace(tmp_p, dst_p)
    rel_shard = f"trajectories_{ob}/{out_name}"
    for m in buf_meta:
        m["parquet_shard"] = rel_shard
        all_meta_rows.append(m)
    buf_traj.clear()
    buf_meta.clear()
    shard_counters[ob] += 1


def discover_remaining_bins(seen_rids: Set[str]) -> List[Tuple[str, str, str]]:
    tasks: List[Tuple[str, str, str]] = []
    local_seen = set(seen_rids)
    yu_owner_hash = hashlib.sha256(b"yuxiaowei_spread_pilot").hexdigest()[:16]
    sources = [
        ("pool", "/data/zh_dji_pool/details/*/*.bin"),
        ("121_legacy", "/data/zh_dji_pool/from_tos/121_legacy_extracted/*/*.bin"),
        ("yuxiaowei", "/data/zh_dji_yuxiaowei_spread_10hz/details/*.bin"),
        ("115_pool", "/data/zh_dji_pool/from_tos/115/115/details/details/*/*.bin"),
        ("115_pool", "/data/zh_dji_pool/from_tos/115/115/details/*/*.bin"),
        ("121_pool", "/data/zh_dji_pool/from_tos/121/extracted/pool_details/*/*.bin"),
        ("121_pool", "/data/zh_dji_pool/from_tos/121/121/pool_details/*/*.bin"),
    ]
    for tag, pat in sources:
        for bp in sorted(glob.glob(pat)):
            rid = Path(bp).stem
            if rid in local_seen:
                continue
            local_seen.add(rid)
            owner = yu_owner_hash if tag == "yuxiaowei" else Path(bp).parent.name
            tasks.append((bp, tag, owner))
    return tasks


def scan_one_zip(args: Tuple[str, str]) -> List[Tuple[str, str, str, str, str]]:
    zp, src_node = args
    owner = Path(zp).parent.name
    out: List[Tuple[str, str, str, str, str]] = []
    try:
        with zipfile.ZipFile(zp) as zf:
            for member in zf.namelist():
                if not member.lower().endswith(".kml"):
                    continue
                m = RID_RE.search(member)
                if not m:
                    continue
                out.append((m.group(1), owner, src_node, zp, member))
    except Exception:
        pass
    return out


def build_kml_index(
    v2_base: Set[str],
    old_kml_773k: Set[str],
    all_10hz_rids: Set[str],
    lists_meta: Dict[str, Dict[str, Any]],
    geo_map: Dict[str, Tuple[str, str]],
    workers: int,
) -> Dict[str, Any]:
    zip_tasks: List[Tuple[str, str]] = []
    for src_node, pat in [
        ("gpu016", "/data/zh_dji_pool/kml/*/*.zip"),
        ("115", "/data/zh_dji_pool/from_tos/115/115/kml/kml/*/*.zip"),
        ("115", "/data/zh_dji_pool/from_tos/115/115/kml/*/*.zip"),
        ("121", "/data/zh_dji_pool/from_tos/121/extracted/pool_kml/*/*.zip"),
        ("121", "/data/zh_dji_pool/from_tos/121/121/pool_kml/*/*.zip"),
    ]:
        for zp in sorted(glob.glob(pat)):
            zip_tasks.append((zp, src_node))

    print(f"[KML_IDX] scanning {len(zip_tasks)} ZIP archives across 3 nodes...", flush=True)
    seen_kml: Set[str] = set()
    kml_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(scan_one_zip, zip_tasks, chunksize=32):
            for rid, owner, src_node, zp, member in res:
                if rid in seen_kml:
                    continue
                seen_kml.add(rid)
                lm = lists_meta.get(rid)
                op_b = lm["op_bucket"] if lm else ("lift" if rid in v2_base else "unknown")
                ts = lm["start_ts"] if lm else 0.0
                wd = datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d") if ts > 1e9 else ""
                if not wd:
                    dm = re.search(r"(202[0-9])([01][0-9])([0-3][0-9])", member)
                    if dm:
                        wd = f"{dm.group(1)}-{dm.group(2)}-{dm.group(3)}"
                prov, city = geo_map.get(owner, ("", ""))
                kml_rows.append({
                    "rid": rid,
                    "owner_hash": owner,
                    "source_node": src_node,
                    "prov": prov,
                    "city": city,
                    "op_bucket": op_b,
                    "work_date": wd,
                    "in_v2_lift_base": bool(rid in v2_base),
                    "in_old_773k_kml": bool(rid in old_kml_773k),
                    "has_10hz_pair": bool(rid in all_10hz_rids),
                    "zip_path": zp,
                    "zip_member": member,
                })

    if kml_rows:
        tbl = pa.Table.from_pylist(kml_rows)
        out_p = TABLES_DIR / "kml_incremental_index.parquet"
        pq.write_table(tbl, out_p, compression="zstd", compression_level=3)
    stats = {
        "zip_files_scanned": len(zip_tasks),
        "unique_kml_total": len(kml_rows),
        "by_node": dict(Counter(r["source_node"] for r in kml_rows)),
        "by_op_bucket": dict(Counter(r["op_bucket"] for r in kml_rows)),
        "new_lift_not_in_v2": sum(1 for r in kml_rows if r["op_bucket"] == "lift" and not r["in_v2_lift_base"]),
        "lift_with_10hz_pair": sum(1 for r in kml_rows if r["op_bucket"] == "lift" and r["has_10hz_pair"]),
    }
    print(f"[KML_IDX] DONE: {json.dumps(stats, ensure_ascii=False)}", flush=True)
    return stats


def _dist_stats(vals: List[Any]) -> Optional[Dict[str, Any]]:
    arr = np.array([v for v in vals if v is not None and math.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return None
    return {
        "n": int(len(arr)),
        "p10": round(float(np.percentile(arr, 10)), 3),
        "p25": round(float(np.percentile(arr, 25)), 3),
        "median": round(float(np.median(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
        "p75": round(float(np.percentile(arr, 75)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
    }


def main():
    t0 = time.time()
    workers = 28
    # Clean rebuild of tables/ so shard numbering is contiguous & zero-duplicate
    if TABLES_DIR.exists():
        shutil.rmtree(TABLES_DIR)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    CALIB_DIR.mkdir(parents=True, exist_ok=True)

    v2_base = set(BASE_V2_PATH.read_text().split()) if BASE_V2_PATH.exists() else set()
    old_kml_773k = set(OLD_KML_PATH.read_text().split()) if OLD_KML_PATH.exists() else set()
    geo_map = load_pilot_geo_map()
    lists_meta = load_lists_fresh_meta()
    print(f"[INIT] v2_base={len(v2_base)} old_kml_773k={len(old_kml_773k)} geo_pilots={len(geo_map)} lists_meta={len(lists_meta)}", flush=True)

    seen_rids: Set[str] = set()
    shard_counters = {"lift": 0, "spread": 0, "spray": 0}
    all_meta_rows: List[Dict[str, Any]] = []

    # 1. Fast zero-redecode import of v1.0 verified Parquet (185k) + 115 legacy Parquet (18.2k)
    copy_existing_parquet_source(DB_ROOT / "_v10_cache", None, seen_rids, shard_counters, all_meta_rows)
    copy_existing_parquet_source(Path("/data/zh_dji_pool/from_tos/115_legacy_parquet/115_legacy_parquet/parquet_legacy"), "115_legacy", seen_rids, shard_counters, all_meta_rows)
    copy_existing_parquet_source(Path("/data/zh_dji_pool/from_tos/115_legacy_parquet/parquet_legacy"), "115_legacy", seen_rids, shard_counters, all_meta_rows)

    # 2. Decode all remaining pulled .bin files (115_pool + 121_pool + 121_legacy + any newly finished gpu016)
    todo = discover_remaining_bins(seen_rids)
    print(f"[DECODE] remaining unique .bin files to decode: {len(todo)} (workers={workers})", flush=True)
    buf_traj: Dict[str, List[Dict[str, Any]]] = {"lift": [], "spread": [], "spray": []}
    buf_meta: Dict[str, List[Dict[str, Any]]] = {"lift": [], "spread": [], "spray": []}
    ok_new = 0
    skip_new = 0
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(decode_one_task, todo, chunksize=32):
                if res is None:
                    skip_new += 1
                    continue
                m_row, ob, traj = res
                rid = m_row["rid"]
                if rid in seen_rids:
                    continue
                seen_rids.add(rid)
                buf_traj[ob].append(traj)
                buf_meta[ob].append(m_row)
                ok_new += 1
                if len(buf_traj[ob]) >= 500:
                    flush_traj_bucket(ob, buf_traj[ob], buf_meta[ob], shard_counters, all_meta_rows)
                if (ok_new + skip_new) % 5000 == 0:
                    print(f"[DECODE] progress={ok_new+skip_new}/{len(todo)} ok={ok_new} skip={skip_new} elapsed={time.time()-t0:.1f}s", flush=True)
        for ob in ("lift", "spread", "spray"):
            flush_traj_bucket(ob, buf_traj[ob], buf_meta[ob], shard_counters, all_meta_rows)

    # 3. Enrich master flights_index with work_date, prov, city, in_v2_lift_base, in_old_773k_kml
    for r in all_meta_rows:
        rid = r["rid"]
        o = r.get("owner", "")
        r["owner_hash"] = o
        prov, city = geo_map.get(o, ("", ""))
        r["prov"] = prov
        r["city"] = city
        ts_s = (r.get("start_ts_ms") or 0) / 1000.0
        r["work_date"] = datetime.datetime.fromtimestamp(ts_s).strftime("%Y-%m-%d") if ts_s > 1e9 else ""
        r["in_v2_lift_base"] = bool(rid in v2_base)
        r["in_old_773k_kml"] = bool(rid in old_kml_773k)

    # Write master flights_index.parquet
    idx_tbl = pa.Table.from_pylist(all_meta_rows)
    pq.write_table(idx_tbl, TABLES_DIR / "flights_index.parquet", compression="zstd", compression_level=3)
    print(f"[INDEX] wrote flights_index.parquet rows={len(all_meta_rows)}", flush=True)

    # 4. Build incremental KML master index
    kml_stats = build_kml_index(v2_base, old_kml_773k, seen_rids, lists_meta, geo_map, workers=16)

    # 5. Build airframe_summary.parquet & pilots_summary.parquet
    af_agg: Dict[str, Dict[str, Any]] = {}
    p_agg: Dict[str, Dict[str, Any]] = {}
    for r in all_meta_rows:
        dt = r["drone_type"] or "UNKNOWN"
        a = af_agg.setdefault(dt, {"drone_type": dt, "flights_10hz": 0, "lift": 0, "spread": 0, "spray": 0, "new_lift_not_in_v2": 0, "total_frames_10hz": 0, "total_flight_hours": 0.0, "qc_pass_cnt": 0})
        a["flights_10hz"] += 1
        a[r["op_bucket"]] += 1
        if r["op_bucket"] == "lift" and not r["in_v2_lift_base"]:
            a["new_lift_not_in_v2"] += 1
        a["total_frames_10hz"] += int(r["n_frames"] or 0)
        a["total_flight_hours"] += float(r["duration_s"] or 0.0) / 3600.0
        if r["gps_cross_qc_pass"]:
            a["qc_pass_cnt"] += 1

        oh = r["owner_hash"] or "UNKNOWN"
        pm = p_agg.setdefault(oh, {"owner_hash": oh, "prov": r["prov"], "city": r["city"], "flights_10hz": 0, "lift": 0, "spread": 0, "spray": 0, "new_lift_not_in_v2": 0, "total_flight_hours": 0.0, "drones": set()})
        pm["flights_10hz"] += 1
        pm[r["op_bucket"]] += 1
        if r["op_bucket"] == "lift" and not r["in_v2_lift_base"]:
            pm["new_lift_not_in_v2"] += 1
        pm["total_flight_hours"] += float(r["duration_s"] or 0.0) / 3600.0
        if dt != "UNKNOWN":
            pm["drones"].add(dt)

    af_rows = []
    for a in sorted(af_agg.values(), key=lambda x: -x["flights_10hz"]):
        a["total_flight_hours"] = round(a["total_flight_hours"], 2)
        a["gps_qc_pass_rate"] = round(a["qc_pass_cnt"] / max(1, a["flights_10hz"]), 4)
        af_rows.append(a)
    pq.write_table(pa.Table.from_pylist(af_rows), TABLES_DIR / "airframe_summary.parquet", compression="zstd")

    p_rows = []
    for pm in sorted(p_agg.values(), key=lambda x: -x["flights_10hz"]):
        pm["total_flight_hours"] = round(pm["total_flight_hours"], 2)
        pm["drones"] = ",".join(sorted(pm["drones"]))
        p_rows.append(pm)
    pq.write_table(pa.Table.from_pylist(p_rows), TABLES_DIR / "pilots_summary.parquet", compression="zstd")

    # 6. Build lightweight SQLite catalog for instant CLI SQL inspection
    cat_db = DB_ROOT / "catalog.sqlite"
    if cat_db.exists():
        cat_db.unlink()
    con = sqlite3.connect(str(cat_db))
    idx_tbl.to_pandas().to_sql("flights_index", con, index=False)
    pa.Table.from_pylist(af_rows).to_pandas().to_sql("airframe_summary", con, index=False)
    pa.Table.from_pylist(p_rows).to_pandas().to_sql("pilots_summary", con, index=False)
    con.execute("CREATE INDEX idx_fl_rid ON flights_index(rid)")
    con.execute("CREATE INDEX idx_fl_op ON flights_index(op_bucket)")
    con.execute("CREATE INDEX idx_fl_drone ON flights_index(drone_type)")
    con.execute("CREATE INDEX idx_fl_owner ON flights_index(owner_hash)")
    con.execute("CREATE INDEX idx_fl_v2 ON flights_index(in_v2_lift_base)")
    con.commit()
    con.close()

    # 7. Write unified empirical calibration JSON + manifest.json
    lifts = [r for r in all_meta_rows if r["op_bucket"] == "lift"]
    calib = {
        "generated_ts": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "total_flights_10hz": len(all_meta_rows),
        "by_op_bucket": dict(Counter(r["op_bucket"] for r in all_meta_rows)),
        "by_source": dict(Counter(r["source"] for r in all_meta_rows)),
        "total_10hz_frames": int(sum(r["n_frames"] for r in all_meta_rows)),
        "total_flight_hours": round(sum(float(r["duration_s"] or 0.0) for r in all_meta_rows) / 3600.0, 2),
        "lift_vs_v2_283501": {
            "total_10hz_lift": len(lifts),
            "in_v2_base_upgraded_to_10hz": sum(1 for r in lifts if r["in_v2_lift_base"]),
            "net_new_10hz_lift_not_in_v2": sum(1 for r in lifts if not r["in_v2_lift_base"]),
        },
        "gps_cross_qc": {
            "all_pass_rate": round(sum(1 for r in all_meta_rows if r["gps_cross_qc_pass"]) / max(1, len(all_meta_rows)), 4),
            "lift_pass_rate": round(sum(1 for r in lifts if r["gps_cross_qc_pass"]) / max(1, len(lifts)), 4),
            "lift_f10_horiz_drift_ratio": _dist_stats([r["gps_drift_horiz_ratio"] for r in lifts]),
            "lift_f10_vert_drift_ratio": _dist_stats([r["gps_drift_vert_ratio"] for r in lifts]),
            "lift_f10_max_r_err_m": _dist_stats([r["gps_max_r_err_m"] for r in lifts]),
        },
        "signal_occlusion_all": {
            "rtk_fix_frac": _dist_stats([r["rtk_fix_frac"] for r in all_meta_rows]),
            "rtk_single_frac": _dist_stats([r["rtk_single_frac"] for r in all_meta_rows]),
            "rtk_loss_events_per_flight": _dist_stats([r["rtk_loss_events"] for r in all_meta_rows]),
            "rtk_max_outage_s": _dist_stats([r["rtk_max_outage_s"] for r in all_meta_rows]),
            "flights_with_rtk_loss_frac": round(sum(1 for r in all_meta_rows if (r["rtk_loss_events"] or 0) > 0) / max(1, len(all_meta_rows)), 4),
            "flights_ever_single_point_frac": round(sum(1 for r in all_meta_rows if (r["rtk_single_frac"] or 0) > 0.01) / max(1, len(all_meta_rows)), 4),
            "sat_min": _dist_stats([r["sat_min"] for r in all_meta_rows if (r["sat_min"] or -1) >= 0]),
            "sat_median": _dist_stats([r["sat_median"] for r in all_meta_rows]),
            "low_sat_frac": _dist_stats([r["low_sat_frac"] for r in all_meta_rows]),
            "dt_gap_cnt": _dist_stats([r["dt_gap_cnt"] for r in all_meta_rows]),
            "gps_jump_cnt": _dist_stats([r["gps_jump_cnt"] for r in all_meta_rows]),
        },
        "signal_occlusion_lift": {
            "rtk_fix_frac": _dist_stats([r["rtk_fix_frac"] for r in lifts]),
            "rtk_single_frac": _dist_stats([r["rtk_single_frac"] for r in lifts]),
            "rtk_loss_events_per_flight": _dist_stats([r["rtk_loss_events"] for r in lifts]),
            "rtk_max_outage_s": _dist_stats([r["rtk_max_outage_s"] for r in lifts]),
            "flights_with_rtk_loss_frac": round(sum(1 for r in lifts if (r["rtk_loss_events"] or 0) > 0) / max(1, len(lifts)), 4),
            "flights_ever_single_point_frac": round(sum(1 for r in lifts if (r["rtk_single_frac"] or 0) > 0.01) / max(1, len(lifts)), 4),
            "sat_min": _dist_stats([r["sat_min"] for r in lifts if (r["sat_min"] or -1) >= 0]),
            "sat_median": _dist_stats([r["sat_median"] for r in lifts]),
            "low_sat_frac": _dist_stats([r["low_sat_frac"] for r in lifts]),
        },
        "lift_f10_7_dwell_calibration": {
            "flights_with_laps": sum(1 for r in lifts if (r["n_load_laps"] or 0) > 0),
            "flights_with_f10_7": sum(1 for r in lifts if (r["f10_7_event_cnt"] or 0) > 0),
            "total_f10_7_matched_transitions": int(sum(r["f10_7_matched_transitions"] or 0 for r in lifts)),
            "hook_dwell_s": _dist_stats([r["hook_dwell_median_s"] for r in lifts]),
            "drop_dwell_s": _dist_stats([r["drop_dwell_median_s"] for r in lifts]),
            "loaded_kg_median": _dist_stats([r["loaded_kg_median"] for r in lifts]),
            "loaded_kg_max": _dist_stats([r["loaded_kg_max"] for r in lifts]),
            "dynamic_tension_std_kg": _dist_stats([r["dynamic_tension_std_kg"] for r in lifts]),
        },
        "kml_incremental": kml_stats,
    }
    (CALIB_DIR / "empirical_calibration_signal_dwell.json").write_text(
        json.dumps(calib, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Manifest
    dates = sorted(r["work_date"] for r in all_meta_rows if r["work_date"])
    manifest = {
        "db_name": "dji_agras_db_20261219",
        "version": "1.1.0",
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "build_elapsed_s": round(time.time() - t0, 1),
        "total_10hz_flights": len(all_meta_rows),
        "total_10hz_frames": calib["total_10hz_frames"],
        "total_flight_hours": calib["total_flight_hours"],
        "date_range": [dates[0], dates[-1]] if dates else [],
        "unique_pilots_10hz": len(p_rows),
        "unique_airframes": len(af_rows),
        "shards": shard_counters,
        "kml_incremental": kml_stats,
        "airframes_top15": af_rows[:15],
    }
    (DB_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[UNIFIED_DB] ALL DONE in {time.time()-t0:.1f}s! flights={len(all_meta_rows)} frames={calib['total_10hz_frames']:,}", flush=True)


if __name__ == "__main__":
    main()
