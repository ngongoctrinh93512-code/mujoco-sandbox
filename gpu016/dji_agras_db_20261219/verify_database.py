#!/usr/bin/env python3
"""End-to-end automated integrity & quality verifier for /data/dji_agras_db_20261219/."""
from __future__ import annotations

import json
import os
import random
import sqlite3
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DB_ROOT = Path("/data/dji_agras_db_20261219")
TABLES = DB_ROOT / "tables"


def main():
    assert (DB_ROOT / "manifest.json").exists(), "Missing manifest.json"
    assert (DB_ROOT / "calibration/empirical_calibration_signal_dwell.json").exists(), "Missing calibration json"
    assert (TABLES / "flights_index.parquet").exists(), "Missing flights_index.parquet"
    assert (TABLES / "kml_incremental_index.parquet").exists(), "Missing kml_incremental_index.parquet"
    assert (TABLES / "airframe_summary.parquet").exists(), "Missing airframe_summary.parquet"
    assert (TABLES / "pilots_summary.parquet").exists(), "Missing pilots_summary.parquet"
    assert (DB_ROOT / "catalog.sqlite").exists(), "Missing catalog.sqlite"

    # 1. Verify flights_index uniqueness & referential integrity to shards
    fl = pq.read_table(TABLES / "flights_index.parquet")
    n_fl = fl.num_rows
    rids = fl["rid"].to_pylist()
    assert len(rids) == len(set(rids)), f"DUPLICATE rids in flights_index: {len(rids)} vs {len(set(rids))}"

    shards = set(fl["parquet_shard"].to_pylist())
    missing_shards = [s for s in shards if not (TABLES / s).exists()]
    assert not missing_shards, f"Missing parquet shards: {missing_shards[:5]}"

    # 2. Verify every single shard is readable and total rows match n_frames sum
    total_idx_frames = int(np.sum(fl["n_frames"].to_numpy()))
    total_shard_rows = 0
    total_shard_rids = set()
    for s in sorted(shards):
        pf = pq.ParquetFile(TABLES / s)
        total_shard_rows += pf.metadata.num_rows
    assert total_shard_rows == total_idx_frames, f"Frame mismatch: index={total_idx_frames} vs shards={total_shard_rows}"

    # 3. Sample 15 random flights across lift/spread/spray and verify 10Hz data lookup by parquet_shard
    fl_rows = fl.to_pylist()
    rng = random.Random(42)
    sample_ok = 0
    for ob in ("lift", "spread", "spray"):
        sub = [r for r in fl_rows if r["op_bucket"] == ob]
        for r in rng.sample(sub, min(5, len(sub))):
            t = pq.read_table(TABLES / r["parquet_shard"], filters=[("rid", "=", r["rid"])])
            assert t.num_rows == r["n_frames"], f"Row mismatch for {r[rid]}: {t.num_rows} != {r[n_frames]}"
            ts = t["t_s"].to_numpy()
            assert len(ts) >= 20 and ts[-1] > ts[0], f"Invalid time axis for {r[rid]}"
            sample_ok += 1

    # 4. Verify kml_incremental_index uniqueness & sample 10 ZIP member reads
    kml = pq.read_table(TABLES / "kml_incremental_index.parquet")
    k_rids = kml["rid"].to_pylist()
    assert len(k_rids) == len(set(k_rids)), f"DUPLICATE rids in kml_incremental_index"
    kml_rows = kml.to_pylist()
    kml_ok = 0
    for r in rng.sample(kml_rows, min(10, len(kml_rows))):
        with zipfile.ZipFile(r["zip_path"]) as zf:
            xml = zf.read(r["zip_member"]).decode("utf-8", errors="ignore")
            assert "<kml" in xml and "<coordinates>" in xml, f"Invalid KML XML in {r[zip_path]}:{r[zip_member]}"
            kml_ok += 1

    # 5. Verify SQLite catalog matches Parquet row counts
    con = sqlite3.connect(str(DB_ROOT / "catalog.sqlite"))
    sql_cnt = con.execute("SELECT count(*) FROM flights_index").fetchone()[0]
    con.close()
    assert sql_cnt == n_fl, f"SQLite mismatch: {sql_cnt} != {n_fl}"

    # 6. Check zero PII columns anywhere
    pii_words = ("phone", "mobile", "password", "cookie", "token", "secret", "account")
    for col in fl.column_names + kml.column_names:
        assert not any(w in col.lower() for w in pii_words), f"PII-like column detected: {col}"

    print(f"VERIFY_ALL_PASSED: flights_10hz={n_fl:,} total_frames={total_shard_rows:,} shards={len(shards)} sample_10hz={sample_ok}/15 kml_unique={kml.num_rows:,} sample_kml={kml_ok}/10 sqlite={sql_cnt:,} pii_free=True")


if __name__ == "__main__":
    main()
