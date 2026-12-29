#!/usr/bin/env python3
"""Independent verification script for Zhushan bamboo-slinging energy predictions.

Standard-library only. Validates schema, rejects duplicates, missing values,
non-finite numbers, invalid splits, and cross-split inconsistencies, then
reports per-(model, split) energy/time metrics, baseline comparisons, cluster
bootstrap CIs (site & account), small-account breakdowns, and leakage diagnostics.

Expected required CSV columns (extra columns are allowed):
    code, model, split, account, site, laps, obs_s, obs_pp,
    student_pp, student_s, pred_pp, pred_s
where split is one of: account, site, forward.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REQUIRED_COLS = (
    "code",
    "model",
    "split",
    "account",
    "site",
    "laps",
    "obs_s",
    "obs_pp",
    "student_pp",
    "student_s",
    "pred_pp",
    "pred_s",
)
STR_COLS = ("code", "model", "split", "account", "site")
NUM_COLS = ("laps", "obs_s", "obs_pp", "student_pp", "student_s", "pred_pp", "pred_s")
VALID_SPLITS = ("account", "site", "forward")
MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "inf", "+inf", "-inf"}


class ValidationError(ValueError):
    """Raised when the prediction CSV fails integrity validation."""


def quantile_linear(vals: list[float], q: float) -> float:
    """Linear-interpolated quantile matching NumPy/pandas default method."""
    if not vals:
        return math.nan
    s = sorted(vals)
    n = len(s)
    if n == 1:
        return s[0]
    pos = (n - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def median_exact(vals: list[float]) -> float:
    return quantile_linear(vals, 0.5)


def pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-18 or vy <= 1e-18:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / math.sqrt(vx * vy)


def cluster_bootstrap_ci(
    rows: list[dict[str, Any]],
    deltas: list[float],
    group_key: str,
    n_boot: int,
    seed: int,
) -> tuple[float | None, float | None, int]:
    """Cluster-resampled 95% percentile CI for mean delta_mae (ratio estimator)."""
    clusters: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for r, d in zip(rows, deltas):
        g = r[group_key]
        clusters[g][0] += d
        clusters[g][1] += 1.0
    clist = [(v[0], v[1]) for v in clusters.values()]
    k = len(clist)
    if k < 2:
        return None, None, k
    rng = random.Random(seed)
    randrange = rng.randrange
    stats: list[float] = []
    for _ in range(n_boot):
        s_num = 0.0
        s_den = 0.0
        for _ in range(k):
            num, den = clist[randrange(k)]
            s_num += num
            s_den += den
        stats.append(s_num / s_den)
    return quantile_linear(stats, 0.025), quantile_linear(stats, 0.975), k


def load_and_validate(csv_path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Read CSV and strictly reject missing, malformed, non-finite, or duplicate rows."""
    if not csv_path.is_file():
        raise ValidationError(f"File not found: {csv_path}")

    errors: list[str] = []
    warnings: list[str] = []
    records: list[dict[str, Any]] = []
    seen_split_code: dict[tuple[str, str], int] = {}
    code_ref: dict[str, tuple[int, dict[str, Any]]] = {}

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            raise ValidationError("CSV file is empty (missing header).")

        clean_header = [h.strip() for h in header]
        if len(clean_header) != len(set(clean_header)):
            dups = [k for k, v in Counter(clean_header).items() if v > 1]
            raise ValidationError(f"Duplicate columns in header: {dups}")

        missing_cols = [c for c in REQUIRED_COLS if c not in clean_header]
        if missing_cols:
            raise ValidationError(f"Missing required columns: {missing_cols}")

        col_idx = {c: clean_header.index(c) for c in REQUIRED_COLS}
        expected_len = len(clean_header)

        for line_no, raw in enumerate(reader, start=2):
            if not raw or all(cell.strip() == "" for cell in raw):
                errors.append(f"line {line_no}: empty row")
                continue
            if len(raw) != expected_len:
                errors.append(
                    f"line {line_no}: column count {len(raw)} != header {expected_len}"
                )
                continue

            rec: dict[str, Any] = {}
            row_ok = True

            for col in STR_COLS:
                val = raw[col_idx[col]].strip()
                if val == "" or val.lower() in MISSING_TOKENS:
                    errors.append(f"line {line_no}: missing/invalid string in '{col}' ({val!r})")
                    row_ok = False
                rec[col] = val

            if row_ok and rec["split"] not in VALID_SPLITS:
                errors.append(
                    f"line {line_no}: invalid split {rec['split']!r}; expected one of {VALID_SPLITS}"
                )
                row_ok = False

            for col in NUM_COLS:
                sval = raw[col_idx[col]].strip()
                if sval == "" or sval.lower() in MISSING_TOKENS:
                    errors.append(f"line {line_no}: missing/non-finite value in '{col}' ({sval!r})")
                    row_ok = False
                    continue
                try:
                    num = float(sval)
                except ValueError:
                    errors.append(f"line {line_no}: non-numeric value in '{col}' ({sval!r})")
                    row_ok = False
                    continue
                if not math.isfinite(num):
                    errors.append(f"line {line_no}: non-finite value in '{col}' ({sval!r})")
                    row_ok = False
                    continue
                rec[col] = num

            if not row_ok:
                continue

            # Domain checks on observations and trips
            if rec["laps"] <= 0 or abs(rec["laps"] - round(rec["laps"])) > 1e-9:
                errors.append(f"line {line_no} ({rec['code']}): laps must be a positive integer, got {rec['laps']}")
                continue
            rec["laps"] = int(round(rec["laps"]))

            for pos_col in ("obs_s", "obs_pp", "student_s", "student_pp"):
                if rec[pos_col] <= 0:
                    errors.append(
                        f"line {line_no} ({rec['code']}): '{pos_col}' must be > 0, got {rec[pos_col]}"
                    )
                    row_ok = False
            if not row_ok:
                continue

            if rec["pred_s"] <= 0:
                warnings.append(
                    f"line {line_no} ({rec['code']}/{rec['split']}): non-positive pred_s={rec['pred_s']}"
                )
            if rec["pred_pp"] < 0:
                warnings.append(
                    f"line {line_no} ({rec['code']}/{rec['split']}): negative pred_pp={rec['pred_pp']}"
                )

            # Duplicate (split, code) check
            key = (rec["split"], rec["code"])
            if key in seen_split_code:
                errors.append(
                    f"line {line_no}: duplicate (split, code)={key} (first seen at line {seen_split_code[key]})"
                )
                continue
            seen_split_code[key] = line_no

            # Cross-split consistency check for the same flight code
            code = rec["code"]
            if code in code_ref:
                first_line, ref = code_ref[code]
                for c in ("model", "account", "site", "laps"):
                    if rec[c] != ref[c]:
                        errors.append(
                            f"line {line_no}: code {code!r} conflicts on '{c}' across splits "
                            f"({rec[c]!r} vs line {first_line} {ref[c]!r})"
                        )
                for c in ("obs_s", "obs_pp", "student_s", "student_pp"):
                    if abs(rec[c] - ref[c]) > 1e-6 * max(1.0, abs(ref[c])):
                        errors.append(
                            f"line {line_no}: code {code!r} conflicts on '{c}' across splits "
                            f"({rec[c]} vs line {first_line} {ref[c]})"
                        )
            else:
                code_ref[code] = (line_no, rec)

            records.append(rec)

    if errors:
        preview = "\n  ".join(errors[:25])
        extra = f"\n  ... and {len(errors) - 25} more errors" if len(errors) > 25 else ""
        raise ValidationError(f"Validation failed with {len(errors)} error(s):\n  {preview}{extra}")

    if not records:
        raise ValidationError("CSV contains zero valid data rows.")

    return records, warnings


def group_equal_mae(rows: list[dict[str, Any]], group_key: str, pred_col: str) -> float:
    by_g: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_g[r[group_key]].append(abs(r[pred_col] - r["obs_pp"]))
    return sum(sum(v) / len(v) for v in by_g.values()) / len(by_g)


def evaluate_slice(
    model: str,
    split: str,
    rows: list[dict[str, Any]],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    n = len(rows)
    acct_counts = Counter(r["account"] for r in rows)
    site_counts = Counter(r["site"] for r in rows)
    n_accounts = len(acct_counts)
    n_sites = len(site_counts)
    max_acct_share = 100.0 * max(acct_counts.values()) / n
    max_site_share = 100.0 * max(site_counts.values()) / n

    obs_pp = [r["obs_pp"] for r in rows]
    obs_s = [r["obs_s"] for r in rows]
    st_pp = [r["student_pp"] for r in rows]
    st_s = [r["student_s"] for r in rows]
    pr_pp = [r["pred_pp"] for r in rows]
    pr_s = [r["pred_s"] for r in rows]

    pr_err = [p - o for p, o in zip(pr_pp, obs_pp)]
    st_err = [p - o for p, o in zip(st_pp, obs_pp)]
    pr_t_err = [p - o for p, o in zip(pr_s, obs_s)]
    st_t_err = [p - o for p, o in zip(st_s, obs_s)]

    pr_ape = [100.0 * abs(e) / o for e, o in zip(pr_err, obs_pp)]
    st_ape = [100.0 * abs(e) / o for e, o in zip(st_err, obs_pp)]
    pr_t_ape = [100.0 * abs(e) / o for e, o in zip(pr_t_err, obs_s)]
    st_t_ape = [100.0 * abs(e) / o for e, o in zip(st_t_err, obs_s)]

    deltas = [abs(pe) - abs(se) for pe, se in zip(pr_err, st_err)]
    wins = sum(1 for d in deltas if d < -1e-12)
    ties = sum(1 for d in deltas if abs(d) <= 1e-12)
    losses = n - wins - ties

    pr_mae = sum(abs(e) for e in pr_err) / n
    st_mae = sum(abs(e) for e in st_err) / n
    delta_mae = pr_mae - st_mae
    mae_improve_pct = 100.0 * (st_mae - pr_mae) / st_mae if st_mae > 0 else math.nan

    pr_mdape = median_exact(pr_ape)
    st_mdape = median_exact(st_ape)
    pr_p90_ape = quantile_linear(pr_ape, 0.9)
    st_p90_ape = quantile_linear(st_ape, 0.9)

    sum_obs_pp = sum(obs_pp)
    pr_bias_pp = sum(pr_err) / n
    st_bias_pp = sum(st_err) / n
    pr_sum_bias_pct = 100.0 * sum(pr_err) / sum_obs_pp
    st_sum_bias_pct = 100.0 * sum(st_err) / sum_obs_pp

    pr_t_mae = sum(abs(e) for e in pr_t_err) / n
    st_t_mae = sum(abs(e) for e in st_t_err) / n
    pr_t_mdape = median_exact(pr_t_ape)
    st_t_mdape = median_exact(st_t_ape)

    over10_pr = 100.0 * sum(1 for e in pr_err if abs(e) > 10.0) / n
    over10_st = 100.0 * sum(1 for e in st_err if abs(e) > 10.0) / n

    # Deterministic per-slice seed offset so results don't depend on dict order
    slice_seed = seed + sum((i + 1) * ord(ch) for i, ch in enumerate(f"{model}:{split}"))
    site_ci_lo, site_ci_hi, _ = cluster_bootstrap_ci(rows, deltas, "site", n_boot, slice_seed)
    acct_ci_lo, acct_ci_hi, _ = cluster_bootstrap_ci(rows, deltas, "account", n_boot, slice_seed + 17)

    site_eq_pr_mae = group_equal_mae(rows, "site", "pred_pp")
    site_eq_st_mae = group_equal_mae(rows, "site", "student_pp")
    acct_eq_pr_mae = group_equal_mae(rows, "account", "pred_pp")
    acct_eq_st_mae = group_equal_mae(rows, "account", "student_pp")

    # Leakage heuristics
    exact_obs_s_hits = sum(1 for p, o in zip(pr_s, obs_s) if abs(p - o) < 1e-6)
    exact_obs_pp_hits = sum(1 for p, o in zip(pr_pp, obs_pp) if abs(p - o) < 1e-6)
    corr_err_time = pearson_corr(pr_err, pr_t_err)
    # Check if energy MdAPE is suspiciously much smaller than time MdAPE
    time_energy_gap = pr_t_mdape - pr_mdape

    # Proposed engineering gates from 验收说明.md §4
    gate_mae_10pct = (mae_improve_pct >= 10.0) if math.isfinite(mae_improve_pct) else False
    gate_site_ci = (site_ci_hi is not None) and (site_ci_hi < 0.0)
    gate_mdape_12 = pr_mdape <= 12.0
    gate_sumbias_5 = abs(pr_sum_bias_pct) <= 5.0
    gate_time_10 = pr_t_mdape <= 10.0
    gates_all = gate_mae_10pct and gate_site_ci and gate_mdape_12 and gate_sumbias_5 and gate_time_10

    return {
        "model": model,
        "split": split,
        "n": n,
        "accounts": n_accounts,
        "sites": n_sites,
        "max_account_share_pct": max_acct_share,
        "max_site_share_pct": max_site_share,
        "pred_mae_pp": pr_mae,
        "pred_bias_pp": pr_bias_pp,
        "pred_mdape_pct": pr_mdape,
        "pred_p90_ape_pct": pr_p90_ape,
        "pred_sum_bias_pct": pr_sum_bias_pct,
        "pred_over10pp_pct": over10_pr,
        "pred_time_mae_s": pr_t_mae,
        "pred_time_mdape_pct": pr_t_mdape,
        "student_mae_pp": st_mae,
        "student_bias_pp": st_bias_pp,
        "student_mdape_pct": st_mdape,
        "student_p90_ape_pct": st_p90_ape,
        "student_sum_bias_pct": st_sum_bias_pct,
        "student_over10pp_pct": over10_st,
        "student_time_mae_s": st_t_mae,
        "student_time_mdape_pct": st_t_mdape,
        "delta_mae_pp": delta_mae,
        "mae_improve_pct": mae_improve_pct,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_rate_pct": 100.0 * wins / n,
        "site_ci_lo": site_ci_lo,
        "site_ci_hi": site_ci_hi,
        "acct_ci_lo": acct_ci_lo,
        "acct_ci_hi": acct_ci_hi,
        "site_eq_pred_mae_pp": site_eq_pr_mae,
        "site_eq_student_mae_pp": site_eq_st_mae,
        "acct_eq_pred_mae_pp": acct_eq_pr_mae,
        "acct_eq_student_mae_pp": acct_eq_st_mae,
        "exact_obs_s_hits": exact_obs_s_hits,
        "exact_obs_pp_hits": exact_obs_pp_hits,
        "corr_energy_time_err": corr_err_time,
        "time_minus_energy_mdape": time_energy_gap,
        "gates": {
            "mae_improve_ge_10pct": gate_mae_10pct,
            "site_ci_upper_lt_0": gate_site_ci,
            "mdape_le_12pct": gate_mdape_12,
            "abs_sum_bias_le_5pct": gate_sumbias_5,
            "time_mdape_le_10pct": gate_time_10,
            "all_pass": gates_all,
        },
    }


def run_leakage_and_structure_audit(
    records: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> list[str]:
    """Produce structural and potential data-leakage audit alerts."""
    alerts: list[str] = []

    # 1. Cross-hierarchy check: sites shared across >1 account
    site_to_accts: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in records:
        site_to_accts[(r["model"], r["site"])].add(r["account"])
    shared_sites = [(m, s, sorted(a)) for (m, s), a in site_to_accts.items() if len(a) > 1]
    if shared_sites:
        alerts.append(
            f"[LEAK-RISK] {len(shared_sites)} site(s) appear under multiple accounts "
            f"(account split may leak site terrain/route); examples: {shared_sites[:3]}"
        )

    # 2. Cross-split coverage check per model
    by_ms: dict[tuple[str, str], set[str]] = defaultdict(set)
    models = sorted({r["model"] for r in records})
    for r in records:
        by_ms[(r["model"], r["split"])].add(r["code"])
    for m in models:
        present = [sp for sp in VALID_SPLITS if by_ms[(m, sp)]]
        missing = [sp for sp in VALID_SPLITS if not by_ms[(m, sp)]]
        if missing:
            alerts.append(f"[COVERAGE] model={m}: missing split(s) {missing} (present: {present})")
        c_acc = by_ms[(m, "account")]
        c_site = by_ms[(m, "site")]
        c_fwd = by_ms[(m, "forward")]
        if c_acc and c_site and c_acc != c_site:
            only_acc = len(c_acc - c_site)
            only_site = len(c_site - c_acc)
            alerts.append(
                f"[COVERAGE] model={m}: account vs site code sets differ "
                f"(only_in_account={only_acc}, only_in_site={only_site})"
            )
        if c_fwd and c_acc and not c_fwd.issubset(c_acc):
            alerts.append(
                f"[COVERAGE] model={m}: forward split contains {len(c_fwd - c_acc)} code(s) not in account split"
            )

    # 3. Slice-level red flags (small clusters, concentration, suspicious time/energy pattern)
    for res in results:
        if res["model"] == "ALL":
            continue
        tag = f"{res['model']}/{res['split']}"
        if res["accounts"] < 10:
            alerts.append(
                f"[SMALL-GROUP] {tag}: only {res['accounts']} account(s) "
                f"(max account share {res['max_account_share_pct']:.1f}%); report per-account table"
            )
        if res["sites"] < 10:
            alerts.append(
                f"[SMALL-GROUP] {tag}: only {res['sites']} site(s) "
                f"(max site share {res['max_site_share_pct']:.1f}%); site bootstrap CI unreliable"
            )
        elif res["max_site_share_pct"] > 25.0:
            alerts.append(
                f"[CONCENTRATION] {tag}: single site holds {res['max_site_share_pct']:.1f}% of flights "
                f"(flight MAE={res['pred_mae_pp']:.2f} vs site-equal MAE={res['site_eq_pred_mae_pp']:.2f})"
            )
        if res["exact_obs_s_hits"] > max(2, int(0.01 * res["n"])):
            alerts.append(
                f"[LEAK-ALERT] {tag}: pred_s equals obs_s on {res['exact_obs_s_hits']}/{res['n']} rows "
                f"(possible actual flight_s leakage!)"
            )
        if res["exact_obs_pp_hits"] > max(2, int(0.01 * res["n"])):
            alerts.append(
                f"[LEAK-ALERT] {tag}: pred_pp equals obs_pp on {res['exact_obs_pp_hits']}/{res['n']} rows "
                f"(possible target leakage!)"
            )
        if res["time_minus_energy_mdape"] > 6.0 and res["pred_mdape_pct"] < 8.0:
            alerts.append(
                f"[LEAK-SUSPECT] {tag}: pred energy MdAPE ({res['pred_mdape_pct']:.2f}%) is much lower than "
                f"pred time MdAPE ({res['pred_time_mdape_pct']:.2f}%); audit whether obs_s or post-flight load leaked"
            )

    return alerts


def fmt_ci(lo: float | None, hi: float | None) -> str:
    if lo is None or hi is None:
        return "NA (<2 grp)"
    return f"[{lo:+.2f}, {hi:+.2f}]"


def print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))
    sep = "  "
    print(sep.join(h.rjust(widths[i]) if i >= 2 else h.ljust(widths[i]) for i, h in enumerate(headers)))
    print(sep.join("-" * w for w in widths))
    for r in rows:
        print(sep.join(cell.rjust(widths[i]) if i >= 2 else cell.ljust(widths[i]) for i, cell in enumerate(r)))


def render_report(
    csv_path: Path,
    records: list[dict[str, Any]],
    results: list[dict[str, Any]],
    warnings: list[str],
    alerts: list[str],
    small_acct_tables: dict[tuple[str, str], list[dict[str, Any]]],
) -> None:
    print(f"=== Independent Energy Acceptance Check: {csv_path} ===")
    print(f"Validated rows: {len(records)} | Unique codes: {len({r['code'] for r in records})}")
    if warnings:
        print(f"\n[Input Warnings ({len(warnings)})]")
        for w in warnings[:10]:
            print(f"  - {w}")
        if len(warnings) > 10:
            print(f"  ... and {len(warnings) - 10} more")

    print("\n[1. Per-(Model, Split) Energy & Time Performance vs Student Baseline]")
    headers = [
        "Model",
        "Split",
        "N",
        "Acct",
        "Site",
        "PredMAE",
        "BaseMAE",
        "dMAE",
        "Impr%",
        "Site95%CI",
        "PredMdAPE",
        "BaseMdAPE",
        "SumBias%",
        "BaseBias%",
        "TimeMdAPE",
        "BaseTMdAPE",
        "Win%",
        "Gate",
    ]
    trows: list[list[str]] = []
    for r in results:
        trows.append(
            [
                r["model"],
                r["split"],
                str(r["n"]),
                str(r["accounts"]),
                str(r["sites"]),
                f"{r['pred_mae_pp']:.2f}",
                f"{r['student_mae_pp']:.2f}",
                f"{r['delta_mae_pp']:+.2f}",
                f"{r['mae_improve_pct']:+.1f}%",
                fmt_ci(r["site_ci_lo"], r["site_ci_hi"]),
                f"{r['pred_mdape_pct']:.2f}%",
                f"{r['student_mdape_pct']:.2f}%",
                f"{r['pred_sum_bias_pct']:+.2f}%",
                f"{r['student_sum_bias_pct']:+.2f}%",
                f"{r['pred_time_mdape_pct']:.2f}%",
                f"{r['student_time_mdape_pct']:.2f}%",
                f"{r['win_rate_pct']:.1f}%",
                "PASS" if r["gates"]["all_pass"] else "FAIL",
            ]
        )
    print_table(headers, trows)

    print("\n[2. Tail, Group-Equal-Weighted MAE, and Account Cluster CI]")
    h2 = [
        "Model",
        "Split",
        "P90APE%",
        "Over10pp%",
        "TimeMAE(s)",
        "SiteEqPred",
        "SiteEqBase",
        "AcctEqPred",
        "Acct95%CI",
        "MaxAcct%",
        "MaxSite%",
        "r(e_E,e_t)",
    ]
    r2: list[list[str]] = []
    for r in results:
        corr_str = "NA" if r["corr_energy_time_err"] is None else f"{r['corr_energy_time_err']:+.2f}"
        r2.append(
            [
                r["model"],
                r["split"],
                f"{r['pred_p90_ape_pct']:.2f}%",
                f"{r['pred_over10pp_pct']:.1f}%",
                f"{r['pred_time_mae_s']:.1f}",
                f"{r['site_eq_pred_mae_pp']:.2f}",
                f"{r['site_eq_student_mae_pp']:.2f}",
                f"{r['acct_eq_pred_mae_pp']:.2f}",
                fmt_ci(r["acct_ci_lo"], r["acct_ci_hi"]),
                f"{r['max_account_share_pct']:.1f}%",
                f"{r['max_site_share_pct']:.1f}%",
                corr_str,
            ]
        )
    print_table(h2, r2)

    if small_acct_tables:
        print("\n[3. Per-Account Breakdown (Models with <= 10 Accounts)]")
        ha = [
            "Model/Split",
            "Account",
            "N",
            "Sites",
            "PredMAE",
            "BaseMAE",
            "dMAE",
            "PredMdAPE",
            "SumBias%",
            "TimeMdAPE",
        ]
        for (model, split), arows in small_acct_tables.items():
            table_rows = [
                [
                    f"{model}/{split}",
                    ar["account"],
                    str(ar["n"]),
                    str(ar["sites"]),
                    f"{ar['pred_mae_pp']:.2f}",
                    f"{ar['student_mae_pp']:.2f}",
                    f"{ar['delta_mae_pp']:+.2f}",
                    f"{ar['pred_mdape_pct']:.2f}%",
                    f"{ar['pred_sum_bias_pct']:+.2f}%",
                    f"{ar['pred_time_mdape_pct']:.2f}%",
                ]
                for ar in arows
            ]
            print_table(ha, table_rows)
            print()

    print("[4. Leakage & Structure Audit]")
    if not alerts:
        print("  No structural or leakage red flags triggered on this CSV.")
    else:
        for a in alerts:
            print(f"  - {a}")


def write_summary_csv(path: Path, results: list[dict[str, Any]]) -> None:
    flat_fields = [
        "model",
        "split",
        "n",
        "accounts",
        "sites",
        "max_account_share_pct",
        "max_site_share_pct",
        "pred_mae_pp",
        "pred_bias_pp",
        "pred_mdape_pct",
        "pred_p90_ape_pct",
        "pred_sum_bias_pct",
        "pred_over10pp_pct",
        "pred_time_mae_s",
        "pred_time_mdape_pct",
        "student_mae_pp",
        "student_bias_pp",
        "student_mdape_pct",
        "student_p90_ape_pct",
        "student_sum_bias_pct",
        "student_over10pp_pct",
        "student_time_mae_s",
        "student_time_mdape_pct",
        "delta_mae_pp",
        "mae_improve_pct",
        "wins",
        "ties",
        "losses",
        "win_rate_pct",
        "site_ci_lo",
        "site_ci_hi",
        "acct_ci_lo",
        "acct_ci_hi",
        "site_eq_pred_mae_pp",
        "site_eq_student_mae_pp",
        "acct_eq_pred_mae_pp",
        "acct_eq_student_mae_pp",
        "gate_all_pass",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=flat_fields)
        w.writeheader()
        for r in results:
            row = {k: r.get(k) for k in flat_fields if k != "gate_all_pass"}
            row["gate_all_pass"] = r["gates"]["all_pass"]
            w.writerow(
                {
                    k: ("" if v is None else f"{v:.6f}" if isinstance(v, float) else v)
                    for k, v in row.items()
                }
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Independent stdlib acceptance checker for Zhushan energy prediction CSVs."
    )
    parser.add_argument("csv_path", type=Path, help="Path to prediction CSV.")
    parser.add_argument(
        "--n-boot",
        type=int,
        default=5000,
        help="Cluster bootstrap iterations (default: 5000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=421,
        help="PRNG seed for deterministic cluster bootstrap (default: 421).",
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        default=None,
        help="Optional path to write summary CSV.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full JSON report.",
    )
    parser.add_argument(
        "--strict-gates",
        action="store_true",
        help="Exit with code 2 if any (model, split) fails proposed engineering gates.",
    )
    args = parser.parse_args(argv)

    if args.n_boot < 100:
        print("Error: --n-boot must be >= 100.", file=sys.stderr)
        return 1

    try:
        records, warnings = load_and_validate(args.csv_path)
    except ValidationError as exc:
        print(f"REJECTED: {exc}", file=sys.stderr)
        return 1

    models = sorted({r["model"] for r in records})
    by_ms: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_s: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_ms[(r["model"], r["split"])].append(r)
        by_s[r["split"]].append(r)

    results: list[dict[str, Any]] = []
    small_acct_tables: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for m in models:
        for sp in VALID_SPLITS:
            rows = by_ms.get((m, sp), [])
            if not rows:
                continue
            res = evaluate_slice(m, sp, rows, args.n_boot, args.seed)
            results.append(res)

            if res["accounts"] <= 10:
                by_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for r in rows:
                    by_a[r["account"]].append(r)
                arows = []
                for acct in sorted(by_a):
                    sub = by_a[acct]
                    n = len(sub)
                    pe = [r["pred_pp"] - r["obs_pp"] for r in sub]
                    se = [r["student_pp"] - r["obs_pp"] for r in sub]
                    p_mae = sum(abs(x) for x in pe) / n
                    s_mae = sum(abs(x) for x in se) / n
                    arows.append(
                        {
                            "account": acct,
                            "n": n,
                            "sites": len({r["site"] for r in sub}),
                            "pred_mae_pp": p_mae,
                            "student_mae_pp": s_mae,
                            "delta_mae_pp": p_mae - s_mae,
                            "pred_mdape_pct": median_exact(
                                [100.0 * abs(e) / r["obs_pp"] for e, r in zip(pe, sub)]
                            ),
                            "pred_sum_bias_pct": 100.0 * sum(pe) / sum(r["obs_pp"] for r in sub),
                            "pred_time_mdape_pct": median_exact(
                                [100.0 * abs(r["pred_s"] - r["obs_s"]) / r["obs_s"] for r in sub]
                            ),
                        }
                    )
                small_acct_tables[(m, sp)] = arows

    # Add pooled ALL row per split when >1 model is present (for reference only)
    if len(models) > 1:
        for sp in VALID_SPLITS:
            rows = by_s.get(sp, [])
            if rows:
                results.append(evaluate_slice("ALL", sp, rows, args.n_boot, args.seed))

    alerts = run_leakage_and_structure_audit(records, results)
    render_report(args.csv_path, records, results, warnings, alerts, small_acct_tables)

    if args.csv_out is not None:
        write_summary_csv(args.csv_out, results)
    if args.json_out is not None:
        payload = {
            "csv_path": str(args.csv_path),
            "validated_rows": len(records),
            "warnings": warnings,
            "alerts": alerts,
            "results": results,
            "small_account_breakdowns": {
                f"{m}:{sp}": arows for (m, sp), arows in small_acct_tables.items()
            },
        }
        args.json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.strict_gates:
        model_results = [r for r in results if r["model"] != "ALL"]
        if not all(r["gates"]["all_pass"] for r in model_results):
            return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
