"""Diagnostics, per-account coverage (all accounts), and strict 80/20 temporal forward holdout."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pathlib import Path

import pandas as pd

from check_day import run_check
from run_days import (
    BASE_DIR,
    Pool,
    calibrate,
    dump,
    evaluate,
    load_v44_lookup,
    observations,
    source,
    task,
    token,
)


def details(file):
    file = Path(file)
    d = pd.read_csv(file)
    out = []
    for model, g in d.groupby("model"):
        o = dict(
            model=model,
            n=int(len(g)),
            n_soc=int(g.obs_pp.notna().sum()),
            accounts=int(g.account.nunique()),
            soc_accounts=int(g[g.obs_pp.notna()].account.nunique()),
        )
        for k in ["laps", "sorties", "s", "pp"]:
            y = g["obs_" + k]
            ok = y.notna()
            o[k + "_coverage"] = float(100 * y[ok].between(g["lo_" + k][ok], g["hi_" + k][ok]).mean()) if ok.any() else float("nan")
            o[k + "_width"] = float((g["hi_" + k] - g["lo_" + k])[ok].mean()) if ok.any() else float("nan")
            if k in ("s", "pp") and ("shared_" + k) in g:
                o[k + "_shared_mae"] = float((g["shared_" + k][ok] - y[ok]).abs().mean()) if ok.any() else float("nan")
                o[k + "_shared_mdape"] = float(100 * (g["shared_" + k][ok] / y[ok] - 1).abs().median()) if ok.any() else float("nan")
        o["obs_45_pct"] = float(100 * g.obs_45.sum() / g.obs_sorties.sum())
        o["pred_45_pct"] = float(100 * g.pred_45.sum() / g.pred_sorties.sum())
        o["laps_per_sortie_mae"] = float((g.pred_laps / g.pred_sorties - g.obs_laps / g.obs_sorties).abs().mean())
        o["kg_per_lap_bias_pct"] = float(100 * (g.obs_laps.sum() / g.pred_laps.sum() - 1))
        o["over_budget_days"] = int((g.over_budget > 0).sum())
        out.append(o)
    tab = pd.DataFrame(out)
    tab.to_csv(file.parent / "diagnostics.csv", index=False)
    print(tab.round(2).T, flush=True)

    # Cover ALL accounts (including T100 accounts without valid SOC), fixing V4.3/V4.4 omission.
    has_v44 = all(f"v44_{k}" in d.columns for k in ("laps", "sorties", "s", "pp"))
    has_f70 = all(f"fixed70_{k}" in d.columns for k in ("laps", "sorties", "s", "pp"))
    acc_rows = []
    for (model, acct), g in d.groupby(["model", "account"], sort=True):
        soc_g = g.dropna(subset=["obs_pp"])
        row = dict(
            model=model,
            account=acct,
            code=int(len(g)),
            n_days=int(len(g)),
            n_soc=int(len(soc_g)),
            mae_laps=float((g.pred_laps - g.obs_laps).abs().mean()),
            student_mae_laps=float((g.student_laps - g.obs_laps).abs().mean()),
            mdape_laps_pct=float(100 * (g.pred_laps / g.obs_laps - 1).abs().median()),
            mae_sorties=float((g.pred_sorties - g.obs_sorties).abs().mean()),
            student_mae_sorties=float((g.student_sorties - g.obs_sorties).abs().mean()),
            mae_s=float((g.pred_s - g.obs_s).abs().mean()),
            student_mae_s=float((g.student_s - g.obs_s).abs().mean()),
            mdape_s_pct=float(100 * (g.pred_s / g.obs_s - 1).abs().median()),
            mae_pp=float((soc_g.pred_pp - soc_g.obs_pp).abs().mean()) if len(soc_g) else float("nan"),
            student_mae_pp=float((soc_g.student_pp - soc_g.obs_pp).abs().mean()) if len(soc_g) else float("nan"),
            ape_pct=float(100 * ((soc_g.pred_pp - soc_g.obs_pp).abs() / soc_g.obs_pp).median()) if len(soc_g) else float("nan"),
        )
        if has_v44:
            row["v44_mae_s"] = float((g.v44_s - g.obs_s).abs().mean())
            row["v44_mae_pp"] = float((soc_g.v44_pp - soc_g.obs_pp).abs().mean()) if len(soc_g) else float("nan")
        if has_f70:
            row["fixed70_mae_laps"] = float((g.fixed70_laps - g.obs_laps).abs().mean())
            row["fixed70_mae_pp"] = float((soc_g.fixed70_pp - soc_g.obs_pp).abs().mean()) if len(soc_g) else float("nan")
        acc_rows.append(row)
    pd.DataFrame(acc_rows).to_csv(file.parent / "accounts.csv", index=False)


def forward():
    x = source()
    v44_map = load_v44_lookup(BASE_DIR.parent / "dayplan" / "forward" / "daily.csv")
    meta = []
    work = []
    for m, g in x.groupby("model", observed=True):
        m = str(m)
        dates = sorted(g.date.unique())
        cutoff = dates[int(0.8 * len(dates))]
        train = g[g.date < cutoff]
        test = g[g.date >= cutoff]
        assert train.date.max() < test.date.min()
        print(
            m,
            cutoff,
            len(train),
            len(test),
            test.day.nunique(),
            test.site_id.isin(train.site_id).mean(),
            flush=True,
        )
        if train.soc.sum() < 20:
            print(m, "SKIP no prior electrical support", train.soc.sum(), test.soc.sum(), flush=True)
            continue
        p = calibrate(train, m)
        for i, d in test.groupby("day"):
            code = token(i)
            c = task(d, code)
            meta.append(
                dict(
                    code=code,
                    model=m,
                    account=token("A" + str(d.account_fe.iloc[0])),
                    target_kg=c["target_kg"],
                    site_count=len(c["routes"]),
                    **observations(d),
                )
            )
            work.append((c, p, v44_map[code]) if code in v44_map else (c, p))
    if v44_map and not all(len(w) == 3 for w in work):
        work = [(w[0], w[1]) for w in work]
    out = Path("forward")
    out.mkdir(exist_ok=True)
    with Pool(16) as pool:
        dump(out / "daily.csv", [dict(md, **res[0]) for md, res in zip(meta, pool.imap(evaluate, work, chunksize=5))])
    details(out / "daily.csv")
    run_check(out / "daily.csv", bootstrap=5000, seed=443)


if __name__ == "__main__":
    details(Path("daily.csv"))
    forward()
