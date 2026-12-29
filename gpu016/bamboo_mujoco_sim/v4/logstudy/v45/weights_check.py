"""Time holdout diagnostic for V4.5 weights.py, run on gpu016 only. Exports aggregates, no identifiers."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
from math import ceil, sqrt
from pathlib import Path
from random import Random
from statistics import median, mean, pstdev

from weights import fit_weights, draw_weights, CAP_G

N_SIM = 31


def check_mass(weights, total, model):
    grams = [round(1000 * x) for x in weights]
    assert all(0 < g <= CAP_G[model] and g / 1000 == x for g, x in zip(grams, weights))
    assert sum(grams) == int((Decimal(str(total)) * 1000).to_integral_value(rounding=ROUND_HALF_UP))


def smoke():
    for model, cap in CAP_G.items():
        records = [dict(model=model, day=i // 5, kg=3 * (50 + i), laps=3) for i in range(25)]
        params = fit_weights(records, model)
        assert params["acct_sd_kg"] == 0.0
        assert params == json.loads(json.dumps(params, allow_nan=False))
        assert fit_weights(records + [dict(model="FC200")], model) == params

        records_acct = [
            dict(model=model, account_fe=i // 10, day=i // 2, kg=3 * (55 + (i // 10) * 5 + (i % 5)), laps=3)
            for i in range(30)
        ]
        params_acct = fit_weights(records_acct, model)
        assert params_acct["acct_sd_kg"] > 0.0
        assert params_acct["accounts"] == 3
        assert params_acct == json.loads(json.dumps(params_acct, allow_nan=False))

        for target in [0, 0.00049, 0.0005, 0.0015, 15, 75, cap / 1000, (cap + 1) / 1000, 9999.9995]:
            for seed in range(10):
                for shift in (0.0, -10.0, 10.0, -100.0, 100.0):
                    out = draw_weights(target, model, params_acct, seed, day_mean_shift=shift)
                    check_mass(out, target, model)
                    assert out == draw_weights(target, model, params_acct, seed, day_mean_shift=shift)

        other = "T100" if model == "T100S" else "T100S"
        for target, airframe, sh in [
            (-1, model, 0.0),
            (float("inf"), model, 0.0),
            (float("nan"), model, 0.0),
            (500, "FC200", 0.0),
            (500, other, 0.0),
            (500, model, float("nan")),
            (500, model, float("inf")),
        ]:
            try:
                draw_weights(target, airframe, params, 10, day_mean_shift=sh)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid inputs were accepted")


def diagnostic(path):
    import pandas as pd

    columns = (
        "model date aircraft_fe account_fe sample_bamboo_main range_m platform_laps "
        "flight_s net_payload_kg net_payload_per_lap_kg"
    ).split()
    src = pd.read_parquet(path, columns=columns)
    main = src[src.sample_bamboo_main.eq(1) & src.model.isin(CAP_G)].copy()
    main["good"] = (
        main.platform_laps.gt(0)
        & main.platform_laps.mod(1).eq(0)
        & main.net_payload_kg.gt(0)
        & main.flight_s.gt(0)
        & main.range_m.gt(10)
        & main.net_payload_per_lap_kg.between(20, 140)
    )
    for model, g in main.groupby("model"):
        g = g[g.groupby(["date", "aircraft_fe"]).good.transform("all").eq(True)].copy()
        g["day"] = g.groupby(["date", "aircraft_fe"]).ngroup()
        dates = sorted(g.date.unique())
        cutoff = dates[len(dates) * 4 // 5]
        train = g[g.date < cutoff]
        test = g[g.date >= cutoff]
        recs = (
            train.rename(columns={"net_payload_kg": "kg", "platform_laps": "laps"})[
                ["model", "account_fe", "day", "kg", "laps"]
            ].to_dict("records")
        )
        params = fit_weights(recs, model)
        # Empirical account-level shifts from training fold for hierarchical PI check
        cap = CAP_G[model] / 1000.0
        tr_ok = train[train.net_payload_per_lap_kg <= cap]
        dm = tr_ok.groupby(["account_fe", "day"], as_index=False).agg(kg=("net_payload_kg", "sum"), laps=("platform_laps", "sum"))
        dm["mk"] = dm.kg / dm.laps
        acct_meds = dm.groupby("account_fe")["mk"].median()
        k_a = len(acct_meds)
        infl = sqrt(k_a / max(k_a - 1, 1))
        acct_shifts = ((acct_meds - params["mean_kg"]) * infl).tolist()

        totals = test.groupby("day")[["net_payload_kg", "platform_laps"]].sum()
        single = test[test.platform_laps.eq(1)].net_payload_kg
        for f in (0.0, 0.5, 1.0):
            pred, obs, daily_sd, mean_errors, covered = [], [], [], [], []
            covered90, hier_cov90, widths90, terminal = [], [], [], []
            n_cap = n_total = 0
            for i, (kg, actual) in enumerate(totals.itertuples(index=False, name=None)):
                counts = []
                hier_counts = []
                hrng = Random(1654321 + i * 999)
                for j in range(N_SIM):
                    out = draw_weights(
                        kg, model, dict(params, independent_fraction=f), 1654321 + i * N_SIM + j
                    )
                    check_mass(out, kg, model)
                    counts.append(len(out))
                    terminal.append(out[-1])
                    n_cap += out.count(cap)
                    n_total += len(out)
                    if len(out) > 1:
                        daily_sd.append(pstdev(out))
                for j in range(99):
                    sh = 0.0 if j == 0 else hrng.choice(acct_shifts)
                    hout = draw_weights(
                        kg,
                        model,
                        dict(params, independent_fraction=f),
                        2654321 + i * 99 + j,
                        day_mean_shift=sh,
                    )
                    check_mass(hout, kg, model)
                    hier_counts.append(len(hout))
                counts.sort()
                hier_counts.sort()
                lo90, hi90 = mean(counts[1:3]), mean(counts[-3:-1])
                covered90.append(lo90 <= actual <= hi90)
                hlo90, hhi90 = hier_counts[4], hier_counts[-5]
                hier_cov90.append(hlo90 <= actual <= hhi90)
                widths90.append(hi90 - lo90)
                covered.append(counts[3] <= actual <= counts[-4])
                pred.append(median(counts))
                obs.append(actual)
                mean_errors.append(abs(kg / pred[-1] - kg / actual))
            fixed = [ceil(kg / 70) for kg in totals.net_payload_kg]

            def mdape(x):
                return 100 * median(abs(a / b - 1) for a, b in zip(x, obs))

            yield dict(
                model=model,
                first_test_date=str(cutoff)[:10],
                train_days=train.day.nunique(),
                fit_days=params["days"],
                fit_accounts=params["accounts"],
                fit_above_cap=params["above_cap"],
                fit_rows=len(train),
                fit_mu=params["mean_kg"],
                fit_acct_sd=params["acct_sd_kg"],
                fit_day_sd=params["day_sd_kg"],
                fit_sortie_sd=params["sortie_sd_kg"],
                block_size=params["block_size"],
                test_days=len(obs),
                test_rows=len(test),
                obs_loops=sum(obs),
                obs_over_cap_pct=100 * test.net_payload_per_lap_kg.gt(cap).mean(),
                one_loop_n=len(single),
                one_loop_mean_kg=single.mean(),
                one_loop_sd_kg=single.std(),
                one_loop_over_cap_n=single.gt(cap).sum(),
                independent_fraction=f,
                n_sim=N_SIM,
                obs_daily_mean_kg=median(totals.net_payload_kg / totals.platform_laps),
                daily_mean_mae_kg=mean(mean_errors),
                count_mdape_pct=mdape(pred),
                count_bias_pct=100 * (sum(pred) / sum(obs) - 1),
                fixed70_ceil_mdape_pct=mdape(fixed),
                p10_p90_coverage_pct=100 * mean(covered),
                p05_p95_coverage_pct=100 * mean(covered90),
                hier_p05_p95_coverage_pct=100 * mean(hier_cov90),
                p05_p95_mean_width_loops=mean(widths90),
                median_end_kg=median(terminal),
                terminal_lt_20_pct=100 * mean(x < 20 for x in terminal),
                sim_bundle_sd_daily_median_kg=median(daily_sd),
                sim_cap_hit_pct=100 * n_cap / n_total,
                simulations=len(obs) * N_SIM,
                bundles=n_total,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path)
    parser.add_argument("--out", type=Path, default=Path("weights_check.csv"))
    args = parser.parse_args()
    smoke()
    print("Smoke tests passed")
    if args.parquet:
        records = list(diagnostic(args.parquet))
        with args.out.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(records[0]))
            writer.writeheader()
            for record in records:
                writer.writerow(
                    {k: round(v, 6) if isinstance(v, float) else v for k, v in record.items()}
                )
        print(args.out.read_text())
