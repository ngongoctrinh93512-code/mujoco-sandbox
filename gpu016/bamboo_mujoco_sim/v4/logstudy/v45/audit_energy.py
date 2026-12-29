"""Diagnostic decomposition only. Observed clock is never supplied to plan()."""
from pathlib import Path
import pandas as pd

FORBIDDEN_COLS = {"margin_above_reserve_pp", "predicted_remaining_unclipped"}


def audit(folder: Path):
    folder = Path(folder)
    d = pd.read_csv(folder / "wh_pairs.csv")
    out = []
    for k in ["first", "second"]:
        y = d[k + "_Wh"]
        t = d[k + "_s"]
        p = d[k + "_est"]
        s = d[k + "_time"]
        rt = p / s
        clock = (s - t) * (rt + y / t) / 2.0
        rate = (rt - y / t) * (s + t) / 2.0
        assert (clock + rate - (p - y)).abs().max() < 1e-6
        out.append(
            dict(
                leg=k,
                n=len(y),
                pred_mdape=100.0 * (p / y - 1.0).abs().median(),
                diagnostic_true_time_mdape=100.0 * (rt * t / y - 1.0).abs().median(),
                mean_error_wh=(p - y).mean(),
                clock_wh=clock.mean(),
                rate_wh=rate.mean(),
            )
        )
    pd.DataFrame(out).to_csv(folder / "energy_split.csv", index=False)

    a = pd.read_csv(folder / "daily.csv")
    b = pd.read_csv(folder / "frames.csv")
    assert not (FORBIDDEN_COLS & set(a.columns)), "Forbidden safety-margin column in daily.csv"
    assert set(a.code) == set(b.code)
    assert a.code.is_unique and b.code.is_unique
    assert b.frames.min() > 0
    if "pred_kg" in a.columns and "target_kg" in a.columns:
        assert (a["pred_kg"] - a["target_kg"]).abs().max() <= 0.001 + 1e-9
    if "pred_s" in a.columns:
        assert (b.set_index("code")["frames"].loc[a["code"]].to_numpy() >= a["pred_s"].to_numpy() - 1e-5).all()
    print("Validated", len(a), "days", int(b.frames.sum()), "frames")


if __name__ == "__main__":
    audit(Path("."))
