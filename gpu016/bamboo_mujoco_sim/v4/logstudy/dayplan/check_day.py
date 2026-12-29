"""Independent daily validation. Python 3.9+, standard library only."""
import argparse
import csv
from collections import defaultdict
from itertools import chain
from math import floor, isfinite
from pathlib import Path
import random

NAMES = {"laps": "往返趟数", "sorties": "架次", "s": "累计作业记录时长（秒）", "pp": "电量降幅合计（百分点）"}
METHODS = {"pred": "模拟", "student": "学生基准"}
SUBSETS = {"all": "全部机日", "single_site": "单场机日"}
GROUPS = ["code", "model", "account"]
NUMERIC = ["site_count", "target_kg", "pred_kg"] + [
    f"{who}_{what}" for what in NAMES for who in ("obs", *METHODS)
]
METRICS = ("mae", "mdape_pct", "p90ape_pct", "sum_bias_pct")
EMPTY = {"", "none", "nan", "na", "n/a", "null", "inf", "+inf", "-inf"}
MASS_TOLERANCE = 0.001


def load(path):
    """Reject invalid rows before scoring. All methods share one denominator."""
    data, seen = [], set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        fields = reader.fieldnames or []
        if not fields or len(set(fields)) != len(fields) or any(not h.strip() for h in fields):
            raise ValueError("表头为空或有重名列")
        missing = set(GROUPS + NUMERIC) - set(fields)
        if missing:
            raise ValueError("缺列 " + ", ".join(sorted(missing)))
        for row in reader:
            line = f"第 {reader.line_num} 行"
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"{line} 列数不一致")
            r = {k: row[k].strip() for k in GROUPS}
            if any(v.lower() in EMPTY for v in r.values()) or r["model"] not in ("T100", "T100S"):
                raise ValueError(f"{line} 无效机型、账号或机日编码")
            if r["code"] in seen:
                raise ValueError(f"{line} 重复机日编码")
            seen.add(r["code"])
            for k in NUMERIC:
                value = row[k].strip()
                if not value and k == "obs_pp":
                    r[k] = None
                    continue
                try:
                    v = float(value)
                except ValueError:
                    raise ValueError(f"{line} {k} 缺失或非数值") from None
                if not isfinite(v) or v <= 0:
                    raise ValueError(f"{line} {k} 必须为有限正值")
                if k in ("site_count", "obs_laps", "obs_sorties") and not v.is_integer():
                    raise ValueError(f"{line} {k} 必须为整数")
                r[k] = v
            if abs(r["pred_kg"] - r["target_kg"]) > MASS_TOLERANCE + 1e-9:
                raise ValueError(f"{line} 逐趟载重合计与计划运量相差超过 1 克")
            if r["obs_pp"] is not None and r["obs_pp"] > 100 * r["obs_sorties"] + 1e-8:
                raise ValueError(f"{line} 实测电量降幅超出架次上限")
            if r["site_count"] > r["obs_sorties"]:
                raise ValueError(f"{line} 场地数超过实测架次")
            if any(r[k + "_sorties"] > r[k + "_laps"] + 1e-8 for k in ("obs", *METHODS)):
                raise ValueError(f"{line} 有装运架次超过往返趟数")
            data.append(r)
    if not data:
        raise ValueError("无机日数据")
    return sorted(data, key=lambda r: r["code"])


def quantile(ordered, q):
    index = (len(ordered) - 1) * q
    i = floor(index)
    return ordered[i] + (index - i) * (ordered[min(i + 1, len(ordered) - 1)] - ordered[i])


def interval(values):
    if not values:
        return None, None
    arr = sorted(values)
    return quantile(arr, .025), quantile(arr, .975)


def stats(clusters):
    """Each cluster summary contains count, absolute error, signed error, observed total, APEs."""
    n, ae, err, total, apes = zip(*clusters)
    ordered = sorted(chain.from_iterable(apes))
    return (sum(ae) / sum(n), quantile(ordered, .5), quantile(ordered, .9), 100 * sum(err) / sum(total))


def cluster(rows, method, target):
    obs = [r["obs_" + target] for r in rows]
    delta = [r[method + "_" + target] - y for r, y in zip(rows, obs)]
    return (len(rows), sum(map(abs, delta)), sum(delta), sum(obs),
            sorted(100 * abs(d) / y for d, y in zip(delta, obs)))


def evaluate(model, subset, population, target, reps, seed):
    valid = [r for r in population if r["obs_" + target] is not None]
    grouped = defaultdict(list)
    for r in valid:
        grouped[r["account"]].append(r)
    n = len(valid)
    k = len(grouped)
    confidence = "no_data" if not k else "single_cluster" if k == 1 else "few_clusters" if k < 10 else "ok"
    common = dict(model=model, subset=subset, target=target, eligible=len(population), n=n,
                  missing=len(population) - n, accounts=k, ci_status=confidence,
                  max_account_share_pct=100 * max(map(len, grouped.values())) / n if n else None)
    groups = [[cluster(grouped[a], method, target) for a in sorted(grouped)] for method in METHODS]
    estimates = [stats(g) if n else (None,) * len(METRICS) for g in groups]
    boot = [[], []]
    if k >= 2:
        # Resample entire accounts, identically for both methods. No per-day resampling.
        rng = random.Random(seed)
        for _ in range(reps):
            picks = rng.choices(range(k), k=k)
            for j, g in enumerate(groups):
                boot[j].append(stats([g[i] for i in picks]))
    delta = estimates[0][0] - estimates[1][0] if n else None
    improvement = -100 * delta / estimates[1][0] if estimates[1][0] else None
    lo, hi = interval([a[0] - b[0] for a, b in zip(*boot)])
    for j, method in enumerate(METHODS):
        out = dict(common, method=method)
        for i, field in enumerate(METRICS):
            out[field] = estimates[j][i]
            out[field + "_lo"], out[field + "_hi"] = interval([s[i] for s in boot[j]])
        out["account_equal_mae"] = sum(g[1] / g[0] for g in groups[j]) / k if k else None
        out.update(delta_mae=delta if j == 0 else None, delta_ci_lo=lo if j == 0 else None,
                   delta_ci_hi=hi if j == 0 else None, improvement_pct=improvement if j == 0 else None)
        yield out


def summarize(data, reps, seed):
    result = []
    for model in sorted({r["model"] for r in data}):
        for subset in SUBSETS:
            d = [r for r in data if r["model"] == model and (subset == "all" or r["site_count"] == 1)]
            for target in NAMES:
                result.extend(evaluate(model, subset, d, target, reps, seed))
    return result


def fmt(v):
    return "—" if v is None else f"{v:.2f}"


def markdown(data, summary, reps, seed):
    soc = sum(r["obs_pp"] is not None for r in data)
    text = ["# V4.4 单机作业日复核", "",
            f"共 {len(data):,} 个机日。实测电量可核 {soc:,} 个，缺失 {len(data)-soc:,} 个。"
            "缺失电量仅从耗电比较中剔除。单场机日已包含在全部机日中，不能相加。",
            "", "计划运量与模拟捆重之和已通过克级守恒检查。这是输入约束，不能证明预测正确。"
            "电量按架次起止电量下降百分点求和，不能据此确认换电次数、完整放电段或实际瓦时。"
            "本报告仅检验每日总量，各趟轨迹、捆重及电池仍需独立验证。",
            "", f"误差均按机日等权。以账号为单位配对重抽 {reps:,} 次，随机种子 {seed}，报告 95% 百分位区间。"
            "少于 10 个账号时只作描述，单账号不计算区间。P90 为绝对相对误差第 90 百分位。"
            "累计偏差按预测合计减观测合计后除以观测合计。MAE 差为模拟减学生，负值表示模拟误差较低。"
            "各指标完整区间、账号等权 MAE 和覆盖见同目录 check_summary.csv。"]
    for model in sorted({r["model"] for r in data}):
        for subset, title in SUBSETS.items():
            rows = [r for r in summary if r["model"] == model and r["subset"] == subset]
            text += ["", f"## {model} · {title}", ""]
            for r in (rows[0], rows[-2]):
                what = "非电量指标" if r["target"] == "laps" else "电量"
                if r["n"] == 0:
                    text += [f"**{what}无有效观测，不能验收。**", ""]
                elif r["accounts"] < 10:
                    text += [f"**{what}仅 {r['accounts']} 个账号，最大账号占 {r['max_account_share_pct']:.1f}%。"
                             "外推证据有限。**", ""]
            text += ["| 指标 | 方案 | 机日 / 账号 | MAE | MdAPE % | P90 % | 累计偏差 % | MAE 差 [95% 区间] |",
                     "|---|---|---:|---:|---:|---:|---:|---:|"]
            for r in rows:
                diff = fmt(r["delta_mae"])
                if r["delta_ci_lo"] is not None:
                    diff += f" [{fmt(r['delta_ci_lo'])}, {fmt(r['delta_ci_hi'])}]"
                text.append("| " + " | ".join([NAMES[r["target"]], METHODS[r["method"]],
                            f"{r['n']} / {r['accounts']}", *[fmt(r[k]) for k in METRICS], diff]) + " |")
    return "\n".join(text) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("daily", type=Path)
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--seed", type=int, default=443)
    p.add_argument("--expected-rows", type=int)
    p.add_argument("--expected-soc", type=int)
    args = p.parse_args()
    if args.bootstrap < 1:
        p.error("重抽次数至少为 1")
    try:
        data = load(args.daily)
        soc = sum(r["obs_pp"] is not None for r in data)
        if args.expected_rows is not None and len(data) != args.expected_rows:
            raise ValueError(f"机日数 {len(data)} 与预期 {args.expected_rows} 不符")
        if args.expected_soc is not None and soc != args.expected_soc:
            raise ValueError(f"可核电量机日数 {soc} 与预期 {args.expected_soc} 不符")
        summary = summarize(data, args.bootstrap, args.seed)
        output = args.daily.parent
        if args.daily.name == "check_summary.csv":
            raise ValueError("输入与输出文件重名")
        with (output / "check_summary.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        (output / "check_summary.md").write_text(markdown(data, summary, args.bootstrap, args.seed), encoding="utf-8")
        print(f"Validated {len(data)} machine-days, {soc} SOC totals. Results in {output}")
    except (ValueError, OSError, csv.Error) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
