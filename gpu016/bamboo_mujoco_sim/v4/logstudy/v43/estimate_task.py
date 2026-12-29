"""竹山 V4.3 研究用条件估计。与冻结的 fit.json 放在同一目录。
用法  python3 estimate_task.py T100S 4 250 80 70 1
依次输入机型、往返趟数、单程水平距离（米）、作业点相对起点高差（米）、
每趟平均载重（千克）和风速（米/秒）。输出整架次秒数及电量下降百分点。
模型由历史完成趟数拟合，只适用于同口径统计对照，不能反推续航或用于调度。
"""

import argparse
import json
import math
from pathlib import Path

# 采用原仿真配置的总重、空机和 1.6 kg 吊具代理值。
REFERENCE_PAYLOAD = {"T100": 83.4, "T100S": 93.4}


def estimate_task(aircraft, laps, distance_m, rise_m, payload_kg, wind_ms):
    """返回冻结条件模型和学生主公式的同趟数估计。"""
    if aircraft not in REFERENCE_PAYLOAD:
        raise ValueError("只支持 T100 和 T100S")
    if type(laps) is not int or laps < 1:
        raise ValueError("趟数须为正整数")
    fields = dict(laps=laps, distance_m=distance_m, rise_m=rise_m,
                  payload_kg=payload_kg, wind_ms=wind_ms)
    for k, v in fields.items():
        if type(v) not in (int, float) or not math.isfinite(v):
            raise ValueError(f"{k} 须为有限数值")
    if distance_m <= 0 or payload_kg <= 0 or wind_ms < 0:
        raise ValueError("距离和载重须为正，风速须非负")
    cfg = json.loads(Path(__file__).with_name("fit.json").read_text(encoding="utf-8"))[aircraft]
    warnings = []
    for k, v in fields.items():
        lo, hi = cfg["domain"][k]
        if not lo <= v <= hi:
            warnings.append(f"{k} 超出训练样本 P01–P99 区间 [{lo:g}, {hi:g}]")
    if payload_kg > REFERENCE_PAYLOAD[aircraft]:
        warnings.append(f"载重超过模型配置参考值 {REFERENCE_PAYLOAD[aircraft]} kg，已计入吊具代理")
    if aircraft == "T100":
        warnings.append("T100 跨账号与跨山场的台账检验未达标")

    features = dict(intercept=1.0, log_laps=math.log(laps / 4),
                    log_laps_to_3=min(math.log(laps / 3), 0.0),
                    distance=math.log1p(distance_m / 300) - math.log(2),
                    up=max(rise_m, 0) / 150, down=max(-rise_m, 0) / 150,
                    mass=(payload_kg - 70) / 30, wind=wind_ms / 2)

    def multiplier(part):
        keys = cfg[part + "_keys"]
        if len(keys) != len(cfg[part]):
            raise ValueError("冻结参数列数不匹配")
        return math.exp(math.fsum(features[k] * b for k, b in zip(keys, cfg[part])))

    seconds = 500 * multiplier("time")
    drain = seconds * (0.14 * multiplier("rate"))
    student_seconds = (74.6 + 2 * distance_m / 11.98) * laps
    student_drain = student_seconds * 11000 / 3600 / 21.32
    if not all(math.isfinite(x) and x > 0 for x in
               (seconds, drain, student_seconds, student_drain)):
        raise ValueError("输入超出数值计算范围")
    return dict(model=aircraft, inputs=fields,
                v43=dict(seconds=seconds, drain_pp=drain),
                student=dict(seconds=student_seconds, drain_pp=student_drain),
                warnings=warnings,
                scope="按给定趟数估计整架次耗时与电量下降百分点，结果未截断。仅作历史统计比较。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aircraft", choices=REFERENCE_PAYLOAD)
    parser.add_argument("laps", type=int)
    for field in ("distance_m", "rise_m", "payload_kg", "wind_ms"):
        parser.add_argument(field, type=float)
    try:
        print(json.dumps(estimate_task(**vars(parser.parse_args())),
                         ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, OverflowError, OSError) as exc:
        parser.error(str(exc))
